# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import asyncio
from typing import Generator

import ray
import torch
from transformers import AutoModelForCausalLM

from verl.checkpoint_engine import CheckpointEngineRegistry, CheckpointEngineWorker
from verl.single_controller.base.decorator import Dispatch, register
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.utils.distributed.device import get_device_name
from verl.utils.misc.fs import copy_to_local
from verl.workers.config import (
    CheckpointEngineConfig,
    FSDPEngineConfig,
    HFModelConfig,
    McoreEngineConfig,
    RolloutConfig,
)
from verl.workers.engine.fsdp.utils.fsdp_utils import unfuse_moe_params
from verl.workers.engine_workers import TrainingWorker, TrainingWorkerConfig
from verl.workers.rollout import BaseRollout, RolloutReplica


class TrainingWorkerTest(TrainingWorker):
    def __init__(self, config: TrainingWorkerConfig, checkpoint_engine_config: CheckpointEngineConfig) -> None:
        super().__init__(config)

        backend = checkpoint_engine_config.backend
        bucket_size = checkpoint_engine_config.update_weights_bucket_megabytes << 20
        engine_kwargs = dict(checkpoint_engine_config.engine_kwargs.get(backend, {}))
        if torch.distributed.get_rank() == 0:
            engine_kwargs["is_master"] = True
        self.checkpoint_engine = CheckpointEngineRegistry.new(backend, bucket_size=bucket_size, **engine_kwargs)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    async def update_weights(self, global_steps: int = None, mode: str = "auto"):
        if self.checkpoint_engine.send_weights_takes_engine:
            return await self.checkpoint_engine.send_weights(self.engine, global_steps=global_steps)
        per_tensor_param, _ = self.engine.get_per_tensor_param()
        await self.checkpoint_engine.send_weights(per_tensor_param, global_steps=global_steps)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def plan_sharded_p2p(self, force_replan: bool = False):
        return self.engine.get_hf_shard_source().plan()

    @register(dispatch_mode=Dispatch.DP_COMPUTE, blocking=False)
    def execute_checkpoint_engine(self, method: str, *args, **kwargs):
        return getattr(self.checkpoint_engine, method)(*args, **kwargs)


def qwen3_tp_boxes(hf_config, tp_size: int, tp_rank: int) -> dict[str, tuple[tuple[int, ...], tuple[int, ...]]]:
    """vLLM's TP slicing of dense Qwen3 (and Qwen2) as ``{name: (offset, shape)}`` boxes.

    Column-parallel (q/k/v and their Qwen2 biases, gate/up, vocab rows) splits dim 0, row-parallel
    (o_proj, down_proj) dim 1; when tp >= num_kv_heads, ``tp // num_kv_heads`` ranks share one kv
    head. Norms stay full (omitted from this strict-sub-box table).
    """
    cfg = hf_config
    t, r = int(tp_size), int(tp_rank)
    H, nh, nkv = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or H // nh
    inter, V, L = cfg.intermediate_size, cfg.vocab_size, cfg.num_hidden_layers
    # Qwen2 configs have no attention_bias: their q/k/v always carry a bias
    qkv_bias = getattr(cfg, "attention_bias", True)
    assert nh % t == 0 and inter % t == 0, (nh, inter, t)

    def rows(shape: tuple[int, int], n: int) -> tuple[tuple[int, int], tuple[int, int]]:
        return (r * n, 0), (n, shape[1])

    def cols(shape: tuple[int, int], n: int) -> tuple[tuple[int, int], tuple[int, int]]:
        return (0, r * n), (shape[0], n)

    q, kv = nh * hd, nkv * hd
    if t >= nkv:
        assert t % nkv == 0, (t, nkv)
        blk = r // (t // nkv)
        kv_box = ((blk * hd, 0), (hd, H))
    else:
        assert nkv % t == 0, (t, nkv)
        kv_box = rows((kv, H), kv // t)
    out: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    if V % t == 0:
        for name in ("model.embed_tokens.weight", "lm_head.weight"):
            out[name] = rows((V, H), V // t)
    for i in range(L):
        p = f"model.layers.{i}."
        out[p + "self_attn.q_proj.weight"] = rows((q, H), q // t)
        out[p + "self_attn.k_proj.weight"] = kv_box
        out[p + "self_attn.v_proj.weight"] = kv_box
        if qkv_bias:
            out[p + "self_attn.q_proj.bias"] = ((r * (q // t),), (q // t,))
            out[p + "self_attn.k_proj.bias"] = ((kv_box[0][0],), (kv_box[1][0],))
            out[p + "self_attn.v_proj.bias"] = out[p + "self_attn.k_proj.bias"]
        out[p + "self_attn.o_proj.weight"] = cols((H, q), q // t)
        out[p + "mlp.gate_proj.weight"] = rows((inter, H), inter // t)
        out[p + "mlp.up_proj.weight"] = rows((inter, H), inter // t)
        out[p + "mlp.down_proj.weight"] = cols((H, inter), inter // t)
    return out


def slice_tensor_by_box(t: torch.Tensor, box: tuple[tuple[int, ...], tuple[int, ...]]) -> torch.Tensor:
    """Slice ``t`` by ``(offset, shape)``."""
    offset, shape = box
    return t[tuple(slice(o, o + s) for o, s in zip(offset, shape, strict=True))]


class MockServerAdapter(BaseRollout):
    def __init__(
        self,
        config: RolloutConfig,
        model_config: HFModelConfig,
        check_allclose: bool = True,
        bit_exact: bool = False,
    ):
        super().__init__(config, model_config, device_mesh=None)
        self.check_allclose = check_allclose
        self.bit_exact = bit_exact
        self.model = None
        self.received_weights: dict[str, torch.Tensor] = {}

    async def resume(self, tags: list[str]):
        raise NotImplementedError()

    async def release(self):
        raise NotImplementedError()

    async def update_weights(
        self,
        weights: Generator[tuple[str, torch.Tensor], None, None],
        **kwargs,
    ):
        async for name, weight in weights:
            weight = weight.clone()
            if self.check_allclose:
                self.received_weights[name] = weight.clone()

    def check_weights(self):
        """Compare the received weights with the HF checkpoint."""
        if not self.check_allclose:
            return

        if self.model is None:
            local_path = copy_to_local(self.model_config.path)
            self.model = AutoModelForCausalLM.from_pretrained(local_path, torch_dtype=torch.bfloat16, device_map="cpu")

        model_type = getattr(self.model.config, "model_type", None)
        reference = dict(unfuse_moe_params(self.model.state_dict().items(), model_type))
        checked = 0
        for name, weight in reference.items():
            assert name in self.received_weights, f"weight {name} not received"
            received = self.received_weights[name]
            assert received.shape == weight.shape, (
                f"weight {name}: shape {tuple(received.shape)} != {tuple(weight.shape)}"
            )
            expected = weight.to(received.device, dtype=received.dtype)
            if self.bit_exact:
                assert torch.equal(expected, received), f"weight {name} not bit-identical"
            else:
                assert torch.allclose(expected, received), f"weight {name} not equal"
            checked += 1
        self.received_weights.clear()
        print(f"Check passed, {checked} weights are equal!")


class MockReplica(RolloutReplica):
    async def launch_servers(self):
        """No inference engine in these tests: the replica only exchanges weights."""


class CheckpointEngineWorkerTest(CheckpointEngineWorker):
    def __init__(
        self,
        rollout_config: RolloutConfig,
        model_config: HFModelConfig,
        check_allclose: bool = True,
        bit_exact: bool = False,
        *args,
        **kwargs,
    ) -> None:
        server_adapter = MockServerAdapter(rollout_config, model_config, check_allclose, bit_exact)
        super().__init__(rollout_config, model_config, server_adapter, *args, **kwargs)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def check_weights(self):
        self.server_adapter.check_weights()


def create_trainer_worker_group(
    resource_pool: RayResourcePool,
    model_config: HFModelConfig,
    checkpoint_engine_config: CheckpointEngineConfig,
    strategy: str = "fsdp",
    tensor_model_parallel_size: int = 1,
    expert_model_parallel_size: int = 1,
) -> RayWorkerGroup:
    if strategy == "megatron":
        engine_config = McoreEngineConfig(
            forward_only=True,
            tensor_model_parallel_size=tensor_model_parallel_size,
            expert_model_parallel_size=expert_model_parallel_size,
            expert_tensor_parallel_size=1,
        )
    else:
        engine_config = FSDPEngineConfig(forward_only=True, fsdp_size=resource_pool.world_size, strategy=strategy)
    trainer_config = TrainingWorkerConfig(
        model_type="language_model",
        model_config=model_config,
        engine_config=engine_config,
    )

    ray_cls_with_init = RayClassWithInitArgs(
        cls=ray.remote(TrainingWorkerTest),
        config=trainer_config,
        checkpoint_engine_config=checkpoint_engine_config,
    )
    ray_cls_with_init.update_options(
        {
            "runtime_env": {
                "env_vars": {
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                }
            }
        }
    )
    wg = RayWorkerGroup(resource_pool=resource_pool, ray_cls_with_init=ray_cls_with_init, device_name=get_device_name())
    return wg


async def create_rollout_worker_group(
    resource_pool: RayResourcePool,
    model_config: HFModelConfig,
    rollout_config: RolloutConfig,
    check_allclose: bool = True,
    bit_exact: bool = False,
) -> tuple[RayWorkerGroup, list[MockReplica]]:
    # create rollout worker group
    ray_cls_with_init = RayClassWithInitArgs(
        cls=ray.remote(CheckpointEngineWorkerTest),
        model_config=model_config,
        rollout_config=rollout_config,
        check_allclose=check_allclose,
        bit_exact=bit_exact,
    )
    wg = RayWorkerGroup(resource_pool=resource_pool, ray_cls_with_init=ray_cls_with_init, device_name=get_device_name())

    # create rollout replicas
    rollout_world_size = (
        rollout_config.tensor_model_parallel_size
        * rollout_config.data_parallel_size
        * rollout_config.pipeline_model_parallel_size
    )
    num_replicas = wg.world_size // rollout_world_size
    replicas = []
    for replica_rank in range(num_replicas):
        replica = MockReplica(
            replica_rank=replica_rank,
            config=rollout_config,
            model_config=model_config,
        )
        replicas.append(replica)
    await asyncio.gather(
        *[
            replica.init_hybrid(
                wg.workers[replica.replica_rank * rollout_world_size : (replica.replica_rank + 1) * rollout_world_size]
            )
            for replica in replicas
        ]
    )

    return wg, replicas
