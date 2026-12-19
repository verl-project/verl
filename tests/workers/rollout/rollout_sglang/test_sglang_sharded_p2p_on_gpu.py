# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Exercise real ShardedP2P (NIXL) and SGLang TP=EP=2 on two GPUs with a local BF16 Qwen3-MoE.

Set SHARDED_P2P_MOE_TEST_MODEL to the original sharded HF checkpoint directory.
Only the first layer's expert down projections travel over P2P. The trainer
shares GPU 0 and uses pinned host staging, so no third GPU is needed.
"""

import asyncio
import json
import os
import pickle
import secrets
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist


class _ExpertSource:
    """Minimal trainer export in the same HF coordinates as the SGLang loader."""

    def __init__(self, model_path):
        from safetensors import safe_open

        index = json.loads((model_path / "model.safetensors.index.json").read_text())["weight_map"]
        count = json.loads((model_path / "config.json").read_text())["num_experts"]
        self.weights = {}
        for i in range(count):
            name = f"model.layers.0.mlp.experts.{i}.down_proj.weight"
            with safe_open(model_path / index[name], framework="pt", device="cpu") as shard:
                self.weights[name] = shard.get_tensor(name)
        self.zero = True

    def get_per_tensor_param_shard(self):
        from verl.workers.engine.spec import ShardSpec

        def export():
            for name, value in self.weights.items():
                tensor = torch.zeros_like(value) if self.zero else value
                yield name, tensor, ShardSpec(full_shape=tuple(value.shape), place=0, contributes=True)

        return export(), None


async def _run(rank, model_path, tmp_path, server_kwargs):
    from torch.distributed.device_mesh import init_device_mesh

    from verl.checkpoint_engine.sharded_p2p_checkpoint_engine import ShardedP2PCheckpointEngine
    from verl.workers.config import CheckpointEngineConfig, HFModelConfig, RolloutConfig
    from verl.workers.rollout.sglang.http_server_engine import AsyncHttpServerAdapter
    from verl.workers.rollout.sglang.sglang_rollout import ServerAdapter

    # Only the two rollout workers form a Gloo group. The trainer must not
    # participate in TP collectives or reduce trainer metrics over that group.
    trainer = rank == 2
    engine = ShardedP2PCheckpointEngine(bucket_size=32 << 20, device="cpu", is_master=trainer)
    try:
        store = dist.FileStore(str(tmp_path / "metadata"), 3)
        store.set_timeout(timedelta(minutes=3))
        store.set(str(rank), pickle.dumps(engine.prepare()))
        metadata = [pickle.loads(store.get(str(i))) for i in (2, 0, 1)]
        send, recv = engine.build_topology(1, 2, metadata)
        if trainer:
            engine.init_process_group(**{k: v[0] for k, v in send.items()})
            source = _ExpertSource(model_path)
            expected = sum(t.numel() * t.element_size() for t in source.weights.values())
            for step in (1, 2):
                source.zero = step == 1
                metrics = await engine.send_weights(source, global_steps=step)
                # EP filtering transmits each expert exactly once across both workers.
                assert metrics["checkpoint_engine/payload_mbytes"] == expected / (1 << 20)
                engine.finalize()
            return

        engine.init_process_group(**{k: v[rank] for k, v in recv.items()})
        os.environ.update(RANK=str(rank), RAY_LOCAL_WORLD_SIZE="2")
        dist.init_process_group("gloo", init_method=(tmp_path / "tp").as_uri(), rank=rank, world_size=2)
        mesh = init_device_mesh("cpu", (1, 2, 1), mesh_dim_names=("dp", "infer_tp", "infer_pp"))
        config = RolloutConfig(
            name="sglang",
            tensor_model_parallel_size=2,
            expert_parallel_size=2,
            checkpoint_engine=CheckpointEngineConfig(backend="sharded_p2p"),
        )
        adapter = ServerAdapter(config, HFModelConfig(path=str(model_path), load_tokenizer=False), mesh)
        engine.set_rollout_layout(await adapter.get_weight_ownership())

        async def probe():
            response = await adapter._engine.generate(
                input_ids=[100, 200, 300, 400],
                sampling_params={"temperature": 0, "max_new_tokens": 4},
                return_logprob=True,
            )
            return [(item[1], item[0]) for item in response["meta_info"]["output_token_logprobs"]]

        if rank == 0:
            adapter._engine = AsyncHttpServerAdapter(launch_server=False, **server_kwargs)
            before = await probe()
            assert before
        for step in (1, 2):
            await adapter.update_weights(
                engine.receive_weight_buckets(global_steps=step), global_steps=step, wire_format="named_tensor_buckets"
            )
            engine.finalize()
            if rank == 0:
                after = await probe()
                if step == 1:
                    assert after != before
                else:
                    assert [token for token, _ in after] == [token for token, _ in before]
                    assert [p for _, p in after] == pytest.approx([p for _, p in before], abs=1e-3)
    finally:
        engine.close()


def _worker(rank, *args):
    torch.cuda.set_device(rank % 2)
    try:
        asyncio.run(_run(rank, *args))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_sglang_sharded_p2p_moe(tmp_path):
    path = os.environ.get("SHARDED_P2P_MOE_TEST_MODEL")
    if not path or torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA GPUs and SHARDED_P2P_MOE_TEST_MODEL")
    pytest.importorskip("sglang")
    from verl.plugin.platform import get_platform
    from verl.plugin.platform.p2p import P2PBackendRegistry

    platform = get_platform()
    if P2PBackendRegistry.resolve("auto", vendor=platform.vendor_name, default=platform.default_p2p_backend()) is None:
        pytest.skip(f"no default P2P backend on {platform.vendor_name}")
    from verl.utils.distributed.net_utils import get_free_port
    from verl.workers.rollout.sglang.http_server_engine import HttpServerAdapter

    model_path = Path(path).expanduser().resolve()
    server_kwargs = dict(
        model_path=str(model_path),
        host="127.0.0.1",
        port=get_free_port("127.0.0.1")[0],
        admin_api_key=secrets.token_urlsafe(32),
        tp_size=2,
        ep_size=2,
        dtype="bfloat16",
        mem_fraction_static=0.8,
        disable_cuda_graph=True,
        skip_server_warmup=True,
    )
    server = HttpServerAdapter(first_rank_in_node=True, **server_kwargs)
    try:
        torch.multiprocessing.spawn(_worker, args=(model_path, tmp_path, server_kwargs), nprocs=3)
    finally:
        server.shutdown()
