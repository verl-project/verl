# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
"""Accelerator tests of the unified one-sided READ ``sharded_p2p`` checkpoint engine:
real FSDP/Megatron trainers publish local shards into registered staging buffers and rollout
workers pull over the platform's L0 P2P transport (NIXL on CUDA/ROCm, HIXL on Ascend NPU),
verifying bit-exact weights and reduced ``pulled_bytes`` under EP and TP slicing.

Run (one node):   pytest -s tests/checkpoint_engine/test_sharded_p2p_on_gpu.py
Run (two nodes):  start a Ray cluster over both nodes, then
                  NUM_NODES=2 pytest -s tests/checkpoint_engine/test_sharded_p2p_on_gpu.py -k "2-2"
"""

import asyncio
import multiprocessing as mp
import os
import queue
import re
import time

import pytest
import ray
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from tests.checkpoint_engine.test_utils import (
    create_rollout_worker_group,
    create_trainer_worker_group,
    qwen3_tp_boxes,
    slice_tensor_by_box,
)
from verl.checkpoint_engine import CheckpointEngineManager
from verl.checkpoint_engine.sharded_p2p import ShardedP2PWeightReceiver, stream_plan_to_wire
from verl.checkpoint_engine.sharded_p2p.installer import (
    SKIP_ACTION,
    BoxSource,
    Scatter,
    ScatterTarget,
    WeightInstaller,
)
from verl.checkpoint_engine.sharded_p2p.layout import compile_stream_windows
from verl.plugin.platform import get_platform
from verl.single_controller.ray.base import RayResourcePool, split_resource_pool
from verl.utils.distributed.ray_utils import auto_await
from verl.utils.misc.fs import copy_to_local
from verl.workers.config import CheckpointEngineConfig, HFModelConfig, RolloutConfig
from verl.workers.engine.fsdp.utils.fsdp_utils import unfuse_moe_params

_platform = get_platform()
if not _platform.is_available():
    pytest.skip("needs accelerator device", allow_module_level=True)
try:
    from verl.plugin.platform.p2p import P2PBackendRegistry

    if (
        P2PBackendRegistry.resolve("auto", vendor=_platform.vendor_name, default=_platform.default_p2p_backend())
        is None
    ):
        pytest.skip(f"no default P2P backend on {_platform.vendor_name}", allow_module_level=True)
except Exception as _p2p_err:  # noqa: BLE001
    pytest.skip(f"P2P backend unavailable on {_platform.vendor_name}: {_p2p_err}", allow_module_level=True)

_accel_device = _platform.device_name
_ngpus = _platform.device_count()
_num_nodes = int(os.environ.get("NUM_NODES", "1"))
_model = os.environ.get("SHARDED_P2P_TEST_MODEL", "~/models/Qwen/Qwen3-0.6B")
_moe_model = os.environ.get("SHARDED_P2P_MOE_TEST_MODEL", "~/models/Qwen/Qwen3-30B-A3B")

_P2P_ENV = {
    "VERL_LOGGING_LEVEL": "DEBUG",
}
if _accel_device == "cuda":
    _P2P_ENV.update(
        {
            "UCX_TLS": os.environ.get("UCX_TLS", "rc,cuda_copy,cuda_ipc,tcp"),
            "UCX_MAX_RNDV_RAILS": os.environ.get("UCX_MAX_RNDV_RAILS", "4"),
            "UCX_LOG_LEVEL": os.environ.get("UCX_LOG_LEVEL", "WARN"),
        }
    )
    for _k in ("UCX_NET_DEVICES", "UCX_IB_GID_INDEX", "UCX_IB_ROCE_REACHABILITY_MODE"):
        if _k in os.environ:
            _P2P_ENV[_k] = os.environ[_k]
elif _accel_device == "npu":
    for _k in (
        "VERL_P2P_HIXL_OPTIONS",
        "ASCEND_LOCAL_COMM_RES",
        "ASCEND_GLOBAL_RESOURCE_CONFIG",
        "VERL_P2P_HIXL_NIC_TOPO_PATH",
        "VERL_P2P_HIXL_NET_INSTANCE_ID",
        "VERL_P2P_HOST_ALLOC",
        "VERL_P2P_HIXL_HOST_ONLY",
        "HCCL_INTRA_ROCE_ENABLE",
        "HCCL_INTRA_PCIE_ENABLE",
    ):
        if _k in os.environ:
            _P2P_ENV[_k] = os.environ[_k]
    if _num_nodes == 1:
        for _k in ("VERL_P2P_HIXL_ROCE_IP", "VERL_P2P_HOST"):
            if _k in os.environ:
                _P2P_ENV[_k] = os.environ[_k]

_HOST_ROCE_ONLY_CACHE: bool | None = None
_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")
_EXPERT_RE = re.compile(r"\.experts\.(\d+)\.")


def _probe_host_roce_only_worker(out_q) -> None:
    """Probe HIXL Host-RoCE-only mode in a subprocess so the pytest driver holds no NPU ACL context."""
    host_only = False
    engine = None
    try:
        platform = get_platform()
        engine = platform.new_p2p_engine(role="initiator")
        if engine is not None:
            if getattr(engine, "_host_roce_only", False):
                host_only = True
            else:
                slab = platform.alloc_p2p_device(4096)
                try:
                    mem = engine.register(slab)
                    engine.unregister(mem)
                except RuntimeError:
                    host_only = True
    except Exception:  # noqa: BLE001
        host_only = False
    finally:
        if engine is not None:
            engine.close()
        out_q.put(host_only)


def _is_host_roce_only_npu() -> bool:
    """True when an Ascend NPU node runs HIXL in Host-RoCE-only mode without Device HBM support."""
    global _HOST_ROCE_ONLY_CACHE
    if _accel_device != "npu":
        return False
    if os.getenv("VERL_P2P_HIXL_HOST_ONLY") == "1":
        return True
    if _HOST_ROCE_ONLY_CACHE is not None:
        return _HOST_ROCE_ONLY_CACHE

    from verl.utils.distributed.device import AscendHardwareVersion, get_npu_hardware_version

    if get_npu_hardware_version() != AscendHardwareVersion.A5 and not (
        os.getenv("VERL_P2P_HIXL_ROCE_IP") or os.getenv("VERL_P2P_HIXL_NIC_TOPO_PATH")
    ):
        _HOST_ROCE_ONLY_CACHE = False
        return False

    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    proc = ctx.Process(target=_probe_host_roce_only_worker, args=(out_q,))
    proc.start()
    try:
        host_only = bool(out_q.get(timeout=30))
    except queue.Empty:
        host_only = False
    finally:
        proc.join(timeout=10)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
    _HOST_ROCE_ONLY_CACHE = host_only
    return host_only


def _init_ray() -> None:
    for attempt in range(3):
        try:
            ray.init(runtime_env={"env_vars": _P2P_ENV}, ignore_reinit_error=True)
            return
        except RuntimeError as e:
            if attempt == 2 or "gcs_server_port" not in str(e):
                raise
            ray.shutdown()
            time.sleep(2.0)


async def _run(
    backend_kwargs: dict,
    num_trainer: int,
    num_rollout: int,
    bucket_size_mb: int = 128,
    num_syncs: int = 3,
    rollout_backend_kwargs: dict | None = None,
    rollout_tp: int = 1,
    model_path: str | None = None,
    trainer_kwargs: dict | None = None,
    backend_name: str = "sharded_p2p",
):
    """Run ``num_syncs`` weight syncs through CheckpointEngineWorker, verifying bit-exact weights."""
    model_path = os.path.expanduser(model_path or _model)
    _init_ray()
    try:
        ce_config = CheckpointEngineConfig(
            backend=backend_name,
            update_weights_bucket_megabytes=bucket_size_mb,
            engine_kwargs={backend_name: dict(backend_kwargs)},
        )
        rollout_ce_config = CheckpointEngineConfig(
            backend=backend_name,
            update_weights_bucket_megabytes=bucket_size_mb,
            engine_kwargs={backend_name: dict(rollout_backend_kwargs or backend_kwargs)},
        )
        override_config = {}
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            override_config["attn_implementation"] = "sdpa"
        model_config = HFModelConfig(path=model_path, use_remove_padding=True, override_config=override_config)
        rollout_config = RolloutConfig(
            name="vllm", tensor_model_parallel_size=rollout_tp, checkpoint_engine=rollout_ce_config
        )

        total = num_trainer + num_rollout
        gpus_per_node = (total + _num_nodes - 1) // _num_nodes
        resource_pool = RayResourcePool(process_on_nodes=[gpus_per_node] * _num_nodes, max_colocate_count=3)
        spare = gpus_per_node * _num_nodes - total
        sizes = [num_trainer, num_rollout] + ([spare] if spare else [])
        trainer_pool, rollout_pool = split_resource_pool(resource_pool, sizes)[:2]
        actor_wg = create_trainer_worker_group(trainer_pool, model_config, ce_config, **(trainer_kwargs or {}))
        actor_wg.reset()
        rollout, replicas = await create_rollout_worker_group(
            rollout_pool,
            model_config,
            rollout_config,
            check_allclose=True,
            bit_exact=True,
        )
        manager = CheckpointEngineManager(config=ce_config, actor_wg=actor_wg, replicas=replicas)
        all_metrics = []
        for step in range(num_syncs):
            metrics = await manager.update_weights(global_steps=step + 1)
            rollout.check_weights()
            all_metrics.append(metrics)
            print(f"[{backend_name}] sync {step + 1}: {metrics}")
        return all_metrics
    finally:
        ray.shutdown()


@ray.remote
class _DirectBoxReceiverActor:
    """Test-only actor running real ``ShardedP2PWeightReceiver`` with a custom ``BoxSource``."""

    def __init__(
        self,
        model_path: str,
        rank: int,
        *,
        ep_local_experts: dict[int, list[int]] | None = None,
        tp_size: int = 1,
        tp_rank: int = 0,
    ) -> None:
        self.model_path = model_path
        self.rank = rank
        self.ep_local_experts = {int(k): set(v) for k, v in (ep_local_experts or {}).items()}
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.receiver = ShardedP2PWeightReceiver()
        self.received: dict[str, torch.Tensor] = {}
        self.tp_boxes: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}
        if tp_size > 1:
            hf_config = AutoConfig.from_pretrained(model_path)
            self.tp_boxes = qwen3_tp_boxes(hf_config, tp_size, tp_rank)

    def _build_box_source(self, metas: dict[str, tuple[tuple[int, ...], torch.dtype]]) -> BoxSource:
        src = BoxSource()
        src.name = "test_box_source"
        if self.ep_local_experts:
            for name in metas:
                lm = _LAYER_RE.search(name)
                em = _EXPERT_RE.search(name)
                if lm is not None and em is not None:
                    layer, eid = int(lm.group(1)), int(em.group(1))
                    if layer in self.ep_local_experts and eid not in self.ep_local_experts[layer]:
                        src.plans[name] = SKIP_ACTION
        if self.tp_boxes:
            for name, (offset, shape) in self.tp_boxes.items():
                if name in metas:
                    _, dtype = metas[name]
                    buf = torch.empty(shape, dtype=dtype, device="cpu")
                    self.received[name] = buf
                    src.plans[name] = Scatter(targets=(ScatterTarget(box=(offset, shape), dst=buf),))
        return src

    def prepare(self, bucket_size: int, engine_kwargs: dict) -> dict:
        return self.receiver.dispatch_control_op(
            "prepare",
            {"bucket_size": bucket_size, "engine_kwargs": engine_kwargs},
        )

    def init(self, targets, window_layouts_wire, reader_index: int) -> None:
        assert self.receiver.puller is not None
        self.receiver.dispatch_control_op(
            "init",
            {
                "target_metas": [t.to_wire_dict() for t in targets],
                "stream_plan": window_layouts_wire,
                "peer_rank_map": {self.receiver.puller.peer_id: reader_index},
            },
        )

    async def apply(self, session_id: int) -> dict:
        self.received.clear()
        puller = self.receiver._puller
        assert puller is not None
        metas = puller.tensor_metas()
        box_source = self._build_box_source(metas)

        def _on_fallback(batch):
            for name, tensor in batch:
                self.received[name] = tensor.detach().cpu().clone()

        installer = WeightInstaller(box_source, device="cpu", on_fallback=_on_fallback)
        return await puller.pull_stream(session_id=session_id, installer=installer, box_source=box_source)

    def finalize(self) -> None:
        self.receiver.dispatch_control_op("finalize", {})

    def check_weights(self) -> int:
        local_path = copy_to_local(self.model_path)
        model = AutoModelForCausalLM.from_pretrained(local_path, torch_dtype=torch.bfloat16, device_map="cpu")
        model_type = getattr(model.config, "model_type", None)
        reference = dict(unfuse_moe_params(model.state_dict().items(), model_type))
        checked = 0
        for name, weight in reference.items():
            lm = _LAYER_RE.search(name)
            em = _EXPERT_RE.search(name)
            if self.ep_local_experts and lm is not None and em is not None:
                layer, eid = int(lm.group(1)), int(em.group(1))
                if layer in self.ep_local_experts and eid not in self.ep_local_experts[layer]:
                    assert name not in self.received, f"non-local expert {name} must be skipped"
                    continue
            assert name in self.received, f"missing owned weight {name}"
            expected = slice_tensor_by_box(weight, self.tp_boxes[name]) if name in self.tp_boxes else weight
            received = self.received[name]
            assert received.shape == expected.shape, f"{name}: {received.shape} != {expected.shape}"
            assert torch.equal(received, expected.to(dtype=received.dtype)), f"{name}: not bit-exact"
            checked += 1
        self.received.clear()
        return checked


async def _run_direct_box_source(
    *,
    model_path: str,
    num_trainer: int,
    receiver_specs: list[dict],
    backend_kwargs: dict,
    trainer_kwargs: dict | None = None,
    bucket_size_mb: int = 128,
    num_syncs: int = 2,
) -> tuple[list[dict], list[list[dict]]]:
    """Run real FSDP/Megatron trainers against ``_DirectBoxReceiverActor`` readers over P2P."""
    model_path = os.path.expanduser(model_path)
    num_rollout = len(receiver_specs)
    _init_ray()
    try:
        ce_config = CheckpointEngineConfig(
            backend="sharded_p2p",
            update_weights_bucket_megabytes=bucket_size_mb,
            engine_kwargs={"sharded_p2p": dict(backend_kwargs)},
        )
        override_config = {}
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            override_config["attn_implementation"] = "sdpa"
        model_config = HFModelConfig(path=model_path, use_remove_padding=True, override_config=override_config)

        trainer_pool = RayResourcePool(process_on_nodes=[num_trainer], max_colocate_count=3)

        actor_wg = create_trainer_worker_group(trainer_pool, model_config, ce_config, **(trainer_kwargs or {}))
        actor_wg.reset()

        accel_res = {"num_gpus": 1} if _accel_device == "cuda" else {"resources": {"NPU": 1}}
        receivers = [
            _DirectBoxReceiverActor.options(**accel_res).remote(model_path=model_path, rank=i, **spec)
            for i, spec in enumerate(receiver_specs)
        ]

        bucket_size = bucket_size_mb << 20
        plans = actor_wg.plan_sharded_p2p()
        windows = compile_stream_windows(plans, bucket_size=bucket_size)
        windows_wire = stream_plan_to_wire(windows)

        trainer_metrics_all = []
        receiver_metrics_all = []
        for step in range(1, num_syncs + 1):
            t_metas = await asyncio.gather(*actor_wg.execute_checkpoint_engine(method=["prepare"] * num_trainer))
            await asyncio.gather(*[r.prepare.remote(bucket_size, dict(backend_kwargs)) for r in receivers])
            await asyncio.gather(
                *actor_wg.execute_checkpoint_engine(
                    method=["init_process_group"] * num_trainer,
                    role=["trainer"] * num_trainer,
                    rank=list(range(num_trainer)),
                    world_size=[num_trainer + num_rollout] * num_trainer,
                    num_trainers=[num_trainer] * num_trainer,
                    num_readers=[num_rollout] * num_trainer,
                    windows=[windows] * num_trainer,
                )
            )
            await asyncio.gather(*[r.init.remote(t_metas, windows_wire, idx) for idx, r in enumerate(receivers)])

            trainer_futs = actor_wg.update_weights(global_steps=step)
            recv_futs = [r.apply.remote(step) for r in receivers]
            results = await asyncio.gather(*trainer_futs, *recv_futs)
            t_res = list(results[:num_trainer])
            r_res = list(results[num_trainer:])

            await asyncio.gather(*[r.finalize.remote() for r in receivers])
            await asyncio.gather(*actor_wg.execute_checkpoint_engine(method=["finalize"] * num_trainer))

            checked = await asyncio.gather(*[r.check_weights.remote() for r in receivers])
            assert all(c > 0 for c in checked)
            trainer_metrics_all.append(t_res)
            receiver_metrics_all.append(r_res)
        return trainer_metrics_all, receiver_metrics_all
    finally:
        ray.shutdown()


@pytest.mark.skipif(_ngpus < 2, reason="needs >= 2 accelerators")
@pytest.mark.parametrize("device", [_accel_device, "cpu"])
# a set: with 4 GPUs the third case is (2, 2) again
@pytest.mark.parametrize("num_trainer, num_rollout", sorted({(1, 1), (2, 2), (2, max(1, _ngpus - 2))}))
@auto_await
async def test_sharded_p2p_correctness(device, num_trainer, num_rollout):
    """Bit-exact weights through CheckpointEngineWorker fallback path across trainer/rollout counts."""
    if num_trainer + num_rollout > _ngpus * _num_nodes:
        pytest.skip("not enough accelerators")
    if device == "npu" and _is_host_roce_only_npu():
        pytest.skip("Ascend Host-RoCE-only node does not support Device HBM registration; use CPU host staging")
    if device == "cpu" and _accel_device == "npu" and os.getenv("HCCL_INTRA_ROCE_ENABLE") != "1":
        from verl.utils.distributed.device import AscendHardwareVersion, get_npu_hardware_version

        if get_npu_hardware_version() in (AscendHardwareVersion.A2, AscendHardwareVersion.A3):
            pytest.skip(
                "A2/A3 intra-node HCCS cannot expose remote host buffers; set HCCL_INTRA_ROCE_ENABLE=1 for CPU staging"
            )
    metrics = await _run({"device": device}, num_trainer, num_rollout)
    first, steady = metrics[0], metrics[-1]
    assert first["windows"] >= 1
    assert steady["windows"] == first["windows"]
    assert first["bytes_packed"] > 0
    assert steady["bytes_packed"] == first["bytes_packed"]
    assert steady["sync_s"] > 0


@pytest.mark.parametrize("strategy", ["fsdp", "megatron"])
@auto_await
async def test_sharded_p2p_fake_ep_ownership(strategy):
    """Two direct BoxSource receivers own disjoint halves of every layer's experts (fake EP=2):
    non-resident experts are skipped, owned experts are bit-exact, and each rank pulls fewer bytes."""
    num_trainer, trainer_kwargs = 1, {}
    if strategy == "megatron":
        pytest.importorskip("megatron.bridge")
        num_trainer = 2
        trainer_kwargs = {"strategy": "megatron", "tensor_model_parallel_size": 2, "expert_model_parallel_size": 2}
    if num_trainer + 2 > _ngpus * _num_nodes:
        pytest.skip("not enough accelerators")
    model_path = os.path.expanduser(_moe_model)
    if not os.path.exists(model_path):
        pytest.skip(f"MoE checkpoint not found: {model_path}")
    config = AutoConfig.from_pretrained(model_path)
    num_layers = int(config.num_hidden_layers)
    num_experts = int(config.num_experts)
    assert num_experts % 2 == 0, num_experts
    experts_per_rank = num_experts // 2
    specs = [
        {
            "ep_local_experts": {
                layer: list(range(rank * experts_per_rank, (rank + 1) * experts_per_rank))
                for layer in range(num_layers)
            }
        }
        for rank in range(2)
    ]
    t_metrics, r_metrics = await _run_direct_box_source(
        model_path=model_path,
        num_trainer=num_trainer,
        receiver_specs=specs,
        backend_kwargs={"device": "auto"},
        trainer_kwargs=trainer_kwargs,
    )
    total_packed = sum(m["bytes_packed"] for m in t_metrics[-1])
    for m in r_metrics[-1]:
        assert 0 < m["pulled_bytes"] < total_packed, (m["pulled_bytes"], total_packed)


@pytest.mark.skipif(_ngpus < 3, reason="needs >= 3 accelerators")
@pytest.mark.parametrize("num_trainer", [1, 2])
@auto_await
async def test_sharded_p2p_rank_local_tp2(num_trainer):
    """Direct ``ShardedP2PWeightReceiver`` with TP=2 ``qwen3_tp_boxes`` BoxSource: each rank pulls
    only its TP slices (strictly fewer bytes than full model) and installs bit-exact weights."""
    num_rollout = 2
    if num_trainer + num_rollout > _ngpus * _num_nodes:
        pytest.skip("not enough accelerators")
    specs = [{"tp_size": 2, "tp_rank": r} for r in range(2)]
    t_metrics, r_metrics = await _run_direct_box_source(
        model_path=_model,
        num_trainer=num_trainer,
        receiver_specs=specs,
        backend_kwargs={"device": "auto"},
    )
    total_packed = sum(m["bytes_packed"] for m in t_metrics[-1])
    for m in r_metrics[-1]:
        assert m["boxed_names"] > 0
        assert 0 < m["pulled_bytes"] < total_packed, (m["pulled_bytes"], total_packed)
