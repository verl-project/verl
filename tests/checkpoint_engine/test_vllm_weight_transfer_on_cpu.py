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
"""CPU unit tests for vLLM native WeightTransferEngine integration."""

from __future__ import annotations

import asyncio
import os
import sys
import types
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from verl.checkpoint_engine import (
    CheckpointEngineManager,
    CheckpointEngineRegistry,
    RolloutPoolHandle,
    vllm_weight_transfer,
)
from verl.checkpoint_engine.vllm_weight_transfer import (
    VLLM_NATIVE_BACKENDS,
    VerlEngineWeightSource,
    VerlRayVLLMWeightSyncClient,
    resolve_vllm_weight_transfer_backend,
)
from verl.workers.config import CheckpointEngineConfig
from verl.workers.rollout.replica import RolloutPoolTargets, collect_rollout_pool_targets


class _FakeRemoteMethod:
    def __init__(self, log: list, server_id: str, name: str) -> None:
        self._log = log
        self._server_id = server_id
        self._name = name

    def remote(self, *args, **kwargs):
        self._log.append((self._server_id, self._name, args, kwargs))
        return _DoneAwaitable((self._server_id, self._name))


class _DoneAwaitable:
    def __init__(self, value=None) -> None:
        self._value = value

    def __await__(self):
        async def _coro():
            return self._value

        return _coro().__await__()


class _FakeServerHandle:
    def __init__(self, server_id: str, log: list) -> None:
        self._server_id = server_id
        self._log = log

    def __getattr__(self, name: str):
        return _FakeRemoteMethod(self._log, self._server_id, name)


def _set_platform(monkeypatch, device, *, available=True):
    platform = SimpleNamespace(device_name=device, is_available=lambda: available)
    monkeypatch.setattr(vllm_weight_transfer, "get_platform", lambda: platform)


@pytest.mark.parametrize("ce_backend,expected", list(VLLM_NATIVE_BACKENDS.items()))
def test_resolve_vllm_weight_transfer_backend_maps_all_native_backends(monkeypatch, ce_backend, expected):
    _set_platform(monkeypatch, "cuda")
    assert resolve_vllm_weight_transfer_backend(ce_backend, {}) == expected
    assert (
        resolve_vllm_weight_transfer_backend(ce_backend, {"weight_transfer_config": {"backend": expected}}) == expected
    )
    assert CheckpointEngineRegistry.get(ce_backend).vllm_backend == expected


def test_resolve_vllm_weight_transfer_backend_passthrough_and_errors():
    assert resolve_vllm_weight_transfer_backend("naive", {}) is None
    assert (
        resolve_vllm_weight_transfer_backend("naive", {"weight_transfer_config": {"backend": "modelexpress"}})
        == "modelexpress"
    )
    with pytest.raises(ValueError, match="vllm_sparse_nccl"):
        resolve_vllm_weight_transfer_backend("delta_sharded", {})
    with pytest.raises(ValueError, match="requires vLLM weight_transfer_config"):
        resolve_vllm_weight_transfer_backend("vllm_nccl", {"weight_transfer_config": {"backend": "ipc"}})
    with pytest.raises(TypeError, match="must be a mapping"):
        resolve_vllm_weight_transfer_backend("vllm_nccl", {"weight_transfer_config": "nccl"})


def test_ray_weight_sync_client_multi_replica_offsets(monkeypatch):
    monkeypatch.setattr("verl.checkpoint_engine.vllm_weight_transfer.ray.get", lambda refs: list(refs))
    log: list = []
    s0 = _FakeServerHandle("r0", log)
    s1 = _FakeServerHandle("r1", log)
    s2 = _FakeServerHandle("r2", log)

    # Asymmetric PD-style world sizes for NCCL / sparse_nccl / nccl_m2n.
    client = VerlRayVLLMWeightSyncClient([s0, s1, s2], [2, 4, 4])
    assert client.total_workers == 10
    client.init_weight_transfer_engine({"master_address": "127.0.0.1", "master_port": 1234, "rank_offset": 1})
    init_calls = [(sid, args[0]["rank_offset"]) for sid, name, args, _ in log if name == "init_weight_transfer_engine"]
    assert init_calls == [("r0", 1), ("r1", 3), ("r2", 7)]

    # Uniform replicas for sharded_rdt inject replica_rank / num_replicas.
    log.clear()
    rdt_client = VerlRayVLLMWeightSyncClient([s0, s1], [4, 4])
    rdt_client.init_weight_transfer_engine({"num_consumers": 8})
    rdt_calls = [
        (sid, args[0]["replica_rank"], args[0]["num_replicas"])
        for sid, name, args, _ in log
        if name == "init_weight_transfer_engine"
    ]
    assert rdt_calls == [("r0", 0, 2), ("r1", 1, 2)]

    # Non-uniform replicas rejected for sharded_rdt.
    with pytest.raises(ValueError, match="uniform world sizes"):
        client.init_weight_transfer_engine({"num_consumers": 10})

    # IPC broadcasts unchanged init_info + full four-phase calls.
    log.clear()
    rdt_client.init_weight_transfer_engine({"packed": True})
    rdt_client.start_weight_update()
    rdt_client.update_weights({"names": ["w"]})
    rdt_client.finish_weight_update("step-1")
    rdt_client.shutdown_weight_transfer_engine()
    assert [name for _, name, _, _ in log] == [
        "init_weight_transfer_engine",
        "init_weight_transfer_engine",
        "start_weight_update",
        "start_weight_update",
        "update_weights",
        "update_weights",
        "finish_weight_update",
        "finish_weight_update",
        "shutdown_weight_transfer_engine",
        "shutdown_weight_transfer_engine",
    ]


def _install_fake_vllm_weight_transfer(monkeypatch):
    @dataclass(frozen=True)
    class _ParamMeta:
        name: str
        dtype: torch.dtype
        shape: tuple[int, ...]
        owners: tuple[int, ...] | None = None
        mesh_shape: tuple[int, ...] | None = None
        placements: tuple | None = None

    @dataclass
    class _SparseWeightPatch:
        name: str
        indices: torch.Tensor
        values: torch.Tensor
        full_shape: tuple[int, ...]

    @dataclass
    class _NCCLTrainerInitInfo:
        backend = "nccl"
        master_address: str
        master_port: int
        world_size: int
        rank: int
        packed: bool = True
        packed_buffer_size_bytes: int = 0
        packed_num_buffers: int = 2
        use_load_plan: bool = False

    class _HCCLTrainerInitInfo(_NCCLTrainerInitInfo):
        backend = "hccl"

    @dataclass
    class _SparseNCCLTrainerInitInfo:
        master_address: str
        master_port: int
        world_size: int
        rank: int

    events: list = []

    class _FakeTrainerEngine:
        def __init__(self, init_info, client, source):
            self.init_info = init_info
            self.client = client
            self.source = source
            self.chunks: list = []
            events.append(("trainer_init", init_info))

        def send_weights(self):
            events.append(("send_weights", self.init_info))

        def send_weight_chunk(self, patches):
            self.chunks.append(list(patches))
            events.append(("send_weight_chunk", len(patches)))

        def shutdown(self):
            events.append(("shutdown", self.init_info))

    class _FakeFactory:
        @classmethod
        def trainer_init(cls, init_info, *, client, source=None):
            return _FakeTrainerEngine(init_info, client, source)

    pkg_vllm = types.ModuleType("vllm")
    pkg_dist = types.ModuleType("vllm.distributed")
    pkg_wt = types.ModuleType("vllm.distributed.weight_transfer")
    pkg_wt.WeightTransferTrainerFactory = _FakeFactory
    mod_base = types.ModuleType("vllm.distributed.weight_transfer.base")
    mod_base.ParamMeta = _ParamMeta
    mod_base.Replicate = type("Replicate", (), {})
    mod_base.Shard = dataclass(type("Shard", (), {"__annotations__": {"dim": int}}))
    mod_nccl = types.ModuleType("vllm.distributed.weight_transfer.nccl_engine")
    mod_nccl.NCCLTrainerInitInfo = _NCCLTrainerInitInfo
    mod_sparse = types.ModuleType("vllm.distributed.weight_transfer.sparse_nccl_engine")
    mod_sparse.SparseNCCLTrainerInitInfo = _SparseNCCLTrainerInitInfo
    mod_sparse.SparseWeightPatch = _SparseWeightPatch

    for name, mod in [
        ("vllm", pkg_vllm),
        ("vllm.distributed", pkg_dist),
        ("vllm.distributed.weight_transfer", pkg_wt),
        ("vllm.distributed.weight_transfer.base", mod_base),
        ("vllm.plugins", SimpleNamespace(load_general_plugins=Mock())),
        ("vllm.distributed.weight_transfer.nccl_engine", mod_nccl),
        (
            "vllm_ascend.distributed.weight_transfer",
            SimpleNamespace(hccl_engine=SimpleNamespace(HCCLTrainerInitInfo=_HCCLTrainerInitInfo)),
        ),
        ("vllm.distributed.weight_transfer.sparse_nccl_engine", mod_sparse),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    return events


def test_engine_weight_source_metadata_and_lora_guard(monkeypatch):
    _install_fake_vllm_weight_transfer(monkeypatch)
    calls = {"full": 0}

    class _FakeEngine:
        def get_per_tensor_param(self, **kwargs):
            calls["full"] += 1
            return iter([("w0", torch.ones(2, 3, dtype=torch.bfloat16))]), None

    source = VerlEngineWeightSource(_FakeEngine())
    m1 = source.metadata
    m2 = source.metadata
    assert m1 is m2
    assert calls["full"] == 1
    assert [(m.name, m.dtype, m.shape) for m in m1] == [("w0", torch.bfloat16, (2, 3))]

    class _LoraEngine:
        def get_per_tensor_param(self, **kwargs):
            return iter([]), {"r": 8}

    with pytest.raises(NotImplementedError, match="unmerged LoRA"):
        _ = VerlEngineWeightSource(_LoraEngine()).metadata


def test_engine_weight_source_local_shard_spec_3tuple(monkeypatch):
    _install_fake_vllm_weight_transfer(monkeypatch)
    spec = SimpleNamespace(full_shape=(2, 3), mesh=None, placements=None)

    class _ShardEngine:
        def get_per_tensor_param_shard(self, **kwargs):
            return iter([("w0", torch.arange(6, dtype=torch.bfloat16), spec)]), None

    source = VerlEngineWeightSource(_ShardEngine(), use_local_shards=True, trainer_world_size=2)
    meta = source.metadata
    assert [(m.name, m.dtype, m.shape, m.owners) for m in meta] == [("w0", torch.bfloat16, (2, 3), (0, 1))]
    items = list(source.iter_local())
    assert len(items) == 1 and items[0][0] == "w0" and tuple(items[0][1].shape) == (2, 3)


@pytest.mark.parametrize("backend,ascend", [("ipc", "npu_ipc"), ("nccl", "hccl")])
@pytest.mark.parametrize("device", ["cuda", "npu", "xpu"])
def test_vllm_backend_selection(monkeypatch, backend, ascend, device):
    key = f"vllm_{backend}"
    expected, other = (ascend, backend) if device == "npu" else (backend, ascend)
    # Ray control processes can resolve configuration without an assigned device.
    _set_platform(monkeypatch, device, available=False)
    assert resolve_vllm_weight_transfer_backend(key) == expected
    with pytest.raises(RuntimeError, match=f"visible {device} device"):
        CheckpointEngineRegistry.new(key, bucket_size=1024)
    with pytest.raises(ValueError, match="requires vLLM weight_transfer_config"):
        resolve_vllm_weight_transfer_backend(key, {"weight_transfer_config": {"backend": other}})

    _set_platform(monkeypatch, device)
    assert CheckpointEngineRegistry.new(key, bucket_size=1024).vllm_backend == expected
    assert CheckpointEngineRegistry.get(key).vllm_backend == VLLM_NATIVE_BACKENDS[key] == backend


def test_non_dense_backends_skip_device_detection(monkeypatch):
    get_platform = Mock()
    monkeypatch.setattr(vllm_weight_transfer, "get_platform", get_platform)
    assert resolve_vllm_weight_transfer_backend("naive") is None
    assert resolve_vllm_weight_transfer_backend("vllm_sparse_nccl") == "sparse_nccl"
    get_platform.assert_not_called()


@pytest.mark.parametrize("device", ["cuda", "npu"])
@pytest.mark.parametrize("backend", ["vllm_ipc", "vllm_nccl"])
def test_three_stage_transfer_preserves_dtype(monkeypatch, device, backend):
    _set_platform(monkeypatch, device)
    for dtype, expected in (("bf16", torch.bfloat16), ("float16", torch.float16), (torch.float32, torch.float32)):
        engine = CheckpointEngineRegistry.new(backend, bucket_size=1024, rollout_dtype=dtype)
        assert engine.rollout_dtype == expected


@pytest.mark.parametrize("device", ["cuda", "npu"])
@pytest.mark.parametrize("backend", ["vllm_ipc", "vllm_nccl"])
def test_three_stage_transfer_checks_exported_weights(monkeypatch, device, backend):
    _set_platform(monkeypatch, device)
    _install_fake_vllm_weight_transfer(monkeypatch)
    monkeypatch.setattr(vllm_weight_transfer, "_build_trainer_init_info", Mock())
    engine = CheckpointEngineRegistry.new(backend, bucket_size=1024)
    engine.configure_targets([_FakeServerHandle("r0", [])], [1])
    weights = [("w0", torch.ones(1, dtype=torch.float16)), ("w1", torch.ones(1, dtype=torch.float32))]
    actor = SimpleNamespace(get_per_tensor_param=lambda **kwargs: (iter(weights), None))
    source = engine._ensure_trainer_engine(actor).source
    assert [meta.dtype for meta in source.metadata] == [torch.float16, torch.float32]
    assert all(tensor is original for (_, tensor), (_, original) in zip(source.iter_full(), weights, strict=True))
    # Cached metadata must not hide a quantized tensor on a later update.
    weights[1] = ("w1", torch.quantize_per_tensor(weights[1][1], 0.1, 0, torch.qint8))
    if device == "cuda":
        assert list(source.iter_full())[1][1] is weights[1][1]
        return
    with pytest.raises(ValueError, match="does not support quantized weights.*w1.*torch.qint8"):
        list(source.iter_full())


@pytest.mark.parametrize("device,backend", [("cuda", "ipc"), ("npu", "npu_ipc")])
def test_vllm_ipc_checkpoint_engine(monkeypatch, device, backend):
    _set_platform(monkeypatch, device)
    events = _install_fake_vllm_weight_transfer(monkeypatch)
    if device == "npu":
        path = "vllm_ascend.distributed.weight_transfer.npu_ipc_engine"
        monkeypatch.setitem(sys.modules, path, SimpleNamespace(NPUIPCTrainerInitInfo=SimpleNamespace))
    else:
        path = "vllm.distributed.weight_transfer.ipc_engine"
        monkeypatch.setitem(sys.modules, path, SimpleNamespace(IPCTrainerInitInfo=SimpleNamespace))

    engine = CheckpointEngineRegistry.new("vllm_ipc", bucket_size=2048 << 20)
    assert engine.is_colocated and engine.vllm_backend == backend
    engine.configure_targets([_FakeServerHandle("r0", [])], [2])
    actor = object()
    for step in (1, 2):
        asyncio.run(engine.send_weights(actor, global_steps=step))
    assert sys.modules["vllm.plugins"].load_general_plugins.call_count == (1 if device == "npu" else 0)
    assert [name for name, _ in events] == ["trainer_init", "send_weights", "send_weights"]
    assert events[0][1] == SimpleNamespace(rank=0, packed=True, packed_buffer_size_bytes=2048 << 20)


def test_vllm_hccl_requires_trainer_api_before_rendezvous(monkeypatch):
    _set_platform(monkeypatch, "npu")
    events = _install_fake_vllm_weight_transfer(monkeypatch)
    # vLLM-Ascend releases/v0.30.0 has the worker API but no HCCL trainer plugin.
    ascend = sys.modules["vllm_ascend.distributed.weight_transfer"]
    ascend.hccl_engine = SimpleNamespace(HCCLWeightTransferInitInfo=SimpleNamespace)
    rendezvous = Mock()
    monkeypatch.setattr(vllm_weight_transfer, "_broadcast_rendezvous_endpoint", rendezvous)

    engine = CheckpointEngineRegistry.new("vllm_nccl", bucket_size=1024)
    engine.configure_targets([_FakeServerHandle("r0", [])], [1])
    with pytest.raises(RuntimeError, match="vllm_nccl.*HCCLTrainerInitInfo.*Upgrade"):
        asyncio.run(engine.send_weights(object(), global_steps=1))
    rendezvous.assert_not_called()
    assert not events


@pytest.mark.parametrize("device,backend", [("cuda", "nccl"), ("npu", "hccl")])
def test_vllm_broadcast_checkpoint_engine_reuse_and_reinit(monkeypatch, device, backend):
    _set_platform(monkeypatch, device)
    events = _install_fake_vllm_weight_transfer(monkeypatch)
    monkeypatch.setattr("verl.checkpoint_engine.vllm_weight_transfer.ray.get", lambda refs: list(refs))
    monkeypatch.setattr(
        "verl.checkpoint_engine.vllm_weight_transfer._broadcast_rendezvous_endpoint",
        lambda rank: ("127.0.0.1", 29500),
    )

    class _FakeActorEngine:
        def get_per_tensor_param(self, **kwargs):
            return iter([("w", torch.zeros(2, 2, dtype=torch.bfloat16))]), None

    log: list = []
    s0 = _FakeServerHandle("r0", log)
    s1 = _FakeServerHandle("r1", log)
    if backend == "hccl":
        with pytest.raises(ValueError, match="use_load_plan=True"):
            CheckpointEngineRegistry.new("vllm_nccl", bucket_size=1024, use_load_plan=True)
    ce = CheckpointEngineRegistry.new(
        "vllm_nccl", bucket_size=64 << 20, is_master=True, packed_num_buffers=3, use_load_plan=device == "cuda"
    )
    assert not ce.is_colocated and ce.vllm_backend == backend

    # First two syncs against the same target reuse trainer_init.
    ce.configure_targets([s0], [4])
    asyncio.run(ce.send_weights(_FakeActorEngine(), global_steps=1))
    ce.configure_targets([s0], [4])
    asyncio.run(ce.send_weights(_FakeActorEngine(), global_steps=2))
    assert sys.modules["vllm.plugins"].load_general_plugins.call_count == (1 if device == "npu" else 0)
    assert [e[0] for e in events] == ["trainer_init", "send_weights", "send_weights"]
    init_info = events[0][1]
    assert init_info.backend == backend
    assert (init_info.master_address, init_info.master_port, init_info.rank) == ("127.0.0.1", 29500, 0)
    assert init_info.world_size == 5
    assert init_info.packed and init_info.packed_buffer_size_bytes == 64 << 20
    assert init_info.packed_num_buffers == 3
    assert init_info.use_load_plan == (device == "cuda")

    # Adding a replica triggers shutdown + fresh trainer_init.
    ce.configure_targets([s0, s1], [4, 4])
    asyncio.run(ce.send_weights(_FakeActorEngine(), global_steps=3))
    assert [e[0] for e in events] == [
        "trainer_init",
        "send_weights",
        "send_weights",
        "shutdown",
        "trainer_init",
        "send_weights",
    ]
    assert events[-2][1].world_size == 9
    assert ("r0", "shutdown_weight_transfer_engine", (), {}) in log


def test_vllm_sparse_nccl_seed_steady_and_empty_delta(monkeypatch):
    events = _install_fake_vllm_weight_transfer(monkeypatch)
    monkeypatch.setattr("verl.checkpoint_engine.vllm_weight_transfer.ray.get", lambda refs: list(refs))
    monkeypatch.setattr(
        "verl.checkpoint_engine.vllm_weight_transfer._broadcast_rendezvous_endpoint",
        lambda rank: ("127.0.0.1", 29501),
    )

    class _FakeDeltaActorEngine:
        def __init__(self):
            self.primed = 0
            self.delta_batches: list = []

        def get_per_tensor_param(self, **kwargs):
            return iter(
                [
                    ("w0", torch.arange(4, dtype=torch.float32).reshape(2, 2)),
                    ("int_buf", torch.arange(2, dtype=torch.int64)),
                ]
            ), None

        def prime_delta_snapshots(self):
            self.primed += 1

        def get_per_tensor_param_delta_shard(self):
            return iter(self.delta_batches), None

    log: list = []
    s0 = _FakeServerHandle("r0", log)
    actor_engine = _FakeDeltaActorEngine()
    ce = CheckpointEngineRegistry.new("vllm_sparse_nccl", bucket_size=64 << 20, is_master=True)
    ce.configure_targets([s0], [2])

    # Step 0: dense seed via SparseWeightPatch + prime_delta_snapshots.
    m0 = asyncio.run(ce.send_weights(actor_engine, global_steps=0))
    assert actor_engine.primed == 1
    assert m0["checkpoint_engine/changed_ratio"] == 1.0
    assert m0["checkpoint_engine/changed_elems"] == 4.0
    assert [name for _, name, _, _ in log] == ["start_weight_update", "finish_weight_update"]
    assert len(ce._trainer_engine.chunks) == 1
    assert ce._trainer_engine.chunks[0][0].name == "w0"
    assert torch.equal(ce._trainer_engine.chunks[0][0].indices, torch.tensor([0, 1, 2, 3], dtype=torch.int32))

    # Step 1: steady sparse delta with 2 changed entries.
    log.clear()
    actor_engine.delta_batches = [
        (
            [("w0", (2, 2))],
            "bfloat16",
            torch.tensor([2], dtype=torch.int64),
            torch.tensor([1, 3], dtype=torch.int32),
            torch.tensor([9.0, 10.0], dtype=torch.bfloat16),
            None,
        )
    ]
    m1 = asyncio.run(ce.send_weights(actor_engine, global_steps=1))
    assert m1["checkpoint_engine/changed_ratio"] == pytest.approx(0.5)
    assert m1["checkpoint_engine/changed_elems"] == 2.0
    assert [name for _, name, _, _ in log] == ["start_weight_update", "finish_weight_update"]
    assert len(ce._trainer_engine.chunks) == 2
    assert torch.equal(ce._trainer_engine.chunks[1][0].indices, torch.tensor([1, 3], dtype=torch.int32))

    # Step 2: zero changed entries skips start/finish entirely.
    log.clear()
    actor_engine.delta_batches = [
        (
            [("w0", (2, 2))],
            "bfloat16",
            torch.tensor([0], dtype=torch.int64),
            torch.empty(0, dtype=torch.int32),
            torch.empty(0, dtype=torch.bfloat16),
            None,
        )
    ]
    m2 = asyncio.run(ce.send_weights(actor_engine, global_steps=2))
    assert m2["checkpoint_engine/changed_elems"] == 0.0
    assert log == []
    assert any(e[0] == "trainer_init" for e in events)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("projection", ["gate_up_proj", "down_proj"])
def test_sparse_nccl_large_expert_seed_and_delta(monkeypatch, projection, transpose):
    from verl.checkpoint_engine import vllm_weight_transfer as wt

    _install_fake_vllm_weight_transfer(monkeypatch)
    monkeypatch.setattr(wt, "_SPARSE_INDEX_LIMIT", 32)
    name = f"model.layers.0.mlp.experts.{projection}"
    shape = (2, 8, 6) if projection == "gate_up_proj" else (2, 6, 4)
    ref = torch.arange(torch.Size(shape).numel(), dtype=torch.bfloat16).reshape(shape)
    hf = ref.transpose(1, 2).contiguous() if transpose else ref
    indices = torch.arange(hf.numel(), dtype=torch.int64)[1::3].flip(0)
    values = hf.flatten()[indices] + 100
    row = ([(name, tuple(hf.shape))], "bfloat16", torch.tensor([indices.numel()]), indices, values, None)
    actor = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=6))),
        get_per_tensor_param=lambda **kw: (iter([(name, hf)]), None),
        prime_delta_snapshots=lambda: None,
        get_per_tensor_param_delta_shard=lambda: (iter([row]), None),
    )
    ce = CheckpointEngineRegistry.new("vllm_sparse_nccl", bucket_size=1024, is_master=True)
    ce._client = SimpleNamespace(start_weight_update=lambda: None, finish_weight_update=lambda: None)
    got = {}

    def apply(patches):
        for p in patches:
            assert p.indices.dtype == torch.int32
            dest = got.setdefault(p.name, torch.full(p.full_shape, float("nan"), dtype=torch.bfloat16))
            dest.view(-1).index_copy_(0, p.indices.long(), p.values)

    for step in range(2):
        ce._send_sparse_weights(actor, SimpleNamespace(send_weight_chunk=apply))
        if step:
            hf.view(-1)[indices] = values
        expected = hf.transpose(1, 2) if transpose else hf
        for expert, weight in enumerate(expected):
            prefix = f"model.layers.0.mlp.experts.{expert}."
            if projection == "down_proj":
                assert torch.equal(got[prefix + "down_proj.weight"], weight)
            else:
                gate, up = weight.chunk(2)
                assert torch.equal(got[prefix + "gate_proj.weight"], gate)
                assert torch.equal(got[prefix + "up_proj.weight"], up)


def test_sparse_nccl_rebases_actual_int64_expert_index():
    from verl.checkpoint_engine.vllm_weight_transfer import _large_expert_layout, _split_large_expert_delta

    shape = (256, 4096, 4096)
    key = "model.layers.0.mlp.experts.gate_up_proj"
    parts, transpose = _large_expert_layout(key, shape, torch.bfloat16, SimpleNamespace(hidden_size=4096))
    idx = torch.tensor([4_278_190_090, 2**32 - 1])
    patches = list(_split_large_expert_delta(parts, transpose, shape, idx, torch.ones(2)))
    assert [(name, pos.item()) for name, _, pos, _ in patches] == [
        ("model.layers.0.mlp.experts.255.gate_proj.weight", 10),
        ("model.layers.0.mlp.experts.255.up_proj.weight", 2048 * 4096 - 1),
    ]
    with pytest.raises(ValueError, match="cannot split"):
        _large_expert_layout("embed.weight", (2**20, 4096), torch.bfloat16, None)


class _FakeActorWG:
    def __init__(self, trace: list, world_size: int = 2) -> None:
        self.world_size = world_size
        self._trace = trace

    def execute_checkpoint_engine(self, method, **kwargs):
        self._trace.append(("actor.exec", method[0], kwargs))
        return [_DoneAwaitable(None) for _ in range(self.world_size)]

    def update_weights(self, global_steps=None, mode="auto"):
        self._trace.append(("actor.update_weights", mode, global_steps))
        return [_DoneAwaitable({"checkpoint_engine/sync_time_s": 0.1}) for _ in range(self.world_size)]


class _FakeReplica:
    def __init__(self, trace: list, server_log: list, name: str, world_size: int, pd: bool = False) -> None:
        self._trace = trace
        self.world_size = world_size
        self.config = SimpleNamespace(free_cache_engine=True, external_kv_cache_invalidation="reset")
        self.workers = [SimpleNamespace(name=f"{name}_w{index}") for index in range(world_size)]
        self.servers = [_FakeServerHandle(f"{name}_s0", server_log)]
        self._pd = pd
        if pd:
            self.servers.append(_FakeServerHandle(f"{name}_d0", server_log))

    def get_weight_transfer_targets(self):
        if self._pd:
            return [(self.servers[0], 2), (self.servers[1], 4)]
        return [(self.servers[0], self.world_size)]

    async def abort_all_requests(self, reject_request: bool = False):
        self._trace.append("replica.abort")

    async def release_kv_cache(self):
        self._trace.append("replica.release_kv")

    async def resume_kv_cache(self):
        self._trace.append("replica.resume_kv")

    async def resume_generation(self):
        self._trace.append("replica.resume_gen")


class _FakePoolManager:
    """Stands in for the LLMServerManager actor. It records every RPC and, like the actor, runs
    the pool calls on the replicas it holds; the targets come from the real collector."""

    REPLICA_METHODS = {
        "sleep_pool": "sleep",
        "wake_up_pool": "wake_up",
        "abort_pool": "abort_all_requests",
        "resume_generation_pool": "resume_generation",
        "release_kv_cache_pool": "release_kv_cache",
        "resume_kv_cache_pool": "resume_kv_cache",
    }

    def __init__(self, replicas: list) -> None:
        self.replicas = replicas
        self.calls: list[tuple[str, str, dict]] = []

    def __getattr__(self, method: str):
        if method == "get_pool_weight_transfer_targets":

            def remote(name):
                self.calls.append((method, name, {}))
                return _DoneAwaitable(collect_rollout_pool_targets(self.replicas))

        elif method in self.REPLICA_METHODS:

            def remote(name, **kwargs):
                self.calls.append((method, name, kwargs))
                replica_method = self.REPLICA_METHODS[method]
                return asyncio.gather(*[getattr(replica, replica_method)(**kwargs) for replica in self.replicas])

        else:
            raise AttributeError(method)
        return SimpleNamespace(remote=remote)


def test_checkpoint_engine_manager_vllm_native_colocated_and_disaggregated():
    # 1. Colocated vllm_ipc lifecycle.
    trace, server_log = [], []
    mgr_ipc = CheckpointEngineManager(
        config=CheckpointEngineConfig(backend="vllm_ipc"),
        actor_wg=_FakeActorWG(trace),
        replicas=[_FakeReplica(trace, server_log, "r0", 2)],
    )
    try:
        metrics = mgr_ipc.update_weights(global_steps=7)
        assert metrics == {"checkpoint_engine/sync_time_s": 0.1}
        assert [t[0] for t in trace] == ["actor.exec", "actor.update_weights", "actor.exec"]
        assert [(name, kwargs) for _, name, _, kwargs in server_log] == [
            ("wake_up", {"tags": ["weights"]}),
            ("clear_kv_cache", {}),
            ("set_global_steps", {}),
            ("wake_up", {"tags": ["kv_cache"]}),
        ]
    finally:
        mgr_ipc.close()

    # 2. Disaggregated vllm_nccl lifecycle (with PD multi-target replica).
    trace, server_log = [], []
    mgr_nccl = CheckpointEngineManager(
        config=CheckpointEngineConfig(backend="vllm_nccl"),
        actor_wg=_FakeActorWG(trace),
        replicas=[_FakeReplica(trace, server_log, "r0", 6, pd=True)],
    )
    try:
        metrics = mgr_nccl.update_weights(global_steps=9)
        assert metrics == {"checkpoint_engine/sync_time_s": 0.1}
        assert trace[0:2] == ["replica.abort", "replica.release_kv"]
        assert trace[2][0:2] == ("actor.exec", "configure_targets")
        assert trace[2][2]["replica_world_sizes"][0] == [2, 4]
        assert trace[3] == ("actor.update_weights", "vllm_nccl", 9)
        assert trace[4][0:2] == ("actor.exec", "finalize")
        assert trace[5:7] == ["replica.resume_kv", "replica.resume_gen"]
        assert [name for _, name, _, _ in server_log] == [
            "clear_kv_cache",
            "clear_kv_cache",
            "set_global_steps",
            "set_global_steps",
        ]
    finally:
        mgr_nccl.close()


def test_rollout_pool_handle_sends_each_call_to_the_pool():
    """Every method of the trainer-side handle is one remote call on the pool, with the flags
    it was given."""
    pool = _FakePoolManager([])
    handle = RolloutPoolHandle(pool, "hybrid")

    asyncio.run(handle.sleep())
    asyncio.run(handle.wake_up())
    asyncio.run(handle.abort_all_requests(reject_request=True))
    asyncio.run(handle.resume_generation())
    asyncio.run(handle.release_kv_cache())
    asyncio.run(handle.resume_kv_cache())
    assert asyncio.run(handle.weight_transfer_targets()) == RolloutPoolTargets([], [], [], [], False)

    assert pool.calls == [
        ("sleep_pool", "hybrid", {}),
        ("wake_up_pool", "hybrid", {}),
        ("abort_pool", "hybrid", {"reject_request": True}),
        ("resume_generation_pool", "hybrid", {}),
        ("release_kv_cache_pool", "hybrid", {}),
        ("resume_kv_cache_pool", "hybrid", {}),
        ("get_pool_weight_transfer_targets", "hybrid", {}),
    ]


def test_pool_manager_forwards_the_abort_flag_to_the_pool():
    """Aborting through the manager reaches the pool with its flag: a pool that is about to
    sleep rejects late requests instead of parking them."""
    pool = _FakePoolManager([])
    manager = CheckpointEngineManager(
        config=CheckpointEngineConfig(backend="vllm_nccl"),
        actor_wg=_FakeActorWG([]),
        rollout=RolloutPoolHandle(pool, "hybrid"),
    )
    try:
        manager.abort_replicas(reject_request=True)
        manager.abort_replicas()
    finally:
        manager.close()

    assert pool.calls == [
        ("abort_pool", "hybrid", {"reject_request": True}),
        ("abort_pool", "hybrid", {"reject_request": False}),
    ]


@pytest.mark.parametrize("backend", ["vllm_ipc", "vllm_nccl"])
def test_checkpoint_engine_manager_vllm_native_through_a_pool_handle(backend):
    """A manager that works on a pool asks the actor for the rollout targets before the update
    and drives abort, release and resume through the actor, which applies them to the replicas
    it holds: the rollout side sees the same sequence as with a replica list."""
    colocated = backend == "vllm_ipc"
    trace, server_log = [], []
    replica = _FakeReplica(trace, server_log, "r0", 2, pd=not colocated)
    pool = _FakePoolManager([replica])
    manager = CheckpointEngineManager(
        config=CheckpointEngineConfig(backend=backend),
        actor_wg=_FakeActorWG(trace),
        rollout=RolloutPoolHandle(pool, "hybrid"),
    )
    try:
        metrics = manager.update_weights(global_steps=7)
    finally:
        manager.close()

    assert metrics == {"checkpoint_engine/sync_time_s": 0.1}
    handles, world_sizes = ([replica.servers[0]], [2]) if colocated else (replica.servers[:2], [2, 4])
    pool_calls = [("get_pool_weight_transfer_targets", "hybrid", {})]
    replica_trace = []
    server_calls = [("clear_kv_cache", {})] * len(replica.servers)
    server_calls += [("set_global_steps", {})] * len(replica.servers)
    if colocated:
        server_calls = [("wake_up", {"tags": ["weights"]}), *server_calls, ("wake_up", {"tags": ["kv_cache"]})]
    else:
        pool_calls += [
            ("abort_pool", "hybrid", {"reject_request": False}),
            ("release_kv_cache_pool", "hybrid", {}),
            ("resume_kv_cache_pool", "hybrid", {}),
            ("resume_generation_pool", "hybrid", {}),
        ]
        replica_trace = ["replica.abort", "replica.release_kv", "replica.resume_kv", "replica.resume_gen"]

    assert pool.calls == pool_calls
    configure = {"server_handles": [handles] * 2, "replica_world_sizes": [world_sizes] * 2}
    assert trace == [
        *replica_trace[:2],
        ("actor.exec", "configure_targets", configure),
        ("actor.update_weights", backend, 7),
        ("actor.exec", "finalize", {}),
        *replica_trace[2:],
    ]
    assert [(name, kwargs) for _, name, _, kwargs in server_log] == server_calls


def test_pool_manager_refuses_an_update_without_global_steps_when_a_replica_salts_its_cache():
    """The requirement is read from the pool: one replica that tells weight versions apart by
    ``global_steps`` makes the manager refuse an update that carries none, before the pool is touched."""
    replica = _FakeReplica([], [], "r0", 2)
    replica.config.external_kv_cache_invalidation = "salt"
    pool = _FakePoolManager([replica])
    trace = []
    manager = CheckpointEngineManager(
        config=CheckpointEngineConfig(backend="vllm_nccl"),
        actor_wg=_FakeActorWG(trace),
        rollout=RolloutPoolHandle(pool, "hybrid"),
    )
    try:
        with pytest.raises(ValueError, match="requires global_steps"):
            manager.update_weights()
    finally:
        manager.close()

    assert pool.calls == [("get_pool_weight_transfer_targets", "hybrid", {})]
    assert trace == []


def test_collect_rollout_pool_targets_sums_up_the_replicas():
    """The rollout-side actors of a pool come in replica order: every worker, every transfer
    target with its world size (both PD roles), the engines to wake and whether
    ``global_steps`` are required."""
    plain = _FakeReplica([], [], "r0", 2)
    pd = _FakeReplica([], [], "r1", 6, pd=True)
    pd.config.free_cache_engine = False

    targets = collect_rollout_pool_targets([plain, pd])

    assert targets.worker_handles == plain.workers + pd.workers
    assert targets.server_handles == [plain.servers[0], *pd.servers[:2]]
    assert targets.replica_world_sizes == [2, 2, 4]
    assert targets.wake_server_handles == [plain.servers[0]]
    assert targets.requires_global_steps is False

    pd.config.external_kv_cache_invalidation = "salt"
    assert collect_rollout_pool_targets([plain, pd]).requires_global_steps is True


def _load_vllm_async_server_with_stubs(monkeypatch):
    """Import vllm_async_server, stubbing vllm only in CPU-only environments without vllm."""
    try:
        import vllm  # noqa: F401

        from verl.workers.rollout.vllm import vllm_async_server

        return vllm_async_server
    except ImportError:
        pass

    import importlib.util
    from pathlib import Path

    stub_names = [
        "vllm",
        "vllm.entrypoints",
        "vllm.entrypoints.cli",
        "vllm.entrypoints.cli.serve",
        "vllm.entrypoints.openai",
        "vllm.entrypoints.openai.api_server",
        "vllm.entrypoints.openai.parser",
        "vllm.entrypoints.openai.parser.harmony_utils",
        "vllm.engine",
        "vllm.engine.arg_utils",
        "vllm.inputs",
        "vllm.lora",
        "vllm.lora.request",
        "vllm.outputs",
        "vllm.sampling_params",
        "vllm.usage",
        "vllm.usage.usage_lib",
        "vllm.utils",
        "vllm.utils.argparse_utils",
        "vllm.v1",
        "vllm.v1.engine",
        "vllm.v1.engine.async_llm",
        "vllm.v1.engine.exceptions",
        "vllm.v1.metrics",
        "vllm.v1.metrics.loggers",
        "verl.workers.rollout.vllm",
        "verl.workers.rollout.vllm.utils",
        "verl.workers.rollout.vllm.utils.vllm_utils",
    ]
    for name in stub_names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["vllm"].__version__ = "0.34.0"
    sys.modules["vllm"].SamplingParams = object
    sys.modules["vllm.engine.arg_utils"].AsyncEngineArgs = object
    sys.modules["vllm.entrypoints.cli.serve"].run_headless = lambda *a, **k: None
    sys.modules["vllm.entrypoints.openai.api_server"].build_app = lambda *a, **k: None
    sys.modules["vllm.entrypoints.openai.api_server"].init_app_state = lambda *a, **k: None
    sys.modules["vllm.entrypoints.openai.parser.harmony_utils"].get_encoding = lambda *a, **k: None
    sys.modules["vllm.inputs"].TokensPrompt = object
    sys.modules["vllm.lora.request"].LoRARequest = object
    sys.modules["vllm.outputs"].STREAM_FINISHED = None
    sys.modules["vllm.outputs"].RequestOutput = object
    sys.modules["vllm.sampling_params"].RequestOutputKind = SimpleNamespace(CUMULATIVE=0, DELTA=1, FINAL_ONLY=2)
    sys.modules["vllm.usage.usage_lib"].UsageContext = object
    sys.modules["vllm.utils.argparse_utils"].FlexibleArgumentParser = object
    sys.modules["vllm.v1.engine.async_llm"].AsyncLLM = object
    sys.modules["vllm.v1.engine.exceptions"].EngineDeadError = RuntimeError
    sys.modules["vllm.v1.metrics.loggers"].PrometheusStatLogger = object
    fake_utils = sys.modules["verl.workers.rollout.vllm.utils.vllm_utils"]
    for attr, val in [
        ("VLLM_LORA_INT_ID", 123),
        ("VLLM_LORA_NAME", "123"),
        ("VLLM_LORA_PATH", "p"),
        ("SuppressSignalInThread", object),
        ("build_cli_args_from_config", lambda cfg: []),
        ("build_mtp_speculative_config", lambda *a, **k: {}),
        ("extract_prompt_logprobs", lambda *a, **k: None),
        ("get_vision_placeholder_token_ids", lambda p: []),
        ("get_vllm_max_lora_rank", lambda r: r),
    ]:
        setattr(fake_utils, attr, val)

    repo_root = Path(__file__).resolve().parents[2]
    path = repo_root / "verl" / "workers" / "rollout" / "vllm" / "vllm_async_server.py"
    # Keep lightweight submodules importable from the stub package.
    sys.modules["verl.workers.rollout.vllm"].__path__ = [str(path.parent)]
    sys.modules["verl.workers.rollout.vllm.utils"].__path__ = [str(path.parent / "utils")]
    spec = importlib.util.spec_from_file_location("_test_vllm_async_server", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "device,key,expected",
    [
        ("cuda", "vllm_ipc", "ipc"),
        ("npu", "vllm_ipc", "npu_ipc"),
        ("cuda", "vllm_nccl", "nccl"),
        ("npu", "vllm_nccl", "hccl"),
    ],
)
def test_vllm_server_dense_backends(monkeypatch, device, key, expected):
    mod = _load_vllm_async_server_with_stubs(monkeypatch)
    _set_platform(monkeypatch, device)
    npu_available = Mock(return_value=device == "npu")
    monkeypatch.setattr(mod, "is_torch_npu_available", npu_available)
    server = object.__new__(mod.vLLMHttpServer)
    server.config = SimpleNamespace(
        checkpoint_engine=SimpleNamespace(backend=key), dtype="bfloat16", quantization=SimpleNamespace(enabled=False)
    )
    server.model_config = SimpleNamespace(hf_config=SimpleNamespace())
    for name in ("VLLM_RELOAD_MODE", "VLLM_ALLOW_INSECURE_SERIALIZATION"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    kwargs = {}
    server._preprocess_engine_kwargs(kwargs)
    npu_available.assert_called_once_with(check_device=False)
    assert kwargs["weight_transfer_config"] == {"backend": expected}
    assert os.getenv("VLLM_ALLOW_INSECURE_SERIALIZATION") == ("1" if key == "vllm_ipc" else None)
    assert os.getenv("VLLM_RELOAD_MODE") == ("direct" if device == "cuda" else None)
    assert kwargs.get("additional_config", {}) == ({"rl_config": {"enabled": True}} if device == "npu" else {})

    override = {"dtype": "float16"}
    server._preprocess_engine_kwargs(override)
    assert override["dtype"] == "float16"
    server.config.dtype = "float32"
    server._preprocess_engine_kwargs({})
    server.config.dtype = "bfloat16"

    def quantization_check():
        if device == "npu":
            return pytest.raises(ValueError, match="three-stage.*Ascend.*does not support quantized weights")
        return nullcontext()

    fp8 = {"quantization_config": {"quant_method": "fp8"}}
    server._preprocess_engine_kwargs({"hf_overrides": {"max_position_embeddings": 4096}})
    for kwargs in (
        {"quantization": "fp8"},
        {"hf_overrides": fp8},
        {"hf_overrides": {"text_config": fp8}},
        {"hf-overrides": '{"quantization_config": {"quant_method": "fp8"}}'},
    ):
        with quantization_check():
            server._preprocess_engine_kwargs(kwargs)
    server.config.quantization.enabled = True
    with quantization_check():
        server._preprocess_engine_kwargs({})
    server.config.quantization.enabled = False
    server.model_config.hf_config = SimpleNamespace(**fp8)
    with quantization_check():
        server._preprocess_engine_kwargs({})
    server.model_config.hf_config = SimpleNamespace(text_config=server.model_config.hf_config)
    with quantization_check():
        server._preprocess_engine_kwargs({"weight_transfer_config": {"backend": expected}})
    # An explicit receiver does not change the naive sender's update path.
    server.config.checkpoint_engine.backend = "naive"
    server._preprocess_engine_kwargs({"weight_transfer_config": {"backend": expected}, "quantization": "fp8"})

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "0")
    explicit = {"weight_transfer_config": {"backend": expected}}
    if key == "vllm_ipc":
        with pytest.raises(ValueError, match="VLLM_ALLOW_INSECURE_SERIALIZATION=1"):
            server._preprocess_engine_kwargs(explicit)
    else:
        server._preprocess_engine_kwargs(explicit)
    assert os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] == "0"


def test_ipc_serialization_respects_job_and_actor_env(monkeypatch):
    mod = _load_vllm_async_server_with_stubs(monkeypatch)
    key = "VLLM_ALLOW_INSECURE_SERIALIZATION"
    monkeypatch.delenv(key, raising=False)
    actor_env = {}
    mod._configure_ipc_serialization(actor_env)
    assert actor_env == {key: "1"}
    assert key not in os.environ

    actor_env = {key: "0"}
    with pytest.raises(ValueError, match=key):
        mod._configure_ipc_serialization(actor_env)
    assert actor_env[key] == "0"

    monkeypatch.setenv(key, "0")
    actor_env = {}
    with pytest.raises(ValueError, match=key):
        mod._configure_ipc_serialization(actor_env)
    assert key not in actor_env


def test_vllm_server_preprocess_engine_kwargs_and_sleep_level(monkeypatch):
    mod = _load_vllm_async_server_with_stubs(monkeypatch)
    _set_platform(monkeypatch, "cuda")
    monkeypatch.setattr(mod, "is_torch_npu_available", lambda check_device=False: False)

    def _make_server(ce_backend: str, engine_kwargs_vllm: dict | None = None):
        server = object.__new__(mod.vLLMHttpServer)
        cfg_dict = {"engine_kwargs": {"vllm": engine_kwargs_vllm or {}}}
        server.config = SimpleNamespace(
            checkpoint_engine=SimpleNamespace(backend=ce_backend),
            quantization=SimpleNamespace(enabled=False),
            mtp=None,
            get=lambda k, default=None: cfg_dict.get(k, default),
        )
        server.model_config = SimpleNamespace(lora_rank=0, lora={}, hf_config=SimpleNamespace())
        return server

    # Ensure monkeypatch always restores VLLM_RELOAD_MODE and VLLM_ALLOW_INSECURE_SERIALIZATION after this test.
    monkeypatch.setenv("VLLM_RELOAD_MODE", "")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "")

    # Online quantization and LoRA leave VLLM_RELOAD_MODE unset (direct reload refuses them).
    monkeypatch.delenv("VLLM_RELOAD_MODE", raising=False)
    ek = {"quantization": "nvfp4_per_token"}
    _make_server("naive")._preprocess_engine_kwargs(ek)
    _make_server("naive")._preprocess_engine_kwargs({**ek, "weight_transfer_config": {"backend": "modelexpress"}})
    assert "VLLM_RELOAD_MODE" not in os.environ

    monkeypatch.delenv("VLLM_RELOAD_MODE", raising=False)
    lora_srv = _make_server("naive")
    lora_srv.model_config = SimpleNamespace(lora_rank=8, lora={"rank": 8, "merge": False})
    lora_srv._preprocess_engine_kwargs({})
    assert "VLLM_RELOAD_MODE" not in os.environ

    # vllm_sharded_rdt sets distributed_executor_backend=ray and leaves VLLM_RELOAD_MODE unset.
    monkeypatch.delenv("VLLM_RELOAD_MODE", raising=False)
    ek = {}
    _make_server("vllm_sharded_rdt")._preprocess_engine_kwargs(ek)
    assert ek["weight_transfer_config"] == {"backend": "sharded_rdt"}
    assert ek["distributed_executor_backend"] == "ray"
    assert "VLLM_RELOAD_MODE" not in os.environ

    with pytest.raises(ValueError, match="distributed_executor_backend='ray'"):
        _make_server("vllm_sharded_rdt")._preprocess_engine_kwargs({"distributed_executor_backend": "mp"})

    # vllm_sparse_nccl uses sleep level 1 so live weights survive KV cache release.
    assert _make_server("vllm_sparse_nccl")._resolve_sleep_level() == 1
    assert _make_server("vllm_nccl")._resolve_sleep_level() == 2

    # delta_sharded on standalone vLLM fails fast with a pointer to vllm_sparse_nccl,
    # while HYBRID mode (which forces naive) stays unaffected.
    with pytest.raises(ValueError, match="vllm_sparse_nccl"):
        _make_server("delta_sharded")._preprocess_engine_kwargs({})
    hybrid_server = _make_server("delta_sharded")
    hybrid_server.rollout_mode = mod.RolloutMode.HYBRID
    hybrid_server._preprocess_engine_kwargs({})

    # sharded_nixl keeps direct reload and rejects dynamically rebalanced expert ownership.
    monkeypatch.delenv("VLLM_RELOAD_MODE", raising=False)
    ek = {}
    _make_server("sharded_nixl")._preprocess_engine_kwargs(ek)
    assert "weight_transfer_config" not in ek
    assert os.environ.get("VLLM_RELOAD_MODE") == "direct"
    for key in ("enable_eplb", "enable-eplb"):
        with pytest.raises(NotImplementedError, match="EPLB"):
            _make_server("sharded_nixl")._preprocess_engine_kwargs({key: True})


def test_vllm_pd_replica_lifecycle_fans_out_to_all_servers(monkeypatch):
    import importlib.util
    from pathlib import Path

    async_mod = _load_vllm_async_server_with_stubs(monkeypatch)
    monkeypatch.setitem(sys.modules, "verl.workers.rollout.vllm.vllm_async_server", async_mod)
    repo_root = Path(__file__).resolve().parents[2]
    pd_path = repo_root / "verl" / "workers" / "rollout" / "vllm" / "vllm_pd_replica.py"
    spec = importlib.util.spec_from_file_location("_test_vllm_pd_replica", pd_path)
    pd_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pd_mod)

    log: list = []
    p0 = _FakeServerHandle("p0", log)
    d0 = _FakeServerHandle("d0", log)
    d1 = _FakeServerHandle("d1", log)
    replica = object.__new__(pd_mod.vLLMPDReplica)
    monkeypatch.setattr(pd_mod, "get_device_name", lambda: "cuda")
    replica.config = SimpleNamespace(disaggregation=SimpleNamespace(transfer_backend="nixl"))
    replica._prefill_servers = [p0]
    replica._decode_servers = [d0, d1]
    replica.servers = [p0, d0, d1]
    replica._prefill_tp = 1
    replica._decode_tp = 2

    assert replica.get_weight_transfer_targets() == [(p0, 1), (d0, 2), (d1, 2)]

    asyncio.run(replica.resume_generation())
    assert [(sid, name) for sid, name, _, _ in log] == [
        ("p0", "resume_engine_generation"),
        ("d0", "resume_engine_generation"),
        ("d1", "resume_engine_generation"),
        ("p0", "open_submission_gate"),
        ("d0", "open_submission_gate"),
        ("d1", "open_submission_gate"),
    ]

    log.clear()
    asyncio.run(replica.sleep())
    assert [(sid, name) for sid, name, _, _ in log] == [
        ("p0", "wait_for_requests_to_drain"),
        ("d0", "wait_for_requests_to_drain"),
        ("d1", "wait_for_requests_to_drain"),
        ("p0", "sleep"),
        ("d0", "sleep"),
        ("d1", "sleep"),
    ]

    log.clear()
    asyncio.run(replica.release_kv_cache())
    assert [(sid, name) for sid, name, _, _ in log] == [
        ("p0", "wait_for_requests_to_drain"),
        ("d0", "wait_for_requests_to_drain"),
        ("d1", "wait_for_requests_to_drain"),
        ("p0", "release_kv_cache"),
        ("d0", "release_kv_cache"),
        ("d1", "release_kv_cache"),
    ]


def test_set_default_vllm_quantization_backends_respects_deep_gemm_exclusion(monkeypatch):
    import importlib.util
    from pathlib import Path

    # Load quant_patch.py by path so this test does not import vllm on CPU-only CI.
    path = Path(__file__).resolve().parents[2] / "verl" / "workers" / "rollout" / "vllm" / "patch" / "quant_patch.py"
    spec = importlib.util.spec_from_file_location("_test_vllm_quant_patch", path)
    vllm_quant_utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vllm_quant_utils)

    fp8_cfg = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    monkeypatch.setattr(vllm_quant_utils, "_is_hopper", lambda: False)

    # Normal models default to deep_gemm.
    monkeypatch.setattr(vllm_quant_utils, "_should_auto_disable_deep_gemm", lambda hf_config: False)
    ek: dict = {}
    vllm_quant_utils.set_default_vllm_quantization_backends(fp8_cfg, ek, hf_config=SimpleNamespace(model_type="qwen3"))
    assert ek == {"linear_backend": "deep_gemm", "moe_backend": "deep_gemm"}

    # Models where vLLM auto-disables DeepGEMM on Blackwell (e.g. qwen3_5_moe_text) stay unset.
    monkeypatch.setattr(vllm_quant_utils, "_should_auto_disable_deep_gemm", lambda hf_config: True)
    ek_excluded: dict = {}
    vllm_quant_utils.set_default_vllm_quantization_backends(
        fp8_cfg, ek_excluded, hf_config=SimpleNamespace(text_config=SimpleNamespace(model_type="qwen3_5_moe_text"))
    )
    assert ek_excluded == {}
