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
"""CPU unit tests for NCCL communicator suspend/resume orchestration."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from verl.checkpoint_engine.base import CheckpointEngineManager, RolloutPoolHandle
from verl.utils.distributed.nccl_suspend import ResumeResult, SuspendResult, log_aggregate_summary
from verl.workers.config import CheckpointEngineConfig
from verl.workers.rollout.replica import RolloutMode, RolloutPoolTargets


class _FakeActorWG:
    def __init__(self, trace: list, *, inline_suspend: bool = False):
        self.trace = trace
        self.world_size = 2
        self.inline_suspend = inline_suspend

    def execute_checkpoint_engine(self, methods, **kwargs):
        self.trace.append(("actor.exec", methods[0]))

        async def _done():
            return None

        return [_done() for _ in range(self.world_size)]

    def update_weights(self, global_steps=None, mode=None):
        self.trace.append(("actor.update_weights", mode, global_steps))

        async def _done():
            if mode == "naive" and self.inline_suspend:
                return SuspendResult(success=True, freed_mb=512.0, total_ms=10.0)
            if mode == "naive":
                return None
            return {"checkpoint_engine/sync_time_s": 0.1}

        return [_done() for _ in range(self.world_size)]

    def suspend_training_nccl_comms(self):
        self.trace.append("actor.suspend_nccl")
        return [SuspendResult(success=True, freed_mb=512.0, total_ms=10.0) for _ in range(self.world_size)]

    def resume_training_nccl_comms(self):
        self.trace.append("actor.resume_nccl")
        return [ResumeResult(success=True, reclaimed_mb=512.0, total_ms=8.0) for _ in range(self.world_size)]


class _FakeServerHandle:
    def __init__(self, trace: list):
        self.trace = trace

    def __getattr__(self, method: str):
        def remote(*args, **kwargs):
            self.trace.append((f"server.{method}", kwargs))

            async def _done():
                return None

            return _done()

        return SimpleNamespace(remote=remote)


class _FakePoolManager:
    def __init__(self, trace: list, server_handle: _FakeServerHandle | None = None):
        self.trace = trace
        self.server_handle = server_handle

    def __getattr__(self, method: str):
        if method == "get_pool_weight_transfer_targets":

            def remote(name):
                self.trace.append(("pool.targets", name))

                async def _done():
                    if self.server_handle is None:
                        return RolloutPoolTargets([], [], [], [], False)
                    return RolloutPoolTargets(
                        worker_handles=[],
                        server_handles=[self.server_handle],
                        replica_world_sizes=[2],
                        wake_server_handles=[self.server_handle],
                        requires_global_steps=False,
                    )

                return _done()

            return SimpleNamespace(remote=remote)

        def remote(name, **kwargs):
            self.trace.append((f"pool.{method}", name))

            async def _done():
                return None

            return _done()

        return SimpleNamespace(remote=remote)


class _FakeReplica:
    def __init__(self, trace: list, rollout_mode: RolloutMode):
        self.trace = trace
        self.rollout_mode = rollout_mode
        self.workers = []

    async def sleep(self):
        self.trace.append("replica.sleep")


def test_naive_pool_inline_suspend_and_sleep_resume():
    """In naive mode, inline SuspendResult skips redundant RPC; sleep_replicas resumes via pool handle."""
    trace: list = []
    pool = _FakePoolManager(trace)
    mgr = CheckpointEngineManager(
        config=CheckpointEngineConfig(backend="naive"),
        actor_wg=_FakeActorWG(trace, inline_suspend=True),
        rollout=RolloutPoolHandle(pool, "hybrid"),
        suspend_nccl_comms=True,
    )
    try:
        assert mgr.update_weights(global_steps=1) == {}
        assert trace == [("actor.update_weights", "naive", 1)]

        mgr.sleep_replicas()
        assert trace[-2:] == [("pool.sleep_pool", "hybrid"), "actor.resume_nccl"]
    finally:
        mgr.close()


def test_naive_pool_fallback_suspend_rpc():
    """Custom naive workers returning None fall back to suspend_training_nccl_comms RPC."""
    trace: list = []
    pool = _FakePoolManager(trace)
    mgr = CheckpointEngineManager(
        config=CheckpointEngineConfig(backend="naive"),
        actor_wg=_FakeActorWG(trace, inline_suspend=False),
        rollout=RolloutPoolHandle(pool, "hybrid"),
        suspend_nccl_comms=True,
    )
    try:
        assert mgr.update_weights(global_steps=2) == {}
        assert trace == [("actor.update_weights", "naive", 2), "actor.suspend_nccl"]
    finally:
        mgr.close()


def test_vllm_ipc_suspends_before_kv_cache_wake_up():
    """In colocated vllm_ipc, training NCCL comms suspend after finalize and before KV cache wake_up."""
    trace: list = []
    server = _FakeServerHandle(trace)
    pool = _FakePoolManager(trace, server_handle=server)
    mgr = CheckpointEngineManager(
        config=CheckpointEngineConfig(backend="vllm_ipc"),
        actor_wg=_FakeActorWG(trace),
        rollout=RolloutPoolHandle(pool, "hybrid"),
        suspend_nccl_comms=True,
    )
    try:
        metrics = mgr.update_weights(global_steps=3)
        assert metrics == {"checkpoint_engine/sync_time_s": 0.1}
        suspend_idx = trace.index("actor.suspend_nccl")
        finalize_idx = trace.index(("actor.exec", "finalize"))
        kv_wake_idx = trace.index(("server.wake_up", {"tags": ["kv_cache"]}))
        assert finalize_idx < suspend_idx < kv_wake_idx
    finally:
        mgr.close()


def test_standalone_pool_rejects_suspend_nccl_comms():
    """STANDALONE pool handle raises ValueError on both update_weights and sleep_replicas."""
    trace: list = []
    pool = _FakePoolManager(trace)
    mgr = CheckpointEngineManager(
        config=CheckpointEngineConfig(backend="naive"),
        actor_wg=_FakeActorWG(trace),
        rollout=RolloutPoolHandle(pool, "standalone"),
        suspend_nccl_comms=True,
    )
    try:
        with pytest.raises(ValueError, match="STANDALONE"):
            mgr.update_weights(global_steps=1)
        with pytest.raises(ValueError, match="STANDALONE"):
            mgr.sleep_replicas()
    finally:
        mgr.close()


def test_standalone_replica_added_lazily_is_rejected():
    """Replicas added after __init__ are validated just-in-time on suspend/resume."""
    trace: list = []
    mgr = CheckpointEngineManager(
        config=CheckpointEngineConfig(backend="naive"),
        actor_wg=_FakeActorWG(trace),
        replicas=[],
        suspend_nccl_comms=True,
    )
    try:
        mgr.add_replicas([_FakeReplica(trace, RolloutMode.STANDALONE)])
        with pytest.raises(ValueError, match="STANDALONE"):
            mgr.sleep_replicas()
    finally:
        mgr.close()


def test_disabled_flag_never_suspends_or_rejects_standalone():
    """When suspend_nccl_comms=False, standalone pool operates with zero suspend/resume calls."""
    trace: list = []
    pool = _FakePoolManager(trace)
    mgr = CheckpointEngineManager(
        config=CheckpointEngineConfig(backend="naive"),
        actor_wg=_FakeActorWG(trace),
        rollout=RolloutPoolHandle(pool, "standalone"),
        suspend_nccl_comms=False,
    )
    try:
        mgr.update_weights(global_steps=1)
        mgr.sleep_replicas()
        assert "actor.suspend_nccl" not in trace
        assert "actor.resume_nccl" not in trace
    finally:
        mgr.close()


def test_collect_megatron_comms_dedups_and_excludes_world(monkeypatch):
    """_collect_megatron_comms deduplicates handles, skips GLOO, and excludes WORLD."""
    from verl.workers.engine.megatron.utils import nccl_suspend as megatron_nccl

    class _FakeBackend:
        def __init__(self, ptr: int):
            self._ptr = ptr

        def _comm_ptr(self) -> int:
            return self._ptr

    class _FakePG:
        def __init__(self, ptr: int):
            self._backend = _FakeBackend(ptr)

        def _get_backend(self, _device):
            return self._backend

    fake_ps = types.ModuleType("megatron.core.parallel_state")
    fake_ps.model_parallel_is_initialized = lambda: True
    fake_ps._TENSOR_MODEL_PARALLEL_GROUP = _FakePG(0x1111)
    fake_ps._DATA_PARALLEL_GROUP = _FakePG(0x2222)
    fake_ps._DUPLICATE_GROUP = _FakePG(0x1111)  # duplicate ptr -> deduped
    fake_ps._WORLD_ALIAS_GROUP = _FakePG(0x9999)  # matches WORLD -> excluded
    fake_ps._GLOO_GROUP = _FakePG(0x3333)  # GLOO -> skipped
    fake_ps._COLD_GROUP = _FakePG(0)  # ptr 0 -> skipped
    fake_ps._LIST_GROUPS = [_FakePG(0x4444), None]
    fake_ps._DICT_GROUPS = {"a": _FakePG(0x5555)}

    fake_core = types.ModuleType("megatron.core")
    fake_core.parallel_state = fake_ps
    fake_megatron = types.ModuleType("megatron")
    fake_megatron.core = fake_core

    monkeypatch.setitem(sys.modules, "megatron", fake_megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", fake_core)
    monkeypatch.setitem(sys.modules, "megatron.core.parallel_state", fake_ps)
    monkeypatch.setattr(megatron_nccl, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "group", SimpleNamespace(WORLD=_FakePG(0x9999)))

    handles = megatron_nccl._collect_megatron_comms()
    ptrs = {ptr for _, ptr in handles}
    assert ptrs == {0x1111, 0x2222, 0x4444, 0x5555}


def test_log_aggregate_summary_handles_mixed_and_empty(caplog):
    """log_aggregate_summary tolerates None, skipped, and empty inputs."""
    with caplog.at_level("INFO", logger="verl.utils.distributed.nccl_suspend"):
        log_aggregate_summary("suspend", [], size_attr="freed_mb", size_verb="freed")
        log_aggregate_summary(
            "suspend",
            [
                None,
                SuspendResult(success=False, skipped_reason="nccl_too_old"),
                SuspendResult(success=True, freed_mb=400.0, total_ms=12.0),
            ],
            size_attr="freed_mb",
            size_verb="freed",
        )
    assert any("skipped on 1/2 ranks: nccl_too_old" in rec.message for rec in caplog.records)
    assert any("1/1 ranks succeeded, freed 400 MB avg" in rec.message for rec in caplog.records)
