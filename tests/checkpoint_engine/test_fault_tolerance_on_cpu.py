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

"""CPU tests for the fault-tolerant weight sync (verl/checkpoint_engine/base.py).

Long-term guards only: a wedged preparation and an exhausted retry budget fail
closed instead of hanging, a fatal rollout state stops the sync, a failed
commit leaves the weights marked dirty, and with fault tolerance disabled the
sync keeps failing fast.
"""

import asyncio
import time
from types import SimpleNamespace

import pytest

import verl.checkpoint_engine.base as base_mod
from verl.checkpoint_engine.base import CheckpointEngineManager, WeightSyncWedgedError
from verl.workers.config import CheckpointEngineConfig
from verl.workers.rollout.fault_tolerance import (
    MembershipSnapshot,
)


def _manager_half_object():
    manager = CheckpointEngineManager.__new__(CheckpointEngineManager)
    manager._fault_tolerant = False
    manager._pre_sync_hook = None
    manager._sync_succeeded_callback = None
    manager._group_generation = 0
    manager._retry_epoch = 0
    manager._fatal_error = None
    manager.replicas = [_FakeReplicaForCM(0)]
    return manager


class _FakeReplicaForCM:
    def __init__(self, rank, suffix=""):
        self.replica_rank = rank
        self.name_suffix = suffix
        self.workers = [SimpleNamespace()]


def _naive_pipeline_manager(manager, actor_update_weights):
    """Half-object plumbing for the naive pipeline (a colocated stub): the
    pipeline's gather is the only surface the wait-retry loop exercises."""
    manager.backend = "naive"
    manager.actor_wg = SimpleNamespace(update_weights=actor_update_weights)
    return manager


class TestManagerFencing:
    def test_update_weights_raises_on_fatal(self):
        """Fatal arrives via the pulled snapshot — sync_membership is the
        single membership/fatal boundary."""
        manager = _manager_half_object()
        manager.enable_fault_tolerance()
        manager.sync_membership(
            MembershipSnapshot(
                replicas=[],
                group_generation=0,
                fatal_error="all rollout replicas are DEAD",
            )
        )

        with pytest.raises(RuntimeError, match="fatal"):
            manager.update_weights(1)


class TestManagerWaitAndRetry:
    """The driver-side wait-and-retry loop: bounded, fail-closed on fatal and
    on exhausted attempts, holds only for the fault-detection grace window
    (never for a rebuild to settle — the survivors sync first); with zero
    syncable members it waits for recovery instead of burning attempts."""

    @pytest.fixture(autouse=True)
    def _fast_waits(self, monkeypatch):
        monkeypatch.setattr(base_mod, "_PROBE_GRACE_S", 0.0)

    def test_update_weights_fails_closed_after_max_attempts(self):
        calls = []

        def _always_fail(**kwargs):
            calls.append(1)
            raise RuntimeError("member still dead")

        manager = _manager_half_object()
        manager.enable_fault_tolerance()
        _naive_pipeline_manager(manager, _always_fail)

        with pytest.raises(RuntimeError, match="weight sync failed"):
            manager.update_weights(1)
        assert len(calls) == base_mod._MAX_SYNC_ATTEMPTS

    def test_update_weights_without_fault_tolerance_fails_fast(self):
        calls = []

        def _always_fail(**kwargs):
            calls.append(1)
            raise RuntimeError("member died")

        manager = _manager_half_object()  # fault tolerance disabled
        _naive_pipeline_manager(manager, _always_fail)

        with pytest.raises(RuntimeError, match="member died"):
            manager.update_weights(1)
        assert calls == [1]  # no retries without fault tolerance


class _FakeBackend:
    support_publish_weights = False

    @staticmethod
    def build_topology(actor_world_size, rollout_world_size, metadata):
        return {}, {}


def _make_actor_worker_group():
    return SimpleNamespace(
        world_size=1,
        execute_checkpoint_engine=lambda *args, **kwargs: [],
        update_weights=lambda **kwargs: [],
    )


async def _async_noop():
    return None


async def _resolved(value):
    return value


@pytest.fixture()
def make_manager(monkeypatch):
    monkeypatch.setattr(base_mod, "_SYNC_PREPARE_TIMEOUT_S", 0.05)
    managers = []

    def _make(*, fault_tolerant=True):
        backend_cls = _FakeBackend
        monkeypatch.setattr(base_mod.CheckpointEngineRegistry, "get", lambda backend: backend_cls)
        manager = CheckpointEngineManager(
            config=CheckpointEngineConfig(), actor_wg=_make_actor_worker_group(), replicas=[]
        )
        if fault_tolerant:
            manager.enable_fault_tolerance(pre_sync_hook=None, sync_succeeded_callback=None)
        managers.append(manager)
        return manager

    yield _make

    for manager in managers:
        manager.close()


def test_wedged_preparation_fails_closed(make_manager, monkeypatch):
    manager = make_manager()

    async def wedged_quiesce():
        await asyncio.sleep(5)

    async def wedged_build(_rollout):
        raise AssertionError("the group build must never run when the quiesce is wedged")

    monkeypatch.setattr(manager, "_quiesce_replicas", wedged_quiesce)
    monkeypatch.setattr(manager, "build_process_group", wedged_build)
    with pytest.raises(WeightSyncWedgedError, match="replica quiesce"):
        asyncio.run(manager._prepare_sync_bounded(rollout=SimpleNamespace()))

    monkeypatch.setattr(manager, "_quiesce_replicas", _async_noop)
    monkeypatch.setattr(manager, "build_process_group", lambda rollout: time.sleep(0.5))
    with pytest.raises(WeightSyncWedgedError, match="group build"):
        asyncio.run(manager._prepare_sync_bounded(rollout=SimpleNamespace()))


def _commit_stub_manager(make_manager, *, install):
    """A manager whose rollout side resolves to ``install(global_steps)``."""
    manager = make_manager()

    async def _resume():
        return None

    manager.replicas = [SimpleNamespace(replica_rank=0, resume_kv_cache=_resume, resume_generation=_resume)]
    rollout = SimpleNamespace(
        world_size=1,
        update_weights=install,
        execute_checkpoint_engine=lambda *args, **kwargs: [],
    )
    return manager, rollout


def test_failed_fault_tolerant_commit_leaves_the_weights_dirty(make_manager):
    async def _dead_transfer(global_steps):
        raise RuntimeError("member died")

    manager, rollout = _commit_stub_manager(make_manager, install=lambda global_steps: [_dead_transfer(global_steps)])
    manager.enable_fault_tolerance()
    manager._applied_global_steps = 3

    with pytest.raises(RuntimeError, match="weight sync commit failed"):
        asyncio.run(manager._commit_update(rollout=rollout, trainer_published=[_resolved({})], global_steps=7))

    # The retry loop owns the follow-up: until a complete transfer the
    # replicas must not be resumed as if the weights were consistent.
    assert manager._applied_global_steps == 3
    assert manager._weights_dirty is True
