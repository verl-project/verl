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
closed instead of hanging, a group rebuild waits out the backend's collective
timeout, a fatal rollout state stops the sync, a failed commit leaves the
weights marked dirty, the fencing state is the one the pool reports, the engine
joins a fresh group for a new fence, and with fault tolerance disabled the sync
keeps failing fast.
"""

import asyncio
from types import SimpleNamespace

import pytest

import verl.checkpoint_engine as checkpoint_engine
import verl.checkpoint_engine.base as base_mod
from verl.checkpoint_engine.base import CheckpointEngineManager, RolloutPoolHandle, WeightSyncWedgedError
from verl.workers.config import CheckpointEngineConfig
from verl.workers.rollout.replica import RolloutPoolTargets


def _targets(*, replicas=1, group_generation=0, fatal_error=None):
    return RolloutPoolTargets(
        worker_handles=[SimpleNamespace(replica=rank) for rank in range(replicas)],
        server_handles=[SimpleNamespace(server=rank) for rank in range(replicas)],
        replica_world_sizes=[1] * replicas,
        wake_server_handles=[],
        requires_global_steps=False,
        group_generation=group_generation,
        fatal_error=fatal_error,
    )


class _FakePool:
    """Stands in for the manager actor behind a RolloutPoolHandle: answers each
    call from its current state and records what it was asked."""

    def __init__(self, targets, *, empty_answers=0):
        self.targets = targets
        self.empty_answers = empty_answers  # answers that offer no replica, as while every replica restarts
        self.answered = 0
        self.notified = []
        self.resumed = []
        manager = SimpleNamespace(
            get_pool_weight_transfer_targets=SimpleNamespace(remote=self._targets),
            abort_pool=SimpleNamespace(remote=self._record("abort")),
            release_kv_cache_pool=SimpleNamespace(remote=self._record("release_kv_cache")),
            resume_kv_cache_pool=SimpleNamespace(remote=self._record("resume_kv_cache")),
            resume_generation_pool=SimpleNamespace(remote=self._record("resume_generation")),
            weight_sync_succeeded=SimpleNamespace(remote=self._notify),
        )
        self.handle = RolloutPoolHandle(manager, "standalone")

    async def _targets(self, name):
        self.answered += 1
        if self.answered <= self.empty_answers:
            return _targets(replicas=0)
        return self.targets

    def _record(self, what):
        async def _call(name, **kwargs):
            self.resumed.append(what)

        return _call

    def _notify(self, global_steps):
        self.notified.append(global_steps)


def _manager_half_object(pool=None):
    pool = pool or _FakePool(_targets())
    manager = CheckpointEngineManager.__new__(CheckpointEngineManager)
    manager._fault_tolerant = False
    manager._group_generation = 0
    manager._retry_epoch = 0
    manager._fatal_error = None
    manager._rollout = pool.handle
    manager.pool = pool
    return manager


def _naive_pipeline_manager(manager, actor_update_weights):
    """Half-object plumbing for the naive pipeline (a colocated stub): the
    pipeline's gather is the only surface the wait-retry loop exercises."""
    manager.backend = "naive"
    manager.actor_wg = SimpleNamespace(update_weights=actor_update_weights)
    return manager


class TestManagerFencing:
    def test_fault_tolerance_needs_a_rollout_pool(self):
        """A manager that keeps its own replica list has no pool to decide which
        replicas an update reaches."""
        manager = CheckpointEngineManager.__new__(CheckpointEngineManager)
        with pytest.raises(RuntimeError, match="need a rollout pool"):
            manager.enable_fault_tolerance()

    def test_update_weights_raises_on_fatal(self):
        """The fatal state is the pool's to report; it travels with the targets, and the sync
        stops on the flag the manager adopted from them."""
        manager = _manager_half_object(_FakePool(_targets(fatal_error="all rollout replicas are DEAD")))
        manager.enable_fault_tolerance()

        with pytest.raises(RuntimeError, match="fatal"):
            manager.update_weights(1)
        assert manager._fatal_error == "all rollout replicas are DEAD"

    def test_fencing_state_is_what_the_pool_reports(self):
        """Each attempt adopts the generation and the fatal flag answered together
        with its targets, so the group name matches the set of replicas."""
        pool = _FakePool(_targets(replicas=2, group_generation=4))
        manager = _manager_half_object(pool)
        manager.enable_fault_tolerance()
        calls = []

        def _fail_first_then_pass(**kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("member still dead")
            return []

        _naive_pipeline_manager(manager, _fail_first_then_pass)

        manager.update_weights(1)
        assert calls == [1, 1]
        # Entry of the first attempt, entry of the second: one answer per attempt.
        assert pool.answered == 2
        assert manager._group_generation == 4 and manager._fatal_error is None
        assert manager._retry_epoch == 1


class TestManagerWaitAndRetry:
    """The driver-side wait-and-retry loop: bounded, fail-closed on fatal and
    on exhausted attempts, holds only for the fault-detection grace window
    (never for a rebuild to settle — the survivors sync first); with no
    replica to sync to it waits for recovery instead of burning attempts."""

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

    def test_update_weights_waits_for_a_replica_to_recover(self, monkeypatch):
        monkeypatch.setattr(base_mod, "_EMPTY_MEMBERSHIP_POLL_S", 0.0)
        # Every replica is mid-restart when the update starts; one recovers before
        # the poll asks again.
        pool = _FakePool(_targets(replicas=1), empty_answers=1)
        manager = _manager_half_object(pool)
        manager.enable_fault_tolerance()
        attempts = []
        _naive_pipeline_manager(manager, lambda **kwargs: attempts.append(1) or [])

        manager.update_weights(1)
        # The entry found nobody to sync to, asked again, and did not burn an attempt on it.
        assert (pool.answered, attempts) == (2, [1])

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

    def _make(*, fault_tolerant=True, replicas=1):
        backend_cls = _FakeBackend
        monkeypatch.setattr(base_mod.CheckpointEngineRegistry, "get", lambda backend: backend_cls)
        pool = _FakePool(_targets(replicas=replicas))
        manager = CheckpointEngineManager(
            config=CheckpointEngineConfig(), actor_wg=_make_actor_worker_group(), rollout=pool.handle
        )
        manager.pool = pool
        if fault_tolerant:
            manager.enable_fault_tolerance()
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
    monkeypatch.setattr(manager, "build_process_group_async", wedged_build)
    with pytest.raises(WeightSyncWedgedError, match="replica quiesce"):
        asyncio.run(manager._prepare_sync_bounded(rollout=SimpleNamespace()))

    async def slow_build(_rollout):
        await asyncio.sleep(0.5)

    monkeypatch.setattr(manager, "_quiesce_replicas", _async_noop)
    monkeypatch.setattr(manager, "build_process_group_async", slow_build)
    with pytest.raises(WeightSyncWedgedError, match="group build"):
        asyncio.run(manager._prepare_sync_bounded(rollout=SimpleNamespace()))


def test_bounded_group_build_awaits_the_workers_without_a_thread(make_manager, monkeypatch):
    """The bounded group build awaits the workers' Ray tasks directly. A thread cannot be
    cancelled: a build that overran its bound on a thread would keep waiting on the workers
    and, at exit, hold the trainer's process with it."""
    manager = _hccl_manager_with_fast_bounds(make_manager, monkeypatch)
    monkeypatch.setattr(
        base_mod.asyncio, "to_thread", lambda *_args, **_kwargs: pytest.fail("group build ran on a thread")
    )
    rollout = SimpleNamespace(world_size=1, execute_checkpoint_engine=lambda *_args, **_kwargs: [])

    asyncio.run(manager._prepare_sync_bounded(rollout=rollout))


def _hccl_manager_with_fast_bounds(make_manager, monkeypatch):
    """A manager on the HCCL engine (registered as ``nccl``) whose build bound is 0.6s (the preparation
    bound stays 0.05s)."""
    manager = make_manager()
    monkeypatch.setattr(checkpoint_engine, "HCCLCheckpointEngine", manager.backend_cls, raising=False)
    monkeypatch.setattr(base_mod, "_GROUP_BUILD_MARGIN_S", 0.2)
    monkeypatch.setenv("HCCL_EXEC_TIMEOUT", "0.2")
    monkeypatch.setattr(manager, "_quiesce_replicas", _async_noop)
    return manager


def test_group_build_waits_out_the_backend_collective_timeout(make_manager, monkeypatch):
    """A member that died mid-transfer leaves the other workers inside that collective until the
    backend's timeout fires, so the rebuild after the failure waits for them: a build slower
    than the preparation bound is not wedged while it stays inside the backend-aware bound."""
    manager = _hccl_manager_with_fast_bounds(make_manager, monkeypatch)

    async def build(_rollout):
        await asyncio.sleep(0.3)

    monkeypatch.setattr(manager, "build_process_group_async", build)
    asyncio.run(manager._prepare_sync_bounded(rollout=SimpleNamespace()))


def test_group_build_fails_closed_beyond_the_backend_collective_timeout(make_manager, monkeypatch):
    """A worker that stays unreachable for longer than the backend's timeout can explain is wedged."""
    manager = _hccl_manager_with_fast_bounds(make_manager, monkeypatch)

    async def wedged_build(_rollout):
        await asyncio.sleep(1.2)

    monkeypatch.setattr(manager, "build_process_group_async", wedged_build)
    with pytest.raises(WeightSyncWedgedError, match="group build"):
        asyncio.run(manager._prepare_sync_bounded(rollout=SimpleNamespace()))


def test_the_quiesce_keeps_the_preparation_bound(make_manager, monkeypatch):
    """The quiesce is a replica call, not a collective: a backend whose collectives time out
    late does not lengthen it."""

    async def _wedged_quiesce():
        await asyncio.sleep(60)

    manager = _hccl_manager_with_fast_bounds(make_manager, monkeypatch)
    monkeypatch.setattr(manager, "_quiesce_replicas", _wedged_quiesce)
    with pytest.raises(WeightSyncWedgedError, match="replica quiesce"):
        asyncio.run(manager._prepare_sync_bounded(rollout=SimpleNamespace()))


class _HcclEngine:
    """Stands in for the HCCL engine, which is registered under the ``nccl`` backend name."""


class _OtherEngine:
    pass


@pytest.mark.parametrize(
    ("engine", "configured", "expected"),
    [
        (_OtherEngine, None, 120.0),  # a collective without a timeout: nothing to wait out
        (_HcclEngine, None, 300.0),  # the unset default is 120s
        (_HcclEngine, "10", 120.0),  # never below the preparation bound (80s without it)
        (_HcclEngine, "0", 300.0),
        (_HcclEngine, "not-a-number", 300.0),
        (_HcclEngine, "3600", 600.0),  # capped
    ],
)
def test_group_build_bound_follows_the_engine_class(monkeypatch, engine, configured, expected):
    """The bound follows the engine class: the HCCL and NCCL engines share the ``nccl`` registry
    name, so an Ascend job that configures ``nccl`` gets the HCCL-aware wait."""
    monkeypatch.setattr(base_mod, "_SYNC_PREPARE_TIMEOUT_S", 120.0)
    monkeypatch.setattr(checkpoint_engine, "HCCLCheckpointEngine", _HcclEngine, raising=False)
    if configured is None:
        monkeypatch.delenv("HCCL_EXEC_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("HCCL_EXEC_TIMEOUT", configured)

    assert base_mod._group_build_timeout_s(engine) == expected


def test_group_build_bound_ignores_an_hccl_timeout_that_is_not_installed(monkeypatch):
    """Without the HCCL engine (no torch_npu) every engine keeps the preparation bound."""
    monkeypatch.delenv("HCCL_EXEC_TIMEOUT", raising=False)
    monkeypatch.setattr(checkpoint_engine, "HCCLCheckpointEngine", None, raising=False)

    assert base_mod._group_build_timeout_s(_HcclEngine) == base_mod._SYNC_PREPARE_TIMEOUT_S


def test_quiesce_and_resume_go_through_the_pool(make_manager):
    """The manager holds no replica objects: aborting, releasing and resuming are
    pool calls, so they act on the replicas the pool holds at that moment."""
    manager = make_manager()

    asyncio.run(manager._quiesce_replicas())
    assert manager.pool.resumed == ["abort", "release_kv_cache"]

    manager.resume_kv_cache_replicas()
    manager.resume_generation_replicas()
    assert manager.pool.resumed == ["abort", "release_kv_cache", "resume_kv_cache", "resume_generation"]


def _commit_stub_manager(make_manager, *, install):
    """A manager whose rollout side resolves to ``install(global_steps)``."""
    manager = make_manager()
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
    manager._applied_global_steps = 3

    with pytest.raises(RuntimeError, match="weight sync commit failed"):
        asyncio.run(manager._commit_update(rollout=rollout, trainer_published=[_resolved({})], global_steps=7))

    # The retry loop owns the follow-up: until a complete transfer the
    # replicas must not be resumed as if the weights were consistent.
    assert manager._applied_global_steps == 3
    assert manager._weights_dirty is True
    assert manager.pool.notified == [] and manager.pool.resumed == []


def test_complete_fault_tolerant_commit_resumes_and_notifies_the_pool(make_manager):
    async def _live_transfer(global_steps):
        return {"sync_time_s": 0.1}

    manager, rollout = _commit_stub_manager(make_manager, install=lambda global_steps: [_live_transfer(global_steps)])
    manager._weights_dirty = True

    asyncio.run(manager._commit_update(rollout=rollout, trainer_published=[_resolved({})], global_steps=7))

    assert manager._applied_global_steps == 7 and manager._weights_dirty is False
    # The pool resumes the replicas it synced, then hears which version they hold.
    assert manager.pool.resumed == ["resume_kv_cache", "resume_generation"]
    assert manager.pool.notified == [7]


def test_commit_without_fault_tolerance_installs_and_resumes(make_manager):
    """The commit path of every job without fault tolerance: the transfer is awaited, both sides
    finalize, the rollout is resumed and the trainer's sync metrics are returned. Nobody waits for
    a completion notification there, so none is sent."""

    async def _transfer(global_steps):
        transferred.append(global_steps)
        return {"sync_time_s": 0.1}

    def _execute(*args, **kwargs):
        finalized.append((args[0][0], list(transferred)))
        return []

    manager = make_manager(fault_tolerant=False)
    transferred = []
    finalized = []
    manager.actor_wg.execute_checkpoint_engine = _execute
    rollout = SimpleNamespace(
        world_size=1, update_weights=lambda global_steps: [_transfer(global_steps)], execute_checkpoint_engine=_execute
    )
    manager._weights_dirty = True

    result = asyncio.run(
        manager._commit_update(rollout=rollout, trainer_published=[_resolved({"a": 1})], global_steps=7)
    )

    assert result == {"a": 1}
    assert manager._applied_global_steps == 7 and manager._weights_dirty is False
    assert transferred == [7]  # the rollout side installed the version before anything resumed
    assert finalized == [("finalize", [7]), ("finalize", [7])]
    assert manager.pool.resumed == ["resume_kv_cache", "resume_generation"]
    assert manager.pool.notified == []


def test_pipeline_without_pool_targets_keeps_the_legacy_submit_update_call(make_manager):
    """Without fault tolerance the pipeline calls submit_update(global_steps) the way it always
    did, so an override or a double with that signature keeps working."""

    class _Ticket:
        async def wait_committed(self):
            return {"committed": True}

    manager = make_manager(fault_tolerant=False)
    calls = []

    async def _submit_update(global_steps):
        calls.append(global_steps)
        return _Ticket()

    manager.submit_update = _submit_update
    manager.backend = "nccl"  # a coupled backend: the pipeline waits for the commit

    assert asyncio.run(manager._update_weights_pipeline(7)) == {"committed": True}
    assert calls == [7]


def test_group_build_passes_the_fence_to_every_worker(make_manager):
    """The fencing generation reaches every worker on both sides as ``group_generation``: the
    engines rename their group to it, so a survivor never reuses a group built for another set of
    replicas. Without fault tolerance, or at fence zero (no conviction, no failed attempt), the
    engines get no extra argument."""

    def _execute(*args, **kwargs):
        sent.append(kwargs)
        return []

    # (fault tolerant, group generation, retry epoch) -> the fence every worker receives, or none
    for fault_tolerant, generation, retry_epoch, fence in (
        (True, 3, 1, 4),
        (False, 3, 1, None),
        (True, 0, 0, None),
        (True, 0, 1, 1),
    ):
        manager = make_manager(fault_tolerant=fault_tolerant)
        sent = []
        manager.actor_wg.execute_checkpoint_engine = _execute
        rollout = SimpleNamespace(world_size=2, execute_checkpoint_engine=_execute)
        manager._group_generation, manager._retry_epoch = generation, retry_epoch

        manager.build_process_group(rollout)

        inits = [call for call in sent if call.get("method", [None])[0] == "init_process_group"]
        assert len(inits) == 2
        for call in inits:
            assert call.get("group_generation") == ([fence] * len(call["method"]) if fence is not None else None)


def test_a_stalled_fault_tolerant_commit_fails_at_the_commit_bound(make_manager, monkeypatch):
    """A transfer that neither completes nor fails is given up at the commit bound. The bound
    only backstops a hang: it is far above any healthy transfer."""

    async def _stalled(global_steps):
        await asyncio.sleep(60)

    manager, rollout = _commit_stub_manager(make_manager, install=lambda global_steps: [_stalled(global_steps)])
    monkeypatch.setattr(base_mod, "_BOUNDED_ABORT_S", 0.05)

    with pytest.raises(RuntimeError, match="stalled within 0.05s"):
        asyncio.run(manager._commit_update(rollout=rollout, trainer_published=[_resolved({})], global_steps=7))

    assert manager.pool.notified == []  # a version was never fully installed


def test_fault_tolerant_update_weights_runs_end_to_end(make_manager, monkeypatch):
    """One fault-tolerant weight update from the pool's targets to its completion notice: the
    replicas are quiesced, the group is built, the trainer publishes, the rollout installs the
    version, and the pool resumes the replicas and hears which version they hold."""
    order = []

    class _RolloutGroup:
        """Stands in for the temporary rollout worker group of one update."""

        world_size = 1

        def __init__(self, worker_handles, ray_cls_with_init):
            order.append("group")

        def execute_checkpoint_engine(self, *args, **kwargs):
            return []

        def fetch_rollout_layout(self):
            order.append("layout")

        def update_weights(self, global_steps):
            return [_installs(global_steps)]

    async def _publishes(global_steps):
        order.append("publish")
        return {"publish_time_s": 0.1}

    async def _installs(global_steps):
        order.append("install")
        return {"sync_time_s": 0.1}

    monkeypatch.setattr(base_mod, "RayWorkerGroup", _RolloutGroup)
    manager = make_manager()
    manager.backend = "nccl"  # a coupled transport: the group build and the commit both run
    manager.actor_wg.update_weights = lambda **kwargs: [_publishes(kwargs["global_steps"])]

    assert manager.update_weights(7) == {"publish_time_s": 0.1}
    assert order == ["group", "layout", "publish", "install"]
    assert manager.pool.resumed[-2:] == ["resume_kv_cache", "resume_generation"]
    assert manager.pool.notified == [7]
    assert manager._applied_global_steps == 7 and manager._weights_dirty is False


def test_the_engine_joins_a_fresh_group_for_a_new_fence(monkeypatch):
    """The engine-side half of the fence: a worker handed a new group generation leaves the
    group it had, so no communicator leaks under the renamed group, and joins a fresh one;
    the same generation keeps reusing its group."""
    from verl.checkpoint_engine import nccl_checkpoint_engine as nccl_module

    groups = SimpleNamespace(initialized=set(), destroyed=[])

    def destroy(name):
        groups.destroyed.append(name)
        groups.initialized.discard(name)

    monkeypatch.setattr(
        nccl_module,
        "collective",
        SimpleNamespace(
            is_group_initialized=lambda name: name in groups.initialized,
            destroy_collective_group=destroy,
            init_collective_group=lambda world_size, rank, backend, name: groups.initialized.add(name),
            barrier=lambda name: None,
        ),
    )
    engine = nccl_module.NCCLCheckpointEngine(bucket_size=1 << 20, group_name="base")

    def join(generation):
        engine.init_process_group(0, 4, None, num_senders=1, group_generation=generation)

    join(3)
    join(3)
    assert (groups.initialized, groups.destroyed) == ({"base_ft_g3"}, [])

    join(4)  # the fence moved: the previous group goes before the renamed one is built
    assert (groups.initialized, groups.destroyed) == ({"base_ft_g4"}, ["base_ft_g3"])
