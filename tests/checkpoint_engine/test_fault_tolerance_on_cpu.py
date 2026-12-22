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

Long-term guards only: the pool decides whether an update is fault tolerant,
a wedged preparation and an exhausted retry budget fail closed instead of
hanging, a group rebuild waits out the backend's collective timeout, a fatal
rollout state stops the sync, a failed commit leaves the weights marked dirty,
a target replica convicted mid-commit abandons the attempt once the trainer
has published and the next attempt completes, the fencing state is the one
the pool reports, the engine joins a fresh group for a new fence, and with
fault tolerance disabled the sync keeps failing fast.
"""

import asyncio
from types import SimpleNamespace

import pytest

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

    def __init__(self, targets, *, empty_answers=0, fault_tolerance=False):
        self.targets = targets
        self.empty_answers = empty_answers  # answers that offer no replica, as while every replica restarts
        self.fault_tolerance = fault_tolerance  # whether the pool mounted its fault supervisor
        self.answered = 0
        self.asked = 0
        self.notified = []
        self.resumed = []
        self.convicted = False  # whether the pool convicted a replica the sync in flight was issued to
        self.conviction_asks = 0
        manager = SimpleNamespace(
            get_pool_weight_transfer_targets=SimpleNamespace(remote=self._targets),
            pool_fault_tolerance=SimpleNamespace(remote=self._fault_tolerance),
            issued_member_convicted=SimpleNamespace(remote=self._convicted),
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

    async def _fault_tolerance(self, name):
        self.asked += 1
        return self.fault_tolerance

    async def _convicted(self, name):
        self.conviction_asks += 1
        return self.convicted and self.conviction_asks > 1  # reported on a later poll: the replica dies mid-sync

    def _record(self, what):
        async def _call(name, **kwargs):
            self.resumed.append(what)

        return _call

    def _notify(self, global_steps):
        self.notified.append(global_steps)


def _manager_half_object(pool=None, *, fault_tolerant=True):
    """Plumbing for the update loops. The mode is set directly here; how a manager
    learns it from the pool is the subject of one test of its own."""
    pool = pool or _FakePool(_targets(), fault_tolerance=fault_tolerant)
    manager = CheckpointEngineManager.__new__(CheckpointEngineManager)
    manager.backend = "nccl"
    manager._fault_tolerant = fault_tolerant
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
    def test_the_pool_decides_whether_an_update_is_fault_tolerant(self):
        """The first update asks the pool whether it runs rollout fault tolerance and keeps
        the answer, so the trainer reads no rollout config to switch the mode on. A manager
        that keeps its own replica list, or updates in process with the naive backend, never
        becomes fault tolerant and does not ask."""

        def _update_kind(kind):
            return lambda global_steps: taken.append(kind) or _resolved({})

        # (backend, keeps its own replicas, the pool runs fault tolerance) -> asks, update
        for backend, own_replicas, declared, asks, update in (
            ("nccl", False, False, 1, "pipeline"),
            ("nccl", False, True, 1, "retry"),
            ("naive", False, True, 0, "pipeline"),
            ("nccl", True, True, 0, "pipeline"),
        ):
            pool = _FakePool(_targets(), fault_tolerance=declared)
            manager = _manager_half_object(pool, fault_tolerant=None)
            manager.backend, manager._rollout = backend, (None if own_replicas else pool.handle)
            taken = []
            manager._update_weights_pipeline, manager._update_weights_with_retry = (
                _update_kind("pipeline"),
                _update_kind("retry"),
            )

            manager.update_weights(1)
            manager.update_weights(2)

            assert taken == [update, update]
            assert pool.asked == asks  # once per manager, whatever the answer was

    def test_update_weights_raises_on_fatal(self):
        """The fatal state is the pool's to report; it travels with the targets, and the sync
        stops on the flag the manager adopted from them."""
        manager = _manager_half_object(_FakePool(_targets(fatal_error="all rollout replicas are DEAD")))

        with pytest.raises(RuntimeError, match="fatal"):
            manager.update_weights(1)
        assert manager._fatal_error == "all rollout replicas are DEAD"

    def test_fencing_state_is_what_the_pool_reports(self):
        """Each attempt adopts the generation and the fatal flag answered together
        with its targets, so the group name matches the set of replicas."""
        pool = _FakePool(_targets(replicas=2, group_generation=4))
        manager = _manager_half_object(pool)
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

        manager = _manager_half_object(fault_tolerant=False)
        _naive_pipeline_manager(manager, _always_fail)

        with pytest.raises(RuntimeError, match="member died"):
            manager.update_weights(1)
        assert calls == [1]  # no retries without fault tolerance


class _FakeBackend:
    support_publish_weights = False
    needs_group_generation = True

    @staticmethod
    def build_topology(actor_world_size, rollout_world_size, metadata):
        return {}, {}

    def init_process_group(self, rank, world_size, group_generation=None):
        pass


class _FakePeerBackend(_FakeBackend):
    """An engine that rebuilds its peers every round (sharded_p2p, nixl, mooncake)."""

    needs_group_generation = False

    def init_process_group(self, role, rank, world_size, peers, num_trainers, attempt=0):
        pass


class _FakeForwardingBackend(_FakeBackend):
    """An engine that only forwards init_process_group to its base, as a subclass of nccl that
    logs around it would; it inherits the base's need for the fence."""

    def init_process_group(self, *args, **kwargs):
        return super().init_process_group(*args, **kwargs)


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

    def _make(*, fault_tolerant=True, replicas=1, backend_cls=_FakeBackend):
        monkeypatch.setattr(base_mod.CheckpointEngineRegistry, "get", lambda backend: backend_cls)
        pool = _FakePool(_targets(replicas=replicas), fault_tolerance=fault_tolerant)
        manager = CheckpointEngineManager(
            config=CheckpointEngineConfig(), actor_wg=_make_actor_worker_group(), rollout=pool.handle
        )
        manager.pool = pool
        manager._fault_tolerant = fault_tolerant  # the tests below enter below update_weights
        managers.append(manager)
        return manager

    yield _make

    for manager in managers:
        manager.close()


def test_wedged_preparation_fails_closed(make_manager, monkeypatch):
    manager = make_manager()
    monkeypatch.setattr(base_mod, "_GROUP_BUILD_TIMEOUT_S", 0.05)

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


def test_group_build_passes_the_fence_to_every_worker(make_manager):
    """The fencing generation reaches every worker on both sides as ``group_generation``: the
    engines rename their group to it, so a survivor never reuses a group built for another set of
    replicas. Without fault tolerance, or at fence zero (no conviction, no failed attempt), the
    engines get no extra argument; an engine that does not need it never does."""

    def _execute(*args, **kwargs):
        sent.append(kwargs)
        return []

    # (fault tolerant, group generation, retry epoch, engine) -> the fence every worker receives
    for fault_tolerant, generation, retry_epoch, backend_cls, fence in (
        (True, 3, 1, _FakeBackend, 4),
        (False, 3, 1, _FakeBackend, None),
        (True, 0, 0, _FakeBackend, None),
        (True, 0, 1, _FakeBackend, 1),
        (True, 3, 1, _FakePeerBackend, None),
        (True, 3, 1, _FakeForwardingBackend, 4),
    ):
        manager = make_manager(fault_tolerant=fault_tolerant, backend_cls=backend_cls)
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


def test_a_convicted_target_ends_the_commit_wait_once_the_trainer_published(make_manager, monkeypatch):
    """A target replica convicted while the sync is in flight never answers, so once every
    trainer worker has published the commit is abandoned at once instead of sitting out the
    commit bound, and the retry loop runs the next attempt. Before the publish is complete
    the conviction does not cut the wait: the survivors may still be inside a collective
    with the dead member."""

    async def _never(*args, **kwargs):
        await asyncio.sleep(60)

    manager, rollout = _commit_stub_manager(make_manager, install=lambda global_steps: [_never(global_steps)])
    monkeypatch.setattr(base_mod, "CONVICTED_MEMBER_POLL_S", 0.01)
    manager.pool.convicted = True  # the pool reports it on its second answer, as for a replica that dies mid-sync

    # The trainer has published: the wait ends at the poll that hears of the conviction. The
    # bound is left wide, so that a slow machine cannot reach it first.
    monkeypatch.setattr(base_mod, "_BOUNDED_ABORT_S", 1.0)
    with pytest.raises(RuntimeError, match="commit abandoned: a target replica was convicted"):
        asyncio.run(manager._commit_update(rollout=rollout, trainer_published=[_resolved({})], global_steps=7))
    assert manager.pool.conviction_asks == 2  # asked again until it reports the conviction
    assert manager._weights_dirty is True and manager.pool.notified == []  # the retry loop owns the follow-up

    # The trainer has not published: the conviction does not cut the wait, which ends at the bound.
    monkeypatch.setattr(base_mod, "_BOUNDED_ABORT_S", 0.05)
    with pytest.raises(RuntimeError, match="stalled within 0.05s"):
        asyncio.run(manager._commit_update(rollout=rollout, trainer_published=[_never({})], global_steps=7))
    assert manager.pool.conviction_asks == 2  # the pool was not asked before the publish

    # The retry loop runs the next attempt, which the pool issues without the replica.
    monkeypatch.setattr(base_mod, "_PROBE_GRACE_S", 0.0)
    monkeypatch.setattr(base_mod, "_BOUNDED_ABORT_S", 1.0)
    attempts = []

    async def _commit(global_steps):
        return await manager._commit_update(
            rollout=rollout, trainer_published=[_resolved({})], global_steps=global_steps
        )

    async def _pipeline(global_steps, pool_targets):
        attempts.append(1)
        manager.pool.convicted = len(attempts) == 1
        return "synced" if len(attempts) > 1 else await _commit(global_steps)

    monkeypatch.setattr(manager, "_update_weights_pipeline", _pipeline)
    assert asyncio.run(manager._update_weights_with_retry(7)) == "synced" and attempts == [1, 1]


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
    from verl.checkpoint_engine.sharded_p2p_checkpoint_engine import ShardedP2PCheckpointEngine

    # An engine that renames its group by the generation asks the manager for it; one that
    # rebuilds its peers every round takes the default and does not. The hccl engine, which
    # needs vllm to import, makes the same declaration as nccl.
    assert nccl_module.NCCLCheckpointEngine.needs_group_generation
    assert not ShardedP2PCheckpointEngine.needs_group_generation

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
