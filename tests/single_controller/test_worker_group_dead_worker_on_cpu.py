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

from types import SimpleNamespace

import pytest
from ray.util.state.exception import RayStateApiException

import verl.single_controller.base.worker_group as wg_mod
import verl.single_controller.ray.base as ray_base
from verl.single_controller.base.worker_group import ResourcePool, WorkerGroup
from verl.single_controller.ray.base import RayWorkerGroup


def _make_fake_actor(actor_id: str):
    return SimpleNamespace(_actor_id=SimpleNamespace(hex=lambda: actor_id))


def _make_ray_worker_group(workers: list) -> RayWorkerGroup:
    group = object.__new__(RayWorkerGroup)
    group._workers = workers
    group._checker_thread = None
    return group


def test_ray_worker_group_fails_fast_when_actor_is_dead(monkeypatch):
    """_block_until_all_workers_alive and start_worker_aliveness_check must raise
    instead of polling forever when a Ray actor is already in terminal DEAD state."""
    dead_worker = _make_fake_actor("actor-dead-0")
    alive_worker = _make_fake_actor("actor-alive-1")
    group = _make_ray_worker_group([alive_worker, dead_worker])

    states = {"actor-alive-1": {"state": "ALIVE"}, "actor-dead-0": {"state": "DEAD"}}
    sleeps = []
    monkeypatch.setattr(ray_base, "get_actor", lambda actor_id: states[actor_id])
    monkeypatch.setattr(wg_mod.time, "sleep", lambda seconds: sleeps.append(seconds))

    with pytest.raises(RuntimeError, match="already dead"):
        group.start_worker_aliveness_check(every_n_seconds=1)

    assert sleeps == []
    assert group._checker_thread is None


def test_ray_worker_group_fails_fast_even_when_other_worker_is_pending(monkeypatch):
    """A DEAD worker should fail immediately even if an earlier worker is still PENDING_CREATION."""
    pending_worker = _make_fake_actor("actor-pending-0")
    dead_worker = _make_fake_actor("actor-dead-1")
    group = _make_ray_worker_group([pending_worker, dead_worker])

    states = {"actor-pending-0": {"state": "PENDING_CREATION"}, "actor-dead-1": {"state": "DEAD"}}
    sleeps = []
    monkeypatch.setattr(ray_base, "get_actor", lambda actor_id: states[actor_id])
    monkeypatch.setattr(wg_mod.time, "sleep", lambda seconds: sleeps.append(seconds))

    with pytest.raises(RuntimeError, match="already dead"):
        group._block_until_all_workers_alive()

    assert sleeps == []


def test_ray_worker_group_polls_transient_states_until_alive(monkeypatch):
    """Transient Ray states (None, DEPENDENCIES_UNREADY, PENDING_CREATION, RESTARTING)
    continue polling with a single state query per worker per tick until ALIVE."""
    worker = _make_fake_actor("actor-transient-0")
    group = _make_ray_worker_group([worker])

    sequence = iter(
        [
            None,
            {"state": "DEPENDENCIES_UNREADY"},
            {"state": "PENDING_CREATION"},
            {"state": "RESTARTING"},
            {"state": "ALIVE"},
        ]
    )
    queries = []
    sleeps = []

    def fake_get_actor(actor_id):
        queries.append(actor_id)
        return next(sequence)

    monkeypatch.setattr(ray_base, "get_actor", fake_get_actor)
    monkeypatch.setattr(wg_mod.time, "sleep", lambda seconds: sleeps.append(seconds))

    group._block_until_all_workers_alive()

    assert len(queries) == 5
    assert sleeps == [1, 1, 1, 1]


def test_ray_worker_group_fails_when_restarting_worker_becomes_dead(monkeypatch):
    """If a worker transitions from RESTARTING to DEAD, polling terminates with RuntimeError."""
    worker = _make_fake_actor("actor-flaky-0")
    group = _make_ray_worker_group([worker])

    sequence = iter([{"state": "RESTARTING"}, {"state": "DEAD"}])
    sleeps = []
    monkeypatch.setattr(ray_base, "get_actor", lambda _actor_id: next(sequence))
    monkeypatch.setattr(wg_mod.time, "sleep", lambda seconds: sleeps.append(seconds))

    with pytest.raises(RuntimeError, match="already dead"):
        group._block_until_all_workers_alive()

    assert sleeps == [1]


def test_ray_worker_group_alive_and_dead_predicates(monkeypatch):
    """_is_worker_alive remains boolean and _is_worker_dead only matches terminal DEAD."""
    worker = _make_fake_actor("actor-pred-0")
    group = _make_ray_worker_group([worker])

    expected = [
        ({"state": "ALIVE"}, True, False),
        ({"state": "DEAD"}, False, True),
        ({"state": "PENDING_CREATION"}, False, False),
        ({"state": "RESTARTING"}, False, False),
        ({"state": "DEPENDENCIES_UNREADY"}, False, False),
        (None, False, False),
    ]
    for state_dict, is_alive, is_dead in expected:
        monkeypatch.setattr(ray_base, "get_actor", lambda _actor_id, s=state_dict: s)
        assert group._is_worker_alive(worker) is is_alive
        assert group._is_worker_dead(worker) is is_dead


def test_base_worker_group_supports_dead_hook_and_legacy_subclasses(monkeypatch):
    """Base WorkerGroup fails fast when _is_worker_dead returns True and preserves
    default polling for subclasses that only implement _is_worker_alive."""
    sleeps = []
    monkeypatch.setattr(wg_mod.time, "sleep", lambda seconds: sleeps.append(seconds))

    class LegacyWorkerGroup(WorkerGroup):
        def __init__(self):
            super().__init__(ResourcePool([1]))
            self._workers = ["w0"]
            self._ticks = 0

        def _is_worker_alive(self, worker):
            self._ticks += 1
            return self._ticks >= 2

    legacy = LegacyWorkerGroup()
    legacy._block_until_all_workers_alive()
    assert sleeps == [1]

    class DeadAwareWorkerGroup(WorkerGroup):
        def __init__(self):
            super().__init__(ResourcePool([1]))
            self._workers = ["w0"]

        def _is_worker_alive(self, worker):
            return False

        def _is_worker_dead(self, worker):
            return True

    dead_group = DeadAwareWorkerGroup()
    with pytest.raises(RuntimeError, match="already dead"):
        dead_group._block_until_all_workers_alive()

    empty_group = DeadAwareWorkerGroup()
    empty_group._workers = []
    empty_group._block_until_all_workers_alive()


def test_ray_worker_group_subclass_and_instance_overrides_are_respected(monkeypatch):
    """Startup polling must route through subclass or instance overrides of
    _is_worker_alive / _is_worker_dead instead of bypassing them."""
    sleeps = []
    monkeypatch.setattr(wg_mod.time, "sleep", lambda seconds: sleeps.append(seconds))

    # Case 1: RayWorkerGroup subclass overriding only _is_worker_alive.
    # Ray reports ALIVE immediately, while the subclass waits one extra tick.
    class CustomAliveRayWorkerGroup(RayWorkerGroup):
        def _is_worker_alive(self, worker):
            self._calls += 1
            return self._calls >= 2

    sub = object.__new__(CustomAliveRayWorkerGroup)
    sub._workers = [_make_fake_actor("actor-sub-0")]
    sub._calls = 0
    monkeypatch.setattr(ray_base, "get_actor", lambda _actor_id: {"state": "ALIVE"})

    sub._block_until_all_workers_alive()
    assert sub._calls == 2
    assert sleeps == [1]

    # Case 2: Subclass returns True even when Ray reports PENDING_CREATION.
    class AlwaysAliveRayWorkerGroup(RayWorkerGroup):
        def _is_worker_alive(self, worker):
            return True

    sub_alive = object.__new__(AlwaysAliveRayWorkerGroup)
    sub_alive._workers = [_make_fake_actor("actor-sub-1")]
    monkeypatch.setattr(ray_base, "get_actor", lambda _actor_id: {"state": "PENDING_CREATION"})
    sub_alive._block_until_all_workers_alive()

    # Case 3: Subclass overriding _is_worker_dead fails fast even when Ray reports PENDING_CREATION.
    class CustomDeadRayWorkerGroup(RayWorkerGroup):
        def _is_worker_dead(self, worker):
            return True

    sub_dead = object.__new__(CustomDeadRayWorkerGroup)
    sub_dead._workers = [_make_fake_actor("actor-sub-2")]
    with pytest.raises(RuntimeError, match="already dead"):
        sub_dead._block_until_all_workers_alive()

    # Case 4: Instance-level monkeypatch on RayWorkerGroup._is_worker_alive.
    inst = _make_ray_worker_group([_make_fake_actor("actor-inst-0")])
    inst_calls = 0

    def custom_is_alive(_worker):
        nonlocal inst_calls
        inst_calls += 1
        return True

    monkeypatch.setattr(inst, "_is_worker_alive", custom_is_alive)
    inst._block_until_all_workers_alive()
    assert inst_calls == 1


def test_ray_worker_group_alive_only_override_handles_state_api_failure_and_dead(monkeypatch, caplog):
    """Alive-only overrides keep polling when inherited dead-state lookup raises
    RayStateApiException, still fail fast on DEAD, and do not swallow exceptions
    raised by the override itself."""
    sleeps = []
    monkeypatch.setattr(wg_mod.time, "sleep", lambda seconds: sleeps.append(seconds))

    class AliveOnlyRayWorkerGroup(RayWorkerGroup):
        def _is_worker_alive(self, worker):
            self._calls += 1
            return self._calls >= 2

    # 1. State API failure during inherited dead-state check is logged and treated as pending.
    group = object.__new__(AliveOnlyRayWorkerGroup)
    group._workers = [_make_fake_actor("actor-api-err-0")]
    group._calls = 0

    def failing_get_actor(_actor_id):
        raise RayStateApiException("state api unavailable")

    monkeypatch.setattr(ray_base, "get_actor", failing_get_actor)
    with caplog.at_level("WARNING", logger=ray_base.logger.name):
        group._block_until_all_workers_alive()

    assert group._calls == 2
    assert sleeps == [1]
    assert "Ray State API lookup failed" in caplog.text

    # 2. Successful DEAD lookup still fails fast for an alive-only override.
    dead_group = object.__new__(AliveOnlyRayWorkerGroup)
    dead_group._workers = [_make_fake_actor("actor-dead-override-0")]
    dead_group._calls = 0
    sleeps.clear()
    monkeypatch.setattr(ray_base, "get_actor", lambda _actor_id: {"state": "DEAD"})
    with pytest.raises(RuntimeError, match="already dead"):
        dead_group._block_until_all_workers_alive()
    assert sleeps == []

    # 3. Exceptions raised by the custom _is_worker_alive override itself are not swallowed.
    class RaisingAliveRayWorkerGroup(RayWorkerGroup):
        def _is_worker_alive(self, worker):
            raise RayStateApiException("custom override error")

    raising_group = object.__new__(RaisingAliveRayWorkerGroup)
    raising_group._workers = [_make_fake_actor("actor-raise-0")]
    with pytest.raises(RayStateApiException, match="custom override error"):
        raising_group._block_until_all_workers_alive()
