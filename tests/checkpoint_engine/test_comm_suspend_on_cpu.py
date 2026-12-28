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

import asyncio
import threading
from copy import copy
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from verl.checkpoint_engine.base import CheckpointEngineManager
from verl.plugin.platform import CommSuspendStats, platform_cuda
from verl.plugin.platform.platform_rocm import PlatformROCm
from verl.utils.distributed import comm_suspend as comm
from verl.workers.config import CheckpointEngineConfig


class Backend:
    def __init__(self):
        self.calls = []
        self.handle_key = object()

    def stats(self):
        return CommSuspendStats(suspended=bool(len(self.calls) % 2))

    def suspend(self):
        self.calls.append("suspend")

    def resume(self):
        self.calls.append("resume")


@pytest.fixture
def coordinator(monkeypatch):
    monkeypatch.setattr(comm.dist, "new_group", lambda **kwargs: object())
    # Use global ranks distinct from report indices in the Gloo control group.
    monkeypatch.setattr(comm.dist, "get_process_group_ranks", lambda pg: [4, 7])
    ctrl = comm.TrainingCommCoordinator(
        SimpleNamespace(synchronize=lambda: None, get_comm_suspend_handle=lambda pg: copy(pg.backend))
    )
    ctrl._gather = lambda value: [value, value]
    return ctrl


def group(name, backend):
    return SimpleNamespace(group_name=name, size=lambda: 2, backend=backend)


def test_megatron_discovers_extension_groups_without_scanning_timeout_registry():
    tp, extra, unrelated = (comm.dist.ProcessGroup(0, 1) for _ in range(3))
    mpu = SimpleNamespace(
        _TENSOR_MODEL_PARALLEL_GROUP=tp,
        _EXTRA_PARALLEL={"shard": [extra]},
        _DATA_PARALLEL_GROUP_GLOO=unrelated,
        _global_process_group_list=[None, tp, unrelated],
    )
    assert list(comm.iter_megatron_groups(mpu)) == [tp, extra]


def test_veomni_partial_initialization_and_legacy_mesh():
    assert not list(comm.iter_veomni_groups(None))
    assert not list(comm.iter_veomni_groups(SimpleNamespace(device_mesh=None)))
    shard = comm.dist.ProcessGroup(0, 1)
    state = SimpleNamespace(
        device_mesh=SimpleNamespace(get_group={"dp_shard_sp": shard}.__getitem__),
        fsdp_enabled=False,
        dp_size=1,
        dp_shard_enabled=True,
        sp_enabled=False,
    )
    assert list(comm.iter_veomni_groups(state)) == [shard]


@pytest.fixture
def cuda_platform(monkeypatch):
    monkeypatch.delenv("NCCL_CUMEM_ENABLE", raising=False)
    monkeypatch.delenv("NCCL_DISABLE_MEM_MANAGER", raising=False)
    monkeypatch.setattr(platform_cuda, "version", lambda name: "0.30.0")
    return platform_cuda.PlatformCUDA()


@pytest.mark.parametrize("options", [{}, {"enable_nccl_comm_suspend": None}, {"enable-nccl-comm-suspend": None}])
def test_rollout_suspend_is_local_to_the_hybrid_pool(cuda_platform, options):
    shared = OmegaConf.create({"name": "vllm", "engine_kwargs": {"vllm": options}})
    hybrid, env = cuda_platform.configure_rollout_comm_suspend(shared)
    assert hybrid.engine_kwargs.vllm == {"enable_nccl_comm_suspend": True}
    assert env == {"NCCL_CUMEM_ENABLE": "1"}
    assert shared.engine_kwargs.vllm == options
    assert cuda_platform.rollout_env_vars()["NCCL_CUMEM_ENABLE"] == "0"


def test_rollout_suspend_resolves_cli_aliases_before_launch(cuda_platform):
    shared = OmegaConf.create({"name": "vllm", "engine_kwargs": {"vllm": {"enable_nccl_comm_suspend": None}}})
    options = shared.engine_kwargs.vllm
    options["enable-nccl-comm-suspend"] = False
    hybrid, env = cuda_platform.configure_rollout_comm_suspend(shared)
    assert hybrid.engine_kwargs.vllm == {"enable_nccl_comm_suspend": False}
    assert not env

    options.enable_nccl_comm_suspend = True
    with pytest.raises(ValueError, match="Conflicting.*enable_nccl_comm_suspend.*enable-nccl-comm-suspend"):
        cuda_platform.configure_rollout_comm_suspend(shared)

    options["enable-nccl-comm-suspend"] = True
    hybrid, env = cuda_platform.configure_rollout_comm_suspend(shared)
    assert hybrid.engine_kwargs.vllm == {"enable_nccl_comm_suspend": True}
    assert env == {"NCCL_CUMEM_ENABLE": "1"}


def test_rocm_does_not_inherit_nccl_suspend():
    platform = PlatformROCm()
    assert not platform.supports_training_comm_suspend()
    assert not platform.supports_rollout_comm_suspend("vllm", "naive")
    assert platform.get_comm_suspend_handle(None) is None


def test_disjoint_batches_are_independent_of_group_discovery_order():
    a = ("a", (0, 1))
    b = ("b", (1, 2))
    c = ("c", (2, 3))
    d = ("d", (0, 3))
    world = ("world", (0, 1, 2, 3))
    expected = [[a, c], [b, d], [world]]
    assert list(comm._disjoint_batches([a, b, c, d, world])) == expected
    assert list(comm._disjoint_batches([world, d, c, b, a])) == expected


def test_same_members_distinct_groups_and_aliases(coordinator):
    a, b = Backend(), Backend()
    coordinator.transition(True, [group("actor", a), group("ref", a), group("other", b)])
    coordinator.transition(True)
    assert len(coordinator.held) == 2
    coordinator.transition(False)
    coordinator.transition(False)
    assert a.calls == b.calls == ["suspend", "resume"]


def test_missing_member_skips_entire_group(coordinator):
    pg = group("actor", Backend())
    coordinator._gather = lambda v: [v, (True, [], None)] if isinstance(v, tuple) else [v, v]
    coordinator.transition(True, [pg])
    assert not pg.backend.calls


def test_cold_group_is_rechecked_after_first_weight_export(coordinator):
    pg = group("actor", None)
    coordinator.transition(True, [pg])
    assert coordinator.idle and not coordinator.held
    coordinator.transition(False)
    pg.backend = Backend()
    coordinator.transition(True, [pg])
    coordinator.transition(False)
    assert pg.backend.calls == ["suspend", "resume"]


def test_failed_resume_poisoned(coordinator):
    class BrokenBackend(Backend):
        def resume(self):
            raise RuntimeError("lost device")

    pg = group("actor", BrokenBackend())
    coordinator.transition(True, [pg])
    with pytest.raises(RuntimeError, match="lost device"):
        coordinator.transition(False)
    with pytest.raises(RuntimeError, match="failed communication"):
        coordinator.transition(True, [pg])
    assert coordinator.held


def test_remote_failure_stops_before_next_group(coordinator):
    first, second = group("1", Backend()), group("2", Backend())
    coordinator._gather = lambda value: [value, value] if isinstance(value, tuple) else [value, "peer OOM"]
    with pytest.raises(RuntimeError, match="peer OOM"):
        coordinator.transition(True, [second, first])
    assert first.backend.calls == ["suspend"]
    assert not second.backend.calls
    with pytest.raises(RuntimeError, match="Restart"):
        coordinator.transition(False)


def test_worker_switch_keeps_event_loop_responsive_and_binds_device(monkeypatch):
    from verl.workers import engine_workers

    device = threading.local()
    device.index = 3
    platform = SimpleNamespace(current_device=lambda: device.index, set_device=lambda i: setattr(device, "index", i))
    monkeypatch.setattr(engine_workers, "get_platform", lambda: platform)
    worker = object.__new__(engine_workers.ActorRolloutRefWorker)
    worker._training_comms_lock = threading.Lock()
    worker.actor = worker.ref = None

    async def run():
        loop = asyncio.get_running_loop()
        ready = threading.Event()

        def transition(idle, groups):
            assert idle and device.index == 3
            loop.call_soon_threadsafe(ready.set)
            assert ready.wait(timeout=5), "worker event loop was blocked"

        worker._training_comms = SimpleNamespace(transition=transition)
        await worker.set_training_comms_idle(True)

    asyncio.run(run())


def test_hybrid_sleep_before_resume():
    events = []

    async def record(event):
        events.append(event)

    actor = SimpleNamespace(
        update_weights=lambda **kw: [record(kw["suspend_training_comms"])],
        set_training_comms_idle=lambda idle: [record(idle)],
    )
    replica = SimpleNamespace(sleep=lambda: record("sleep"))
    mgr = CheckpointEngineManager(
        CheckpointEngineConfig(backend="naive"),
        actor,
        replicas=[replica],
        comm_plan=comm.CommSuspendPlan(training=True),
    )
    try:
        mgr.update_weights()
        with pytest.raises(RuntimeError, match="Sleep the hybrid pool"):
            mgr.update_weights()
        mgr.sleep_replicas()
        mgr.resume_training_comms()
        assert events == [True, "sleep", False]
    finally:
        mgr.close()


def test_naive_wake_failure_blocks_weight_export_and_unsafe_resume():
    events = []

    async def update_weights(**kwargs):
        assert kwargs["suspend_training_comms"]
        events.append("suspend")
        raise RuntimeError("KV cache wake failed")

    async def sleep():
        events.append("sleep")

    actor = SimpleNamespace(update_weights=lambda **kw: [update_weights(**kw)])
    mgr = CheckpointEngineManager(
        CheckpointEngineConfig(backend="naive"),
        actor,
        replicas=[SimpleNamespace(sleep=sleep)],
        comm_plan=comm.CommSuspendPlan(training=True),
    )
    try:
        with pytest.raises(RuntimeError, match="KV cache wake failed"):
            mgr.update_weights()
        with pytest.raises(RuntimeError, match="Restart all workers"):
            mgr.sleep_replicas()
        with pytest.raises(RuntimeError, match="Restart all workers"):
            mgr.update_weights()
        assert events == ["suspend", "sleep"]
    finally:
        mgr.close()


def test_failed_resume_cannot_be_retried():
    async def resume(idle):
        assert idle is False
        raise RuntimeError("resume failed")

    actor = SimpleNamespace(update_weights=lambda **kw: [], set_training_comms_idle=lambda idle: [resume(idle)])
    mgr = CheckpointEngineManager(
        CheckpointEngineConfig(backend="naive"),
        actor,
        replicas=[],
        comm_plan=comm.CommSuspendPlan(training=True),
    )
    try:
        mgr.update_weights()
        assert mgr.training_idle
        with pytest.raises(RuntimeError, match="resume failed"):
            mgr.resume_training_comms()
        with pytest.raises(RuntimeError, match="Restart all workers"):
            mgr.resume_training_comms()
        with pytest.raises(RuntimeError, match="Restart all workers"):
            mgr.update_weights()
    finally:
        mgr.close()


def test_profiling_restores_training_groups_only_after_success(monkeypatch):
    from verl.trainer.ppo.v1 import trainer_base

    events = []
    workers = SimpleNamespace(set_training_comms_idle=lambda idle: [idle])
    monkeypatch.setattr(trainer_base.ray, "get", events.extend)
    with trainer_base._profile_with_idle_training(workers, enabled=True):
        events.append("sleep")
    assert events == [True, "sleep", False]

    events.clear()
    with pytest.raises(ValueError, match="engine initialization"):
        with trainer_base._profile_with_idle_training(workers, enabled=True):
            raise ValueError("engine initialization")
    assert events == [True]
