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

"""CPU tests for the rollout-side fault tolerance (verl/workers/rollout/).

Long-term guards only: the owned-process identity probe and cleanup ladder,
the engine failure receipt, the replica restart relaunch and its shutdown
witness, ABA-safe load-balancer updates, the supervisor's recovery, terminal,
hang and startup-gate rules, the generation-readiness probe, and the client replay
bounds.
"""

import asyncio
import time
from types import SimpleNamespace

import psutil
import pytest
import ray

import verl.checkpoint_engine.base as base_mod
import verl.workers.rollout.fault_tolerance as ft_module
import verl.workers.rollout.replica as replica_module
from verl.workers.rollout.fault_tolerance import (
    EngineProcessAccounting,
    ReplicaFaultSupervisor,
    ReplicaRestartError,
    ReplicaRuntimeState,
    RestartBudget,
    WeightSourceOverride,
    verify_process_dead,
)
from verl.workers.rollout.llm_server import LLMServerClient
from verl.workers.rollout.replica import RolloutMode, RolloutReplica, TokenOutput, engine_failure_receipt
from verl.workers.rollout.router import GlobalRequestLoadBalancer


def _spawn_child(lifetime: int = 300) -> psutil.Popen:
    return psutil.Popen(["sleep", str(lifetime)])


def test_process_identity_probe_and_owned_cleanup_ladder():
    child = _spawn_child()
    pid, create_time = child.pid, child.create_time()
    assert not verify_process_dead(pid, create_time)  # a live process is never dead
    assert verify_process_dead(pid, create_time + 999.0)  # recycled pid: the identity is gone
    child.kill()
    child.wait()
    assert verify_process_dead(pid, create_time)

    accounting = EngineProcessAccounting()
    children = [_spawn_child() for _ in range(2)]
    accounting.record()
    identities = [(c.pid, c.create_time()) for c in children]
    accounting.shutdown_owned(wait_s=1.0, term_s=1.0, kill_s=1.0)
    for owned_pid, owned_ct in identities:
        assert verify_process_dead(owned_pid, owned_ct)


def test_engine_failure_receipt_carries_no_tokens():
    """The receipt only signals the failure: whatever the engine produced
    before dying is dropped, the client replays the whole request."""
    receipt = engine_failure_receipt(42)
    assert receipt.token_ids == []
    assert receipt.log_probs is None
    assert receipt.stop_reason == "engine_failed"
    assert receipt.extra_fields == {"engine_failed": True, "global_steps": 42}

    assert engine_failure_receipt(None).extra_fields["global_steps"] is None


def _fake_rollout_config(tp=1):
    return SimpleNamespace(
        tensor_model_parallel_size=tp,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
        prefix_cache_namespace=None,
    )


@ray.remote
class _FakeServerActor:
    async def shutdown(self):
        proc = psutil.Process()
        return proc.pid, proc.create_time()

    async def check_health(self):
        return None


@ray.remote
class _FakeWorkerActor:
    pass


class _RespawningWorkerGroup:
    """Stands in for RayWorkerGroup: hands out the next batch of fake checkpoint-engine workers."""

    spawn_calls: list[dict] = []

    def __init__(self, **kwargs):
        self._kwargs = kwargs
        type(self).spawn_calls.append(dict(kwargs))
        self.workers = [_FakeWorkerActor.remote(), _FakeWorkerActor.remote()]


class _FakeReplica(RolloutReplica):
    """Minimal concrete replica: records the relaunch instead of starting engines."""

    def __init__(self, **kwargs):
        super().__init__(config=_fake_rollout_config(), model_config=SimpleNamespace(), **kwargs)
        self.relaunch_calls: list[dict] = []

    async def launch_servers(self, weight_source=None):
        self.relaunch_calls.append({"weight_source": weight_source})
        self.servers = [_FakeServerActor.remote()]
        self._server_handle = self.servers[0]
        self._server_address = f"fake-{self.replica_rank}"


@pytest.fixture()
def replica():
    ray.init(ignore_reinit_error=True)
    instance = _FakeReplica(replica_rank=0, gpus_per_node=2)
    instance.rollout_mode = RolloutMode.STANDALONE
    instance.resource_pool = object()
    instance.workers = [_FakeWorkerActor.remote() for _ in range(2)]
    instance.servers = [_FakeServerActor.remote()]
    return instance


def test_restart_replaces_workers_and_servers(replica, monkeypatch):
    monkeypatch.setattr(replica_module, "RayWorkerGroup", _RespawningWorkerGroup)
    old_workers = list(replica.workers)
    old_server = replica.servers[0]

    asyncio.run(replica.restart())

    assert replica.relaunch_calls == [{"weight_source": None}]
    assert replica.workers != old_workers
    assert replica.servers != [old_server]
    assert replica._restart_in_progress is False
    assert _RespawningWorkerGroup.spawn_calls[-1]["name_prefix"] == "rollout_standalone_0"

    # The weight source rides restart -> launch_servers (checkpoint cold start).
    override = WeightSourceOverride(model_path="/ckpt/global_step_8/actor/huggingface", global_steps=8)
    asyncio.run(replica.restart(weight_source=override))
    assert replica.relaunch_calls[-1] == {"weight_source": override}


def test_restart_witness_refuses_when_server_process_survives(replica, monkeypatch):
    """Fail-closed: the shutdown() identity never dies -> no relaunch."""

    @ray.remote
    class _IdentityActor:
        def identity(self):
            proc = psutil.Process()
            return proc.pid, proc.create_time()

    @ray.remote
    class _UndyingServerActor:
        def __init__(self, foreign_identity):
            self._foreign_identity = foreign_identity  # a live foreign process

        async def shutdown(self):
            return self._foreign_identity

    buddy = _IdentityActor.remote()
    foreign = ray.get(buddy.identity.remote())
    replica.servers = [_UndyingServerActor.remote(foreign)]

    async def must_not_relaunch():
        raise AssertionError("relaunch must not happen after a failed witness")

    replica.launch_servers = must_not_relaunch
    with pytest.raises(ReplicaRestartError, match="witness probe"):
        asyncio.run(replica.restart())


@pytest.fixture(scope="module")
def ray_ctx():
    ray.init(ignore_reinit_error=True)
    yield
    ray.shutdown()


@ray.remote
class _DummyServer:
    def ping(self):
        return "pong"


def _make_lb(servers: dict) -> "ray.actor.ActorHandle":
    return ray.remote(GlobalRequestLoadBalancer).remote(servers=servers)


def test_remove_server_if_current_rejects_foreign_handle(ray_ctx):
    old_server, replacement = _DummyServer.remote(), _DummyServer.remote()
    lb = _make_lb({"s1": replacement})
    # A late removal issued against the OLD actor at the same address must not
    # remove the replacement.
    assert ray.get(lb.remove_server_if_current.remote("s1", old_server)) is False
    assert ray.get(lb.get_all_servers.remote()) == ["s1"]


def test_release_server_with_expected_handle_ignores_late_release(ray_ctx):
    old_server, replacement = _DummyServer.remote(), _DummyServer.remote()
    lb = _make_lb({"s1": replacement})
    ray.get(lb.acquire_server.remote("req-1"))  # replacement now has inflight 1
    # Late release from the replaced actor: must not decrement the replacement.
    ray.get(lb.release_server.remote("s1", expected_handle=old_server))
    status = ray.get(lb.get_status.remote())
    assert status["servers"]["s1"] == 1

    # Release with the correct handle still works.
    ray.get(lb.release_server.remote("s1", expected_handle=replacement))
    status = ray.get(lb.get_status.remote())
    assert status["servers"]["s1"] == 0


def _supervisor_with_fake_manager(config=None, rollout_config=None):
    rollout_config = rollout_config or SimpleNamespace(
        name="vllm",
        nnodes=1,
        disaggregation=SimpleNamespace(enabled=False),
        checkpoint_engine=SimpleNamespace(backend="nccl"),
        quantization=SimpleNamespace(enabled=False),
    )
    manager = SimpleNamespace(
        rollout_config=rollout_config,
        model_config=SimpleNamespace(lora_rank=0),
        rollout_replicas=[],
        server_addresses=[],
        config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=None)),
        global_load_balancer=None,
        _group_generation=0,
        _fatal_error=None,
    )
    manager.invalidate_group = lambda: manager.__setattr__("_group_generation", manager._group_generation + 1)
    manager.mark_fatal = lambda message: manager.__setattr__("_fatal_error", message)
    supervisor = ReplicaFaultSupervisor(manager=manager, config=config or SimpleNamespace())
    return supervisor, manager


class _FakeRolloutReplica:
    def __init__(self, rank, suffix=""):
        self.replica_rank = rank
        self.name_suffix = suffix
        self.workers = [SimpleNamespace()]


async def _async_value(value):
    return value


def _stub_recovery_steps(supervisor):
    """Fence the LB/register/verify edges; keep the real recovery sequencing."""
    supervisor._isolate = lambda replica, key: _async_value(None)
    supervisor._register = lambda replica, key: _async_value(None)


class TestSupervisor:
    def test_cold_start_fallback_stays_syncable_and_promotes_on_sync(self):
        """The checkpoint cold-start walk: restart(weight_source) -> stamp ->
        verify. The rebuild is up but VERIFYING fails — the replica falls back
        to the deferred-weight-sync semantics (COLD_START) rather than staying
        ISOLATED: its server answers the health probe, so it would not be
        convicted again, and an unverified engine must not be re-registered as
        it is. The next sync's notification finishes recovery — and only a
        sync whose version the replica actually holds may promote it."""
        supervisor, manager = _supervisor_with_fake_manager()
        override = WeightSourceOverride(model_path="/ckpt/global_step_8/actor/huggingface", global_steps=8)
        supervisor._plan_weight_source = lambda: _async_value(override)
        _stub_recovery_steps(supervisor)
        replica = _FakeRolloutReplica(0)
        sources = []
        stamp = {"version": None}
        healthy = {"now": False}

        async def _restart(*, weight_source=None):
            sources.append(weight_source)
            return None

        async def _check_health():
            if not healthy["now"]:
                raise RuntimeError("not healthy yet")

        async def _stamp(version):
            stamp["version"] = version

        replica.restart = _restart
        replica.check_health = _check_health
        replica.servers = [
            SimpleNamespace(
                set_global_steps=SimpleNamespace(remote=_stamp),
                get_global_steps=SimpleNamespace(remote=lambda: _async_value(stamp["version"])),
            )
        ]
        manager.rollout_replicas = [replica]

        asyncio.run(supervisor._handle_confirmed_fault(replica, "0", None))

        snapshot = supervisor.get_membership()
        assert sources == [override]
        assert manager._group_generation == 1  # fencing generation bumped at conviction
        assert supervisor.get_state("0") == ReplicaRuntimeState.COLD_START
        # Back on the syncable set; nothing serves and nothing recovers by
        # itself, so a starved trainer must fail instead of waiting.
        assert snapshot.replicas == [replica]
        assert snapshot.hang_reason is not None

        registered = []

        def _fake_register(replica, key):
            registered.append(key)
            supervisor._states[key] = ReplicaRuntimeState.SERVING  # the real _register owns this flip
            return _async_value(None)

        supervisor._register = _fake_register
        healthy["now"] = True
        assert stamp["version"] == 8  # the cold start stamped the checkpoint version
        # A sync this replica was not part of (a different version) must not
        # promote it: it would serve without the trainer's weights.
        asyncio.run(supervisor.weight_sync_succeeded(global_steps=12))
        assert registered == []
        assert supervisor.get_state("0") == ReplicaRuntimeState.COLD_START
        # Without a version to compare nothing is promoted either.
        asyncio.run(supervisor.weight_sync_succeeded())
        assert registered == []

        # The next sync installs version 12 on it; its notification finishes recovery.
        stamp["version"] = 12
        asyncio.run(supervisor.weight_sync_succeeded(global_steps=12))
        assert registered == ["0"]
        assert supervisor.get_state("0") == ReplicaRuntimeState.SERVING

    def test_hang_rule_counts_a_stalled_restart_as_unavailable(self):
        """A restart in progress is given time; one that overstays the stall
        bound is a hung relaunch and must fail a starved trainer instead of
        holding the job forever."""
        supervisor, manager = _supervisor_with_fake_manager()
        manager.rollout_replicas = [_FakeRolloutReplica(0)]
        supervisor._states["0"] = ReplicaRuntimeState.RESTARTING

        supervisor._restarting_since["0"] = time.monotonic() - 10.0
        assert supervisor.get_membership().hang_reason is None

        supervisor._restarting_since["0"] = time.monotonic() - ft_module._RESTART_STALL_S - 1.0
        reason = supervisor.get_membership().hang_reason
        assert reason is not None and "restarting_stalled=1" in reason

    def test_budget_exhaustion_goes_dead_and_marks_fatal(self):
        supervisor, manager = _supervisor_with_fake_manager()
        supervisor._budgets["0"] = RestartBudget(max_restarts=1, window_s=3600.0, cooldown_s=0.0)
        supervisor._budgets["0"].try_acquire_state()
        replica = _FakeRolloutReplica(0)
        manager.rollout_replicas = [replica]

        asyncio.run(supervisor._handle_confirmed_fault(replica, "0", None))

        assert supervisor.get_state("0") == ReplicaRuntimeState.DEAD
        # Fatal lives on the manager (the membership authority) — the
        # pulled snapshot propagates it to the checkpoint manager — and DEAD
        # replicas are fenced out of the sync group entirely.
        assert manager._fatal_error is not None
        snapshot = supervisor.get_membership()
        assert snapshot.fatal_error is not None
        assert snapshot.replicas == []

        # Anti-flap: a cooldown rejection is pacing, not a terminal verdict.
        pacing = RestartBudget(max_restarts=2, window_s=3600.0, cooldown_s=60.0)
        pacing.try_acquire_state()
        assert pacing.try_acquire_state() == "cooldown"

    def test_applicability_gates(self, monkeypatch):
        for bad in [
            dict(name="trtllm"),
            dict(name="sglang"),  # the server-side restart contract is not implemented this phase
            dict(nnodes=2),
            dict(disaggregation=SimpleNamespace(enabled=True)),
            dict(checkpoint_engine=SimpleNamespace(backend="delta_sharded")),
            dict(engine_kwargs={"vllm": {"distributed_executor_backend": "ray"}}),
            dict(engine_kwargs={"vllm": {"weight_transfer_config": {"backend": "sharded_rdt"}}}),
            dict(quantization=SimpleNamespace(enabled=True)),
        ]:
            base = SimpleNamespace(
                name="vllm",
                nnodes=1,
                disaggregation=SimpleNamespace(enabled=False),
                checkpoint_engine=SimpleNamespace(backend="nccl"),
                quantization=SimpleNamespace(enabled=False),
            )
            for key, value in bad.items():
                setattr(base, key, value)
            supervisor, _ = _supervisor_with_fake_manager(rollout_config=base)
            with pytest.raises(NotImplementedError):
                supervisor._validate_applicability()

        supervisor, _ = _supervisor_with_fake_manager()
        supervisor._validate_applicability()  # vLLM standalone stays in scope
        for executor in (None, "mp"):
            in_scope = SimpleNamespace(name="vllm", nnodes=1)
            if executor is not None:
                in_scope.engine_kwargs = {"vllm": {"distributed_executor_backend": executor}}
            ReplicaFaultSupervisor.validate_applicability(in_scope)

        monkeypatch.setattr(
            base_mod.CheckpointEngineRegistry, "get", lambda backend: SimpleNamespace(is_vllm_native=True)
        )
        rollout_cfg = SimpleNamespace(name="vllm", nnodes=1, checkpoint_engine=SimpleNamespace(backend="custom"))
        with pytest.raises(NotImplementedError, match="vLLM-native"):
            ReplicaFaultSupervisor.validate_applicability(rollout_cfg)

        # An engine without the fencing parameter would only fail at the first
        # sync after a conviction.
        strict_engine = type("StrictEngine", (), {"init_process_group": lambda self, rank, world_size: None})
        monkeypatch.setattr(base_mod.CheckpointEngineRegistry, "get", lambda backend: strict_engine)
        with pytest.raises(NotImplementedError, match="group_generation"):
            ReplicaFaultSupervisor.validate_applicability(rollout_cfg)

        for knob in ({"min_alive_ratio": 1.5}, {"probe_interval_s": 0.0}, {"weight_source": "chekpoint"}):
            rollout_cfg = SimpleNamespace(name="vllm", nnodes=1, fault_tolerance=SimpleNamespace(enabled=True, **knob))
            with pytest.raises(ValueError, match="rollout.fault_tolerance"):
                ReplicaFaultSupervisor.validate_applicability(rollout_cfg)


def _receipt_output():
    return TokenOutput(
        token_ids=[7],
        log_probs=None,
        stop_reason="engine_failed",
        extra_fields={"engine_failed": True, "global_steps": 5},
    )


def _client_config(enabled=True, probe_interval_s=0.5, max_request_replays=3):
    fault_tolerance = SimpleNamespace(
        enabled=enabled, probe_interval_s=probe_interval_s, max_request_replays=max_request_replays
    )
    return SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(fault_tolerance=fault_tolerance, name="vllm"))
    )


@ray.remote
class _FlakyServer:
    def __init__(self, script, hang_s=0.0):
        self.script = list(script)
        self.hang_s = hang_s
        self.recover_flags = []

    async def generate(self, *, request_id, prompt_ids, sampling_params, session_id=None, **kwargs):
        self.recover_flags.append(kwargs.get("recover_engine_failure", "absent"))
        await asyncio.sleep(self.hang_s)
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step

    def get_recover_flags(self):
        return list(self.recover_flags)


def test_replay_budget_from_config_stops_the_replay():
    ray.init(ignore_reinit_error=True)
    interval = 0.05
    max_request_replays = 2

    async def scenario():
        # The manager never fences this server out, so every attempt fails there.
        server = _FlakyServer.remote([_receipt_output() for _ in range(4)])
        lb = _make_lb({"solo": server})
        client = LLMServerClient(
            config=_client_config(probe_interval_s=interval, max_request_replays=max_request_replays),
            load_balancer_handle=lb,
        )

        raised = None
        try:
            await asyncio.wait_for(client.generate("req-3", prompt_ids=[1], sampling_params={}), timeout=30)
        except RuntimeError as exc:
            raised = exc

        assert raised is not None and f"after {max_request_replays} failed replays" in str(raised)
        assert len(ray.get(server.get_recover_flags.remote())) == 1 + max_request_replays
        assert ray.get(lb.get_all_servers.remote()) == ["solo"]

    asyncio.run(scenario())


def test_fault_tolerance_disabled_keeps_current_behavior():
    ray.init(ignore_reinit_error=True)

    async def scenario():
        server = _FlakyServer.remote([_receipt_output()])
        lb = _make_lb({"solo": server})
        client = LLMServerClient(config=_client_config(enabled=False), load_balancer_handle=lb)

        output = await client.generate("req-5", prompt_ids=[1], sampling_params={})
        assert output.stop_reason == "engine_failed"
        # Fault tolerance disabled: no receipt flag, no interception, no fencing.
        assert ray.get(server.get_recover_flags.remote()) == ["absent"]
        assert ray.get(lb.get_all_servers.remote()) == ["solo"]

    asyncio.run(scenario())


def test_generation_probe_follows_the_liveness_check():
    """The generation-readiness probe behind ``check_health``: nothing to call on an engine without
    it (older vLLM) and skipped while generation is paused; otherwise an engine that stopped
    generating is reported, unless the probe itself could not run the model — inconclusive, not a
    fault."""

    class EngineUnhealthyError(Exception):
        def __init__(self, reason):
            self.reason = reason

    health = {"reason": None}
    calls = []

    async def _generate_probe(timeout_s):
        calls.append(timeout_s)
        if health["reason"] is not None:
            raise EngineUnhealthyError(health["reason"])

    engine = SimpleNamespace(check_health_generate=_generate_probe)

    asyncio.run(ft_module.probe_generation(SimpleNamespace(), paused=False))  # older vLLM
    asyncio.run(ft_module.probe_generation(engine, paused=True))  # weight sync in progress
    assert calls == []

    asyncio.run(ft_module.probe_generation(engine, paused=False))  # healthy
    health["reason"] = "probe_failed"
    asyncio.run(ft_module.probe_generation(engine, paused=False))  # inconclusive
    assert calls == [ft_module._GENERATE_PROBE_TIMEOUT_S] * 2

    health["reason"] = "probe_timeout"
    with pytest.raises(EngineUnhealthyError):
        asyncio.run(ft_module.probe_generation(engine, paused=False))
