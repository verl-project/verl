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
the engine failure receipt, the replica restart relaunch, its shutdown witness and its
fail-closed refusal, ABA-safe load-balancer updates, the polling round's conviction rules, the
supervisor's recovery, terminal, hang and startup-gate rules, the starved-sample
check, the generation-readiness probe, and the client replay bounds.
"""

import asyncio
import logging
import time
from pathlib import Path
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
    RolloutAvailability,
    WeightSourceOverride,
    confirm_process_dead,
    make_starved_check,
    run_on_node,
    unlink_stale_weight_transfer_sockets,
    verify_process_dead,
)
from verl.workers.rollout.llm_server import LLMServerClient
from verl.workers.rollout.replica import RolloutMode, RolloutReplica, TokenOutput, engine_failure_receipt
from verl.workers.rollout.router import GlobalRequestLoadBalancer
from verl.workers.rollout.vllm.utils.weight_transfer_sockets import weight_transfer_socket_path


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
        self.server_node_id = ray.get_runtime_context().get_node_id()


@pytest.fixture()
def replica():
    ray.init(ignore_reinit_error=True)
    instance = _FakeReplica(replica_rank=0, gpus_per_node=2)
    instance.rollout_mode = RolloutMode.STANDALONE
    instance.resource_pool = SimpleNamespace(pgs=["pool-pg"])
    instance.workers = [_FakeWorkerActor.remote() for _ in range(2)]
    instance.servers = [_FakeServerActor.remote()]
    instance.server_node_id = ray.get_runtime_context().get_node_id()
    return instance


@pytest.fixture()
def master_lookup(monkeypatch):
    """The lookup of the pool's master address, answered without Ray."""

    def resolved(**kwargs):
        future = asyncio.get_running_loop().create_future()
        future.set_result(("master", 29500))
        return future

    monkeypatch.setattr(
        replica_module,
        "get_master_addr_port",
        SimpleNamespace(options=lambda **options: SimpleNamespace(remote=resolved)),
    )


def test_restart_replaces_workers_and_servers(replica, master_lookup, monkeypatch):
    monkeypatch.setattr(replica_module, "RayWorkerGroup", _RespawningWorkerGroup)
    old_workers = list(replica.workers)
    old_server = replica.servers[0]

    asyncio.run(replica.restart())

    assert replica.relaunch_calls == [{"weight_source": None}]
    assert replica.workers != old_workers
    assert replica.servers != [old_server]
    assert replica._restart_in_progress is False
    assert _RespawningWorkerGroup.spawn_calls[-1]["name_prefix"] == "rollout_standalone_0"
    respawn = _RespawningWorkerGroup.spawn_calls[-1]
    assert (respawn["master_addr"], respawn["master_port"]) == ("master", 29500)

    # The weight source rides restart -> launch_servers (checkpoint cold start).
    override = WeightSourceOverride(model_path="/ckpt/global_step_8/actor/huggingface", global_steps=8)
    asyncio.run(replica.restart(weight_source=override))
    assert replica.relaunch_calls[-1] == {"weight_source": override}


def test_restart_tears_down_around_a_server_actor_that_is_already_dead(replica, master_lookup, monkeypatch):
    """The teardown does not depend on the old server's cooperation: a server actor that is
    already dead, so that its shutdown cannot even be called, still ends with the old actor
    gone and a relaunch."""
    monkeypatch.setattr(replica_module, "RayWorkerGroup", _RespawningWorkerGroup)
    old_server = _FakeServerActor.remote()
    ray.kill(old_server, no_restart=True)
    replica.servers = [old_server]

    asyncio.run(replica.restart())

    with pytest.raises(ray.exceptions.RayActorError):
        ray.get(old_server.check_health.remote(), timeout=30)
    assert replica.servers != [old_server]


def test_restart_fails_when_the_server_shutdown_is_refused(replica, master_lookup, monkeypatch):
    """Fail-closed: a shutdown() that raises (the cleanup ladder refused: an engine process
    survived it) fails the restart; the old server stays registered for the retry, the workers
    are not killed and nothing relaunches."""

    @ray.remote
    class _RefusingServerActor:
        async def shutdown(self):
            raise ReplicaRestartError("owned engine process survived the cleanup ladder")

        async def check_health(self):
            return None

    monkeypatch.setattr(replica_module, "RayWorkerGroup", _RespawningWorkerGroup)
    server = _RefusingServerActor.remote()
    replica.servers = [server]
    old_workers = list(replica.workers)
    spawns = len(_RespawningWorkerGroup.spawn_calls)

    with pytest.raises(ReplicaRestartError, match="survived the cleanup ladder"):
        asyncio.run(replica.restart())

    assert replica.servers == [server] and replica.workers == old_workers
    assert ray.get(server.check_health.remote(), timeout=30) is None
    assert replica.relaunch_calls == []
    assert len(_RespawningWorkerGroup.spawn_calls) == spawns
    assert replica._restart_in_progress is False


def test_restart_refuses_when_server_process_survives(replica, monkeypatch):
    """Fail-closed: the shutdown() identity never dies -> no relaunch."""
    monkeypatch.setattr(ft_module, "_PROCESS_DEATH_CONFIRM_WINDOW_S", 2.0)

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
    with pytest.raises(ReplicaRestartError, match="could not confirm that process"):
        asyncio.run(replica.restart())
    assert replica.servers == []  # no half-registered state survives a failed restart
    # Retry while the witness process is still alive must keep refusing to relaunch.
    with pytest.raises(ReplicaRestartError, match="could not confirm that process"):
        asyncio.run(replica.restart())


def test_run_on_node_executes_on_the_requested_node(monkeypatch):
    ray.init(ignore_reinit_error=True)
    node_id = ray.get_runtime_context().get_node_id()

    assert asyncio.run(run_on_node(node_id, lambda: "done", timeout=30.0)) == "done"
    with pytest.raises(ReplicaRestartError, match="node of the replica is unknown"):
        asyncio.run(run_on_node(None, lambda: "elsewhere", timeout=30.0))


def test_run_on_node_reports_a_node_outside_the_cluster():
    """A replica's node can be gone by the time a restart looks at it. Ray refuses a task pinned
    to a node that is not in the cluster; the refusal must reach the caller as a restart error,
    and this process (the submitter) must still be running afterwards."""
    ray.init(ignore_reinit_error=True)

    with pytest.raises(ReplicaRestartError, match="cannot run a task on node"):
        asyncio.run(run_on_node("0" * 55 + "1", lambda: "elsewhere", timeout=5.0))


def test_run_on_node_bounds_the_step_not_the_worker_startup(monkeypatch):
    """The timeout is for the step itself: a worker that is still starting gets an allowance on
    top of it, so a slow first import on the node does not fail a healthy restart."""
    ray.init(ignore_reinit_error=True)
    node_id = ray.get_runtime_context().get_node_id()

    def _block(seconds):
        time.sleep(seconds)
        return "done"

    # Longer than its own bound, inside the bound plus the allowance.
    assert asyncio.run(run_on_node(node_id, _block, 0.6, timeout=0.2)) == "done"

    monkeypatch.setattr(ft_module, "_NODE_TASK_STARTUP_ALLOWANCE_S", 0.0)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(run_on_node(node_id, _block, 0.6, timeout=0.2))


def test_run_on_node_reports_a_node_that_leaves_before_scheduling(monkeypatch):
    """Ray can refuse the task with its own error class; the caller sees a restart error."""
    ray.init(ignore_reinit_error=True)

    async def _wait_for(task, timeout):
        raise ft_module.ray.exceptions.TaskUnschedulableError("The node with id x that the task is pinned to is dead.")

    monkeypatch.setattr(ft_module.asyncio, "wait_for", _wait_for)
    node_id = ray.get_runtime_context().get_node_id()
    with pytest.raises(ReplicaRestartError, match="cannot run a task on node"):
        asyncio.run(run_on_node(node_id, lambda: "never runs", timeout=30.0))


def test_confirm_process_dead_fails_closed_while_the_process_lives(monkeypatch):
    ray.init(ignore_reinit_error=True)
    node_id = ray.get_runtime_context().get_node_id()
    monkeypatch.setattr(ft_module, "_PROCESS_DEATH_CONFIRM_WINDOW_S", 2.0)

    child = _spawn_child()
    with pytest.raises(ReplicaRestartError, match="could not confirm that process"):
        asyncio.run(confirm_process_dead(node_id, child.pid, child.create_time()))

    child.kill()
    child.wait()
    asyncio.run(confirm_process_dead(node_id, child.pid, child.create_time()))


def test_applicability_allows_a_multi_node_rollout_and_rejects_a_multi_node_replica():
    def rollout_config(tp, gpus_per_node, nnodes):
        return SimpleNamespace(
            name="vllm",
            nnodes=nnodes,
            n_gpus_per_node=gpus_per_node,
            tensor_model_parallel_size=tp,
            data_parallel_size=1,
            pipeline_model_parallel_size=1,
            disaggregation=SimpleNamespace(enabled=False),
            checkpoint_engine=SimpleNamespace(backend="nccl"),
            quantization=SimpleNamespace(enabled=False),
        )

    # Replicas may sit on any number of nodes; each one has to fit on a single node.
    ReplicaFaultSupervisor.validate_applicability(rollout_config(tp=2, gpus_per_node=4, nnodes=3))
    with pytest.raises(NotImplementedError, match="single-node rollout replicas"):
        ReplicaFaultSupervisor.validate_applicability(rollout_config(tp=8, gpus_per_node=4, nnodes=1))


class _LogCapture(logging.Handler):
    """Collects what the fault-tolerance logger emits (it does not propagate to the root logger)."""

    def __init__(self):
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def test_supervisor_reports_through_its_own_handler_and_leaves_the_root_logger_alone(monkeypatch):
    """The supervisor's records go out through a handler of its own; starting it must not add
    a handler to the root logger of the manager process, which would change how every other
    logger there reports."""
    supervisor = ReplicaFaultSupervisor(
        SimpleNamespace(config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=None))),
        SimpleNamespace(weight_source="checkpoint"),
        rollout_config=SimpleNamespace(),
        model_config=SimpleNamespace(),
    )
    monkeypatch.setattr(supervisor, "_validate_applicability", lambda: None)  # the gate has its own tests
    root_handlers = list(logging.getLogger().handlers)

    async def run():
        supervisor.start()
        supervisor._poll_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await supervisor._poll_task

    asyncio.run(run())

    assert logging.getLogger().handlers == root_handlers
    assert ft_module.logger.propagate is False
    assert any(isinstance(handler, logging.StreamHandler) for handler in ft_module.logger.handlers)


def test_plan_weight_source_locates_the_checkpoint_on_the_replica_node(tmp_path, monkeypatch):
    ray.init(ignore_reinit_error=True)
    node_id = ray.get_runtime_context().get_node_id()
    # Record where each lookup is sent: on a one-node cluster the manager's node and the
    # replica's node are the same, so only the request tells them apart.
    asked = []
    run = ft_module.run_on_node

    async def _recording_run_on_node(node_id, fn, *args, timeout):
        asked.append((node_id, fn))
        return await run(node_id, fn, *args, timeout=timeout)

    monkeypatch.setattr(ft_module, "run_on_node", _recording_run_on_node)
    manager = SimpleNamespace(config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=None)))
    supervisor = ReplicaFaultSupervisor(
        manager,
        SimpleNamespace(weight_source="checkpoint"),
        rollout_config=SimpleNamespace(),
        model_config=SimpleNamespace(),
    )
    replica = SimpleNamespace(server_node_id=node_id)

    # No checkpoint root configured: defer to the next weight sync.
    assert asyncio.run(supervisor._plan_weight_source(replica)) is None

    # A root the replica's node cannot see: defer, and name both possible causes.
    manager.config.trainer.default_local_dir = str(tmp_path / "missing")
    log = _LogCapture()
    ft_module.logger.addHandler(log)
    try:
        assert asyncio.run(supervisor._plan_weight_source(replica)) is None
    finally:
        ft_module.logger.removeHandler(log)
    assert any("no checkpoint has been saved yet, or the directory is not visible" in m for m in log.messages)

    # A committed checkpoint: cold start from its HF export.
    root = tmp_path / "ckpt"
    export = root / "global_step_3" / "actor" / "huggingface"
    export.mkdir(parents=True)
    (root / "latest_checkpointed_iteration.txt").write_text("3")
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        (export / name).write_text("")
    manager.config.trainer.default_local_dir = str(root)
    assert asyncio.run(supervisor._plan_weight_source(replica)) == WeightSourceOverride(
        model_path=str(export), global_steps=3
    )
    # Two lookups were sent, each to the replica's node.
    assert asked == [(node_id, ft_module._locate_cold_start_checkpoint)] * 2


def test_stale_weight_transfer_sockets_are_removed_for_the_restarted_replica_only():
    """The cleanup removes the sockets the weight senders name (both go through the one
    naming rule), and only those of the restarted replica."""
    ray.init(ignore_reinit_error=True)
    job_id = ray.get_runtime_context().get_job_id()
    mine = [Path(weight_transfer_socket_path(job_id, 7, rank)) for rank in (0, 1)]
    other = Path(weight_transfer_socket_path(job_id, 8, 0))
    for path in [*mine, other]:
        path.write_text("")
    try:
        asyncio.run(
            run_on_node(ray.get_runtime_context().get_node_id(), unlink_stale_weight_transfer_sockets, 7, timeout=30.0)
        )
        assert [path.exists() for path in mine] == [False, False]
        assert other.exists()
    finally:
        other.unlink(missing_ok=True)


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
        # Three distinct failing servers rotated into routing after each failure so
        # each replay hits a fresh actor and exhausts max_request_replays cleanly.
        s0 = _FlakyServer.remote([_receipt_output()])
        s1 = _FlakyServer.remote([_receipt_output()])
        s2 = _FlakyServer.remote([_receipt_output()])
        lb = _make_lb({"s0": s0})
        client = LLMServerClient(
            config=_client_config(probe_interval_s=interval, max_request_replays=max_request_replays),
            load_balancer_handle=lb,
        )

        async def rotate_servers():
            for old_name, new_name, new_srv in [("s0", "s1", s1), ("s1", "s2", s2)]:
                # Wait until the current server has been hit once, then swap it out.
                while not ray.get(
                    (s0 if old_name == "s0" else s1).get_recover_flags.remote()
                ):
                    await asyncio.sleep(0.02)
                ray.get(lb.remove_servers.remote([old_name]))
                ray.get(lb.add_servers.remote({new_name: new_srv}))

        rotator = asyncio.create_task(rotate_servers())
        raised = None
        try:
            await asyncio.wait_for(client.generate("req-3", prompt_ids=[1], sampling_params={}), timeout=30)
        except RuntimeError as exc:
            raised = exc
        finally:
            await rotator

        assert raised is not None and f"after {max_request_replays} failed replays" in str(raised)
        assert len(ray.get(s0.get_recover_flags.remote())) == 1
        assert len(ray.get(s1.get_recover_flags.remote())) == 1
        assert len(ray.get(s2.get_recover_flags.remote())) == 1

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


def test_client_keeps_the_release_call_shape_without_fault_tolerance():
    """With fault tolerance off the client releases the server the way it always did: a subclass
    that overrides the private release hook with the two-argument signature keeps working."""
    released = []

    class _LegacyClient(LLMServerClient):
        def _release_server(self, server_id, request_id=None):
            released.append((server_id, request_id))
            super()._release_server(server_id, request_id=request_id)

    ray.init(ignore_reinit_error=True)

    async def scenario():
        output = TokenOutput(token_ids=[7], log_probs=None, stop_reason="stop", extra_fields={})
        lb = _make_lb({"solo": _FlakyServer.remote([output])})
        client = _LegacyClient(config=_client_config(enabled=False), load_balancer_handle=lb)

        replayed = await client.generate("req-9", prompt_ids=[1], sampling_params={})

        assert replayed.token_ids == [7]

    asyncio.run(scenario())
    assert released == [("solo", "req-9")]


def test_raised_engine_failure_is_replayed_like_the_receipt():
    """A server that raises its engine's death instead of returning the receipt gets the same
    treatment: the request is replayed under the same budget."""

    class EngineDeadError(Exception):
        """Named like vLLM's error class, which is what the failure classes match on."""

    ray.init(ignore_reinit_error=True)

    async def scenario():
        output = TokenOutput(token_ids=[7], log_probs=None, stop_reason="stop", extra_fields={})
        failed = _FlakyServer.remote([EngineDeadError("engine core died")])
        replacement = _FlakyServer.remote([output])
        lb = _make_lb({"s0": failed})
        client = LLMServerClient(
            config=_client_config(probe_interval_s=0.05, max_request_replays=2), load_balancer_handle=lb
        )

        async def swap_to_healthy():
            while not ray.get(failed.get_recover_flags.remote()):
                await asyncio.sleep(0.02)
            ray.get(lb.remove_servers.remote(["s0"]))
            ray.get(lb.add_servers.remote({"s1": replacement}))

        swapper = asyncio.create_task(swap_to_healthy())
        replayed = await asyncio.wait_for(client.generate("req-7", prompt_ids=[1], sampling_params={}), timeout=30)
        await swapper

        assert replayed.token_ids == [7]
        assert ray.get(failed.get_recover_flags.remote()) == [True]
        assert ray.get(replacement.get_recover_flags.remote()) == [True]

        # A raised failure counts like the receipt: the budget stops the replay.
        d0 = _FlakyServer.remote([EngineDeadError("engine core died")])
        d1 = _FlakyServer.remote([EngineDeadError("engine core died")])
        d2 = _FlakyServer.remote([EngineDeadError("engine core died")])
        lb2 = _make_lb({"d0": d0})
        client = LLMServerClient(
            config=_client_config(probe_interval_s=0.05, max_request_replays=2),
            load_balancer_handle=lb2,
        )

        async def rotate_dead():
            for old_name, old_srv, new_name, new_srv in [("d0", d0, "d1", d1), ("d1", d1, "d2", d2)]:
                while not ray.get(old_srv.get_recover_flags.remote()):
                    await asyncio.sleep(0.02)
                ray.get(lb2.remove_servers.remote([old_name]))
                ray.get(lb2.add_servers.remote({new_name: new_srv}))

        rotator = asyncio.create_task(rotate_dead())
        try:
            with pytest.raises(RuntimeError, match="after 2 failed replays"):
                await asyncio.wait_for(client.generate("req-8", prompt_ids=[1], sampling_params={}), timeout=30)
        finally:
            await rotator
        assert ray.get(d0.get_recover_flags.remote()) == [True]
        assert ray.get(d1.get_recover_flags.remote()) == [True]
        assert ray.get(d2.get_recover_flags.remote()) == [True]

    asyncio.run(scenario())


def _supervisor_with_fake_manager(config=None, rollout_config=None):
    rollout_config = rollout_config or SimpleNamespace(
        name="vllm",
        nnodes=1,
        disaggregation=SimpleNamespace(enabled=False),
        checkpoint_engine=SimpleNamespace(backend="nccl"),
        quantization=SimpleNamespace(enabled=False),
    )
    manager = SimpleNamespace(
        replicas=[],
        config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=None)),
        global_load_balancer=None,
        _group_generation=0,
        _fatal_error=None,
        refreshed=0,
    )
    manager.supervised_replicas = lambda: list(manager.replicas)
    manager.invalidate_group = lambda: manager.__setattr__("_group_generation", manager._group_generation + 1)
    manager.mark_fatal = lambda message: manager.__setattr__("_fatal_error", message)
    manager.refresh_pool_registry = lambda: manager.__setattr__("refreshed", manager.refreshed + 1)
    manager.metrics_refreshed = 0

    async def _refresh_pool_metrics():
        manager.metrics_refreshed += 1

    manager.refresh_pool_metrics = _refresh_pool_metrics
    supervisor = ReplicaFaultSupervisor(
        manager=manager,
        config=config or SimpleNamespace(),
        rollout_config=rollout_config,
        model_config=SimpleNamespace(lora_rank=0),
    )
    return supervisor, manager


class _FakeRolloutReplica:
    def __init__(self, rank, suffix=""):
        self.replica_rank = rank
        self.name_suffix = suffix
        self.workers = [SimpleNamespace()]
        self.server_node_id = None

    def get_request_server_endpoints(self):
        return []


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
        supervisor._plan_weight_source = lambda replica: _async_value(override)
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
        manager.replicas = [replica]

        asyncio.run(supervisor._handle_confirmed_fault(replica, "0", None))

        assert sources == [override]
        assert manager._group_generation == 1  # fencing generation bumped at conviction
        assert supervisor.get_state("0") == ReplicaRuntimeState.COLD_START
        # Back on the syncable set; nothing serves and nothing recovers by
        # itself, so a starved trainer must fail instead of waiting.
        assert supervisor.syncable_replicas() == [replica]
        assert supervisor.hang_reason() is not None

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
        assert supervisor.get_state("0") is ReplicaRuntimeState.SERVING
        # The restarted replica reports its metrics under a new address.
        assert manager.metrics_refreshed == 1

    def test_a_rebuilt_replica_with_a_slow_health_answer_is_promoted(self, monkeypatch):
        """The VERIFYING gate runs the same ``check_health`` as the detection round, and a
        freshly started engine can be slow to answer its first generation-readiness probe: the
        gate waits for that answer like the poll does."""
        monkeypatch.setattr(ft_module, "PROBE_TIMEOUT_S", 0.05)
        monkeypatch.setattr(ft_module, "_HEALTH_PROBE_TIMEOUT_S", 1.0)
        supervisor, manager = _supervisor_with_fake_manager()
        replica = _FakeRolloutReplica(0)
        manager.replicas = [replica]
        promoted = []

        async def _slow_and_healthy():
            await asyncio.sleep(0.3)

        async def _register(replica, key):
            promoted.append(key)
            supervisor._states[key] = ReplicaRuntimeState.SERVING  # the real _register owns this flip

        replica.check_health = _slow_and_healthy
        replica.servers = [SimpleNamespace(get_global_steps=SimpleNamespace(remote=lambda: _async_value(12)))]
        supervisor._register = _register
        supervisor._states["0"] = ReplicaRuntimeState.COLD_START

        asyncio.run(supervisor.weight_sync_succeeded(global_steps=12))

        assert promoted == ["0"] and supervisor.get_state("0") is ReplicaRuntimeState.SERVING

    def test_any_change_of_the_syncable_set_fences_the_group_once(self):
        """A replica that is rebuilt and waits for its weights rejoins the set the
        next sync has to reach, and one that is convicted leaves it; either changes
        the group's layout, so the group is re-fenced. Asking again without a change
        does not fence again."""
        supervisor, manager = _supervisor_with_fake_manager()
        serving, rebuilt = _FakeRolloutReplica(0), _FakeRolloutReplica(1)
        manager.replicas = [serving, rebuilt]
        supervisor._states["1"] = ReplicaRuntimeState.RESTARTING

        assert supervisor.syncable_replicas() == [serving]
        assert manager._group_generation == 0

        supervisor._states["1"] = ReplicaRuntimeState.COLD_START
        assert supervisor.syncable_replicas() == [serving, rebuilt]
        assert manager._group_generation == 1
        assert supervisor.syncable_replicas() == [serving, rebuilt]
        assert manager._group_generation == 1

        supervisor._states["0"] = ReplicaRuntimeState.ISOLATED
        assert supervisor.syncable_replicas() == [rebuilt]
        assert manager._group_generation == 2  # the conviction may still be inside its own awaited steps
        assert supervisor.syncable_replicas() == [rebuilt]
        assert manager._group_generation == 2

    def test_register_and_isolate_keep_the_pool_registry_current(self):
        """The manager's pool registry follows the serving replicas: a replica that
        leaves routing or comes back under a new server is reflected there. The
        removal names the server being isolated, and its parked requests are
        rejected so they fail over instead of waiting for a resume."""
        supervisor, manager = _supervisor_with_fake_manager()
        replica = _FakeRolloutReplica(0)
        manager.replicas = [replica]
        added = {}
        removed = []
        aborts = []
        manager.global_load_balancer = SimpleNamespace(
            add_servers=lambda servers: added.update(servers),
            clear_sticky_cache=lambda: None,
            remove_server_if_current=lambda address, handle: removed.append((address, handle)) or True,
        )
        endpoints = [("host:1", "old")]
        replica.get_request_server_endpoints = lambda: list(endpoints)
        replica.abort_all_requests = lambda reject_request: _async_value(aborts.append(reject_request))

        supervisor._states["0"] = ReplicaRuntimeState.ISOLATED  # as _on_confirmed does before isolating
        asyncio.run(supervisor._isolate(replica, "0"))
        assert removed == [("host:1", "old")] and manager.refreshed == 1
        assert aborts == [True]

        endpoints[:] = [(None, None)]  # a restart reset the replica's server meanwhile
        with pytest.raises(ReplicaRestartError, match="no server to register"):
            asyncio.run(supervisor._register(replica, "0"))
        assert added == {} and supervisor.get_state("0") == ReplicaRuntimeState.ISOLATED

        endpoints[:] = [("host:2", "new")]
        asyncio.run(supervisor._register(replica, "0"))
        assert added == {"host:2": "new"}
        assert supervisor.get_state("0") == ReplicaRuntimeState.SERVING
        assert manager.refreshed == 2

    def test_a_checkpoint_cold_start_never_reads_as_unavailable(self):
        """A replica that restarts from a checkpoint recovers without the trainer's help from
        the moment its relaunch is up: a starved trainer reading the availability while the
        new server is stamped must not fail the job."""
        supervisor, manager = _supervisor_with_fake_manager()
        override = WeightSourceOverride(model_path="/ckpt/global_step_8/actor/huggingface", global_steps=8)
        supervisor._plan_weight_source = lambda replica: _async_value(override)
        _stub_recovery_steps(supervisor)
        readings = []

        async def _stamp(version):
            readings.append(supervisor.hang_reason())

        replica = _FakeRolloutReplica(0)
        replica.restart = lambda **kwargs: _async_value(None)
        replica.check_health = lambda: _async_value(None)
        replica.servers = [
            SimpleNamespace(
                set_global_steps=SimpleNamespace(remote=_stamp),
                get_global_steps=SimpleNamespace(remote=lambda: _async_value(8)),
            )
        ]
        manager.replicas = [replica]

        asyncio.run(supervisor._handle_confirmed_fault(replica, "0", None))

        assert readings == [None]
        assert supervisor.get_state("0") is ReplicaRuntimeState.VERIFYING

    def test_hang_rule_counts_a_stalled_restart_as_unavailable(self):
        """A restart in progress is given time; one that overstays the stall
        bound is a hung relaunch and must fail a starved trainer instead of
        holding the job forever."""
        supervisor, manager = _supervisor_with_fake_manager()
        manager.replicas = [_FakeRolloutReplica(0)]
        supervisor._states["0"] = ReplicaRuntimeState.RESTARTING

        supervisor._restarting_since["0"] = time.monotonic() - 10.0
        assert supervisor.hang_reason() is None

        supervisor._restarting_since["0"] = time.monotonic() - ft_module._RESTART_STALL_S - 1.0
        reason = supervisor.hang_reason()
        assert reason is not None and "restarting_stalled=1" in reason

    def test_budget_exhaustion_goes_dead_and_marks_fatal(self):
        supervisor, manager = _supervisor_with_fake_manager()
        supervisor._budgets["0"] = RestartBudget(max_restarts=1, window_s=3600.0, cooldown_s=0.0)
        supervisor._budgets["0"].try_acquire_state()
        replica = _FakeRolloutReplica(0)
        manager.replicas = [replica]

        asyncio.run(supervisor._handle_confirmed_fault(replica, "0", None))

        assert supervisor.get_state("0") == ReplicaRuntimeState.DEAD
        # Fatal lives on the manager (the membership authority) — a weight update
        # reads it back from there — and DEAD replicas are fenced out of the
        # sync group entirely.
        assert manager._fatal_error is not None
        assert supervisor.syncable_replicas() == []

        # Anti-flap: a cooldown rejection is pacing, not a terminal verdict.
        pacing = RestartBudget(max_restarts=2, window_s=3600.0, cooldown_s=60.0)
        pacing.try_acquire_state()
        assert pacing.try_acquire_state() == "cooldown"

    def test_applicability_gates(self, monkeypatch):
        for bad in [
            dict(name="trtllm"),
            dict(name="sglang"),  # the server-side restart contract is not implemented this phase
            dict(tensor_model_parallel_size=4, n_gpus_per_node=2),  # a replica that spans nodes
            dict(disaggregation=SimpleNamespace(enabled=True)),
            dict(checkpoint_engine=SimpleNamespace(backend="delta_sharded")),
            # Only the nccl engine rebuilds its group after a membership change; "hccl" is
            # not a backend name (the hccl engine registers as "nccl" on Ascend).
            *[
                dict(checkpoint_engine=SimpleNamespace(backend=name))
                for name in ("nixl", "kimi_ckpt_engine", "hccl", "naive", "")
            ],
            dict(engine_kwargs={"vllm": {"distributed_executor_backend": "ray"}}),
            dict(engine_kwargs={"vllm": {"weight_transfer_config": {"backend": "sharded_rdt"}}}),
            dict(quantization=SimpleNamespace(linear="FP8_BLOCK")),
        ]:
            base = SimpleNamespace(
                name="vllm",
                nnodes=1,
                n_gpus_per_node=4,
                tensor_model_parallel_size=2,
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
        with pytest.raises(NotImplementedError, match="standalone rollout replicas"):
            ReplicaFaultSupervisor.validate_applicability(SimpleNamespace(name="vllm"), hybrid=True)
        for executor in (None, "mp"):
            in_scope = SimpleNamespace(name="vllm", nnodes=1, checkpoint_engine=SimpleNamespace(backend="nccl"))
            if executor is not None:
                in_scope.engine_kwargs = {"vllm": {"distributed_executor_backend": executor}}
            ReplicaFaultSupervisor.validate_applicability(in_scope)

        for knob in ({"min_alive_ratio": 1.5}, {"probe_interval_s": 0.0}, {"weight_source": "chekpoint"}):
            rollout_cfg = SimpleNamespace(
                name="vllm",
                nnodes=1,
                checkpoint_engine=SimpleNamespace(backend="nccl"),
                fault_tolerance=SimpleNamespace(enabled=True, **knob),
            )
            with pytest.raises(ValueError, match="rollout.fault_tolerance"):
                ReplicaFaultSupervisor.validate_applicability(rollout_cfg)

        monkeypatch.setattr(
            base_mod.CheckpointEngineRegistry, "get", lambda backend: SimpleNamespace(is_vllm_native=True)
        )
        rollout_cfg = SimpleNamespace(name="vllm", nnodes=1, checkpoint_engine=SimpleNamespace(backend="nccl"))
        with pytest.raises(NotImplementedError, match="vLLM-native"):
            ReplicaFaultSupervisor.validate_applicability(rollout_cfg)

        # An engine without the fencing parameter would only fail at the first
        # sync after a conviction.
        strict_engine = type("StrictEngine", (), {"init_process_group": lambda self, rank, world_size: None})
        monkeypatch.setattr(base_mod.CheckpointEngineRegistry, "get", lambda backend: strict_engine)
        with pytest.raises(NotImplementedError, match="group_generation"):
            ReplicaFaultSupervisor.validate_applicability(rollout_cfg)


class EngineDeadError(Exception):
    """Named like vLLM's error class: the failure classes are matched by name."""


class _ProbeReplica(_FakeRolloutReplica):
    """A replica whose health probe follows a script (None = healthy, otherwise an exception to
    raise) and whose restart is recorded instead of run."""

    def __init__(self, rank, script=()):
        super().__init__(rank)
        self.script = list(script)
        self.probes = 0
        self.restarts = 0

    async def check_health(self):
        self.probes += 1
        step = self.script.pop(0) if self.script else None
        if step is not None:
            raise step

    async def restart(self, *, weight_source=None):
        self.restarts += 1


class TestDetection:
    """The polling round: what convicts a replica, what does not, and what a conviction starts.
    A recovery runs as its own task, so these tests read its trace (which replicas were fenced,
    which were restarted) rather than a state in between."""

    @staticmethod
    def _supervisor(replicas, isolated):
        supervisor, manager = _supervisor_with_fake_manager(config=SimpleNamespace(max_restarts=3))
        # The load balancer's fence is the edge recorded here, with the state seen at that moment;
        # registering stays real.
        supervisor._isolate = lambda replica, key: _async_value(
            isolated.append((replica, key, supervisor.get_state(key)))
        )
        supervisor._plan_weight_source = lambda replica: _async_value(None)
        manager.replicas = replicas
        return supervisor, manager

    def test_an_unproven_failure_convicts_on_the_second_consecutive_round_only(self):
        class UnhealthyEngine(Exception):
            pass

        failure = UnhealthyEngine("no answer")
        replica = _ProbeReplica(0, [failure, failure, None])
        isolated = []
        supervisor, manager = self._supervisor([replica], isolated)

        async def scenario():
            await supervisor.detect_faults()
            assert (replica.probes, replica.restarts, isolated) == (1, 0, [])
            await supervisor.detect_faults()
            await asyncio.gather(*supervisor._recovery_tasks)
            # Fenced out of the syncable set before its recovery starts.
            assert (replica.probes, replica.restarts, isolated) == (
                2,
                1,
                [(replica, "0", ReplicaRuntimeState.ISOLATED)],
            )
            assert supervisor.get_state("0") is ReplicaRuntimeState.COLD_START

        asyncio.run(scenario())
        assert manager._group_generation == 1  # the conviction re-fenced the weight-sync group

    def test_the_polling_loop_convicts_and_recovers_a_dead_engine(self):
        """The periodic poll is the single detection path: once started, it convicts a replica
        whose engine died, fences it out and restarts it, with no caller driving a round."""
        replica = _ProbeReplica(0, [EngineDeadError("engine core died")])
        isolated = []
        supervisor, manager = self._supervisor([replica], isolated)
        supervisor._config.probe_interval_s = 0.01

        async def scenario():
            supervisor.start()
            deadline = time.monotonic() + 5
            while supervisor.get_state("0") is not ReplicaRuntimeState.COLD_START and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            supervisor._poll_task.cancel()
            await asyncio.gather(supervisor._poll_task, return_exceptions=True)

        asyncio.run(scenario())
        assert (replica.restarts, isolated) == (1, [(replica, "0", ReplicaRuntimeState.ISOLATED)])
        assert supervisor.get_state("0") is ReplicaRuntimeState.COLD_START
        assert manager._group_generation == 1

    def test_an_entry_round_does_not_count_toward_a_conviction(self):
        """The update-weights entry round and the periodic poll can probe the same replica
        while one failure lasts: that is one failed polling round, not two."""

        class UnhealthyEngine(Exception):
            pass

        replica = _ProbeReplica(0, [UnhealthyEngine("no answer")] * 4)
        isolated = []
        supervisor, _ = self._supervisor([replica], isolated)

        async def scenario():
            await supervisor.detect_faults()
            assert await supervisor.probe_syncable_replicas() == [replica]
            assert (replica.probes, isolated) == (2, [])
            await supervisor.weight_sync_succeeded()  # the sync that took these targets has ended
            await supervisor.detect_faults()
            await asyncio.gather(*supervisor._recovery_tasks)
            assert (replica.probes, replica.restarts) == (3, 1)

        asyncio.run(scenario())

    @pytest.mark.parametrize("ends_with", ["its completion notification", "the in-flight bound"])
    def test_a_member_of_the_sync_in_flight_restarts_only_after_it(self, ends_with):
        """A restart kills the replica's weight-sync workers, which may sit in a collective while
        the sync is in flight: a member convicted meanwhile is fenced at once but restarted only
        after the sync has ended."""
        dead = EngineDeadError("engine core died")
        replica = _ProbeReplica(0, [None, dead, dead])  # healthy when the sync targets were taken
        isolated = []
        supervisor, _ = self._supervisor([replica], isolated)

        async def scenario():
            assert await supervisor.probe_syncable_replicas() == [replica]
            await supervisor.detect_faults()  # it dies inside the sync: proven, so convicted now
            await asyncio.gather(*supervisor._recovery_tasks)
            assert (replica.restarts, supervisor.get_state("0")) == (0, ReplicaRuntimeState.ISOLATED)

            if ends_with == "the in-flight bound":  # no completion notification ever comes
                supervisor._weight_sync_issued_at -= ft_module._WEIGHT_SYNC_IN_FLIGHT_CAP_S + 1.0
            else:
                await supervisor.weight_sync_succeeded(12)
            await supervisor.detect_faults()  # a polling round retries the fenced replica
            await asyncio.gather(*supervisor._recovery_tasks)
            assert (replica.restarts, supervisor.get_state("0")) == (1, ReplicaRuntimeState.COLD_START)

        asyncio.run(scenario())

    def test_a_healthy_round_clears_an_unproven_failure(self):
        class UnhealthyEngine(Exception):
            pass

        replica = _ProbeReplica(0, [UnhealthyEngine("slow"), None, UnhealthyEngine("slow")])
        isolated = []
        supervisor, _ = self._supervisor([replica], isolated)

        async def scenario():
            for _ in range(3):
                await supervisor.detect_faults()
            assert supervisor.get_state("0") is ReplicaRuntimeState.SERVING
            assert supervisor._recovery_tasks == set()

        asyncio.run(scenario())
        assert (replica.probes, replica.restarts, isolated) == (3, 0, [])

    def test_a_slow_health_answer_is_used_instead_of_timing_out(self, monkeypatch):
        """``check_health`` ends with the generation-readiness probe, which the engine core
        answers between two of its scheduler steps: the round waits for an answer that is slow
        but inside the probe's bound, instead of recording a timeout and convicting a healthy
        replica."""
        monkeypatch.setattr(ft_module, "PROBE_TIMEOUT_S", 0.05)
        monkeypatch.setattr(ft_module, "_HEALTH_PROBE_TIMEOUT_S", 1.0)

        async def _slow_and_healthy():
            await asyncio.sleep(0.3)

        replica = _ProbeReplica(0)
        replica.check_health = _slow_and_healthy
        isolated = []
        supervisor, _ = self._supervisor([replica], isolated)

        async def scenario():
            for _ in range(3):
                await supervisor.detect_faults()
            assert supervisor.get_state("0") is ReplicaRuntimeState.SERVING

        asyncio.run(scenario())
        assert (replica.restarts, isolated) == (0, [])

    def test_a_server_that_never_answers_is_an_unproven_failure(self, monkeypatch):
        """No answer at all is not a proven death: like any other unproven failure it convicts
        on the second consecutive round."""
        monkeypatch.setattr(ft_module, "_HEALTH_PROBE_TIMEOUT_S", 0.05)

        async def _never_answers():
            await asyncio.sleep(60)

        replica = _ProbeReplica(0)
        replica.check_health = _never_answers
        isolated = []
        supervisor, _ = self._supervisor([replica], isolated)

        async def scenario():
            await supervisor.detect_faults()
            assert supervisor.get_state("0") is ReplicaRuntimeState.SERVING
            await supervisor.detect_faults()
            await asyncio.gather(*supervisor._recovery_tasks)

        asyncio.run(scenario())
        assert (replica.restarts, isolated) == (1, [(replica, "0", ReplicaRuntimeState.ISOLATED)])

    def test_a_proven_death_convicts_in_one_round(self):
        replica = _ProbeReplica(0, [EngineDeadError("engine core died")])
        isolated = []
        supervisor, _ = self._supervisor([replica], isolated)

        async def scenario():
            await supervisor.detect_faults()
            await asyncio.gather(*supervisor._recovery_tasks)

        asyncio.run(scenario())
        assert (replica.probes, replica.restarts, isolated) == (1, 1, [(replica, "0", ReplicaRuntimeState.ISOLATED)])

    def test_the_actor_state_in_ray_decides_without_a_probe(self, monkeypatch):
        replica = _ProbeReplica(0, [None])
        isolated = []
        supervisor, _ = self._supervisor([replica], isolated)
        monkeypatch.setattr(ft_module, "_get_actor_state_dict", lambda handle: {"state": "DEAD"})

        async def scenario():
            await supervisor.detect_faults()
            await asyncio.gather(*supervisor._recovery_tasks)

        asyncio.run(scenario())
        assert (replica.probes, replica.restarts, isolated) == (0, 1, [(replica, "0", ReplicaRuntimeState.ISOLATED)])

        # An actor Ray reports alive is no evidence by itself: the probe decides.
        replica = _ProbeReplica(0, [None])
        isolated = []
        supervisor, _ = self._supervisor([replica], isolated)
        monkeypatch.setattr(ft_module, "_get_actor_state_dict", lambda handle: {"state": "ALIVE"})

        async def alive_scenario():
            await supervisor.detect_faults()
            assert supervisor._recovery_tasks == set()

        asyncio.run(alive_scenario())
        assert (replica.probes, replica.restarts, isolated) == (1, 0, [])

    def test_a_false_conviction_is_undone(self):
        replica = _ProbeReplica(0, [None])
        resumed = []

        async def _resume_generation():
            resumed.append(1)

        replica.resume_generation = _resume_generation
        replica.get_request_server_endpoints = lambda: [("host:1", "server")]
        isolated = []
        supervisor, manager = self._supervisor([replica], isolated)
        registered_after = []
        manager.global_load_balancer = SimpleNamespace(
            add_servers=lambda servers: registered_after.append(list(resumed)), clear_sticky_cache=lambda: None
        )
        supervisor._states["0"] = ReplicaRuntimeState.ISOLATED
        supervisor._convicted_from["0"] = ReplicaRuntimeState.SERVING

        asyncio.run(supervisor.detect_faults())

        assert resumed == [1]
        # Admission is reopened before the replica takes traffic again.
        assert registered_after == [[1]]
        assert supervisor.get_state("0") is ReplicaRuntimeState.SERVING
        assert supervisor.syncable_replicas() == [replica]

    def test_the_update_entry_round_fences_out_a_replica_that_just_died(self):
        released = {}

        class _SlowRestartReplica(_ProbeReplica):
            async def restart(self, *, weight_source=None):
                self.restarts += 1
                await released["event"].wait()

        dead, alive = _SlowRestartReplica(0, [EngineDeadError("engine core died")]), _ProbeReplica(1, [None])
        isolated = []
        supervisor, manager = self._supervisor([dead, alive], isolated)

        async def scenario():
            released["event"] = asyncio.Event()
            # The periodic poll has not run yet; the entry round alone leaves the dead replica out.
            assert await supervisor.probe_syncable_replicas() == [alive]
            assert isolated == [(dead, "0", ReplicaRuntimeState.ISOLATED)]
            released["event"].set()
            await asyncio.gather(*supervisor._recovery_tasks)
            assert (dead.restarts, alive.restarts) == (1, 0)
            assert supervisor.get_state("0") is ReplicaRuntimeState.COLD_START

        asyncio.run(scenario())
        assert manager._group_generation == 1


def test_starved_check_reads_the_pool_availability_from_its_manager():
    """The check the sampling actor runs while a request waits for data: it asks the manager it was
    built for and raises once the rollout is fatal or cannot produce samples. It never waits: the
    pass that finds no request in flight sends one, a later pass reads the answer, and a pass
    with no answer yet skips. It crosses into an actor with the production call form."""
    ray.init(ignore_reinit_error=True)

    @ray.remote
    class _AvailabilityManager:
        def __init__(self, availability):
            self.availability = availability

        def get_rollout_availability(self):
            return self.availability

    @ray.remote
    class _Sampler:
        """Stands in for the sampling actor: runs the installed check inside the actor."""

        def install(self, check):
            self._check = check

        def run(self):
            self._check()
            return "passed"

    def run_in_actor(manager, *, warms_up=True, expect_error=None, timeout_s=10.0):
        """Install a fresh check in a fresh sampler and poll boundedly until the expected
        error is raised (or confirm two healthy passes succeed without fixed-delay races)."""
        if warms_up:
            ray.get(manager.get_rollout_availability.remote(), timeout=60)
        sampler = _Sampler.remote()
        ray.get(sampler.install.remote(make_starved_check(manager)), timeout=60)
        if expect_error is None:
            first = ray.get(sampler.run.remote(), timeout=60)
            second = ray.get(sampler.run.remote(), timeout=60)
            return first, second
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            ray.get(sampler.run.remote(), timeout=60)
            time.sleep(0.05)
        raise AssertionError(f"expected {expect_error!r} within {timeout_s}s")

    fatal = _AvailabilityManager.remote(
        RolloutAvailability(fatal_error="all rollout replicas are DEAD", hang_reason=None)
    )
    with pytest.raises(RuntimeError, match="fatal state"):
        run_in_actor(fatal, expect_error="fatal state")

    starved = _AvailabilityManager.remote(
        RolloutAvailability(fatal_error=None, hang_reason="only 0 of 2 rollout replicas are available")
    )
    with pytest.raises(RuntimeError, match="rollout cannot produce samples"):
        run_in_actor(starved, expect_error="rollout cannot produce samples")

    healthy = _AvailabilityManager.remote(RolloutAvailability(fatal_error=None, hang_reason=None))
    assert run_in_actor(healthy) == ("passed", "passed")

    @ray.remote
    class _UnansweredManager:
        async def get_rollout_availability(self):
            await asyncio.sleep(60)

    # A manager that never answers: both passes skip, and neither waits for the answer.
    assert run_in_actor(_UnansweredManager.remote(), warms_up=False) == ("passed", "passed")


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


def test_the_health_wait_clears_the_generation_probe():
    """``check_health`` ends with the generation-readiness probe, so the wait behind it has to
    outlast the probe's own bound — and stay inside the update-entry round's, or the entry round
    would give up before the answer arrives."""
    assert ft_module._GENERATE_PROBE_TIMEOUT_S < ft_module._HEALTH_PROBE_TIMEOUT_S < ft_module._ENTRY_ROUND_TIMEOUT_S
