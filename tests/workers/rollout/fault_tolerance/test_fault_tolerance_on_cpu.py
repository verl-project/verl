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
hang and startup-gate rules, and the client replay bounds.
"""

import asyncio
import logging
from types import SimpleNamespace

import psutil
import pytest
import ray

import verl.workers.rollout.fault_tolerance as ft_module
import verl.workers.rollout.replica as replica_module
from verl.workers.rollout.fault_tolerance import (
    EngineProcessAccounting,
    ReplicaFaultSupervisor,
    ReplicaRestartError,
    WeightSourceOverride,
    confirm_process_dead,
    run_on_node,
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


def test_restart_kills_the_old_server_whose_shutdown_fails(replica, master_lookup, monkeypatch):
    """The teardown does not depend on the old server's cooperation: a shutdown that raises
    instead of answering still ends with the old actor gone and a relaunch."""

    @ray.remote
    class _FailingShutdownServerActor:
        async def shutdown(self):
            raise RuntimeError("cleanup ladder failed")

        async def check_health(self):
            return None

    monkeypatch.setattr(replica_module, "RayWorkerGroup", _RespawningWorkerGroup)
    old_server = _FailingShutdownServerActor.remote()
    replica.servers = [old_server]

    asyncio.run(replica.restart())

    with pytest.raises(ray.exceptions.RayActorError):
        ray.get(old_server.check_health.remote(), timeout=30)
    assert replica.servers != [old_server]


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


def test_run_on_node_executes_on_the_requested_node():
    ray.init(ignore_reinit_error=True)
    node_id = ray.get_runtime_context().get_node_id()

    assert asyncio.run(run_on_node(node_id, lambda: "done", timeout=30.0)) == "done"
    # The pin is hard: a node that is not in the cluster is refused, not substituted.
    with pytest.raises(ReplicaRestartError, match="cannot run a task on node"):
        asyncio.run(run_on_node("f" * 56, lambda: "elsewhere", timeout=30.0))
    with pytest.raises(ReplicaRestartError, match="node of the replica is unknown"):
        asyncio.run(run_on_node(None, lambda: "elsewhere", timeout=30.0))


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


def test_plan_weight_source_locates_the_checkpoint_on_the_replica_node(tmp_path):
    ray.init(ignore_reinit_error=True)
    node_id = ray.get_runtime_context().get_node_id()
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
        server = _FlakyServer.remote([EngineDeadError("engine core died"), output])
        lb = _make_lb({"solo": server})
        client = LLMServerClient(
            config=_client_config(probe_interval_s=0.05, max_request_replays=2), load_balancer_handle=lb
        )

        replayed = await asyncio.wait_for(client.generate("req-7", prompt_ids=[1], sampling_params={}), timeout=30)

        assert replayed.token_ids == [7]
        assert ray.get(server.get_recover_flags.remote()) == [True, True]

    asyncio.run(scenario())
