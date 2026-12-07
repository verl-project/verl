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
"""CPU smoke tests for the actorized LLMServerManager (zero-CPU Ray actor).

The factory creates the manager over RPC; every accessor is exercised as an
actor RPC from both async and sync call sites (the two driver-side patterns
used by the trainers). The manager subclass and its stub replica class are
function-local so cloudpickle ships them by value — a pytest module is not
importable from Ray worker processes, while real subclasses (fully_async)
live in the verl package and stay importable there.
"""

import asyncio
from types import SimpleNamespace

import pytest
import ray
import yaml

from verl.utils.logger.tracking import RLInsightLogger
from verl.workers.rollout import llm_server
from verl.workers.rollout.llm_server import LLMServerManager
from verl.workers.rollout.router import GlobalRequestLoadBalancer, load_router_config

EMBEDDED_PLUGIN_FQN = __name__ + "._EmbeddedPluginBalancer"


def _define_embedded_plugin() -> type:
    """Plain-class plugin resolved from a router YAML — the embedded flavor.

    Its constructor takes the whole loaded YAML dict and deliberately NOT
    ``full_determinism``: only the default strategy's constructor receives
    that flag.
    """

    class _EmbeddedPluginBalancer:
        def __init__(self, servers, router_kwargs):
            self._servers = dict(servers)
            self._router_kwargs = dict(router_kwargs)

        def require_release_fields(self) -> list[str]:
            return []

        def get_status(self):
            return {"plugin": True, "router_kwargs": dict(self._router_kwargs)}

    return _EmbeddedPluginBalancer


_EmbeddedPluginBalancer = _define_embedded_plugin()


def _make_manager_cls() -> type[LLMServerManager]:
    """Build a manager subclass with a stub replica class (engine imports stay out)."""

    class _StubReplica:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _ManagerForTests(LLMServerManager):
        rollout_replica_class = _StubReplica  # pre-set: skip engine-class resolution

    return _ManagerForTests


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            rollout=SimpleNamespace(
                name="vllm",
                nnodes=1,
                disaggregation=SimpleNamespace(enabled=False),
                trace=SimpleNamespace(enable_otel=False),
            ),
            model=SimpleNamespace(),
        )
    )


def test_create_returns_an_actor_with_an_empty_load_balancer():
    """Async driver pattern: the factory returns an actor handle; accessors are
    RPCs returning values (addresses, registry). The manager is also the
    load-balancer host: the embedded balancer's surface is the manager's
    own RPC surface."""
    ray.init(ignore_reinit_error=True)
    manager_cls = _make_manager_cls()

    async def scenario():
        handle = await manager_cls.create(config=_config())
        assert await handle.get_addresses.remote() == []
        assert await handle.get_server_registry.remote() == {}

        status = await handle.get_status.remote()
        assert status["active_servers"] == 0

        ray.kill(handle)

    asyncio.run(scenario())


def test_load_balancer_plane_is_embedded_in_the_manager():
    """The merged balancing plane: add/acquire/release/remove go through the
    manager actor's RPC surface and hit the same embedded balancer state."""
    ray.init(ignore_reinit_error=True)
    manager_cls = _make_manager_cls()

    @ray.remote(num_cpus=0)
    class _StubServer:
        pass

    server_actor = _StubServer.remote()
    manager = manager_cls.create(config=_config())
    ray.get(manager.add_servers.remote({"addr-0": server_actor}))
    server_id, server = ray.get(manager.acquire_server.remote(request_id="req-1"))
    assert server_id == "addr-0"
    # ActorHandle identity survives the acquire round-trip.
    assert server == server_actor
    ray.get(manager.release_server.remote(server_id=server_id, request_id="req-1"))
    assert ray.get(manager.get_total_inflight.remote()) == 0
    assert ray.get(manager.get_all_servers.remote()) == ["addr-0"]
    ray.get(manager.remove_servers.remote(["addr-0"]))
    assert ray.get(manager.get_all_servers.remote()) == []
    ray.kill(manager)


def test_bad_router_config_fails_the_factory():
    """A missing router YAML makes the factory call raise."""
    ray.init(ignore_reinit_error=True)
    manager_cls = _make_manager_cls()
    config = _config()
    config.actor_rollout_ref.rollout.router_config_path = "/nonexistent/router.yaml"

    with pytest.raises(FileNotFoundError, match="Router config file not found"):
        manager_cls.create(config=config)


def test_release_honors_the_strategy_release_fields():
    """The embedded plane must honor the strategy's ``require_release_fields``
    declaration: declared fields are forwarded, undeclared ones are omitted —
    legacy ``release_server(self, server_id)`` signatures keep working through
    the manager's RPC surface. A subclass's own constructor default for
    ``load_balancer_cls`` is honored too."""
    ray.init(ignore_reinit_error=True)
    manager_cls = _make_manager_cls()

    @ray.remote(num_cpus=0)
    class _StubServer:
        pass

    server_actor = _StubServer.remote()

    def _drain_once(balancer_cls):
        manager = manager_cls.create(config=_config(), load_balancer_cls=balancer_cls)
        ray.get(manager.add_servers.remote({"addr-0": server_actor}))
        server_id, _ = ray.get(manager.acquire_server.remote(request_id="req-1"))
        ray.get(manager.release_server.remote(server_id=server_id, request_id="req-1"))
        assert ray.get(manager.get_total_inflight.remote()) == 0
        ray.kill(manager)

    class _LegacyBalancer(GlobalRequestLoadBalancer):
        def release_server(self, server_id):  # main's single-arg signature
            return super().release_server(server_id)

    # Undeclared fields are omitted: before the fix the wrapper unconditionally
    # passed request_id=None and this single-arg signature raised TypeError.
    _drain_once(_LegacyBalancer)

    class _DemandingBalancer(GlobalRequestLoadBalancer):
        def require_release_fields(self) -> list[str]:
            return ["request_id"]

        def release_server(self, server_id, request_id=None):
            if request_id is None:
                raise ValueError("content-aware balancer requires request_id")
            return super().release_server(server_id, request_id)

    # Declared fields are forwarded: a dropped request_id would surface as a
    # RayTaskError(ValueError) inside _drain_once.
    _drain_once(_DemandingBalancer)

    # A subclass's own constructor default counts as an injected strategy.
    class _TaggedBalancer(GlobalRequestLoadBalancer):
        def get_status(self) -> dict:
            return {**super().get_status(), "tagged": True}

    class _ManagerWithDefaultBalancer(manager_cls):
        def __init__(self, config, load_balancer_cls=_TaggedBalancer, **kwargs):
            super().__init__(config, load_balancer_cls=load_balancer_cls, **kwargs)

    manager = _ManagerWithDefaultBalancer.create(config=_config())
    assert ray.get(manager.get_status.remote())["tagged"] is True
    ray.kill(manager)


def test_yaml_plugin_is_embedded_from_router_config_path(tmp_path):
    """The manager embeds the YAML plugin in its own process, constructed from
    ``(servers, router_kwargs)`` with the whole loaded YAML dict that the
    caller read from ``rollout.router_config_path``. Run on an in-process
    manager: the plugin is imported by FQN where the manager runs, and a pytest
    module is not importable from Ray worker processes."""
    yaml_path = tmp_path / "router.yaml"
    yaml_path.write_text(yaml.dump({"router_class": EMBEDDED_PLUGIN_FQN, "strategy_param": "probe"}))

    config = _config()
    config.actor_rollout_ref.rollout.router_config_path = str(yaml_path)
    manager = LLMServerManager.__new__(LLMServerManager)
    manager.rollout_config = config.actor_rollout_ref.rollout
    manager._router_config = load_router_config(config.actor_rollout_ref.rollout.router_config_path)
    manager._load_balancer_cls = None

    asyncio.run(manager._init_global_load_balancer())

    status = manager.global_load_balancer.get_status()
    assert status["plugin"] is True
    assert status["router_kwargs"] == {"router_class": EMBEDDED_PLUGIN_FQN, "strategy_param": "probe"}


def test_standalone_pool_initializes_replicas_inside_the_actor(monkeypatch):
    """``init_standalone_pool`` launches the replicas inside the actor and
    reports how many it created."""
    ray.init(ignore_reinit_error=True)
    # Hermetic: never let a host rl-insight env toggle flip the metrics guard. The driver-side
    # patch covers this process; the manager runs in its own worker, so pin the toggle off in
    # the actor's runtime environment as well (with disable_log_stats=True the guard raises).
    monkeypatch.setattr(RLInsightLogger, "enabled", classmethod(lambda cls: False))
    monkeypatch.setattr(
        llm_server,
        "_as_actor",
        lambda cls: ray.remote(cls).options(num_cpus=0, runtime_env={"env_vars": {RLInsightLogger.ENABLE_ENV: "0"}}),
    )

    @ray.remote(num_cpus=0)
    class _StubEngine:
        pass

    class _StandaloneReplica:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def prepare_standalone(self, resource_pool=None):
            self._server_handle = _StubEngine.remote()

        async def launch_servers(self):
            self._server_address = "stub-engine-0"

        def get_request_server_endpoints(self):
            return [(self._server_address, self._server_handle)]

        def get_metrics_server_endpoints(self):
            return [(self._server_address, {"replica": self.kwargs["replica_rank"]})]

    class _ManagerForCreate(LLMServerManager):
        rollout_replica_class = _StandaloneReplica

    config = _config()
    rollout = config.actor_rollout_ref.rollout
    rollout.n_gpus_per_node = 1
    rollout.tensor_model_parallel_size = 1
    rollout.data_parallel_size = 1
    rollout.pipeline_model_parallel_size = 1
    rollout.disable_log_stats = True
    rollout.prometheus = SimpleNamespace(enable=False)

    manager = _ManagerForCreate.create(config=config)  # sync call site (auto_await)

    assert ray.get(manager.init_standalone_pool.remote()) == 1
    assert ray.get(manager.get_addresses.remote()) == ["stub-engine-0"]
    registry = ray.get(manager.get_server_registry.remote())
    assert set(registry) == {"stub-engine-0"}

    # Data plane through the default embedded balancer: acquire returns the
    # same actor handle the registry carries (identity survives the round-trip).
    server_id, handle = ray.get(manager.acquire_server.remote(request_id="req-1"))
    assert server_id == "stub-engine-0"
    assert handle == registry["stub-engine-0"]
    ray.get(manager.release_server.remote(server_id=server_id, request_id="req-1"))

    ray.kill(manager)


def test_full_determinism_flag_reaches_the_default_balancer():
    """``rollout.full_determinism`` must still reach the embedded default
    balancer (same getattr extraction as the pre-refactor get_router_handle
    call). Strict A/B: with the flag on, hash routing ignores in-flight load
    and re-acquires the same server; with it off, least-loaded deterministically
    switches to the zero-load peer."""
    ray.init(ignore_reinit_error=True)

    def _acquire_after_sticky_clear(full_determinism: bool) -> tuple[str, str]:
        config = _config()
        config.actor_rollout_ref.rollout.full_determinism = full_determinism
        manager = _make_manager_cls().create(config=config)

        @ray.remote(num_cpus=0)
        class _StubServer:
            pass

        ray.get(manager.add_servers.remote({"srv-a": _StubServer.remote(), "srv-b": _StubServer.remote()}))
        first = ray.get(manager.acquire_server.remote(request_id="determinism-probe"))
        # Drop the sticky mapping but keep the in-flight counts: the two
        # strategies now disagree deterministically on the second acquire.
        ray.get(manager.clear_sticky_cache.remote())
        second = ray.get(manager.acquire_server.remote(request_id="determinism-probe"))
        ray.kill(manager)
        return first[0], second[0]

    # Flag forwarded: same server despite its higher in-flight load.
    first, second = _acquire_after_sticky_clear(True)
    assert first == second
    # Flag absent: least-loaded has exactly one zero-load candidate — the peer.
    first, second = _acquire_after_sticky_clear(False)
    assert first != second
