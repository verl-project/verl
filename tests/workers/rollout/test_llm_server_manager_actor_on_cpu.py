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
used by the trainers). The pool bookkeeping is driven on an in-process manager
with stub replicas. A manager subclass and its stub replica class are
function-local so cloudpickle ships them by value: a pytest module is not
importable from Ray worker processes.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
import ray
import yaml

from verl.utils.logger.tracking import RLInsightLogger
from verl.workers.rollout import fault_tolerance as ft_module
from verl.workers.rollout import llm_server
from verl.workers.rollout import replica as replica_module
from verl.workers.rollout.llm_server import LLMServerManager
from verl.workers.rollout.replica import RolloutReplica
from verl.workers.rollout.router import GlobalRequestLoadBalancer, load_router_config

EMBEDDED_PLUGIN_FQN = __name__ + "._EmbeddedPluginBalancer"


@pytest.fixture(scope="module", autouse=True)
def _stop_ray_after_the_module():
    """The tests start Ray themselves; close the session once the module is done."""
    yield
    ray.shutdown()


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


def test_injected_balancer_takes_precedence_over_a_missing_router_config():
    """With ``load_balancer_cls`` the YAML is not read: a path that points nowhere
    neither fails the factory nor replaces the injected strategy."""
    ray.init(ignore_reinit_error=True)
    config = _config()
    config.actor_rollout_ref.rollout.router_config_path = "/nonexistent/router.yaml"

    manager = _make_manager_cls().create(config=config, load_balancer_cls=GlobalRequestLoadBalancer)

    assert ray.get(manager.get_status.remote())["active_servers"] == 0
    ray.kill(manager)


def test_factory_hands_the_router_config_mapping_to_the_actor(monkeypatch, tmp_path):
    """``create`` reads ``rollout.router_config_path`` in the caller and hands the
    loaded mapping to the actor constructor. Captured at the launch boundary, so
    the YAML's plugin never has to be importable in a Ray worker."""
    yaml_path = tmp_path / "router.yaml"
    yaml_path.write_text(yaml.dump({"router_class": "not_importable.Balancer", "strategy_param": "probe"}))
    config = _config()
    config.actor_rollout_ref.rollout.router_config_path = str(yaml_path)
    launched = []

    async def _noop():
        return None

    def _capture_launch(cls, args, kwargs):
        launched.append((args, kwargs))
        return SimpleNamespace(_init_global_load_balancer=SimpleNamespace(remote=_noop))

    manager_cls = _make_manager_cls()
    monkeypatch.setattr(manager_cls, "_launch_manager_actor", classmethod(_capture_launch))

    manager_cls.create(config=config)

    mapping = {"router_class": "not_importable.Balancer", "strategy_param": "probe"}
    assert launched == [((config,), {"router_config": mapping})]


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

        async def prepare_standalone(self, resource_pool=None):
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


class _ReplicaStub:
    """A replica for the in-process pool tests: plain handles, and a record of
    what the manager did to it (``calls``, shared by the replicas of a pool)."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        rank = kwargs["replica_rank"]
        self.replica_rank = rank
        self.server = SimpleNamespace(engine_of=rank)
        self.servers = [self.server]
        self.workers = [SimpleNamespace(worker_of=rank)]
        self.releases = 0
        self.calls: list[tuple] = []
        self.world_size = 1
        self.config = SimpleNamespace(free_cache_engine=False, external_kv_cache_invalidation="reset")

    async def init_hybrid(self, worker_handles):
        self.workers = worker_handles  # training workers: the pool does not own them
        await self.launch_servers()

    async def prepare_standalone(self):
        pass

    async def launch_servers(self):
        pass

    async def abort_all_requests(self, reject_request=False):
        self.calls.append(("abort", self.kwargs["replica_rank"], reject_request))

    async def drain_requests(self):
        self.calls.append(("drain", self.kwargs["replica_rank"]))

    async def disconnect_kv_transfer_peers(self):
        self.calls.append(("disconnect", self.kwargs["replica_rank"]))

    async def sleep_engines(self):
        self.calls.append(("sleep", self.kwargs["replica_rank"]))

    async def wake_up(self):
        self.calls.append(("wake_up", self.kwargs["replica_rank"]))

    async def resume_generation(self):
        self.calls.append(("resume_generation", self.kwargs["replica_rank"]))

    async def release_kv_cache_engines(self):
        self.calls.append(("release_kv_cache", self.kwargs["replica_rank"]))

    async def resume_kv_cache(self):
        self.calls.append(("resume_kv_cache", self.kwargs["replica_rank"]))

    def get_request_server_endpoints(self):
        return [(f"addr-{self.kwargs['replica_rank']}", self.server)]

    def get_metrics_server_endpoints(self):
        return [(f"metrics-{self.kwargs['replica_rank']}", {"replica": self.kwargs["replica_rank"]})]

    def release_standalone_resources(self):
        self.releases += 1


def _record_pool(manager: LLMServerManager, name: str, size: int = 2) -> list[tuple]:
    """Register ``size`` stub replicas as a pool and return the log of the calls
    the manager makes on them."""
    calls: list[tuple] = []
    replicas = []
    for rank in range(manager._next_replica_rank, manager._next_replica_rank + size):
        replica = _ReplicaStub(replica_rank=rank)
        replica.calls = calls
        replicas.append(replica)
    manager._register_pool(name, replicas, manager.rollout_config)
    manager._next_replica_rank += size
    return calls


@pytest.fixture
def in_process_manager(monkeypatch):
    """A manager without Ray: the real pool bookkeeping on stub replicas."""
    monkeypatch.setattr(RLInsightLogger, "enabled", classmethod(lambda cls: False))
    manager = LLMServerManager.__new__(LLMServerManager)
    manager._pools = {}
    manager._pool_lock = asyncio.Lock()
    manager._metrics_lock = asyncio.Lock()
    manager._reserved_ranks = {}
    manager._next_replica_rank = 0
    manager.rollout_config = SimpleNamespace(
        name="vllm",
        nnodes=1,
        n_gpus_per_node=2,
        tensor_model_parallel_size=1,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
        disaggregation=SimpleNamespace(enabled=False),
        checkpoint_engine=SimpleNamespace(backend="nccl"),
        prometheus=SimpleNamespace(enable=False),
        disable_log_stats=True,
    )
    manager.model_config = SimpleNamespace()
    manager.global_load_balancer = GlobalRequestLoadBalancer(servers={})
    manager._release_takes_request_id = "request_id" in manager.global_load_balancer.require_release_fields()
    manager.rollout_replica_class = _ReplicaStub
    return manager


def test_rejected_servers_leave_no_pool_behind(in_process_manager):
    """A balancer that routes part of the servers and then raises must leave
    neither a pool record nor a routable server behind."""

    class _RejectAfterTheFirstServer(GlobalRequestLoadBalancer):
        removed = None

        def add_servers(self, servers):
            super().add_servers(dict(list(servers.items())[:1]))
            raise RuntimeError("plugin rejected the servers")

        def remove_servers(self, server_ids):
            self.removed = list(server_ids)
            super().remove_servers(server_ids)

    manager = in_process_manager
    manager.global_load_balancer = balancer = _RejectAfterTheFirstServer(servers={})

    with pytest.raises(RuntimeError, match="plugin rejected the servers"):
        manager._register_pool(
            manager.STANDALONE_POOL, [_ReplicaStub(replica_rank=rank) for rank in range(2)], manager.rollout_config
        )

    assert manager._pools == {}
    assert balancer.removed == ["addr-0", "addr-1"]
    assert balancer.get_all_servers() == []


@pytest.mark.parametrize("pool", ["hybrid", "standalone"])
def test_rejected_pool_registration_destroys_what_it_launched(in_process_manager, monkeypatch, pool):
    """When the balancer rejects a pool, the engines launched for it are destroyed
    exactly as after a failed launch; training workers of hybrid replicas stay."""
    killed = []
    monkeypatch.setattr(llm_server.ray, "kill", killed.append)

    class _Rejecting(GlobalRequestLoadBalancer):
        def add_servers(self, servers):
            raise RuntimeError("plugin rejected the servers")

    manager = in_process_manager
    manager.global_load_balancer = _Rejecting(servers={})
    training_workers = [SimpleNamespace(training_worker=rank) for rank in range(2)]

    with pytest.raises(RuntimeError, match="plugin rejected the servers"):
        if pool == "hybrid":
            asyncio.run(manager.init_hybrid_pool(training_workers))
        else:
            asyncio.run(manager.init_standalone_pool())

    assert sorted(handle.engine_of for handle in killed if hasattr(handle, "engine_of")) == [0, 1]
    assert [handle for handle in killed if hasattr(handle, "training_worker")] == []
    assert manager._pools == {}
    assert manager._next_replica_rank == 0
    assert manager._reserved_ranks == {}


def test_failed_standalone_launch_leaves_a_retry_possible(in_process_manager, monkeypatch):
    """A failed launch destroys the workers, releases the GPU bundles the
    placement groups reserved, and leaves no pool: the same call succeeds after."""
    killed = []
    monkeypatch.setattr(llm_server.ray, "kill", killed.append)
    created = []

    class _FailingLaunch(_ReplicaStub):
        async def launch_servers(self):
            raise RuntimeError("engine failed to start")

    manager = in_process_manager

    def failing_replica(**kwargs):
        replica = _FailingLaunch(**kwargs)
        created.append(replica)
        return replica

    manager.rollout_replica_class = failing_replica

    with pytest.raises(RuntimeError, match="engine failed to start"):
        asyncio.run(manager.init_standalone_pool())

    assert [replica.releases for replica in created] == [1, 1]
    assert sorted(handle.worker_of for handle in killed if hasattr(handle, "worker_of")) == [0, 1]
    assert sorted(handle.engine_of for handle in killed if hasattr(handle, "engine_of")) == [0, 1]
    assert manager._pools == {}

    manager.rollout_replica_class = _ReplicaStub
    assert asyncio.run(manager.init_standalone_pool()) == 2
    assert manager._pools[manager.STANDALONE_POOL].server_addresses == ["addr-0", "addr-1"]


def test_failed_standalone_replica_releases_only_its_own_placement_groups(monkeypatch):
    """The placement groups of a failed standalone launch are removed when the
    replica created them; a pool the caller passed in stays under the caller."""
    removed = []
    monkeypatch.setattr(replica_module, "remove_placement_group", removed.append)

    class _Replica(RolloutReplica):
        async def launch_servers(self):
            pass

    replica = _Replica.__new__(_Replica)
    replica._owns_standalone_resource_pool = True
    replica.resource_pool = SimpleNamespace(pgs=["pg-0", "pg-1"])

    replica.release_standalone_resources()

    assert removed == ["pg-0", "pg-1"]
    assert replica.resource_pool.pgs is None

    replica._owns_standalone_resource_pool = False
    replica.resource_pool = SimpleNamespace(pgs=["caller-pg"])
    replica.release_standalone_resources()
    assert removed == ["pg-0", "pg-1"]


def test_prepare_standalone_owns_the_pool_it_creates(monkeypatch):
    """Ownership is decided from the argument prepare_standalone received: a
    replica that creates its own pool records ownership even though the
    argument is replaced inside the branch; a caller-supplied pool stays with
    the caller. Either way the worker group gets the master address and port
    the replica resolved."""

    class _Replica(RolloutReplica):
        async def launch_servers(self):
            pass

        def get_ray_class_with_init_args(self):
            return None

    class _PoolManager:
        def __init__(self, resource_pool_spec, mapping, max_colocate_count):
            self.resource_pool_dict = {}

        def create_resource_pool(self):
            self.resource_pool_dict["rollout_pool_0"] = SimpleNamespace(pgs=["created-pg"])

    monkeypatch.setattr(replica_module, "ResourcePoolManager", _PoolManager)
    worker_group_kwargs = []

    def worker_group(**kwargs):
        worker_group_kwargs.append(kwargs)
        return SimpleNamespace(workers=["worker-0"])

    monkeypatch.setattr(replica_module, "RayWorkerGroup", worker_group)

    def resolved(**kwargs):
        future = asyncio.get_running_loop().create_future()
        future.set_result(("master", 29500))
        return future

    monkeypatch.setattr(
        replica_module,
        "get_master_addr_port",
        SimpleNamespace(options=lambda **options: SimpleNamespace(remote=resolved)),
    )
    monkeypatch.setattr(
        replica_module,
        "get_platform",
        lambda: SimpleNamespace(supports_colocated_worker_groups=lambda: False),
    )
    monkeypatch.setattr(replica_module, "get_device_name", lambda: "cpu")

    replica = _Replica.__new__(_Replica)
    replica.is_reward_model = False
    replica.is_teacher_model = False
    replica.replica_rank = 0
    replica.name_suffix = ""
    replica.gpus_per_replica_node = 8
    replica.nnodes = 1

    asyncio.run(replica.prepare_standalone(resource_pool=None))
    assert replica._owns_standalone_resource_pool is True
    assert replica.resource_pool.pgs == ["created-pg"]
    assert (worker_group_kwargs[0]["master_addr"], worker_group_kwargs[0]["master_port"]) == ("master", 29500)

    supplied_pool = SimpleNamespace(pgs=["caller-pg"])
    asyncio.run(replica.prepare_standalone(resource_pool=supplied_pool))
    assert replica._owns_standalone_resource_pool is False
    assert replica.resource_pool is supplied_pool


@pytest.mark.parametrize("field", ["name", "disaggregation.enabled"])
def test_standalone_pool_config_must_launch_the_managers_kind_of_replica(in_process_manager, field):
    """The manager instantiates one replica class, chosen from its own config. A
    pool config that changes the backend or the PD flag is rejected before any
    worker is allocated, instead of sizing a replica for another kind of engine."""
    manager = in_process_manager
    created = []
    manager.rollout_replica_class = lambda **kwargs: created.append(kwargs)
    pool_rollout = SimpleNamespace(**vars(manager.rollout_config))
    if field == "name":
        pool_rollout.name = "sglang"
    else:
        pool_rollout.disaggregation = SimpleNamespace(enabled=True)
    pool_config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=pool_rollout, model=SimpleNamespace()))

    with pytest.raises(ValueError, match="same kind of replica"):
        asyncio.run(manager.init_standalone_pool(config=pool_config))

    assert created == []
    assert manager._pools == {}


@pytest.mark.parametrize("omits_disaggregation", [False, True])
def test_standalone_pool_config_may_change_settings_that_keep_the_engine_kind(in_process_manager, omits_disaggregation):
    """The trainer hands the standalone pool a copy of the config with its own
    ``gpu_memory_utilization``: same backend, same PD setting, accepted. A config
    schema without ``disaggregation`` at all counts as non-PD, as in sizing."""
    manager = in_process_manager
    pool_rollout = SimpleNamespace(**dict(vars(manager.rollout_config), gpu_memory_utilization=0.3))
    if omits_disaggregation:
        del pool_rollout.disaggregation
    pool_config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=pool_rollout, model=SimpleNamespace()))

    assert asyncio.run(manager.init_standalone_pool(config=pool_config)) == 2
    assert all(replica.kwargs["config"] is pool_rollout for replica in manager._pools[manager.STANDALONE_POOL].replicas)


def test_cancelled_standalone_creation_cleans_up(in_process_manager, monkeypatch):
    """Cancelling the creation while ``prepare_standalone`` awaits stops it there.
    The pool lock is free meanwhile and the ranks stay reserved. The creation
    destroys the actors of its replicas, releases their resources and gives up
    its reservation; it records no pool."""
    killed = []
    monkeypatch.setattr(llm_server.ray, "kill", killed.append)
    prepare_started = asyncio.Event()
    events = []

    class _AwaitedPrepare(_ReplicaStub):
        async def prepare_standalone(self):
            prepare_started.set()
            await asyncio.sleep(3600)
            events.append("prepared")

        async def launch_servers(self):
            events.append("launched")

        def release_standalone_resources(self):
            events.append("released")

    manager = in_process_manager
    manager.rollout_config = SimpleNamespace(**dict(vars(manager.rollout_config), n_gpus_per_node=1))
    manager.rollout_replica_class = _AwaitedPrepare

    async def scenario():
        task = asyncio.create_task(manager.init_standalone_pool())
        await prepare_started.wait()
        assert not manager._pool_lock.locked()
        assert manager._reserved_ranks == {manager.STANDALONE_POOL: range(1)}

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert events == ["released"]
    assert [handle.engine_of for handle in killed if hasattr(handle, "engine_of")] == [0]
    assert [handle.worker_of for handle in killed if hasattr(handle, "worker_of")] == [0]
    assert manager._pools == {}
    assert manager._reserved_ranks == {}
    assert not manager._pool_lock.locked()


def test_pools_are_created_at_the_same_time(in_process_manager, monkeypatch):
    """Neither pool waits for the other: each one starts while the other is
    still creating its replicas, and the pool lock is free while they do. From
    then on the pool's name is taken, and so are the ranks it chose."""
    monkeypatch.setattr(llm_server.ray, "kill", lambda actor: None)
    hybrid_started, standalone_started, both_checked = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class _WaitingForTheOtherPool(_ReplicaStub):
        async def init_hybrid(self, worker_handles):
            hybrid_started.set()
            await asyncio.wait_for(standalone_started.wait(), timeout=5)
            await both_checked.wait()
            await self.launch_servers()

        async def prepare_standalone(self):
            standalone_started.set()
            await asyncio.wait_for(hybrid_started.wait(), timeout=5)
            await both_checked.wait()

    manager = in_process_manager
    manager.rollout_replica_class = _WaitingForTheOtherPool
    workers = [SimpleNamespace(training_worker=rank) for rank in range(2)]

    async def scenario():
        standalone = asyncio.create_task(manager.init_standalone_pool(start_rank=2))
        hybrid = asyncio.create_task(manager.init_hybrid_pool(workers))
        await asyncio.wait_for(asyncio.gather(hybrid_started.wait(), standalone_started.wait()), timeout=5)
        assert not manager._pool_lock.locked()
        for create in (manager.init_standalone_pool, lambda: manager.init_hybrid_pool(workers)):
            with pytest.raises(ValueError, match="already being created"):
                await asyncio.wait_for(create(), timeout=5)
        both_checked.set()
        assert await standalone == 2
        assert await hybrid == 2

    asyncio.run(scenario())

    def ranks(name):
        return [replica.kwargs["replica_rank"] for replica in manager._pools[name].replicas]

    assert ranks(manager.HYBRID_POOL) == [0, 1]
    assert ranks(manager.STANDALONE_POOL) == [2, 3]
    assert manager._next_replica_rank == 4
    assert manager._reserved_ranks == {}


def test_ranks_are_taken_when_a_pool_creation_starts(in_process_manager, monkeypatch):
    """Ranks name the actors of a pool, so a pool takes them when its creation
    starts, not when it is recorded: each pool is rejected for the ranks of the
    other one while that is still launching, and the default first rank
    continues after them. A creation that ends early gives its ranks back."""
    monkeypatch.setattr(llm_server.ray, "kill", lambda actor: None)
    standalone_preparing, hybrid_launching = asyncio.Event(), asyncio.Event()
    release_standalone, release_hybrid = asyncio.Event(), asyncio.Event()

    class _LaunchingUntilReleased(_ReplicaStub):
        async def prepare_standalone(self):
            standalone_preparing.set()
            await asyncio.wait_for(release_standalone.wait(), timeout=5)

        async def init_hybrid(self, worker_handles):
            hybrid_launching.set()
            await asyncio.wait_for(release_hybrid.wait(), timeout=5)

    manager = in_process_manager
    manager.rollout_replica_class = _LaunchingUntilReleased
    workers = [SimpleNamespace(training_worker=rank) for rank in range(2)]

    async def cancelled(task):
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    async def scenario():
        standalone = asyncio.create_task(manager.init_standalone_pool(start_rank=1))
        await standalone_preparing.wait()
        with pytest.raises(ValueError, match="reserved for the hybrid pool"):
            await manager.init_hybrid_pool(workers)
        await cancelled(standalone)

        hybrid = asyncio.create_task(manager.init_hybrid_pool(workers))
        await hybrid_launching.wait()
        with pytest.raises(ValueError, match="ranks taken by another pool"):
            await manager.init_standalone_pool(start_rank=1)
        release_standalone.set()
        assert await manager.init_standalone_pool() == 2
        await cancelled(hybrid)

    asyncio.run(scenario())

    standalone = manager._pools[manager.STANDALONE_POOL]
    assert [replica.kwargs["replica_rank"] for replica in standalone.replicas] == [2, 3]
    assert manager.HYBRID_POOL not in manager._pools
    assert manager._next_replica_rank == 4
    assert manager._reserved_ranks == {}


def test_failed_balancer_init_destroys_the_actor(monkeypatch):
    """``create`` destroys the actor when its load balancer cannot be initialized:
    the caller never receives the handle, so nothing else could clean it up."""
    killed = []
    launched = []
    monkeypatch.setattr(llm_server.ray, "kill", killed.append)

    async def _fail():
        raise RuntimeError("balancer rejected the config")

    def _launch(cls, args, kwargs):
        handle = SimpleNamespace(_init_global_load_balancer=SimpleNamespace(remote=_fail))
        launched.append(handle)
        return handle

    manager_cls = _make_manager_cls()
    monkeypatch.setattr(manager_cls, "_launch_manager_actor", classmethod(_launch))

    with pytest.raises(RuntimeError, match="balancer rejected the config"):
        manager_cls.create(config=_config())

    assert launched == killed


def test_hybrid_replicas_receive_disjoint_worker_slices_in_rank_order(in_process_manager):
    """Each hybrid replica runs on as many training workers as its world size,
    taken in rank order; the slices do not overlap."""
    in_process_manager.rollout_config = SimpleNamespace(
        **dict(vars(in_process_manager.rollout_config), tensor_model_parallel_size=2)
    )
    workers = [SimpleNamespace(training_worker=rank) for rank in range(4)]

    assert asyncio.run(in_process_manager.init_hybrid_pool(workers)) == 2

    replicas = in_process_manager._pools[in_process_manager.HYBRID_POOL].replicas
    assert [replica.kwargs["replica_rank"] for replica in replicas] == [0, 1]
    assert [replica.workers for replica in replicas] == [workers[0:2], workers[2:4]]


@pytest.mark.parametrize("pool", ["hybrid", "standalone"])
def test_cleanup_after_a_failed_launch_waits_for_the_sibling_launches(in_process_manager, monkeypatch, pool):
    """One launch fails while a sibling is still starting its engine. The cleanup
    runs once every launch has ended, so it also destroys the actor the slow
    sibling created in the meantime; training workers are never touched."""
    killed = []
    monkeypatch.setattr(llm_server.ray, "kill", killed.append)

    class _SlowSibling(_ReplicaStub):
        async def launch_servers(self):
            if self.kwargs["replica_rank"] == 0:
                raise RuntimeError("engine failed to start")
            await asyncio.sleep(0.05)
            self.servers.append(SimpleNamespace(engine_of="late"))

    in_process_manager.rollout_replica_class = _SlowSibling
    workers = [SimpleNamespace(training_worker=rank) for rank in range(2)]

    with pytest.raises(RuntimeError, match="engine failed to start"):
        if pool == "hybrid":
            asyncio.run(in_process_manager.init_hybrid_pool(workers))
        else:
            asyncio.run(in_process_manager.init_standalone_pool())

    assert sorted(str(handle.engine_of) for handle in killed if hasattr(handle, "engine_of")) == ["0", "1", "late"]
    assert [handle for handle in killed if hasattr(handle, "training_worker")] == []
    assert in_process_manager._pools == {}


def test_each_pool_is_checked_and_registered_with_the_config_it_was_launched_with(in_process_manager, monkeypatch):
    """The metrics guard and the registration follow the config a pool was
    launched with, not the actor's own config (which keeps its statistics off):
    a standalone pool that asks for metrics with statistics off is rejected
    before any replica is created, and one that enables them is registered
    while the hybrid pool, launched with the actor's config, is not."""
    update_prometheus = AsyncMock()
    monkeypatch.setattr(llm_server, "update_prometheus_config_async", update_prometheus)
    manager = in_process_manager

    pool_rollout = SimpleNamespace(**dict(vars(manager.rollout_config), disable_log_stats=False))
    pool_rollout.prometheus = SimpleNamespace(enable=True, file="prometheus.yml")
    pool_config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=pool_rollout, model=SimpleNamespace()))

    off_rollout = SimpleNamespace(**dict(vars(pool_rollout), disable_log_stats=True))
    off_config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=off_rollout, model=SimpleNamespace()))
    with pytest.raises(ValueError, match="Metrics monitoring requires"):
        asyncio.run(manager.init_standalone_pool(config=off_config))
    assert manager._pools == {}

    asyncio.run(manager.init_hybrid_pool([SimpleNamespace(training_worker=rank) for rank in range(2)]))
    update_prometheus.assert_not_called()

    asyncio.run(manager.init_standalone_pool(config=pool_config))

    assert manager._pools[manager.STANDALONE_POOL].rollout_config is pool_rollout
    update_prometheus.assert_called_once_with(pool_rollout.prometheus, ["metrics-2", "metrics-3"], "vllm")


def _statistics_on(manager):
    """Make the manager's pools report their servers: statistics on, Prometheus on."""
    manager.rollout_config = SimpleNamespace(
        **dict(vars(manager.rollout_config), disable_log_stats=False, prometheus=SimpleNamespace(enable=True))
    )


def test_each_pool_is_registered_once_when_its_creation_ends(in_process_manager, monkeypatch):
    """A creation registers the metrics of the pool it just recorded, once. The
    Prometheus update adds addresses to the targets that are already configured,
    so the pool recorded before is not sent again."""
    update_prometheus = AsyncMock()
    monkeypatch.setattr(llm_server, "update_prometheus_config_async", update_prometheus)
    register = Mock()
    monkeypatch.setattr(RLInsightLogger, "enabled", classmethod(lambda cls: True))
    monkeypatch.setattr(RLInsightLogger, "register_rollout_metrics", register)
    manager = in_process_manager
    _statistics_on(manager)

    assert asyncio.run(manager.init_hybrid_pool([SimpleNamespace(training_worker=rank) for rank in range(2)])) == 2
    assert asyncio.run(manager.init_standalone_pool()) == 2

    prometheus = manager.rollout_config.prometheus
    assert update_prometheus.await_args_list == [
        call(prometheus, ["metrics-0", "metrics-1"], "vllm"),
        call(prometheus, ["metrics-2", "metrics-3"], "vllm"),
    ]
    assert register.call_args_list == [
        call(["metrics-0", "metrics-1"], "vllm", labels=[{"replica": 0}, {"replica": 1}]),
        call(["metrics-2", "metrics-3"], "vllm", labels=[{"replica": 2}, {"replica": 3}]),
    ]


def _prometheus_update_waiting_for_release(monkeypatch):
    """A Prometheus update that logs when it starts and when it ends, and waits
    in between until ``release`` is set."""
    update = SimpleNamespace(log=[], entered=asyncio.Event(), release=asyncio.Event())

    async def update_prometheus(config, addresses, name):
        update.log.append(("start", addresses))
        update.entered.set()
        await update.release.wait()
        update.log.append(("end", addresses))

    monkeypatch.setattr(llm_server, "update_prometheus_config_async", update_prometheus)
    return update


@pytest.mark.parametrize("pool", ["hybrid", "standalone"])
def test_metrics_registration_leaves_the_pool_lock_free(in_process_manager, monkeypatch, pool):
    """Registering the metrics of a pool does not hold the pool lock. The update
    reaches every node; a pool that is ready in the meantime is recorded right
    away, and a pool can be enabled and disabled while the update runs."""
    update = _prometheus_update_waiting_for_release(monkeypatch)
    manager = in_process_manager
    _statistics_on(manager)
    name = {"hybrid": manager.HYBRID_POOL, "standalone": manager.STANDALONE_POOL}[pool]

    async def scenario():
        if pool == "hybrid":
            creation = manager.init_hybrid_pool([SimpleNamespace(training_worker=rank) for rank in range(2)])
        else:
            creation = manager.init_standalone_pool()
        creating = asyncio.create_task(creation)
        await asyncio.wait_for(update.entered.wait(), timeout=5)

        # Recorded and routed while its metrics are still being registered.
        assert list(manager._pools) == [name]
        assert manager.global_load_balancer.get_all_servers() == ["addr-0", "addr-1"]
        await asyncio.wait_for(manager.enable_pool(name, clear_sticky_cache=True), timeout=1)
        await asyncio.wait_for(manager.disable_pool(name), timeout=1)

        update.release.set()
        assert await creating == 2

    asyncio.run(scenario())
    assert update.log == [("start", ["metrics-0", "metrics-1"]), ("end", ["metrics-0", "metrics-1"])]


def test_metrics_registrations_take_turns(in_process_manager, monkeypatch):
    """Two pools that are ready while a registration runs register one after the
    other: each registration rewrites the Prometheus config on every node, and
    two at once would lose the targets of one of them. The second pool is
    recorded all the same; only its registration waits."""
    update = _prometheus_update_waiting_for_release(monkeypatch)
    manager = in_process_manager
    _statistics_on(manager)

    async def scenario():
        hybrid = asyncio.create_task(
            manager.init_hybrid_pool([SimpleNamespace(training_worker=rank) for rank in range(2)])
        )
        await asyncio.wait_for(update.entered.wait(), timeout=5)
        standalone = asyncio.create_task(manager.init_standalone_pool(start_rank=2))

        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(standalone), timeout=1)
        assert [pool for pool in manager._pools] == [manager.HYBRID_POOL, manager.STANDALONE_POOL]
        assert update.log == [("start", ["metrics-0", "metrics-1"])]

        update.release.set()
        assert await hybrid == 2
        assert await standalone == 2

    asyncio.run(scenario())
    assert update.log == [
        ("start", ["metrics-0", "metrics-1"]),
        ("end", ["metrics-0", "metrics-1"]),
        ("start", ["metrics-2", "metrics-3"]),
        ("end", ["metrics-2", "metrics-3"]),
    ]


def test_disable_pool_unroutes_then_rejects_then_sleeps(in_process_manager, monkeypatch):
    """``disable_pool`` takes the servers out of routing first, then aborts the
    in-flight requests with ``reject_request=True`` (late arrivals are rejected
    instead of parked) and puts the engines to sleep."""
    manager = in_process_manager
    calls = _record_pool(manager, manager.HYBRID_POOL)

    def remove_servers(server_ids):
        calls.append(("remove", list(server_ids)))
        GlobalRequestLoadBalancer.remove_servers(manager.global_load_balancer, server_ids)

    monkeypatch.setattr(manager.global_load_balancer, "remove_servers", remove_servers)

    asyncio.run(manager.disable_pool(manager.HYBRID_POOL))

    assert calls[0] == ("remove", ["addr-0", "addr-1"])
    assert sorted(calls[1:3]) == [("abort", 0, True), ("abort", 1, True)]
    assert sorted(calls[3:5]) == [("drain", 0), ("drain", 1)]
    assert sorted(calls[5:7]) == [("disconnect", 0), ("disconnect", 1)]
    assert sorted(calls[7:9]) == [("sleep", 0), ("sleep", 1)]
    assert len(calls) == 9
    assert manager.global_load_balancer.get_all_servers() == []


def test_enable_pool_adds_the_unrouted_servers_and_spares_the_routed_ones(in_process_manager):
    """``enable_pool`` routes only the servers that are missing. A server that
    stayed routed keeps its in-flight count, which adding it again would reset."""
    manager = in_process_manager
    balancer = manager.global_load_balancer
    _record_pool(manager, manager.HYBRID_POOL)
    busy = balancer.acquire_server("req-1")[0]
    idle = next(address for address in balancer.get_all_servers() if address != busy)
    balancer.remove_servers([idle])

    asyncio.run(manager.enable_pool(manager.HYBRID_POOL))

    assert sorted(balancer.get_all_servers()) == sorted([busy, idle])
    assert balancer.get_inflight_count(busy) == 1
    assert balancer.get_inflight_count(idle) == 0


def test_enable_pool_clears_the_sticky_cache_only_when_asked(in_process_manager):
    """A request keeps its server across ``enable_pool`` unless the caller asks
    to forget the sticky routes, which sends it to the idle replica."""
    manager = in_process_manager
    balancer = manager.global_load_balancer
    _record_pool(manager, manager.HYBRID_POOL)
    pinned = [balancer.acquire_server("req-1")[0] for _ in range(2)]
    assert pinned[0] == pinned[1]
    idle = next(address for address in balancer.get_all_servers() if address != pinned[0])

    asyncio.run(manager.enable_pool(manager.HYBRID_POOL))
    assert balancer.acquire_server("req-1")[0] == pinned[0]

    asyncio.run(manager.enable_pool(manager.HYBRID_POOL, clear_sticky_cache=True))
    assert balancer.acquire_server("req-1")[0] == idle


@pytest.mark.parametrize("method", ["enable_pool", "disable_pool"])
def test_pool_routing_calls_name_a_created_pool(in_process_manager, method):
    """Enabling or disabling a pool that was never created is an error, not a silent no-op."""
    with pytest.raises(ValueError, match="Unknown rollout pool"):
        asyncio.run(getattr(in_process_manager, method)("no-such-pool"))


def test_pool_state_calls_fan_out_to_every_replica_of_the_named_pool(in_process_manager):
    """The RPCs behind a ``RolloutPoolHandle`` reach every replica of the named
    pool, with the flags they were given, and no replica of another pool."""
    manager = in_process_manager
    hybrid = _record_pool(manager, manager.HYBRID_POOL)
    standalone = _record_pool(manager, manager.STANDALONE_POOL)

    asyncio.run(manager.abort_pool(manager.HYBRID_POOL, reject_request=True))
    asyncio.run(manager.sleep_pool(manager.STANDALONE_POOL))
    asyncio.run(manager.wake_up_pool(manager.HYBRID_POOL))
    asyncio.run(manager.resume_generation_pool(manager.HYBRID_POOL))
    asyncio.run(manager.release_kv_cache_pool(manager.HYBRID_POOL))
    asyncio.run(manager.resume_kv_cache_pool(manager.HYBRID_POOL))

    assert [call[0] for call in standalone] == ["drain", "drain", "disconnect", "disconnect", "sleep", "sleep"]
    assert {rank for _, rank in standalone} == {2, 3}
    assert sorted(call for call in hybrid if call[0] == "abort") == [("abort", 0, True), ("abort", 1, True)]
    assert sorted(call for call in hybrid if call[0] == "wake_up") == [("wake_up", 0), ("wake_up", 1)]
    assert sorted(call for call in hybrid if call[0] == "resume_generation") == [
        ("resume_generation", 0),
        ("resume_generation", 1),
    ]
    release_phase = [call[0] for call in hybrid if call[0] in {"drain", "disconnect", "release_kv_cache"}]
    assert release_phase == ["drain", "drain", "disconnect", "disconnect", "release_kv_cache", "release_kv_cache"]
    assert sorted(call for call in hybrid if call[0] == "resume_kv_cache") == [
        ("resume_kv_cache", 0),
        ("resume_kv_cache", 1),
    ]


def test_weight_transfer_targets_come_from_the_named_pool(in_process_manager):
    """Weight synchronization asks for the actors of one pool and gets that pool's
    workers and transfer targets, as they are when the call is made."""
    manager = in_process_manager
    _record_pool(manager, manager.HYBRID_POOL)
    _record_pool(manager, manager.STANDALONE_POOL)
    replicas = manager._pools[manager.STANDALONE_POOL].replicas

    targets = asyncio.run(manager.get_pool_weight_transfer_targets(manager.STANDALONE_POOL))

    assert targets.worker_handles == [worker for replica in replicas for worker in replica.workers]
    assert targets.server_handles == [replica.servers[0] for replica in replicas]
    assert targets.replica_world_sizes == [1, 1]
    assert targets.wake_server_handles == [] and targets.requires_global_steps is False
    with pytest.raises(ValueError, match="Unknown rollout pool"):
        asyncio.run(manager.get_pool_weight_transfer_targets("no-such-pool"))


def _fault_tolerance_config():
    return SimpleNamespace(
        enabled=True,
        weight_source="checkpoint",
        max_restarts=3,
        probe_interval_s=5.0,
        max_request_replays=3,
    )


def test_hybrid_pool_is_refused_under_fault_tolerance(in_process_manager):
    """A hybrid replica runs inside a training worker and cannot be restarted, so
    neither a hybrid pool nor a standalone pool alongside one is allowed."""
    manager = in_process_manager
    manager.rollout_config.fault_tolerance = _fault_tolerance_config()

    with pytest.raises(NotImplementedError, match="does not support a hybrid pool"):
        asyncio.run(manager.init_hybrid_pool(worker_handles=[object(), object()]))
    assert manager._pools == {}
    assert manager.fault_supervisor is None

    _record_pool(manager, manager.HYBRID_POOL)
    with pytest.raises(NotImplementedError, match="standalone rollout replicas"):
        asyncio.run(manager.init_standalone_pool())
    assert manager.STANDALONE_POOL not in manager._pools
    assert manager.fault_supervisor is None

    # The same rule for a caller that has created nothing yet (the trainer, before it
    # requests its pools): no actor is needed, only that a hybrid pool will exist.
    with pytest.raises(NotImplementedError, match="standalone rollout replicas"):
        LLMServerManager.check_fault_tolerance_support(manager.rollout_config, manager.model_config, hybrid=True)
    LLMServerManager.check_fault_tolerance_support(manager.rollout_config, manager.model_config)
    manager.rollout_config.fault_tolerance.enabled = False
    LLMServerManager.check_fault_tolerance_support(manager.rollout_config, hybrid=True)


@pytest.mark.parametrize("enabled", [False, True])
def test_standalone_pool_mounts_the_fault_supervisor_only_when_enabled(in_process_manager, monkeypatch, enabled):
    """The supervisor is mounted once the standalone pool is routed, and only when
    the pool's config turns rollout.fault_tolerance on."""
    started = []
    monkeypatch.setattr(ft_module.ReplicaFaultSupervisor, "start", lambda self: started.append(self))
    manager = in_process_manager
    manager.rollout_config.fault_tolerance = _fault_tolerance_config()
    manager.rollout_config.fault_tolerance.enabled = enabled

    asyncio.run(manager.init_standalone_pool())

    assert len(started) == int(enabled)
    assert (manager.fault_supervisor is started[0]) if enabled else manager.fault_supervisor is None
    assert manager.supervised_replicas() == manager._pools[manager.STANDALONE_POOL].replicas
    # The pool states its mode for the trainer's weight updates; no other pool runs it.
    assert asyncio.run(manager.pool_fault_tolerance(manager.STANDALONE_POOL)) is enabled
    assert asyncio.run(manager.pool_fault_tolerance(manager.HYBRID_POOL)) is False
    # The same scope for the read-back the trainer's commit wait polls.
    assert manager.issued_member_convicted(manager.STANDALONE_POOL) is False
    assert manager.issued_member_convicted(manager.HYBRID_POOL) is False


def test_a_hanging_supervisor_probe_never_holds_up_a_request(in_process_manager, monkeypatch):
    """The supervisor shares the manager's event loop with the request path. Its waits
    (the health probe of a polling round, the detection round before a weight update)
    run on their own tasks, so a request is answered while a probe hangs."""
    monkeypatch.setattr(ft_module, "_HEALTH_PROBE_TIMEOUT_S", 60.0)
    monkeypatch.setattr(ft_module, "_ENTRY_ROUND_TIMEOUT_S", 60.0)
    manager = in_process_manager
    _record_pool(manager, manager.STANDALONE_POOL)
    probing, released = asyncio.Event(), asyncio.Event()

    async def hang():
        probing.set()
        await released.wait()

    for replica in manager._pools[manager.STANDALONE_POOL].replicas:
        replica.check_health = hang
    manager.fault_supervisor = ft_module.ReplicaFaultSupervisor(
        manager=manager,
        config=SimpleNamespace(max_restarts=3),
        rollout_config=manager.rollout_config,
        model_config=manager.model_config,
    )

    async def scenario():
        supervisor = manager.fault_supervisor
        rounds = [
            asyncio.create_task(coro) for coro in (supervisor.detect_faults(), supervisor.probe_syncable_replicas())
        ]
        try:
            # Bounded: a path that never reaches its probe fails the test instead of hanging it.
            await asyncio.wait_for(probing.wait(), timeout=5.0)
            for request_id in ("req-1", "req-2"):
                server_id, _ = await asyncio.wait_for(manager.acquire_server(request_id), timeout=5.0)
                assert server_id in ("addr-0", "addr-1")
        finally:
            released.set()
            await asyncio.gather(*rounds)

    asyncio.run(scenario())


def test_supervised_pool_state_calls_skip_unsyncable_replicas_and_fail_on_a_reached_one(in_process_manager):
    """Under fault tolerance a pool state call reaches only the replicas a weight
    update can use, and a replica that is reached and fails fails the call, as it
    does without fault tolerance."""
    manager = in_process_manager
    calls = _record_pool(manager, manager.STANDALONE_POOL)
    replica = manager._pools[manager.STANDALONE_POOL].replicas[0]
    manager.fault_supervisor = SimpleNamespace(is_syncable=lambda r: r is replica, is_convicted=lambda r: False)

    async def fail(reject_request=False):
        raise RuntimeError("engine gone")

    replica.abort_all_requests = fail
    with pytest.raises(RuntimeError, match="engine gone"):
        asyncio.run(manager.abort_pool(manager.STANDALONE_POOL, reject_request=True))
    assert calls == []  # the unsyncable sibling was not reached
    asyncio.run(manager.resume_generation_pool(manager.STANDALONE_POOL))
    assert calls == [("resume_generation", 0)]
    # The calls that drain every replica first keep to the same replicas, step by step.
    for pool_call, finish in ((manager.sleep_pool, "sleep"), (manager.release_kv_cache_pool, "release_kv_cache")):
        asyncio.run(pool_call(manager.STANDALONE_POOL))
        assert calls[-3:] == [("drain", 0), ("disconnect", 0), (finish, 0)]

    # Another pool is not supervised: every replica is reached and failures propagate.
    hybrid_calls = _record_pool(manager, manager.HYBRID_POOL)
    manager._pools[manager.HYBRID_POOL].replicas[0].sleep_engines = fail
    with pytest.raises(RuntimeError, match="engine gone"):
        asyncio.run(manager.sleep_pool(manager.HYBRID_POOL))
    assert ("sleep", 3) in hybrid_calls  # the failing replica's sibling was reached as well


def test_a_reached_replica_convicted_while_a_pool_call_is_pending_is_dropped(in_process_manager, monkeypatch):
    """A pool call drops a replica that is convicted while the call is pending on it — its
    engine is gone, so the call, and the weight sync behind it, completes on the replicas
    that answer instead of waiting for the trainer's bound — and keeps waiting for a replica
    that is merely slow."""
    manager = in_process_manager
    monkeypatch.setattr(llm_server, "CONVICTED_MEMBER_POLL_S", 0.01)
    calls = _record_pool(manager, manager.STANDALONE_POOL)
    replica, sibling = manager._pools[manager.STANDALONE_POOL].replicas
    convicted = set()
    manager.fault_supervisor = SimpleNamespace(is_syncable=lambda r: True, is_convicted=lambda r: r in convicted)

    async def _never(*args, **kwargs):
        await asyncio.sleep(60)

    def _slow(rank):
        async def _call(*args, **kwargs):
            await asyncio.sleep(0.05)  # several polls go by while the call is pending
            calls.append(("resume_generation", rank))

        return _call

    async def _pool_call():
        await asyncio.wait_for(manager.resume_generation_pool(manager.STANDALONE_POOL), timeout=5.0)

    replica.resume_generation, sibling.resume_generation = _slow(0), _slow(1)
    asyncio.run(_pool_call())
    assert calls == [("resume_generation", 0), ("resume_generation", 1)]  # not convicted: both were waited for

    calls.clear()
    replica.resume_generation = _never

    async def _convicted_meanwhile():
        call = asyncio.create_task(_pool_call())
        await asyncio.sleep(0.05)
        convicted.add(replica)
        await call

    asyncio.run(_convicted_meanwhile())
    assert calls == [("resume_generation", 1)]  # the sibling was waited for; the convicted replica was dropped


def test_weight_transfer_targets_carry_the_fencing_state_under_fault_tolerance(in_process_manager):
    """With a supervisor mounted, the standalone pool answers with its syncable
    replicas after a fresh detection round, plus the fencing generation and the
    fatal flag; other pools are answered from all of their replicas."""
    manager = in_process_manager
    _record_pool(manager, manager.HYBRID_POOL)
    _record_pool(manager, manager.STANDALONE_POOL)
    standalone = manager._pools[manager.STANDALONE_POOL].replicas
    probed = []

    async def probe_syncable_replicas():
        probed.append(True)
        return [standalone[1]]

    manager.fault_supervisor = SimpleNamespace(probe_syncable_replicas=probe_syncable_replicas)
    manager._group_generation = 3
    manager._fatal_error = None

    targets = asyncio.run(manager.get_pool_weight_transfer_targets(manager.STANDALONE_POOL))
    assert probed == [True]
    assert targets.worker_handles == standalone[1].workers
    assert targets.server_handles == [standalone[1].servers[0]]
    assert targets.group_generation == 3 and targets.fatal_error is None

    manager.mark_fatal("all rollout replicas are DEAD")
    targets = asyncio.run(manager.get_pool_weight_transfer_targets(manager.STANDALONE_POOL))
    assert targets.fatal_error == "all rollout replicas are DEAD"

    hybrid = asyncio.run(manager.get_pool_weight_transfer_targets(manager.HYBRID_POOL))
    assert hybrid.server_handles == [replica.servers[0] for replica in manager._pools[manager.HYBRID_POOL].replicas]
    assert hybrid.group_generation == 0 and hybrid.fatal_error is None


def test_pool_registry_follows_restarted_and_isolated_replicas(in_process_manager):
    """A restarted or isolated replica must not stay in the pool's registry, and a
    rebuilt replica's new endpoint replaces the old one."""
    manager = in_process_manager
    _record_pool(manager, manager.STANDALONE_POOL)
    pool = manager._pools[manager.STANDALONE_POOL]
    replica = pool.replicas[1]
    original = replica.server
    sibling = pool.replicas[0].server

    # Isolated replica is excluded even while it still holds an old server handle.
    manager.fault_supervisor = SimpleNamespace(is_serving=lambda r: r is not replica)
    manager.refresh_pool_registry()
    assert pool.server_addresses == ["addr-0"]
    assert pool.server_handles == [sibling]

    # Once serving again, empty endpoint during restart is skipped and replacement takes over.
    manager.fault_supervisor = None
    replica.get_request_server_endpoints = lambda: [(None, None)]
    manager.refresh_pool_registry()
    assert pool.server_handles == [sibling]

    replacement = SimpleNamespace(engine_of="replacement")
    replica.get_request_server_endpoints = lambda: [("addr-1-new", replacement)]
    manager.refresh_pool_registry()
    assert pool.server_addresses == ["addr-0", "addr-1-new"]
    assert pool.server_handles == [sibling, replacement]
    assert original not in pool.server_handles


@pytest.mark.parametrize("method", ["enable_pool", "disable_pool"])
def test_pool_switches_are_refused_for_the_supervised_standalone_pool(in_process_manager, method):
    """Under rollout.fault_tolerance the supervisor alone decides which replicas of the
    standalone pool receive requests, so neither switch may override that decision."""
    manager = in_process_manager
    _record_pool(manager, manager.STANDALONE_POOL)
    manager.fault_supervisor = SimpleNamespace()
    routed = manager.global_load_balancer.get_all_servers()

    with pytest.raises(NotImplementedError, match=f"does not support {method}"):
        asyncio.run(getattr(manager, method)(manager.STANDALONE_POOL))

    assert manager.global_load_balancer.get_all_servers() == routed  # nothing was routed or unrouted
