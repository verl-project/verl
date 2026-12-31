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
"""Production-method contracts for vLLM multi-PD; no device or Ray startup."""

import asyncio
import copy
import os
import socket
import types
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from test_pd_contracts_on_cpu import PORTS, REPLICA, SERVER, _load_functions, _metrics_pd_replica, _remote

ADAPTER = "verl/workers/rollout/vllm/vllm_rollout.py"
UTILS = "verl/workers/rollout/vllm/utils/vllm_utils.py"


@pytest.mark.parametrize("reason", ["aborted", "abort"])
def test_aborted_prefill_still_skips_decode(reason):
    dispatch = _load_functions(SERVER, ["_pd_dispatch"], "vLLMHttpServer")._pd_dispatch
    decode = AsyncMock()
    peer = SimpleNamespace(generate=SimpleNamespace(remote=decode))
    result = SimpleNamespace(stop_reason=reason, extra_fields={})
    stub = SimpleNamespace(
        _select_decode_peer=Mock(return_value=peer),
        _disaggregation_kv_transfer_config={"kv_connector": "MooncakeConnectorV2"},
        _build_pd_decode_kv_params=Mock(side_effect=AssertionError("no completed handoff")),
        generate=AsyncMock(return_value=result),
    )
    assert asyncio.run(dispatch(stub, [1], {}, "req")) is result
    decode.assert_not_awaited()


@pytest.mark.parametrize("device,backend", [("cuda", "nixl"), ("cuda", "mooncake"), ("npu", "mooncake")])
@pytest.mark.parametrize("shape", [(1, 3, 4, 4), (2, 2, 4, 4), (2, 3, 2, 4), (3, 1, 2, 2)])
def test_all_engines_have_disjoint_workers_and_every_prefill_gets_all_decodes(device, backend, shape):
    np, nd, ptp, dtp = shape
    replica, spawned = _metrics_pd_replica(2, device, backend, np, nd, ptp, dtp)
    asyncio.run(replica.launch_servers())
    assert len(spawned) == np + nd
    assert [o["role"] for o, _ in spawned] == ["prefill"] * np + ["decode"] * nd
    assert [w for options, _ in spawned for w in options["workers"]] == replica.workers
    offsets = [i * ptp for i in range(np)] + [np * ptp + i * dtp for i in range(nd)]
    assert [o["zmq_base_trainer_rank"] for o, _ in spawned] == offsets
    assert [o["tp"] for o, _ in spawned] == [ptp] * np + [dtp] * nd
    assert len({o["actor_name"] for o, _ in spawned}) == np + nd
    assert len({o["kv_transfer_config"]["engine_id"] for o, _ in spawned}) == np + nd
    if device == "npu":
        assert all(options["mooncake_bootstrap_port"] is None for options, _ in spawned)
    else:
        assert all(
            options["mooncake_bootstrap_port"] == spawned[0][0]["side_channel_port"] for options, _ in spawned[np:]
        )
    for options, server in spawned[:np]:
        if device == "cuda" and backend == "mooncake":
            assert options["mooncake_bootstrap_port"] == options["side_channel_port"]
        server.set_pd_peer.remote.assert_awaited_once_with(
            decode_peers=[s for _, s in spawned[np:]],
            prefill_side_channel_port=options["side_channel_port"],
            prefill_engine_id=options["kv_transfer_config"]["engine_id"],
        )
    assert [h for _, h in replica.get_request_server_endpoints()] == [s for _, s in spawned[:np]]
    assert len(replica.get_metrics_server_endpoints()) == np + nd


@pytest.mark.parametrize("n_prefill,n_decode", [(1, 1), (2, 2)])
def test_ascend_nixl_is_rejected_before_reserving_ports_or_spawning_engines(n_prefill, n_decode):
    replica, spawned = _metrics_pd_replica(0, "npu", "nixl", n_prefill, n_decode)
    with pytest.raises(AssertionError, match="transfer_backend='mooncake'"):
        asyncio.run(replica.launch_servers())
    assert spawned == []
    replica.reserve_on_worker.assert_not_called()


def test_cross_node_workers_fail_before_spawning_any_engine():
    replica, spawned = _metrics_pd_replica(0, "npu", "mooncake", 2, 2)
    replica.workers[-1].__ray_call__ = _remote(lambda fn: ("other-node", "7", "::2"))
    with pytest.raises(ValueError, match="same node"):
        asyncio.run(replica.launch_servers())
    assert spawned == []
    replica.reserve_on_worker.assert_not_called()


class _ConfigOwner:
    def __init__(self, config, model_config, device_mesh):
        self.config = config


@pytest.mark.parametrize(
    "shape,width",
    [((1, 3, 4, 4), 16), ((2, 2, 4, 4), 16), ((2, 3, 2, 4), 16), ((3, 1, 2, 2), 8), ((2, 4, 4, 2), 8)],
)
def test_trainer_actor_and_receiver_ipc_mapping_match_launch_for_every_rank(monkeypatch, shape, width):
    np, nd, ptp, dtp = shape
    footprint = np * ptp + nd * dtp
    lookup = Mock(side_effect=lambda name: name)
    adapter_cls = _load_functions(
        ADAPTER,
        ["ServerAdapter"],
        BaseRollout=_ConfigOwner,
        os=os,
        ray=SimpleNamespace(get_actor=lookup, get_runtime_context=lambda: SimpleNamespace(get_job_id=lambda: "job")),
        torch=SimpleNamespace(no_grad=lambda: lambda f: f),
        VLLM_SLEEP_LEVEL=2,
        is_support_ipc=lambda: True,
    ).ServerAdapter
    receiver = _load_functions(
        UTILS,
        ["_get_zmq_handle"],
        "vLLMColocateWorkerExtension",
        os=os,
        _resolve_vllm_weight_sync_local_rank=lambda rank, cfg: rank,
    )._get_zmq_handle
    config = SimpleNamespace(
        tensor_model_parallel_size=ptp,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
        layered_summon=False,
        disaggregation=SimpleNamespace(
            enabled=True, prefill_replicas=np, decode_replicas=nd, decode_tensor_model_parallel_size=dtp
        ),
    )
    config.get = lambda key, default=None: getattr(config, key, default)
    monkeypatch.setenv("RAY_LOCAL_WORLD_SIZE", str(width))
    monkeypatch.setenv("VERL_RAY_JOB_ID", "job")
    for replica_rank in range(2):
        replica, spawned = _metrics_pd_replica(replica_rank, "npu", "mooncake", *shape, width=width)
        asyncio.run(replica.launch_servers())
        for options, _ in spawned:
            offset = options["zmq_base_trainer_rank"]
            for local in range(options["tp"]):
                monkeypatch.setenv("RANK", str(replica_rank * footprint + offset + local))
                adapter = adapter_cls(config, None, None)
                assert adapter.replica_rank == replica_rank
                assert adapter._pd_role == options["role"]
                assert adapter._pd_tp_local_rank == local
                assert adapter._ensure_server_handle() is (local == 0)
                if local == 0:
                    assert adapter.server_handle == options["actor_name"]
                monkeypatch.setenv("VERL_REPLICA_RANK", str(replica_rank))
                monkeypatch.setenv("VERL_ZMQ_BASE_TRAINER_RANK", str(offset))
                assert adapter.zmq_handle == receiver(SimpleNamespace(local_rank=local, model_runner=None))
    assert lookup.call_count == 2 * (np + nd)


@pytest.mark.parametrize("np,nd,ptp,dtp,expected", [(1, 3, 4, 4, 16), (2, 2, 4, 4, 16), (3, 1, 2, 2, 8)])
def test_replica_initialization_counts_all_prefill_workers(np, nd, ptp, dtp, expected):
    class Parent:
        def __init__(self, replica_rank, config, model_config, gpus_per_node, *args):
            self.replica_rank = replica_rank
            self.config = config
            self.gpus_per_node = gpus_per_node

    cls = _load_functions(REPLICA, ["vLLMPDReplica"], vLLMReplica=Parent).vLLMPDReplica
    config = SimpleNamespace(
        tensor_model_parallel_size=ptp,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
        disaggregation=SimpleNamespace(
            enabled=True,
            transfer_backend="mooncake",
            prefill_replicas=np,
            decode_replicas=nd,
            decode_tensor_model_parallel_size=dtp,
        ),
    )
    replica = cls(0, config, None, gpus_per_node=16)
    assert replica.world_size == expected
    assert replica.nnodes == 1
    cls._is_ascend_platform = staticmethod(lambda: True)
    with pytest.raises(ValueError, match="whole nodes"):
        cls(0, config, None, gpus_per_node=expected - 1)
    config.data_parallel_size = 2
    with pytest.raises(NotImplementedError, match="data_parallel_size=1"):
        cls(0, config, None, gpus_per_node=16)
    config.data_parallel_size = 1
    config.pipeline_model_parallel_size = 2
    with pytest.raises(NotImplementedError, match="pipeline_model_parallel_size=1"):
        cls(0, config, None, gpus_per_node=16)


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("value", [0, -0.1, 1.1])
def test_invalid_role_memory_fraction_is_rejected(role, value):
    validate = _load_functions(
        "verl/workers/config/disaggregation.py",
        ["__post_init__"],
        "DisaggregationConfig",
        _ALLOWED_BACKENDS=("mooncake",),
        _ALLOWED_MOONCAKE_PROTOCOLS=("tcp",),
    ).__post_init__
    config = SimpleNamespace(
        enabled=True,
        transfer_backend="mooncake",
        mooncake_protocol="tcp",
        prefill_replicas=2,
        decode_replicas=2,
        decode_tensor_model_parallel_size=4,
        prefill_gpu_memory_utilization=None,
        decode_gpu_memory_utilization=None,
        prefill_engine_kwargs={},
        decode_engine_kwargs={},
        bootstrap_port=None,
    )
    setattr(config, f"{role}_gpu_memory_utilization", value)
    with pytest.raises(ValueError, match=f"{role}_gpu_memory_utilization"):
        validate(config)


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize(
    "key",
    [
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "data_parallel_size",
        "data_parallel_size_local",
        "data_parallel_start_rank",
        "kv_transfer_config",
        "worker_extension_cls",
    ],
)
@pytest.mark.parametrize("dashed", [False, True])
@pytest.mark.parametrize("value", [8, None])
def test_role_overrides_cannot_change_the_planned_topology(role, key, dashed, value):
    validate = _load_functions(
        "verl/workers/config/disaggregation.py",
        ["__post_init__"],
        "DisaggregationConfig",
        _ALLOWED_BACKENDS=("mooncake",),
        _ALLOWED_MOONCAKE_PROTOCOLS=("tcp",),
    ).__post_init__
    config = SimpleNamespace(
        enabled=True,
        transfer_backend="mooncake",
        mooncake_protocol="tcp",
        prefill_replicas=2,
        decode_replicas=2,
        decode_tensor_model_parallel_size=4,
        prefill_gpu_memory_utilization=None,
        decode_gpu_memory_utilization=None,
        prefill_engine_kwargs={},
        decode_engine_kwargs={},
        bootstrap_port=None,
    )
    key = key.replace("_", "-") if dashed else key
    setattr(config, f"{role}_engine_kwargs", {key: value})
    if value is None:
        validate(config)
    else:
        with pytest.raises(ValueError, match="cannot override PD topology"):
            validate(config)


def _bind_pd_lifecycle(replica):
    names = [
        "drain_requests",
        "disconnect_kv_transfer_peers",
        "_release_consumers_first",
        "sleep_engines",
        "release_kv_cache_engines",
    ]
    loaded = _load_functions(REPLICA, names, "vLLMPDReplica")
    for name in names:
        setattr(replica, name, types.MethodType(getattr(loaded, name), replica))
    vllm = _load_functions(SERVER, ["sleep", "release_kv_cache"], "vLLMReplica")
    replica.sleep = types.MethodType(vllm.sleep, replica)
    replica.release_kv_cache = types.MethodType(vllm.release_kv_cache, replica)
    return replica


@pytest.mark.parametrize(
    "device,backend,pool_enabled",
    [
        ("npu", "mooncake", True),
        ("npu", "mooncake", False),
        ("cuda", "mooncake", False),
        ("cuda", "nixl", False),
    ],
)
def test_sleep_drains_every_engine_and_orders_mooncake_consumers_first(device, backend, pool_enabled):
    events = []

    def server(name):
        return SimpleNamespace(
            wait_for_requests_to_drain=_remote(lambda: events.append(("drain", name))),
            collective_rpc=_remote(lambda *args, **kwargs: events.append(("disconnect", name))),
            sleep=_remote(lambda: events.append(("sleep", name))),
        )

    prefills = [server("p0"), server("p1")]
    decodes = [server("d0"), server("d1")]
    replica = SimpleNamespace(
        _prefill_servers=prefills,
        _decode_servers=decodes,
        servers=prefills + decodes,
        _is_ascend_platform=lambda: device == "npu",
        config=SimpleNamespace(
            disaggregation=SimpleNamespace(transfer_backend=backend),
            kv_cache_pool=SimpleNamespace(enabled=pool_enabled),
        ),
    )
    _bind_pd_lifecycle(replica)
    asyncio.run(replica.sleep())
    order = ["d0", "d1", "p0", "p1"] if device == "npu" or backend == "mooncake" else ["p0", "p1", "d0", "d1"]
    names = ("p0", "p1", "d0", "d1")
    expected = [("drain", name) for name in names]
    if device == "npu" and pool_enabled:
        expected += [("disconnect", name) for name in names]
    expected += [("sleep", name) for name in order]
    assert events == expected


def test_abort_finishes_every_prefill_before_any_decode():
    abort = _load_functions(REPLICA, ["abort_all_requests"], "vLLMPDReplica").abort_all_requests
    events = []

    def server(name):
        def record(**kwargs):
            events.append((name, kwargs["abort_only"]))
            return {"aborted_count": 1, "request_ids": [name]}

        return SimpleNamespace(abort_all_requests=_remote(record))

    prefills = [server("p0"), server("p1")]
    decodes = [server("d0"), server("d1")]
    replica = SimpleNamespace(_prefill_servers=prefills, _decode_servers=decodes)
    result = asyncio.run(abort(replica, abort_only=True))
    assert events == [("p0", True), ("p1", True), ("d0", True), ("d1", True)]
    assert result["aborted_count"] == 4
    assert result["request_ids"] == ["p0", "p1", "d0", "d1"]


def test_ascend_v2_reserves_scheduler_port_on_every_engine():
    replica, _spawned = _metrics_pd_replica(0, "npu", "mooncake", n_prefill=2, n_decode=2, prefill_tp=2, decode_tp=4)
    asyncio.run(replica.launch_servers())
    _worker, _reservation, _host, contiguous, prefill_widths, decode_widths = replica.reserve_on_worker.call_args.args
    assert contiguous is True
    assert prefill_widths == [3, 3]
    assert decode_widths == [5, 5]
    replica.release_on_worker.assert_not_called()


def test_gpu_port_width_stays_one_range_per_rank():
    replica, _spawned = _metrics_pd_replica(0, "cuda", "mooncake", n_prefill=2, n_decode=1, prefill_tp=2, decode_tp=4)
    asyncio.run(replica.launch_servers())
    _worker, _reservation, _host, contiguous, prefill_widths, decode_widths = replica.reserve_on_worker.call_args.args
    assert contiguous is False
    assert prefill_widths == [2, 2]
    assert decode_widths == [4]


def test_decode_sleep_failure_does_not_release_prefill():
    p_sleep = AsyncMock()
    p = SimpleNamespace(
        wait_for_requests_to_drain=SimpleNamespace(remote=AsyncMock()),
        collective_rpc=SimpleNamespace(remote=AsyncMock()),
        sleep=SimpleNamespace(remote=p_sleep),
    )
    d = SimpleNamespace(
        wait_for_requests_to_drain=SimpleNamespace(remote=AsyncMock()),
        collective_rpc=SimpleNamespace(remote=AsyncMock()),
        sleep=SimpleNamespace(remote=AsyncMock(side_effect=RuntimeError("unregister failed"))),
    )
    replica = SimpleNamespace(
        _prefill_servers=[p],
        _decode_servers=[d],
        servers=[p, d],
        _is_ascend_platform=lambda: True,
        config=SimpleNamespace(
            disaggregation=SimpleNamespace(transfer_backend="mooncake"),
            kv_cache_pool=SimpleNamespace(enabled=False),
        ),
    )
    _bind_pd_lifecycle(replica)
    with pytest.raises(RuntimeError, match="unregister failed"):
        asyncio.run(replica.sleep())
    p_sleep.assert_not_awaited()


@pytest.mark.parametrize("contiguous", [False, True])
def test_each_engine_port_reservation_is_disjoint(contiguous):
    def allocate(address, with_alive_sock):
        sock = socket.socket()
        sock.bind((address, 0))
        return sock.getsockname()[1], sock

    methods = _load_functions(
        PORTS,
        ["reserve_pd_ports", "release_pd_ports", "_reserve_port_range"],
        socket=socket,
        get_free_port=allocate,
        is_valid_ipv6_address=lambda host: False,
    )
    worker = SimpleNamespace()
    pp, dp = methods.reserve_pd_ports(worker, "key", "127.0.0.1", contiguous, [2, 2], [4, 4, 4])
    try:
        assert len(pp) == 2 and len(dp) == 3
        if contiguous:
            ports = [base + rank for bases, tp in ((pp, 2), (dp, 4)) for base in bases for rank in range(tp)]
            assert len(set(ports)) == 16
            for port in ports:
                with socket.socket() as probe:
                    probe.bind(("127.0.0.1", port))
        else:
            held = worker._verl_pd_port_reservations["key"]
            assert len(held) == len(set(pp + dp)) == 5
            assert [sock.getsockname()[1] for sock in held] == pp + dp
    finally:
        methods.release_pd_ports(worker, "key")
    if not contiguous:
        assert all(sock.fileno() == -1 for sock in held)
    methods.release_pd_ports(worker, "key")


def test_gpu_launch_failure_releases_on_same_worker():
    replica, _ = _metrics_pd_replica(0, "cuda", "mooncake")
    replica._spawn_pd_server = Mock(side_effect=RuntimeError("spawn failed"))
    with pytest.raises(RuntimeError, match="spawn failed"):
        asyncio.run(replica.launch_servers())
    owner, key, *_ = replica.reserve_on_worker.call_args.args
    assert owner is replica.workers[0]
    replica.release_on_worker.assert_called_once_with(owner, key)


@dataclass
class _RoleConfig:
    disaggregation: object
    engine_kwargs: dict
    checkpoint_engine: SimpleNamespace = field(default_factory=lambda: SimpleNamespace(backend="naive"))
    expert_parallel_size: int = 1
    tensor_model_parallel_size: int = 4
    gpu_memory_utilization: float = 0.5
    ray_actor_max_concurrency: int = 128
    kv_cache_pool: SimpleNamespace = field(default_factory=lambda: SimpleNamespace(enabled=False))


def _spawn_role_configs(config, mooncake_bootstrap_port=40000, role_tps=(2, 2), nnodes=1):
    """Capture both roles' actor configs without starting Ray or vLLM."""
    spawn = _load_functions(
        REPLICA,
        ["_spawn_pd_server"],
        "vLLMPDReplica",
        copy=copy,
        _dc_replace=replace,
        os=os,
        ray=SimpleNamespace(
            get_runtime_context=lambda: SimpleNamespace(get_job_id=lambda: "job"),
            util=SimpleNamespace(scheduling_strategies=SimpleNamespace(NodeAffinitySchedulingStrategy=lambda **kw: kw)),
        ),
    )._spawn_pd_server
    actor = Mock()
    actor.options.return_value.remote.side_effect = lambda **kwargs: kwargs
    replica = SimpleNamespace(
        config=config,
        server_class=actor,
        model_config=None,
        rollout_mode=None,
        replica_rank=0,
        gpus_per_replica_node=16,
        nnodes=nnodes,
    )
    outputs = []
    for (role, offset), tp in zip((("prefill", 0), ("decode", 4)), role_tps, strict=True):
        outputs.append(
            spawn(replica, role, [], "node", "0,1", tp, {}, "127.0.0.1", 39000, mooncake_bootstrap_port, role, offset)
        )
    return [result["config"] for result in outputs], actor


@pytest.mark.parametrize("bootstrap_port", [None, 40000])
def test_bootstrap_environment_is_only_set_when_requested(bootstrap_port):
    config = _RoleConfig(
        disaggregation=SimpleNamespace(
            prefill_gpu_memory_utilization=None,
            decode_gpu_memory_utilization=None,
            prefill_engine_kwargs={},
            decode_engine_kwargs={},
        ),
        engine_kwargs={"vllm": {}},
    )
    _, actor = _spawn_role_configs(config, mooncake_bootstrap_port=bootstrap_port)
    for call in actor.options.call_args_list:
        env_vars = call.kwargs["runtime_env"]["env_vars"]
        if bootstrap_port is None:
            assert "VLLM_MOONCAKE_BOOTSTRAP_PORT" not in env_vars
        else:
            assert env_vars["VLLM_MOONCAKE_BOOTSTRAP_PORT"] == "40000"


def test_role_overrides_are_isolated_and_default_memory_is_inherited():
    config = _RoleConfig(
        disaggregation=SimpleNamespace(
            prefill_gpu_memory_utilization=0.7,
            decode_gpu_memory_utilization=None,
            prefill_engine_kwargs={"max_num_batched_tokens": 65536, "max_num_seqs": None},
            decode_engine_kwargs={"max_num_batched_tokens": 8192},
        ),
        engine_kwargs={"vllm": {"max_num_seqs": 32, "compilation_config": {"cudagraph_mode": "NONE"}}},
    )
    (p, d), actor = _spawn_role_configs(config)
    assert p.gpu_memory_utilization == 0.7 and d.gpu_memory_utilization == 0.5
    assert p.tensor_model_parallel_size == d.tensor_model_parallel_size == 2
    assert p.engine_kwargs["vllm"]["max_num_batched_tokens"] == 65536
    assert d.engine_kwargs["vllm"]["max_num_batched_tokens"] == 8192
    assert p.engine_kwargs["vllm"]["max_num_seqs"] == d.engine_kwargs["vllm"]["max_num_seqs"] == 32
    p.engine_kwargs["vllm"]["compilation_config"]["cudagraph_mode"] = "PIECEWISE"
    assert d.engine_kwargs["vllm"]["compilation_config"]["cudagraph_mode"] == "NONE"
    assert config.engine_kwargs == {"vllm": {"max_num_seqs": 32, "compilation_config": {"cudagraph_mode": "NONE"}}}
    assert [
        call.kwargs["runtime_env"]["env_vars"]["VERL_ZMQ_BASE_TRAINER_RANK"] for call in actor.options.call_args_list
    ] == ["0", "4"]


@pytest.mark.parametrize("engine_kwargs", [{}, {"vllm": None}, {"vllm": {}}])
def test_missing_or_null_vllm_kwargs_accept_role_overrides(engine_kwargs):
    original = copy.deepcopy(engine_kwargs)
    config = _RoleConfig(
        disaggregation=SimpleNamespace(
            prefill_gpu_memory_utilization=None,
            decode_gpu_memory_utilization=None,
            prefill_engine_kwargs={},
            decode_engine_kwargs={"max_num_batched_tokens": 8192},
        ),
        engine_kwargs=engine_kwargs,
    )
    (p, d), _ = _spawn_role_configs(config)
    assert p.engine_kwargs["vllm"] == {}
    assert d.engine_kwargs["vllm"] == {"max_num_batched_tokens": 8192}
    assert p.gpu_memory_utilization == d.gpu_memory_utilization == 0.5
    assert config.engine_kwargs == original


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("memory", [None, 0.6])
@pytest.mark.parametrize("key", ["gpu_memory_utilization", "gpu-memory-utilization"])
def test_explicit_role_memory_takes_priority_over_engine_kwargs(role, memory, key):
    config = _RoleConfig(
        disaggregation=SimpleNamespace(
            prefill_gpu_memory_utilization=None,
            decode_gpu_memory_utilization=None,
            prefill_engine_kwargs={},
            decode_engine_kwargs={},
        ),
        engine_kwargs={"vllm": {key: 0.8, "max_num_seqs": 32}},
    )
    setattr(config.disaggregation, f"{role}_gpu_memory_utilization", memory)
    # Include a conflicting role kwarg as well: the explicit field wins over both.
    setattr(config.disaggregation, f"{role}_engine_kwargs", {key: 0.9})
    (p, d), _ = _spawn_role_configs(config)
    selected, other = (p, d) if role == "prefill" else (d, p)
    if memory is None:
        assert selected.gpu_memory_utilization == 0.5
        assert selected.engine_kwargs["vllm"] == {key: 0.9, "max_num_seqs": 32}
    else:
        assert selected.gpu_memory_utilization == 0.6
        assert selected.engine_kwargs["vllm"] == {"gpu_memory_utilization": 0.6, "max_num_seqs": 32}
    assert other.gpu_memory_utilization == 0.5
    assert other.engine_kwargs["vllm"] == {key: 0.8, "max_num_seqs": 32}
    assert config.engine_kwargs == {"vllm": {key: 0.8, "max_num_seqs": 32}}


@pytest.mark.parametrize("width", [8, 4])
def test_multihost_2p4d_keeps_tp_local_and_connects_every_decode(width):
    replica, spawned = _metrics_pd_replica(0, "npu", "mooncake", 2, 4, 4, 2, width=width)
    asyncio.run(replica.launch_servers())
    assert len(spawned) == 6
    assert len(replica.reserve_on_worker.call_args_list) == 16 // width
    for i, call in enumerate(replica.reserve_on_worker.call_args_list):
        assert call.args[0] is replica.workers[i * width]
        sizes = ([5] * (width // 4), []) if i * width < 8 else ([], [3] * (width // 2))
        assert call.args[2:] == (f"10.0.0.{i + 1}", True, *sizes)
    for (opts, server), start in zip(spawned, [0, 4, 8, 10, 12, 14], strict=True):
        node, local = divmod(start, width)
        assert opts["node_id"] == f"node-{node}"
        assert opts["side_channel_host"] == f"10.0.0.{node + 1}"
        assert opts["zmq_base_trainer_rank"] == start
        tp = 4 if start < 8 else 2
        assert opts["cuda_visible_devices"] == ",".join(str(j) for j in range(local, local + tp))
        assert opts["workers"] == replica.workers[start : start + tp]
        assert opts["kv_transfer_config"]["kv_port"] == 30000 + (local // tp) * (tp + 1)
        assert opts["kv_transfer_config"]["kv_connector"] == "MooncakeConnectorV2"
        if start < 8:
            assert server.set_pd_peer.remote.await_args.kwargs["decode_peers"] == replica._decode_servers
    assert [s for _, s in replica.get_request_server_endpoints()] == replica._prefill_servers
    assert len(replica.get_metrics_server_endpoints()) == 6


@pytest.mark.parametrize(
    "host,ip,duplicate_device",
    [
        ("node-0", "10.0.0.2", False),
        ("node-1", "10.0.0.1", False),
        ("node-1", "127.0.0.1", False),
        ("node-1", "10.0.0.2", True),
    ],
)
def test_reject_invalid_multihost_placement_before_spawn(host, ip, duplicate_device):
    replica, spawned = _metrics_pd_replica(0, "npu", "mooncake", 1, 2, 2, 1, width=2)
    for i, worker in enumerate(replica.workers[2:]):
        worker.__ray_call__ = _remote(lambda fn, i=i: (host, "0" if duplicate_device else str(i), ip))
    with pytest.raises(ValueError, match="Multi-node PD"):
        asyncio.run(replica.launch_servers())
    assert not spawned


def test_multihost_environment_pins_each_engine_to_its_own_host_and_devices():
    cfg = _RoleConfig(
        disaggregation=SimpleNamespace(
            prefill_gpu_memory_utilization=None,
            decode_gpu_memory_utilization=None,
            prefill_engine_kwargs={},
            decode_engine_kwargs={},
        ),
        engine_kwargs={},
    )
    _, actor = _spawn_role_configs(cfg, mooncake_bootstrap_port=None, nnodes=2)
    for call in actor.options.call_args_list:
        env = call.kwargs["runtime_env"]["env_vars"]
        assert env["VLLM_HOST_IP"] == env["VLLM_NIXL_SIDE_CHANNEL_HOST"]
        assert env["ASCEND_RT_VISIBLE_DEVICES"] == "0,1"
        assert "VLLM_MOONCAKE_BOOTSTRAP_PORT" not in env
