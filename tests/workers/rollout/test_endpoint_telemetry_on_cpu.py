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
"""0-GPU CPU unit tests for EndpointTelemetry and per-endpoint snapshot collection (#9432 PR 1)."""

from __future__ import annotations

import asyncio
import importlib
import pickle
import sys
from types import ModuleType, SimpleNamespace

import pytest

from verl.workers.rollout.replica import RolloutReplica
from verl.workers.rollout.server import BaseRolloutHttpServer
from verl.workers.rollout.telemetry import TELEMETRY_WIRE_KEYS, EndpointTelemetry


class _DummyBaseServer(BaseRolloutHttpServer):
    async def resume_weights(self):
        pass

    async def clear_kv_cache(self):
        pass

    async def release_kv_cache(self):
        pass

    async def resume_kv_cache(self):
        pass

    async def abort_all_requests(self, *, reject_request: bool = False):
        pass

    async def resume_generation(self):
        pass


class _DummyUnifiedReplica(RolloutReplica):
    async def launch_servers(self):
        return None


class _FakeRemoteTelemetryMethod:
    def __init__(self, result):
        self._result = result

    async def remote(self):
        if isinstance(self._result, BaseException):
            raise self._result
        return self._result


class _FakeServerActor:
    def __init__(self, result):
        self.get_telemetry_snapshot = _FakeRemoteTelemetryMethod(result)


class _FakePrometheusMetric:
    def __init__(self, sample_name: str, values: list[float]):
        self._sample_name = sample_name
        self._values = values

    def collect(self):
        samples = [SimpleNamespace(name=self._sample_name, value=v) for v in self._values]
        return [SimpleNamespace(samples=samples)]


def _import_under_stubs(
    monkeypatch: pytest.MonkeyPatch,
    stubs: dict[str, ModuleType],
    target_modules: tuple[str, ...],
) -> tuple[ModuleType, ...]:
    """Import ``target_modules`` under temporary ``sys.modules`` stubs.

    Ensures teardown restores pre-existing cached modules and removes every
    module newly imported while stubs are active (including transitive imports
    bound to stubbed symbols).
    """
    preexisting = set(sys.modules)
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    for name in target_modules:
        if name in preexisting:
            monkeypatch.delitem(sys.modules, name, raising=False)
    loaded = tuple(importlib.import_module(name) for name in target_modules)
    for name in set(sys.modules) - preexisting - set(stubs):
        mod = sys.modules.pop(name)
        monkeypatch.setitem(sys.modules, name, mod)
    return loaded


def _import_vllm_classes(monkeypatch, *, force_stubs: bool = False):
    """Import vLLMHttpServer and vLLMPDReplica with real vllm if installed, else minimal stubs."""
    if not force_stubs:
        try:
            from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer
            from verl.workers.rollout.vllm.vllm_pd_replica import vLLMPDReplica

            return vLLMHttpServer, vLLMPDReplica
        except ModuleNotFoundError as exc:
            if exc.name and not exc.name.startswith("vllm"):
                raise

    import msgspec

    stub_names = (
        "vllm",
        "vllm.engine",
        "vllm.engine.arg_utils",
        "vllm.entrypoints",
        "vllm.entrypoints.cli",
        "vllm.entrypoints.cli.serve",
        "vllm.entrypoints.openai",
        "vllm.entrypoints.openai.api_server",
        "vllm.entrypoints.openai.parser",
        "vllm.entrypoints.openai.parser.harmony_utils",
        "vllm.inputs",
        "vllm.lora",
        "vllm.lora.lora_model",
        "vllm.lora.request",
        "vllm.lora.utils",
        "vllm.lora.worker_manager",
        "vllm.outputs",
        "vllm.sampling_params",
        "vllm.usage",
        "vllm.usage.usage_lib",
        "vllm.utils",
        "vllm.utils.argparse_utils",
        "vllm.v1",
        "vllm.v1.engine",
        "vllm.v1.engine.async_llm",
        "vllm.v1.engine.exceptions",
        "vllm.v1.metrics",
        "vllm.v1.metrics.loggers",
    )
    stubs: dict[str, ModuleType] = {}
    for name in stub_names:
        mod = ModuleType(name)
        mod.__path__ = []
        stubs[name] = mod

    class _EngineDeadError(Exception):
        pass

    class _LoRARequest(msgspec.Struct):
        pass

    class _PrometheusStatLogger:
        pass

    stubs["vllm"].SamplingParams = object
    stubs["vllm.engine.arg_utils"].AsyncEngineArgs = object
    stubs["vllm.entrypoints.cli.serve"].run_headless = lambda *a, **kw: None
    stubs["vllm.entrypoints.openai.api_server"].build_app = lambda *a, **kw: None
    stubs["vllm.entrypoints.openai.api_server"].init_app_state = lambda *a, **kw: None
    stubs["vllm.entrypoints.openai.parser.harmony_utils"].get_encoding = lambda *a, **kw: None
    stubs["vllm.inputs"].TokensPrompt = object
    stubs["vllm.lora.lora_model"].LoRAModel = object
    stubs["vllm.lora.request"].LoRARequest = _LoRARequest
    stubs["vllm.lora.utils"].get_adapter_absolute_path = lambda p: p
    stubs["vllm.lora.worker_manager"].LRUCacheWorkerLoRAManager = object
    stubs["vllm.outputs"].STREAM_FINISHED = object()
    stubs["vllm.outputs"].RequestOutput = object
    stubs["vllm.sampling_params"].RequestOutputKind = SimpleNamespace(FINAL_ONLY="FINAL_ONLY")
    stubs["vllm.usage.usage_lib"].UsageContext = SimpleNamespace(OPENAI_API_SERVER="OPENAI_API_SERVER")
    stubs["vllm.utils.argparse_utils"].FlexibleArgumentParser = object
    stubs["vllm.v1.engine.async_llm"].AsyncLLM = object
    stubs["vllm.v1.engine.exceptions"].EngineDeadError = _EngineDeadError
    stubs["vllm.v1.metrics.loggers"].PrometheusStatLogger = _PrometheusStatLogger

    vllm_server_mod, vllm_pd_mod = _import_under_stubs(
        monkeypatch,
        stubs,
        (
            "verl.workers.rollout.vllm.vllm_async_server",
            "verl.workers.rollout.vllm.vllm_pd_replica",
        ),
    )
    return vllm_server_mod.vLLMHttpServer, vllm_pd_mod.vLLMPDReplica


def test_endpoint_telemetry_validation_serialization_and_staleness():
    snap = EndpointTelemetry(
        server_id="10.0.0.1:8000",
        role="decode",
        kv_cache_usage=0.625,
        num_waiting_requests=3,
        num_running_requests=12,
        num_waiting_tokens=4096,
        prefix_cache_hit_rate=0.75,
        observed_at_monotonic=100.0,
    )
    assert pickle.loads(pickle.dumps(snap)) == snap

    wire = snap.to_wire_metrics()
    assert set(wire.keys()) == set(TELEMETRY_WIRE_KEYS)
    assert wire == {
        "kv_cache_usage": 0.625,
        "num_waiting_requests": 3,
        "num_running_requests": 12,
        "num_waiting_tokens": 4096,
        "prefix_cache_hit_rate": 0.75,
    }
    flat = snap.to_dict()
    assert flat["server_id"] == "10.0.0.1:8000"
    assert flat["role"] == "decode"
    assert flat["observed_at_monotonic"] == 100.0
    assert all(type(v) in (str, int, float) for v in flat.values())

    assert snap.is_stale(now_monotonic=102.0, ttl_s=5.0) is False
    assert snap.is_stale(now_monotonic=105.0, ttl_s=5.0) is False
    assert snap.is_stale(now_monotonic=105.1, ttl_s=5.0) is True
    assert snap.is_stale(now_monotonic=99.0, ttl_s=5.0) is True
    assert snap.is_stale(now_monotonic=100.0, ttl_s=0.0) is True

    no_ts = EndpointTelemetry(
        server_id="10.0.0.1:8000",
        kv_cache_usage=0.2,
        num_waiting_requests=0,
        num_running_requests=1,
    )
    assert no_ts.is_stale(now_monotonic=100.0, ttl_s=5.0) is True


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"server_id": "", "kv_cache_usage": 0.1, "num_waiting_requests": 0, "num_running_requests": 0}, "server_id"),
        (
            {
                "server_id": "s0",
                "role": "invalid",
                "kv_cache_usage": 0.1,
                "num_waiting_requests": 0,
                "num_running_requests": 0,
            },
            "role",
        ),
        (
            {"server_id": "s0", "kv_cache_usage": 1.5, "num_waiting_requests": 0, "num_running_requests": 0},
            "kv_cache_usage",
        ),
        (
            {"server_id": "s0", "kv_cache_usage": float("nan"), "num_waiting_requests": 0, "num_running_requests": 0},
            "kv_cache_usage",
        ),
        (
            {"server_id": "s0", "kv_cache_usage": True, "num_waiting_requests": 0, "num_running_requests": 0},
            "kv_cache_usage",
        ),
        (
            {"server_id": "s0", "kv_cache_usage": 0.5, "num_waiting_requests": True, "num_running_requests": 0},
            "num_waiting_requests",
        ),
        (
            {"server_id": "s0", "kv_cache_usage": 0.5, "num_waiting_requests": -1, "num_running_requests": 0},
            "num_waiting_requests",
        ),
        (
            {"server_id": "s0", "kv_cache_usage": 0.5, "num_waiting_requests": 0, "num_running_requests": 1.5},
            "num_running_requests",
        ),
        (
            {
                "server_id": "s0",
                "kv_cache_usage": 0.5,
                "num_waiting_requests": 0,
                "num_running_requests": 1,
                "prefix_cache_hit_rate": -0.1,
            },
            "prefix_cache_hit_rate",
        ),
    ],
)
def test_endpoint_telemetry_rejects_invalid_values(kwargs, match):
    with pytest.raises(ValueError, match=match):
        EndpointTelemetry(**kwargs)


def test_endpoint_telemetry_from_raw_snapshot_requires_core_keys():
    with pytest.raises(ValueError, match="missing required keys"):
        EndpointTelemetry.from_raw_snapshot(server_id="s0", role="unified", raw={"kv_cache_usage": 0.2})


def test_base_http_server_default_telemetry_snapshot_returns_none():
    srv = _DummyBaseServer()
    assert asyncio.run(srv.get_telemetry_snapshot()) is None


def test_vllm_server_get_telemetry_snapshot_unified_pd_and_fallbacks(monkeypatch):
    vLLMHttpServer, _ = _import_vllm_classes(monkeypatch)
    prom_cls = sys.modules["vllm.v1.metrics.loggers"].PrometheusStatLogger

    class _FakePromLogger(prom_cls):
        def __init__(self, kv_vals, wait_vals, run_vals):
            self.gauge_kv_cache_usage = {0: _FakePrometheusMetric("vllm:kv_cache_usage_perc", kv_vals)}
            self.gauge_scheduler_waiting = {0: _FakePrometheusMetric("vllm:num_requests_waiting", wait_vals)}
            self.gauge_scheduler_running = {0: _FakePrometheusMetric("vllm:num_requests_running", run_vals)}

    def _make_vllm_server(*, role: str = "null", node_rank: int = 0, prom_logger=None):
        srv = object.__new__(vLLMHttpServer)
        srv.node_rank = node_rank
        srv._disaggregation_role = role
        if prom_logger is not None:
            srv.engine = SimpleNamespace(logger_manager=SimpleNamespace(prometheus_logger=prom_logger))
        return srv

    async def _run():
        # Unified server returns live telemetry matching snapshot().
        unified = _make_vllm_server(role="null", prom_logger=_FakePromLogger([0.25, 0.70], [2, 1], [4, 3]))
        expected = {"kv_cache_usage": 0.70, "num_waiting_requests": 3, "num_running_requests": 7}
        assert await unified.get_telemetry_snapshot() == expected
        assert await unified.snapshot() == expected

        # PD prefill/decode servers return local endpoint telemetry via get_telemetry_snapshot(),
        # while preserving snapshot()'s NotImplementedError guard for backward compatibility.
        for pd_role in ("prefill", "decode"):
            pd_srv = _make_vllm_server(role=pd_role, prom_logger=_FakePromLogger([0.42], [5], [2]))
            assert await pd_srv.get_telemetry_snapshot() == {
                "kv_cache_usage": 0.42,
                "num_waiting_requests": 5,
                "num_running_requests": 2,
            }
            with pytest.raises(NotImplementedError, match="does not support PD disaggregation"):
                await pd_srv.snapshot()

        # Non-head, unlaunched, stats-disabled, and empty-gauge servers degrade cleanly to None.
        headless = _make_vllm_server(node_rank=1)
        assert await headless.get_telemetry_snapshot() is None

        unlaunched = _make_vllm_server(node_rank=0)
        assert await unlaunched.get_telemetry_snapshot() is None

        disabled_stats = _make_vllm_server(node_rank=0)
        disabled_stats.engine = SimpleNamespace(logger_manager=None)
        assert await disabled_stats.get_telemetry_snapshot() is None

        empty_gauges = _make_vllm_server(prom_logger=_FakePromLogger([], [0], [0]))
        assert await empty_gauges.get_telemetry_snapshot() is None

    asyncio.run(_run())


def test_unified_replica_get_endpoint_snapshots():
    async def _run():
        rep = object.__new__(_DummyUnifiedReplica)
        rep._server_address = None
        rep._server_handle = None
        assert await rep.get_endpoint_snapshots() == {}

        rep._server_address = "10.0.0.1:8000"
        rep._server_handle = _FakeServerActor(None)
        assert await rep.get_endpoint_snapshots() == {}

        rep._server_handle = _FakeServerActor(
            {"kv_cache_usage": 0.5, "num_waiting_requests": 2, "num_running_requests": 6}
        )
        snaps = await rep.get_endpoint_snapshots()
        assert list(snaps.keys()) == ["10.0.0.1:8000"]
        snap = snaps["10.0.0.1:8000"]
        assert snap.server_id == "10.0.0.1:8000"
        assert snap.role == "unified"
        assert snap.kv_cache_usage == 0.5
        assert snap.num_waiting_requests == 2
        assert snap.num_running_requests == 6
        assert snap.observed_at_monotonic is not None

    asyncio.run(_run())


def test_vllm_pd_replica_get_endpoint_snapshots_per_role_and_partial_failure(monkeypatch):
    _, vLLMPDReplica = _import_vllm_classes(monkeypatch)

    async def _run():
        rep = object.__new__(vLLMPDReplica)
        rep._prefill_server_addresses = ["10.0.0.1:8001", "10.0.0.1:8002"]
        rep._prefill_servers = [
            _FakeServerActor({"kv_cache_usage": 0.20, "num_waiting_requests": 8, "num_running_requests": 4}),
            _FakeServerActor(None),  # stats disabled on prefill-1 -> cleanly omitted
        ]
        rep._decode_server_addresses = ["10.0.0.1:9001", "10.0.0.1:9002"]
        rep._decode_servers = [
            _FakeServerActor({"kv_cache_usage": 0.91, "num_waiting_requests": 1, "num_running_requests": 32}),
            _FakeServerActor(RuntimeError("transient rpc timeout")),  # transient error -> peer data preserved
        ]

        snaps = await rep.get_endpoint_snapshots()
        assert set(snaps.keys()) == {"10.0.0.1:8001", "10.0.0.1:9001"}

        prefill_snap = snaps["10.0.0.1:8001"]
        assert prefill_snap.server_id == "10.0.0.1:8001"
        assert prefill_snap.role == "prefill"
        assert prefill_snap.kv_cache_usage == 0.20
        assert prefill_snap.num_waiting_requests == 8
        assert prefill_snap.num_running_requests == 4

        decode_snap = snaps["10.0.0.1:9001"]
        assert decode_snap.server_id == "10.0.0.1:9001"
        assert decode_snap.role == "decode"
        assert decode_snap.kv_cache_usage == 0.91
        assert decode_snap.num_waiting_requests == 1
        assert decode_snap.num_running_requests == 32

        # Address/server mismatch before launch fails loudly.
        rep._decode_server_addresses = ["10.0.0.1:9001"]
        with pytest.raises(RuntimeError, match="PD decode telemetry endpoints are not ready"):
            await rep.get_endpoint_snapshots()

    asyncio.run(_run())


def _import_sglang_classes(monkeypatch):
    """Import SGLangHttpServer and SGLangPDReplica on CPU with minimal sglang stubs."""
    stub_names = [
        "sglang",
        "sglang.srt",
        "sglang.srt.entrypoints",
        "sglang.srt.entrypoints.engine",
        "sglang.srt.entrypoints.http_server",
        "sglang.srt.managers",
        "sglang.srt.managers.io_struct",
        "sglang.srt.managers.tokenizer_manager",
        "sglang.srt.server_args",
    ]
    stubs = {name: ModuleType(name) for name in stub_names}
    for name, mod in stubs.items():
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(stubs[parent], child, mod)

    stubs["sglang.srt.entrypoints.http_server"].Engine = object
    stubs["sglang.srt.entrypoints.http_server"].ServerArgs = object
    stubs["sglang.srt.entrypoints.http_server"]._GlobalState = object
    stubs["sglang.srt.entrypoints.http_server"].app = SimpleNamespace()
    stubs["sglang.srt.entrypoints.http_server"].set_global_state = lambda state: None
    for attr in (
        "ContinueGenerationReqInput",
        "GenerateReqInput",
        "PauseGenerationReqInput",
        "ProfileReq",
        "ReleaseMemoryOccupationReqInput",
        "ResumeMemoryOccupationReqInput",
    ):
        setattr(stubs["sglang.srt.managers.io_struct"], attr, object)
    stubs["sglang.srt.managers.tokenizer_manager"].ServerStatus = SimpleNamespace(Up="Up")
    stubs["sglang.srt.server_args"].ServerArgs = object

    sglang_server_mod, sglang_pd_mod = _import_under_stubs(
        monkeypatch,
        stubs,
        (
            "verl.workers.rollout.sglang.async_sglang_server",
            "verl.workers.rollout.sglang.sglang_pd_replica",
        ),
    )
    return sglang_server_mod.SGLangHttpServer, sglang_pd_mod.SGLangPDReplica


def test_sglang_server_get_telemetry_snapshot_dp_aggregation_and_fallbacks(monkeypatch):
    SGLangHttpServer, _ = _import_sglang_classes(monkeypatch)

    class _FakeTokenizerManager:
        def __init__(self, loads):
            self._loads = loads

        async def get_loads(self):
            if isinstance(self._loads, BaseException):
                raise self._loads
            return self._loads

    def _make_sglang_server(*, node_rank: int = 0, tokenizer_manager=None):
        srv = object.__new__(SGLangHttpServer)
        srv.node_rank = node_rank
        if tokenizer_manager is not None:
            srv.tokenizer_manager = tokenizer_manager
        return srv

    async def _run():
        # Multi-DP LoadSnapshot aggregation: max token_usage, summed queues/running/tokens,
        # averaged prefix hit rate (preferring recent_cache_hit_rate with cache_hit_rate fallback).
        loads = [
            SimpleNamespace(
                token_usage=0.30,
                num_waiting_reqs=2,
                num_unreceived_reqs=1,
                num_running_reqs=5,
                num_waiting_uncached_tokens=1000,
                num_unreceived_uncached_tokens=200,
                recent_cache_hit_rate=0.80,
                cache_hit_rate=0.50,
            ),
            {
                "token_usage": 0.85,
                "num_waiting_reqs": 3,
                "num_unreceived_reqs": 0,
                "num_running_reqs": 7,
                "num_waiting_uncached_tokens": 500,
                "cache_hit_rate": 0.60,
            },
        ]
        srv = _make_sglang_server(tokenizer_manager=_FakeTokenizerManager(loads))
        raw = await srv.get_telemetry_snapshot()
        assert raw == {
            "kv_cache_usage": 0.85,
            "num_waiting_requests": 6,
            "num_running_requests": 12,
            "num_waiting_tokens": 1700,
            "prefix_cache_hit_rate": pytest.approx(0.70),
        }
        # Round-trips cleanly into EndpointTelemetry contract.
        snap = EndpointTelemetry.from_raw_snapshot(server_id="10.0.0.2:30000", role="unified", raw=raw)
        assert snap.kv_cache_usage == 0.85
        assert snap.num_waiting_requests == 6
        assert snap.num_running_requests == 12
        assert snap.num_waiting_tokens == 1700
        assert snap.prefix_cache_hit_rate == pytest.approx(0.70)

        # Headless, unlaunched, legacy tokenizer_manager (no get_loads), empty loads,
        # non-finite token_usage, and transient errors all degrade cleanly to None.
        assert (
            await _make_sglang_server(
                node_rank=1, tokenizer_manager=_FakeTokenizerManager(loads)
            ).get_telemetry_snapshot()
            is None
        )
        assert await _make_sglang_server(node_rank=0).get_telemetry_snapshot() is None
        assert await _make_sglang_server(tokenizer_manager=SimpleNamespace()).get_telemetry_snapshot() is None
        assert await _make_sglang_server(tokenizer_manager=_FakeTokenizerManager([])).get_telemetry_snapshot() is None
        assert (
            await _make_sglang_server(
                tokenizer_manager=_FakeTokenizerManager([SimpleNamespace(token_usage=float("nan"))])
            ).get_telemetry_snapshot()
            is None
        )
        assert (
            await _make_sglang_server(
                tokenizer_manager=_FakeTokenizerManager(RuntimeError("shm unavailable"))
            ).get_telemetry_snapshot()
            is None
        )

    asyncio.run(_run())


def test_sglang_pd_replica_get_endpoint_snapshots_per_role_and_partial_failure(monkeypatch):
    _, SGLangPDReplica = _import_sglang_classes(monkeypatch)

    async def _run():
        rep = object.__new__(SGLangPDReplica)
        rep._prefill_server_address = "10.0.0.2:30001"
        rep._prefill_servers = [
            _FakeServerActor(
                {
                    "kv_cache_usage": 0.15,
                    "num_waiting_requests": 4,
                    "num_running_requests": 2,
                    "num_waiting_tokens": 2048,
                    "prefix_cache_hit_rate": 0.45,
                }
            )
        ]
        rep._decode_server_addresses = ["10.0.0.2:30011", "10.0.0.2:30012", "10.0.0.2:30013"]
        rep._decode_servers = [
            _FakeServerActor({"kv_cache_usage": 0.78, "num_waiting_requests": 1, "num_running_requests": 16}),
            _FakeServerActor(None),
            _FakeServerActor(RuntimeError("transient sglang rpc error")),
        ]

        snaps = await rep.get_endpoint_snapshots()
        assert set(snaps.keys()) == {"10.0.0.2:30001", "10.0.0.2:30011"}

        prefill_snap = snaps["10.0.0.2:30001"]
        assert prefill_snap.role == "prefill"
        assert prefill_snap.kv_cache_usage == 0.15
        assert prefill_snap.num_waiting_requests == 4
        assert prefill_snap.num_waiting_tokens == 2048
        assert prefill_snap.prefix_cache_hit_rate == 0.45

        decode_snap = snaps["10.0.0.2:30011"]
        assert decode_snap.role == "decode"
        assert decode_snap.kv_cache_usage == 0.78
        assert decode_snap.num_running_requests == 16

        rep._prefill_server_address = None
        with pytest.raises(RuntimeError, match="PD prefill telemetry endpoints are not ready"):
            await rep.get_endpoint_snapshots()

    asyncio.run(_run())


def test_pd_replica_timestamps_each_endpoint_on_arrival(monkeypatch):
    _, vLLMPDReplica = _import_vllm_classes(monkeypatch)
    _, SGLangPDReplica = _import_sglang_classes(monkeypatch)

    class _DelayedServerActor:
        def __init__(self, payload: dict[str, float | int], delay_s: float):
            self._payload = payload
            self._delay_s = delay_s
            self.get_telemetry_snapshot = SimpleNamespace(remote=self._remote)

        async def _remote(self):
            if self._delay_s > 0:
                await asyncio.sleep(self._delay_s)
            return self._payload

    async def _assert_per_endpoint_timestamps(rep, prefill_addr: str, decode_addr: str):
        snaps = await rep.get_endpoint_snapshots()
        prefill_snap = snaps[prefill_addr]
        decode_snap = snaps[decode_addr]
        assert decode_snap.observed_at_monotonic - prefill_snap.observed_at_monotonic >= 0.02
        # At decode arrival time with a 15ms TTL, the earlier prefill result must already be stale.
        assert prefill_snap.is_stale(now_monotonic=decode_snap.observed_at_monotonic, ttl_s=0.015) is True
        assert decode_snap.is_stale(now_monotonic=decode_snap.observed_at_monotonic, ttl_s=0.015) is False

    async def _run():
        vllm_rep = object.__new__(vLLMPDReplica)
        vllm_rep._prefill_server_addresses = ["10.0.0.1:8001"]
        vllm_rep._prefill_servers = [
            _DelayedServerActor({"kv_cache_usage": 0.1, "num_waiting_requests": 0, "num_running_requests": 1}, 0.0)
        ]
        vllm_rep._decode_server_addresses = ["10.0.0.1:8002"]
        vllm_rep._decode_servers = [
            _DelayedServerActor({"kv_cache_usage": 0.5, "num_waiting_requests": 1, "num_running_requests": 2}, 0.035)
        ]
        await _assert_per_endpoint_timestamps(vllm_rep, "10.0.0.1:8001", "10.0.0.1:8002")

        sglang_rep = object.__new__(SGLangPDReplica)
        sglang_rep._prefill_server_address = "10.0.0.2:30001"
        sglang_rep._prefill_servers = [
            _DelayedServerActor({"kv_cache_usage": 0.2, "num_waiting_requests": 0, "num_running_requests": 1}, 0.0)
        ]
        sglang_rep._decode_server_addresses = ["10.0.0.2:30002"]
        sglang_rep._decode_servers = [
            _DelayedServerActor({"kv_cache_usage": 0.6, "num_waiting_requests": 2, "num_running_requests": 3}, 0.035)
        ]
        await _assert_per_endpoint_timestamps(sglang_rep, "10.0.0.2:30001", "10.0.0.2:30002")

    asyncio.run(_run())


def test_stubbed_import_helpers_clean_newly_imported_modules_on_teardown():
    target_names = (
        "verl.workers.rollout.vllm.vllm_async_server",
        "verl.workers.rollout.vllm.vllm_pd_replica",
        "verl.workers.rollout.sglang.async_sglang_server",
        "verl.workers.rollout.sglang.sglang_pd_replica",
    )
    saved = {name: sys.modules.pop(name) for name in target_names if name in sys.modules}
    try:
        with pytest.MonkeyPatch.context() as mp:
            _import_vllm_classes(mp, force_stubs=True)
            _import_sglang_classes(mp)
            for name in target_names:
                assert name in sys.modules
        for name in target_names:
            assert name not in sys.modules
    finally:
        sys.modules.update(saved)
