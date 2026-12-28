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


def _import_vllm_classes(monkeypatch):
    """Import vLLMHttpServer and vLLMPDReplica with real vllm if installed, else minimal stubs."""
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

    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "verl.workers.rollout.vllm.vllm_async_server", raising=False)
    monkeypatch.delitem(sys.modules, "verl.workers.rollout.vllm.vllm_pd_replica", raising=False)
    vllm_server_mod = importlib.import_module("verl.workers.rollout.vllm.vllm_async_server")
    vllm_pd_mod = importlib.import_module("verl.workers.rollout.vllm.vllm_pd_replica")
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
