# Copyright 2026 Individual Contributor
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
"""0-GPU CPU and local Ray tests for RFC #8380 §3.1 Level 0 request retry."""

from __future__ import annotations

import asyncio
import errno
import gc
import math
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cloudpickle
import pytest
import ray
from omegaconf import OmegaConf

from verl.experimental.teacher_loop.teacher_model import MultiTeacherModelManager
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.config.rollout import RequestRetryConfig, RolloutConfig, RolloutFaultToleranceConfig
from verl.workers.rollout import llm_server as llm_server_module
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient, LLMServerClient, LLMServerManager
from verl.workers.rollout.replica import TokenOutput
from verl.workers.rollout.request_retry import (
    MAX_RECENT_ERROR_CLASSES,
    RequestRetryPolicy,
    TransientFailureEscalation,
    TransientFailureTracker,
    callable_accepts_kwarg,
    classify_transient_error,
    is_transient_request_error,
    server_identity,
)
from verl.workers.rollout.router import GlobalRequestLoadBalancer, get_router_handle


@pytest.fixture(scope="module")
def ray_session():
    owns_ray = not ray.is_initialized()
    if owns_ray:
        ray.init(ignore_reinit_error=True)
    yield
    if owns_ray:
        ray.shutdown()


def _make_config(
    *,
    rollout_name: str = "vllm",
    full_determinism: bool = False,
    retry_cfg: Any = None,
) -> SimpleNamespace:
    retry = retry_cfg if retry_cfg is not None else RequestRetryConfig()
    return SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            rollout=SimpleNamespace(
                name=rollout_name,
                nnodes=1,
                full_determinism=full_determinism,
                disaggregation=SimpleNamespace(enabled=False),
                trace=SimpleNamespace(enable_otel=False),
                fault_tolerance=RolloutFaultToleranceConfig(request_retry=retry)
                if isinstance(retry, RequestRetryConfig)
                else SimpleNamespace(request_retry=retry),
            ),
            model=SimpleNamespace(),
        )
    )


def _poll_until(predicate, *, timeout_s: float = 5.0, interval_s: float = 0.02, desc: str = "condition") -> Any:
    deadline = time.monotonic() + timeout_s
    while True:
        value = predicate()
        if value:
            return value
        assert time.monotonic() < deadline, f"Timed out after {timeout_s}s waiting for {desc}"
        time.sleep(interval_s)


async def _async_poll_until(
    predicate,
    *,
    timeout_s: float = 5.0,
    interval_s: float = 0.01,
    desc: str = "condition",
) -> Any:
    deadline = time.monotonic() + timeout_s
    while True:
        value = predicate()
        if value:
            return value
        assert time.monotonic() < deadline, f"Timed out after {timeout_s}s waiting for {desc}"
        await asyncio.sleep(interval_s)


def _kill_actors(actors: list[Any]) -> None:
    for actor in reversed(actors):
        try:
            ray.kill(actor)
        except Exception:
            pass


def _run_with_watchdog(coro, *, timeout_s: float = 15.0) -> Any:
    """Run ``coro`` with a watchdog that raises AssertionError (never TimeoutError)."""

    async def _runner():
        task = asyncio.create_task(coro)
        done, _ = await asyncio.wait({task}, timeout=timeout_s)
        if task not in done:
            task.cancel()
            try:
                await task
            except BaseException:
                pass
            raise AssertionError(f"Test watchdog expired after {timeout_s}s")
        return task.result()

    return asyncio.run(_runner())


class _FakeRemoteFn:
    def __init__(self, fn):
        self._fn = fn

    def remote(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


class _FakeServer:
    def __init__(self, name: str, handler):
        self.name = name
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self.generate = _FakeRemoteFn(self._generate)

    async def _generate(self, **kwargs):
        self.calls.append(dict(kwargs))
        return await self._handler(self.name, kwargs)


class _FakeManager:
    """In-process async load-balancer stub mirroring LLMServerManager's RPC surface."""

    def __init__(
        self,
        servers: dict[str, _FakeServer],
        *,
        full_determinism: bool = False,
        tracker: TransientFailureTracker | None = None,
    ):
        self.lb = GlobalRequestLoadBalancer(servers=servers, full_determinism=full_determinism)
        self.tracker = tracker
        self.reports: list[tuple[str, str, str | None]] = []
        self.report_identities: list[str | None] = []
        self.acquire_calls: list[tuple[str, frozenset[str]]] = []
        self.events: list[tuple[str, str]] = []
        self.require_acquire_fields = _FakeRemoteFn(self._require_acquire_fields)
        self.require_release_fields = _FakeRemoteFn(self._require_release_fields)
        self.supports_exclude_addresses = _FakeRemoteFn(self._supports_exclude_addresses)
        self.acquire_server = _FakeRemoteFn(self._acquire_server)
        self.release_server = _FakeRemoteFn(self._release_server)
        self.report_transient_failure = _FakeRemoteFn(self._report_transient_failure)

    async def _require_acquire_fields(self) -> list[str]:
        return []

    async def _require_release_fields(self) -> list[str]:
        return []

    async def _supports_exclude_addresses(self) -> bool:
        return self.lb.supports_exclude_addresses()

    async def _acquire_server(
        self,
        request_id: str,
        exclude_addresses: frozenset[str] = frozenset(),
        **extra,
    ):
        excluded = frozenset(exclude_addresses) if exclude_addresses else frozenset()
        self.acquire_calls.append((request_id, excluded))
        sid, handle = self.lb.acquire_server(request_id, exclude_addresses=excluded)
        self.events.append(("acquire", sid))
        return sid, handle

    def _release_server(self, server_id: str, request_id: str | None = None):
        self.events.append(("release", server_id))
        self.lb.release_server(server_id, request_id=request_id)

    def _report_transient_failure(
        self,
        server_id: str,
        error_class: str,
        request_id: str | None = None,
        server_identity: str | None = None,
    ):
        self.reports.append((server_id, error_class, request_id))
        self.report_identities.append(server_identity)
        if self.tracker is not None:
            return self.tracker.record_failure(server_id, error_class)
        return None


def _ok_output(server_id: str, step: int = 7) -> TokenOutput:
    return TokenOutput(
        token_ids=[1, 2],
        log_probs=[-0.1, -0.2],
        stop_reason="completed",
        extra_fields={"global_steps": step, "server": server_id},
    )


def _make_stub_manager_cls() -> type[LLMServerManager]:
    class _StubReplica:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _TestManager(LLMServerManager):
        rollout_replica_class = _StubReplica

    return _TestManager


# ── Scenario 1: Disabled-by-default regression ────────────────────────────────


def test_disabled_by_default_propagates_immediately_without_reports():
    cfg = _make_config()
    assert cfg.actor_rollout_ref.rollout.fault_tolerance.request_retry.enabled is False

    async def fail_once(name, kwargs):
        raise ConnectionResetError("connection reset")

    srv_a = _FakeServer("addr-a", fail_once)
    srv_b = _FakeServer("addr-b", lambda n, k: asyncio.sleep(0))
    manager = _FakeManager({"addr-a": srv_a, "addr-b": srv_b})
    manager.lb._request_id_to_server["req-off"] = "addr-a"

    client = LLMServerClient(config=cfg, load_balancer_handle=manager)
    with pytest.raises(ConnectionResetError, match="connection reset"):
        _run_with_watchdog(client.generate("req-off", prompt_ids=[10], sampling_params={}))

    assert len(srv_a.calls) == 1
    assert len(srv_b.calls) == 0
    assert manager.reports == []
    assert manager.lb.get_total_inflight() == 0
    assert manager.acquire_calls == [("req-off", frozenset())]


def test_struct_dictconfig_without_fault_tolerance_is_disabled():
    rollout_cfg = OmegaConf.create({"name": "vllm"})
    OmegaConf.set_struct(rollout_cfg, True)
    cfg = OmegaConf.create({"actor_rollout_ref": {"rollout": rollout_cfg, "model": {}}})
    client = LLMServerClient(config=cfg, load_balancer_handle=None)
    assert client._request_retry_policy() is None


# ── Scenario 2: Transient error retry bypasses sticky session ─────────────────


def test_transient_error_bypasses_sticky_session_and_reroutes_to_healthy_replica():
    retry_cfg = RequestRetryConfig(enabled=True, max_retries=2, initial_backoff_s=0.0, max_backoff_s=0.0)
    cfg = _make_config(rollout_name="vllm", retry_cfg=retry_cfg)

    async def handler_a(name, kwargs):
        raise ConnectionResetError("link blip")

    async def handler_b(name, kwargs):
        return _ok_output(name, step=4)

    srv_a = _FakeServer("addr-a", handler_a)
    srv_b = _FakeServer("addr-b", handler_b)
    manager = _FakeManager({"addr-a": srv_a, "addr-b": srv_b})
    manager.lb._request_id_to_server["req-sticky"] = "addr-a"
    manager.lb._request_id_to_server["req-other"] = "addr-a"

    client = LLMServerClient(config=cfg, load_balancer_handle=manager)
    out = _run_with_watchdog(
        client.generate(
            "req-sticky",
            prompt_ids=[1, 2, 3],
            sampling_params={"temperature": 0.7},
            priority=5,
            mm_processor_output=None,
        )
    )

    assert out.extra_fields["server"] == "addr-b"
    assert out.extra_fields["min_global_steps"] == 4
    assert out.extra_fields["max_global_steps"] == 4
    assert len(srv_a.calls) == 1
    assert len(srv_b.calls) == 1
    assert srv_a.calls[0]["priority"] == 5
    assert srv_b.calls[0]["priority"] == 5
    assert manager.acquire_calls == [
        ("req-sticky", frozenset()),
        ("req-sticky", frozenset({"addr-a"})),
    ]
    assert manager.reports == [("addr-a", "ConnectionResetError", "req-sticky")]
    assert manager.report_identities == [server_identity(srv_a)]
    assert manager.lb.get_total_inflight() == 0
    assert manager.lb._request_id_to_server["req-sticky"] == "addr-b"
    assert manager.lb._request_id_to_server["req-other"] == "addr-a"


def test_exclude_addresses_with_full_determinism_three_servers():
    servers = {"addr-a": "ha", "addr-b": "hb", "addr-c": "hc"}
    lb = GlobalRequestLoadBalancer(servers=servers, full_determinism=True)
    visited = []
    expected = []
    excluded: set[str] = set()
    for _ in range(3):
        eligible_ids = [sid for sid in servers if sid not in excluded]
        expected.append(eligible_ids[hash("det-req") % len(eligible_ids)])
        sid, _ = lb.acquire_server("det-req", exclude_addresses=frozenset(excluded))
        lb.release_server(sid, "det-req")
        visited.append(sid)
        excluded.add(sid)
    assert visited == expected
    assert len(set(visited)) == 3
    all_ids = list(servers)
    expected_fallback = all_ids[hash("det-req") % len(all_ids)]
    fallback_id, _ = lb.acquire_server("det-req", exclude_addresses=frozenset(excluded))
    lb.release_server(fallback_id, "det-req")
    assert fallback_id == expected_fallback
    assert lb.get_total_inflight() == 0


# ── Scenario 3: Error classification & fail-fast vetoes ───────────────────────


class _HttpErr(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class _ResponseHttpErr(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.response = SimpleNamespace(status_code=status_code)


class _StatusHttpErr(Exception):
    def __init__(self, status: int):
        super().__init__(f"HTTP {status}")
        self.status = status


class _TransportWithHttpStatus(ConnectionError):
    """Real builtin ConnectionError subclass carrying an HTTP status code."""

    def __init__(self, status: int):
        super().__init__(f"HTTP {status}")
        self.status = status


class _RaisingStatusConnError(ConnectionError):
    @property
    def status(self):
        raise ZeroDivisionError("descriptor boom")


def _make_named_exc(
    name: str,
    base: type[BaseException] = Exception,
    cause: BaseException | None = None,
    py_cause: BaseException | None = None,
):
    exc_cls = type(name, (base,), {})
    exc = exc_cls(name)
    if cause is not None:
        exc.cause = cause
    if py_cause is not None:
        exc.__cause__ = py_cause
    return exc


def _make_wait_for_timeout() -> TimeoutError:
    exc = TimeoutError("timed out")
    exc.__cause__ = asyncio.CancelledError()
    return exc


def _make_deep_cancelled_timeout() -> TimeoutError:
    inner = RuntimeError("intermediate")
    inner.__cause__ = asyncio.CancelledError()
    outer = TimeoutError("timed out")
    outer.__cause__ = inner
    return outer


def _make_context_wrapped_actor_error() -> ConnectionResetError:
    try:
        try:
            raise _make_named_exc("RayActorError")
        except Exception:
            raise ConnectionResetError("reset during actor error")  # noqa: B904
    except ConnectionResetError as exc:
        return exc


def _make_http_503_caused_by_400() -> _StatusHttpErr:
    outer = _StatusHttpErr(503)
    outer.__cause__ = _StatusHttpErr(400)
    return outer


def _make_conflicting_single_node(
    *,
    status: int | None = None,
    status_code: int | None = None,
    response_status_code: int | None = None,
) -> ConnectionResetError:
    exc = ConnectionResetError("conflicting http metadata")
    if status is not None:
        exc.status = status
    if status_code is not None:
        exc.status_code = status_code
    if response_status_code is not None:
        exc.response = SimpleNamespace(status_code=response_status_code)
    return exc


@pytest.mark.parametrize(
    ("exc", "expected_label"),
    [
        (TimeoutError("timed out"), "TimeoutError"),
        (_make_wait_for_timeout(), "TimeoutError"),
        (ray.exceptions.RayTaskError("gen", "tb", _make_wait_for_timeout()), "TimeoutError"),
        (ConnectionResetError("reset"), "ConnectionResetError"),
        (BrokenPipeError("pipe"), "BrokenPipeError"),
        (OSError(errno.EHOSTUNREACH, "no route"), "OSError"),
        (_make_named_exc("RpcError"), "RpcError"),
        (ray.exceptions.RpcError("unavail", rpc_code=14), "RpcError"),
        (ray.exceptions.RpcError("deadline", rpc_code=4), "RpcError"),
        (ray.exceptions.RpcError("resource", rpc_code=8), "RpcError"),
        (ray.exceptions.RpcError("aborted", rpc_code=10), "RpcError"),
        (ray.exceptions.RpcError("unknown", rpc_code=2), "RpcError"),
        (ray.exceptions.ActorUnavailableError("busy", None), "ActorUnavailableError"),
        (_HttpErr(408), "HTTP408"),
        (_HttpErr(429), "HTTP429"),
        (_StatusHttpErr(500), "HTTP500"),
        (_ResponseHttpErr(502), "HTTP502"),
        (_HttpErr(503), "HTTP503"),
        (_HttpErr(504), "HTTP504"),
        (_TransportWithHttpStatus(503), "HTTP503"),
        (_RaisingStatusConnError("reset despite bad descriptor"), "_RaisingStatusConnError"),
        (
            ray.exceptions.RayTaskError("gen", "tb", ConnectionResetError("reset")),
            "ConnectionResetError",
        ),
    ],
)
def test_transient_error_classification_positive(exc, expected_label):
    assert is_transient_request_error(exc) is True
    assert classify_transient_error(exc) == expected_label


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("bad prompt"),
        TypeError("wrong arg"),
        KeyError("missing"),
        _HttpErr(400),
        _StatusHttpErr(401),
        _ResponseHttpErr(403),
        _HttpErr(404),
        _HttpErr(422),
        _TransportWithHttpStatus(400),
        _make_http_503_caused_by_400(),
        _make_conflicting_single_node(status=503, response_status_code=400),
        _make_conflicting_single_node(status=400, response_status_code=503),
        _make_conflicting_single_node(status=503, status_code=400),
        _make_named_exc("VLLMValidationError"),
        _make_named_exc("EngineDeadError"),
        _make_named_exc("ActorDiedError"),
        _make_named_exc("RayActorError"),
        _make_named_exc("WorkerCrashedError"),
        _make_named_exc("RayActorError", cause=ConnectionResetError("reset")),
        _make_named_exc("CustomActorSub", base=ray.exceptions.RayActorError, py_cause=ConnectionResetError("reset")),
        ray.exceptions.RayTaskError("gen", "tb", _make_named_exc("RayActorError")),
        _make_named_exc("RayTaskError", cause=_make_named_exc("RayActorError"), py_cause=ConnectionResetError("reset")),
        _make_context_wrapped_actor_error(),
        ray.exceptions.RpcError("invalid", rpc_code=3),
        ray.exceptions.RpcError("perm", rpc_code=7),
        ray.exceptions.RpcError("cancelled", rpc_code=1),
        ray.exceptions.RpcError("not_found", rpc_code=5),
        ray.exceptions.RpcError("unauth", rpc_code=16),
        ray.exceptions.RpcError("failed_precond", rpc_code=9),
        ray.exceptions.RpcError("unimpl", rpc_code=12),
        ray.exceptions.RpcError("invalid_name", rpc_code="INVALID_ARGUMENT"),
        ray.exceptions.AuthenticationError("bad token"),
        _make_named_exc("SubAuthError", base=ray.exceptions.AuthenticationError),
        ray.exceptions.RayTaskError("gen", "tb", ray.exceptions.AuthenticationError("bad token")),
        _make_named_exc("RuntimeError", py_cause=ray.exceptions.AuthenticationError("bad token")),
        _make_deep_cancelled_timeout(),
        ray.exceptions.RayTaskError("gen", "tb", ValueError("invalid max_tokens")),
        ray.exceptions.RayTaskError("gen", "tb", asyncio.CancelledError()),
        asyncio.CancelledError(),
        RuntimeError("unknown failure"),
    ],
)
def test_transient_error_classification_negative(exc):
    assert is_transient_request_error(exc) is False


def test_r4_01_authentication_error_classify_and_real_ray_fail_fast(ray_session):
    """Ray AuthenticationError (subclass of ConnectionError) must never retry or escalate."""

    class _SubAuthError(ray.exceptions.AuthenticationError):
        pass

    direct_auth = ray.exceptions.AuthenticationError("bad token")
    sub_auth = _SubAuthError("sub bad token")
    wrapped_ray = ray.exceptions.RayTaskError("gen", "tb", direct_auth)
    wrapped_rt = RuntimeError("auth wrapper")
    wrapped_rt.__cause__ = direct_auth
    for exc in (direct_auth, sub_auth, wrapped_ray, wrapped_rt):
        assert is_transient_request_error(exc) is False
    assert classify_transient_error(direct_auth) == "AuthenticationError"
    assert classify_transient_error(wrapped_ray) == "AuthenticationError"

    @ray.remote(num_cpus=0)
    class _AuthFailServer:
        def __init__(self):
            self.ids: list[str] = []

        async def generate(self, request_id, **kwargs):
            self.ids.append(request_id)
            raise ray.exceptions.AuthenticationError("synthetic auth failure")

        def get_ids(self):
            return list(self.ids)

    @ray.remote(num_cpus=0)
    class _HealthyControlServer:
        def __init__(self):
            self.calls = 0

        async def generate(self, **kwargs):
            self.calls += 1
            return TokenOutput(token_ids=[1], stop_reason="completed", extra_fields={"global_steps": 1})

        def get_calls(self):
            return self.calls

    actors: list[Any] = []
    try:
        retry_cfg = RequestRetryConfig(
            enabled=True,
            max_retries=1,
            initial_backoff_s=0.0,
            max_backoff_s=0.0,
            escalation_threshold=2,
            escalation_cooldown_s=60.0,
        )
        cfg = _make_config(full_determinism=True, retry_cfg=retry_cfg)
        srv_a = _AuthFailServer.remote()
        actors.append(srv_a)
        srv_b = _HealthyControlServer.remote()
        actors.append(srv_b)
        manager = _make_stub_manager_cls().create(config=cfg)
        actors.append(manager)
        client = LLMServerManager.build_client(manager, cfg)

        ray.get(manager.add_servers.remote({"addr-a": srv_a}), timeout=10.0)
        sid, _ = ray.get(manager.acquire_server.remote("auth-req"), timeout=5.0)
        assert sid == "addr-a"
        ray.get(manager.release_server.remote(sid, "auth-req"), timeout=5.0)
        ray.get(manager.add_servers.remote({"addr-b": srv_b}), timeout=10.0)

        with pytest.raises(ray.exceptions.RayTaskError, match="synthetic auth failure"):
            _run_with_watchdog(client.generate("auth-req", prompt_ids=[1], sampling_params={}))

        assert ray.get(srv_a.get_ids.remote(), timeout=5.0) == ["auth-req"]
        assert ray.get(srv_b.get_calls.remote(), timeout=5.0) == 0
        _poll_until(lambda: ray.get(manager.get_total_inflight.remote(), timeout=5.0) == 0, desc="auth release")
        status = ray.get(manager.get_transient_failure_status.remote(), timeout=5.0)
        assert status["replicas"] == {}
        assert status["total_escalations"] == {}
    finally:
        _kill_actors(actors)


@pytest.mark.parametrize(
    "bad_errno",
    [
        [],
        {},
        True,
    ],
)
def test_r4_06_malformed_errno_metadata_does_not_mask_original_exception(bad_errno):
    """Non-int / unhashable / bool OSError.errno values must be treated as absent."""
    err = OSError(bad_errno, "injected malformed errno")
    assert is_transient_request_error(err) is False
    assert classify_transient_error(err) == type(err).__name__
    if bad_errno is True:
        # Also test a literal bool attribute bypassing OSError.__new__ integer coercion.
        literal_bool_err = OSError("bool errno attr")
        literal_bool_err.errno = True
        assert is_transient_request_error(literal_bool_err) is False
        assert classify_transient_error(literal_bool_err) == "OSError"

    srv = _FakeServer("addr-a", lambda n, k: asyncio.sleep(0))

    async def _raise_malformed(name, kwargs):
        raise OSError(bad_errno, "injected malformed errno")

    srv._handler = _raise_malformed
    manager = _FakeManager({"addr-a": srv})
    cfg = _make_config(
        retry_cfg=RequestRetryConfig(enabled=True, max_retries=2, initial_backoff_s=0.0, max_backoff_s=0.0)
    )
    client = LLMServerClient(config=cfg, load_balancer_handle=manager)
    with pytest.raises(OSError, match="injected malformed errno"):
        _run_with_watchdog(client.generate("malformed-errno", prompt_ids=[1], sampling_params={}))
    assert len(srv.calls) == 1
    assert manager.reports == []
    assert manager.lb.get_total_inflight() == 0


def test_r5_03_unhashable_int_errno_and_metadata_preserve_original_error():
    """Unhashable int subtypes must be treated as absent without raising TypeError."""

    class _UnhashableInt(int):
        __hash__ = None

    # Set .errno directly after construction because CPython OSError.__new__ hashes ctor errno.
    orig_err = OSError("custom numeric errno")
    orig_err.errno = _UnhashableInt(errno.ECONNRESET)
    assert is_transient_request_error(orig_err) is False
    assert classify_transient_error(orig_err) == "OSError"

    http_err = RuntimeError("unhashable status")
    http_err.status = _UnhashableInt(503)
    assert is_transient_request_error(http_err) is False

    rpc_err = RuntimeError("unhashable rpc_code")
    rpc_err.rpc_code = _UnhashableInt(14)
    assert is_transient_request_error(rpc_err) is False

    srv = _FakeServer("addr-a", lambda n, k: asyncio.sleep(0))

    async def _raise_unhashable(name, kwargs):
        raise orig_err

    srv._handler = _raise_unhashable
    manager = _FakeManager({"addr-a": srv})
    cfg = _make_config(
        retry_cfg=RequestRetryConfig(enabled=True, max_retries=2, initial_backoff_s=0.0, max_backoff_s=0.0)
    )
    client = LLMServerClient(config=cfg, load_balancer_handle=manager)
    with pytest.raises(OSError) as exc_info:
        _run_with_watchdog(client.generate("unhashable-errno", prompt_ids=[1], sampling_params={}))
    assert exc_info.value is orig_err
    assert len(srv.calls) == 1
    assert manager.reports == []
    assert manager.lb.get_total_inflight() == 0

    # Positive control: ordinary ECONNRESET stays transient and retries cleanly.
    normal_err = OSError(errno.ECONNRESET, "reset")
    assert is_transient_request_error(normal_err) is True
    calls = 0

    async def _reset_once(name, kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise normal_err
        return _ok_output(name)

    srv_ok = _FakeServer("addr-a", _reset_once)
    mgr_ok = _FakeManager({"addr-a": srv_ok})
    client_ok = LLMServerClient(config=cfg, load_balancer_handle=mgr_ok)
    out = _run_with_watchdog(client_ok.generate("normal-errno", prompt_ids=[1], sampling_params={}))
    assert out.token_ids == [1, 2]
    assert len(srv_ok.calls) == 2
    assert len(mgr_ok.reports) == 1
    assert mgr_ok.lb.get_total_inflight() == 0


def test_r6_03_unhashable_http_and_rpc_metadata_treated_as_absent():
    """Unhashable int HTTP/RPC metadata must be skipped as absent, never vetoing transport errors."""

    class _UnhashableInt(int):
        __hash__ = None

    def _decorate_status(exc):
        exc.status = _UnhashableInt(503)
        return exc

    def _decorate_status_code(exc):
        exc.status_code = _UnhashableInt(503)
        return exc

    def _decorate_response_status_code(exc):
        exc.response = SimpleNamespace(status_code=_UnhashableInt(503))
        return exc

    def _decorate_rpc_int(exc):
        exc.rpc_code = _UnhashableInt(14)
        return exc

    def _decorate_rpc_tuple(exc):
        exc.rpc_code = (_UnhashableInt(14), "UNAVAILABLE")
        return exc

    def _decorate_rpc_enum_int(exc):
        exc.rpc_code = SimpleNamespace(value=_UnhashableInt(14))
        return exc

    def _decorate_rpc_enum_tuple(exc):
        exc.rpc_code = SimpleNamespace(value=(_UnhashableInt(14), "UNAVAILABLE"))
        return exc

    bare = ConnectionResetError("reset")
    assert is_transient_request_error(bare) is True
    assert classify_transient_error(bare) == "ConnectionResetError"

    cfg = _make_config(
        retry_cfg=RequestRetryConfig(enabled=True, max_retries=1, initial_backoff_s=0.0, max_backoff_s=0.0)
    )
    decorators = [
        _decorate_status,
        _decorate_status_code,
        _decorate_response_status_code,
        _decorate_rpc_int,
        _decorate_rpc_tuple,
        _decorate_rpc_enum_int,
        _decorate_rpc_enum_tuple,
    ]
    for decorate in decorators:
        err = decorate(ConnectionResetError("reset"))
        assert is_transient_request_error(err) is True
        assert classify_transient_error(err) == "ConnectionResetError"

        calls = 0

        async def _fail_once(name, kwargs, _err=err):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise _err
            return _ok_output(name)

        srv = _FakeServer("addr-a", _fail_once)
        mgr = _FakeManager({"addr-a": srv})
        client = LLMServerClient(config=cfg, load_balancer_handle=mgr)
        out = _run_with_watchdog(client.generate("r6-03", prompt_ids=[1], sampling_params={}))
        assert out.token_ids == [1, 2]
        assert len(srv.calls) == 2
        assert mgr.reports == [("addr-a", "ConnectionResetError", "r6-03")]
        assert mgr.lb.get_total_inflight() == 0

    plain = RuntimeError("plain")
    plain.status = _UnhashableInt(503)
    assert is_transient_request_error(plain) is False
    assert classify_transient_error(plain) == "RuntimeError"

    # Valid permanent vetoes and valid transient HTTP/gRPC controls stay intact.
    veto_http = ConnectionResetError("bad request")
    veto_http.status = 400
    assert is_transient_request_error(veto_http) is False
    assert classify_transient_error(veto_http) == "HTTP400"

    veto_rpc = ConnectionResetError("unauthenticated")
    veto_rpc.rpc_code = 16
    assert is_transient_request_error(veto_rpc) is False

    ok_http = RuntimeError("service unavailable")
    ok_http.status = 503
    assert is_transient_request_error(ok_http) is True
    assert classify_transient_error(ok_http) == "HTTP503"

    ok_rpc_int = RuntimeError("unavailable")
    ok_rpc_int.rpc_code = 14
    assert is_transient_request_error(ok_rpc_int) is True

    ok_rpc_tuple = RuntimeError("unavailable tuple")
    ok_rpc_tuple.rpc_code = (14, "UNAVAILABLE")
    assert is_transient_request_error(ok_rpc_tuple) is True


@pytest.mark.parametrize(
    "exc",
    [
        _make_conflicting_single_node(status=503, response_status_code=400),
        _make_conflicting_single_node(status=400, response_status_code=503),
        _make_conflicting_single_node(status=503, status_code=400),
    ],
)
def test_r2_12_conflicting_http_status_on_single_node_vetoed_as_http400(exc):
    assert is_transient_request_error(exc) is False
    assert classify_transient_error(exc) == "HTTP400"


def test_non_retryable_error_fails_immediately_without_retry_or_report():
    retry_cfg = RequestRetryConfig(enabled=True, max_retries=3, initial_backoff_s=0.0, max_backoff_s=0.0)
    cfg = _make_config(retry_cfg=retry_cfg)

    async def fail_bad_request(name, kwargs):
        raise ValueError("bad sampling params")

    srv_a = _FakeServer("addr-a", fail_bad_request)
    srv_b = _FakeServer("addr-b", lambda n, k: asyncio.sleep(0))
    manager = _FakeManager({"addr-a": srv_a, "addr-b": srv_b})
    manager.lb._request_id_to_server["req-bad"] = "addr-a"

    client = LLMServerClient(config=cfg, load_balancer_handle=manager)
    with pytest.raises(ValueError, match="bad sampling params"):
        _run_with_watchdog(client.generate("req-bad", prompt_ids=[1], sampling_params={}))

    assert len(srv_a.calls) == 1
    assert len(srv_b.calls) == 0
    assert manager.reports == []
    assert manager.lb.get_total_inflight() == 0


# ── Scenario 4: Bounded exhaustion, saturating backoff, release order ─────────


def test_retry_exhaustion_releases_before_backoff_and_respects_cap(monkeypatch):
    retry_cfg = RequestRetryConfig(
        enabled=True,
        max_retries=3,
        initial_backoff_s=0.1,
        max_backoff_s=0.25,
        backoff_multiplier=2.0,
    )
    cfg = _make_config(retry_cfg=retry_cfg)

    async def always_fail(name, kwargs):
        raise ConnectionResetError("down")

    srv_a = _FakeServer("addr-a", always_fail)
    manager = _FakeManager({"addr-a": srv_a})
    sleeps: list[tuple[float, int]] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(delay: float):
        sleeps.append((delay, manager.lb.get_total_inflight()))
        await real_sleep(0)

    monkeypatch.setattr(llm_server_module.asyncio, "sleep", fake_sleep)

    client = LLMServerClient(config=cfg, load_balancer_handle=manager)
    with pytest.raises(ConnectionResetError, match="down"):
        _run_with_watchdog(client.generate("req-exhaust", prompt_ids=[1], sampling_params={}))

    assert len(srv_a.calls) == 4
    assert len(manager.reports) == 4
    assert sleeps == [(0.1, 0), (0.2, 0), (0.25, 0)]
    assert manager.lb.get_total_inflight() == 0


def test_saturating_exponential_backoff_never_overflows():
    p_huge = RequestRetryPolicy(max_retries=3, initial_backoff_s=0.5, max_backoff_s=5.0, backoff_multiplier=1e308)
    assert p_huge.backoff_for_retry(1) == 0.5
    assert p_huge.backoff_for_retry(3) == 5.0

    p_big_idx = RequestRetryPolicy(max_retries=3, initial_backoff_s=0.5, max_backoff_s=5.0, backoff_multiplier=2.0)
    assert p_big_idx.backoff_for_retry(2000) == 5.0

    p_tiny = RequestRetryPolicy(max_retries=3, initial_backoff_s=1e-320, max_backoff_s=5.0, backoff_multiplier=2.0)
    val = p_tiny.backoff_for_retry(1050)
    assert math.isfinite(val) and 0.0 < val <= 5.0

    p_zero = RequestRetryPolicy(max_retries=3, initial_backoff_s=0.0, max_backoff_s=5.0, backoff_multiplier=2.0)
    assert p_zero.backoff_for_retry(10) == 0.0

    p_one = RequestRetryPolicy(max_retries=3, initial_backoff_s=0.25, max_backoff_s=5.0, backoff_multiplier=1.0)
    assert p_one.backoff_for_retry(500) == 0.25


# ── Scenario 5: Fallback when all replicas are excluded ───────────────────────


def test_single_replica_pool_falls_back_and_recovers_within_cap():
    retry_cfg = RequestRetryConfig(enabled=True, max_retries=2, initial_backoff_s=0.0, max_backoff_s=0.0)
    cfg = _make_config(retry_cfg=retry_cfg)
    attempts = 0

    async def flaky(name, kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionResetError("transient")
        return _ok_output(name, step=9)

    srv_a = _FakeServer("addr-a", flaky)
    manager = _FakeManager({"addr-a": srv_a})

    client = LLMServerClient(config=cfg, load_balancer_handle=manager)
    out = _run_with_watchdog(client.generate("req-single", prompt_ids=[1], sampling_params={}))

    assert out.extra_fields["server"] == "addr-a"
    assert attempts == 2
    assert manager.acquire_calls == [
        ("req-single", frozenset()),
        ("req-single", frozenset({"addr-a"})),
    ]
    assert manager.reports == [("addr-a", "ConnectionResetError", "req-single")]
    assert manager.lb.get_total_inflight() == 0


def test_all_degraded_two_replica_pool_falls_back_and_caps_retries():
    retry_cfg = RequestRetryConfig(enabled=True, max_retries=2, initial_backoff_s=0.0, max_backoff_s=0.0)
    cfg = _make_config(retry_cfg=retry_cfg)

    async def always_fail(name, kwargs):
        raise TimeoutError(f"{name} timed out")

    srv_a = _FakeServer("addr-a", always_fail)
    srv_b = _FakeServer("addr-b", always_fail)
    manager = _FakeManager({"addr-a": srv_a, "addr-b": srv_b})
    manager.lb._request_id_to_server["req-all-bad"] = "addr-a"

    client = LLMServerClient(config=cfg, load_balancer_handle=manager)
    with pytest.raises(TimeoutError):
        _run_with_watchdog(client.generate("req-all-bad", prompt_ids=[1], sampling_params={}))

    assert manager.acquire_calls[0] == ("req-all-bad", frozenset())
    assert manager.acquire_calls[1] == ("req-all-bad", frozenset({"addr-a"}))
    assert manager.acquire_calls[2] == ("req-all-bad", frozenset({"addr-a", "addr-b"}))
    assert len(srv_a.calls) + len(srv_b.calls) == 3
    assert len(manager.reports) == 3
    assert manager.lb.get_total_inflight() == 0


# ── Scenario 6: Tracker window, cooldown, bounds, R3-10, R3-11, R3-12 ─────────


def test_tracker_sliding_window_expiry_cooldown_reset_and_callback_isolation():
    now = [100.0]
    escalations: list[TransientFailureEscalation] = []

    def bad_callback(esc: TransientFailureEscalation) -> None:
        escalations.append(esc)
        raise RuntimeError("hook boom")

    tracker = TransientFailureTracker(
        window_s=10.0,
        escalation_threshold=3,
        escalation_cooldown_s=20.0,
        clock=lambda: now[0],
        on_escalation=bad_callback,
    )
    try:
        assert tracker.record_failure("addr-a", "TimeoutError") is None
        now[0] = 104.0
        assert tracker.record_failure("addr-a", "ConnectionResetError") is None

        now[0] = 110.0
        assert tracker.record_failure("addr-a", "HTTP503") is None
        assert tracker.get_failure_count("addr-a") == 2

        now[0] = 111.0
        esc1 = tracker.record_failure("addr-a", "TimeoutError")
        assert esc1 is not None
        assert esc1.server_id == "addr-a"
        assert esc1.failure_count == 3
        assert esc1.last_error_class == "TimeoutError"
        assert esc1.recent_error_classes == ("ConnectionResetError", "HTTP503", "TimeoutError")
        assert len(escalations) == 1

        now[0] = 115.0
        assert tracker.record_failure("addr-a", "TimeoutError") is None
        assert len(escalations) == 1

        now[0] = 132.0
        assert tracker.record_failure("addr-a", "HTTP502") is None
        assert tracker.record_failure("addr-a", "HTTP502") is None
        esc2 = tracker.record_failure("addr-a", "HTTP502")
        assert esc2 is not None
        assert len(escalations) == 2

        assert tracker.get_failure_count("addr-b") == 0
        assert tracker.get_status()["total_escalations"] == {"addr-a": 2}

        tracker.reset("addr-a")
        assert tracker.get_failure_count("addr-a") == 0
        assert tracker.get_status()["total_escalations"] == {"addr-a": 2}
    finally:
        tracker.close()


def test_tracker_bounds_recent_error_classes_and_1000_id_churn():
    now = [0.0]
    tracker = TransientFailureTracker(
        window_s=60.0,
        escalation_threshold=1,
        escalation_cooldown_s=0.0,
        clock=lambda: now[0],
        max_tracked_history=50,
    )
    emitted = 0
    last_esc = None
    for idx in range(MAX_RECENT_ERROR_CLASSES + 10):
        last_esc = tracker.record_failure("hot", f"Err{idx}")
        if last_esc is not None:
            emitted += 1
    assert last_esc is not None
    assert len(last_esc.recent_error_classes) == MAX_RECENT_ERROR_CLASSES
    assert last_esc.recent_error_classes[-1] == f"Err{MAX_RECENT_ERROR_CLASSES + 9}"

    for i in range(1000):
        now[0] = float(i)
        esc = tracker.record_failure(f"ephemeral-{i}", "TimeoutError")
        if esc is not None:
            emitted += 1
    now[0] = 2000.0
    status = tracker.get_status()
    assert status["replicas"] == {}
    assert len(tracker._events) == 0
    assert len(tracker._last_escalated_at) == 0
    assert len(tracker._retired_escalations) <= 50
    assert len(status["total_escalations"]) <= 50
    assert status["archived_escalations"] >= 950
    assert status["archived_escalations"] + sum(status["total_escalations"].values()) == emitted

    assert tracker.record_failure("ephemeral-0", "TimeoutError") is not None
    emitted += 1
    status2 = tracker.get_status()
    assert status2["archived_escalations"] + sum(status2["total_escalations"].values()) == emitted


def test_r2_10_active_replicas_preserve_live_cooldowns_above_history_cap():
    now = [0.0]
    tracker = TransientFailureTracker(
        window_s=60.0,
        escalation_threshold=1,
        escalation_cooldown_s=100.0,
        clock=lambda: now[0],
        max_tracked_history=256,
    )
    for i in range(1000):
        assert tracker.record_failure(f"active-{i}", "TimeoutError") is not None
    status = tracker.get_status()
    assert status["archived_escalations"] == 0
    assert len(tracker._last_escalated_at) == 1000
    assert len(tracker._events) == 1000
    assert sum(status["total_escalations"].values()) == 1000

    assert tracker.record_failure("active-0", "TimeoutError") is None
    assert tracker.record_failure("active-500", "TimeoutError") is None

    now[0] = 101.0
    expired_status = tracker.get_status()
    assert expired_status["replicas"] == {}
    assert len(tracker._last_escalated_at) == 0
    assert len(expired_status["total_escalations"]) == 256
    assert expired_status["archived_escalations"] == 744

    assert tracker.record_failure("active-0", "TimeoutError") is not None
    final_status = tracker.get_status()
    assert final_status["archived_escalations"] + sum(final_status["total_escalations"].values()) == 1001


def test_r3_12_reset_churn_bounds_retired_totals_and_conserves_counts():
    now = [0.0]
    tracker = TransientFailureTracker(
        window_s=60.0,
        escalation_threshold=1,
        escalation_cooldown_s=100.0,
        clock=lambda: now[0],
        max_tracked_history=256,
    )
    for i in range(1000):
        sid = str(i)
        assert tracker.record_failure(sid, "TimeoutError") is not None
        tracker.reset(sid)
    now[0] = 1000.0
    status = tracker.get_status()
    assert status["replicas"] == {}
    assert len(status["total_escalations"]) == 256
    assert status["archived_escalations"] == 744
    assert status["archived_escalations"] + sum(status["total_escalations"].values()) == 1000


def test_tracker_async_callback_backpressure_caps_pending_and_drops():
    gate = asyncio.Event()
    started = asyncio.Event()
    entered = 0

    async def slow_cb(esc: TransientFailureEscalation) -> None:
        nonlocal entered
        entered += 1
        started.set()
        await gate.wait()

    async def run():
        tracker = TransientFailureTracker(
            window_s=60.0,
            escalation_threshold=1,
            escalation_cooldown_s=0.0,
            on_escalation=slow_cb,
            max_pending_callbacks=2,
            callback_timeout_s=5.0,
        )
        try:
            for _ in range(10):
                tracker.record_failure("addr-a", "TimeoutError")
            await asyncio.wait_for(started.wait(), timeout=2.0)
            mid = tracker.get_status()
            assert mid["pending_callbacks"] == 2
            assert mid["dropped_escalations"] == 8
            gate.set()
            await _async_poll_until(
                lambda: tracker.get_status()["pending_callbacks"] == 0,
                timeout_s=2.0,
                desc="async callbacks drain",
            )
            assert entered == 2
        finally:
            tracker.close()

    _run_with_watchdog(run())


def test_r2_08_sync_callback_timeout_holds_capacity_until_exit():
    entered_first = threading.Event()
    release_gate = threading.Event()
    lock = threading.Lock()
    live_hooks = 0
    max_live_hooks = 0

    def gated_sync_cb(esc: TransientFailureEscalation) -> None:
        nonlocal live_hooks, max_live_hooks
        with lock:
            live_hooks += 1
            max_live_hooks = max(max_live_hooks, live_hooks)
        entered_first.set()
        try:
            release_gate.wait(timeout=5.0)
        finally:
            with lock:
                live_hooks -= 1

    async def run():
        tracker = TransientFailureTracker(
            window_s=60.0,
            escalation_threshold=1,
            escalation_cooldown_s=0.0,
            on_escalation=gated_sync_cb,
            max_pending_callbacks=1,
            callback_timeout_s=0.03,
        )
        try:
            for wave in range(5):
                tracker.record_failure("addr-a", f"Timeout{wave}")
                if wave == 0:
                    assert await asyncio.to_thread(entered_first.wait, 2.0)
                await asyncio.sleep(0.05)
            mid = tracker.get_status()
            with lock:
                assert live_hooks == 1
                assert max_live_hooks == 1
            assert mid["pending_callbacks"] == 1
            assert mid["dropped_escalations"] == 4
            release_gate.set()
            await _async_poll_until(
                lambda: tracker.get_status()["pending_callbacks"] == 0,
                timeout_s=3.0,
                desc="timed-out sync callback drain",
            )
            with lock:
                assert live_hooks == 0
        finally:
            release_gate.set()
            tracker.close()

    _run_with_watchdog(run())


def test_r3_10_pre_start_cancellation_returns_reserved_callback_slot():
    seen: list[str] = []
    tracker = TransientFailureTracker(
        window_s=60.0,
        escalation_threshold=1,
        escalation_cooldown_s=0.0,
        on_escalation=lambda esc: seen.append(esc.server_id),
        max_pending_callbacks=1,
    )
    try:

        async def finish():
            asyncio.get_running_loop().call_soon(tracker.record_failure, "a", "T")

        asyncio.run(finish())
        st = tracker.get_status()
        assert st["pending_callbacks"] == 0
        assert st["dropped_escalations"] == 0
        assert seen == []

        tracker.record_failure("b", "T")
        st2 = tracker.get_status()
        assert st2["dropped_escalations"] == 0
        assert seen == ["b"]
    finally:
        tracker.close()


def test_r3_11_close_prevents_queued_executor_creation_and_closes_late_coroutines():
    called: list[str] = []
    tracker_close = TransientFailureTracker(
        window_s=60.0,
        escalation_threshold=1,
        escalation_cooldown_s=0.0,
        on_escalation=lambda esc: called.append(esc.server_id),
        max_pending_callbacks=1,
    )

    async def close_before_yield():
        tracker_close.record_failure("a", "T")
        tracker_close.close()
        await asyncio.sleep(0.02)

    _run_with_watchdog(close_before_yield())
    assert tracker_close._executor is None
    assert tracker_close.get_status()["pending_callbacks"] == 0
    assert called == []

    # Sync wrapper returning an async coroutine that resolves after asyncio.run() exits.
    entered = threading.Event()
    gate = threading.Event()
    coro_ran = False

    async def async_hook(esc: TransientFailureEscalation) -> None:
        nonlocal coro_ran
        coro_ran = True

    def sync_wrapper(esc: TransientFailureEscalation):
        entered.set()
        gate.wait(timeout=5.0)
        return async_hook(esc)

    tracker_late = TransientFailureTracker(
        window_s=60.0,
        escalation_threshold=1,
        escalation_cooldown_s=0.0,
        on_escalation=sync_wrapper,
        max_pending_callbacks=1,
        callback_timeout_s=0.03,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)

        async def fire_and_exit():
            tracker_late.record_failure("late", "T")
            assert await asyncio.to_thread(entered.wait, 2.0)

        asyncio.run(fire_and_exit())
        gate.set()
        _poll_until(
            lambda: tracker_late.get_status()["pending_callbacks"] == 0,
            timeout_s=3.0,
            desc="late sync wrapper drain",
        )
        tracker_late.close()
        gc.collect()
    unawaited = [w for w in caught if "was never awaited" in str(w.message)]
    assert unawaited == []
    assert coro_ran is False


@pytest.mark.parametrize("wait_past_timeout", [False, True])
def test_r4_03_already_finished_worker_coroutine_emits_no_warning(wait_past_timeout):
    """Single-owner cleanup must close unclaimed worker coroutines even if future is already done."""
    started = threading.Event()
    gate = threading.Event()
    coro_ran = False

    async def late_hook(esc: TransientFailureEscalation) -> None:
        nonlocal coro_ran
        coro_ran = True

    def sync_wrapper(esc: TransientFailureEscalation):
        started.set()
        gate.wait(timeout=5.0)
        return late_hook(esc)

    tracker = TransientFailureTracker(
        window_s=60.0,
        escalation_threshold=1,
        escalation_cooldown_s=0.0,
        on_escalation=sync_wrapper,
        max_pending_callbacks=1,
        callback_timeout_s=0.03,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)

        async def finish():
            tracker.record_failure("x", "T")
            await asyncio.sleep(0)
            assert started.wait(2.0)
            if wait_past_timeout:
                await asyncio.sleep(0.06)
            gate.set()
            # Synchronous FIFO barrier on the single worker thread (exact audit probe):
            # guarantees cf_fut is already done while asyncio.run shutdown cancels
            # _deliver_escalation before the loop can claim the returned coroutine.
            assert tracker._executor is not None
            tracker._executor.submit(lambda: None).result(timeout=2.0)

        asyncio.run(finish())
        tracker.close()
        gc.collect()

    assert tracker.get_status()["pending_callbacks"] == 0
    unawaited = [w for w in caught if "was never awaited" in str(w.message)]
    assert unawaited == []
    assert coro_ran is False


def test_r5_02_inner_rejected_await_callback_closes_wrapper_and_releases_slot():
    """Rejected create_task(_await_callback(...)) must close the wrapper coroutine and free the slot."""
    completed: list[str] = []

    class _CustomAwaitable:
        def __init__(self, server_id: str) -> None:
            self._server_id = server_id

        def __await__(self):
            async def _run():
                completed.append(self._server_id)

            return _run().__await__()

    tracker = TransientFailureTracker(
        window_s=60.0,
        escalation_threshold=1,
        escalation_cooldown_s=0.0,
        on_escalation=lambda esc: _CustomAwaitable(esc.server_id),
        max_pending_callbacks=1,
        callback_timeout_s=1.0,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)

        async def run():
            loop = asyncio.get_running_loop()
            orig_factory = loop.get_task_factory()

            def _reject_inner(loop_arg, coro, **kwargs):
                if getattr(coro, "__name__", None) == "_await_callback":
                    raise RuntimeError("reject inner")
                return asyncio.Task(coro, loop=loop_arg, **kwargs)

            loop.set_task_factory(_reject_inner)
            try:
                tracker.record_failure("a", "T")
                await _async_poll_until(
                    lambda: tracker.get_status()["pending_callbacks"] == 0 and len(tracker._pending_tasks) == 0,
                    timeout_s=2.0,
                    desc="inner rejected slot drain",
                )
            finally:
                loop.set_task_factory(orig_factory)

            assert tracker.get_status()["dropped_escalations"] == 0
            assert completed == []
            tracker.record_failure("b", "T")
            await _async_poll_until(
                lambda: completed == ["b"] and tracker.get_status()["pending_callbacks"] == 0,
                timeout_s=2.0,
                desc="subsequent escalation runs",
            )

        _run_with_watchdog(run())
        tracker.close()
        gc.collect()

    assert tracker.get_status()["pending_callbacks"] == 0
    assert tracker.get_status()["dropped_escalations"] == 0
    unawaited = [w for w in caught if "was never awaited" in str(w.message)]
    assert unawaited == []


@pytest.mark.parametrize("reject_exc_cls", [RuntimeError, asyncio.CancelledError])
def test_r5_02_outer_rejected_deliver_escalation_isolates_error_and_propagates_cancel(reject_exc_cls):
    """Rejected create_task(_deliver_escalation(...)) closes the coro, frees slot, and respects BaseException."""
    seen: list[str] = []
    tracker = TransientFailureTracker(
        window_s=60.0,
        escalation_threshold=1,
        escalation_cooldown_s=0.0,
        on_escalation=lambda esc: seen.append(esc.server_id),
        max_pending_callbacks=1,
        callback_timeout_s=1.0,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)

        async def run():
            loop = asyncio.get_running_loop()
            orig_factory = loop.get_task_factory()

            def _reject_outer(loop_arg, coro, **kwargs):
                if getattr(coro, "__name__", None) == "_deliver_escalation":
                    raise reject_exc_cls("reject outer")
                return asyncio.Task(coro, loop=loop_arg, **kwargs)

            loop.set_task_factory(_reject_outer)
            try:
                if issubclass(reject_exc_cls, Exception):
                    tracker.record_failure("a", "T")
                else:
                    with pytest.raises(reject_exc_cls, match="reject outer"):
                        tracker.record_failure("a", "T")
            finally:
                loop.set_task_factory(orig_factory)

            st = tracker.get_status()
            assert st["pending_callbacks"] == 0
            assert len(tracker._pending_tasks) == 0
            assert st["dropped_escalations"] == 0
            assert seen == []

            tracker.record_failure("b", "T")
            await _async_poll_until(
                lambda: seen == ["b"] and tracker.get_status()["pending_callbacks"] == 0,
                timeout_s=2.0,
                desc="outer follow-up callback",
            )

        _run_with_watchdog(run())
        tracker.close()
        gc.collect()

    assert tracker.get_status()["dropped_escalations"] == 0
    unawaited = [w for w in caught if "was never awaited" in str(w.message)]
    assert unawaited == []


# ── Scenario 7: Serialization (R3-01), lifecycle (R3-06), subclasses (R3-09) ──


@pytest.mark.parametrize("client_cls", [LLMServerClient, FullyAsyncLLMServerClient])
def test_r3_01_ray_serialization_preserves_enabled_policy_and_teacher_opt_out(ray_session, client_cls):
    @ray.remote(num_cpus=0)
    class _ResetOnceServer:
        def __init__(self):
            self.ids: list[str] = []

        async def generate(self, request_id, **kwargs):
            self.ids.append(request_id)
            if len(self.ids) == 1:
                raise ConnectionResetError("first reset")
            return TokenOutput(token_ids=[7], stop_reason="completed", extra_fields={"global_steps": 1})

        def get_ids(self):
            return list(self.ids)

    @ray.remote(num_cpus=0)
    class _WorkerCaller:
        async def call_generate(self, client: LLMServerClient, req_id: str):
            has_policy = client._request_retry_policy() is not None
            try:
                out = await client.generate(req_id, prompt_ids=[1, 2], sampling_params={})
                return has_policy, out.token_ids, None
            except Exception as exc:
                return has_policy, None, type(exc).__name__

    actors: list[Any] = []
    try:
        retry_cfg = RequestRetryConfig(enabled=True, max_retries=2, initial_backoff_s=0.0, max_backoff_s=0.0)
        cfg = _make_config(full_determinism=True, retry_cfg=retry_cfg)
        srv = _ResetOnceServer.remote()
        actors.append(srv)
        manager = _make_stub_manager_cls().create(config=cfg)
        actors.append(manager)
        worker = _WorkerCaller.remote()
        actors.append(worker)
        ray.get(manager.add_servers.remote({"addr-a": srv}), timeout=10.0)

        student = LLMServerManager.build_client(manager, cfg, client_cls=client_cls)
        assert student._request_retry_policy() is not None
        assert cloudpickle.loads(cloudpickle.dumps(student))._request_retry_policy() is not None
        assert ray.get(ray.put(student), timeout=10.0)._request_retry_policy() is not None

        has_policy, tokens, err = ray.get(worker.call_generate.remote(student, "ser-req"), timeout=10.0)
        assert (has_policy, tokens, err) == (True, [7], None)
        assert ray.get(srv.get_ids.remote(), timeout=5.0) == ["ser-req", "ser-req__retry1"]
        _poll_until(
            lambda: (
                ray.get(manager.get_total_inflight.remote(), timeout=5.0) == 0
                and ray.get(manager.get_transient_failure_status.remote(), timeout=5.0)["replicas"].get("addr-a", 0)
                == 1
            ),
            desc="worker retry report and drain",
        )

        # Explicit teacher opt-out (request_retry_config=None) stays disabled across Ray serialization.
        srv_teacher = _ResetOnceServer.remote()
        actors.append(srv_teacher)
        mgr_teacher = _make_stub_manager_cls().create(config=cfg)
        actors.append(mgr_teacher)
        ray.get(mgr_teacher.add_servers.remote({"addr-t": srv_teacher}), timeout=10.0)
        teacher_opt_out = LLMServerManager.build_client(
            mgr_teacher,
            cfg,
            client_cls=client_cls,
            request_retry_config=None,
        )
        assert teacher_opt_out._request_retry_policy() is None
        assert cloudpickle.loads(cloudpickle.dumps(teacher_opt_out))._request_retry_policy() is None
        assert ray.get(ray.put(teacher_opt_out), timeout=10.0)._request_retry_policy() is None

        t_policy, t_tokens, t_err = ray.get(worker.call_generate.remote(teacher_opt_out, "t-req"), timeout=10.0)
        assert (t_policy, t_tokens, t_err) == (False, None, "RayTaskError(ConnectionResetError)")
        assert ray.get(srv_teacher.get_ids.remote(), timeout=5.0) == ["t-req"]
        _poll_until(
            lambda: ray.get(mgr_teacher.get_total_inflight.remote(), timeout=5.0) == 0,
            desc="teacher opt-out drain",
        )
        assert ray.get(mgr_teacher.get_transient_failure_status.remote(), timeout=5.0)["replicas"] == {}
    finally:
        _kill_actors(actors)


def test_r3_06_idempotent_add_preserves_inflight_and_identity_fences_stale_reports(ray_session):
    """Same-handle add_servers preserves live inflight & tracker state; stale identity rejected."""

    @ray.remote(num_cpus=0)
    class _DummyServer:
        pass

    actors: list[Any] = []
    try:
        retry_cfg = RequestRetryConfig(enabled=True, escalation_threshold=3, escalation_cooldown_s=60.0)
        cfg = _make_config(retry_cfg=retry_cfg)
        srv_old = _DummyServer.remote()
        actors.append(srv_old)
        srv_new = _DummyServer.remote()
        actors.append(srv_new)
        manager = _make_stub_manager_cls().create(config=cfg)
        actors.append(manager)

        ray.get(manager.add_servers.remote({"addr-x": srv_old}), timeout=10.0)
        old_id = server_identity(srv_old)
        sid, _ = ray.get(manager.acquire_server.remote("live-req"), timeout=5.0)
        assert sid == "addr-x"
        assert (
            ray.get(manager.report_transient_failure.remote("addr-x", "TimeoutError", "r1", old_id), timeout=5.0)
            is None
        )

        # Idempotent same-handle re-add MUST preserve inflight=1 and active failure count=1.
        ray.get(manager.add_servers.remote({"addr-x": srv_old}), timeout=10.0)
        assert ray.get(manager.get_total_inflight.remote(), timeout=5.0) == 1
        assert ray.get(manager.get_transient_failure_status.remote(), timeout=5.0)["replicas"] == {"addr-x": 1}

        # Replace with a new actor at addr-x; stale report with old_id must be rejected.
        ray.get(manager.remove_servers.remote(["addr-x"]), timeout=10.0)
        ray.get(manager.add_servers.remote({"addr-x": srv_new}), timeout=10.0)
        assert (
            ray.get(manager.report_transient_failure.remote("addr-x", "TimeoutError", "late", old_id), timeout=5.0)
            is None
        )
        st = ray.get(manager.get_transient_failure_status.remote(), timeout=5.0)
        assert st["replicas"] == {}
        assert st["ignored_stale_reports"] == 1
    finally:
        _kill_actors(actors)


def test_r3_06_disable_enable_pool_preserves_failure_window():
    """disable_pool -> enable_pool keeps the same replica's active failure window intact."""

    class _StubReplica:
        async def abort_all_requests(self, reject_request: bool = False):
            return None

        async def drain_requests(self):
            return None

        async def sleep_engines(self):
            return None

    async def run():
        cfg = _make_config(retry_cfg=RequestRetryConfig(enabled=True, escalation_threshold=2, escalation_cooldown_s=60))
        manager = _make_stub_manager_cls()(config=cfg)
        try:
            await manager._init_global_load_balancer()
            srv = SimpleNamespace(name="pool-srv")
            manager.global_load_balancer.add_servers({"addr-p": srv})
            manager._server_handles_map()["addr-p"] = srv
            manager._pools["hybrid"] = llm_server_module.RolloutPool(
                name="hybrid",
                replicas=[_StubReplica()],
                rollout_config=cfg.actor_rollout_ref.rollout,
                server_addresses=["addr-p"],
                server_handles=[srv],
            )
            assert await manager.report_transient_failure("addr-p", "TimeoutError", "r1", server_identity(srv)) is None
            await manager.disable_pool("hybrid")
            assert manager.global_load_balancer.get_all_servers() == []
            await manager.enable_pool("hybrid")
            esc = await manager.report_transient_failure("addr-p", "TimeoutError", "r2", server_identity(srv))
            assert esc is not None and esc.failure_count == 2
        finally:
            if manager._transient_failure_tracker is not None:
                manager._transient_failure_tracker.close()

    _run_with_watchdog(run())


def test_r4_02_pool_restore_retires_previous_actor_window(ray_session):
    """Restoring A after replacing x with B must retire B's failure window without mixing errors."""

    @ray.remote(num_cpus=0)
    class _DummyActor:
        pass

    actors: list[Any] = []
    try:
        srv_a = _DummyActor.remote()
        actors.append(srv_a)
        srv_b = _DummyActor.remote()
        actors.append(srv_b)
        id_a = server_identity(srv_a)
        id_b = server_identity(srv_b)
        assert id_a != id_b

        cfg = _make_config(retry_cfg=RequestRetryConfig(enabled=True, escalation_threshold=2, escalation_cooldown_s=60))
        manager = _make_stub_manager_cls()(config=cfg)
        try:
            asyncio.run(manager._init_global_load_balancer())
            manager._register_servers_in_balancer({"x": srv_a})
            manager._pools["hybrid"] = llm_server_module.RolloutPool(
                name="hybrid",
                replicas=[],
                rollout_config=cfg.actor_rollout_ref.rollout,
                server_addresses=["x"],
                server_handles=[srv_a],
            )

            # (a) Replace x: A -> B, record 1 failure on B, then disable+enable restoring A.
            asyncio.run(manager.add_servers({"x": srv_b}))
            assert asyncio.run(manager.report_transient_failure("x", "Berr", "rb1", id_b)) is None
            assert asyncio.run(manager.get_transient_failure_status())["replicas"] == {"x": 1}

            asyncio.run(manager.disable_pool("hybrid"))
            assert asyncio.run(manager.get_all_servers()) == []
            asyncio.run(manager.enable_pool("hybrid"))
            sid, handle = asyncio.run(manager.acquire_server("check-a"))
            assert sid == "x" and server_identity(handle) == id_a
            asyncio.run(manager.release_server(sid, "check-a"))

            # A's first error must NOT combine with B's prior error window.
            esc_a1 = asyncio.run(manager.report_transient_failure("x", "Aerr", "ra1", id_a))
            assert esc_a1 is None
            assert asyncio.run(manager.get_transient_failure_status())["replicas"] == {"x": 1}
            esc_a2 = asyncio.run(manager.report_transient_failure("x", "Aerr2", "ra2", id_a))
            assert esc_a2 is not None
            assert esc_a2.failure_count == 2
            assert esc_a2.recent_error_classes == ("Aerr", "Aerr2")

            # (b) Failed balancer add during enable_pool leaves handles, identities, and tracker intact.
            asyncio.run(manager.disable_pool("hybrid"))
            orig_add = manager.global_load_balancer.add_servers

            def _boom_add(servers):
                raise RuntimeError("balancer add failed")

            manager.global_load_balancer.add_servers = _boom_add
            with pytest.raises(RuntimeError, match="balancer add failed"):
                asyncio.run(manager.enable_pool("hybrid"))
            manager.global_load_balancer.add_servers = orig_add
            assert manager._tracker_identities_map()["x"] == id_a
            assert manager._transient_failure_tracker.get_failure_count("x") == 2

            # Restoring the same identity A keeps its failure window intact.
            asyncio.run(manager.enable_pool("hybrid"))
            assert manager._transient_failure_tracker.get_failure_count("x") == 2
        finally:
            if manager._transient_failure_tracker is not None:
                manager._transient_failure_tracker.close()
    finally:
        _kill_actors(actors)


def test_r5_01_add_then_raise_rollback_and_live_client_recovery(ray_session):
    """Post-registration add_servers failure unwinds missing keys so A never inherits B's history."""

    @ray.remote(num_cpus=0)
    class _DummyActor:
        pass

    @ray.remote(num_cpus=0)
    class _ResetOnceActor:
        def __init__(self):
            self.ids: list[str] = []

        async def generate(self, request_id, **kwargs):
            self.ids.append(request_id)
            if len(self.ids) == 1:
                raise ConnectionResetError("first reset")
            return TokenOutput(token_ids=[2], stop_reason="completed", extra_fields={"global_steps": 1})

        def get_ids(self):
            return list(self.ids)

    class _R5PoolManager(LLMServerManager):
        rollout_replica_class = SimpleNamespace

        def setup_pool(self, name: str, addresses: list[str], handles: list[Any]) -> None:
            self._register_servers_in_balancer(dict(zip(addresses, handles, strict=True)))
            self._pools[name] = llm_server_module.RolloutPool(
                name=name,
                replicas=[],
                rollout_config=self.rollout_config,
                server_addresses=list(addresses),
                server_handles=list(handles),
            )
            self._recorded_escalations: list[tuple[str, int, tuple[str, ...]]] = []
            self.set_transient_escalation_callback(
                lambda esc: self._recorded_escalations.append(
                    (esc.server_id, esc.failure_count, esc.recent_error_classes)
                )
            )

        def install_add_then_raise_once(self) -> None:
            orig_add = self.global_load_balancer.add_servers

            def _add_then_raise(servers):
                orig_add(servers)
                self.global_load_balancer.add_servers = orig_add
                raise RuntimeError("post-registration")

            self.global_load_balancer.add_servers = _add_then_raise

        def get_escalations(self) -> list[tuple[str, int, tuple[str, ...]]]:
            return list(self._recorded_escalations)

    actors: list[Any] = []
    try:
        retry_cfg = RequestRetryConfig(
            enabled=True,
            max_retries=1,
            initial_backoff_s=0.0,
            max_backoff_s=0.0,
            escalation_threshold=2,
            escalation_cooldown_s=60.0,
        )
        cfg = _make_config(retry_cfg=retry_cfg)

        # (a) Manual report path.
        srv_a = _DummyActor.remote()
        srv_b = _DummyActor.remote()
        actors.extend([srv_a, srv_b])
        id_a = server_identity(srv_a)
        id_b = server_identity(srv_b)
        manager = _make_stub_manager_cls()(config=cfg)
        try:
            asyncio.run(manager._init_global_load_balancer())
            manager._register_servers_in_balancer({"x": srv_a})
            manager._pools["hybrid"] = llm_server_module.RolloutPool(
                name="hybrid",
                replicas=[],
                rollout_config=cfg.actor_rollout_ref.rollout,
                server_addresses=["x"],
                server_handles=[srv_a],
            )
            asyncio.run(manager.add_servers({"x": srv_b}))
            assert asyncio.run(manager.report_transient_failure("x", "Berr", "rb1", id_b)) is None
            asyncio.run(manager.disable_pool("hybrid"))

            orig_add = manager.global_load_balancer.add_servers

            def _add_then_raise(servers):
                orig_add(servers)
                raise RuntimeError("post-registration")

            manager.global_load_balancer.add_servers = _add_then_raise
            with pytest.raises(RuntimeError, match="post-registration"):
                asyncio.run(manager.enable_pool("hybrid"))
            manager.global_load_balancer.add_servers = orig_add
            assert asyncio.run(manager.get_all_servers()) == []

            asyncio.run(manager.enable_pool("hybrid"))
            sid, handle = asyncio.run(manager.acquire_server("check-a"))
            assert sid == "x" and server_identity(handle) == id_a
            asyncio.run(manager.release_server(sid, "check-a"))

            assert asyncio.run(manager.report_transient_failure("x", "Aerr", "ra1", id_a)) is None
            st = asyncio.run(manager.get_transient_failure_status())
            assert st["replicas"] == {"x": 1}
            assert st["total_escalations"] == {}
            assert st["ignored_stale_reports"] == 0

            esc_a2 = asyncio.run(manager.report_transient_failure("x", "Aerr2", "ra2", id_a))
            assert esc_a2 is not None
            assert esc_a2.failure_count == 2
            assert esc_a2.recent_error_classes == ("Aerr", "Aerr2")
        finally:
            if manager._transient_failure_tracker is not None:
                manager._transient_failure_tracker.close()

        # (b) Live Ray actor manager + live LLMServerClient reset-once retry path.
        live_a = _ResetOnceActor.remote()
        live_b = _DummyActor.remote()
        live_mgr = _R5PoolManager.create(config=cfg)
        actors.extend([live_a, live_b, live_mgr])
        live_id_a = server_identity(live_a)
        live_id_b = server_identity(live_b)

        ray.get(live_mgr.setup_pool.remote("hybrid", ["x"], [live_a]), timeout=10.0)
        ray.get(live_mgr.add_servers.remote({"x": live_b}), timeout=10.0)
        assert ray.get(live_mgr.report_transient_failure.remote("x", "Berr", "rb-live", live_id_b), timeout=5.0) is None
        ray.get(live_mgr.disable_pool.remote("hybrid"), timeout=10.0)
        ray.get(live_mgr.install_add_then_raise_once.remote(), timeout=5.0)
        with pytest.raises(ray.exceptions.RayTaskError, match="post-registration"):
            ray.get(live_mgr.enable_pool.remote("hybrid"), timeout=10.0)
        assert ray.get(live_mgr.get_all_servers.remote(), timeout=5.0) == []

        ray.get(live_mgr.enable_pool.remote("hybrid"), timeout=10.0)
        client = _R5PoolManager.build_client(live_mgr, cfg)
        out = _run_with_watchdog(client.generate("r5-live", prompt_ids=[1], sampling_params={}))
        assert out.token_ids == [2]
        assert len(ray.get(live_a.get_ids.remote(), timeout=5.0)) == 2
        _poll_until(
            lambda: (
                ray.get(live_mgr.get_total_inflight.remote(), timeout=5.0) == 0
                and ray.get(live_mgr.get_transient_failure_status.remote(), timeout=5.0)["replicas"] == {"x": 1}
            ),
            desc="r5 live client drain and report",
        )
        st_live = ray.get(live_mgr.get_transient_failure_status.remote(), timeout=5.0)
        assert st_live["total_escalations"] == {}
        assert st_live["ignored_stale_reports"] == 0
        assert ray.get(live_mgr.get_escalations.remote(), timeout=5.0) == []

        esc_live = ray.get(
            live_mgr.report_transient_failure.remote("x", "Aerr2", "ra2-live", live_id_a),
            timeout=5.0,
        )
        assert esc_live is not None
        assert esc_live.failure_count == 2
        assert esc_live.recent_error_classes == ("ConnectionResetError", "Aerr2")
    finally:
        _kill_actors(actors)


def test_r5_01_double_fault_fences_stale_reports_and_reconciles_on_retry(ray_session):
    """When both add_servers and rollback raise, A's reports are fenced until retry reconciles."""

    @ray.remote(num_cpus=0)
    class _DummyActor:
        pass

    actors: list[Any] = []
    try:
        srv_a = _DummyActor.remote()
        srv_b = _DummyActor.remote()
        actors.extend([srv_a, srv_b])
        id_a = server_identity(srv_a)
        id_b = server_identity(srv_b)

        cfg = _make_config(retry_cfg=RequestRetryConfig(enabled=True, escalation_threshold=2, escalation_cooldown_s=60))
        manager = _make_stub_manager_cls()(config=cfg)
        try:
            asyncio.run(manager._init_global_load_balancer())
            manager._register_servers_in_balancer({"x": srv_a})
            manager._pools["hybrid"] = llm_server_module.RolloutPool(
                name="hybrid",
                replicas=[],
                rollout_config=cfg.actor_rollout_ref.rollout,
                server_addresses=["x"],
                server_handles=[srv_a],
            )
            asyncio.run(manager.add_servers({"x": srv_b}))
            assert asyncio.run(manager.report_transient_failure("x", "Berr", "rb1", id_b)) is None
            asyncio.run(manager.disable_pool("hybrid"))

            orig_add = manager.global_load_balancer.add_servers
            orig_remove = manager.global_load_balancer.remove_servers

            def _add_then_raise(servers):
                orig_add(servers)
                raise RuntimeError("post-registration")

            def _rollback_boom(server_ids):
                raise RuntimeError("rollback-failed")

            manager.global_load_balancer.add_servers = _add_then_raise
            manager.global_load_balancer.remove_servers = _rollback_boom
            with pytest.raises(RuntimeError, match="post-registration"):
                asyncio.run(manager.enable_pool("hybrid"))

            # Double fault left A routed in lb._servers while tracker still belongs to B.
            assert server_identity(manager.global_load_balancer._servers["x"]) == id_a
            assert manager._tracker_identities_map()["x"] == id_b
            assert asyncio.run(manager.report_transient_failure("x", "Aerr", "ra0", id_a)) is None
            assert asyncio.run(manager.report_transient_failure("x", "Aerr", "ra0b", None)) is None
            st_fenced = asyncio.run(manager.get_transient_failure_status())
            assert st_fenced["ignored_stale_reports"] == 2
            assert st_fenced["total_escalations"] == {}
            assert st_fenced["replicas"] == {"x": 1}

            # Retry enable_pool with missing=={} must still reconcile x -> A and retire B's window.
            manager.global_load_balancer.add_servers = orig_add
            manager.global_load_balancer.remove_servers = orig_remove
            asyncio.run(manager.enable_pool("hybrid"))
            assert manager._tracker_identities_map()["x"] == id_a
            assert asyncio.run(manager.get_transient_failure_status())["replicas"] == {}

            assert asyncio.run(manager.report_transient_failure("x", "Aerr", "ra1", id_a)) is None
            st_a1 = asyncio.run(manager.get_transient_failure_status())
            assert st_a1["replicas"] == {"x": 1}
            assert st_a1["total_escalations"] == {}
            esc_a2 = asyncio.run(manager.report_transient_failure("x", "Aerr2", "ra2", id_a))
            assert esc_a2 is not None
            assert esc_a2.failure_count == 2
            assert esc_a2.recent_error_classes == ("Aerr", "Aerr2")
        finally:
            if manager._transient_failure_tracker is not None:
                manager._transient_failure_tracker.close()
    finally:
        _kill_actors(actors)


def test_r5_01_rollback_and_reconcile_preserve_unrelated_routed_server_and_live_lease(ray_session):
    """Rollback and reconcile must not disturb an already-routed unrelated server or its live lease."""

    @ray.remote(num_cpus=0)
    class _DummyActor:
        pass

    actors: list[Any] = []
    try:
        srv_a1 = _DummyActor.remote()
        srv_a2 = _DummyActor.remote()
        srv_z = _DummyActor.remote()
        actors.extend([srv_a1, srv_a2, srv_z])
        id_a1 = server_identity(srv_a1)
        id_z = server_identity(srv_z)

        cfg = _make_config(retry_cfg=RequestRetryConfig(enabled=True, escalation_threshold=3, escalation_cooldown_s=60))
        manager = _make_stub_manager_cls()(config=cfg)
        try:
            asyncio.run(manager._init_global_load_balancer())
            manager._pools["hybrid"] = llm_server_module.RolloutPool(
                name="hybrid",
                replicas=[],
                rollout_config=cfg.actor_rollout_ref.rollout,
                server_addresses=["x", "z"],
                server_handles=[srv_a1, srv_a2],
            )
            asyncio.run(manager.add_servers({"z": srv_z}))
            sid, handle = asyncio.run(manager.acquire_server("live-z"))
            assert sid == "z" and server_identity(handle) == id_z
            assert asyncio.run(manager.report_transient_failure("z", "Zerr", "rz1", id_z)) is None

            orig_add = manager.global_load_balancer.add_servers

            def _add_then_raise(servers):
                assert list(servers) == ["x"]
                orig_add(servers)
                raise RuntimeError("post-registration")

            manager.global_load_balancer.add_servers = _add_then_raise
            with pytest.raises(RuntimeError, match="post-registration"):
                asyncio.run(manager.enable_pool("hybrid"))

            assert asyncio.run(manager.get_all_servers()) == ["z"]
            assert server_identity(manager.global_load_balancer._servers["z"]) == id_z
            assert asyncio.run(manager.get_total_inflight()) == 1
            assert manager._transient_failure_tracker.get_failure_count("z") == 1

            manager.global_load_balancer.add_servers = orig_add
            asyncio.run(manager.enable_pool("hybrid"))
            assert set(asyncio.run(manager.get_all_servers())) == {"x", "z"}
            assert server_identity(manager.global_load_balancer._servers["x"]) == id_a1
            assert server_identity(manager.global_load_balancer._servers["z"]) == id_z
            assert manager._tracker_identities_map()["x"] == id_a1
            assert manager._tracker_identities_map()["z"] == id_z
            assert asyncio.run(manager.get_total_inflight()) == 1
            assert manager._transient_failure_tracker.get_failure_count("z") == 1
        finally:
            if manager._transient_failure_tracker is not None:
                manager._transient_failure_tracker.close()
    finally:
        _kill_actors(actors)


def _make_private_layout_lb_cls(layout: str):
    """Build a delegating load-balancer plugin with non-standard private ``_servers`` layout."""

    class _PrivateLayoutLB:
        def __init__(self, servers, max_cache_size=10000, full_determinism=False):
            self._delegate = GlobalRequestLoadBalancer(
                servers=servers,
                max_cache_size=max_cache_size,
                full_determinism=full_determinism,
            )
            self._layout = layout
            self.fail_add_once = False
            self.fail_remove_once = False
            self.remove_calls: list[list[str]] = []
            self._sync_private_view()

        def _sync_private_view(self) -> None:
            if self._layout == "actor_id_dict":
                self._servers = {server_identity(h): h for h in self._delegate._servers.values()}
            elif self._layout == "tuple_values_dict":
                self._servers = {sid: (h, {"meta": True}) for sid, h in self._delegate._servers.items()}

        def acquire_server(self, request_id: str, exclude_addresses: frozenset[str] = frozenset()):
            return self._delegate.acquire_server(request_id, exclude_addresses=exclude_addresses)

        def release_server(self, server_id: str, request_id: str | None = None) -> None:
            return self._delegate.release_server(server_id, request_id=request_id)

        def require_acquire_fields(self) -> list[str]:
            return self._delegate.require_acquire_fields()

        def require_release_fields(self) -> list[str]:
            return self._delegate.require_release_fields()

        def supports_exclude_addresses(self) -> bool:
            return self._delegate.supports_exclude_addresses()

        def add_servers(self, servers: dict[str, Any]) -> None:
            self._delegate.add_servers(servers)
            self._sync_private_view()
            if self.fail_add_once:
                self.fail_add_once = False
                raise RuntimeError("post-registration")

        def remove_servers(self, server_ids: list[str]) -> None:
            self.remove_calls.append(list(server_ids))
            if self.fail_remove_once:
                self.fail_remove_once = False
                raise RuntimeError("rollback-failed")
            self._delegate.remove_servers(server_ids)
            self._sync_private_view()

        def get_all_servers(self) -> list[str]:
            return self._delegate.get_all_servers()

        def get_status(self) -> dict:
            return self._delegate.get_status()

        def clear_sticky_cache(self) -> dict:
            return self._delegate.clear_sticky_cache()

        def get_total_inflight(self) -> int:
            return self._delegate.get_total_inflight()

    return _PrivateLayoutLB


def test_r6_01_mutating_plugin_add_servers_expansion_and_consumption(ray_session):
    """Plugins mutating add_servers/remove_servers inputs must not corrupt rollback or live leases."""

    @ray.remote(num_cpus=0)
    class _DummyActor:
        pass

    class _MutatingLB(GlobalRequestLoadBalancer):
        def __init__(self, servers, max_cache_size=10000, full_determinism=False):
            super().__init__(servers=servers, max_cache_size=max_cache_size, full_determinism=full_determinism)
            self.mode = "normal"
            self.remove_calls: list[list[str]] = []

        def add_servers(self, servers: dict[str, Any]) -> None:
            mode = self.mode
            self.mode = "normal"
            if mode == "expand_then_raise":
                for sid, handle in self._servers.items():
                    servers.setdefault(sid, handle)
                super().add_servers(servers)
                raise RuntimeError("after add")
            if mode == "consume_then_raise":
                while servers:
                    sid, handle = servers.popitem()
                    super().add_servers({sid: handle})
                raise RuntimeError("after consume")
            super().add_servers(servers)

        def remove_servers(self, server_ids: list[str]) -> None:
            self.remove_calls.append(list(server_ids))
            super().remove_servers(server_ids)
            if self.mode == "mutate_remove_list":
                self.mode = "normal"
                server_ids.clear()

    class _R6PoolManager(LLMServerManager):
        rollout_replica_class = SimpleNamespace

        def setup_pool(self, name: str, addresses: list[str], handles: list[Any]) -> None:
            self._register_servers_in_balancer(dict(zip(addresses, handles, strict=True)))
            self._pools[name] = llm_server_module.RolloutPool(
                name=name,
                replicas=[],
                rollout_config=self.rollout_config,
                server_addresses=list(addresses),
                server_handles=list(handles),
            )

        def set_lb_mode(self, mode: str) -> None:
            self.global_load_balancer.mode = mode

        def get_remove_calls(self) -> list[list[str]]:
            return list(self.global_load_balancer.remove_calls)

        def get_pool_addresses(self, name: str) -> list[str]:
            return list(self._pools[name].server_addresses)

    actors: list[Any] = []
    try:
        cfg = _make_config(retry_cfg=RequestRetryConfig(enabled=True, escalation_threshold=2, escalation_cooldown_s=60))
        srv_a = _DummyActor.remote()
        srv_z = _DummyActor.remote()
        mgr = _R6PoolManager.create(config=cfg, load_balancer_cls=_MutatingLB)
        actors.extend([srv_a, srv_z, mgr])
        id_a = server_identity(srv_a)
        id_z = server_identity(srv_z)

        ray.get(mgr.setup_pool.remote("hybrid", ["x"], [srv_a]), timeout=10.0)
        ray.get(mgr.disable_pool.remote("hybrid"), timeout=10.0)
        ray.get(mgr.add_servers.remote({"z": srv_z}), timeout=10.0)
        sid_z, handle_z = ray.get(mgr.acquire_server.remote("live-z"), timeout=5.0)
        assert sid_z == "z" and server_identity(handle_z) == id_z
        assert ray.get(mgr.report_transient_failure.remote("z", "Zerr", "rz1", id_z), timeout=5.0) is None

        # (a) Plugin expands the passed dict with live unrelated Z before raising.
        ray.get(mgr.set_lb_mode.remote("expand_then_raise"), timeout=5.0)
        with pytest.raises(ray.exceptions.RayTaskError, match="after add"):
            ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)
        assert ray.get(mgr.get_remove_calls.remote(), timeout=5.0)[-1] == ["x"]
        assert ray.get(mgr.get_all_servers.remote(), timeout=5.0) == ["z"]
        assert ray.get(mgr.get_total_inflight.remote(), timeout=5.0) == 1
        assert ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)["replicas"] == {"z": 1}

        ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)
        assert set(ray.get(mgr.get_all_servers.remote(), timeout=5.0)) == {"x", "z"}
        assert ray.get(mgr.get_total_inflight.remote(), timeout=5.0) == 1
        ray.get(mgr.release_server.remote("z", "live-z"), timeout=5.0)
        assert ray.get(mgr.get_total_inflight.remote(), timeout=5.0) == 0
        assert ray.get(mgr.report_transient_failure.remote("x", "Aerr", "ra1", id_a), timeout=5.0) is None
        st = ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)
        assert st["replicas"] == {"z": 1, "x": 1}
        assert st["ignored_stale_reports"] == 0

        # (b) Plugin consumes the passed dict via popitem() before raising.
        ray.get(mgr.disable_pool.remote("hybrid"), timeout=10.0)
        ray.get(mgr.set_lb_mode.remote("consume_then_raise"), timeout=5.0)
        with pytest.raises(ray.exceptions.RayTaskError, match="after consume"):
            ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)
        assert ray.get(mgr.get_remove_calls.remote(), timeout=5.0)[-1] == ["x"]
        assert ray.get(mgr.get_all_servers.remote(), timeout=5.0) == ["z"]

        ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)
        assert set(ray.get(mgr.get_all_servers.remote(), timeout=5.0)) == {"x", "z"}
        esc_a = ray.get(mgr.report_transient_failure.remote("x", "Aerr2", "ra2", id_a), timeout=5.0)
        assert esc_a is not None and esc_a.recent_error_classes == ("Aerr", "Aerr2")

        # (c) Plugin clears the list passed into remove_servers().
        ray.get(mgr.set_lb_mode.remote("mutate_remove_list"), timeout=5.0)
        ray.get(mgr.remove_servers.remote(["x"]), timeout=5.0)
        assert ray.get(mgr.get_all_servers.remote(), timeout=5.0) == ["z"]
        assert ray.get(mgr.get_pool_addresses.remote("hybrid"), timeout=5.0) == ["x"]
        assert ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)["replicas"] == {"z": 1}
    finally:
        _kill_actors(actors)


def test_r6_02_actor_id_private_dict_rollback_and_recovery(ray_session):
    """Rollback and recovery must rely on get_all_servers(), not private plugin _servers keys."""

    @ray.remote(num_cpus=0)
    class _DummyActor:
        pass

    class _PluginPoolManager(LLMServerManager):
        rollout_replica_class = SimpleNamespace

        def setup_pool(self, name: str, addresses: list[str], handles: list[Any]) -> None:
            self._register_servers_in_balancer(dict(zip(addresses, handles, strict=True)))
            self._pools[name] = llm_server_module.RolloutPool(
                name=name,
                replicas=[],
                rollout_config=self.rollout_config,
                server_addresses=list(addresses),
                server_handles=list(handles),
            )

        def arm_faults(self, *, fail_add: bool = False, fail_remove: bool = False) -> None:
            self.global_load_balancer.fail_add_once = fail_add
            self.global_load_balancer.fail_remove_once = fail_remove

        def get_remove_calls(self) -> list[list[str]]:
            return list(self.global_load_balancer.remove_calls)

    actors: list[Any] = []
    try:
        cfg = _make_config(retry_cfg=RequestRetryConfig(enabled=True, escalation_threshold=2, escalation_cooldown_s=60))
        srv_a = _DummyActor.remote()
        srv_b = _DummyActor.remote()
        mgr = _PluginPoolManager.create(config=cfg, load_balancer_cls=_make_private_layout_lb_cls("actor_id_dict"))
        actors.extend([srv_a, srv_b, mgr])
        id_a = server_identity(srv_a)
        id_b = server_identity(srv_b)

        ray.get(mgr.setup_pool.remote("hybrid", ["x"], [srv_a]), timeout=10.0)
        ray.get(mgr.add_servers.remote({"x": srv_b}), timeout=10.0)
        assert ray.get(mgr.report_transient_failure.remote("x", "Berr", "rb1", id_b), timeout=5.0) is None
        ray.get(mgr.disable_pool.remote("hybrid"), timeout=10.0)

        ray.get(mgr.arm_faults.remote(fail_add=True), timeout=5.0)
        with pytest.raises(ray.exceptions.RayTaskError, match="post-registration"):
            ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)
        assert ray.get(mgr.get_remove_calls.remote(), timeout=5.0)[-1] == ["x"]
        assert ray.get(mgr.get_all_servers.remote(), timeout=5.0) == []

        ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)
        assert ray.get(mgr.report_transient_failure.remote("x", "Aerr0", "ra0", id_a), timeout=5.0) is None
        st1 = ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)
        assert st1["replicas"] == {"x": 1}
        assert st1["ignored_stale_reports"] == 0
        esc = ray.get(mgr.report_transient_failure.remote("x", "Aerr1", "ra1", id_a), timeout=5.0)
        assert esc is not None
        assert esc.recent_error_classes == ("Aerr0", "Aerr1")
    finally:
        _kill_actors(actors)


@pytest.mark.parametrize("layout", ["tuple_values_dict", "no_servers_attr"])
def test_r6_02_double_fault_recovery_via_public_inventory_only(ray_session, layout):
    """Double-fault fencing and retry reconciliation must work regardless of private _servers layout."""

    @ray.remote(num_cpus=0)
    class _DummyActor:
        pass

    @ray.remote(num_cpus=0)
    class _ResetOnceActor:
        def __init__(self):
            self.ids: list[str] = []

        async def generate(self, request_id, **kwargs):
            self.ids.append(request_id)
            if len(self.ids) == 1:
                raise ConnectionResetError("first reset")
            return TokenOutput(token_ids=[2], stop_reason="completed", extra_fields={"global_steps": 1})

    class _PluginPoolManager(LLMServerManager):
        rollout_replica_class = SimpleNamespace

        def setup_pool(self, name: str, addresses: list[str], handles: list[Any]) -> None:
            self._register_servers_in_balancer(dict(zip(addresses, handles, strict=True)))
            self._pools[name] = llm_server_module.RolloutPool(
                name=name,
                replicas=[],
                rollout_config=self.rollout_config,
                server_addresses=list(addresses),
                server_handles=list(handles),
            )

        def arm_faults(self, *, fail_add: bool = False, fail_remove: bool = False) -> None:
            self.global_load_balancer.fail_add_once = fail_add
            self.global_load_balancer.fail_remove_once = fail_remove

    actors: list[Any] = []
    try:
        retry_cfg = RequestRetryConfig(
            enabled=True,
            max_retries=1,
            initial_backoff_s=0.0,
            max_backoff_s=0.0,
            escalation_threshold=2,
            escalation_cooldown_s=60.0,
        )
        cfg = _make_config(retry_cfg=retry_cfg)
        srv_a = _DummyActor.remote()
        srv_b = _DummyActor.remote()
        mgr = _PluginPoolManager.create(config=cfg, load_balancer_cls=_make_private_layout_lb_cls(layout))
        actors.extend([srv_a, srv_b, mgr])
        id_a = server_identity(srv_a)
        id_b = server_identity(srv_b)

        ray.get(mgr.setup_pool.remote("hybrid", ["x"], [srv_a]), timeout=10.0)
        ray.get(mgr.add_servers.remote({"x": srv_b}), timeout=10.0)
        assert ray.get(mgr.report_transient_failure.remote("x", "Berr", "rb1", id_b), timeout=5.0) is None
        ray.get(mgr.disable_pool.remote("hybrid"), timeout=10.0)

        ray.get(mgr.arm_faults.remote(fail_add=True, fail_remove=True), timeout=5.0)
        with pytest.raises(ray.exceptions.RayTaskError, match="post-registration"):
            ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)

        # Unresolved route keeps A fenced until retry enable_pool reconciles it.
        assert ray.get(mgr.report_transient_failure.remote("x", "Aearly", "ra-early", id_a), timeout=5.0) is None
        assert ray.get(mgr.report_transient_failure.remote("x", "Aearly2", "ra-early2", None), timeout=5.0) is None
        st_fenced = ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)
        assert st_fenced["ignored_stale_reports"] == 2
        assert st_fenced["replicas"] == {"x": 1}
        assert st_fenced["total_escalations"] == {}

        ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)
        assert ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)["replicas"] == {}
        assert ray.get(mgr.report_transient_failure.remote("x", "Aerr0", "ra0", id_a), timeout=5.0) is None
        esc = ray.get(mgr.report_transient_failure.remote("x", "Aerr1", "ra1", id_a), timeout=5.0)
        assert esc is not None
        assert esc.recent_error_classes == ("Aerr0", "Aerr1")
        st_done = ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)
        assert st_done["total_escalations"] == {"x": 1}
        assert st_done["ignored_stale_reports"] == 2

        if layout == "tuple_values_dict":
            live_a = _ResetOnceActor.remote()
            live_b = _DummyActor.remote()
            live_mgr = _PluginPoolManager.create(config=cfg, load_balancer_cls=_make_private_layout_lb_cls(layout))
            actors.extend([live_a, live_b, live_mgr])
            live_id_a = server_identity(live_a)
            live_id_b = server_identity(live_b)

            ray.get(live_mgr.setup_pool.remote("hybrid", ["x"], [live_a]), timeout=10.0)
            ray.get(live_mgr.add_servers.remote({"x": live_b}), timeout=10.0)
            assert (
                ray.get(live_mgr.report_transient_failure.remote("x", "Berr", "rb-live", live_id_b), timeout=5.0)
                is None
            )
            ray.get(live_mgr.disable_pool.remote("hybrid"), timeout=10.0)
            ray.get(live_mgr.arm_faults.remote(fail_add=True, fail_remove=True), timeout=5.0)
            with pytest.raises(ray.exceptions.RayTaskError, match="post-registration"):
                ray.get(live_mgr.enable_pool.remote("hybrid"), timeout=10.0)

            ray.get(live_mgr.enable_pool.remote("hybrid"), timeout=10.0)
            client = _PluginPoolManager.build_client(live_mgr, cfg)
            out = _run_with_watchdog(client.generate("r6-live", prompt_ids=[1], sampling_params={}))
            assert out.token_ids == [2]
            _poll_until(
                lambda: (
                    ray.get(live_mgr.get_total_inflight.remote(), timeout=5.0) == 0
                    and ray.get(live_mgr.get_transient_failure_status.remote(), timeout=5.0)["replicas"] == {"x": 1}
                ),
                desc="r6 live double-fault client drain and report",
            )
            esc_live = ray.get(
                live_mgr.report_transient_failure.remote("x", "Aerr1", "ra1-live", live_id_a), timeout=5.0
            )
            assert esc_live is not None
            assert esc_live.recent_error_classes == ("ConnectionResetError", "Aerr1")
            assert ray.get(live_mgr.get_transient_failure_status.remote(), timeout=5.0)["ignored_stale_reports"] == 0
    finally:
        _kill_actors(actors)


def test_r6_02_later_add_servers_replacement_respected_over_unresolved_candidate(ray_session):
    """A later add_servers({'x': C}) must not be overwritten back to unresolved candidate A on retry."""

    @ray.remote(num_cpus=0)
    class _DummyActor:
        pass

    class _PluginPoolManager(LLMServerManager):
        rollout_replica_class = SimpleNamespace

        def setup_pool(self, name: str, addresses: list[str], handles: list[Any]) -> None:
            self._register_servers_in_balancer(dict(zip(addresses, handles, strict=True)))
            self._pools[name] = llm_server_module.RolloutPool(
                name=name,
                replicas=[],
                rollout_config=self.rollout_config,
                server_addresses=list(addresses),
                server_handles=list(handles),
            )

        def arm_faults(self, *, fail_add: bool = False, fail_remove: bool = False) -> None:
            self.global_load_balancer.fail_add_once = fail_add
            self.global_load_balancer.fail_remove_once = fail_remove

    actors: list[Any] = []
    try:
        cfg = _make_config(retry_cfg=RequestRetryConfig(enabled=True, escalation_threshold=2, escalation_cooldown_s=60))
        srv_a = _DummyActor.remote()
        srv_b = _DummyActor.remote()
        srv_c = _DummyActor.remote()
        mgr = _PluginPoolManager.create(config=cfg, load_balancer_cls=_make_private_layout_lb_cls("tuple_values_dict"))
        actors.extend([srv_a, srv_b, srv_c, mgr])
        id_a = server_identity(srv_a)
        id_b = server_identity(srv_b)
        id_c = server_identity(srv_c)

        ray.get(mgr.setup_pool.remote("hybrid", ["x"], [srv_a]), timeout=10.0)
        ray.get(mgr.add_servers.remote({"x": srv_b}), timeout=10.0)
        assert ray.get(mgr.report_transient_failure.remote("x", "Berr", "rb1", id_b), timeout=5.0) is None
        ray.get(mgr.disable_pool.remote("hybrid"), timeout=10.0)

        ray.get(mgr.arm_faults.remote(fail_add=True, fail_remove=True), timeout=5.0)
        with pytest.raises(ray.exceptions.RayTaskError, match="post-registration"):
            ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)

        # Explicit replacement with C supersedes unresolved candidate A.
        ray.get(mgr.add_servers.remote({"x": srv_c}), timeout=10.0)
        assert ray.get(mgr.report_transient_failure.remote("x", "Cerr0", "rc0", id_c), timeout=5.0) is None

        ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)
        esc_c = ray.get(mgr.report_transient_failure.remote("x", "Cerr1", "rc1", id_c), timeout=5.0)
        assert esc_c is not None
        assert esc_c.recent_error_classes == ("Cerr0", "Cerr1")
        assert ray.get(mgr.report_transient_failure.remote("x", "Aerr", "ra-stale", id_a), timeout=5.0) is None
        assert ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)["ignored_stale_reports"] == 1
    finally:
        _kill_actors(actors)


@pytest.mark.parametrize("layout", ["plain", "tuple_values_dict", "no_servers_attr"])
@pytest.mark.parametrize("fail_remove", [False, True])
def test_r7_01_direct_add_servers_failure_rollback_and_double_fault_recovery(ray_session, layout, fail_remove):
    """Failing direct add_servers must unwind or retain candidates so enable_pool recovers ownership."""

    @ray.remote(num_cpus=0)
    class _DummyActor:
        pass

    @ray.remote(num_cpus=0)
    class _ResetOnceActor:
        def __init__(self):
            self.ids: list[str] = []

        async def generate(self, request_id, **kwargs):
            self.ids.append(request_id)
            if len(self.ids) == 1:
                raise ConnectionResetError("first reset")
            return TokenOutput(token_ids=[2], stop_reason="completed", extra_fields={"global_steps": 1})

    class _PlainFaultLB(GlobalRequestLoadBalancer):
        def __init__(self, servers, max_cache_size=10000, full_determinism=False):
            super().__init__(servers=servers, max_cache_size=max_cache_size, full_determinism=full_determinism)
            self.fail_add_once = False
            self.fail_remove_once = False
            self.remove_calls: list[list[str]] = []

        def add_servers(self, servers: dict[str, Any]) -> None:
            super().add_servers(servers)
            if self.fail_add_once:
                self.fail_add_once = False
                raise RuntimeError("post-registration")

        def remove_servers(self, server_ids: list[str]) -> None:
            self.remove_calls.append(list(server_ids))
            if self.fail_remove_once:
                self.fail_remove_once = False
                raise RuntimeError("rollback-failed")
            super().remove_servers(server_ids)

    class _R7PoolManager(LLMServerManager):
        rollout_replica_class = SimpleNamespace

        def setup_pool(self, name: str, addresses: list[str], handles: list[Any]) -> None:
            self._register_servers_in_balancer(dict(zip(addresses, handles, strict=True)))
            self._pools[name] = llm_server_module.RolloutPool(
                name=name,
                replicas=[],
                rollout_config=self.rollout_config,
                server_addresses=list(addresses),
                server_handles=list(handles),
            )

        def arm_faults(self, *, fail_add: bool = False, fail_remove: bool = False) -> None:
            self.global_load_balancer.fail_add_once = fail_add
            self.global_load_balancer.fail_remove_once = fail_remove

    lb_cls = _PlainFaultLB if layout == "plain" else _make_private_layout_lb_cls(layout)
    actors: list[Any] = []
    try:
        retry_cfg = RequestRetryConfig(
            enabled=True,
            max_retries=1,
            initial_backoff_s=0.0,
            max_backoff_s=0.0,
            escalation_threshold=2,
            escalation_cooldown_s=60.0,
        )
        cfg = _make_config(full_determinism=True, retry_cfg=retry_cfg)
        srv_a = _ResetOnceActor.remote()
        srv_b = _DummyActor.remote()
        mgr = _R7PoolManager.create(config=cfg, load_balancer_cls=lb_cls)
        actors.extend([srv_a, srv_b, mgr])
        id_a = server_identity(srv_a)
        id_b = server_identity(srv_b)

        ray.get(mgr.setup_pool.remote("hybrid", ["x"], [srv_a]), timeout=10.0)
        ray.get(mgr.add_servers.remote({"x": srv_b}), timeout=10.0)
        assert ray.get(mgr.report_transient_failure.remote("x", "Berr", "rb1", id_b), timeout=5.0) is None
        ray.get(mgr.disable_pool.remote("hybrid"), timeout=10.0)

        ray.get(mgr.arm_faults.remote(fail_add=True, fail_remove=fail_remove), timeout=5.0)
        with pytest.raises(ray.exceptions.RayTaskError, match="post-registration"):
            ray.get(mgr.add_servers.remote({"x": srv_a}), timeout=10.0)

        if not fail_remove:
            assert ray.get(mgr.get_all_servers.remote(), timeout=5.0) == []
        else:
            assert ray.get(mgr.get_all_servers.remote(), timeout=5.0) == ["x"]

        ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)
        sid, handle = ray.get(mgr.acquire_server.remote("verify-a"), timeout=5.0)
        assert sid == "x" and server_identity(handle) == id_a
        ray.get(mgr.release_server.remote(sid, "verify-a"), timeout=5.0)

        client = _R7PoolManager.build_client(mgr, cfg)
        out = _run_with_watchdog(client.generate("r7-repro1", prompt_ids=[1], sampling_params={}))
        assert out.token_ids == [2]
        _poll_until(
            lambda: (
                ray.get(mgr.get_total_inflight.remote(), timeout=5.0) == 0
                and ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)["replicas"] == {"x": 1}
            ),
            desc="r7 repro1 client drain and report",
        )
        st = ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)
        assert st["ignored_stale_reports"] == 0
        assert st["total_escalations"] == {}

        esc = ray.get(mgr.report_transient_failure.remote("x", "Aerr1", "ra1", id_a), timeout=5.0)
        assert esc is not None
        assert esc.recent_error_classes == ("ConnectionResetError", "Aerr1")
    finally:
        _kill_actors(actors)


@pytest.mark.parametrize("fail_c_add", [True, False])
def test_r7_01_failing_direct_replacement_fences_late_worker_reports_and_confirms_on_acquire(ray_session, fail_c_add):
    """Failing direct add_servers({'x': C}) must invalidate A so late A errors cannot falsely escalate."""

    @ray.remote(num_cpus=0)
    class _DummyActor:
        pass

    @ray.remote(num_cpus=0)
    class _BlockingResetActor:
        def __init__(self):
            self.gate = asyncio.Event()
            self.entered: list[str] = []

        async def generate(self, request_id, **kwargs):
            self.entered.append(request_id)
            await self.gate.wait()
            raise ConnectionResetError("late reset on A")

        def get_entered(self):
            return list(self.entered)

        def unblock(self):
            self.gate.set()

    @ray.remote(num_cpus=0)
    class _SuccessActor:
        def __init__(self):
            self.ids: list[str] = []

        async def generate(self, request_id, **kwargs):
            self.ids.append(request_id)
            return TokenOutput(token_ids=[9], stop_reason="completed", extra_fields={"global_steps": 1})

        def get_ids(self):
            return list(self.ids)

    @ray.remote(num_cpus=0)
    class _ResetOnceCActor:
        def __init__(self):
            self.ids: list[str] = []

        async def generate(self, request_id, **kwargs):
            self.ids.append(request_id)
            if len(self.ids) == 1:
                raise ConnectionResetError("first reset on C")
            return TokenOutput(token_ids=[9], stop_reason="completed", extra_fields={"global_steps": 1})

    class _R7PoolManager(LLMServerManager):
        rollout_replica_class = SimpleNamespace

        def setup_pool(self, name: str, addresses: list[str], handles: list[Any]) -> None:
            self._register_servers_in_balancer(dict(zip(addresses, handles, strict=True)))
            self._pools[name] = llm_server_module.RolloutPool(
                name=name,
                replicas=[],
                rollout_config=self.rollout_config,
                server_addresses=list(addresses),
                server_handles=list(handles),
            )
            self._escalations: list[tuple[str, int, tuple[str, ...]]] = []
            self.set_transient_escalation_callback(
                lambda esc: self._escalations.append((esc.server_id, esc.failure_count, esc.recent_error_classes))
            )

        def arm_faults(self, *, fail_add: bool = False, fail_remove: bool = False) -> None:
            self.global_load_balancer.fail_add_once = fail_add
            self.global_load_balancer.fail_remove_once = fail_remove

        def get_escalations(self) -> list[tuple[str, int, tuple[str, ...]]]:
            return list(self._escalations)

    actors: list[Any] = []
    try:
        retry_cfg = RequestRetryConfig(
            enabled=True,
            max_retries=1,
            initial_backoff_s=0.0,
            max_backoff_s=0.0,
            escalation_threshold=2,
            escalation_cooldown_s=60.0,
        )
        cfg = _make_config(full_determinism=True, retry_cfg=retry_cfg)
        srv_a = _BlockingResetActor.remote()
        srv_b = _DummyActor.remote()
        srv_c = _SuccessActor.remote()
        mgr = _R7PoolManager.create(config=cfg, load_balancer_cls=_make_private_layout_lb_cls("tuple_values_dict"))
        actors.extend([srv_a, srv_b, srv_c, mgr])
        id_b = server_identity(srv_b)

        ray.get(mgr.setup_pool.remote("hybrid", ["x"], [srv_a]), timeout=10.0)
        ray.get(mgr.add_servers.remote({"x": srv_b}), timeout=10.0)
        assert ray.get(mgr.report_transient_failure.remote("x", "Berr", "rb1", id_b), timeout=5.0) is None
        ray.get(mgr.disable_pool.remote("hybrid"), timeout=10.0)

        ray.get(mgr.arm_faults.remote(fail_add=True, fail_remove=True), timeout=5.0)
        with pytest.raises(ray.exceptions.RayTaskError, match="post-registration"):
            ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)

        client = _R7PoolManager.build_client(mgr, cfg)

        async def _run_late_race():
            task_p = asyncio.create_task(client.generate("p", prompt_ids=[1], sampling_params={}))
            task_q = asyncio.create_task(client.generate("q", prompt_ids=[2], sampling_params={}))
            await _async_poll_until(
                lambda: set(ray.get(srv_a.get_entered.remote(), timeout=5.0)) == {"p", "q"},
                timeout_s=10.0,
                desc="p and q entered A",
            )
            if fail_c_add:
                ray.get(mgr.arm_faults.remote(fail_add=True), timeout=5.0)
                with pytest.raises(ray.exceptions.RayTaskError, match="post-registration"):
                    ray.get(mgr.add_servers.remote({"x": srv_c}), timeout=10.0)
            else:
                ray.get(mgr.add_servers.remote({"x": srv_c}), timeout=10.0)

            ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)
            ray.get(srv_a.unblock.remote(), timeout=5.0)
            out_p, out_q = await asyncio.gather(task_p, task_q)
            return out_p.token_ids, out_q.token_ids

        tokens_p, tokens_q = _run_with_watchdog(_run_late_race())
        assert (tokens_p, tokens_q) == ([9], [9])
        assert set(ray.get(srv_c.get_ids.remote(), timeout=5.0)) == {"p__retry1", "q__retry1"}
        _poll_until(
            lambda: (
                ray.get(mgr.get_total_inflight.remote(), timeout=5.0) == 0
                and ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)["ignored_stale_reports"] == 2
            ),
            desc="late A reports fenced and inflight drained",
        )
        st = ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)
        assert st["total_escalations"] == {}
        assert ray.get(mgr.get_escalations.remote(), timeout=5.0) == []
        assert st["replicas"] == {}

        if fail_c_add:
            # Separate clean run: reset-once on C confirms C via acquire and records C's report.
            srv_a2 = _DummyActor.remote()
            srv_b2 = _DummyActor.remote()
            srv_c2 = _ResetOnceCActor.remote()
            mgr2 = _R7PoolManager.create(config=cfg, load_balancer_cls=_make_private_layout_lb_cls("tuple_values_dict"))
            actors.extend([srv_a2, srv_b2, srv_c2, mgr2])
            id_b2 = server_identity(srv_b2)
            ray.get(mgr2.setup_pool.remote("hybrid", ["x"], [srv_a2]), timeout=10.0)
            ray.get(mgr2.add_servers.remote({"x": srv_b2}), timeout=10.0)
            assert ray.get(mgr2.report_transient_failure.remote("x", "Berr", "rb2", id_b2), timeout=5.0) is None
            ray.get(mgr2.disable_pool.remote("hybrid"), timeout=10.0)
            ray.get(mgr2.arm_faults.remote(fail_add=True, fail_remove=True), timeout=5.0)
            with pytest.raises(ray.exceptions.RayTaskError, match="post-registration"):
                ray.get(mgr2.enable_pool.remote("hybrid"), timeout=10.0)
            ray.get(mgr2.arm_faults.remote(fail_add=True), timeout=5.0)
            with pytest.raises(ray.exceptions.RayTaskError, match="post-registration"):
                ray.get(mgr2.add_servers.remote({"x": srv_c2}), timeout=10.0)
            ray.get(mgr2.enable_pool.remote("hybrid"), timeout=10.0)

            client2 = _R7PoolManager.build_client(mgr2, cfg)
            out_c = _run_with_watchdog(client2.generate("c-live", prompt_ids=[1], sampling_params={}))
            assert out_c.token_ids == [9]
            _poll_until(
                lambda: (
                    ray.get(mgr2.get_total_inflight.remote(), timeout=5.0) == 0
                    and ray.get(mgr2.get_transient_failure_status.remote(), timeout=5.0)["replicas"] == {"x": 1}
                ),
                desc="clean C reset-once confirmed and recorded",
            )
            st2 = ray.get(mgr2.get_transient_failure_status.remote(), timeout=5.0)
            assert st2["ignored_stale_reports"] == 0
            assert st2["total_escalations"] == {}
    finally:
        _kill_actors(actors)


def test_r7_01_pre_mutation_add_error_fences_ambiguity_preserves_window_and_unrelated_lease(ray_session):
    """Pre-mutation add failure fences ambiguous ID while keeping prior window and unrelated Z lease."""

    @ray.remote(num_cpus=0)
    class _DummyActor:
        pass

    class _PreFailLB(GlobalRequestLoadBalancer):
        def __init__(self, servers, max_cache_size=10000, full_determinism=False):
            super().__init__(servers=servers, max_cache_size=max_cache_size, full_determinism=full_determinism)
            self.fail_before_mutate_once = False

        def add_servers(self, servers: dict[str, Any]) -> None:
            if self.fail_before_mutate_once:
                self.fail_before_mutate_once = False
                raise RuntimeError("pre-mutation")
            super().add_servers(servers)

    class _R7PoolManager(LLMServerManager):
        rollout_replica_class = SimpleNamespace

        def arm_pre_fail(self) -> None:
            self.global_load_balancer.fail_before_mutate_once = True

    actors: list[Any] = []
    try:
        cfg = _make_config(retry_cfg=RequestRetryConfig(enabled=True, escalation_threshold=2, escalation_cooldown_s=60))
        srv_a = _DummyActor.remote()
        srv_c = _DummyActor.remote()
        srv_z = _DummyActor.remote()
        mgr = _R7PoolManager.create(config=cfg, load_balancer_cls=_PreFailLB)
        actors.extend([srv_a, srv_c, srv_z, mgr])
        id_a = server_identity(srv_a)
        id_z = server_identity(srv_z)

        ray.get(mgr.add_servers.remote({"x": srv_a, "z": srv_z}), timeout=10.0)
        assert ray.get(mgr.report_transient_failure.remote("x", "Aerr0", "ra0", id_a), timeout=5.0) is None
        sid_z, handle_z = ray.get(
            mgr.acquire_server.remote("live-z", exclude_addresses=frozenset({"x"})),
            timeout=5.0,
        )
        assert sid_z == "z" and server_identity(handle_z) == id_z
        assert ray.get(mgr.report_transient_failure.remote("z", "Zerr", "rz0", id_z), timeout=5.0) is None

        ray.get(mgr.arm_pre_fail.remote(), timeout=5.0)
        with pytest.raises(ray.exceptions.RayTaskError, match="pre-mutation"):
            ray.get(mgr.add_servers.remote({"x": srv_c}), timeout=10.0)

        # Unrelated Z and its live lease are untouched; x is fenced while keeping A's 1-event window.
        assert set(ray.get(mgr.get_all_servers.remote(), timeout=5.0)) == {"x", "z"}
        assert ray.get(mgr.get_total_inflight.remote(), timeout=5.0) == 1
        assert ray.get(mgr.report_transient_failure.remote("x", "Aprobe", "rp", id_a), timeout=5.0) is None
        st_fenced = ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)
        assert st_fenced["ignored_stale_reports"] == 1
        assert st_fenced["replicas"] == {"x": 1, "z": 1}

        # acquire_server observes A, clears ambiguity, and preserves A's prior failure window.
        sid_x, handle_x = ray.get(mgr.acquire_server.remote("confirm-x"), timeout=5.0)
        assert sid_x == "x" and server_identity(handle_x) == id_a
        ray.get(mgr.release_server.remote(sid_x, "confirm-x"), timeout=5.0)
        esc_a = ray.get(mgr.report_transient_failure.remote("x", "Aerr1", "ra1", id_a), timeout=5.0)
        assert esc_a is not None
        assert esc_a.failure_count == 2
        assert esc_a.recent_error_classes == ("Aerr0", "Aerr1")

        # Z remained reportable and its lease drains only on explicit release.
        ray.get(mgr.release_server.remote("z", "live-z"), timeout=5.0)
        assert ray.get(mgr.get_total_inflight.remote(), timeout=5.0) == 0
    finally:
        _kill_actors(actors)


def test_r8_02_register_pool_failure_preserves_pre_existing_leased_route(ray_session):
    """_register_pool must reject colliding active endpoints before calling plugin add/remove."""

    @ray.remote(num_cpus=0)
    class _DummyActor:
        pass

    class _EndpointReplica:
        def __init__(self, endpoints: list[tuple[str, Any]]) -> None:
            self._endpoints = list(endpoints)

        def get_request_server_endpoints(self) -> list[tuple[str, Any]]:
            return list(self._endpoints)

    class _PreFailPoolLB(GlobalRequestLoadBalancer):
        def __init__(self, servers, max_cache_size=10000, full_determinism=False):
            super().__init__(servers=servers, max_cache_size=max_cache_size, full_determinism=full_determinism)
            self.fail_before_mutate_once = False
            self.add_calls: list[list[str]] = []
            self.remove_calls: list[list[str]] = []

        def add_servers(self, servers: dict[str, Any]) -> None:
            self.add_calls.append(list(servers))
            if self.fail_before_mutate_once:
                self.fail_before_mutate_once = False
                raise RuntimeError("pre-mutation")
            super().add_servers(servers)

        def remove_servers(self, server_ids: list[str]) -> None:
            self.remove_calls.append(list(server_ids))
            super().remove_servers(server_ids)

    class _R8PoolManager(LLMServerManager):
        rollout_replica_class = SimpleNamespace

        def arm_pre_fail(self) -> None:
            self.global_load_balancer.fail_before_mutate_once = True

        def register_pool_for_test(self, name: str, endpoints: list[tuple[str, Any]]) -> None:
            self._register_pool(name, [_EndpointReplica(endpoints)], self.rollout_config)

        def get_calls(self) -> tuple[list[list[str]], list[list[str]]]:
            return list(self.global_load_balancer.add_calls), list(self.global_load_balancer.remove_calls)

    actors: list[Any] = []
    try:
        cfg = _make_config(retry_cfg=RequestRetryConfig(enabled=True, escalation_threshold=2, escalation_cooldown_s=60))
        srv_a = _DummyActor.remote()
        srv_c = _DummyActor.remote()
        srv_z = _DummyActor.remote()
        mgr = _R8PoolManager.create(config=cfg, load_balancer_cls=_PreFailPoolLB)
        actors.extend([srv_a, srv_c, srv_z, mgr])
        id_a = server_identity(srv_a)

        ray.get(mgr.add_servers.remote({"x": srv_a, "z": srv_z}), timeout=10.0)
        assert ray.get(mgr.report_transient_failure.remote("x", "Aerr0", "ra0", id_a), timeout=5.0) is None
        sid_x, handle_x = ray.get(
            mgr.acquire_server.remote("live-x", exclude_addresses=frozenset({"z"})),
            timeout=5.0,
        )
        assert sid_x == "x" and server_identity(handle_x) == id_a
        add_before, remove_before = ray.get(mgr.get_calls.remote(), timeout=5.0)

        ray.get(mgr.arm_pre_fail.remote(), timeout=5.0)
        with pytest.raises(ray.exceptions.RayTaskError, match="already active or unresolved"):
            ray.get(mgr.register_pool_for_test.remote("standalone", [("x", srv_c)]), timeout=10.0)

        add_after, remove_after = ray.get(mgr.get_calls.remote(), timeout=5.0)
        assert add_after == add_before
        assert remove_after == remove_before == []
        assert set(ray.get(mgr.get_all_servers.remote(), timeout=5.0)) == {"x", "z"}
        assert ray.get(mgr.get_total_inflight.remote(), timeout=5.0) == 1
        st_before = ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)
        assert st_before["ignored_stale_reports"] == 0
        assert st_before["replicas"] == {"x": 1}

        esc_a = ray.get(mgr.report_transient_failure.remote("x", "Aerr1", "ra1", id_a), timeout=5.0)
        assert esc_a is not None
        assert esc_a.failure_count == 2
        assert esc_a.recent_error_classes == ("Aerr0", "Aerr1")
        assert ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)["ignored_stale_reports"] == 0

        ray.get(mgr.release_server.remote("x", "live-x"), timeout=5.0)
        assert ray.get(mgr.get_total_inflight.remote(), timeout=5.0) == 0
    finally:
        _kill_actors(actors)


@pytest.mark.parametrize("fail_mode", ["post_mutate", "pre_mutate"])
@pytest.mark.parametrize("hold_lease", [True, False])
def test_r9_01_init_standalone_pool_colliding_endpoint_rejects_and_preserves_hybrid(
    ray_session,
    fail_mode,
    hold_lease,
):
    """Colliding init_standalone_pool must reject pre-call, destroy C, and leave hybrid A healthy."""

    @ray.remote(num_cpus=0)
    class _PingableGenActor:
        def __init__(self, token: int):
            self._token = token

        def ping(self) -> str:
            return "ok"

        async def generate(self, request_id, **kwargs):
            return TokenOutput(token_ids=[self._token], stop_reason="completed", extra_fields={"global_steps": 1})

    class _CollidingPoolLB(GlobalRequestLoadBalancer):
        def __init__(self, servers, max_cache_size=10000, full_determinism=False):
            super().__init__(servers=servers, max_cache_size=max_cache_size, full_determinism=full_determinism)
            self.fail_mode: str | None = None
            self.add_calls: list[list[str]] = []
            self.remove_calls: list[list[str]] = []

        def add_servers(self, servers: dict[str, Any]) -> None:
            self.add_calls.append(list(servers))
            mode = self.fail_mode
            self.fail_mode = None
            if mode == "pre_mutate":
                raise RuntimeError("pre-mutation")
            super().add_servers(servers)
            if mode == "post_mutate":
                raise RuntimeError("post-mutation")

        def remove_servers(self, server_ids: list[str]) -> None:
            self.remove_calls.append(list(server_ids))
            super().remove_servers(server_ids)

    class _StubPoolReplica:
        def __init__(self, replica_rank: int, config, model_config, gpus_per_node: int):
            self.replica_rank = replica_rank
            self.servers: list[Any] = []
            self.workers: list[Any] = []
            self.released = False

        async def init_hybrid(self, workers):
            self.servers = list(workers)

        async def prepare_standalone(self):
            return None

        async def launch_servers(self):
            # Create a fresh actor whose lifecycle init_standalone_pool owns and destroys on error.
            self.servers = [_PingableGenActor.remote(7)]

        def release_standalone_resources(self):
            self.released = True

        def get_request_server_endpoints(self):
            return [("x", self.servers[0])]

    class _R9LifecycleManager(LLMServerManager):
        rollout_replica_class = _StubPoolReplica

        def arm_fail_mode(self, mode: str) -> None:
            self.global_load_balancer.fail_mode = mode

        def get_calls(self) -> tuple[list[list[str]], list[list[str]]]:
            return list(self.global_load_balancer.add_calls), list(self.global_load_balancer.remove_calls)

        def set_standalone_actor_factory_handle(self, actor_handle: Any) -> None:
            self._standalone_handle = actor_handle

    class _BoundStubPoolReplica(_StubPoolReplica):
        _standalone_handle: Any = None

        async def launch_servers(self):
            self.servers = [self._standalone_handle]

    class _BoundR9LifecycleManager(_R9LifecycleManager):
        def set_standalone_actor_factory_handle(self, actor_handle: Any) -> None:
            class _Replica(_BoundStubPoolReplica):
                _standalone_handle = actor_handle

            self.rollout_replica_class = _Replica

    actors: list[Any] = []
    try:
        cfg = SimpleNamespace(
            actor_rollout_ref=SimpleNamespace(
                rollout=SimpleNamespace(
                    name="vllm",
                    nnodes=1,
                    n_gpus_per_node=1,
                    tensor_model_parallel_size=1,
                    data_parallel_size=1,
                    pipeline_model_parallel_size=1,
                    disable_log_stats=True,
                    prometheus=SimpleNamespace(enable=False),
                    full_determinism=True,
                    disaggregation=SimpleNamespace(enabled=False),
                    trace=SimpleNamespace(enable_otel=False),
                    fault_tolerance=RolloutFaultToleranceConfig(
                        request_retry=RequestRetryConfig(
                            enabled=True,
                            max_retries=1,
                            initial_backoff_s=0.0,
                            max_backoff_s=0.0,
                            escalation_threshold=2,
                            escalation_cooldown_s=60.0,
                        )
                    ),
                ),
                model=SimpleNamespace(),
            )
        )
        srv_a = _PingableGenActor.remote(9)
        srv_c = _PingableGenActor.remote(7)
        mgr = _BoundR9LifecycleManager.create(config=cfg, load_balancer_cls=_CollidingPoolLB)
        actors.extend([srv_a, srv_c, mgr])

        assert ray.get(mgr.init_hybrid_pool.remote([srv_a]), timeout=10.0) == 1
        assert ray.get(srv_a.ping.remote(), timeout=5.0) == "ok"
        assert ray.get(srv_c.ping.remote(), timeout=5.0) == "ok"

        if hold_lease:
            sid, handle = ray.get(mgr.acquire_server.remote("live-x"), timeout=5.0)
            assert sid == "x" and server_identity(handle) == server_identity(srv_a)

        ray.get(mgr.set_standalone_actor_factory_handle.remote(srv_c), timeout=5.0)
        ray.get(mgr.arm_fail_mode.remote(fail_mode), timeout=5.0)
        add_before, remove_before = ray.get(mgr.get_calls.remote(), timeout=5.0)

        with pytest.raises(ray.exceptions.RayTaskError, match="already active or unresolved"):
            ray.get(mgr.init_standalone_pool.remote(start_rank=1), timeout=10.0)

        add_after, remove_after = ray.get(mgr.get_calls.remote(), timeout=5.0)
        assert add_after == add_before
        assert remove_after == remove_before == []
        with pytest.raises(ray.exceptions.RayActorError):
            ray.get(srv_c.ping.remote(), timeout=5.0)
        assert ray.get(srv_a.ping.remote(), timeout=5.0) == "ok"
        assert ray.get(mgr.get_all_servers.remote(), timeout=5.0) == ["x"]
        if hold_lease:
            assert ray.get(mgr.get_total_inflight.remote(), timeout=5.0) == 1
            ray.get(mgr.release_server.remote("x", "live-x"), timeout=5.0)
            assert ray.get(mgr.get_total_inflight.remote(), timeout=5.0) == 0

        ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)
        client = _BoundR9LifecycleManager.build_client(mgr, cfg)
        out1 = _run_with_watchdog(client.generate("r9-req-1", prompt_ids=[1], sampling_params={}))
        out2 = _run_with_watchdog(client.generate("r9-req-2", prompt_ids=[2], sampling_params={}))
        assert out1.token_ids == [9]
        assert out2.token_ids == [9]
        _poll_until(
            lambda: ray.get(mgr.get_total_inflight.remote(), timeout=5.0) == 0,
            desc="r9 hybrid client drain",
        )
    finally:
        _kill_actors(actors)


@pytest.mark.parametrize("uncertain_state", ["ambiguous", "unresolved"])
def test_r9_02_register_pool_rejects_uncertain_states_under_inventory_error(ray_session, uncertain_state):
    """Under a failing pre-add inventory read, _register_pool must reject ambiguous/unresolved endpoints."""

    @ray.remote(num_cpus=0)
    class _DummyActor:
        pass

    class _EndpointReplica:
        def __init__(self, endpoints: list[tuple[str, Any]]) -> None:
            self._endpoints = list(endpoints)

        def get_request_server_endpoints(self) -> list[tuple[str, Any]]:
            return list(self._endpoints)

    class _UncertainPoolLB(GlobalRequestLoadBalancer):
        def __init__(self, servers, max_cache_size=10000, full_determinism=False):
            super().__init__(servers=servers, max_cache_size=max_cache_size, full_determinism=full_determinism)
            self.fail_inventory_once = False
            self.fail_add_mode: str | None = None
            self.fail_remove_once = False
            self.add_calls: list[list[str]] = []
            self.remove_calls: list[list[str]] = []

        def get_all_servers(self) -> list[str]:
            if self.fail_inventory_once:
                self.fail_inventory_once = False
                raise RuntimeError("inventory unavailable")
            return super().get_all_servers()

        def add_servers(self, servers: dict[str, Any]) -> None:
            self.add_calls.append(list(servers))
            mode = self.fail_add_mode
            self.fail_add_mode = None
            if mode == "pre_mutate":
                raise RuntimeError("pre-mutation")
            super().add_servers(servers)
            if mode == "post_mutate":
                raise RuntimeError("post-mutation")

        def remove_servers(self, server_ids: list[str]) -> None:
            self.remove_calls.append(list(server_ids))
            if self.fail_remove_once:
                self.fail_remove_once = False
                raise RuntimeError("rollback-failed")
            super().remove_servers(server_ids)

    class _R9PoolManager(LLMServerManager):
        rollout_replica_class = SimpleNamespace

        def setup_pool(self, name: str, addresses: list[str], handles: list[Any]) -> None:
            self._register_servers_in_balancer(dict(zip(addresses, handles, strict=True)))
            self._pools[name] = llm_server_module.RolloutPool(
                name=name,
                replicas=[],
                rollout_config=self.rollout_config,
                server_addresses=list(addresses),
                server_handles=list(handles),
            )

        def arm_faults(
            self,
            *,
            fail_inventory: bool = False,
            fail_add_mode: str | None = None,
            fail_remove: bool = False,
        ) -> None:
            self.global_load_balancer.fail_inventory_once = fail_inventory
            self.global_load_balancer.fail_add_mode = fail_add_mode
            self.global_load_balancer.fail_remove_once = fail_remove

        def register_pool_for_test(self, name: str, endpoints: list[tuple[str, Any]]) -> None:
            self._register_pool(name, [_EndpointReplica(endpoints)], self.rollout_config)

        def inspect_counts(self) -> tuple[list[list[str]], list[list[str]], list[str], list[str]]:
            return (
                list(self.global_load_balancer.add_calls),
                list(self.global_load_balancer.remove_calls),
                sorted(self._ambiguous_server_ids_set()),
                sorted(self._unresolved_add_candidates_map()),
            )

    actors: list[Any] = []
    try:
        cfg = _make_config(retry_cfg=RequestRetryConfig(enabled=True, escalation_threshold=2, escalation_cooldown_s=60))
        srv_a = _DummyActor.remote()
        srv_b = _DummyActor.remote()
        srv_c = _DummyActor.remote()
        mgr = _R9PoolManager.create(config=cfg, load_balancer_cls=_UncertainPoolLB)
        actors.extend([srv_a, srv_b, srv_c, mgr])
        id_b = server_identity(srv_b)

        if uncertain_state == "ambiguous":
            ray.get(mgr.add_servers.remote({"x": srv_a}), timeout=10.0)
            sid, _ = ray.get(mgr.acquire_server.remote("live-x"), timeout=5.0)
            assert sid == "x"
            ray.get(mgr.arm_faults.remote(fail_add_mode="pre_mutate"), timeout=5.0)
            with pytest.raises(ray.exceptions.RayTaskError, match="pre-mutation"):
                ray.get(mgr.add_servers.remote({"x": srv_c}), timeout=10.0)
            _, _, amb, unres = ray.get(mgr.inspect_counts.remote(), timeout=5.0)
            assert amb == ["x"] and unres == []
        else:
            ray.get(mgr.setup_pool.remote("hybrid", ["x"], [srv_a]), timeout=10.0)
            ray.get(mgr.add_servers.remote({"x": srv_b}), timeout=10.0)
            assert ray.get(mgr.report_transient_failure.remote("x", "Berr", "rb1", id_b), timeout=5.0) is None
            ray.get(mgr.disable_pool.remote("hybrid"), timeout=10.0)
            ray.get(mgr.arm_faults.remote(fail_add_mode="post_mutate", fail_remove=True), timeout=5.0)
            with pytest.raises(ray.exceptions.RayTaskError, match="post-mutation"):
                ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)
            sid, _ = ray.get(mgr.acquire_server.remote("live-x"), timeout=5.0)
            assert sid == "x"
            _, _, amb, unres = ray.get(mgr.inspect_counts.remote(), timeout=5.0)
            assert amb == [] and unres == ["x"]

        add_before, remove_before, _, _ = ray.get(mgr.inspect_counts.remote(), timeout=5.0)
        ray.get(mgr.arm_faults.remote(fail_inventory=True, fail_add_mode="pre_mutate"), timeout=5.0)
        with pytest.raises(ray.exceptions.RayTaskError, match="already active or unresolved"):
            ray.get(mgr.register_pool_for_test.remote("standalone", [("x", srv_c)]), timeout=10.0)

        add_after, remove_after, _, _ = ray.get(mgr.inspect_counts.remote(), timeout=5.0)
        assert add_after == add_before
        assert remove_after == remove_before
        assert ray.get(mgr.get_all_servers.remote(), timeout=5.0) == ["x"]
        assert ray.get(mgr.get_total_inflight.remote(), timeout=5.0) == 1
        ray.get(mgr.release_server.remote("x", "live-x"), timeout=5.0)
        assert ray.get(mgr.get_total_inflight.remote(), timeout=5.0) == 0
    finally:
        _kill_actors(actors)


@pytest.mark.parametrize("fail_inventory", [True, False])
def test_r9_03_direct_failed_add_preserves_suspended_window_when_inventory_fails(ray_session, fail_inventory):
    """A failed direct add_servers() on a suspended route must preserve its window even on inventory error."""

    @ray.remote(num_cpus=0)
    class _DummyActor:
        pass

    class _FlakyDirectLB(GlobalRequestLoadBalancer):
        def __init__(self, servers, max_cache_size=10000, full_determinism=False):
            super().__init__(servers=servers, max_cache_size=max_cache_size, full_determinism=full_determinism)
            self.fail_inventory_once = False
            self.fail_add_before_mutate_once = False

        def get_all_servers(self) -> list[str]:
            if self.fail_inventory_once:
                self.fail_inventory_once = False
                raise RuntimeError("inventory unavailable")
            return super().get_all_servers()

        def add_servers(self, servers: dict[str, Any]) -> None:
            if self.fail_add_before_mutate_once:
                self.fail_add_before_mutate_once = False
                raise RuntimeError("pre-mutation")
            super().add_servers(servers)

    class _R9PoolManager(LLMServerManager):
        rollout_replica_class = SimpleNamespace

        def setup_pool(self, name: str, addresses: list[str], handles: list[Any]) -> None:
            self._register_servers_in_balancer(dict(zip(addresses, handles, strict=True)))
            self._pools[name] = llm_server_module.RolloutPool(
                name=name,
                replicas=[],
                rollout_config=self.rollout_config,
                server_addresses=list(addresses),
                server_handles=list(handles),
            )

        def arm_faults(self, *, fail_inv: bool) -> None:
            self.global_load_balancer.fail_inventory_once = fail_inv
            self.global_load_balancer.fail_add_before_mutate_once = True

    actors: list[Any] = []
    try:
        cfg = _make_config(retry_cfg=RequestRetryConfig(enabled=True, escalation_threshold=2, escalation_cooldown_s=60))
        srv_a = _DummyActor.remote()
        srv_c = _DummyActor.remote()
        mgr = _R9PoolManager.create(config=cfg, load_balancer_cls=_FlakyDirectLB)
        actors.extend([srv_a, srv_c, mgr])
        id_a = server_identity(srv_a)

        ray.get(mgr.setup_pool.remote("hybrid", ["x"], [srv_a]), timeout=10.0)
        assert ray.get(mgr.report_transient_failure.remote("x", "Aerr0", "ra0", id_a), timeout=5.0) is None
        ray.get(mgr.disable_pool.remote("hybrid"), timeout=10.0)

        ray.get(mgr.arm_faults.remote(fail_inv=fail_inventory), timeout=5.0)
        with pytest.raises(ray.exceptions.RayTaskError, match="pre-mutation"):
            ray.get(mgr.add_servers.remote({"x": srv_c}), timeout=10.0)
        assert ray.get(mgr.get_all_servers.remote(), timeout=5.0) == []

        ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)
        esc = ray.get(mgr.report_transient_failure.remote("x", "Aerr1", "ra1", id_a), timeout=5.0)
        assert esc is not None
        assert esc.failure_count == 2
        assert esc.recent_error_classes == ("Aerr0", "Aerr1")
        assert ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)["total_escalations"] == {"x": 1}
    finally:
        _kill_actors(actors)


def test_r8_02_register_pool_pre_inventory_error_clears_ambiguity_after_unwind(ray_session):
    """If pre-add get_all_servers fails but unwind removes the fresh route, ambiguity must clear."""

    @ray.remote(num_cpus=0)
    class _DummyActor:
        pass

    class _EndpointReplica:
        def __init__(self, endpoints: list[tuple[str, Any]]) -> None:
            self._endpoints = list(endpoints)

        def get_request_server_endpoints(self) -> list[tuple[str, Any]]:
            return list(self._endpoints)

    class _FlakyInventoryPoolLB(GlobalRequestLoadBalancer):
        def __init__(self, servers, max_cache_size=10000, full_determinism=False):
            super().__init__(servers=servers, max_cache_size=max_cache_size, full_determinism=full_determinism)
            self.fail_inventory_once = False
            self.fail_add_once = False
            self.remove_calls: list[list[str]] = []

        def get_all_servers(self) -> list[str]:
            if self.fail_inventory_once:
                self.fail_inventory_once = False
                raise RuntimeError("inventory unavailable")
            return super().get_all_servers()

        def add_servers(self, servers: dict[str, Any]) -> None:
            super().add_servers(servers)
            if self.fail_add_once:
                self.fail_add_once = False
                raise RuntimeError("post-registration")

        def remove_servers(self, server_ids: list[str]) -> None:
            self.remove_calls.append(list(server_ids))
            super().remove_servers(server_ids)

    class _R8PoolManager(LLMServerManager):
        rollout_replica_class = SimpleNamespace

        def arm_faults(self) -> None:
            self.global_load_balancer.fail_inventory_once = True
            self.global_load_balancer.fail_add_once = True

        def register_pool_for_test(self, name: str, endpoints: list[tuple[str, Any]]) -> None:
            self._register_pool(name, [_EndpointReplica(endpoints)], self.rollout_config)

        def inspect_state(self) -> dict[str, Any]:
            return {
                "remove_calls": list(self.global_load_balancer.remove_calls),
                "routes": list(self.global_load_balancer.get_all_servers()),
                "ambiguous": sorted(self._ambiguous_server_ids_set()),
                "unresolved": dict(self._unresolved_add_candidates_map()),
                "handles": list(self._server_handles_map()),
            }

    actors: list[Any] = []
    try:
        cfg = _make_config(retry_cfg=RequestRetryConfig(enabled=True, escalation_threshold=2, escalation_cooldown_s=60))
        srv_a = _DummyActor.remote()
        mgr = _R8PoolManager.create(config=cfg, load_balancer_cls=_FlakyInventoryPoolLB)
        actors.extend([srv_a, mgr])

        ray.get(mgr.arm_faults.remote(), timeout=5.0)
        with pytest.raises(ray.exceptions.RayTaskError, match="post-registration"):
            ray.get(mgr.register_pool_for_test.remote("standalone", [("x", srv_a)]), timeout=10.0)

        state = ray.get(mgr.inspect_state.remote(), timeout=5.0)
        assert state["remove_calls"] == [["x"]]
        assert state["routes"] == []
        assert state["ambiguous"] == []
        assert state["unresolved"] == {}
        assert state["handles"] == []
    finally:
        _kill_actors(actors)


@pytest.mark.parametrize("entry_point", ["add_servers", "enable_pool"])
@pytest.mark.parametrize("fail_remove", [False, True])
def test_cr_rollback_authoritative_remove_vs_failed_remove_on_inventory_error(ray_session, entry_point, fail_remove):
    """Treat successful rollback remove_servers() as authoritative when post-rollback inventory fails."""

    @ray.remote(num_cpus=0)
    class _DummyActor:
        pass

    class _EndpointReplica:
        def __init__(self, endpoints: list[tuple[str, Any]]) -> None:
            self._endpoints = list(endpoints)

        def get_request_server_endpoints(self) -> list[tuple[str, Any]]:
            return list(self._endpoints)

    class _RollbackInventoryFaultLB(GlobalRequestLoadBalancer):
        def __init__(self, servers, max_cache_size=10000, full_determinism=False):
            super().__init__(servers=servers, max_cache_size=max_cache_size, full_determinism=full_determinism)
            self.fail_add_once = False
            self.fail_remove_once = False
            self.fail_inv_after_remove_once = False
            self._fail_next_get_all = False

        def get_all_servers(self) -> list[str]:
            if self._fail_next_get_all:
                self._fail_next_get_all = False
                raise RuntimeError("post-rollback inventory unavailable")
            return super().get_all_servers()

        def add_servers(self, servers: dict[str, Any]) -> None:
            super().add_servers(servers)
            if self.fail_add_once:
                self.fail_add_once = False
                raise RuntimeError("post-registration")

        def remove_servers(self, server_ids: list[str]) -> None:
            if self.fail_inv_after_remove_once:
                self.fail_inv_after_remove_once = False
                self._fail_next_get_all = True
            if self.fail_remove_once:
                self.fail_remove_once = False
                raise RuntimeError("rollback-failed")
            super().remove_servers(server_ids)

    class _RollbackManager(LLMServerManager):
        rollout_replica_class = SimpleNamespace

        def setup_pool(self, name: str, addresses: list[str], handles: list[Any]) -> None:
            self._register_servers_in_balancer(dict(zip(addresses, handles, strict=True)))
            self._pools[name] = llm_server_module.RolloutPool(
                name=name,
                replicas=[],
                rollout_config=self.rollout_config,
                server_addresses=list(addresses),
                server_handles=list(handles),
            )

        def arm_faults(self, *, fail_remove_flag: bool) -> None:
            lb = self.global_load_balancer
            lb.fail_add_once = True
            lb.fail_remove_once = fail_remove_flag
            lb.fail_inv_after_remove_once = True

        def register_pool_for_test(self, name: str, endpoints: list[tuple[str, Any]]) -> None:
            self._register_pool(name, [_EndpointReplica(endpoints)], self.rollout_config)

        def inspect_state(self) -> dict[str, Any]:
            return {
                "routes": list(self.global_load_balancer.get_all_servers()),
                "ambiguous": sorted(self._ambiguous_server_ids_set()),
                "unresolved": sorted(self._unresolved_add_candidates_map()),
                "handles": sorted(self._server_handles_map()),
            }

    actors: list[Any] = []
    try:
        cfg = _make_config(retry_cfg=RequestRetryConfig(enabled=True, escalation_threshold=2, escalation_cooldown_s=60))
        srv_a = _DummyActor.remote()
        mgr = _RollbackManager.create(config=cfg, load_balancer_cls=_RollbackInventoryFaultLB)
        actors.extend([srv_a, mgr])
        id_a = server_identity(srv_a)

        if entry_point == "enable_pool":
            ray.get(mgr.setup_pool.remote("hybrid", ["x"], [srv_a]), timeout=10.0)
            assert ray.get(mgr.report_transient_failure.remote("x", "Aerr0", "ra0", id_a), timeout=5.0) is None
            ray.get(mgr.disable_pool.remote("hybrid"), timeout=10.0)

        ray.get(mgr.arm_faults.remote(fail_remove_flag=fail_remove), timeout=5.0)
        with pytest.raises(ray.exceptions.RayTaskError, match="post-registration"):
            if entry_point == "enable_pool":
                ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)
            else:
                ray.get(mgr.add_servers.remote({"x": srv_a}), timeout=10.0)

        state = ray.get(mgr.inspect_state.remote(), timeout=5.0)
        if not fail_remove:
            assert state["routes"] == []
            assert state["ambiguous"] == []
            assert state["unresolved"] == []
            assert state["handles"] == []

            if entry_point == "enable_pool":
                ray.get(mgr.enable_pool.remote("hybrid"), timeout=10.0)
                esc = ray.get(mgr.report_transient_failure.remote("x", "Aerr1", "ra1", id_a), timeout=5.0)
                assert esc is not None
                assert esc.failure_count == 2
                assert esc.recent_error_classes == ("Aerr0", "Aerr1")
                assert esc.server_identity == id_a
            else:
                ray.get(mgr.register_pool_for_test.remote("standalone", [("x", srv_a)]), timeout=10.0)
                assert ray.get(mgr.report_transient_failure.remote("x", "Aerr0", "ra0", id_a), timeout=5.0) is None
            assert ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)["ignored_stale_reports"] == 0
        else:
            assert state["routes"] == ["x"]
            assert state["ambiguous"] == []
            assert state["unresolved"] == ["x"]
            assert state["handles"] == []
            assert ray.get(mgr.report_transient_failure.remote("x", "Aprobe", "rp", id_a), timeout=5.0) is None
            assert ray.get(mgr.get_transient_failure_status.remote(), timeout=5.0)["ignored_stale_reports"] == 1
            with pytest.raises(ray.exceptions.RayTaskError, match="already active or unresolved"):
                ray.get(mgr.register_pool_for_test.remote("standalone", [("x", srv_a)]), timeout=10.0)
    finally:
        _kill_actors(actors)


@pytest.mark.parametrize("fail_remove", [False, True])
def test_r10_01_register_pool_authoritative_remove_and_absence_recovery(ray_session, fail_remove):
    """R10-01: authoritative remove clears ambiguity immediately; failed remove recovers on empty inventory."""

    @ray.remote(num_cpus=0)
    class _PingableGenActor:
        def __init__(self, token: int):
            self._token = token

        def ping(self) -> str:
            return "ok"

        async def generate(self, request_id, **kwargs):
            return TokenOutput(token_ids=[self._token], stop_reason="completed", extra_fields={"global_steps": 1})

    class _UnwindInventoryFaultLB(GlobalRequestLoadBalancer):
        def __init__(self, servers, max_cache_size=10000, full_determinism=False):
            super().__init__(servers=servers, max_cache_size=max_cache_size, full_determinism=full_determinism)
            self.fail_add_once = False
            self.fail_remove_after_mutate_once = False
            self.fail_inv_after_remove_once = False
            self.fail_next_get_all = False
            self.add_calls: list[list[str]] = []
            self.remove_calls: list[list[str]] = []

        def get_all_servers(self) -> list[str]:
            if self.fail_next_get_all:
                self.fail_next_get_all = False
                raise RuntimeError("inventory unavailable")
            return super().get_all_servers()

        def add_servers(self, servers: dict[str, Any]) -> None:
            self.add_calls.append(list(servers))
            super().add_servers(servers)
            if self.fail_add_once:
                self.fail_add_once = False
                raise RuntimeError("post-registration")

        def remove_servers(self, server_ids: list[str]) -> None:
            self.remove_calls.append(list(server_ids))
            super().remove_servers(server_ids)
            if self.fail_inv_after_remove_once:
                self.fail_inv_after_remove_once = False
                self.fail_next_get_all = True
            if self.fail_remove_after_mutate_once:
                self.fail_remove_after_mutate_once = False
                raise RuntimeError("unwind-failed")

    class _BoundStubReplica:
        _standalone_handle: Any = None

        def __init__(self, replica_rank: int, config, model_config, gpus_per_node: int):
            self.replica_rank = replica_rank
            self.servers: list[Any] = []
            self.workers: list[Any] = []
            self.released = False

        async def prepare_standalone(self):
            return None

        async def launch_servers(self):
            self.servers = [self._standalone_handle]

        def release_standalone_resources(self):
            self.released = True

        def get_request_server_endpoints(self):
            return [("x", self.servers[0])]

    class _R10LifecycleManager(LLMServerManager):
        rollout_replica_class = _BoundStubReplica

        def set_standalone_actor(self, actor_handle: Any) -> None:
            class _Replica(_BoundStubReplica):
                _standalone_handle = actor_handle

            self.rollout_replica_class = _Replica

        def arm_unwind_faults(self, *, fail_remove_flag: bool) -> None:
            lb = self.global_load_balancer
            lb.fail_add_once = True
            lb.fail_remove_after_mutate_once = fail_remove_flag
            lb.fail_inv_after_remove_once = True

        def arm_pre_inventory_fault(self) -> None:
            self.global_load_balancer.fail_next_get_all = True

        def inspect_state(self) -> dict[str, Any]:
            return {
                "routes": list(self.global_load_balancer.get_all_servers()),
                "ambiguous": sorted(self._ambiguous_server_ids_set()),
                "unresolved": sorted(self._unresolved_add_candidates_map()),
                "handles": sorted(self._server_handles_map()),
                "add_calls": list(self.global_load_balancer.add_calls),
                "remove_calls": list(self.global_load_balancer.remove_calls),
            }

    actors: list[Any] = []
    try:
        cfg = SimpleNamespace(
            actor_rollout_ref=SimpleNamespace(
                rollout=SimpleNamespace(
                    name="vllm",
                    nnodes=1,
                    n_gpus_per_node=1,
                    tensor_model_parallel_size=1,
                    data_parallel_size=1,
                    pipeline_model_parallel_size=1,
                    disable_log_stats=True,
                    prometheus=SimpleNamespace(enable=False),
                    full_determinism=True,
                    disaggregation=SimpleNamespace(enabled=False),
                    trace=SimpleNamespace(enable_otel=False),
                    fault_tolerance=RolloutFaultToleranceConfig(
                        request_retry=RequestRetryConfig(
                            enabled=True,
                            max_retries=1,
                            initial_backoff_s=0.0,
                            max_backoff_s=0.0,
                            escalation_threshold=2,
                            escalation_cooldown_s=60.0,
                        )
                    ),
                ),
                model=SimpleNamespace(),
            )
        )
        srv_c1 = _PingableGenActor.remote(7)
        srv_c2 = _PingableGenActor.remote(7)
        srv_c3 = _PingableGenActor.remote(7)
        mgr = _R10LifecycleManager.create(config=cfg, load_balancer_cls=_UnwindInventoryFaultLB)
        actors.extend([srv_c1, srv_c2, srv_c3, mgr])

        ray.get(mgr.set_standalone_actor.remote(srv_c1), timeout=5.0)
        ray.get(mgr.arm_unwind_faults.remote(fail_remove_flag=fail_remove), timeout=5.0)
        with pytest.raises(ray.exceptions.RayTaskError, match="post-registration"):
            ray.get(mgr.init_standalone_pool.remote(start_rank=1), timeout=10.0)

        with pytest.raises(ray.exceptions.RayActorError):
            ray.get(srv_c1.ping.remote(), timeout=5.0)
        state = ray.get(mgr.inspect_state.remote(), timeout=5.0)
        assert state["routes"] == []
        assert state["unresolved"] == []
        assert state["handles"] == []

        if not fail_remove:
            assert state["ambiguous"] == []
        else:
            assert state["ambiguous"] == ["x"]
            # R9-02 protection stays intact when pre-add inventory is unavailable.
            add_before = state["add_calls"]
            remove_before = state["remove_calls"]
            ray.get(mgr.set_standalone_actor.remote(srv_c2), timeout=5.0)
            ray.get(mgr.arm_pre_inventory_fault.remote(), timeout=5.0)
            with pytest.raises(ray.exceptions.RayTaskError, match="already active or unresolved"):
                ray.get(mgr.init_standalone_pool.remote(start_rank=1), timeout=10.0)
            with pytest.raises(ray.exceptions.RayActorError):
                ray.get(srv_c2.ping.remote(), timeout=5.0)
            state_r9 = ray.get(mgr.inspect_state.remote(), timeout=5.0)
            assert state_r9["ambiguous"] == ["x"]
            assert state_r9["add_calls"] == add_before
            assert state_r9["remove_calls"] == remove_before

        # Authoritative empty inventory clears stale ambiguity automatically on retry.
        ray.get(mgr.set_standalone_actor.remote(srv_c3), timeout=5.0)
        assert ray.get(mgr.init_standalone_pool.remote(start_rank=1), timeout=10.0) == 1
        state_ok = ray.get(mgr.inspect_state.remote(), timeout=5.0)
        assert state_ok["routes"] == ["x"]
        assert state_ok["ambiguous"] == []
        assert state_ok["unresolved"] == []

        client = _R10LifecycleManager.build_client(mgr, cfg)
        out = _run_with_watchdog(client.generate("r10-retry", prompt_ids=[1], sampling_params={}))
        assert out.token_ids == [7]
        _poll_until(
            lambda: ray.get(mgr.get_total_inflight.remote(), timeout=5.0) == 0,
            desc="r10 standalone pool drain",
        )
    finally:
        _kill_actors(actors)


def test_cr_arch4_escalation_carries_verified_server_identity(ray_session):
    """Escalation payload preserves the failing actor identity across address reassignment."""
    tracker = TransientFailureTracker(escalation_threshold=1, escalation_cooldown_s=0.0)
    try:
        esc_default = tracker.record_failure("addr-default", "TimeoutError")
        assert esc_default is not None
        assert esc_default.server_identity is None
        esc_with_id = tracker.record_failure("addr-a", "TimeoutError", server_identity="ray:abc123")
        assert esc_with_id is not None
        assert esc_with_id.server_identity == "ray:abc123"
    finally:
        tracker.close()

    @ray.remote(num_cpus=0)
    class _DummyActor:
        pass

    class _IdentityCallbackManager(LLMServerManager):
        rollout_replica_class = SimpleNamespace

        def install_gated_callback(self) -> None:
            self._esc_entered = asyncio.Event()
            self._esc_gate = asyncio.Event()
            self._esc_observed: list[tuple[str, str | None, str | None]] = []

            async def _cb(esc: TransientFailureEscalation) -> None:
                self._esc_entered.set()
                await self._esc_gate.wait()
                cur_handle = self._server_handles_map().get(esc.server_id)
                cur_identity = server_identity(cur_handle) if cur_handle is not None else None
                self._esc_observed.append((esc.server_id, esc.server_identity, cur_identity))

            self.set_transient_escalation_callback(_cb)

        def is_esc_entered(self) -> bool:
            return self._esc_entered.is_set()

        def release_esc_gate(self) -> None:
            self._esc_gate.set()

        def get_esc_observed(self) -> list[tuple[str, str | None, str | None]]:
            return list(self._esc_observed)

    actors: list[Any] = []
    try:
        cfg = _make_config(retry_cfg=RequestRetryConfig(enabled=True, escalation_threshold=2, escalation_cooldown_s=60))
        srv_a = _DummyActor.remote()
        srv_b = _DummyActor.remote()
        mgr = _IdentityCallbackManager.create(config=cfg)
        actors.extend([srv_a, srv_b, mgr])
        id_a = server_identity(srv_a)
        id_b = server_identity(srv_b)
        assert id_a != id_b

        ray.get(mgr.install_gated_callback.remote(), timeout=5.0)
        ray.get(mgr.add_servers.remote({"x": srv_a}), timeout=10.0)
        assert ray.get(mgr.report_transient_failure.remote("x", "Aerr0", "ra0", id_a), timeout=5.0) is None
        esc_sync = ray.get(mgr.report_transient_failure.remote("x", "Aerr1", "ra1", id_a), timeout=5.0)
        assert esc_sync is not None
        assert esc_sync.server_identity == id_a

        _poll_until(
            lambda: ray.get(mgr.is_esc_entered.remote(), timeout=5.0),
            desc="async escalation callback entered and suspended",
        )
        # Reassign x to B before the queued/suspended callback finishes executing.
        ray.get(mgr.add_servers.remote({"x": srv_b}), timeout=10.0)
        ray.get(mgr.release_esc_gate.remote(), timeout=5.0)

        observed = _poll_until(
            lambda: obs if (obs := ray.get(mgr.get_esc_observed.remote(), timeout=5.0)) else None,
            desc="async escalation callback observed reassigned handle",
        )
        assert observed == [("x", id_a, id_b)]
    finally:
        _kill_actors(actors)


def test_r2_09_failing_plugin_does_not_retire_tracker_state():
    """Tracker state must stay intact if plugin add_servers/remove_servers raises."""
    tracker = TransientFailureTracker(escalation_threshold=5, escalation_cooldown_s=60.0)
    try:
        tracker.record_failure("addr-x", "TimeoutError")
        manager = LLMServerManager.__new__(LLMServerManager)
        manager._transient_failure_tracker = tracker
        manager._tracked_server_handles = {"addr-x": object()}

        class _FailingLB:
            def add_servers(self, servers):
                raise RuntimeError("add failed")

            def remove_servers(self, server_ids):
                raise RuntimeError("remove failed")

        manager.global_load_balancer = _FailingLB()
        with pytest.raises(RuntimeError, match="remove failed"):
            asyncio.run(manager.remove_servers(["addr-x"]))
        assert tracker.get_failure_count("addr-x") == 1

        with pytest.raises(RuntimeError, match="add failed"):
            asyncio.run(manager.add_servers({"addr-x": object()}))
        assert tracker.get_failure_count("addr-x") == 1
    finally:
        tracker.close()


def test_r2_05_sync_pre_dispatch_type_error_releases_lease(ray_session):
    """Synchronous pre-dispatch failure (e.g. unexpected kwarg) must release lease once."""

    @ray.remote(num_cpus=0)
    class _StrictServer:
        def __init__(self):
            self.calls = 0

        async def generate(
            self,
            request_id,
            prompt_ids,
            sampling_params,
            image_data=None,
            video_data=None,
            session_id=None,
        ):
            self.calls += 1
            return TokenOutput(token_ids=[1], stop_reason="completed", extra_fields={"global_steps": 1})

        def get_calls(self):
            return self.calls

    actors: list[Any] = []
    try:
        retry_cfg = RequestRetryConfig(enabled=True, max_retries=1, initial_backoff_s=0.0, max_backoff_s=0.0)
        cfg = _make_config(retry_cfg=retry_cfg)
        srv = _StrictServer.remote()
        actors.append(srv)
        manager = _make_stub_manager_cls().create(config=cfg)
        actors.append(manager)
        client = LLMServerManager.build_client(manager, cfg)
        ray.get(srv.get_calls.remote(), timeout=10.0)
        ray.get(manager.add_servers.remote({"addr-a": srv}), timeout=10.0)

        with pytest.raises(TypeError, match="bogus_kw"):
            _run_with_watchdog(client.generate("pre-fail", prompt_ids=[1], sampling_params={}, bogus_kw=True))

        assert ray.get(srv.get_calls.remote(), timeout=5.0) == 0
        _poll_until(lambda: ray.get(manager.get_total_inflight.remote(), timeout=5.0) == 0, desc="pre-dispatch release")
    finally:
        _kill_actors(actors)


def test_r3_09_backward_compatible_client_hook_overrides():
    """Subclasses overriding 1-arg _vllm_request_id, _acquire_server, and _release_server keep working."""

    class _CompatClient(LLMServerClient):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.acquires = 0
            self.releases = 0

        def _vllm_request_id(self, request_id: str) -> str:
            return f"custom-{request_id}"

        async def _acquire_server(self, request_id: str, **extra):
            self.acquires += 1
            return await super()._acquire_server(request_id, **extra)

        def _release_server(self, server_id: str, request_id: str | None = None) -> None:
            self.releases += 1
            super()._release_server(server_id, request_id=request_id)

    attempts = 0

    async def fail_first_only(name, kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionResetError("blip")
        return _ok_output(name)

    srv_a = _FakeServer("addr-a", fail_first_only)
    manager = _FakeManager({"addr-a": srv_a})

    # Disabled path
    cfg_off = _make_config(full_determinism=True, retry_cfg=RequestRetryConfig(enabled=False))
    client_off = _CompatClient(config=cfg_off, load_balancer_handle=manager)
    with pytest.raises(ConnectionResetError):
        _run_with_watchdog(client_off.generate("r0", prompt_ids=[1], sampling_params={}))
    assert srv_a.calls[0]["request_id"] == "custom-r0"
    assert (client_off.acquires, client_off.releases) == (1, 1)

    # Enabled retry path (attempt 0 + retry 1)
    attempts = 0
    srv_a.calls.clear()
    cfg_on = _make_config(
        full_determinism=True,
        retry_cfg=RequestRetryConfig(enabled=True, max_retries=1, initial_backoff_s=0.0, max_backoff_s=0.0),
    )
    client_on = _CompatClient(config=cfg_on, load_balancer_handle=manager)
    out = _run_with_watchdog(client_on.generate("r1", prompt_ids=[1], sampling_params={}))
    assert out.extra_fields["server"] == "addr-a"
    assert [c["request_id"] for c in srv_a.calls] == ["custom-r1", "custom-r1__retry1"]
    assert all(c["session_id"] == "r1" for c in srv_a.calls)
    assert (client_on.acquires, client_on.releases) == (2, 2)
    assert manager.lb.get_total_inflight() == 0


def test_r4_04_fixed_keyword_acquire_server_override_omits_exclude_addresses(ray_session):
    """Subclasses overriding _acquire_server with the 6 fixed kwargs (no **extra) must not raise TypeError."""

    class _StrictAcquireClient(LLMServerClient):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.acquires = 0

        async def _acquire_server(
            self,
            request_id,
            *,
            prompt_ids,
            sampling_params,
            image_data,
            video_data,
            audio_data,
            mm_processor_kwargs,
        ):
            self.acquires += 1
            return await super()._acquire_server(
                request_id,
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                image_data=image_data,
                video_data=video_data,
                audio_data=audio_data,
                mm_processor_kwargs=mm_processor_kwargs,
            )

    # Local fake server control
    local_attempts = 0

    async def local_flaky(name, kwargs):
        nonlocal local_attempts
        local_attempts += 1
        if local_attempts == 1:
            raise ConnectionResetError("first local reset")
        return _ok_output(name)

    srv_local = _FakeServer("addr-local", local_flaky)
    fake_mgr = _FakeManager({"addr-local": srv_local})
    retry_cfg = RequestRetryConfig(enabled=True, max_retries=1, initial_backoff_s=0.0, max_backoff_s=0.0)
    cfg = _make_config(full_determinism=True, retry_cfg=retry_cfg)
    local_client = _StrictAcquireClient(config=cfg, load_balancer_handle=fake_mgr)
    local_out = _run_with_watchdog(local_client.generate("strict-local", prompt_ids=[1], sampling_params={}))
    assert local_out.extra_fields["server"] == "addr-local"
    assert local_client.acquires == 2
    assert fake_mgr.lb.get_total_inflight() == 0

    # Real local Ray actor control
    @ray.remote(num_cpus=0)
    class _ResetOnceServer:
        def __init__(self):
            self.ids: list[str] = []

        async def generate(self, request_id, **kwargs):
            self.ids.append(request_id)
            if len(self.ids) == 1:
                raise ConnectionResetError("first ray reset")
            return TokenOutput(token_ids=[6], stop_reason="completed", extra_fields={"global_steps": 1})

        def get_ids(self):
            return list(self.ids)

    actors: list[Any] = []
    try:
        srv = _ResetOnceServer.remote()
        actors.append(srv)
        manager = _make_stub_manager_cls().create(config=cfg)
        actors.append(manager)
        ray.get(manager.add_servers.remote({"addr-a": srv}), timeout=10.0)
        ray_client = LLMServerManager.build_client(manager, cfg, client_cls=_StrictAcquireClient)
        out = _run_with_watchdog(ray_client.generate("strict-ray", prompt_ids=[1], sampling_params={}))
        assert out.token_ids == [6]
        assert ray_client.acquires == 2
        assert ray.get(srv.get_ids.remote(), timeout=5.0) == ["strict-ray", "strict-ray__retry1"]
        _poll_until(lambda: ray.get(manager.get_total_inflight.remote(), timeout=5.0) == 0, desc="strict ray drain")
    finally:
        _kill_actors(actors)


def test_r4_05_fully_async_resume_resets_retry_budget_per_segment(ray_session):
    """FullyAsyncLLMServerClient gets a fresh 1 + max_retries budget per resumed segment."""

    @ray.remote(num_cpus=0)
    class _SegmentServer:
        def __init__(self):
            self.ids: list[str] = []
            self.step = 0

        async def generate(self, request_id, **kwargs):
            self.ids.append(request_id)
            self.step += 1
            if self.step in (1, 3):
                raise ConnectionResetError(f"reset step {self.step}")
            if self.step == 2:
                return TokenOutput(token_ids=[2], stop_reason="aborted", extra_fields={"global_steps": 1})
            return TokenOutput(token_ids=[4], stop_reason="completed", extra_fields={"global_steps": 1})

        def get_ids(self):
            return list(self.ids)

    actors: list[Any] = []
    try:
        retry_cfg = RequestRetryConfig(enabled=True, max_retries=1, initial_backoff_s=0.0, max_backoff_s=0.0)
        cfg = _make_config(full_determinism=True, retry_cfg=retry_cfg)
        srv = _SegmentServer.remote()
        actors.append(srv)
        manager = _make_stub_manager_cls().create(config=cfg)
        actors.append(manager)
        ray.get(manager.add_servers.remote({"addr-a": srv}), timeout=10.0)
        client = LLMServerManager.build_client(manager, cfg, client_cls=FullyAsyncLLMServerClient)

        out = _run_with_watchdog(client.generate("logical", prompt_ids=[10], sampling_params={}))
        assert out.token_ids == [2, 4]
        assert ray.get(srv.get_ids.remote(), timeout=5.0) == [
            "logical",
            "logical__retry1",
            "logical",
            "logical__retry1",
        ]
        _poll_until(
            lambda: (
                ray.get(manager.get_total_inflight.remote(), timeout=5.0) == 0
                and ray.get(manager.get_transient_failure_status.remote(), timeout=5.0)["replicas"].get("addr-a", 0)
                == 2
            ),
            desc="fully async per-segment reports and drain",
        )
    finally:
        _kill_actors(actors)


def test_r2_07_server_fatal_timeout_status_400_vetoed(ray_session):
    """Server-raised TimeoutError carrying status=400 must fail fast with zero retry/report."""

    @ray.remote(num_cpus=0)
    class _FatalTimeoutServer:
        async def generate(self, **kwargs):
            class _FatalTimeout(TimeoutError):
                status = 400

            raise _FatalTimeout("bad request timed out")

    @ray.remote(num_cpus=0)
    class _HealthyServer:
        def __init__(self):
            self.calls = 0

        async def generate(self, **kwargs):
            self.calls += 1
            return TokenOutput(token_ids=[9], stop_reason="completed", extra_fields={"global_steps": 1})

        def get_calls(self):
            return self.calls

    actors: list[Any] = []
    try:
        retry_cfg = RequestRetryConfig(enabled=True, max_retries=1, initial_backoff_s=0.0, max_backoff_s=0.0)
        cfg = _make_config(retry_cfg=retry_cfg)
        srv_a = _FatalTimeoutServer.remote()
        actors.append(srv_a)
        srv_b = _HealthyServer.remote()
        actors.append(srv_b)
        manager = _make_stub_manager_cls().create(config=cfg)
        actors.append(manager)
        client = LLMServerManager.build_client(manager, cfg)

        ray.get(srv_b.get_calls.remote(), timeout=10.0)
        ray.get(manager.add_servers.remote({"addr-a": srv_a}), timeout=10.0)
        sid, _ = ray.get(manager.acquire_server.remote("fatal-to"), timeout=5.0)
        assert sid == "addr-a"
        ray.get(manager.release_server.remote(sid, "fatal-to"), timeout=5.0)
        ray.get(manager.add_servers.remote({"addr-b": srv_b}), timeout=10.0)

        with pytest.raises(ray.exceptions.RayTaskError, match="bad request timed out"):
            _run_with_watchdog(client.generate("fatal-to", prompt_ids=[1], sampling_params={}))

        assert ray.get(srv_b.get_calls.remote(), timeout=5.0) == 0
        _poll_until(lambda: ray.get(manager.get_total_inflight.remote(), timeout=5.0) == 0, desc="fatal-to release")
        assert ray.get(manager.get_transient_failure_status.remote(), timeout=5.0)["replicas"] == {}
    finally:
        _kill_actors(actors)


def test_f03_post_reserve_plugin_type_error_does_not_double_acquire(ray_session):
    """A plugin TypeError mentioning exclude_addresses after reserving must propagate without retry."""

    @ray.remote(num_cpus=0)
    class _ResetOnceServer:
        async def generate(self, **kwargs):
            raise ConnectionResetError("reset")

    class _FaultyPluginBalancer(GlobalRequestLoadBalancer):
        def __init__(self, servers, max_cache_size=10000):
            super().__init__(servers=servers, max_cache_size=max_cache_size)
            self.calls = 0

        def acquire_server(self, request_id: str, exclude_addresses=frozenset(), **extra):
            self.calls += 1
            result = super().acquire_server(request_id, exclude_addresses=exclude_addresses)
            if exclude_addresses:
                raise TypeError("internal plugin error handling exclude_addresses")
            return result

        def get_status(self):
            return {**super().get_status(), "calls": self.calls}

    actors: list[Any] = []
    try:
        srv = _ResetOnceServer.remote()
        actors.append(srv)
        retry_cfg = RequestRetryConfig(enabled=True, max_retries=2, initial_backoff_s=0.0, max_backoff_s=0.0)
        cfg = _make_config(retry_cfg=retry_cfg)
        manager = _make_stub_manager_cls().create(config=cfg, load_balancer_cls=_FaultyPluginBalancer)
        actors.append(manager)
        client = LLMServerManager.build_client(manager, cfg)
        ray.get(manager.add_servers.remote({"addr-a": srv}), timeout=10.0)
        with pytest.raises(ray.exceptions.RayTaskError, match="internal plugin error handling exclude_addresses"):
            _run_with_watchdog(client.generate("plugin-err", prompt_ids=[1], sampling_params={}))
        status = ray.get(manager.get_status.remote(), timeout=5.0)
        assert status["calls"] == 2
    finally:
        _kill_actors(actors)


def test_f03_uninspectable_and_positional_only_and_missing_acquire_server():
    class _UninspectableAcquire:
        @property
        def __signature__(self):
            raise ValueError("no signature")

        def __call__(self, request_id):
            return ("srv", "handle")

    class _UninspectableBalancer:
        def __init__(self, servers, max_cache_size=10000):
            self.acquire_server = _UninspectableAcquire()

        def require_release_fields(self):
            return []

    cfg = _make_config()  # retry disabled
    manager = LLMServerManager.__new__(LLMServerManager)
    manager.rollout_config = cfg.actor_rollout_ref.rollout
    manager._router_config = None
    manager._load_balancer_cls = _UninspectableBalancer
    manager._transient_failure_tracker = None
    asyncio.run(manager._init_global_load_balancer())
    assert manager._acquire_takes_exclude_addresses is None
    assert asyncio.run(manager.supports_exclude_addresses()) is False

    def _pos_only(request_id, exclude_addresses=frozenset(), /):
        return request_id, exclude_addresses

    def _pos_only_with_kwargs(request_id, exclude_addresses=None, /, **kw):
        return request_id, exclude_addresses, kw

    assert callable_accepts_kwarg(_pos_only, "exclude_addresses") is False
    assert callable_accepts_kwarg(_pos_only_with_kwargs, "exclude_addresses") is False

    class _MissingAcquireBalancer:
        def __init__(self, servers, max_cache_size=10000):
            pass

        def require_release_fields(self):
            return []

    manager_enabled = LLMServerManager.__new__(LLMServerManager)
    manager_enabled.rollout_config = _make_config(retry_cfg=RequestRetryConfig(enabled=True)).actor_rollout_ref.rollout
    manager_enabled._router_config = None
    manager_enabled._load_balancer_cls = _MissingAcquireBalancer
    manager_enabled._transient_failure_tracker = TransientFailureTracker()
    try:
        with pytest.raises(TypeError, match="must implement callable acquire_server"):
            asyncio.run(manager_enabled._init_global_load_balancer())
    finally:
        manager_enabled._transient_failure_tracker.close()

    manager.global_load_balancer = SimpleNamespace()
    manager._acquire_takes_exclude_addresses = None
    with pytest.raises(TypeError, match="must implement callable acquire_server"):
        asyncio.run(manager.acquire_server("req-missing"))
    with pytest.raises(TypeError, match="must implement callable acquire_server"):
        asyncio.run(manager.supports_exclude_addresses())


def test_f06_blocking_callback_does_not_stall_manager_acquire(ray_session):
    """A blocking sync callback must run off the manager actor event loop."""

    @ray.remote(num_cpus=0)
    class _DummyServer:
        pass

    @ray.remote(num_cpus=0)
    class _HookGate:
        def __init__(self):
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def enter_and_wait(self):
            self.entered.set()
            await self.release.wait()

        async def wait_entered(self):
            await self.entered.wait()

        def open(self):
            self.release.set()

    actors: list[Any] = []
    try:
        gate = _HookGate.remote()
        actors.append(gate)

        def gated_sync_callback(esc: TransientFailureEscalation) -> None:
            ray.get(gate.enter_and_wait.remote(), timeout=5.0)

        retry_cfg = RequestRetryConfig(enabled=True, escalation_threshold=1, escalation_cooldown_s=0.0)
        cfg = _make_config(retry_cfg=retry_cfg)
        srv = _DummyServer.remote()
        actors.append(srv)
        manager = _make_stub_manager_cls().create(config=cfg, transient_escalation_callback=gated_sync_callback)
        actors.append(manager)
        ray.get(manager.add_servers.remote({"addr-a": srv}), timeout=10.0)
        ray.get(manager.report_transient_failure.remote("addr-a", "TimeoutError", "r1"), timeout=5.0)
        ray.get(gate.wait_entered.remote(), timeout=5.0)

        sid, _ = ray.get(manager.acquire_server.remote("unrelated"), timeout=2.0)
        assert sid == "addr-a"
        ray.get(manager.release_server.remote(sid, "unrelated"), timeout=2.0)
        assert ray.get(manager.get_transient_failure_status.remote(), timeout=5.0)["pending_callbacks"] == 1

        ray.get(gate.open.remote(), timeout=5.0)
        _poll_until(
            lambda: ray.get(manager.get_transient_failure_status.remote(), timeout=5.0)["pending_callbacks"] == 0,
            desc="sync callback drain",
        )
    finally:
        _kill_actors(actors)


def test_f07_remove_replace_and_late_unregistered_reports(ray_session):
    """Replacing a handle or removing a replica retires active escalation state; late reports are ignored."""

    @ray.remote(num_cpus=0)
    class _DummyServer:
        pass

    actors: list[Any] = []
    try:
        retry_cfg = RequestRetryConfig(enabled=True, escalation_threshold=2, escalation_cooldown_s=60.0)
        cfg = _make_config(retry_cfg=retry_cfg)
        srv_old = _DummyServer.remote()
        actors.append(srv_old)
        srv_new = _DummyServer.remote()
        actors.append(srv_new)
        manager = _make_stub_manager_cls().create(config=cfg)
        actors.append(manager)
        ray.get(manager.add_servers.remote({"addr-x": srv_old}), timeout=10.0)
        assert ray.get(manager.report_transient_failure.remote("addr-x", "TimeoutError"), timeout=5.0) is None
        ray.get(manager.add_servers.remote({"addr-x": srv_new}), timeout=10.0)
        assert ray.get(manager.report_transient_failure.remote("addr-x", "TimeoutError"), timeout=5.0) is None

        ray.get(manager.remove_servers.remote(["addr-x"]), timeout=10.0)
        assert ray.get(manager.report_transient_failure.remote("addr-x", "TimeoutError"), timeout=5.0) is None
        assert ray.get(manager.report_transient_failure.remote("addr-never", "TimeoutError"), timeout=5.0) is None

        status = ray.get(manager.get_transient_failure_status.remote(), timeout=5.0)
        assert status["replicas"] == {}
        assert status["ignored_unregistered_reports"] == 2
    finally:
        _kill_actors(actors)


def test_standalone_teacher_router_retries_with_exclude_addresses(ray_session):
    """Standalone get_router_handle works cleanly with an explicit enabled teacher retry policy."""

    @ray.remote(num_cpus=0)
    class _TeacherServer:
        def __init__(self, name: str, fail: bool):
            self.name = name
            self.fail = fail
            self.calls = 0

        async def generate(self, **kwargs):
            self.calls += 1
            if self.fail:
                raise ConnectionResetError(f"{self.name} reset")
            return TokenOutput(token_ids=[5], stop_reason="completed", extra_fields={"server": self.name})

        def get_calls(self):
            return self.calls

    actors: list[Any] = []
    try:
        srv_a = _TeacherServer.remote("t-a", True)
        actors.append(srv_a)
        srv_b = _TeacherServer.remote("t-b", False)
        actors.append(srv_b)
        lb = get_router_handle(servers={"t-a": srv_a})
        actors.append(lb)
        sid, _ = ray.get(lb.acquire_server.remote("teach-req"), timeout=5.0)
        assert sid == "t-a"
        ray.get(lb.release_server.remote(sid, "teach-req"), timeout=5.0)
        ray.get(lb.add_servers.remote({"t-b": srv_b}), timeout=10.0)

        student_off = _make_config(retry_cfg=RequestRetryConfig(enabled=False))
        teacher_on = RequestRetryConfig(enabled=True, max_retries=1, initial_backoff_s=0.0, max_backoff_s=0.0)
        client = LLMServerClient(config=student_off, load_balancer_handle=lb, request_retry_config=teacher_on)
        out = _run_with_watchdog(client.generate("teach-req", prompt_ids=[1], sampling_params={}))
        assert out.extra_fields["server"] == "t-b"
        assert ray.get(srv_a.get_calls.remote(), timeout=5.0) == 1
        assert ray.get(srv_b.get_calls.remote(), timeout=5.0) == 1
        _poll_until(lambda: ray.get(lb.get_total_inflight.remote(), timeout=5.0) == 0, desc="teacher router drain")
    finally:
        _kill_actors(actors)


def test_end_to_end_local_ray_reroute_and_escalation(ray_session):
    """Deterministic A->B reroute, cooldown suppression, and server-raised TimeoutError escalation."""

    @ray.remote(num_cpus=0)
    class _EscalationRecorder:
        def __init__(self):
            self.events: list[TransientFailureEscalation] = []

        def record(self, event: TransientFailureEscalation) -> None:
            self.events.append(event)

        def get_events(self) -> list[TransientFailureEscalation]:
            return list(self.events)

    @ray.remote(num_cpus=0)
    class _FaultyServer:
        def __init__(self, name: str, mode: str):
            self.name = name
            self.mode = mode
            self.calls = 0

        async def generate(self, **kwargs):
            self.calls += 1
            if self.mode == "reset":
                raise ConnectionResetError(f"{self.name} reset")
            if self.mode == "timeout":
                raise TimeoutError(f"{self.name} server timed out")
            return TokenOutput(
                token_ids=[42],
                log_probs=[-0.05],
                stop_reason="completed",
                extra_fields={"global_steps": 12, "server": self.name},
            )

        def get_calls(self) -> int:
            return self.calls

    retry_cfg = RequestRetryConfig(
        enabled=True,
        max_retries=2,
        initial_backoff_s=0.0,
        max_backoff_s=0.0,
        escalation_window_s=60.0,
        escalation_threshold=2,
        escalation_cooldown_s=60.0,
    )
    cfg = _make_config(retry_cfg=retry_cfg)

    actors: list[Any] = []
    try:
        recorder = _EscalationRecorder.remote()
        actors.append(recorder)
        srv_a = _FaultyServer.remote("addr-a", "reset")
        actors.append(srv_a)
        srv_b = _FaultyServer.remote("addr-b", "ok")
        actors.append(srv_b)
        srv_timeout = _FaultyServer.remote("addr-t", "timeout")
        actors.append(srv_timeout)

        def on_esc(esc: TransientFailureEscalation) -> None:
            recorder.record.remote(esc)

        manager = _make_stub_manager_cls().create(config=cfg, transient_escalation_callback=on_esc)
        actors.append(manager)
        client = LLMServerManager.build_client(manager, cfg)
        ray.get([recorder.get_events.remote(), srv_a.get_calls.remote(), srv_b.get_calls.remote()], timeout=10.0)
        ray.get(srv_timeout.get_calls.remote(), timeout=10.0)

        ray.get(manager.add_servers.remote({"addr-a": srv_a}), timeout=10.0)
        for rid in ("ray-req-1", "ray-req-2"):
            sid, _ = ray.get(manager.acquire_server.remote(rid), timeout=5.0)
            assert sid == "addr-a"
            ray.get(manager.release_server.remote(sid, rid), timeout=5.0)
        ray.get(manager.add_servers.remote({"addr-b": srv_b}), timeout=10.0)

        out1 = _run_with_watchdog(client.generate("ray-req-1", prompt_ids=[1, 2], sampling_params={}))
        out2 = _run_with_watchdog(client.generate("ray-req-2", prompt_ids=[3, 4], sampling_params={}))
        assert out1.extra_fields["server"] == "addr-b"
        assert out2.extra_fields["server"] == "addr-b"
        assert ray.get(srv_a.get_calls.remote(), timeout=5.0) == 2
        assert ray.get(srv_b.get_calls.remote(), timeout=5.0) == 2

        _poll_until(
            lambda: (
                ray.get(manager.get_transient_failure_status.remote(), timeout=5.0)["total_escalations"].get(
                    "addr-a", 0
                )
                == 1
            ),
            desc="addr-a escalation",
        )

        ray.get(manager.remove_servers.remote(["addr-b"]), timeout=10.0)
        with pytest.raises(ray.exceptions.RayTaskError, match="addr-a reset"):
            _run_with_watchdog(client.generate("ray-cooldown-a", prompt_ids=[6], sampling_params={}))
        ray.get(manager.add_servers.remote({"addr-t": srv_timeout}), timeout=10.0)
        ray.get(manager.remove_servers.remote(["addr-a"]), timeout=10.0)

        with pytest.raises(ray.exceptions.RayTaskError, match="addr-t server timed out"):
            _run_with_watchdog(client.generate("ray-timeout", prompt_ids=[7], sampling_params={}))

        _poll_until(
            lambda: ray.get(manager.get_total_inflight.remote(), timeout=5.0) == 0,
            desc="final inflight drain",
        )
        final_status = _poll_until(
            lambda: (
                s
                if (s := ray.get(manager.get_transient_failure_status.remote(), timeout=5.0))["total_escalations"].get(
                    "addr-t", 0
                )
                == 1
                and s["replicas"].get("addr-t", 0) == 3
                else None
            ),
            desc="addr-t escalation and count",
        )
        assert final_status["total_escalations"] == {"addr-a": 1, "addr-t": 1}

        events = _poll_until(
            lambda: ev if len(ev := ray.get(recorder.get_events.remote(), timeout=5.0)) >= 2 else None,
            desc="both escalation events",
        )
        assert len(events) == 2
        by_server = {e.server_id: e for e in events}
        assert set(by_server) == {"addr-a", "addr-t"}
        assert by_server["addr-a"].last_error_class == "ConnectionResetError"
        assert by_server["addr-a"].server_identity == server_identity(srv_a)
        assert by_server["addr-t"].last_error_class == "TimeoutError"
        assert by_server["addr-t"].server_identity == server_identity(srv_timeout)
    finally:
        _kill_actors(actors)


def test_legacy_custom_balancer_without_exclude_addresses_survives_retry(ray_session):
    @ray.remote(num_cpus=0)
    class _FlakyServer:
        def __init__(self):
            self.calls = 0

        async def generate(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise ConnectionResetError("first blip")
            return TokenOutput(token_ids=[9], stop_reason="completed", extra_fields={"global_steps": 1})

    class _LegacyBalancer(GlobalRequestLoadBalancer):
        def acquire_server(self, request_id: str):
            return super().acquire_server(request_id)

        def release_server(self, server_id: str):
            return super().release_server(server_id)

    actors: list[Any] = []
    try:
        retry_cfg = RequestRetryConfig(enabled=True, max_retries=2, initial_backoff_s=0.0, max_backoff_s=0.0)
        cfg = _make_config(retry_cfg=retry_cfg)
        srv = _FlakyServer.remote()
        actors.append(srv)
        manager = _make_stub_manager_cls().create(config=cfg, load_balancer_cls=_LegacyBalancer)
        actors.append(manager)
        client = LLMServerManager.build_client(manager, cfg)
        ray.get(manager.add_servers.remote({"addr-legacy": srv}), timeout=10.0)
        assert ray.get(manager.supports_exclude_addresses.remote(), timeout=5.0) is False
        out = _run_with_watchdog(client.generate("req-legacy", prompt_ids=[1], sampling_params={}))
        assert out.token_ids == [9]
        _poll_until(
            lambda: ray.get(manager.get_total_inflight.remote(), timeout=5.0) == 0,
            desc="legacy inflight drain",
        )
    finally:
        _kill_actors(actors)


# ── Scenario 8: Independent teacher retry config & strict validation ──────────


def test_f08_teacher_clients_do_not_inherit_student_retry_policy():
    def _make_teacher_mgr(student_enabled: bool, teacher_enabled: bool | None):
        student_cfg = _make_config(retry_cfg=RequestRetryConfig(enabled=student_enabled))
        mgr = MultiTeacherModelManager.__new__(MultiTeacherModelManager)
        mgr.config = student_cfg
        if teacher_enabled is None:
            teacher_sub = SimpleNamespace(load_balancer_handle=None)
        else:
            teacher_sub = SimpleNamespace(
                load_balancer_handle=None,
                teacher_model_config=SimpleNamespace(
                    inference=SimpleNamespace(
                        fault_tolerance=RolloutFaultToleranceConfig(
                            request_retry=RequestRetryConfig(enabled=teacher_enabled)
                        )
                    )
                ),
            )
        mgr.teacher_model_managers = {"teacher": teacher_sub}
        return mgr.get_client()["teacher"]

    assert _make_teacher_mgr(student_enabled=True, teacher_enabled=False)._request_retry_policy() is None
    assert _make_teacher_mgr(student_enabled=False, teacher_enabled=True)._request_retry_policy() is not None
    assert _make_teacher_mgr(student_enabled=True, teacher_enabled=None)._request_retry_policy() is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"enabled": "false"},
        {"enabled": "true"},
        {"enabled": None},
        {"prefer_healthy_replica": "false"},
        {"prefer_healthy_replica": None},
        {"max_retries": -1},
        {"max_retries": True},
        {"initial_backoff_s": -0.1},
        {"initial_backoff_s": True},
        {"initial_backoff_s": 2.0, "max_backoff_s": 1.0},
        {"max_backoff_s": True},
        {"backoff_multiplier": 0.5},
        {"backoff_multiplier": True},
        {"escalation_window_s": 0.0},
        {"escalation_window_s": True},
        {"escalation_threshold": 0},
        {"escalation_threshold": False},
        {"escalation_cooldown_s": -1.0},
        {"escalation_cooldown_s": True},
    ],
)
def test_request_retry_config_and_policy_strict_validation(kwargs):
    with pytest.raises(ValueError):
        RequestRetryConfig(**kwargs)
    raw = {"enabled": True, **kwargs}
    with pytest.raises(ValueError):
        RequestRetryPolicy.from_config(OmegaConf.create(raw))


def test_f04_quoted_false_in_struct_omegaconf_is_rejected():
    cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "name": "vllm",
                    "fault_tolerance": {
                        "_target_": "verl.workers.config.RolloutFaultToleranceConfig",
                        "request_retry": {
                            "_target_": "verl.workers.config.RequestRetryConfig",
                            "enabled": "false",
                        },
                    },
                },
                "model": {},
            }
        }
    )
    OmegaConf.set_struct(cfg.actor_rollout_ref.rollout, True)
    client = LLMServerClient(config=cfg, load_balancer_handle=None)
    with pytest.raises(ValueError, match="enabled must be a boolean"):
        client._request_retry_policy()
    from hydra.errors import InstantiationException

    with pytest.raises(InstantiationException, match="enabled must be a boolean"):
        omega_conf_to_dataclass(cfg.actor_rollout_ref.rollout.fault_tolerance)


def test_rollout_yaml_loads_fault_tolerance_request_retry_defaults():
    yaml_path = Path(__file__).resolve().parents[3] / "verl/trainer/config/rollout/rollout.yaml"
    cfg = OmegaConf.load(yaml_path)
    cfg.name = "vllm"
    ft_cfg = omega_conf_to_dataclass(cfg.fault_tolerance)
    assert isinstance(ft_cfg, RolloutFaultToleranceConfig)
    assert isinstance(ft_cfg.request_retry, RequestRetryConfig)
    assert ft_cfg.request_retry.enabled is False
    assert ft_cfg.request_retry.max_retries == 2
    assert not hasattr(ft_cfg.request_retry, "attempt_timeout_s")
    assert ft_cfg.request_retry.prefer_healthy_replica is True

    rollout_cfg = RolloutConfig(
        name="vllm",
        fault_tolerance={"request_retry": {"enabled": True, "max_retries": 4}},
    )
    assert rollout_cfg.fault_tolerance.request_retry.enabled is True
    assert rollout_cfg.fault_tolerance.request_retry.max_retries == 4
