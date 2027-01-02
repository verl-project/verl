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
"""Async metadata-only HTTP JSON adapter for external decision-only routers.

Loadable via the existing ``rollout.router_config_path`` YAML hook::

    router_class: verl.workers.rollout.external_router_adapter.ExternalDecisionRouterAdapter
    decision_url: http://127.0.0.1:8080/decide
    sync_endpoints_url: http://127.0.0.1:8080/sync_endpoints
    timeout_ms: 50
    fallback_policy: local

All remote requests carry scheduling metadata only (never prompt token arrays,
multimodal payloads, tensors, or Ray handles), and are executed asynchronously
so the hosting ``LLMServerManager`` event loop is never blocked.
"""

from __future__ import annotations

import asyncio
import contextvars
import http.client
import inspect
import ipaddress
import json
import logging
import math
import os
import socket
import sys
import threading
import time
import urllib.parse
import weakref
from collections.abc import Awaitable, Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Any

from verl.workers.rollout.service_contracts import (
    EndpointState,
    PoolSnapshot,
    RoutingDecision,
    RoutingRequest,
)

if TYPE_CHECKING:
    from verl.workers.rollout.router import PDGlobalLoadBalancer

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_URLLIB_READ_CHUNK_SIZE = 4096
_MAX_RESPONSE_BYTES = 1 * 1024 * 1024
_MAX_CHUNK_LINE_BYTES = 65536
_MAX_TRAILER_BYTES = 65536
_MAX_DNS_WORKERS = 16
_DNS_LOCK = threading.Lock()
_DNS_COND = threading.Condition(_DNS_LOCK)
_DNS_JOB_QUEUE: dict[_SharedDnsLookup, None] = {}
_DNS_INFLIGHT: dict[tuple[Any, str, int, int], _SharedDnsLookup] = {}
_dns_worker_threads: list[threading.Thread] = []
_dns_idle_workers = 0
_dns_active_lookups = 0
_MAX_INTERRUPTED_VERSIONS = 64


def _reset_dns_pool_after_fork() -> None:
    """Reset DNS pool locks, counts, and registries in a forked child process."""
    global _DNS_LOCK, _DNS_COND, _DNS_JOB_QUEUE, _DNS_INFLIGHT
    global _dns_worker_threads, _dns_idle_workers, _dns_active_lookups
    _DNS_LOCK = threading.Lock()
    _DNS_COND = threading.Condition(_DNS_LOCK)
    _DNS_JOB_QUEUE = {}
    _DNS_INFLIGHT = {}
    _dns_worker_threads = []
    _dns_idle_workers = 0
    _dns_active_lookups = 0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_dns_pool_after_fork)
_HEX_BYTES = frozenset(b"0123456789abcdefABCDEF")
_AIOHTTP_REQUEST_DEADLINE: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "_verl_aiohttp_request_deadline", default=None
)


class _SyncLookupWaiter:
    __slots__ = ("event", "abandoned")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.abandoned = False


class _AsyncLookupWaiter:
    __slots__ = ("loop", "fut", "abandoned")

    def __init__(self, loop: asyncio.AbstractEventLoop, fut: asyncio.Future[list[tuple[Any, ...]]]) -> None:
        self.loop = loop
        self.fut = fut
        self.abandoned = False


class _SharedDnsLookup:
    __slots__ = (
        "key",
        "host",
        "port",
        "family",
        "started",
        "done",
        "cancelled_before_start",
        "infos",
        "error",
        "sync_waiters",
        "async_waiters",
    )

    def __init__(self, key: tuple[Any, str, int, int], host: str, port: int, family: int) -> None:
        self.key = key
        self.host = host
        self.port = port
        self.family = family
        self.started = False
        self.done = False
        self.cancelled_before_start = False
        self.infos: list[tuple[Any, ...]] | None = None
        self.error: BaseException | None = None
        self.sync_waiters: list[_SyncLookupWaiter] = []
        self.async_waiters: list[_AsyncLookupWaiter] = []


def _set_waiter_result(
    waiter: _AsyncLookupWaiter,
    infos: list[tuple[Any, ...]] | None,
    err: BaseException | None,
) -> None:
    with _DNS_LOCK:
        if waiter.abandoned or waiter.fut.done():
            return
    if err is not None:
        waiter.fut.set_exception(err)
    else:
        assert infos is not None
        waiter.fut.set_result(list(infos))


def _execute_dns_lookup_job(lookup: _SharedDnsLookup) -> None:
    global _dns_active_lookups
    infos: list[tuple[Any, ...]] | None = None
    err: BaseException | None = None
    try:
        infos = list(socket.getaddrinfo(lookup.host, lookup.port, lookup.family, socket.SOCK_STREAM))
    except BaseException as exc:
        err = exc
    finally:
        with _DNS_LOCK:
            _dns_active_lookups = max(0, _dns_active_lookups - 1)
            lookup.infos = infos
            lookup.error = err
            lookup.done = True
            if _DNS_INFLIGHT.get(lookup.key) is lookup:
                del _DNS_INFLIGHT[lookup.key]
            sync_waiters = list(lookup.sync_waiters)
            async_waiters = list(lookup.async_waiters)
            lookup.sync_waiters.clear()
            lookup.async_waiters.clear()
    for sw in sync_waiters:
        sw.event.set()
    for aw in async_waiters:
        with _DNS_LOCK:
            if aw.abandoned:
                continue
        try:
            aw.loop.call_soon_threadsafe(_set_waiter_result, aw, infos, err)
        except RuntimeError:
            with _DNS_LOCK:
                aw.abandoned = True


def _dns_worker_loop() -> None:
    global _dns_idle_workers, _dns_active_lookups
    while True:
        lookup: _SharedDnsLookup | None = None
        with _DNS_COND:
            _dns_idle_workers += 1
            while not _DNS_JOB_QUEUE:
                _DNS_COND.wait()
            _dns_idle_workers -= 1
            lookup = next(iter(_DNS_JOB_QUEUE))
            del _DNS_JOB_QUEUE[lookup]
            if lookup.cancelled_before_start:
                lookup = None
                continue
            lookup.started = True
            _dns_active_lookups += 1
        try:
            _execute_dns_lookup_job(lookup)
        finally:
            lookup = None


def _ensure_dns_worker_locked() -> None:
    if _dns_idle_workers >= len(_DNS_JOB_QUEUE) or len(_dns_worker_threads) >= _MAX_DNS_WORKERS:
        return
    idx = len(_dns_worker_threads)
    thread = threading.Thread(target=_dns_worker_loop, name=f"verl-router-dns-{idx}", daemon=True)
    _dns_worker_threads.append(thread)
    try:
        thread.start()
    except BaseException:
        _dns_worker_threads.pop()
        raise


def _get_or_enqueue_dns_lookup(
    key: tuple[Any, str, int, int],
    host: str,
    port: int,
    family: int,
    *,
    sync_waiter: _SyncLookupWaiter | None = None,
    async_waiter: _AsyncLookupWaiter | None = None,
) -> _SharedDnsLookup:
    with _DNS_COND:
        lookup = _DNS_INFLIGHT.get(key)
        is_new = lookup is None or lookup.done or lookup.cancelled_before_start
        if is_new:
            lookup = _SharedDnsLookup(key, host, port, family)
            _DNS_INFLIGHT[key] = lookup
        assert lookup is not None
        if sync_waiter is not None:
            lookup.sync_waiters.append(sync_waiter)
        if async_waiter is not None:
            lookup.async_waiters.append(async_waiter)
        if is_new:
            _DNS_JOB_QUEUE[lookup] = None
            try:
                _ensure_dns_worker_locked()
            except BaseException:
                lookup.cancelled_before_start = True
                _DNS_JOB_QUEUE.pop(lookup, None)
                if _DNS_INFLIGHT.get(key) is lookup:
                    del _DNS_INFLIGHT[key]
                if sync_waiter is not None and sync_waiter in lookup.sync_waiters:
                    lookup.sync_waiters.remove(sync_waiter)
                if async_waiter is not None and async_waiter in lookup.async_waiters:
                    lookup.async_waiters.remove(async_waiter)
                raise
            _DNS_COND.notify()
        return lookup


def _detach_dns_waiter(
    lookup: _SharedDnsLookup,
    *,
    sync_waiter: _SyncLookupWaiter | None = None,
    async_waiter: _AsyncLookupWaiter | None = None,
) -> None:
    with _DNS_LOCK:
        if sync_waiter is not None:
            sync_waiter.abandoned = True
            try:
                lookup.sync_waiters.remove(sync_waiter)
            except ValueError:
                pass
        if async_waiter is not None:
            async_waiter.abandoned = True
            try:
                lookup.async_waiters.remove(async_waiter)
            except ValueError:
                pass
        if not lookup.done and not lookup.sync_waiters and not lookup.async_waiters:
            if not lookup.started:
                lookup.cancelled_before_start = True
                _DNS_JOB_QUEUE.pop(lookup, None)
            if _DNS_INFLIGHT.get(lookup.key) is lookup:
                del _DNS_INFLIGHT[lookup.key]


def _resolve_ip_literal(
    host: str,
    port: int,
    deadline: float,
    family: int = socket.AF_UNSPEC,
    guard: _DeadlineSocketGuard | None = None,
) -> list[tuple[Any, ...]] | None:
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return None
    if (guard is not None and guard.expired) or time.monotonic() >= deadline:
        raise TimeoutError(f"External router request to {host}:{port} exceeded deadline")
    ip_family = socket.AF_INET6 if ip.version == 6 else socket.AF_INET
    if family not in (0, socket.AF_UNSPEC) and family != ip_family:
        raise socket.gaierror(socket.EAI_NONAME, f"Address family mismatch for {host}")
    if ip.version == 6:
        return [(socket.AF_INET6, socket.SOCK_STREAM, 0, "", (host, port, 0, 0))]
    return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (host, port))]


async def _resolve_host_with_deadline_async(
    host: str,
    port: int,
    deadline: float,
    family: int = socket.AF_UNSPEC,
    owner_key: Any = None,
) -> list[tuple[Any, ...]]:
    """Resolve ``host:port`` via fixed daemon workers with per-owner singleflight."""
    literal = _resolve_ip_literal(host, port, deadline, family=family)
    if literal is not None:
        return literal
    if time.monotonic() >= deadline:
        raise TimeoutError(f"External router DNS lookup for {host}:{port} exceeded deadline")

    loop = asyncio.get_running_loop()
    fut: asyncio.Future[list[tuple[Any, ...]]] = loop.create_future()
    waiter = _AsyncLookupWaiter(loop, fut)
    key = (owner_key if owner_key is not None else object(), host, port, family)
    try:
        lookup = _get_or_enqueue_dns_lookup(key, host, port, family, async_waiter=waiter)
    except BaseException:
        if not fut.done():
            fut.cancel()
        elif not fut.cancelled():
            fut.exception()
        raise
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"External router DNS lookup for {host}:{port} exceeded deadline")
        try:
            infos = await asyncio.wait_for(fut, timeout=remaining)
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise TimeoutError(f"External router DNS lookup for {host}:{port} exceeded deadline") from exc
        if time.monotonic() >= deadline:
            raise TimeoutError(f"External router DNS lookup for {host}:{port} exceeded deadline")
        if not infos:
            raise OSError(f"Failed to resolve {host}:{port}")
        return infos
    finally:
        _detach_dns_waiter(lookup, async_waiter=waiter)
        if not fut.done():
            fut.cancel()
        elif not fut.cancelled():
            fut.exception()


def _is_current_task_unwinding_cancel() -> bool:
    exc_type = sys.exc_info()[0]
    return exc_type is not None and issubclass(exc_type, asyncio.CancelledError)


def _is_task_cancelling(task: asyncio.Task[Any] | None, *, is_current: bool = False) -> bool:
    if task is None:
        return False
    cancelling = getattr(task, "cancelling", None)
    if callable(cancelling):
        return bool(cancelling())
    if is_current:
        return _is_current_task_unwinding_cancel()
    return False


async def _await_with_timeout(
    awaitable: Awaitable[Any],
    timeout_s: float,
    *,
    preserve_completed_on_cancel: bool = False,
    cancel_cleanup_timeout_s: float | None = None,
    on_unfinished_cleanup: Callable[[asyncio.Task[Any]], None] | None = None,
) -> Any:
    """Await ``awaitable`` with a timeout, optionally preserving completed outcomes on cancel."""
    if isinstance(awaitable, asyncio.Future) and awaitable.done():
        if awaitable.cancelled():
            raise asyncio.CancelledError()
        exc = awaitable.exception()
        if exc is not None:
            raise exc
        return awaitable.result()

    loop = asyncio.get_running_loop()
    started = False

    async def _run_awaitable() -> tuple[str, Any]:
        nonlocal started
        started = True
        try:
            return "ok", await awaitable
        except Exception as exc:
            return "error", exc

    inner: asyncio.Task[tuple[str, Any]] = loop.create_task(_run_awaitable())

    async def _reconcile_future_on_cancel() -> tuple[bool, Any]:
        if not preserve_completed_on_cancel or not isinstance(awaitable, asyncio.Future):
            return False, None
        if not awaitable.done():
            awaitable.cancel()
            while not awaitable.done():
                try:
                    await asyncio.wait({awaitable})
                except asyncio.CancelledError:
                    continue
        if awaitable.cancelled():
            return False, None
        exc = awaitable.exception()
        if exc is not None:
            raise exc
        return True, awaitable.result()

    def _finalize_unstarted() -> None:
        if started:
            return
        if inspect.iscoroutine(awaitable):
            awaitable.close()
        elif isinstance(awaitable, asyncio.Future):
            if not awaitable.done():
                awaitable.cancel()
            elif not awaitable.cancelled():
                awaitable.exception()

    def _unwrap_inner() -> Any:
        status, value = inner.result()
        if status == "ok":
            return value
        raise value

    cancel_requested = False
    cleanup_timed_out = False

    def _request_inner_cancel() -> None:
        nonlocal cancel_requested
        if not cancel_requested and not inner.done():
            cancel_requested = True
            inner.cancel()

    async def _wait_cancelled_inner(
        initial_cancel_exc: asyncio.CancelledError | None = None,
    ) -> tuple[bool, asyncio.CancelledError | None]:
        nonlocal cleanup_timed_out
        cancel_exc = initial_cancel_exc
        if cancel_cleanup_timeout_s is not None and not preserve_completed_on_cancel:
            cleanup_deadline = loop.time() + max(cancel_cleanup_timeout_s, 0.0)
            while not inner.done():
                remaining = cleanup_deadline - loop.time()
                if remaining <= 0.0:
                    break
                try:
                    await asyncio.wait({inner}, timeout=remaining)
                except asyncio.CancelledError as nested_cancel:
                    cancel_exc = nested_cancel
            if not inner.done():
                cleanup_timed_out = True
                if on_unfinished_cleanup is not None:
                    on_unfinished_cleanup(inner)
                return False, cancel_exc
            return True, cancel_exc
        while not inner.done():
            try:
                await asyncio.wait({inner})
            except asyncio.CancelledError as nested_cancel:
                cancel_exc = nested_cancel
        return True, cancel_exc

    try:
        done, _ = await asyncio.wait({inner}, timeout=timeout_s)
        if not done:
            _request_inner_cancel()
            finished, outer_cancel_exc = await _wait_cancelled_inner()
            if not finished:
                if outer_cancel_exc is not None:
                    raise outer_cancel_exc
                raise TimeoutError(f"External router request timed out after {timeout_s:.3f}s")
            if preserve_completed_on_cancel and inner.cancelled():
                has_val, val = await _reconcile_future_on_cancel()
                if has_val:
                    return val
            _finalize_unstarted()
            if outer_cancel_exc is not None:
                if preserve_completed_on_cancel and not inner.cancelled():
                    return _unwrap_inner()
                if not inner.cancelled():
                    inner.result()
                raise outer_cancel_exc
            if preserve_completed_on_cancel and not inner.cancelled():
                return _unwrap_inner()
            if not inner.cancelled():
                inner.result()
            raise TimeoutError(f"External router request timed out after {timeout_s:.3f}s")
        return _unwrap_inner()
    except asyncio.CancelledError as outer_cancel_exc:
        if cleanup_timed_out:
            raise
        if not inner.done():
            _request_inner_cancel()
            finished, final_cancel_exc = await _wait_cancelled_inner(outer_cancel_exc)
            if not finished:
                if final_cancel_exc is not None and final_cancel_exc is not outer_cancel_exc:
                    raise final_cancel_exc from outer_cancel_exc
                raise
        if preserve_completed_on_cancel and inner.cancelled():
            has_val, val = await _reconcile_future_on_cancel()
            if has_val:
                return val
        _finalize_unstarted()
        if preserve_completed_on_cancel and inner.done() and not inner.cancelled():
            return _unwrap_inner()
        if inner.done() and not inner.cancelled():
            inner.result()
        raise


class _SessionHolder:
    __slots__ = ("session", "loop", "active_requests", "retiring", "closed", "_close_task")

    def __init__(self, session: Any, loop: asyncio.AbstractEventLoop) -> None:
        self.session = session
        self.loop = loop
        self.active_requests = 0
        self.retiring = False
        self.closed = False
        self._close_task: asyncio.Task[None] | None = None


async def _close_holder(holder: _SessionHolder) -> None:
    """Close a holder's session in an owned task while propagating caller cancellation."""
    if holder.closed or getattr(holder.session, "closed", True):
        holder.closed = True
        if holder._close_task is not None and not holder._close_task.done():
            await asyncio.wait({holder._close_task})
        return
    if holder._close_task is None:
        holder.closed = True

        async def _do_close() -> None:
            try:
                await holder.session.close()
            except Exception as close_err:
                logger.debug(
                    "Failed to close aiohttp session on retiring loop: %s",
                    type(close_err).__name__,
                )

        close_task: asyncio.Task[None] = holder.loop.create_task(_do_close())
        close_task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
        holder._close_task = close_task
    await asyncio.wait({holder._close_task})


def _is_loop_tearing_down(loop: asyncio.AbstractEventLoop) -> bool:
    is_closed = getattr(loop, "is_closed", None)
    if callable(is_closed) and is_closed():
        return True
    is_running = getattr(loop, "is_running", None)
    if callable(is_running) and not is_running():
        return True
    if getattr(loop, "_executor_shutdown_called", False) or getattr(loop, "_asyncgens_shutdown_called", False):
        return True
    try:
        frame = sys._getframe(1)
    except ValueError:
        return False
    depth = 0
    while frame is not None and depth < 64:
        norm_path = frame.f_code.co_filename.replace("\\", "/")
        co_name = frame.f_code.co_name
        if norm_path.endswith("asyncio/runners.py") and co_name in ("_cancel_all_tasks", "close"):
            return True
        if norm_path.endswith("asyncio/base_events.py") and co_name in (
            "shutdown_asyncgens",
            "shutdown_default_executor",
        ):
            return True
        frame = frame.f_back
        depth += 1
    return False


def _is_loop_shutdown_error(exc: BaseException, owner_loop: asyncio.AbstractEventLoop | None) -> bool:
    if not isinstance(exc, RuntimeError) or owner_loop is None:
        return False
    msg = str(exc)
    if "Executor shutdown" not in msg and "Event loop is closed" not in msg:
        return False
    return _is_loop_tearing_down(owner_loop)


def _build_bounded_aiohttp_resolver(
    aiohttp_mod: Any,
    default_timeout_s: float,
    owner_key: Any = None,
) -> Any | None:
    """Build an aiohttp resolver backed by the fixed bounded daemon DNS pool."""
    abc_mod = getattr(aiohttp_mod, "abc", None)
    abstract_resolver = getattr(abc_mod, "AbstractResolver", None)
    if not isinstance(abstract_resolver, type):
        return None

    class _BoundedAiohttpResolver(abstract_resolver):
        async def resolve(
            self,
            host: str,
            port: int = 0,
            family: int = socket.AF_UNSPEC,
        ) -> list[dict[str, Any]]:
            deadline = _AIOHTTP_REQUEST_DEADLINE.get()
            if deadline is None:
                deadline = time.monotonic() + default_timeout_s
            infos = await _resolve_host_with_deadline_async(host, port, deadline, family, owner_key=owner_key)
            return [
                {
                    "hostname": host,
                    "host": sockaddr[0],
                    "port": sockaddr[1] if len(sockaddr) > 1 else port,
                    "family": af,
                    "proto": proto,
                    "flags": socket.AI_NUMERICHOST,
                }
                for af, _, proto, _, sockaddr in infos
            ]

        async def close(self) -> None:
            return None

    return _BoundedAiohttpResolver()


def _redact_url_for_log(url: str | None) -> str | None:
    """Strip userinfo, redact non-empty queries, and drop fragments for safe logging."""
    if url is None:
        return None
    stripped = url.strip()
    try:
        parsed = urllib.parse.urlsplit(stripped)
    except ValueError:
        return "<redacted-url>"
    hostport = parsed.netloc.rsplit("@", 1)[-1]
    query = "<redacted>" if parsed.query else ""
    return urllib.parse.urlunsplit((parsed.scheme, hostport, parsed.path, query, ""))


def _validate_http_url(name: str, value: Any) -> str:
    """Allow only ``http``/``https`` URLs with a hostname, no userinfo, and no control chars."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a non-empty http/https URL string")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise ValueError(f"{name} must not contain control characters")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} must be a non-empty http/https URL string")
    if any(ch.isspace() for ch in stripped):
        raise ValueError(f"{name} must not contain whitespace")
    parsed = urllib.parse.urlsplit(stripped)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"{name} must use http or https scheme with a valid hostname")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{name} must not contain embedded URL credentials")
    _ = parsed.port
    return stripped


def _is_loopback_host(host: str) -> bool:
    """Return True for ``localhost`` or loopback IP literals."""
    normalized = host.strip().lower().rstrip(".")
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized.strip("[]")).is_loopback
    except ValueError:
        return False


def _url_origin(url: str) -> tuple[str, str, int]:
    """Return normalized ``(scheme, hostname, effective_port)`` origin tuple."""
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    return (scheme, host, port)


def _validate_headers(name: str, value: Any) -> dict[str, str]:
    """Validate an HTTP header mapping of plain ``str -> str`` without leaking values."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping of str to str, got {type(value).__name__}")
    validated: dict[str, str] = {}
    for k, v in value.items():
        if type(k) is not str or type(v) is not str:
            raise ValueError(f"{name} entries must map plain str keys to plain str values")
        if not k.strip():
            raise ValueError(f"{name} keys must be non-empty strings")
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in k) or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in v):
            raise ValueError(f"{name} must not contain control characters")
        validated[k] = v
    return validated


def _validate_finite_float(name: str, value: Any, *, gt: float | None = None, ge: float | None = None) -> float:
    """Ensure ``value`` is a finite non-``bool`` number within requested bounds."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if gt is not None and not (num > gt):
        raise ValueError(f"{name} must be > {gt}, got {num}")
    if ge is not None and not (num >= ge):
        raise ValueError(f"{name} must be >= {ge}, got {num}")
    return num


def _validate_positive_int(name: str, value: Any) -> int:
    """Ensure ``value`` is a non-``bool`` integer >= 1."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an int >= 1, got {value!r}")
    return value


def _abort_socket(sock: Any) -> None:
    """Shutdown (or close if unconnected) a socket to unblock in-flight I/O."""
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        try:
            sock.close()
        except OSError:
            pass


class _DeadlineSocketGuard:
    """Tracks sockets created for a single HTTP request and aborts them at deadline."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._expired = False
        self._sockets: list[Any] = []
        self._conn: http.client.HTTPConnection | None = None

    @property
    def expired(self) -> bool:
        return self._expired

    def bind_connection(self, conn: http.client.HTTPConnection) -> None:
        with self._lock:
            self._conn = conn
            if self._expired:
                _abort_connection_locked(self._sockets)

    def register_socket(self, sock: Any) -> None:
        with self._lock:
            if self._expired:
                _abort_socket(sock)
                raise TimeoutError("External router request exceeded deadline")
            self._sockets.append(sock)

    def abort(self) -> None:
        with self._lock:
            self._expired = True
            _abort_connection_locked(self._sockets)


def _abort_connection_locked(sockets: list[Any]) -> None:
    for sock in sockets:
        _abort_socket(sock)


def _resolve_host_with_deadline(
    host: str,
    port: int,
    deadline: float,
    guard: _DeadlineSocketGuard,
    family: int = socket.AF_UNSPEC,
    owner_key: Any = None,
) -> list[tuple[Any, ...]]:
    """Resolve ``host:port`` within ``deadline`` using fixed daemon workers."""
    literal = _resolve_ip_literal(host, port, deadline, family=family, guard=guard)
    if literal is not None:
        return literal
    if guard.expired or time.monotonic() >= deadline:
        raise TimeoutError(f"External router DNS lookup for {host}:{port} exceeded deadline")

    waiter = _SyncLookupWaiter()
    key = (owner_key if owner_key is not None else object(), host, port, family)
    lookup = _get_or_enqueue_dns_lookup(key, host, port, family, sync_waiter=waiter)
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not waiter.event.wait(timeout=remaining) or guard.expired or time.monotonic() >= deadline:
            raise TimeoutError(f"External router DNS lookup for {host}:{port} exceeded deadline")
        if lookup.error is not None:
            raise lookup.error
        if not lookup.infos:
            raise OSError(f"Failed to resolve {host}:{port}")
        return list(lookup.infos)
    finally:
        _detach_dns_waiter(lookup, sync_waiter=waiter)


def _connect_guarded_socket(
    host: str,
    port: int,
    deadline: float,
    guard: _DeadlineSocketGuard,
    source_address: tuple[str, int] | None,
    addr_infos: list[tuple[Any, ...]] | None = None,
) -> socket.socket:
    last_err: OSError | None = None
    infos = addr_infos if addr_infos is not None else _resolve_host_with_deadline(host, port, deadline, guard)
    if guard.expired or time.monotonic() >= deadline:
        raise TimeoutError(f"External router request to {host}:{port} exceeded deadline")
    for af, socktype, proto, _, sa in infos:
        remaining = deadline - time.monotonic()
        if guard.expired or remaining <= 0:
            raise TimeoutError(f"External router request to {host}:{port} exceeded deadline")
        sock: socket.socket | None = None
        try:
            sock = socket.socket(af, socktype, proto)
            sock.settimeout(max(remaining, 1e-6))
            guard.register_socket(sock)
            if source_address is not None:
                sock.bind(source_address)
            sock.connect(sa)
            return sock
        except OSError as exc:
            last_err = exc
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            if guard.expired or time.monotonic() >= deadline:
                raise TimeoutError(f"External router request to {host}:{port} exceeded deadline") from exc
    if last_err is not None:
        raise last_err
    raise OSError(f"Failed to resolve {host}:{port}")


class _BoundedConnectMixin:
    """Shared initialization and deadline-guarded socket setup for HTTP/HTTPS connections."""

    def __init__(
        self,
        host: str,
        port: int | None,
        timeout: float,
        deadline: float,
        guard: _DeadlineSocketGuard,
        addr_infos: list[tuple[Any, ...]] | None = None,
    ) -> None:
        super().__init__(host, port=port, timeout=timeout)
        self._deadline = deadline
        self._guard = guard
        self._addr_infos = addr_infos

    def _open_guarded_socket(self) -> socket.socket:
        sock = _connect_guarded_socket(
            self.host,
            self.port,
            self._deadline,
            self._guard,
            self.source_address,
            addr_infos=self._addr_infos,
        )
        self.sock = sock
        if self._tunnel_host:
            self._tunnel()
        return sock


class _BoundedHTTPConnection(_BoundedConnectMixin, http.client.HTTPConnection):
    """Direct HTTPConnection with deadline-guarded socket creation (no proxies/redirects)."""

    def connect(self) -> None:
        self._open_guarded_socket()


class _BoundedHTTPSConnection(_BoundedConnectMixin, http.client.HTTPSConnection):
    """Direct HTTPSConnection with deadline-guarded socket and TLS handshake."""

    def connect(self) -> None:
        sock = self._open_guarded_socket()
        remaining = self._deadline - time.monotonic()
        if self._guard.expired or remaining <= 0:
            raise TimeoutError(f"External router TLS handshake to {self.host}:{self.port} exceeded deadline")
        sock.settimeout(max(remaining, 1e-6))
        server_hostname = self._tunnel_host if self._tunnel_host else self.host
        wrapped = self._context.wrap_socket(sock, server_hostname=server_hostname)
        self._guard.register_socket(wrapped)
        self.sock = wrapped


def _check_deadline(
    deadline: float,
    guard: _DeadlineSocketGuard,
    validated_url: str,
    timeout_s: float,
    *,
    kind: str = "response",
) -> float:
    remaining = deadline - time.monotonic()
    if guard.expired or remaining <= 0:
        raise TimeoutError(f"External router {kind} from {validated_url} exceeded {timeout_s:.3f}s deadline")
    return remaining


def _set_response_socket_timeout(response: Any, remaining_s: float) -> None:
    """Tighten the underlying socket timeout of an open HTTP response."""
    fp = getattr(response, "fp", None)
    candidates = (
        getattr(getattr(fp, "raw", None), "_sock", None),
        getattr(fp, "_sock", None),
        getattr(getattr(response, "raw", None), "_sock", None),
    )
    timeout = max(remaining_s, 1e-6)
    for sock in candidates:
        settimeout = getattr(sock, "settimeout", None)
        if callable(settimeout):
            try:
                settimeout(timeout)
            except OSError:
                pass
            return


def _read_bounded_line(
    response: http.client.HTTPResponse,
    fp: Any,
    max_bytes: int,
    deadline: float,
    guard: _DeadlineSocketGuard,
    validated_url: str,
    timeout_s: float,
    partial_body: bytearray,
) -> bytes:
    """Read one CRLF/LF-terminated HTTP framing line within size and deadline bounds."""
    remaining = _check_deadline(deadline, guard, validated_url, timeout_s)
    _set_response_socket_timeout(response, remaining)
    line = fp.readline(max_bytes + 1)
    _check_deadline(deadline, guard, validated_url, timeout_s)
    if not line:
        raise http.client.IncompleteRead(bytes(partial_body))
    if len(line) > max_bytes:
        raise http.client.LineTooLong("chunk framing line")
    if not line.endswith(b"\n"):
        raise http.client.IncompleteRead(bytes(partial_body))
    return line


def _read_exact_chunk_bytes(
    response: http.client.HTTPResponse,
    fp: Any,
    count: int,
    deadline: float,
    guard: _DeadlineSocketGuard,
    validated_url: str,
    timeout_s: float,
    partial_body: bytearray,
) -> bytes:
    """Read exactly ``count`` bytes from ``fp`` within ``deadline``."""
    out = bytearray()
    read_fn = getattr(fp, "read1", fp.read)
    while len(out) < count:
        remaining = _check_deadline(deadline, guard, validated_url, timeout_s)
        _set_response_socket_timeout(response, remaining)
        piece = read_fn(min(_URLLIB_READ_CHUNK_SIZE, count - len(out)))
        _check_deadline(deadline, guard, validated_url, timeout_s)
        if not piece:
            raise http.client.IncompleteRead(bytes(partial_body) + bytes(out), count - len(out))
        out.extend(piece)
    return bytes(out)


def _read_chunked_response_body(
    response: http.client.HTTPResponse,
    deadline: float,
    guard: _DeadlineSocketGuard,
    validated_url: str,
    timeout_s: float,
) -> bytes:
    """Read a complete HTTP/1.1 chunked body requiring explicit trailer termination."""
    fp = response.fp
    if fp is None:
        raise http.client.IncompleteRead(b"")
    body = bytearray()
    while True:
        size_line = _read_bounded_line(
            response, fp, _MAX_CHUNK_LINE_BYTES, deadline, guard, validated_url, timeout_s, body
        )
        size_token = size_line.split(b";", 1)[0].strip()
        if not size_token or any(ch not in _HEX_BYTES for ch in size_token):
            raise http.client.HTTPException(f"Invalid chunk size line from {validated_url}: {size_line!r}")
        chunk_size = int(size_token, 16)
        if chunk_size == 0:
            break
        if len(body) + chunk_size > _MAX_RESPONSE_BYTES:
            raise RuntimeError(f"External router response from {validated_url} exceeded {_MAX_RESPONSE_BYTES} bytes")
        body.extend(_read_exact_chunk_bytes(response, fp, chunk_size, deadline, guard, validated_url, timeout_s, body))
        if _read_exact_chunk_bytes(response, fp, 2, deadline, guard, validated_url, timeout_s, body) != b"\r\n":
            raise http.client.IncompleteRead(bytes(body))

    trailer_bytes = 0
    while True:
        trailer_line = _read_bounded_line(
            response,
            fp,
            max(1, _MAX_TRAILER_BYTES - trailer_bytes),
            deadline,
            guard,
            validated_url,
            timeout_s,
            body,
        )
        if trailer_line in (b"\r\n", b"\n"):
            break
        trailer_bytes += len(trailer_line)
        if trailer_bytes >= _MAX_TRAILER_BYTES:
            raise http.client.LineTooLong("chunk trailer")

    _check_deadline(deadline, guard, validated_url, timeout_s)
    return bytes(body)


def _urllib_post_json(
    url: str,
    payload: dict[str, Any],
    timeout_s: float,
    headers: dict[str, str],
    owner_key: Any = None,
) -> dict[str, Any]:
    """Send a JSON POST via direct ``http.client`` with a hard monotonic deadline."""
    validated_url = _validate_http_url("url", url)
    safe_url = _redact_url_for_log(validated_url) or "<redacted-url>"
    parsed = urllib.parse.urlsplit(validated_url)
    host = parsed.hostname
    assert host is not None
    port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
    target = parsed.path or "/"
    if parsed.query:
        target = f"{target}?{parsed.query}"

    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "Content-Length": str(len(body)), **headers}
    if not any(k.lower() == "connection" for k in req_headers):
        req_headers["Connection"] = "close"

    deadline = time.monotonic() + timeout_s
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(f"External router request to {safe_url} timed out")

    guard = _DeadlineSocketGuard()
    timer = threading.Timer(remaining, guard.abort)
    timer.daemon = True
    timer.start()

    conn: http.client.HTTPConnection | None = None
    response: http.client.HTTPResponse | None = None
    try:
        addr_infos = _resolve_host_with_deadline(host, port, deadline, guard, owner_key=owner_key)
        conn_timeout = max(_check_deadline(deadline, guard, safe_url, timeout_s, kind="request"), 1e-6)
        if parsed.scheme == "https":
            conn = _BoundedHTTPSConnection(host, port, conn_timeout, deadline, guard, addr_infos=addr_infos)
        else:
            conn = _BoundedHTTPConnection(host, port, conn_timeout, deadline, guard, addr_infos=addr_infos)
        guard.bind_connection(conn)

        conn.request("POST", target, body=body, headers=req_headers)
        _check_deadline(deadline, guard, safe_url, timeout_s, kind="request")

        response = conn.getresponse()
        _check_deadline(deadline, guard, safe_url, timeout_s)

        status = response.status
        if 300 <= status < 400:
            raise RuntimeError(f"Redirects are disallowed for external router requests (HTTP {status} from {safe_url})")
        if not (200 <= status < 300):
            raise RuntimeError(f"External router returned HTTP {status} from {safe_url}")

        if response.chunked:
            raw_bytes = _read_chunked_response_body(response, deadline, guard, safe_url, timeout_s)
        else:
            expected_len: int | None = response.length
            if expected_len is not None and expected_len > _MAX_RESPONSE_BYTES:
                raise RuntimeError(f"External router response from {safe_url} exceeded {_MAX_RESPONSE_BYTES} bytes")

            chunks: list[bytes] = []
            total_bytes = 0
            read_fn = getattr(response, "read1", response.read)
            while True:
                remaining = _check_deadline(deadline, guard, safe_url, timeout_s)
                _set_response_socket_timeout(response, remaining)
                chunk = read_fn(min(_URLLIB_READ_CHUNK_SIZE, _MAX_RESPONSE_BYTES - total_bytes + 1))
                _check_deadline(deadline, guard, safe_url, timeout_s)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > _MAX_RESPONSE_BYTES:
                    raise RuntimeError(f"External router response from {safe_url} exceeded {_MAX_RESPONSE_BYTES} bytes")
                chunks.append(chunk)

            _check_deadline(deadline, guard, safe_url, timeout_s)
            raw_bytes = b"".join(chunks)
            if expected_len is not None and len(raw_bytes) < expected_len:
                raise http.client.IncompleteRead(raw_bytes, expected_len - len(raw_bytes))
        raw = raw_bytes.decode("utf-8")
    except TimeoutError:
        raise
    except (OSError, http.client.HTTPException) as exc:
        if guard.expired or time.monotonic() >= deadline:
            raise TimeoutError(f"External router request to {safe_url} exceeded {timeout_s:.3f}s deadline") from exc
        raise
    finally:
        timer.cancel()
        if response is not None:
            try:
                response.close()
            except Exception:
                pass
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"External router response must be a JSON object, got {type(data).__name__}")
    return data


class ExternalDecisionRouterAdapter:
    """Decision-only external router adapter backed by an embedded ``PDGlobalLoadBalancer``.

    Supports both ``#7115`` YAML plugin construction
    ``ExternalDecisionRouterAdapter(servers, router_config)`` and direct keyword
    construction ``ExternalDecisionRouterAdapter(decision_url=..., ...)``.

    ``asyncio.run()`` and ``asyncio.Runner`` teardowns automatically suppress
    orphan background snapshot-sync tasks and retire any in-flight sender's
    session. Callers reusing an adapter across multiple event loops after idle
    HTTP traffic (``select_decision()`` or already-completed background syncs
    without explicit ``flush_pool_snapshot()``), or managing manual event loops
    (``asyncio.new_event_loop()`` with custom bulk task cancellation and
    ``gather``), must call ``await adapter.detach_loop()`` before exiting the
    creating loop or cancelling remaining tasks (or ``await adapter.aclose()``
    on the creating loop when done).
    """

    def __init__(
        self,
        servers: dict[str, Any] | str | None = None,
        router_config: Mapping[str, Any] | None = None,
        *,
        decision_url: str | None = None,
        sync_endpoints_url: str | None = None,
        timeout_ms: float | None = None,
        sync_timeout_ms: float | None = None,
        fallback_policy: str | None = None,
        circuit_breaker_threshold: int | None = None,
        circuit_breaker_cooldown_s: float | None = None,
        headers: Mapping[str, str] | None = None,
        snapshot_sync_headers: Mapping[str, str] | None = None,
        allow_insecure_http_headers: bool | None = None,
        transport: Callable[[str, dict[str, Any], float, dict[str, str]], Awaitable[dict[str, Any]]] | None = None,
        local_router: PDGlobalLoadBalancer | None = None,
    ) -> None:
        cfg = dict(router_config or {})
        if isinstance(servers, str):
            if decision_url is None:
                decision_url = servers
            initial_servers: dict[str, Any] = {}
        else:
            initial_servers = dict(servers or {})

        resolved_decision_url = _validate_http_url(
            "decision_url",
            decision_url if decision_url is not None else cfg.get("decision_url"),
        )

        raw_sync_url = sync_endpoints_url if sync_endpoints_url is not None else cfg.get("sync_endpoints_url")
        resolved_sync_url = None if raw_sync_url is None else _validate_http_url("sync_endpoints_url", raw_sync_url)

        resolved_timeout_ms = _validate_finite_float(
            "timeout_ms",
            timeout_ms if timeout_ms is not None else cfg.get("timeout_ms", 50.0),
            gt=0.0,
        )

        raw_sync_timeout_ms = (
            sync_timeout_ms if sync_timeout_ms is not None else cfg.get("sync_timeout_ms", resolved_timeout_ms)
        )
        resolved_sync_timeout_ms = _validate_finite_float("sync_timeout_ms", raw_sync_timeout_ms, gt=0.0)

        resolved_fallback = str(fallback_policy if fallback_policy is not None else cfg.get("fallback_policy", "local"))
        if resolved_fallback not in ("local", "fail"):
            raise ValueError(f"fallback_policy must be 'local' or 'fail', got {resolved_fallback!r}")

        resolved_threshold = _validate_positive_int(
            "circuit_breaker_threshold",
            circuit_breaker_threshold
            if circuit_breaker_threshold is not None
            else cfg.get("circuit_breaker_threshold", 3),
        )

        resolved_cooldown = _validate_finite_float(
            "circuit_breaker_cooldown_s",
            circuit_breaker_cooldown_s
            if circuit_breaker_cooldown_s is not None
            else cfg.get("circuit_breaker_cooldown_s", 5.0),
            ge=0.0,
        )

        raw_headers = headers if headers is not None else cfg.get("headers")
        resolved_headers = {} if raw_headers is None else _validate_headers("headers", raw_headers)

        raw_sync_headers = (
            snapshot_sync_headers if snapshot_sync_headers is not None else cfg.get("snapshot_sync_headers")
        )
        if raw_sync_headers is not None:
            resolved_sync_headers = _validate_headers("snapshot_sync_headers", raw_sync_headers)
        elif resolved_sync_url is not None and _url_origin(resolved_sync_url) == _url_origin(resolved_decision_url):
            resolved_sync_headers = dict(resolved_headers)
        else:
            resolved_sync_headers = {}

        raw_allow_insecure = (
            allow_insecure_http_headers
            if allow_insecure_http_headers is not None
            else cfg.get("allow_insecure_http_headers", False)
        )
        if type(raw_allow_insecure) is not bool:
            raise ValueError(f"allow_insecure_http_headers must be a bool, got {type(raw_allow_insecure).__name__}")

        if not raw_allow_insecure:
            dec_scheme, dec_host, _ = _url_origin(resolved_decision_url)
            dec_has_query = bool(urllib.parse.urlsplit(resolved_decision_url).query)
            if (resolved_headers or dec_has_query) and dec_scheme == "http" and not _is_loopback_host(dec_host):
                raise ValueError(
                    "Refusing to send decision headers or query parameters over non-loopback plaintext HTTP; "
                    "use HTTPS or set allow_insecure_http_headers=True explicitly"
                )
            if resolved_sync_url is not None:
                sync_scheme, sync_host, _ = _url_origin(resolved_sync_url)
                sync_has_query = bool(urllib.parse.urlsplit(resolved_sync_url).query)
                if (
                    (resolved_sync_headers or sync_has_query)
                    and sync_scheme == "http"
                    and not _is_loopback_host(sync_host)
                ):
                    raise ValueError(
                        "Refusing to send snapshot sync headers or query parameters over non-loopback plaintext HTTP; "
                        "use HTTPS or set allow_insecure_http_headers=True explicitly"
                    )

        if local_router is None:
            from verl.workers.rollout.router import PDGlobalLoadBalancer

            local_router = PDGlobalLoadBalancer(servers=initial_servers, router_config=cfg or None)

        self._decision_url = resolved_decision_url
        self._sync_endpoints_url = resolved_sync_url
        self._timeout_s = resolved_timeout_ms / 1000.0
        self._sync_timeout_s = resolved_sync_timeout_ms / 1000.0
        self._fallback_policy = resolved_fallback
        self._circuit_breaker_threshold = resolved_threshold
        self._circuit_breaker_cooldown_s = resolved_cooldown
        self._headers = resolved_headers
        self._sync_headers = resolved_sync_headers
        self._transport = transport
        self._local_router = local_router

        self._latest_snapshot: PoolSnapshot | None = None
        self._last_synced_version: int = -1
        self._last_attempted_sync_version: int = -1
        self._interrupted_sync_version: int | None = None
        self._interrupted_sync_gen: int | None = None
        self._sync_event_seq: int = 0
        self._version_interrupted_seq: dict[int, int] = {}
        self._active_sync_version: int | None = None
        self._excluded_servers: frozenset[str] = frozenset()
        self._closing: bool = False
        self._closed: bool = False
        self._sync_task: asyncio.Task[None] | None = None
        self._sync_task_loop: asyncio.AbstractEventLoop | None = None
        self._sync_owner_task_ref: weakref.ReferenceType[asyncio.Task[Any]] | None = None
        self._sync_owner_loop_ref: weakref.ReferenceType[asyncio.AbstractEventLoop] | None = None
        self._sync_owner_had_task: bool = False
        self._detached_loops: weakref.WeakSet[asyncio.AbstractEventLoop] = weakref.WeakSet()
        self._suppress_auto_sync_loops: weakref.WeakSet[asyncio.AbstractEventLoop] = weakref.WeakSet()
        self._active_detaches: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, tuple[asyncio.Task[None], dict[str, bool]]
        ] = weakref.WeakKeyDictionary()
        self._active_upload_task: asyncio.Task[Any] | None = None
        self._last_sender_ext_cancelled_gen: int | None = None
        self._sync_task_starting: bool = False
        self._sync_generation: int = 0
        self._pending_resync_handle: asyncio.Handle | None = None
        self._scheduled_sync_version: int | None = None
        self._aiohttp_session_holder: _SessionHolder | None = None
        self._preserve_session_until_version: int | None = None
        self._unfinished_decision_tasks: set[asyncio.Task[Any]] = set()

        self._consecutive_failures: int = 0
        self._circuit_open_until: float = 0.0
        self._circuit_generation: int = 0
        self._half_open_in_flight: bool = False
        self.remote_decisions: int = 0
        self.remote_errors: int = 0
        self.fallback_decisions: int = 0
        self.circuit_open_skips: int = 0
        self.snapshot_syncs_sent: int = 0
        self.snapshot_sync_errors: int = 0

    @property
    def _aiohttp_session(self) -> Any:
        holder = self._aiohttp_session_holder
        return None if holder is None else holder.session

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(decision_url={_redact_url_for_log(self._decision_url)!r}, "
            f"sync_endpoints_url={_redact_url_for_log(self._sync_endpoints_url)!r}, "
            f"fallback_policy={self._fallback_policy!r})"
        )

    def _retain_unfinished_decision_task(
        self,
        task: asyncio.Task[Any],
        *,
        already_cancelled: bool = True,
    ) -> None:
        if task.done():
            if not task.cancelled():
                task.exception()
            return
        if task in self._unfinished_decision_tasks:
            return
        if not already_cancelled:
            task.cancel()
        self._unfinished_decision_tasks.add(task)

        def _on_done(done_task: asyncio.Task[Any]) -> None:
            self._unfinished_decision_tasks.discard(done_task)
            if not done_task.cancelled():
                done_task.exception()

        task.add_done_callback(_on_done)

    async def _drain_unfinished_decision_tasks(self, running_loop: asyncio.AbstractEventLoop) -> None:
        same_loop_pending: list[asyncio.Task[Any]] = []
        for task in list(self._unfinished_decision_tasks):
            if task.done():
                self._unfinished_decision_tasks.discard(task)
                if not task.cancelled():
                    task.exception()
                continue
            task_loop = task.get_loop()
            if task_loop.is_closed():
                self._unfinished_decision_tasks.discard(task)
                continue
            if task_loop is running_loop:
                same_loop_pending.append(task)
        if not same_loop_pending:
            return
        await asyncio.wait(same_loop_pending, timeout=min(self._timeout_s, 0.05))
        for task in same_loop_pending:
            if task.done():
                self._unfinished_decision_tasks.discard(task)
                if not task.cancelled():
                    task.exception()

    async def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        timeout_s: float,
        *,
        headers: Mapping[str, str] | None = None,
        preserve_completed_on_cancel: bool = False,
        cancel_cleanup_timeout_s: float | None = None,
        on_unfinished_cleanup: Callable[[asyncio.Task[Any]], None] | None = None,
    ) -> dict[str, Any]:
        req_headers = dict(self._headers if headers is None else headers)
        if self._transport is not None:
            data = await _await_with_timeout(
                self._transport(url, payload, timeout_s, dict(req_headers)),
                timeout_s,
                preserve_completed_on_cancel=preserve_completed_on_cancel,
                cancel_cleanup_timeout_s=cancel_cleanup_timeout_s,
                on_unfinished_cleanup=on_unfinished_cleanup,
            )
            if not isinstance(data, dict):
                raise ValueError(f"External router response must be a JSON object, got {type(data).__name__}")
            return data

        try:
            import aiohttp
        except ImportError:
            return await _await_with_timeout(
                asyncio.to_thread(_urllib_post_json, url, payload, timeout_s, dict(req_headers), id(self)),
                timeout_s,
                preserve_completed_on_cancel=preserve_completed_on_cancel,
                cancel_cleanup_timeout_s=cancel_cleanup_timeout_s,
                on_unfinished_cleanup=on_unfinished_cleanup,
            )

        running_loop = asyncio.get_running_loop()
        holder = self._aiohttp_session_holder
        if holder is not None and holder.loop is not running_loop:
            holder.retiring = True
            if holder.loop.is_closed():
                holder.closed = True
            self._aiohttp_session_holder = None
            holder = None
        if holder is None or holder.retiring or holder.closed or getattr(holder.session, "closed", True):
            resolver = _build_bounded_aiohttp_resolver(
                aiohttp,
                max(self._timeout_s, self._sync_timeout_s),
                owner_key=id(self),
            )
            tcp_connector_cls = getattr(aiohttp, "TCPConnector", None)
            if resolver is not None and callable(tcp_connector_cls):
                # Disable aiohttp's shared in-flight DNS coalescing so a shorter
                # request deadline never aborts a concurrent longer-budget lookup.
                try:
                    connector = tcp_connector_cls(resolver=resolver, use_dns_cache=False)
                except TypeError:
                    connector = tcp_connector_cls(resolver=resolver)
                session = aiohttp.ClientSession(connector=connector, cookie_jar=aiohttp.DummyCookieJar())
            else:
                session = aiohttp.ClientSession(cookie_jar=aiohttp.DummyCookieJar())
            holder = _SessionHolder(session, running_loop)
            self._aiohttp_session_holder = holder
            self._preserve_session_until_version = None
        client_timeout = aiohttp.ClientTimeout(total=timeout_s)
        deadline_token = _AIOHTTP_REQUEST_DEADLINE.set(time.monotonic() + timeout_s)
        holder.active_requests += 1
        try:
            async with holder.session.post(
                url,
                json=payload,
                headers=req_headers,
                timeout=client_timeout,
                allow_redirects=False,
            ) as response:
                safe_url = _redact_url_for_log(url) or "<redacted-url>"
                if not (200 <= response.status < 300):
                    raise RuntimeError(f"External router returned HTTP {response.status} from {safe_url}")
                buf = bytearray()
                while True:
                    chunk = await response.content.read(_MAX_RESPONSE_BYTES + 1 - len(buf))
                    if not chunk:
                        break
                    buf.extend(chunk)
                    if len(buf) > _MAX_RESPONSE_BYTES:
                        raise RuntimeError(
                            f"External router response from {safe_url} exceeded {_MAX_RESPONSE_BYTES} bytes"
                        )
                data = json.loads(buf.decode("utf-8"))
        finally:
            holder.active_requests = max(0, holder.active_requests - 1)
            _AIOHTTP_REQUEST_DEADLINE.reset(deadline_token)
            if holder.retiring and holder.active_requests == 0 and not holder.closed:
                await _close_holder(holder)
        if not isinstance(data, dict):
            raise ValueError(f"External router response must be a JSON object, got {type(data).__name__}")
        return data

    def _build_candidates(self) -> list[dict[str, Any]]:
        if self._latest_snapshot is None:
            return []
        candidates: list[dict[str, Any]] = []
        for ep in self._latest_snapshot.endpoints:
            if ep.state is EndpointState.READY and ep.server_id not in self._excluded_servers:
                candidates.append(ep.to_routing_dict(inflight=self._local_router.get_inflight_count(ep.server_id)))
        return candidates

    def set_excluded_servers(self, server_ids: Iterable[str]) -> None:
        """Exclude ``server_ids`` from candidate lists and embedded fallback selections."""
        excluded = frozenset(server_ids)
        if excluded == self._excluded_servers:
            return
        self._excluded_servers = excluded
        setter = getattr(self._local_router, "set_excluded_servers", None)
        if callable(setter):
            setter(excluded)

    def _format_endpoint_error(self, exc: BaseException, url: str | None) -> str:
        safe_url = _redact_url_for_log(url) or "<redacted-url>"
        return f"{type(exc).__name__} calling {safe_url}"

    def _record_failure(self, exc: Exception) -> None:
        self.remote_errors += 1
        self._consecutive_failures += 1
        if self._consecutive_failures >= self._circuit_breaker_threshold:
            self._circuit_open_until = time.monotonic() + self._circuit_breaker_cooldown_s
            self._circuit_generation += 1
        logger.warning(
            "External router decision failed (consecutive=%d/%d): %s",
            self._consecutive_failures,
            self._circuit_breaker_threshold,
            self._format_endpoint_error(exc, self._decision_url),
        )

    def _fallback_or_raise(self, req: RoutingRequest, reason: str) -> RoutingDecision:
        if self._fallback_policy == "local":
            decision = self._local_router.select_decision(req)
            self.fallback_decisions += 1
            return decision
        raise RuntimeError(f"External router decision failed ({reason})") from None

    def _cancel_pending_resync(self) -> None:
        handle = self._pending_resync_handle
        if handle is not None:
            self._pending_resync_handle = None
            handle.cancel()

    def _record_sync_interruption(self, version: int, task_generation: int) -> None:
        self._sync_event_seq += 1
        self._version_interrupted_seq.pop(version, None)
        self._version_interrupted_seq[version] = self._sync_event_seq
        while len(self._version_interrupted_seq) > _MAX_INTERRUPTED_VERSIONS:
            oldest = next(iter(self._version_interrupted_seq))
            del self._version_interrupted_seq[oldest]
        self._interrupted_sync_version = version
        self._interrupted_sync_gen = task_generation

    def _is_detached_loop(self, loop: asyncio.AbstractEventLoop | None) -> bool:
        return loop is not None and loop in self._detached_loops

    def _record_sync_owner(self, loop: asyncio.AbstractEventLoop) -> None:
        curr = asyncio.current_task(loop)
        prev_loop = None if self._sync_owner_loop_ref is None else self._sync_owner_loop_ref()
        is_internal = curr is not None and (curr is self._sync_task or curr is self._active_upload_task)
        is_live_caller = curr is not None and not is_internal and not _is_current_task_unwinding_cancel()
        if prev_loop is not loop:
            self._sync_owner_loop_ref = weakref.ref(loop)
            self._preserve_session_until_version = None
            if is_live_caller:
                self._sync_owner_task_ref = weakref.ref(curr)
                self._sync_owner_had_task = True
                self._suppress_auto_sync_loops.discard(loop)
            else:
                self._sync_owner_task_ref = None
                self._sync_owner_had_task = False
        elif is_live_caller:
            self._sync_owner_task_ref = weakref.ref(curr)
            self._sync_owner_had_task = True
            self._suppress_auto_sync_loops.discard(loop)
        elif (
            curr is None
            and self._sync_task is None
            and not self._is_detached_loop(loop)
            and loop not in self._suppress_auto_sync_loops
        ):
            self._sync_owner_task_ref = None
            self._sync_owner_had_task = False

    def _has_dead_same_loop_task_owner(self, loop: asyncio.AbstractEventLoop) -> bool:
        if self._sync_owner_loop_ref is None or self._sync_owner_loop_ref() is not loop:
            return False
        if not self._sync_owner_had_task:
            return False
        owner = None if self._sync_owner_task_ref is None else self._sync_owner_task_ref()
        return owner is None or owner.done() or owner.cancelled() or _is_task_cancelling(owner)

    def _is_sync_owner_dead(
        self,
        owner_loop: asyncio.AbstractEventLoop | None,
        *,
        sender_cancelled: bool = False,
    ) -> bool:
        if owner_loop is None:
            return False
        if self._is_detached_loop(owner_loop) or _is_loop_tearing_down(owner_loop):
            return True
        if not sender_cancelled:
            return False
        if self._has_dead_same_loop_task_owner(owner_loop):
            return True
        all_tasks_fn = getattr(asyncio, "all_tasks", None)
        if callable(all_tasks_fn):
            try:
                cur_task = asyncio.current_task(owner_loop)
                others = [
                    t
                    for t in all_tasks_fn(owner_loop)
                    if not t.done() and t is not cur_task and t is not self._active_upload_task
                ]
                if others and all(t.cancelled() or _is_task_cancelling(t) for t in others):
                    return True
            except Exception:
                pass
        return False

    async def _run_upload_once(
        self, url: str, payload: dict[str, Any], timeout_s: float
    ) -> tuple[str, Exception | None]:
        try:
            await self._post_json(
                url,
                payload,
                timeout_s,
                headers=self._sync_headers,
                preserve_completed_on_cancel=True,
            )
        except Exception as exc:
            return "error", exc
        return "ok", None

    def _reconcile_upload_task(
        self,
        upload_task: asyncio.Task[tuple[str, Exception | None]],
        *,
        version: int,
        prev_attempted: int,
        task_generation: int,
        owner_loop: asyncio.AbstractEventLoop | None,
    ) -> str:
        if upload_task.cancelled():
            if version > self._last_synced_version:
                self._last_attempted_sync_version = min(prev_attempted, self._last_attempted_sync_version)
            self._record_sync_interruption(version, task_generation)
            return "interrupted"
        status, exc = upload_task.result()
        if status == "ok":
            self._last_synced_version = max(self._last_synced_version, version)
            self._last_attempted_sync_version = max(self._last_attempted_sync_version, version)
            self.snapshot_syncs_sent += 1
            return "succeeded"
        assert exc is not None
        if _is_loop_shutdown_error(exc, owner_loop):
            if version > self._last_synced_version:
                self._last_attempted_sync_version = min(prev_attempted, self._last_attempted_sync_version)
            logger.debug(
                "Snapshot sync deferred due to loop shutdown for version=%d: %s",
                version,
                self._format_endpoint_error(exc, self._sync_endpoints_url),
            )
            return "loop_shutdown"
        self.snapshot_sync_errors += 1
        logger.warning(
            "External router snapshot sync failed for version=%d: %s",
            version,
            self._format_endpoint_error(exc, self._sync_endpoints_url),
        )
        return "failed"

    async def _retire_loop_session_holder(
        self,
        owner_loop: asyncio.AbstractEventLoop | None,
        *,
        only_if_idle: bool = False,
    ) -> None:
        holder = self._aiohttp_session_holder
        if holder is None:
            return
        if owner_loop is not None and holder.loop is not owner_loop:
            if holder.loop.is_closed():
                holder.retiring = True
                holder.closed = True
                self._aiohttp_session_holder = None
            return
        if only_if_idle and holder.active_requests > 0:
            return
        holder.retiring = True
        if self._aiohttp_session_holder is holder:
            self._aiohttp_session_holder = None
        if holder.active_requests == 0:
            await _close_holder(holder)

    def _reap_done_sync_task(self) -> None:
        task = self._sync_task
        if task is None:
            return
        owner_loop = self._sync_task_loop
        is_closed = getattr(owner_loop, "is_closed", None)
        if callable(is_closed) and is_closed():
            self._cancel_pending_resync()
            self._sync_generation += 1
            self._sync_task = None
            self._sync_task_loop = None
            self._sync_owner_task_ref = None
            self._sync_owner_loop_ref = None
            self._sync_owner_had_task = False
            self._active_sync_version = None
            self._scheduled_sync_version = None
            self._interrupted_sync_version = None
            self._interrupted_sync_gen = None
            self._last_attempted_sync_version = min(self._last_attempted_sync_version, self._last_synced_version)
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if owner_loop is not running_loop:
            return
        if task.done():
            self._sync_task = None
            self._sync_task_loop = None
            self._scheduled_sync_version = None
            if not task.cancelled():
                exc = task.exception()
                if exc is not None:
                    logger.debug(
                        "Background snapshot sync task exited with error: %s",
                        self._format_endpoint_error(exc, self._sync_endpoints_url),
                    )

    def _schedule_deferred_resync(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        min_version: int | None = None,
        expected_generation: int | None = None,
    ) -> None:
        if (
            self._closing
            or self._closed
            or self._is_detached_loop(loop)
            or loop in self._suppress_auto_sync_loops
            or _is_loop_tearing_down(loop)
        ):
            return
        self._cancel_pending_resync()
        gen = self._sync_generation if expected_generation is None else expected_generation
        handle_box: list[asyncio.Handle | None] = [None]

        def _kick() -> None:
            if self._pending_resync_handle is handle_box[0]:
                self._pending_resync_handle = None
            if gen != self._sync_generation:
                return
            if (
                self._closing
                or self._closed
                or self._is_detached_loop(loop)
                or loop in self._suppress_auto_sync_loops
                or _is_loop_tearing_down(loop)
                or not self._has_pending_snapshot()
            ):
                return
            floor = min_version
            if self._interrupted_sync_version is not None:
                floor = self._interrupted_sync_version if floor is None else max(floor, self._interrupted_sync_version)
            if floor is not None and (self._latest_snapshot is None or self._latest_snapshot.snapshot_version <= floor):
                return
            self._ensure_sync_task()

        handle = loop.call_soon(_kick)
        handle_box[0] = handle
        self._pending_resync_handle = handle

    def _has_pending_snapshot(self) -> bool:
        return (
            self._sync_endpoints_url is not None
            and self._latest_snapshot is not None
            and self._latest_snapshot.snapshot_version > self._last_attempted_sync_version
        )

    async def _run_snapshot_sync_loop(self, task_generation: int) -> None:
        current_task = asyncio.current_task()
        try:
            owner_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            owner_loop = None
        cancelled_version: int | None = None
        sender_cancelled = False
        try:
            while self._has_pending_snapshot():
                if self._is_detached_loop(owner_loop):
                    break
                snapshot = self._latest_snapshot
                assert snapshot is not None
                version = snapshot.snapshot_version
                prev_attempted = self._last_attempted_sync_version
                self._last_attempted_sync_version = version
                if self._interrupted_sync_version is not None and version >= self._interrupted_sync_version:
                    self._interrupted_sync_version = None
                    self._interrupted_sync_gen = None
                self._active_sync_version = version
                inflight_by_id = {
                    ep.server_id: self._local_router.get_inflight_count(ep.server_id) for ep in snapshot.endpoints
                }
                payload = snapshot.to_routing_payload(inflight_by_id=inflight_by_id)
                assert self._sync_endpoints_url is not None
                if owner_loop is not None:
                    upload_task: asyncio.Task[tuple[str, Exception | None]] = owner_loop.create_task(
                        self._run_upload_once(self._sync_endpoints_url, payload, self._sync_timeout_s)
                    )
                else:
                    upload_task = asyncio.create_task(
                        self._run_upload_once(self._sync_endpoints_url, payload, self._sync_timeout_s)
                    )
                reconciled = False
                self._active_upload_task = upload_task
                try:
                    await asyncio.wait({upload_task})
                    outcome = self._reconcile_upload_task(
                        upload_task,
                        version=version,
                        prev_attempted=prev_attempted,
                        task_generation=task_generation,
                        owner_loop=owner_loop,
                    )
                    reconciled = True
                    if outcome == "interrupted":
                        cancelled_version = version
                        if owner_loop is not None and self._is_sync_owner_dead(owner_loop, sender_cancelled=False):
                            await self._retire_loop_session_holder(owner_loop, only_if_idle=False)
                        raise asyncio.CancelledError()
                    if outcome == "loop_shutdown":
                        break
                except asyncio.CancelledError:
                    sender_cancelled = True
                    if not reconciled:
                        self._last_sender_ext_cancelled_gen = task_generation
                        if owner_loop is not None and self._is_sync_owner_dead(owner_loop, sender_cancelled=True):
                            self._suppress_auto_sync_loops.add(owner_loop)
                        if not upload_task.done():
                            upload_task.cancel()
                            while not upload_task.done():
                                try:
                                    await asyncio.wait({upload_task})
                                except asyncio.CancelledError:
                                    continue
                        outcome = self._reconcile_upload_task(
                            upload_task,
                            version=version,
                            prev_attempted=prev_attempted,
                            task_generation=task_generation,
                            owner_loop=owner_loop,
                        )
                        reconciled = True
                        if outcome == "interrupted":
                            cancelled_version = version
                        if owner_loop is not None and self._is_sync_owner_dead(owner_loop, sender_cancelled=True):
                            self._suppress_auto_sync_loops.add(owner_loop)
                            await self._retire_loop_session_holder(owner_loop, only_if_idle=False)
                    raise
                finally:
                    if self._active_upload_task is upload_task:
                        self._active_upload_task = None
                    self._active_sync_version = None
        finally:
            if self._sync_task is current_task:
                self._sync_task = None
                self._sync_task_loop = None
                self._scheduled_sync_version = None
            if (
                not sender_cancelled
                and cancelled_version is None
                and not self._closing
                and not self._closed
                and self._has_pending_snapshot()
                and owner_loop is not None
                and not self._is_detached_loop(owner_loop)
                and owner_loop not in self._suppress_auto_sync_loops
                and not _is_loop_tearing_down(owner_loop)
            ):
                self._schedule_deferred_resync(owner_loop, expected_generation=self._sync_generation)

    def _resolve_interrupted_version(self, task_gen: int, sched_ver: int | None) -> int | None:
        if self._interrupted_sync_gen == task_gen and self._interrupted_sync_version is not None:
            return self._interrupted_sync_version
        return sched_ver

    def _handle_sync_task_exit(
        self,
        task: asyncio.Task[None],
        task_loop: asyncio.AbstractEventLoop,
        task_generation: int,
        scheduled_version: int,
        *,
        suppress_dead_owner: bool,
    ) -> None:
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.debug(
                    "Background snapshot sync task exited with error: %s",
                    self._format_endpoint_error(exc, self._sync_endpoints_url),
                )
            if (
                not self._closing
                and not self._closed
                and not self._is_detached_loop(task_loop)
                and (not suppress_dead_owner or task_loop not in self._suppress_auto_sync_loops)
                and not _is_loop_tearing_down(task_loop)
                and self._has_pending_snapshot()
            ):
                self._schedule_deferred_resync(task_loop, expected_generation=task_generation)
            return
        if self._interrupted_sync_gen != task_generation or self._interrupted_sync_version is None:
            self._record_sync_interruption(scheduled_version, task_generation)
        ext_cancelled = self._last_sender_ext_cancelled_gen == task_generation
        if ext_cancelled:
            self._last_sender_ext_cancelled_gen = None
        owner_dead = self._is_sync_owner_dead(task_loop, sender_cancelled=ext_cancelled)
        if suppress_dead_owner and ext_cancelled and owner_dead:
            self._suppress_auto_sync_loops.add(task_loop)
        interrupted = self._interrupted_sync_version
        if (
            not self._closing
            and not self._closed
            and not owner_dead
            and self._has_pending_snapshot()
            and interrupted is not None
            and self._latest_snapshot is not None
            and self._latest_snapshot.snapshot_version > interrupted
        ):
            self._schedule_deferred_resync(
                task_loop,
                min_version=interrupted,
                expected_generation=task_generation,
            )

    def _on_sync_task_done(
        self,
        task: asyncio.Task[None],
        task_generation: int,
        scheduled_version: int,
    ) -> None:
        if self._sync_task is task:
            self._sync_task = None
            self._sync_task_loop = None
            self._scheduled_sync_version = None
        if task_generation != self._sync_generation:
            if not task.cancelled():
                exc = task.exception()
                if exc is not None:
                    logger.debug(
                        "Superseded snapshot sync task exited with error: %s",
                        self._format_endpoint_error(exc, self._sync_endpoints_url),
                    )
            return
        self._handle_sync_task_exit(
            task,
            task.get_loop(),
            task_generation,
            scheduled_version,
            suppress_dead_owner=True,
        )

    def _ensure_sync_task(
        self,
        *,
        allow_while_closing: bool = False,
        explicit: bool = False,
    ) -> asyncio.Task[None] | None:
        if self._closed or (self._closing and not allow_while_closing):
            return None
        if self._sync_task_starting:
            return self._sync_task
        self._reap_done_sync_task()
        if self._sync_task is not None:
            return self._sync_task
        if not self._has_pending_snapshot():
            return None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        if self._is_detached_loop(loop) or _is_loop_tearing_down(loop):
            return None
        self._record_sync_owner(loop)
        if not explicit and (loop in self._suppress_auto_sync_loops or _is_current_task_unwinding_cancel()):
            return None
        assert self._latest_snapshot is not None
        self._cancel_pending_resync()
        self._sync_generation += 1
        task_generation = self._sync_generation
        scheduled_version = self._latest_snapshot.snapshot_version
        self._scheduled_sync_version = scheduled_version
        self._sync_task_starting = True
        try:
            task = loop.create_task(self._run_snapshot_sync_loop(task_generation))
        finally:
            self._sync_task_starting = False
        if task.done():
            self._scheduled_sync_version = None
            self._handle_sync_task_exit(
                task,
                loop,
                task_generation,
                scheduled_version,
                suppress_dead_owner=False,
            )
            return None
        self._sync_task = task
        self._sync_task_loop = loop
        task.add_done_callback(
            lambda done_task, gen=task_generation, sv=scheduled_version: self._on_sync_task_done(done_task, gen, sv)
        )
        return task

    def sync_pool_snapshot(self, snapshot: PoolSnapshot) -> None:
        """Update embedded fallback state monotonically and schedule coalesced sync."""
        if self._latest_snapshot is not None and snapshot.snapshot_version < self._latest_snapshot.snapshot_version:
            logger.warning(
                "Ignoring stale PoolSnapshot version=%d (current=%d)",
                snapshot.snapshot_version,
                self._latest_snapshot.snapshot_version,
            )
            return
        self._local_router.sync_pool_snapshot(snapshot)
        self._latest_snapshot = snapshot
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            self._record_sync_owner(loop)
        self._ensure_sync_task()

    async def flush_pool_snapshot(self) -> bool:
        """Join the shared snapshot sender and drain accepted updates deterministically."""
        running_loop = asyncio.get_running_loop()
        self._suppress_auto_sync_loops.discard(running_loop)
        self._record_sync_owner(running_loop)
        sent_before = self.snapshot_syncs_sent
        start_seq = self._sync_event_seq
        flush_attempted_versions: set[int] = set()
        while True:
            self._reap_done_sync_task()
            if self._closed or self._sync_endpoints_url is None or self._latest_snapshot is None:
                break
            task = self._sync_task
            if task is None:
                if not self._has_pending_snapshot():
                    break
                pending_version = self._latest_snapshot.snapshot_version
                if (
                    pending_version in flush_attempted_versions
                    or self._version_interrupted_seq.get(pending_version, -1) > start_seq
                ):
                    break
                gen_before = self._sync_generation
                task = self._ensure_sync_task(allow_while_closing=self._closing, explicit=True)
                if task is None:
                    if self._sync_generation != gen_before:
                        flush_attempted_versions.add(pending_version)
                        continue
                    break
                flush_attempted_versions.add(pending_version)
            if self._sync_task_loop is not running_loop:
                logger.debug("Skipping snapshot flush while sender task is owned by another event loop")
                break
            if self._active_sync_version is not None:
                flush_attempted_versions.add(self._active_sync_version)
            task_gen = self._sync_generation
            sched_ver = self._scheduled_sync_version
            await asyncio.wait({task})
            if task.cancelled():
                interrupted = self._resolve_interrupted_version(task_gen, sched_ver)
                if interrupted is not None:
                    flush_attempted_versions.add(interrupted)
            self._reap_done_sync_task()
            if self._sync_task is None and not self._has_pending_snapshot():
                break
        current_version = -1 if self._latest_snapshot is None else self._latest_snapshot.snapshot_version
        preserve_for_aborted_close = (
            self._preserve_session_until_version is not None and current_version <= self._preserve_session_until_version
        )
        if not preserve_for_aborted_close:
            self._preserve_session_until_version = None
        if not self._closing and self._sync_task is None and not preserve_for_aborted_close:
            await self._retire_loop_session_holder(running_loop, only_if_idle=False)
        return self.snapshot_syncs_sent > sent_before

    async def select_decision(self, req: RoutingRequest) -> RoutingDecision:
        """Request a metadata-only routing decision and reserve a local lease."""
        if self._closed:
            if self._fallback_policy == "local":
                decision = self._local_router.select_decision(req)
                self.fallback_decisions += 1
                return decision
            raise RuntimeError("ExternalDecisionRouterAdapter is closed")

        is_half_open_probe = False
        if self._circuit_open_until > 0.0:
            if time.monotonic() < self._circuit_open_until or self._half_open_in_flight:
                self.circuit_open_skips += 1
                return self._fallback_or_raise(req, "circuit breaker open")
            is_half_open_probe = True

        snapshot_version = None if self._latest_snapshot is None else self._latest_snapshot.snapshot_version
        wire_payload = req.to_wire_dict(
            snapshot_version=snapshot_version,
            candidates=self._build_candidates(),
        )
        if is_half_open_probe:
            if self._half_open_in_flight:
                self.circuit_open_skips += 1
                return self._fallback_or_raise(req, "circuit breaker open")
            self._half_open_in_flight = True

        call_generation = self._circuit_generation
        try:
            response = await self._post_json(
                self._decision_url,
                wire_payload,
                self._timeout_s,
                headers=self._headers,
                cancel_cleanup_timeout_s=min(self._timeout_s, 0.01),
                on_unfinished_cleanup=self._retain_unfinished_decision_task,
            )
            target_id = response.get("target_id")
            if not isinstance(target_id, str) or not target_id.strip():
                raise ValueError("External router response missing valid string 'target_id'")
            decode_id = response.get("decode_id")
            if decode_id is not None and (not isinstance(decode_id, str) or not decode_id.strip()):
                raise ValueError("External router response 'decode_id' must be a non-empty string or null")
            raw_meta = response.get("routing_metadata")
            routing_metadata = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
            decision = self._local_router.reserve_decision(
                req,
                target_id=target_id,
                decode_id=decode_id,
                routing_metadata=routing_metadata,
            )
        except Exception as exc:
            err_summary = self._format_endpoint_error(exc, self._decision_url)
            if is_half_open_probe:
                self.remote_errors += 1
                self._consecutive_failures += 1
                self._circuit_open_until = time.monotonic() + self._circuit_breaker_cooldown_s
                self._circuit_generation += 1
                logger.warning(
                    "External router half-open probe failed (consecutive=%d/%d): %s",
                    self._consecutive_failures,
                    self._circuit_breaker_threshold,
                    err_summary,
                )
            elif call_generation == self._circuit_generation:
                self._record_failure(exc)
            else:
                self.remote_errors += 1
            return self._fallback_or_raise(req, err_summary)
        else:
            if is_half_open_probe:
                self._consecutive_failures = 0
                self._circuit_open_until = 0.0
            elif call_generation == self._circuit_generation and self._circuit_open_until == 0.0:
                self._consecutive_failures = 0
            self.remote_decisions += 1
            return decision
        finally:
            if is_half_open_probe:
                self._half_open_in_flight = False

    def release_prefill(self, lease_id: str) -> None:
        """Release the prefill/primary leg of a reservation lease."""
        self._local_router.release_prefill(lease_id)

    def release_decode(self, lease_id: str) -> None:
        """Release the decode leg of a reservation lease."""
        self._local_router.release_decode(lease_id)

    def release_lease(self, lease_id: str) -> None:
        """Release all remaining legs of a reservation lease idempotently."""
        self._local_router.release_lease(lease_id)

    def acquire_server(self, request_id: str, **extra) -> tuple[str, Any]:
        """Delegate legacy single-server acquire to the embedded balancer."""
        return self._local_router.acquire_server(request_id)

    def release_server(self, server_id: str, request_id: str | None = None, **kwargs: Any) -> None:
        """Delegate legacy single-server release to the embedded balancer."""
        if request_id is not None or "request_id" in self.require_release_fields():
            self._local_router.release_server(server_id, request_id=request_id, **kwargs)
            return
        self._local_router.release_server(server_id, **kwargs)

    def retire_stale_request(self, server_id: str, request_id: str | None = None) -> bool:
        """Forward optional request-local stale cleanup to the embedded balancer."""
        retire = getattr(self._local_router, "retire_stale_request", None)
        if callable(retire):
            return bool(retire(server_id, request_id=request_id))
        return False

    def retire_orphaned_legacy(self, server_id: str) -> bool:
        """Forward stale-generation orphan retirement to the embedded balancer."""
        retire = getattr(self._local_router, "retire_orphaned_legacy", None)
        if callable(retire):
            return bool(retire(server_id))
        return False

    def require_acquire_fields(self) -> list[str]:
        """Decision-only adapter never requests raw prompt payloads via legacy RPC."""
        return []

    def require_release_fields(self) -> list[str]:
        """Delegate release identity field requirements to the embedded balancer."""
        req_fields = getattr(self._local_router, "require_release_fields", None)
        if callable(req_fields):
            return list(req_fields())
        return []

    def add_servers(self, servers: dict[str, Any]) -> None:
        """Add servers to the embedded fallback balancer."""
        self._local_router.add_servers(servers)

    def remove_servers(self, server_ids: list[str]) -> None:
        """Remove servers from the embedded fallback balancer."""
        self._local_router.remove_servers(server_ids)

    def get_all_servers(self) -> list[str]:
        """List active server IDs tracked by the embedded balancer."""
        return self._local_router.get_all_servers()

    def get_inflight_count(self, server_id: str) -> int:
        """Return current in-flight count for ``server_id``."""
        return self._local_router.get_inflight_count(server_id)

    def get_total_inflight(self) -> int:
        """Return total in-flight requests across all tracked endpoints."""
        return self._local_router.get_total_inflight()

    def clear_sticky_cache(self) -> dict:
        """Clear sticky caches on the embedded balancer."""
        return self._local_router.clear_sticky_cache()

    def get_status(self) -> dict[str, Any]:
        """Return embedded balancer status together with external router stats."""
        status = self._local_router.get_status()
        status["external_router"] = {
            "decision_url": _redact_url_for_log(self._decision_url),
            "sync_endpoints_url": _redact_url_for_log(self._sync_endpoints_url),
            "timeout_ms": self._timeout_s * 1000.0,
            "fallback_policy": self._fallback_policy,
            "last_synced_version": self._last_synced_version,
            "consecutive_failures": self._consecutive_failures,
            "circuit_open": self._circuit_open_until > 0.0 and time.monotonic() < self._circuit_open_until,
            "remote_decisions": self.remote_decisions,
            "remote_errors": self.remote_errors,
            "fallback_decisions": self.fallback_decisions,
            "circuit_open_skips": self.circuit_open_skips,
            "snapshot_syncs_sent": self.snapshot_syncs_sent,
            "snapshot_sync_errors": self.snapshot_sync_errors,
        }
        return status

    async def _run_detach_loop(self, state: dict[str, bool]) -> None:
        running_loop = asyncio.get_running_loop()
        self._detached_loops.add(running_loop)
        self._preserve_session_until_version = None
        if self._pending_resync_handle is not None and (
            (self._sync_owner_loop_ref is not None and self._sync_owner_loop_ref() is running_loop)
            or self._sync_task_loop is running_loop
        ):
            self._cancel_pending_resync()
        self._reap_done_sync_task()
        task = self._sync_task
        if task is not None and self._sync_task_loop is running_loop:
            if state["cancel_inflight"] and not state["cancel_sent"] and not task.done():
                state["cancel_sent"] = True
                task.cancel()
            await asyncio.wait({task})
            if not task.cancelled():
                exc = task.exception()
                if exc is not None:
                    logger.debug(
                        "Snapshot sync task failed during detach_loop: %s",
                        self._format_endpoint_error(exc, self._sync_endpoints_url),
                    )
            self._reap_done_sync_task()
        await self._drain_unfinished_decision_tasks(running_loop)
        await self._retire_loop_session_holder(running_loop, only_if_idle=False)

    async def detach_loop(self, *, cancel_inflight: bool = False) -> None:
        """Suspend background syncs and retire loop-owned resources without closing the adapter.

        ``asyncio.run()`` and ``asyncio.Runner`` teardowns automatically
        suppress orphan background snapshot-sync tasks and retire any in-flight
        sender's session. Callers reusing an adapter across multiple event
        loops after idle HTTP traffic (``select_decision()`` or
        already-completed background syncs without explicit
        ``flush_pool_snapshot()``), or managing manual event loops
        (``asyncio.new_event_loop()`` with custom bulk task cancellation and
        ``gather``), must call ``await adapter.detach_loop()`` before exiting
        the creating loop or cancelling remaining tasks (or
        ``await adapter.aclose()`` on the creating loop when done).
        """
        running_loop = asyncio.get_running_loop()
        entry = self._active_detaches.get(running_loop)
        if entry is not None and entry[0].done():
            self._active_detaches.pop(running_loop, None)
            entry = None
        if entry is None:
            state = {"cancel_inflight": cancel_inflight, "cancel_sent": False}
            detach_task: asyncio.Task[None] = running_loop.create_task(self._run_detach_loop(state))
            if not detach_task.done():
                entry_pair = (detach_task, state)
                running_loop_ref = weakref.ref(running_loop)
                self._active_detaches[running_loop] = entry_pair

                def _cleanup_detach(
                    done_task: asyncio.Task[None],
                    loop_ref: weakref.ReferenceType[asyncio.AbstractEventLoop] = running_loop_ref,
                    expected_entry: tuple[asyncio.Task[None], dict[str, bool]] = entry_pair,
                ) -> None:
                    lp = loop_ref()
                    if lp is not None and self._active_detaches.get(lp) is expected_entry:
                        self._active_detaches.pop(lp, None)
                    if not done_task.cancelled():
                        done_task.exception()

                detach_task.add_done_callback(_cleanup_detach)
        else:
            detach_task, state = entry
            if cancel_inflight and not state["cancel_sent"]:
                state["cancel_inflight"] = True
                task = self._sync_task
                if task is not None and self._sync_task_loop is running_loop and not task.done():
                    state["cancel_sent"] = True
                    task.cancel()
        if not detach_task.done():
            await asyncio.wait({detach_task})
        if not detach_task.cancelled():
            exc = detach_task.exception()
            if exc is not None:
                raise exc

    async def aclose(self) -> None:
        """Drain the shared snapshot sender and close any loop-owned HTTP session."""
        running_loop = asyncio.get_running_loop()
        self._suppress_auto_sync_loops.discard(running_loop)
        self._record_sync_owner(running_loop)
        start_seq = self._sync_event_seq
        close_attempted_versions: set[int] = set()
        yielded_idle = False
        drain_completed = False
        self._closing = True
        try:
            while True:
                self._reap_done_sync_task()
                task = self._sync_task
                if task is not None and self._sync_task_loop is running_loop:
                    if self._active_sync_version is not None:
                        close_attempted_versions.add(self._active_sync_version)
                    if task.done():
                        if task.cancelled() and self._interrupted_sync_version is not None:
                            close_attempted_versions.add(self._interrupted_sync_version)
                        self._reap_done_sync_task()
                        await asyncio.sleep(0)
                        yielded_idle = True
                        continue
                    # asyncio.wait propagates caller cancellation on Python 3.10+ without
                    # cancelling the sender task or relying on Task.cancelling().
                    task_gen = self._sync_generation
                    sched_ver = self._scheduled_sync_version
                    await asyncio.wait({task})
                    if task.cancelled():
                        interrupted = self._resolve_interrupted_version(task_gen, sched_ver)
                        if interrupted is not None:
                            close_attempted_versions.add(interrupted)
                    else:
                        exc = task.exception()
                        if exc is not None:
                            logger.debug(
                                "Snapshot sync task failed during aclose: %s",
                                self._format_endpoint_error(exc, self._sync_endpoints_url),
                            )
                    self._reap_done_sync_task()
                    # Yield once so callbacks queued immediately before task exit
                    # (e.g. call_soon(sync_pool_snapshot, v2)) are drained before close.
                    await asyncio.sleep(0)
                    yielded_idle = True
                    continue
                if task is not None and self._sync_task_loop is not running_loop:
                    logger.debug("Skipping snapshot sync task owned by another event loop")
                    break
                if not yielded_idle:
                    # Also drain already-queued call_soon callbacks when entering on an idle sender.
                    await asyncio.sleep(0)
                    yielded_idle = True
                    continue
                if self._has_pending_snapshot():
                    assert self._latest_snapshot is not None
                    pending_version = self._latest_snapshot.snapshot_version
                    if (
                        pending_version in close_attempted_versions
                        or self._version_interrupted_seq.get(pending_version, -1) > start_seq
                    ):
                        break
                    gen_before = self._sync_generation
                    next_task = self._ensure_sync_task(allow_while_closing=True, explicit=True)
                    if next_task is None:
                        if self._sync_generation != gen_before:
                            close_attempted_versions.add(pending_version)
                            if self._interrupted_sync_version is not None:
                                close_attempted_versions.add(self._interrupted_sync_version)
                            self._reap_done_sync_task()
                            await asyncio.sleep(0)
                            continue
                        break
                    close_attempted_versions.add(pending_version)
                    continue
                break
            self._closed = True
            drain_completed = True
        finally:
            self._closing = False
            if drain_completed:
                self._preserve_session_until_version = None
                self._cancel_pending_resync()
                await self._drain_unfinished_decision_tasks(running_loop)
                await self._retire_loop_session_holder(running_loop, only_if_idle=False)
            elif not self._closed:
                self._preserve_session_until_version = (
                    -1 if self._latest_snapshot is None else self._latest_snapshot.snapshot_version
                )
                if self._has_pending_snapshot():
                    self._schedule_deferred_resync(
                        running_loop,
                        min_version=self._interrupted_sync_version,
                        expected_generation=self._sync_generation,
                    )


__all__ = ["ExternalDecisionRouterAdapter"]
