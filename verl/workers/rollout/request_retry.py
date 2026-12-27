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
"""Level 0 request-retry primitives for rollout LLM requests (RFC #8380 §3.1).

This module is pure Python (no vLLM, SGLang, torch, or top-level Ray imports) so
error classification, retry policy calculation, and sliding-window escalation
tracking stay lightweight and CPU-testable. Everything is gated off by default
via ``rollout.fault_tolerance.request_retry.enabled=False``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import errno
import inspect
import itertools
import logging
import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Engine/actor death classes belong to Level 1 in-place restart (#8856), not
# Level 0 request retry. Matched across the MRO anywhere on the exception graph
# (with Ray's transient ``ActorUnavailableError`` explicitly exempted).
ENGINE_FAILURE_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "EngineDeadError",
        "ActorDiedError",
        "RayActorError",
        "WorkerCrashedError",
        "NodeDiedError",
        "LocalRayletDiedError",
        "OwnerDiedError",
    }
)

# HTTP status codes considered transient at the request/link layer.
# Client/validation errors (e.g. 400, 401, 403, 404, 422) are never retried.
RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})

# gRPC status codes treated as transient on Ray ``RpcError`` instances:
# UNKNOWN (2), DEADLINE_EXCEEDED (4), RESOURCE_EXHAUSTED (8), ABORTED (10), UNAVAILABLE (14).
_TRANSIENT_GRPC_CODES: frozenset[int] = frozenset({2, 4, 8, 10, 14})
_TRANSIENT_GRPC_CODE_NAMES: frozenset[str] = frozenset(
    {
        "UNKNOWN",
        "DEADLINE_EXCEEDED",
        "RESOURCE_EXHAUSTED",
        "ABORTED",
        "UNAVAILABLE",
    }
)

_NON_RETRYABLE_TYPES: tuple[type[BaseException], ...] = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    AssertionError,
    NotImplementedError,
    SyntaxError,
    LookupError,
    ArithmeticError,
    MemoryError,
)

_NON_RETRYABLE_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "AuthenticationError",
        "VLLMValidationError",
        "ValidationError",
        "JSONDecodeError",
        "TaskCancelledError",
    }
)

_TRANSIENT_ERRNOS: frozenset[int] = frozenset(
    {
        errno.ECONNRESET,
        errno.ECONNREFUSED,
        errno.ECONNABORTED,
        errno.EPIPE,
        errno.ETIMEDOUT,
        errno.EHOSTUNREACH,
        errno.ENETUNREACH,
        errno.EAGAIN,
        errno.EWOULDBLOCK,
    }
)

TRANSIENT_ERROR_CLASS_NAMES: frozenset[str] = frozenset(
    {
        # Ray transport / transient scheduling errors
        "RpcError",
        "GetTimeoutError",
        "ObjectFetchTimedOutError",
        "RayChannelError",
        "RayChannelTimeoutError",
        "RayDirectTransportError",
        "ActorUnavailableError",
        "ObjectLostError",
        "GcsPassiveError",
        # aiohttp
        "ClientConnectionError",
        "ClientConnectorError",
        "ClientOSError",
        "ClientPayloadError",
        "ServerDisconnectedError",
        "ServerTimeoutError",
        # httpx
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "ConnectError",
        "ReadError",
        "WriteError",
        "RemoteProtocolError",
        # requests / urllib3
        "Timeout",
        "ReadTimeoutError",
        "ProtocolError",
        # OpenAI / HTTP client wrappers
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
        "InternalServerError",
        "ServiceUnavailableError",
    }
)

# Bounds for non-blocking escalation delivery and memory retention.
MAX_RECENT_ERROR_CLASSES = 16
MAX_EVENTS_PER_REPLICA = 4096
DEFAULT_MAX_PENDING_CALLBACKS = 8
DEFAULT_CALLBACK_TIMEOUT_S = 5.0
DEFAULT_MAX_TRACKED_HISTORY = 256


def _safe_getattr(obj: Any, attr: str, default: Any = None) -> Any:
    """Read ``obj.<attr>`` while insulating classification from raising descriptors."""
    try:
        return getattr(obj, attr, default)
    except Exception:
        return default


def _as_hashable_int(value: Any) -> Optional[int]:
    """Return a plain ``int`` iff ``value`` is a hashable non-bool ``int``, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    try:
        hash(value)
        return int(value)
    except Exception:
        return None


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    """Read a config field from either a mapping (e.g. DictConfig) or an object."""
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean; got {value!r} ({type(value).__name__}).")
    return value


def _require_int(value: Any, name: str, *, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ValueError(f"{name} must be an integer >= {min_value}; got {value!r}.")
    return value


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: Optional[float] = None,
    gt_zero: bool = False,
) -> float:
    if value is None:
        raise ValueError(f"{name} must be a finite number; got None.")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number; got {value!r} ({type(value).__name__}).")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    if gt_zero and result <= 0.0:
        raise ValueError(f"{name} must be a finite number > 0; got {value!r}.")
    if min_value is not None and result < min_value:
        raise ValueError(f"{name} must be a finite number >= {min_value}; got {value!r}.")
    return result


def callable_accepts_kwarg(fn: Any, kwarg_name: str) -> bool:
    """Return True iff ``fn`` can bind ``kwarg_name`` as a keyword argument.

    Uninspectable callables (raising ``TypeError`` / ``ValueError`` from
    ``inspect.signature``) and explicit positional-only (or ``*args``)
    parameters return ``False`` even when ``**kwargs`` is also present.
    """
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    param = params.get(kwarg_name)
    if param is not None:
        return param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _collect_exception_graph(exc: BaseException) -> tuple[list[BaseException], dict[int, set[int]]]:
    """BFS-traverse ``__cause__``, Ray ``.cause``, and unsuppressed ``__context__`` (cycle-safe)."""
    nodes: list[BaseException] = []
    parents_by_id: dict[int, set[int]] = {}
    seen: set[int] = {id(exc)}
    queue: deque[BaseException] = deque([exc])

    while queue:
        cur = queue.popleft()
        cur_id = id(cur)
        nodes.append(cur)
        children: list[Any] = [
            _safe_getattr(cur, "__cause__", None),
            _safe_getattr(cur, "cause", None),
        ]
        if not bool(_safe_getattr(cur, "__suppress_context__", False)):
            children.append(_safe_getattr(cur, "__context__", None))
        for child in children:
            if not isinstance(child, BaseException):
                continue
            child_id = id(child)
            parents_by_id.setdefault(child_id, set()).add(cur_id)
            if child_id not in seen:
                seen.add(child_id)
                queue.append(child)
    return nodes, parents_by_id


def _extract_http_statuses(node: BaseException) -> list[int]:
    """Extract all valid hashable non-bool integer HTTP status codes on a single exception node."""
    statuses: list[int] = []
    for attr in ("status", "status_code"):
        code = _as_hashable_int(_safe_getattr(node, attr, None))
        if code is not None:
            statuses.append(code)
    response = _safe_getattr(node, "response", None)
    if response is not None:
        code = _as_hashable_int(_safe_getattr(response, "status_code", None))
        if code is not None:
            statuses.append(code)
    return statuses


def _is_engine_failure_node(node: BaseException) -> bool:
    """Return True for engine/actor death classes (exempting Ray ``ActorUnavailableError``)."""
    mro_names = {cls.__name__ for cls in type(node).__mro__}
    if "ActorUnavailableError" in mro_names:
        return False
    return bool(mro_names & ENGINE_FAILURE_CLASS_NAMES)


def _classify_rpc_code(node: BaseException) -> Optional[bool]:
    """Return ``True`` for transient gRPC ``rpc_code``, ``False`` for permanent, ``None`` if absent."""
    raw_code = _safe_getattr(node, "rpc_code", None)
    if raw_code is None:
        return None
    if isinstance(raw_code, bool):
        return False
    if isinstance(raw_code, int):
        code = _as_hashable_int(raw_code)
        return None if code is None else (code in _TRANSIENT_GRPC_CODES)
    if isinstance(raw_code, (tuple, list)) and raw_code:
        head = raw_code[0]
        if isinstance(head, int) and not isinstance(head, bool):
            code = _as_hashable_int(head)
            return None if code is None else (code in _TRANSIENT_GRPC_CODES)
    enum_value = _safe_getattr(raw_code, "value", None)
    if isinstance(enum_value, int) and not isinstance(enum_value, bool):
        code = _as_hashable_int(enum_value)
        return None if code is None else (code in _TRANSIENT_GRPC_CODES)
    if isinstance(enum_value, (tuple, list)) and enum_value:
        head = enum_value[0]
        if isinstance(head, int) and not isinstance(head, bool):
            code = _as_hashable_int(head)
            return None if code is None else (code in _TRANSIENT_GRPC_CODES)
    raw_name = raw_code if isinstance(raw_code, str) else _safe_getattr(raw_code, "name", None)
    if isinstance(raw_name, str):
        normalized = raw_name.strip().upper()
        if "." in normalized:
            normalized = normalized.rsplit(".", 1)[-1]
        return normalized in _TRANSIENT_GRPC_CODE_NAMES
    return False


def _is_non_retryable_node(node: BaseException) -> bool:
    """Return True for permanent validation/auth/client/programming errors across the MRO."""
    if isinstance(node, _NON_RETRYABLE_TYPES):
        return True
    return any(cls.__name__ in _NON_RETRYABLE_CLASS_NAMES for cls in type(node).__mro__)


def _is_transient_node(node: BaseException) -> bool:
    """Return True if a single exception node represents a transient transport error."""
    if _is_non_retryable_node(node):
        return False
    if isinstance(node, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
        return True
    if isinstance(node, OSError):
        node_errno = _as_hashable_int(_safe_getattr(node, "errno", None))
        if node_errno is not None and node_errno in _TRANSIENT_ERRNOS:
            return True
    return type(node).__name__ in TRANSIENT_ERROR_CLASS_NAMES


def is_transient_request_error(exc: BaseException) -> bool:
    """Return True iff ``exc`` is a transient request- or link-level failure.

    Strict veto ordering over the full exception graph (``__cause__``, Ray
    ``.cause``, and unsuppressed ``__context__``):
    1. Top-level non-``Exception`` base errors return False.
    2. Engine/actor death classes (via MRO, exempting ``ActorUnavailableError``)
       belong to Level 1 restart (#8856) and return False.
    3. Non-``Exception`` nodes (including ``asyncio.CancelledError``) return False,
       except an ``asyncio.CancelledError`` whose direct parent(s) are strictly
       ``TimeoutError`` / ``asyncio.TimeoutError`` (Python 3.11+ ``asyncio.wait_for()``,
       even when wrapped inside ``RayTaskError``).
    4. Client/validation/programming errors return False.
    5. Any permanent gRPC ``rpc_code`` vetoes retry immediately.
    6. Any non-retryable integer HTTP status anywhere on the chain vetoes retry
       immediately, even when an outer wrapper carries 503.
    7. Transient gRPC codes or transport/timeout/connection classes return True.
    8. Unknown errors (e.g. bare ``RuntimeError``) fail closed (return False).
    """
    if not isinstance(exc, Exception):
        return False
    nodes, parents_by_id = _collect_exception_graph(exc)
    if not nodes:
        return False
    node_by_id = {id(n): n for n in nodes}

    # Veto 1: engine/actor death (Level 1 takes precedence).
    if any(_is_engine_failure_node(n) for n in nodes):
        return False

    # Veto 2: non-Exception BaseExceptions / cancellation (allow only direct
    # TimeoutError -> CancelledError from asyncio.wait_for).
    for node in nodes:
        if isinstance(node, Exception):
            continue
        if node is exc or not isinstance(node, asyncio.CancelledError):
            return False
        parent_ids = parents_by_id.get(id(node))
        if not parent_ids or not all(
            isinstance(node_by_id[pid], (TimeoutError, asyncio.TimeoutError)) for pid in parent_ids
        ):
            return False

    # Veto 3: permanent validation/auth/client/programming errors (before ConnectionError).
    if any(_is_non_retryable_node(n) for n in nodes):
        return False

    # Veto 4: permanent gRPC rpc_code anywhere in the graph.
    rpc_verdicts = [verdict for n in nodes if (verdict := _classify_rpc_code(n)) is not None]
    if any(verdict is False for verdict in rpc_verdicts):
        return False

    # Veto 5: contradictory HTTP statuses — any permanent status on any node vetoes retry.
    http_statuses = [status for n in nodes for status in _extract_http_statuses(n)]
    if http_statuses:
        return all(status in RETRYABLE_HTTP_STATUS_CODES for status in http_statuses)

    return any(verdict is True for verdict in rpc_verdicts) or any(_is_transient_node(n) for n in nodes)


def classify_transient_error(exc: BaseException) -> str:
    """Return a concise, stable label for passive transient-failure reporting."""
    nodes, _ = _collect_exception_graph(exc)
    http_statuses = [status for n in nodes for status in _extract_http_statuses(n)]
    if http_statuses:
        for status in http_statuses:
            if status not in RETRYABLE_HTTP_STATUS_CODES:
                return f"HTTP{status}"
        return f"HTTP{http_statuses[0]}"
    for node in reversed(nodes):
        if _is_transient_node(node):
            return type(node).__name__
    return type(nodes[-1]).__name__ if nodes else type(exc).__name__


def server_identity(server: Any) -> str:
    """Return a stable, pickle-free identity string for a server handle or stub."""
    actor_id = _safe_getattr(server, "_actor_id", None)
    if actor_id is not None:
        hex_fn = _safe_getattr(actor_id, "hex", None)
        if callable(hex_fn):
            try:
                return f"ray:{hex_fn()}"
            except Exception:
                pass
        return f"ray:{actor_id}"
    if isinstance(server, (str, bytes, int)):
        return f"val:{type(server).__name__}:{server!r}"
    return f"obj:{id(server)}"


def validate_request_retry_fields(
    *,
    max_retries: Any,
    initial_backoff_s: Any,
    max_backoff_s: Any,
    backoff_multiplier: Any,
    prefer_healthy_replica: Any,
    escalation_window_s: Any,
    escalation_threshold: Any,
    escalation_cooldown_s: Any,
) -> dict[str, Any]:
    """Strictly validate Level 0 retry parameters (no string truthiness or bool numerics)."""
    v_max_retries = _require_int(max_retries, "max_retries", min_value=0)
    v_initial_backoff_s = _require_finite_float(initial_backoff_s, "initial_backoff_s", min_value=0.0)
    v_max_backoff_s = _require_finite_float(max_backoff_s, "max_backoff_s", min_value=v_initial_backoff_s)
    v_backoff_multiplier = _require_finite_float(backoff_multiplier, "backoff_multiplier", min_value=1.0)
    v_prefer_healthy = _require_bool(prefer_healthy_replica, "prefer_healthy_replica")
    v_window_s = _require_finite_float(escalation_window_s, "escalation_window_s", gt_zero=True)
    v_threshold = _require_int(escalation_threshold, "escalation_threshold", min_value=1)
    v_cooldown_s = _require_finite_float(escalation_cooldown_s, "escalation_cooldown_s", min_value=0.0)
    return {
        "max_retries": v_max_retries,
        "initial_backoff_s": v_initial_backoff_s,
        "max_backoff_s": v_max_backoff_s,
        "backoff_multiplier": v_backoff_multiplier,
        "prefer_healthy_replica": v_prefer_healthy,
        "escalation_window_s": v_window_s,
        "escalation_threshold": v_threshold,
        "escalation_cooldown_s": v_cooldown_s,
    }


@dataclass(frozen=True)
class RequestRetryPolicy:
    """Resolved runtime policy for Level 0 transient request retry."""

    max_retries: int = 2
    initial_backoff_s: float = 0.5
    max_backoff_s: float = 5.0
    backoff_multiplier: float = 2.0
    prefer_healthy_replica: bool = True
    escalation_window_s: float = 60.0
    escalation_threshold: int = 5
    escalation_cooldown_s: float = 30.0

    def __post_init__(self) -> None:
        validate_request_retry_fields(
            max_retries=self.max_retries,
            initial_backoff_s=self.initial_backoff_s,
            max_backoff_s=self.max_backoff_s,
            backoff_multiplier=self.backoff_multiplier,
            prefer_healthy_replica=self.prefer_healthy_replica,
            escalation_window_s=self.escalation_window_s,
            escalation_threshold=self.escalation_threshold,
            escalation_cooldown_s=self.escalation_cooldown_s,
        )

    @classmethod
    def from_config(cls, cfg: Any) -> Optional[RequestRetryPolicy]:
        """Build a policy when ``cfg.enabled`` is strictly ``True``; return ``None`` when ``False``."""
        if cfg is None:
            return None
        enabled = _require_bool(_cfg_get(cfg, "enabled", False), "enabled")
        if not enabled:
            return None
        validated = validate_request_retry_fields(
            max_retries=_cfg_get(cfg, "max_retries", 2),
            initial_backoff_s=_cfg_get(cfg, "initial_backoff_s", 0.5),
            max_backoff_s=_cfg_get(cfg, "max_backoff_s", 5.0),
            backoff_multiplier=_cfg_get(cfg, "backoff_multiplier", 2.0),
            prefer_healthy_replica=_cfg_get(cfg, "prefer_healthy_replica", True),
            escalation_window_s=_cfg_get(cfg, "escalation_window_s", 60.0),
            escalation_threshold=_cfg_get(cfg, "escalation_threshold", 5),
            escalation_cooldown_s=_cfg_get(cfg, "escalation_cooldown_s", 30.0),
        )
        return cls(**validated)

    def backoff_for_retry(self, retry_index: int) -> float:
        """Compute saturating exponential backoff (seconds) for 1-based ``retry_index``."""
        _require_int(retry_index, "retry_index", min_value=1)
        if self.initial_backoff_s <= 0.0 or self.max_backoff_s <= 0.0:
            return 0.0
        if retry_index == 1 or self.backoff_multiplier == 1.0 or self.initial_backoff_s >= self.max_backoff_s:
            return min(self.max_backoff_s, self.initial_backoff_s)
        steps = retry_index - 1
        log_mult = math.log(self.backoff_multiplier)
        log_init = math.log(self.initial_backoff_s)
        log_max = math.log(self.max_backoff_s)
        log_delay = log_init + steps * log_mult
        if log_delay >= log_max:
            return self.max_backoff_s
        if steps * log_mult < 700.0:
            return min(self.max_backoff_s, self.initial_backoff_s * (self.backoff_multiplier**steps))
        return min(self.max_backoff_s, math.exp(log_delay))


@dataclass(frozen=True)
class TransientFailureEscalation:
    """Payload emitted when repeated transient failures hit one replica in-window."""

    server_id: str
    failure_count: int
    window_s: float
    threshold: int
    last_error_class: str
    timestamp: float
    recent_error_classes: tuple[str, ...]
    server_identity: Optional[str] = None


async def _await_callback(awaitable: Any) -> Any:
    return await awaitable


class TransientFailureTracker:
    """Per-replica sliding-window counter with bounded, non-blocking escalation delivery.

    Designed for serialized access on ``LLMServerManager``'s event loop:
    ``record_failure`` runs in O(1) amortized (never scanning all active IDs),
    preserves live cooldowns and active windows for every registered/active
    replica, bounds retired escalation history in O(1) via an LRU
    ``OrderedDict``, bounds payload error history to the last
    ``MAX_RECENT_ERROR_CLASSES`` entries, and dispatches sync callbacks through
    a dedicated bounded ``ThreadPoolExecutor`` whose capacity slot stays held
    until the underlying callable actually exits (even past timeout).
    """

    def __init__(
        self,
        *,
        window_s: float = 60.0,
        escalation_threshold: int = 5,
        escalation_cooldown_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        on_escalation: Optional[Callable[[TransientFailureEscalation], Any]] = None,
        max_pending_callbacks: int = DEFAULT_MAX_PENDING_CALLBACKS,
        callback_timeout_s: float = DEFAULT_CALLBACK_TIMEOUT_S,
        max_tracked_history: int = DEFAULT_MAX_TRACKED_HISTORY,
    ) -> None:
        self._window_s = _require_finite_float(window_s, "window_s", gt_zero=True)
        self._escalation_threshold = _require_int(escalation_threshold, "escalation_threshold", min_value=1)
        self._escalation_cooldown_s = _require_finite_float(
            escalation_cooldown_s, "escalation_cooldown_s", min_value=0.0
        )
        self._max_pending_callbacks = _require_int(max_pending_callbacks, "max_pending_callbacks", min_value=1)
        self._callback_timeout_s = _require_finite_float(callback_timeout_s, "callback_timeout_s", gt_zero=True)
        self._max_tracked_history = _require_int(max_tracked_history, "max_tracked_history", min_value=1)
        self._event_maxlen = max(MAX_EVENTS_PER_REPLICA, self._escalation_threshold)
        self._clock = clock
        self._on_escalation = on_escalation
        # Active state (never evicted while window or cooldown is still live).
        self._events: dict[str, deque[tuple[float, str]]] = {}
        self._last_escalated_at: dict[str, float] = {}
        self._active_escalations: dict[str, int] = {}
        self._last_activity: OrderedDict[str, float] = OrderedDict()
        # Bounded retired/expired history (O(1) LRU eviction into aggregate counter).
        self._retired_escalations: OrderedDict[str, int] = OrderedDict()
        self._archived_escalations = 0
        self._dropped_escalations = 0
        self._ignored_unregistered_reports = 0
        self._ignored_stale_reports = 0
        # Bounded callback execution state.
        self._callback_lock = threading.Lock()
        self._active_callbacks = 0
        self._closed = False
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._pending_tasks: set[asyncio.Task] = set()

    def _is_closed(self) -> bool:
        with self._callback_lock:
            return self._closed

    def _submit_sync_callback(
        self,
        callback: Callable[[TransientFailureEscalation], Any],
        escalation: TransientFailureEscalation,
    ) -> Optional[concurrent.futures.Future]:
        """Submit a sync callback under ``_callback_lock`` so ``close()`` cannot be undone."""
        with self._callback_lock:
            if self._closed:
                return None
            if self._executor is None:
                self._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=self._max_pending_callbacks,
                    thread_name_prefix="verl-retry-esc",
                )
            return self._executor.submit(callback, escalation)

    def close(self) -> None:
        """Permanently shut down callback dispatch without blocking callers.

        Marks the tracker closed under ``_callback_lock`` so queued delivery
        tasks cannot recreate the executor; threads already running user code
        cannot be forcibly stopped by ``shutdown(wait=False)``.
        """
        with self._callback_lock:
            self._closed = True
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=False)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _try_acquire_callback_slot(self) -> Optional[Callable[[], None]]:
        with self._callback_lock:
            if self._closed:
                return None
            if self._active_callbacks >= self._max_pending_callbacks:
                self._dropped_escalations += 1
                return None
            self._active_callbacks += 1
        released = False

        def _release_slot_once() -> None:
            nonlocal released
            with self._callback_lock:
                if not released:
                    released = True
                    self._active_callbacks = max(0, self._active_callbacks - 1)

        return _release_slot_once

    def _get_active_callbacks(self) -> int:
        with self._callback_lock:
            return self._active_callbacks

    def _archive_to_retired(self, server_id: str) -> None:
        count = self._active_escalations.pop(server_id, 0)
        if count <= 0:
            return
        prev = self._retired_escalations.pop(server_id, 0)
        self._retired_escalations[server_id] = prev + count
        while len(self._retired_escalations) > self._max_tracked_history:
            _, evicted = self._retired_escalations.popitem(last=False)
            self._archived_escalations += evicted

    def _is_completely_expired(self, server_id: str, now: float) -> bool:
        last_ts = self._last_activity.get(server_id)
        if last_ts is None:
            return True
        if (now - last_ts) < self._window_s:
            return False
        last_esc = self._last_escalated_at.get(server_id)
        if last_esc is not None and (now - last_esc) < self._escalation_cooldown_s:
            return False
        return True

    def _evict_expired_head(self, now: float, *, limit: int = 2) -> None:
        """O(1) amortized retirement of completely expired entries from the oldest end."""
        evicted = 0
        while self._last_activity and evicted < limit:
            oldest_sid = next(iter(self._last_activity))
            if not self._is_completely_expired(oldest_sid, now):
                break
            self._last_activity.pop(oldest_sid, None)
            self._events.pop(oldest_sid, None)
            self._last_escalated_at.pop(oldest_sid, None)
            self._archive_to_retired(oldest_sid)
            evicted += 1

    def _sweep_expired(self, now: float) -> None:
        """Retire all completely expired entries and drop empty event deques."""
        for server_id in list(self._last_activity):
            if self._is_completely_expired(server_id, now):
                self._last_activity.pop(server_id, None)
                self._events.pop(server_id, None)
                self._last_escalated_at.pop(server_id, None)
                self._archive_to_retired(server_id)
            else:
                events = self._prune_existing(server_id, now)
                if events is not None and not events:
                    # Cooldown is still live: drop empty event deque, keep _last_escalated_at.
                    self._events.pop(server_id, None)

    def _prune_existing(self, server_id: str, now: float) -> Optional[deque[tuple[float, str]]]:
        events = self._events.get(server_id)
        if events is None:
            return None
        while events and (now - events[0][0]) >= self._window_s:
            events.popleft()
        return events

    def _prune(self, server_id: str, now: float) -> deque[tuple[float, str]]:
        events = self._prune_existing(server_id, now)
        if events is None:
            events = deque(maxlen=self._event_maxlen)
            self._events[server_id] = events
        return events

    def _on_escalation_task_done(
        self,
        task: asyncio.Task,
        *,
        is_started: Callable[[], bool],
        release_slot_once: Callable[[], None],
    ) -> None:
        self._pending_tasks.discard(task)
        if not is_started():
            # Cancelled before the delivery coroutine executed its first instruction:
            # return the reserved slot exactly once here.
            release_slot_once()
            return
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.warning("transient failure escalation task failed: %s", exc, exc_info=exc)

    async def _deliver_escalation(
        self,
        callback: Callable[[TransientFailureEscalation], Any],
        escalation: TransientFailureEscalation,
        release_slot_once: Callable[[], None],
        mark_started: Callable[[], None],
    ) -> None:
        mark_started()
        coro_task: Optional[asyncio.Task] = None
        cf_fut: Optional[concurrent.futures.Future] = None
        worker_owner = "unclaimed"
        try:
            if self._is_closed():
                return
            if inspect.iscoroutinefunction(callback):
                coro = callback(escalation)
                try:
                    coro_task = asyncio.create_task(coro)
                except BaseException:
                    if inspect.iscoroutine(coro):
                        coro.close()
                    raise
                done, _ = await asyncio.wait({coro_task}, timeout=self._callback_timeout_s)
                if coro_task not in done:
                    logger.warning(
                        "transient failure escalation callback timed out after %.2fs for %s",
                        self._callback_timeout_s,
                        escalation.server_id,
                    )
                    coro_task.cancel()
                    try:
                        await coro_task
                    except BaseException:
                        pass
                else:
                    exc = coro_task.exception()
                    if exc is not None:
                        logger.warning(
                            "transient failure escalation callback failed for %s",
                            escalation.server_id,
                            exc_info=exc,
                        )
                return

            loop = asyncio.get_running_loop()
            cf_fut = self._submit_sync_callback(callback, escalation)
            if cf_fut is None:
                return
            aio_fut = asyncio.wrap_future(cf_fut, loop=loop)
            done, _ = await asyncio.wait({aio_fut}, timeout=self._callback_timeout_s)
            if aio_fut not in done:
                logger.warning(
                    "transient failure escalation callback timed out after %.2fs for %s",
                    self._callback_timeout_s,
                    escalation.server_id,
                )
                # Hold capacity slot until the running worker thread actually exits.
                try:
                    late_result = await aio_fut
                except Exception:
                    worker_owner = "claimed"
                    logger.warning(
                        "transient failure escalation callback failed for %s",
                        escalation.server_id,
                        exc_info=True,
                    )
                    return
                worker_owner = "claimed"
                if inspect.iscoroutine(late_result):
                    late_result.close()
                    worker_owner = "closed"
                return
            try:
                result = aio_fut.result()
            except Exception:
                worker_owner = "claimed"
                logger.warning(
                    "transient failure escalation callback failed for %s",
                    escalation.server_id,
                    exc_info=True,
                )
                return
            worker_owner = "claimed"
            if inspect.isawaitable(result):
                if self._is_closed() or loop.is_closed():
                    if inspect.iscoroutine(result):
                        result.close()
                    worker_owner = "closed"
                    return
                target = result if inspect.iscoroutine(result) else _await_callback(result)
                try:
                    coro_task = loop.create_task(target)
                except BaseException:
                    if inspect.iscoroutine(target):
                        target.close()
                    if target is not result and inspect.iscoroutine(result):
                        result.close()
                    worker_owner = "closed"
                    raise
                worker_owner = "transferred"
                done_await, _ = await asyncio.wait({coro_task}, timeout=self._callback_timeout_s)
                if coro_task not in done_await:
                    logger.warning(
                        "transient failure escalation callback awaitable timed out after %.2fs for %s",
                        self._callback_timeout_s,
                        escalation.server_id,
                    )
                    coro_task.cancel()
                    try:
                        await coro_task
                    except BaseException:
                        pass
                else:
                    exc = coro_task.exception()
                    if exc is not None:
                        logger.warning(
                            "transient failure escalation callback failed for %s",
                            escalation.server_id,
                            exc_info=exc,
                        )
        except Exception:
            logger.warning("transient failure escalation callback failed for %s", escalation.server_id, exc_info=True)
        finally:
            if coro_task is not None and not coro_task.done():
                coro_task.add_done_callback(lambda _t: release_slot_once())
            elif cf_fut is not None and worker_owner == "unclaimed":

                def _cleanup_unclaimed_sync_future(done_cf: concurrent.futures.Future) -> None:
                    try:
                        if not done_cf.cancelled() and done_cf.exception() is None:
                            late_res = done_cf.result()
                            if inspect.iscoroutine(late_res):
                                late_res.close()
                    except Exception:
                        logger.warning(
                            "transient failure escalation callback failed for %s",
                            escalation.server_id,
                            exc_info=True,
                        )
                    finally:
                        release_slot_once()

                cf_fut.add_done_callback(_cleanup_unclaimed_sync_future)
            else:
                release_slot_once()

    def _dispatch_callback(self, escalation: TransientFailureEscalation) -> None:
        callback = self._on_escalation
        if callback is None or self._is_closed():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            release_slot_once = self._try_acquire_callback_slot()
            if release_slot_once is None:
                if not self._is_closed():
                    logger.warning(
                        "dropping transient failure escalation callback for %s: pending limit %d reached",
                        escalation.server_id,
                        self._max_pending_callbacks,
                    )
                return
            try:
                result = callback(escalation)
                if inspect.isawaitable(result):
                    logger.warning(
                        "transient failure escalation callback for %s returned an awaitable with no running loop",
                        escalation.server_id,
                    )
                    if inspect.iscoroutine(result):
                        result.close()
            except Exception:
                logger.warning(
                    "transient failure escalation callback failed for %s",
                    escalation.server_id,
                    exc_info=True,
                )
            finally:
                release_slot_once()
            return
        release_slot_once = self._try_acquire_callback_slot()
        if release_slot_once is None:
            if not self._is_closed():
                logger.warning(
                    "dropping transient failure escalation callback for %s: pending limit %d reached",
                    escalation.server_id,
                    self._max_pending_callbacks,
                )
            return
        started = False

        def _mark_started() -> None:
            nonlocal started
            started = True

        def _is_started() -> bool:
            return started

        delivery_coro = self._deliver_escalation(callback, escalation, release_slot_once, _mark_started)
        try:
            task = loop.create_task(delivery_coro)
        except BaseException as exc:
            delivery_coro.close()
            release_slot_once()
            if not isinstance(exc, Exception):
                raise
            logger.warning(
                "failed to schedule transient failure escalation callback for %s",
                escalation.server_id,
                exc_info=True,
            )
            return
        self._pending_tasks.add(task)
        task.add_done_callback(
            lambda done_task: self._on_escalation_task_done(
                done_task,
                is_started=_is_started,
                release_slot_once=release_slot_once,
            )
        )

    def record_failure(
        self,
        server_id: str,
        error_class: str,
        server_identity: Optional[str] = None,
    ) -> Optional[TransientFailureEscalation]:
        """Record one transient failure and emit an escalation if threshold is crossed."""
        now = float(self._clock())
        self._evict_expired_head(now, limit=2)
        events = self._prune(server_id, now)
        events.append((now, error_class))
        self._last_activity[server_id] = now
        self._last_activity.move_to_end(server_id)
        if len(events) < self._escalation_threshold:
            return None
        last_escalated = self._last_escalated_at.get(server_id)
        if last_escalated is not None and (now - last_escalated) < self._escalation_cooldown_s:
            return None
        self._last_escalated_at[server_id] = now
        self._active_escalations[server_id] = self._active_escalations.get(server_id, 0) + 1
        start = max(0, len(events) - MAX_RECENT_ERROR_CLASSES)
        recent_errors = tuple(err for _, err in itertools.islice(events, start, None))
        escalation = TransientFailureEscalation(
            server_id=server_id,
            failure_count=len(events),
            window_s=self._window_s,
            threshold=self._escalation_threshold,
            last_error_class=error_class,
            timestamp=now,
            recent_error_classes=recent_errors,
            server_identity=server_identity,
        )
        logger.warning(
            "repeated transient failures on replica %s: %d failures within %.1fs (threshold=%d, last_error=%s)",
            server_id,
            escalation.failure_count,
            escalation.window_s,
            escalation.threshold,
            escalation.last_error_class,
        )
        self._dispatch_callback(escalation)
        return escalation

    def record_ignored_unregistered(self) -> None:
        """Count a late transient failure report for an unregistered or retired replica."""
        self._ignored_unregistered_reports += 1

    def record_ignored_stale(self) -> None:
        """Count a late transient failure report whose registration generation is stale."""
        self._ignored_stale_reports += 1

    def set_on_escalation(self, callback: Optional[Callable[[TransientFailureEscalation], Any]]) -> None:
        """Install or replace the escalation hook."""
        self._on_escalation = callback

    def reset(self, server_id: str) -> None:
        """Clear active sliding-window/cooldown state and retire active totals for ``server_id``."""
        self._events.pop(server_id, None)
        self._last_escalated_at.pop(server_id, None)
        self._last_activity.pop(server_id, None)
        self._archive_to_retired(server_id)

    def retire(self, server_id: str) -> None:
        """Retire a removed or replaced replica incarnation from active tracking."""
        self.reset(server_id)

    def get_failure_count(self, server_id: str) -> int:
        """Return the active in-window transient failure count for ``server_id``."""
        now = float(self._clock())
        events = self._prune_existing(server_id, now)
        if not events:
            self._events.pop(server_id, None)
            return 0
        return len(events)

    def get_status(self) -> dict[str, Any]:
        """Return pruned per-replica transient failure counts and bounded escalation metadata."""
        now = float(self._clock())
        self._sweep_expired(now)
        total_escalations = dict(self._retired_escalations)
        for sid, count in self._active_escalations.items():
            total_escalations[sid] = total_escalations.get(sid, 0) + count
        return {
            "enabled": True,
            "window_s": self._window_s,
            "escalation_threshold": self._escalation_threshold,
            "escalation_cooldown_s": self._escalation_cooldown_s,
            "replicas": {sid: len(ev) for sid, ev in self._events.items()},
            "total_escalations": total_escalations,
            "archived_escalations": self._archived_escalations,
            "dropped_escalations": self._dropped_escalations,
            "pending_callbacks": self._get_active_callbacks(),
            "ignored_unregistered_reports": self._ignored_unregistered_reports,
            "ignored_stale_reports": self._ignored_stale_reports,
        }
