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

import logging
import os
import random
import re
import urllib.parse
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Iterable, Mapping
from typing import Any, Protocol

import ray
from cachetools import LRUCache
from omegaconf import OmegaConf

from verl.utils.misc.import_utils import load_class_from_fqn, resolve_config_path
from verl.workers.rollout.service_contracts import (
    EndpointDescriptor,
    EndpointState,
    PoolSnapshot,
    ReservationLease,
    RoutingDecision,
    RoutingRequest,
    ServerRole,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

DEFAULT_ROUTING_CACHE_SIZE = 10000


class RequestLoadBalancer(Protocol):
    """Protocol for rollout inference load balancers.

    All strategies must satisfy this interface via structural subtyping.
    """

    def acquire_server(self, request_id: str, **extra) -> tuple[str, Any]:
        """Acquire a server for the given request.

        Args:
            request_id: Request identifier for sticky session routing.
            **extra: Keyword fields declared via :meth:`require_acquire_fields`
                (e.g. ``prompt_ids`` for content-aware routing). Only the
                declared fields are serialized into this RPC.

        Returns:
            A ``(server_id, actor_handle)`` tuple.

        Raises:
            RuntimeError: If no servers are available in the pool.
        """
        ...

    def require_acquire_fields(self) -> list[str]:
        """``generate()`` kwargs this router consumes at acquire time; only
        these are serialized into the ``acquire_server`` RPC (e.g.
        ``["prompt_ids"]``; ``[]`` if routing on ``request_id`` alone)."""
        ...

    def require_release_fields(self) -> list[str]:
        """Identity fields this router consumes at release time (currently
        only ``"request_id"``); ``[]`` if counting by ``server_id`` alone."""
        ...

    def release_server(self, server_id: str, request_id: str | None = None) -> None:
        """Release a server after a request completes.

        Args:
            server_id: Identifier of the server to release.
            request_id: Request identifier. Content-aware balancers that need
                the prompt length at release time look it up by this id from
                their own acquire-time bookkeeping, so the full token list is
                not re-serialized over RPC.
        """
        ...

    def add_servers(self, servers: dict[str, Any]) -> None:
        """Bulk-add servers to the load balancer pool.

        Args:
            servers: Mapping from ``server_id`` to ``actor_handle``.
        """
        ...

    def remove_servers(self, server_ids: list[str]) -> None:
        """Bulk-remove servers from the load balancer pool.

        Args:
            server_ids: List of server identifiers to remove.
        """
        ...

    def get_all_servers(self) -> list[str]:
        """List all active server IDs.

        Returns:
            List of server identifier strings.
        """
        ...

    def get_status(self) -> dict:
        """Return current load balancer state for debugging.

        Returns:
            A dictionary with ``servers``, ``total_inflight``,
            and ``active_servers`` keys.
        """
        ...

    def clear_sticky_cache(self) -> dict:
        """Clear sticky-session state to force request redistribution.

        Called by trainers on training/rollout phase switches and by
        fully-async rebalancing, so all strategies (plugins included)
        must implement it.

        Returns:
            A diagnostics dict, conventionally with ``cleared_entries``
            and ``server_loads`` keys.
        """
        ...

    def get_total_inflight(self) -> int:
        """Return the total in-flight requests across registered servers.

        Polled by fully-async drain/rebalance loops to wait for the
        pool to quiesce.
        """
        ...


class GlobalRequestLoadBalancer:
    """Global sticky-session + in-flight load balancer shared by all AgentLoopWorkers.

    When a sticky session points to a removed server, the cache entry is
    automatically invalidated and a new server is selected.

    This is a plain Python class (not a Ray actor). It is embedded in the
    LLMServerManager actor (:func:`create_embedded_load_balancer`) or
    actorized standalone (:func:`get_router_handle`, teacher models).
    Subclasses may override :meth:`acquire_server` to take full control of routing.

    Key features:
    - **Atomic acquire**: ``acquire_server()`` returns ``(server_id, handle)``
    - **Sticky Session**: Uses LRUCache to map request_id → server_id, ensuring
      multi-turn conversations route to the same server.
    - **Least-loaded Selection**: When no sticky session exists, selects the
      server with the fewest in-flight requests.
    - **Deterministic Routing**: When ``full_determinism=True``, routes every
      request by ``hash(request_id) % len(servers)`` over the full pool so the
      same request always routes to the same replica across runs.
    - **Dynamic Server Management**: Supports add/remove servers at runtime
      for hybrid scaling.
    """

    def __init__(
        self,
        servers: dict[str, ray.actor.ActorHandle],
        max_cache_size: int = DEFAULT_ROUTING_CACHE_SIZE,
        full_determinism: bool = False,
    ):
        # Allow empty initial servers: in dynamic-resource-scheduling mode all
        # replicas are hybrid and will be registered later via add_servers().

        self._servers: dict[str, ray.actor.ActorHandle] = dict(servers)
        self._inflight_requests: dict[str, int] = {sid: 0 for sid in servers}
        self._request_id_to_server: LRUCache = LRUCache(maxsize=max_cache_size)
        self._full_determinism = full_determinism
        self._max_cache_size = max_cache_size
        self._excluded_servers: frozenset[str] = frozenset()
        self._excluded_fallback_cache: OrderedDict[str, str] = OrderedDict()

    def set_excluded_servers(self, server_ids: Iterable[str]) -> None:
        """Exclude ``server_ids`` from new selections without affecting releases or counts."""
        new_excluded = frozenset(server_ids)
        if new_excluded == self._excluded_servers:
            return
        self._excluded_servers = new_excluded
        if not new_excluded:
            self._excluded_fallback_cache.clear()
            return
        for req_id, fb_sid in list(self._excluded_fallback_cache.items()):
            if fb_sid in new_excluded:
                del self._excluded_fallback_cache[req_id]

    def acquire_server(self, request_id: str) -> tuple[str, ray.actor.ActorHandle]:
        """Acquire a server for the given request (sticky + least-loaded).

        Args:
            request_id: Request identifier for sticky session routing.

        Returns:
            A tuple of ``(server_id, actor_handle)`` in a single atomic call.
        """
        # Try sticky session first
        sticky_excluded = False
        if request_id in self._request_id_to_server:
            server_id = self._request_id_to_server[request_id]
            # Check if server is still in the active pool
            if server_id in self._inflight_requests:
                if server_id not in self._excluded_servers:
                    self._excluded_fallback_cache.pop(request_id, None)
                    self._inflight_requests[server_id] += 1
                    return server_id, self._servers[server_id]
                sticky_excluded = True
                fb_sid = self._excluded_fallback_cache.get(request_id)
                if fb_sid is not None:
                    if fb_sid in self._inflight_requests and fb_sid not in self._excluded_servers:
                        self._excluded_fallback_cache.move_to_end(request_id)
                        self._inflight_requests[fb_sid] += 1
                        return fb_sid, self._servers[fb_sid]
                    del self._excluded_fallback_cache[request_id]
            else:
                # Server was removed, clear stale cache entry and re-select
                del self._request_id_to_server[request_id]
                self._excluded_fallback_cache.pop(request_id, None)

        # Select new server (least-loaded among available)
        if not self._excluded_servers:
            eligible_ids = list(self._inflight_requests)
        else:
            eligible_ids = [sid for sid in self._inflight_requests if sid not in self._excluded_servers]
        if not eligible_ids:
            raise RuntimeError("No available servers in load balancer")

        if self._full_determinism:
            # Full-hash routing: same request_id always lands on the same replica
            # across runs. Least-loaded selection depends on async arrival timing,
            # which varies run-to-run, so it is bypassed entirely here.
            hash_pool = (
                [sid for sid in self._servers if sid in self._inflight_requests and sid not in self._excluded_servers]
                if self._excluded_servers
                else list(self._servers)
            )
            server_id = hash_pool[hash(request_id) % len(hash_pool)]
        else:
            min_count = min(self._inflight_requests[sid] for sid in eligible_ids)
            candidates = [sid for sid in eligible_ids if self._inflight_requests[sid] == min_count]
            server_id = random.choice(candidates)
        if sticky_excluded:
            if self._max_cache_size > 0:
                self._excluded_fallback_cache[request_id] = server_id
                self._excluded_fallback_cache.move_to_end(request_id)
                while len(self._excluded_fallback_cache) > self._max_cache_size:
                    self._excluded_fallback_cache.popitem(last=False)
        else:
            self._request_id_to_server[request_id] = server_id
            self._excluded_fallback_cache.pop(request_id, None)
        self._inflight_requests[server_id] += 1
        return server_id, self._servers[server_id]

    def release_server(self, server_id: str, request_id: str | None = None) -> None:
        """Release a server after a request completes.

        ``request_id`` is accepted for signature parity with content-aware
        balancers (which look up the prompt length from their own
        acquire-time bookkeeping); this balancer tracks request counts only
        and ignores it.
        """
        if server_id not in self._inflight_requests:
            return
        if self._inflight_requests[server_id] > 0:
            self._inflight_requests[server_id] -= 1

    def require_acquire_fields(self) -> list[str]:
        """Sticky + least-inflight routing keys on ``request_id`` alone."""
        return []

    def require_release_fields(self) -> list[str]:
        """Counts by ``server_id``; no identity needed at release."""
        return []

    def add_servers(self, servers: dict[str, ray.actor.ActorHandle]) -> None:
        """Atomically add multiple servers to the load balancer pool.

        This is more efficient than calling :meth:`add_server` in a loop
        because it performs a single bulk update on the internal state.

        Args:
            servers: Dict mapping server_id → actor_handle for all servers
                to register.
        """
        for sid, handle in servers.items():
            self._inflight_requests[sid] = 0
            self._servers[sid] = handle
        logger.info(f"[GlobalLoadBalancer] added {len(servers)} servers")

    def remove_servers(self, server_ids: list[str]) -> None:
        """Atomically remove multiple servers from the load balancer pool.

        More efficient than calling :meth:`remove_server` in a loop.

        Args:
            server_ids: List of server identifiers to remove.
        """
        for sid in server_ids:
            self._inflight_requests.pop(sid, None)
            self._servers.pop(sid, None)
        logger.info(f"[GlobalLoadBalancer] removed {len(server_ids)} servers")

    def get_inflight_count(self, server_id: str) -> int:
        """Get number of in-flight requests for a server."""
        return self._inflight_requests.get(server_id, 0)

    def get_all_servers(self) -> list[str]:
        """Get list of all active server IDs."""
        return list(self._inflight_requests.keys())

    def clear_sticky_cache(self) -> dict:
        """Clear the sticky-session cache to force request redistribution.

        After clearing, all subsequent ``acquire_server()`` calls will select
        the least-loaded server (based on ``_inflight_requests``), which
        naturally balances load across all active replicas — including newly
        added ones with zero in-flight requests.

        Returns:
            A dict with ``cleared_entries`` (number of cache entries dropped)
            and ``server_loads`` (current per-server inflight counts for
            diagnostics).
        """
        cleared = len(self._request_id_to_server)
        self._request_id_to_server.clear()
        self._excluded_fallback_cache.clear()
        logger.info(
            f"[GlobalLoadBalancer] Sticky cache cleared: {cleared} entries dropped. "
            f"Server loads: {dict(self._inflight_requests)}"
        )
        return {
            "cleared_entries": cleared,
            "server_loads": dict(self._inflight_requests),
        }

    def get_status(self) -> dict:
        """Return current load balancer state for debugging."""
        return {
            "servers": dict(self._inflight_requests),
            "total_inflight": sum(self._inflight_requests.values()),
            "active_servers": len(self._inflight_requests),
            "registered_handles": list(self._servers.keys()),
        }

    def get_total_inflight(self) -> int:
        """Return the sum of in-flight requests across all currently registered servers."""
        return sum(self._inflight_requests.values())


_SENSITIVE_CONFIG_EXACT_KEYS = frozenset({"headers", "snapshotsyncheaders"})
_SENSITIVE_CONFIG_KEY_PARTS = (
    "credential",
    "auth",
    "token",
    "secret",
    "apikey",
    "password",
    "passwd",
    "privatekey",
    "accesskey",
    "cookie",
)


def _is_sensitive_config_key(key: Any) -> bool:
    """Return True if ``key`` names a header map or credential-bearing setting."""
    if not isinstance(key, str):
        return False
    normalized = re.sub(r"[^a-z0-9]", "", key.lower())
    return normalized in _SENSITIVE_CONFIG_EXACT_KEYS or any(part in normalized for part in _SENSITIVE_CONFIG_KEY_PARTS)


def _redact_url_string_for_log(value: str) -> str:
    """Redact userinfo, queries, and fragments from ``http``/``https`` URL strings."""
    stripped = value.strip()
    lowered = stripped.lower()
    if not (lowered.startswith("http://") or lowered.startswith("https://")):
        return value
    try:
        parsed = urllib.parse.urlsplit(stripped)
    except ValueError:
        return "<redacted-url>"
    hostport = parsed.netloc.rsplit("@", 1)[-1]
    query = "<redacted>" if parsed.query else ""
    return urllib.parse.urlunsplit((parsed.scheme, hostport, parsed.path, query, ""))


def _sanitize_router_config_for_log(value: Any) -> Any:
    """Return a copy of ``value`` with header maps, credentials, and URL secrets redacted."""
    if isinstance(value, Mapping):
        return {
            k: "<redacted>" if _is_sensitive_config_key(k) else _sanitize_router_config_for_log(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_router_config_for_log(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_router_config_for_log(v) for v in value)
    if isinstance(value, str):
        return _redact_url_string_for_log(value)
    return value


def _resolve_load_balancer_spec(
    servers: dict[str, Any],
    router_config_path: str | None = None,
    full_determinism: bool = False,
    load_balancer_cls: type | None = None,
    router_config: dict | None = None,
) -> tuple[type, tuple[tuple, dict]]:
    """Resolve the load-balancer strategy and its constructor call.

    Precedence: ``load_balancer_cls`` (programmatic injection) > YAML plugin >
    the default strategy. The plugin comes either from ``router_config_path``
    (read here) or from ``router_config``, the same file already loaded by the
    caller. Returns ``(cls, (args, kwargs))`` for the ``servers`` pool;
    :func:`get_router_handle` launches it as an actor,
    :func:`create_embedded_load_balancer` instantiates it in-process.
    """
    if router_config is None and router_config_path and load_balancer_cls is None:
        router_config = load_router_config(router_config_path)

    if router_config is not None and load_balancer_cls is None:
        router_class = router_config.get("router_class", None)
        if not router_class:
            raise ValueError(
                "External router YAML must contain 'router_class'. "
                "Example: router_class: uni_agent.llm_router.KvcAwareRouter"
            )
        cls = _resolve_router_class(router_class)
        logger.info(
            "Creating plugin load balancer from YAML: class=%s, servers=%d, config=%s",
            router_class,
            len(servers),
            _sanitize_router_config_for_log(router_config),
        )
        # Plugin constructors take the whole loaded dict: (servers, yaml_config).
        return cls, ((servers, router_config), {})

    # Programmatic injection overrides the config-selected strategy: the YAML is
    # not even read. Warn so the mismatch doesn't fail silently.
    if load_balancer_cls is not None and (router_config is not None or router_config_path):
        source = f"router_config_path={router_config_path!r}" if router_config_path else "a loaded router config"
        logger.warning(
            "Both %s and load_balancer_cls=%s are set; the YAML plugin is ignored in favor of the injected subclass.",
            source,
            getattr(load_balancer_cls, "__name__", load_balancer_cls),
        )
    cls = load_balancer_cls or GlobalRequestLoadBalancer
    kwargs = dict(servers=servers, max_cache_size=DEFAULT_ROUTING_CACHE_SIZE)
    # The default GlobalRequestLoadBalancer honors the full_determinism flag
    # in acquire_server. A custom subclass overrides acquire_server and takes
    # full control of routing, so the flag is not forwarded to it.
    if cls is GlobalRequestLoadBalancer:
        kwargs["full_determinism"] = full_determinism
    return cls, ((), kwargs)


def load_router_config(router_config_path: str | None) -> dict | None:
    """Load a router YAML config into a plain dict, or return ``None`` when no path is set.

    The path is resolved against the working directory of the calling process,
    so callers that run in a driver process (e.g. the ``LLMServerManager``
    factory) load the file themselves and hand the dict to code that runs
    elsewhere. Hydra ``defaults`` blocks are rejected: inline the referenced
    configs or compose them inside the router plugin's constructor.
    """
    if not router_config_path:
        return None

    full_path = resolve_config_path(router_config_path)
    if not os.path.isfile(full_path):
        raise FileNotFoundError(f"Router config file not found: {full_path}")

    cfg = OmegaConf.load(full_path)
    if "defaults" in cfg:
        raise ValueError(
            f"Router config {full_path} uses a Hydra 'defaults' block, which is not "
            "supported. Inline the referenced configs or compose them inside the "
            "router plugin's constructor."
        )
    return OmegaConf.to_container(cfg, resolve=True)


def _resolve_router_class(router_class: str) -> type:
    """Validate and import a load-balancer class from an FQN string.

    Raises:
        TypeError: If the resolved object is not callable.
    """
    cls = load_class_from_fqn(router_class, "load balancer class")
    if not callable(cls):
        raise TypeError(
            f"'{router_class}' is not callable (type: {type(cls).__name__}). Expected a load balancer class."
        )
    return cls


def get_router_handle(
    servers: dict[str, Any],
    router_config_path: str | None = None,
    full_determinism: bool = False,
    load_balancer_cls: type | None = None,
) -> Any:
    """Create a standalone load-balancer actor from router configuration.

    Teacher models and tests host routing outside the LLMServerManager; the
    rollout manager embeds its balancer via :func:`create_embedded_load_balancer`.

    Args:
        servers: ``{server_address: actor_handle}`` mapping.
        router_config_path: Optional external router YAML path. When set, a
            user-defined plugin is loaded; otherwise the default sticky-session
            + least-inflight strategy is used.
        full_determinism: Rollout-level ``rollout.full_determinism`` flag,
            forwarded to strategies that support deterministic routing.
        load_balancer_cls: Optional subclass of the default strategy's load
            balancer. Takes precedence over the config-selected strategy; not
            applicable to the YAML plugin.
    """
    cls, (args, kwargs) = _resolve_load_balancer_spec(
        servers=servers,
        router_config_path=router_config_path,
        full_determinism=full_determinism,
        load_balancer_cls=load_balancer_cls,
    )
    ray_cls = cls if isinstance(cls, ray.actor.ActorClass) else ray.remote(cls)
    return ray_cls.remote(*args, **kwargs)


def create_embedded_load_balancer(
    servers: dict[str, Any],
    router_config_path: str | None = None,
    full_determinism: bool = False,
    load_balancer_cls: type | None = None,
    router_config: dict | None = None,
) -> Any:
    """Create a plain (non-actor) load balancer for embedding inside a host actor.

    The LLMServerManager embeds the balancer and exposes its surface as its
    own RPC methods, so the manager's own pool updates become in-process
    calls. The strategy must be a plain class: a Ray actor class can only be
    launched as a separate actor, not embedded.

    Args:
        router_config_path: Optional external router YAML path, read in this process.
        router_config: The same config already loaded by the caller with
            :func:`load_router_config`. Used instead of reading the path again,
            which matters when the caller's working directory is the one the
            relative path is written against.
    """
    cls, (args, kwargs) = _resolve_load_balancer_spec(
        servers=servers,
        router_config_path=router_config_path,
        full_determinism=full_determinism,
        load_balancer_cls=load_balancer_cls,
        router_config=router_config,
    )
    if isinstance(cls, ray.actor.ActorClass):
        raise TypeError(
            f"{cls!r} is a Ray actor class; an embedded load balancer must be "
            "a plain class — the LLMServerManager actor is the host process. "
            "Remove @ray.remote from the plugin class and export it as a plain class: "
            "since the load balancer is embedded in the LLMServerManager actor, a plugin "
            "is instantiated in that actor instead of being launched as an actor of its own."
        )
    return cls(*args, **kwargs)


class ServiceAwareRouter(RequestLoadBalancer, Protocol):
    """Optional extension protocol for routers that consume typed pool snapshots.

    Routers implementing this protocol receive handle-free ``PoolSnapshot``
    views, emit ``RoutingDecision`` objects with optional PD pairing, and track
    independent prefill/decode lease release without breaking legacy
    ``RequestLoadBalancer`` callers or ``#7115`` YAML plugins.
    """

    def sync_pool_snapshot(self, snapshot: PoolSnapshot) -> None:
        """Publish the latest versioned endpoint descriptor snapshot."""
        ...

    def select_decision(self, req: RoutingRequest) -> RoutingDecision | Awaitable[RoutingDecision]:
        """Select a target (and optional decode peer) for ``req``."""
        ...

    def release_prefill(self, lease_id: str) -> None:
        """Release the prefill/primary leg of ``lease_id`` idempotently."""
        ...

    def release_decode(self, lease_id: str) -> None:
        """Release the decode leg of ``lease_id`` idempotently."""
        ...

    def release_lease(self, lease_id: str) -> None:
        """Release all remaining legs of ``lease_id`` idempotently."""
        ...


class PDGlobalLoadBalancer(GlobalRequestLoadBalancer):
    """Global role-aware load balancer with split prefill/decode reservation leases.

    Preserves 100% compatibility with ``GlobalRequestLoadBalancer`` legacy
    methods while adding typed ``PoolSnapshot`` filtering, globally least-loaded
    decode selection across the entire pool, sticky prefill/unified sessions,
    and idempotent split prefill/decode lease release.
    """

    def __init__(
        self,
        servers: dict[str, Any] | None = None,
        router_config: Mapping[str, Any] | int | None = None,
        *,
        max_cache_size: int = DEFAULT_ROUTING_CACHE_SIZE,
        full_determinism: bool = False,
    ) -> None:
        if isinstance(router_config, int):
            max_cache_size = router_config
        elif isinstance(router_config, Mapping):
            max_cache_size = int(router_config.get("max_cache_size", max_cache_size))
            full_determinism = bool(router_config.get("full_determinism", full_determinism))

        super().__init__(
            servers=dict(servers or {}),
            max_cache_size=max_cache_size,
            full_determinism=full_determinism,
        )
        self._snapshot: PoolSnapshot | None = None
        self._orphaned_legacy_inflight: dict[str, int] = {}
        self._lease_inflight: dict[str, int] = {}
        self._leases: dict[str, ReservationLease] = {}
        self._session_bindings: LRUCache = LRUCache(maxsize=max_cache_size)

    def acquire_server(self, request_id: str) -> tuple[str, Any]:
        """Legacy single-target acquire tracked independently of lease inflight."""
        return super().acquire_server(request_id)

    def release_server(self, server_id: str, request_id: str | None = None) -> None:
        """Legacy single-target release draining active or orphaned legacy counters."""
        if self._inflight_requests.get(server_id, 0) > 0:
            super().release_server(server_id, request_id=request_id)
            return
        orphaned = self._orphaned_legacy_inflight.get(server_id, 0)
        if orphaned > 0:
            if orphaned == 1:
                self._orphaned_legacy_inflight.pop(server_id, None)
            else:
                self._orphaned_legacy_inflight[server_id] = orphaned - 1

    def retire_orphaned_legacy(self, server_id: str) -> bool:
        """Retire one orphaned legacy in-flight unit without touching active counts or leases."""
        orphaned = self._orphaned_legacy_inflight.get(server_id, 0)
        if orphaned <= 0:
            return False
        if orphaned == 1:
            self._orphaned_legacy_inflight.pop(server_id, None)
        else:
            self._orphaned_legacy_inflight[server_id] = orphaned - 1
        return True

    def add_servers(self, servers: dict[str, Any]) -> None:
        """Legacy bulk-add without resetting active lease or orphaned legacy counts."""
        super().add_servers(servers)

    def remove_servers(self, server_ids: list[str]) -> None:
        """Legacy bulk-remove moving in-flight legacy counts into orphan tracking."""
        for sid in dict.fromkeys(server_ids):
            legacy_count = self._inflight_requests.get(sid, 0)
            if legacy_count > 0:
                self._orphaned_legacy_inflight[sid] = self._orphaned_legacy_inflight.get(sid, 0) + legacy_count
        super().remove_servers(server_ids)

    def get_inflight_count(self, server_id: str) -> int:
        """Return total in-flight count for ``server_id`` across legacy and lease paths."""
        return (
            self._inflight_requests.get(server_id, 0)
            + self._orphaned_legacy_inflight.get(server_id, 0)
            + self._lease_inflight.get(server_id, 0)
        )

    def get_total_inflight(self) -> int:
        """Return total in-flight requests across legacy, orphaned, and lease paths."""
        return (
            sum(self._inflight_requests.values())
            + sum(self._orphaned_legacy_inflight.values())
            + sum(self._lease_inflight.values())
        )

    def clear_sticky_cache(self) -> dict:
        """Clear both legacy request stickiness and session-level bindings."""
        result = super().clear_sticky_cache()
        cleared_sessions = len(self._session_bindings)
        self._session_bindings.clear()
        result["cleared_session_entries"] = cleared_sessions
        return result

    def _active_lease_server_ids(self) -> set[str]:
        active: set[str] = set()
        for lease in self._leases.values():
            if not lease.prefill_released:
                active.add(lease.target_id)
            if lease.decode_id is not None and not lease.decode_released:
                active.add(lease.decode_id)
        return active

    @staticmethod
    def _matches_policy_version(ep: EndpointDescriptor, required_version: int | None) -> bool:
        if required_version is None:
            return True
        return ep.policy_version == required_version

    def _increment_inflight(self, server_id: str) -> None:
        self._lease_inflight[server_id] = self._lease_inflight.get(server_id, 0) + 1

    def _decrement_inflight(self, server_id: str) -> None:
        remaining = self._lease_inflight.get(server_id, 0) - 1
        if remaining > 0:
            self._lease_inflight[server_id] = remaining
        else:
            self._lease_inflight.pop(server_id, None)

    def _pick_least_loaded(self, candidates: list[EndpointDescriptor]) -> EndpointDescriptor:
        return min(candidates, key=lambda ep: (self.get_inflight_count(ep.server_id), ep.server_id))

    def _use_dynamic_fallback(self) -> bool:
        return self._snapshot is None or (not self._snapshot.endpoints and not self._snapshot.has_registered_pools)

    def _validate_target(
        self,
        server_id: str,
        *,
        allowed_roles: tuple[ServerRole, ...],
        required_policy_version: int | None,
    ) -> EndpointDescriptor | None:
        if server_id in self._excluded_servers:
            raise ValueError(f"Target server_id={server_id!r} is excluded from admission")
        if self._use_dynamic_fallback():
            if server_id not in self._servers:
                raise ValueError(f"Unknown target server_id={server_id!r}")
            return None
        ep = self._snapshot.get(server_id)
        if ep is None:
            raise ValueError(f"Target server_id={server_id!r} not present in PoolSnapshot")
        if ep.state is not EndpointState.READY:
            raise ValueError(f"Target server_id={server_id!r} is not READY (state={ep.state.value})")
        if ep.role not in allowed_roles:
            allowed_names = ", ".join(r.value for r in allowed_roles)
            raise ValueError(
                f"Target server_id={server_id!r} has role={ep.role.value!r}, expected one of ({allowed_names})"
            )
        if not self._matches_policy_version(ep, required_policy_version):
            raise ValueError(
                f"Target server_id={server_id!r} has policy_version={ep.policy_version!r}, "
                f"expected {required_policy_version!r}"
            )
        return ep

    def sync_pool_snapshot(self, snapshot: PoolSnapshot) -> None:
        """Install ``snapshot`` monotonically without resetting inflight counts."""
        if self._snapshot is not None and snapshot.snapshot_version < self._snapshot.snapshot_version:
            logger.warning(
                "Ignoring stale PoolSnapshot version=%d (current=%d)",
                snapshot.snapshot_version,
                self._snapshot.snapshot_version,
            )
            return
        self._snapshot = snapshot
        for sid, count in list(self._lease_inflight.items()):
            if count <= 0:
                self._lease_inflight.pop(sid, None)
        dynamic_mode = not snapshot.endpoints and not snapshot.has_registered_pools
        for session_id in list(self._session_bindings):
            bound_id = self._session_bindings[session_id]
            if dynamic_mode:
                if bound_id not in self._inflight_requests:
                    del self._session_bindings[session_id]
            else:
                ep = snapshot.get(bound_id)
                if ep is None or ep.state is not EndpointState.READY:
                    del self._session_bindings[session_id]

    def reserve_decision(
        self,
        req: RoutingRequest,
        target_id: str,
        decode_id: str | None = None,
        routing_metadata: Mapping[str, Any] | None = None,
    ) -> RoutingDecision:
        """Validate ``(target_id, decode_id)`` against the snapshot and reserve a lease."""
        if self._use_dynamic_fallback():
            if req.require_pd_pair:
                raise ValueError("Cannot reserve a PD pair without a PoolSnapshot")
            if decode_id is not None:
                raise ValueError("Cannot reserve a decode_id without a PoolSnapshot")
            if req.required_policy_version is not None:
                raise RuntimeError("Cannot enforce required_policy_version without a PoolSnapshot")

        if decode_id is not None and target_id == decode_id:
            raise ValueError(f"target_id and decode_id must differ: {target_id!r}")

        if req.require_pd_pair or decode_id is not None:
            target_roles: tuple[ServerRole, ...] = (ServerRole.PREFILL,)
        else:
            target_roles = (ServerRole.UNIFIED, ServerRole.PREFILL)

        target_ep = self._validate_target(
            target_id,
            allowed_roles=target_roles,
            required_policy_version=req.required_policy_version,
        )

        if req.require_pd_pair:
            if not decode_id:
                raise ValueError("require_pd_pair=True requires a non-empty decode_id")
            self._validate_target(
                decode_id,
                allowed_roles=(ServerRole.DECODE,),
                required_policy_version=req.required_policy_version,
            )
        elif decode_id is not None:
            self._validate_target(
                decode_id,
                allowed_roles=(ServerRole.DECODE,),
                required_policy_version=req.required_policy_version,
            )

        policy_version = target_ep.policy_version if target_ep is not None else None
        lease = ReservationLease(
            lease_id=uuid.uuid4().hex,
            request_id=req.request_id,
            target_id=target_id,
            decode_id=decode_id,
            policy_version=policy_version,
        )
        self._leases[lease.lease_id] = lease
        self._increment_inflight(target_id)
        if decode_id is not None:
            self._increment_inflight(decode_id)
        if req.session_id is not None:
            prior_id = self._session_bindings.get(req.session_id)
            if prior_id is None or prior_id not in self._excluded_servers:
                self._session_bindings[req.session_id] = target_id
        return RoutingDecision(
            target_id=target_id,
            decode_id=decode_id,
            lease=lease,
            routing_metadata=dict(routing_metadata or {}),
        )

    def select_decision(self, req: RoutingRequest) -> RoutingDecision:
        """Select least-loaded eligible endpoint(s) and reserve a split lease."""
        if self._use_dynamic_fallback():
            if req.require_pd_pair:
                raise RuntimeError("No PoolSnapshot registered for PD-pair routing")
            if req.required_policy_version is not None:
                raise RuntimeError("Cannot enforce required_policy_version without a PoolSnapshot")
            eligible = (
                [sid for sid in self._inflight_requests if sid not in self._excluded_servers]
                if self._excluded_servers
                else list(self._inflight_requests)
            )
            if not eligible:
                raise RuntimeError("No available servers in load balancer")
            candidates = sorted(eligible, key=lambda sid: (self.get_inflight_count(sid), sid))
            if req.session_id is not None and req.session_id in self._session_bindings:
                bound_id = self._session_bindings[req.session_id]
                if bound_id in self._inflight_requests:
                    if bound_id not in self._excluded_servers:
                        return self.reserve_decision(req, target_id=bound_id)
                else:
                    del self._session_bindings[req.session_id]
            return self.reserve_decision(req, target_id=candidates[0])

        if req.require_pd_pair:
            prefill_candidates = [
                ep
                for ep in self._snapshot.ready_by_role(ServerRole.PREFILL)
                if ep.server_id not in self._excluded_servers
                and self._matches_policy_version(ep, req.required_policy_version)
            ]
            decode_candidates = [
                ep
                for ep in self._snapshot.ready_by_role(ServerRole.DECODE)
                if ep.server_id not in self._excluded_servers
                and self._matches_policy_version(ep, req.required_policy_version)
            ]
            if not prefill_candidates:
                raise RuntimeError(
                    f"No eligible READY prefill endpoint (required_policy_version={req.required_policy_version!r})"
                )
            if not decode_candidates:
                raise RuntimeError(
                    f"No eligible READY decode endpoint (required_policy_version={req.required_policy_version!r})"
                )
            prefill_by_id = {ep.server_id: ep for ep in prefill_candidates}
            selected_prefill: EndpointDescriptor | None = None
            if req.session_id is not None and req.session_id in self._session_bindings:
                bound_id = self._session_bindings[req.session_id]
                selected_prefill = prefill_by_id.get(bound_id)
                if selected_prefill is None and bound_id not in self._excluded_servers:
                    del self._session_bindings[req.session_id]
            if selected_prefill is None:
                selected_prefill = self._pick_least_loaded(prefill_candidates)
            selected_decode = self._pick_least_loaded(decode_candidates)
            return self.reserve_decision(req, target_id=selected_prefill.server_id, decode_id=selected_decode.server_id)

        unified_candidates = [
            ep
            for ep in self._snapshot.ready_by_role(ServerRole.UNIFIED)
            if ep.server_id not in self._excluded_servers
            and self._matches_policy_version(ep, req.required_policy_version)
        ]
        if unified_candidates:
            candidates = unified_candidates
            role_label = "unified"
        else:
            candidates = [
                ep
                for ep in self._snapshot.ready_by_role(ServerRole.PREFILL)
                if ep.server_id not in self._excluded_servers
                and self._matches_policy_version(ep, req.required_policy_version)
            ]
            role_label = "prefill"
        if not candidates:
            if self._snapshot.ready_by_role(ServerRole.UNIFIED):
                role_label = "unified"
            raise RuntimeError(
                f"No eligible READY {role_label} endpoint (required_policy_version={req.required_policy_version!r})"
            )
        by_id = {ep.server_id: ep for ep in candidates}
        selected: EndpointDescriptor | None = None
        if req.session_id is not None and req.session_id in self._session_bindings:
            bound_id = self._session_bindings[req.session_id]
            selected = by_id.get(bound_id)
            if selected is None and bound_id not in self._excluded_servers:
                del self._session_bindings[req.session_id]
        if selected is None:
            selected = self._pick_least_loaded(candidates)
        return self.reserve_decision(req, target_id=selected.server_id)

    def release_prefill(self, lease_id: str) -> None:
        """Idempotently release the prefill/primary leg of ``lease_id``."""
        lease = self._leases.get(lease_id)
        if lease is None or lease.prefill_released:
            return
        lease.prefill_released = True
        self._decrement_inflight(lease.target_id)
        if lease.is_fully_released:
            self._leases.pop(lease_id, None)

    def release_decode(self, lease_id: str) -> None:
        """Idempotently release the decode leg of ``lease_id``."""
        lease = self._leases.get(lease_id)
        if lease is None or lease.decode_id is None or lease.decode_released:
            return
        lease.decode_released = True
        self._decrement_inflight(lease.decode_id)
        if lease.is_fully_released:
            self._leases.pop(lease_id, None)

    def release_lease(self, lease_id: str) -> None:
        """Idempotently release every remaining leg of ``lease_id``."""
        self.release_prefill(lease_id)
        self.release_decode(lease_id)
        self._leases.pop(lease_id, None)

    def get_status(self) -> dict:
        """Return legacy status keys plus snapshot, lease, and per-role inflight data."""
        status = super().get_status()
        status["total_inflight"] = self.get_total_inflight()
        status["snapshot_version"] = None if self._snapshot is None else self._snapshot.snapshot_version
        status["active_leases"] = len(self._leases)
        all_ids = set(self._inflight_requests) | set(self._orphaned_legacy_inflight) | set(self._lease_inflight)
        if self._snapshot is not None:
            all_ids |= {ep.server_id for ep in self._snapshot.endpoints}
        status["endpoint_inflight"] = {sid: self.get_inflight_count(sid) for sid in all_ids}
        inflight_by_role = {
            ServerRole.UNIFIED.value: 0,
            ServerRole.PREFILL.value: 0,
            ServerRole.DECODE.value: 0,
        }
        if not self._use_dynamic_fallback():
            for ep in self._snapshot.endpoints:
                inflight_by_role[ep.role.value] += self.get_inflight_count(ep.server_id)
        else:
            inflight_by_role[ServerRole.UNIFIED.value] = self.get_total_inflight()
        status["inflight_by_role"] = inflight_by_role
        return status
