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
"""Pure-Python typed contracts for the rollout inference service plane.

This module intentionally uses only the Python standard library so control-plane
descriptors, routing requests, leases, and provenance helpers can be imported,
pickled, and tested without Ray, torch, transformers, or inference engines.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

_CANDIDATE_INT_KEYS = frozenset({"replica_rank", "policy_version", "inflight"})
_CANDIDATE_STR_KEYS = frozenset(
    {
        "server_id",
        "role",
        "pool_name",
        "state",
        "http_address",
        "kv_endpoint",
        "node_id",
    }
)
_CANDIDATE_WIRE_KEYS = _CANDIDATE_INT_KEYS | _CANDIDATE_STR_KEYS
_METADATA_SCALAR_TYPES = frozenset({str, int, float, bool, type(None)})
_METADATA_KEY_TYPES = frozenset({str, int, float, bool})
_CONTAINER_SEQ_TYPES = frozenset({list, tuple})
_CONTAINER_SET_TYPES = frozenset({set, frozenset})


def _is_actor_handle_like(value: Any) -> bool:
    """Return True if ``value`` resembles a Ray actor handle or Ray runtime object."""
    if value is None:
        return False
    value_type = type(value)
    if "ActorHandle" in value_type.__name__:
        return True
    module_name = getattr(value_type, "__module__", "") or ""
    if module_name.startswith("ray."):
        return True
    return hasattr(value, "_ray_actor_id") or hasattr(value, "__ray_terminate__")


def _freeze_metadata_value(value: Any) -> Any:
    """Recursively freeze metadata containers and reject actor handles and subclasses."""
    if _is_actor_handle_like(value):
        raise TypeError(f"ActorHandle-like objects are not allowed in EndpointDescriptor metadata: {type(value)!r}")
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for k, v in value.items():
            if _is_actor_handle_like(k):
                raise TypeError(f"ActorHandle-like keys are not allowed in EndpointDescriptor metadata: {type(k)!r}")
            if type(k) not in _METADATA_KEY_TYPES:
                raise TypeError(
                    f"Unsupported EndpointDescriptor metadata key type {type(k).__name__!r}; "
                    "only exact built-in str, int, float, and bool keys are allowed"
                )
            norm_key = str(k)
            if norm_key in frozen:
                raise ValueError(f"Duplicate normalized metadata key: {norm_key!r}")
            frozen[norm_key] = _freeze_metadata_value(v)
        return MappingProxyType(frozen)
    value_type = type(value)
    if value_type in _CONTAINER_SEQ_TYPES:
        return tuple(_freeze_metadata_value(v) for v in value)
    if value_type in _CONTAINER_SET_TYPES:
        return frozenset(_freeze_metadata_value(v) for v in value)
    if value_type in _METADATA_SCALAR_TYPES:
        return value
    raise TypeError(
        f"Unsupported EndpointDescriptor metadata value type {value_type.__name__!r}; "
        "only exact built-in str, int, float, bool, None, and nested mappings/sequences/sets are allowed"
    )


def _unfreeze_metadata_value(value: Any) -> Any:
    """Convert ``MappingProxyType`` trees back to plain dicts for pickling."""
    if isinstance(value, MappingProxyType):
        return {k: _unfreeze_metadata_value(v) for k, v in value.items()}
    if type(value) is tuple:
        return tuple(_unfreeze_metadata_value(v) for v in value)
    if type(value) is frozenset:
        return frozenset(_unfreeze_metadata_value(v) for v in value)
    return value


def _validate_non_empty_str(name: str, value: Any) -> str:
    """Ensure a required string field is an exact non-empty ``str``."""
    if _is_actor_handle_like(value) or type(value) is not str:
        raise TypeError(f"{name} must be a plain str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _validate_optional_str(name: str, value: Any) -> None:
    """Ensure an optional descriptor field is ``None`` or an exact plain ``str``."""
    if value is None:
        return
    if _is_actor_handle_like(value) or type(value) is not str:
        raise TypeError(f"{name} must be a str or None, got {type(value).__name__}")


def _validate_int(name: str, value: Any) -> int:
    """Ensure ``value`` is an exact built-in ``int`` (not ``bool`` or subclass)."""
    if _is_actor_handle_like(value) or type(value) is not int:
        raise TypeError(f"{name} must be an int (not bool or subclass), got {type(value).__name__}")
    return value


def _validate_optional_int(name: str, value: Any) -> int | None:
    """Ensure ``value`` is ``None`` or a non-``bool`` ``int``."""
    if value is None:
        return None
    return _validate_int(name, value)


class ServerRole(str, Enum):
    """Execution role of an inference server endpoint."""

    UNIFIED = "unified"
    PREFILL = "prefill"
    DECODE = "decode"


class EndpointState(str, Enum):
    """Scheduling state of an inference server endpoint."""

    READY = "ready"
    DRAINING = "draining"
    PAUSED = "paused"
    UNHEALTHY = "unhealthy"


_DESCRIPTOR_FIELD_NAMES = frozenset(
    {
        "server_id",
        "role",
        "pool_name",
        "replica_rank",
        "state",
        "policy_version",
        "http_address",
        "kv_endpoint",
        "node_id",
        "metadata",
    }
)


def _project_endpoint_routing_dict(ep: EndpointDescriptor, inflight: int | None = None) -> dict[str, Any]:
    """Serialize only the canonical JSON-safe scheduling allowlist fields."""
    payload: dict[str, Any] = {
        "server_id": _validate_non_empty_str("server_id", ep.server_id),
        "role": ServerRole(ep.role).value,
        "pool_name": _validate_non_empty_str("pool_name", ep.pool_name),
        "replica_rank": _validate_int("replica_rank", ep.replica_rank),
        "state": EndpointState(ep.state).value,
        "policy_version": _validate_optional_int("policy_version", ep.policy_version),
        "http_address": ep.http_address,
        "kv_endpoint": ep.kv_endpoint,
        "node_id": ep.node_id,
    }
    _validate_optional_str("http_address", payload["http_address"])
    _validate_optional_str("kv_endpoint", payload["kv_endpoint"])
    _validate_optional_str("node_id", payload["node_id"])
    if inflight is not None:
        payload["inflight"] = _validate_int("inflight", inflight)
    return payload


@dataclass(frozen=True)
class EndpointDescriptor:
    """Immutable, handle-free description of one inference server endpoint."""

    server_id: str
    role: ServerRole
    pool_name: str
    replica_rank: int
    state: EndpointState = EndpointState.READY
    policy_version: int | None = None
    http_address: str | None = None
    kv_endpoint: str | None = None
    node_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_non_empty_str("EndpointDescriptor.server_id", self.server_id)
        _validate_optional_str("http_address", self.http_address)
        _validate_optional_str("kv_endpoint", self.kv_endpoint)
        _validate_optional_str("node_id", self.node_id)
        _validate_non_empty_str("EndpointDescriptor.pool_name", self.pool_name)
        _validate_int("replica_rank", self.replica_rank)
        _validate_optional_int("policy_version", self.policy_version)
        if type(self.role) not in (ServerRole, str):
            raise TypeError(f"role must be ServerRole or plain str, got {type(self.role).__name__}")
        if type(self.state) not in (EndpointState, str):
            raise TypeError(f"state must be EndpointState or plain str, got {type(self.state).__name__}")
        object.__setattr__(self, "role", ServerRole(self.role))
        object.__setattr__(self, "state", EndpointState(self.state))
        if not isinstance(self.metadata, Mapping):
            raise TypeError(f"metadata must be a Mapping, got {type(self.metadata).__name__}")
        object.__setattr__(self, "metadata", _freeze_metadata_value(dict(self.metadata)))

    def __getstate__(self) -> dict[str, Any]:
        return {
            "server_id": self.server_id,
            "role": self.role,
            "pool_name": self.pool_name,
            "replica_rank": self.replica_rank,
            "state": self.state,
            "policy_version": self.policy_version,
            "http_address": self.http_address,
            "kv_endpoint": self.kv_endpoint,
            "node_id": self.node_id,
            "metadata": _unfreeze_metadata_value(self.metadata),
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if type(state) is not dict or set(state.keys()) != _DESCRIPTOR_FIELD_NAMES:
            raise ValueError(
                f"Invalid EndpointDescriptor state keys: expected {sorted(_DESCRIPTOR_FIELD_NAMES)}, "
                f"got {sorted(state.keys()) if isinstance(state, dict) else type(state).__name__}"
            )
        for key in _DESCRIPTOR_FIELD_NAMES:
            object.__setattr__(self, key, state[key])
        self.__post_init__()

    def to_routing_dict(self, inflight: int | None = None) -> dict[str, Any]:
        """Serialize only the JSON-safe scheduling allowlist fields."""
        return _project_endpoint_routing_dict(self, inflight=inflight)


@dataclass(frozen=True)
class PoolSnapshot:
    """Versioned immutable view of all registered inference endpoints."""

    snapshot_version: int
    endpoints: tuple[EndpointDescriptor, ...] = ()
    has_registered_pools: bool = True

    def __post_init__(self) -> None:
        _validate_int("snapshot_version", self.snapshot_version)
        if self.snapshot_version < 0:
            raise ValueError(f"snapshot_version must be >= 0, got {self.snapshot_version}")
        if type(self.has_registered_pools) is not bool:
            raise TypeError(f"has_registered_pools must be a bool, got {type(self.has_registered_pools).__name__}")
        endpoints = tuple(self.endpoints)
        seen: set[str] = set()
        for ep in endpoints:
            if type(ep) is not EndpointDescriptor:
                raise TypeError(f"PoolSnapshot endpoints must be exact EndpointDescriptor, got {type(ep).__name__}")
            if ep.server_id in seen:
                raise ValueError(f"Duplicate server_id in PoolSnapshot: {ep.server_id!r}")
            seen.add(ep.server_id)
        object.__setattr__(self, "endpoints", endpoints)

    def by_role(self, role: ServerRole | str) -> tuple[EndpointDescriptor, ...]:
        """Return all endpoints matching ``role`` regardless of state."""
        target = ServerRole(role)
        return tuple(ep for ep in self.endpoints if ep.role is target)

    def ready_by_role(self, role: ServerRole | str) -> tuple[EndpointDescriptor, ...]:
        """Return all ``READY`` endpoints matching ``role``."""
        target = ServerRole(role)
        return tuple(ep for ep in self.endpoints if ep.role is target and ep.state is EndpointState.READY)

    def get(self, server_id: str) -> EndpointDescriptor | None:
        """Look up an endpoint descriptor by ``server_id``."""
        for ep in self.endpoints:
            if ep.server_id == server_id:
                return ep
        return None

    def has_pd_topology(self) -> bool:
        """Return True when the snapshot contains both prefill and decode endpoints."""
        has_prefill = any(ep.role is ServerRole.PREFILL for ep in self.endpoints)
        has_decode = any(ep.role is ServerRole.DECODE for ep in self.endpoints)
        return has_prefill and has_decode

    def to_routing_payload(self, inflight_by_id: Mapping[str, int] | None = None) -> dict[str, Any]:
        """Serialize this snapshot into a JSON-safe payload for external routers."""
        return {
            "snapshot_version": self.snapshot_version,
            "endpoints": [
                _project_endpoint_routing_dict(
                    ep,
                    inflight=None if inflight_by_id is None else inflight_by_id.get(ep.server_id, 0),
                )
                for ep in self.endpoints
            ],
        }


@dataclass(frozen=True)
class RoutingRequest:
    """Scheduling metadata describing a single inference routing decision."""

    request_id: str
    session_id: str | None = None
    prompt_len: int | None = None
    prompt_prefix_hashes: tuple[str, ...] = ()
    require_pd_pair: bool = False
    required_policy_version: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_non_empty_str("RoutingRequest.request_id", self.request_id)
        _validate_optional_str("session_id", self.session_id)
        _validate_optional_int("prompt_len", self.prompt_len)
        _validate_optional_int("required_policy_version", self.required_policy_version)
        if type(self.require_pd_pair) is not bool:
            raise TypeError(f"require_pd_pair must be a bool, got {type(self.require_pd_pair).__name__}")
        if isinstance(self.prompt_prefix_hashes, str | bytes):
            raise TypeError("prompt_prefix_hashes must be a sequence of strings, not a single str/bytes")
        hashes = tuple(self.prompt_prefix_hashes)
        for item in hashes:
            if _is_actor_handle_like(item) or type(item) is not str:
                raise TypeError(f"prompt_prefix_hashes entries must be plain str, got {type(item).__name__}")
        object.__setattr__(self, "prompt_prefix_hashes", hashes)
        object.__setattr__(self, "extra", dict(self.extra))

    def to_wire_dict(
        self,
        snapshot_version: int | None = None,
        candidates: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Serialize only the strict scheduling metadata allowlist.

        ``self.extra`` is intentionally never serialized so prompt token IDs,
        multimodal payloads, tensors, and Ray handles cannot leak onto the wire.
        """
        validated_snapshot_version = _validate_optional_int("snapshot_version", snapshot_version)
        payload: dict[str, Any] = {
            "request_id": self.request_id,
            "session_id": self.session_id,
            "prompt_len": self.prompt_len,
            "prompt_prefix_hashes": list(self.prompt_prefix_hashes),
            "require_pd_pair": self.require_pd_pair,
            "required_policy_version": self.required_policy_version,
        }
        if validated_snapshot_version is not None:
            payload["snapshot_version"] = validated_snapshot_version
        if candidates is not None:
            sanitized_candidates: list[dict[str, Any]] = []
            for candidate in candidates:
                if not isinstance(candidate, Mapping):
                    raise TypeError(f"Wire candidate must be a Mapping, got {type(candidate).__name__}")
                filtered: dict[str, Any] = {}
                for key, value in candidate.items():
                    if key not in _CANDIDATE_WIRE_KEYS:
                        continue
                    if _is_actor_handle_like(value):
                        raise TypeError(f"ActorHandle-like object not allowed in wire candidate field {key!r}")
                    if key in _CANDIDATE_INT_KEYS:
                        filtered[key] = _validate_optional_int(f"candidate[{key!r}]", value)
                    else:
                        if isinstance(value, ServerRole | EndpointState):
                            value = value.value
                        if _is_actor_handle_like(value) or (value is not None and type(value) is not str):
                            raise TypeError(
                                f"Wire candidate field {key!r} must be plain str or None, got {type(value).__name__}"
                            )
                        filtered[key] = value
                sanitized_candidates.append(filtered)
            payload["candidates"] = sanitized_candidates
        return payload


@dataclass
class ReservationLease:
    """Tracks in-flight reservation ownership with independent P/D leg release."""

    lease_id: str
    request_id: str
    target_id: str
    decode_id: str | None = None
    prefill_released: bool = False
    decode_released: bool = False
    policy_version: int | None = None

    @property
    def is_fully_released(self) -> bool:
        """Return True once every reserved leg of this lease has been released."""
        return self.prefill_released and (self.decode_id is None or self.decode_released)


@dataclass(frozen=True)
class RoutingDecision:
    """Selected target endpoint(s) and optional reservation lease."""

    target_id: str
    decode_id: str | None = None
    lease: ReservationLease | None = None
    routing_metadata: dict[str, Any] = field(default_factory=dict)


def resolve_segment_token_version_spans(
    token_count: int,
    *,
    global_steps: int | None = None,
    min_global_steps: int | None = None,
    max_global_steps: int | None = None,
    explicit_spans: Sequence[tuple[int, int, int]] | None = None,
) -> list[tuple[int, int, int]]:
    """Resolve per-token weight-version spans under the 3-state keep-mode contract.

    Aligned with #9220, #9447, and #9499 (engine emission stays in #9220/#9447;
    client defense-in-depth guards and PPO staleness masking stay in #9499):

    1. When ``explicit_spans`` is provided (including explicit ``[]``), validate
       all span fields as non-``bool`` ``int`` values, clamp spans to
       ``[0, token_count]``, drop empty/inverted entries, sort, merge adjacent
       or overlapping identical-version spans, and raise ``ValueError`` on
       conflicting overlapping versions. Explicit ``[]`` never falls back to
       ``global_steps``.
    2. When ``explicit_spans`` is omitted and ``min_global_steps != max_global_steps``,
       return ``[]`` instead of fabricating a single-version span across a
       keep-mode weight-update straddle.
    3. Otherwise attribute ``[0, token_count)`` to ``global_steps`` (or
       ``min_global_steps`` when ``global_steps`` is ``None``), or return ``[]``
       if no version is known.
    """
    token_count = _validate_int("token_count", token_count)
    global_steps = _validate_optional_int("global_steps", global_steps)
    min_global_steps = _validate_optional_int("min_global_steps", min_global_steps)
    max_global_steps = _validate_optional_int("max_global_steps", max_global_steps)

    if explicit_spans is not None:
        validated_spans: list[tuple[int, int, int]] = []
        for entry in explicit_spans:
            if type(entry) not in _CONTAINER_SEQ_TYPES or len(entry) != 3:
                raise ValueError(f"Each span must be a 3-tuple (start, end, version), got {entry!r}")
            start, end, version = entry
            validated_spans.append(
                (
                    _validate_int("span.start", start),
                    _validate_int("span.end", end),
                    _validate_int("span.version", version),
                )
            )
        if token_count <= 0:
            return []
        normalized: list[tuple[int, int, int]] = []
        for start, end, version in validated_spans:
            clamped_start = max(0, min(token_count, start))
            clamped_end = max(0, min(token_count, end))
            if clamped_start < clamped_end:
                normalized.append((clamped_start, clamped_end, version))
        normalized.sort(key=lambda item: (item[0], item[1], item[2]))
        coalesced: list[tuple[int, int, int]] = []
        for start, end, version in normalized:
            if coalesced:
                prev_start, prev_end, prev_version = coalesced[-1]
                if start < prev_end and version != prev_version:
                    raise ValueError(
                        f"Conflicting overlapping token version spans: "
                        f"{(prev_start, prev_end, prev_version)} overlaps {(start, end, version)}"
                    )
                if start <= prev_end and version == prev_version:
                    coalesced[-1] = (prev_start, max(prev_end, end), prev_version)
                    continue
            coalesced.append((start, end, version))
        return coalesced

    if token_count <= 0:
        return []

    if min_global_steps is not None and max_global_steps is not None and min_global_steps != max_global_steps:
        return []

    version = global_steps if global_steps is not None else min_global_steps
    if version is not None:
        return [(0, token_count, version)]
    return []
