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
"""Handle-free per-endpoint telemetry contracts for rollout scheduling (#9432).

Pure stdlib module (zero Ray / torch / engine imports). Each
:class:`EndpointTelemetry` record is keyed by ``server_id`` (matching the
server address used by ``EndpointDescriptor`` / ``PoolSnapshot``) and carries
the endpoint's ``role`` (``"unified"``, ``"prefill"``, or ``"decode"``) so
both local routers and external decision routers can consume live KV-cache and
scheduler queue telemetry without coupling to Ray actor handles.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

TELEMETRY_ROLES = frozenset({"unified", "prefill", "decode"})

# Explicit numeric keys safe to project onto external router wire payloads.
TELEMETRY_WIRE_KEYS = (
    "kv_cache_usage",
    "num_waiting_requests",
    "num_running_requests",
    "num_waiting_tokens",
    "prefix_cache_hit_rate",
)


def _validate_non_empty_str(name: str, value: Any) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a non-empty str, got {value!r}")
    return value


def _validate_non_negative_int(name: str, value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative int (not bool), got {value!r}")
    return value


def _validate_unit_ratio(name: str, value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {value!r}")
    return float(value)


def _validate_optional_non_negative_int(name: str, value: Any) -> int | None:
    if value is None:
        return None
    return _validate_non_negative_int(name, value)


def _validate_optional_unit_ratio(name: str, value: Any) -> float | None:
    if value is None:
        return None
    return _validate_unit_ratio(name, value)


def _validate_optional_non_negative_float(name: str, value: Any) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite non-negative float, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class EndpointTelemetry:
    """Immutable, handle-free live telemetry snapshot for one rollout endpoint."""

    server_id: str
    kv_cache_usage: float
    num_waiting_requests: int
    num_running_requests: int
    role: str = "unified"
    num_waiting_tokens: int | None = None
    prefix_cache_hit_rate: float | None = None
    observed_at_monotonic: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "server_id", _validate_non_empty_str("server_id", self.server_id))
        if type(self.role) is not str or self.role not in TELEMETRY_ROLES:
            raise ValueError(f"role must be one of {sorted(TELEMETRY_ROLES)}, got {self.role!r}")
        object.__setattr__(self, "kv_cache_usage", _validate_unit_ratio("kv_cache_usage", self.kv_cache_usage))
        object.__setattr__(
            self,
            "num_waiting_requests",
            _validate_non_negative_int("num_waiting_requests", self.num_waiting_requests),
        )
        object.__setattr__(
            self,
            "num_running_requests",
            _validate_non_negative_int("num_running_requests", self.num_running_requests),
        )
        object.__setattr__(
            self,
            "num_waiting_tokens",
            _validate_optional_non_negative_int("num_waiting_tokens", self.num_waiting_tokens),
        )
        object.__setattr__(
            self,
            "prefix_cache_hit_rate",
            _validate_optional_unit_ratio("prefix_cache_hit_rate", self.prefix_cache_hit_rate),
        )
        object.__setattr__(
            self,
            "observed_at_monotonic",
            _validate_optional_non_negative_float("observed_at_monotonic", self.observed_at_monotonic),
        )

    @classmethod
    def from_raw_snapshot(
        cls,
        *,
        server_id: str,
        role: str,
        raw: Mapping[str, Any],
        observed_at_monotonic: float | None = None,
    ) -> EndpointTelemetry:
        """Construct and validate :class:`EndpointTelemetry` from a raw server snapshot mapping."""
        if not isinstance(raw, Mapping):
            raise TypeError(f"raw snapshot must be a mapping, got {type(raw).__name__}")
        missing = [key for key in ("kv_cache_usage", "num_waiting_requests", "num_running_requests") if key not in raw]
        if missing:
            raise ValueError(f"raw telemetry snapshot for {server_id!r} missing required keys: {missing}")
        return cls(
            server_id=server_id,
            role=role,
            kv_cache_usage=raw["kv_cache_usage"],
            num_waiting_requests=raw["num_waiting_requests"],
            num_running_requests=raw["num_running_requests"],
            num_waiting_tokens=raw.get("num_waiting_tokens"),
            prefix_cache_hit_rate=raw.get("prefix_cache_hit_rate"),
            observed_at_monotonic=(
                raw.get("observed_at_monotonic") if observed_at_monotonic is None else observed_at_monotonic
            ),
        )

    def to_wire_metrics(self) -> dict[str, int | float]:
        """Return only validated built-in numeric telemetry fields safe for HTTP wire projection."""
        metrics: dict[str, int | float] = {
            "kv_cache_usage": self.kv_cache_usage,
            "num_waiting_requests": self.num_waiting_requests,
            "num_running_requests": self.num_running_requests,
        }
        if self.num_waiting_tokens is not None:
            metrics["num_waiting_tokens"] = self.num_waiting_tokens
        if self.prefix_cache_hit_rate is not None:
            metrics["prefix_cache_hit_rate"] = self.prefix_cache_hit_rate
        return metrics

    def to_dict(self) -> dict[str, str | int | float]:
        """Return a flat handle-free dict of built-in scalars suitable for metadata/serialization."""
        payload: dict[str, str | int | float] = {
            "server_id": self.server_id,
            "role": self.role,
            **self.to_wire_metrics(),
        }
        if self.observed_at_monotonic is not None:
            payload["observed_at_monotonic"] = self.observed_at_monotonic
        return payload

    def is_stale(self, now_monotonic: float, ttl_s: float) -> bool:
        """Return True if this snapshot has no timestamp or exceeds ``ttl_s`` seconds old."""
        if type(now_monotonic) not in (int, float) or not math.isfinite(now_monotonic):
            raise ValueError(f"now_monotonic must be a finite float, got {now_monotonic!r}")
        if type(ttl_s) not in (int, float) or not math.isfinite(ttl_s) or ttl_s <= 0.0:
            return True
        if self.observed_at_monotonic is None:
            return True
        age = float(now_monotonic) - self.observed_at_monotonic
        return age < 0.0 or age > float(ttl_s)
