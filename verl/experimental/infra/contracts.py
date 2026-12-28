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

"""Proposed infrastructure seam for RFC #8380; stdlib only, no recovery policy.

Identifiers and approval references are opaque, not credentials. Real providers
must authenticate callers and validate approvals against their control plane.
Callers bound each await; a deadline or cancellation is not proof of non-execution.
"""

import math
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable
from uuid import uuid4

API_VERSION = "verl.infrastructure/v1alpha1"


class MachineState(str, Enum):
    """Infrastructure health, never an inference-readiness verdict."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"
    UNKNOWN = "unknown"


class NodeEventType:
    """Standard, case-sensitive event names. Providers may also use namespaced strings."""

    DRAIN = "DRAIN"  # Planned removal, including advance notice of preemption.
    PREEMPTED = "PREEMPTED"  # Capacity has already been reclaimed.
    NOT_READY = "NOT_READY"  # Node readiness was lost. The cause may be transient.


class RecoveryStrategy(str, Enum):
    """AUTO permits either outcome, subject to platform authorization."""

    AUTO = "auto"
    REPAIR = "repair"
    REPLACE = "replace"


class RecoveryState(str, Enum):
    """Infrastructure operation outcome; success does not activate traffic."""

    PENDING = "pending"
    REPAIRED = "repaired"
    REPLACED = "replaced"
    FAILED = "failed"
    REFUSED = "refused"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class OperationContext:
    """Request scope and idempotency key; refreshed deadlines keep the same intent."""

    run_id: str
    scope: str
    operation_id: str
    owner_token_ref: str
    deadline_unix_s: float


@dataclass(frozen=True)
class RayNodeInfo:
    """Small immutable snapshot of the affected worker's Ray node."""

    ray_node_id: str
    node_ip: str
    node_name: str | None = None

    def __post_init__(self) -> None:
        for value in (self.ray_node_id, self.node_ip):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Ray node ID and address are required")
        if self.node_name is not None and not isinstance(self.node_name, str):
            raise ValueError("node name must be a string")

    @classmethod
    def from_ray_node(cls, record: Mapping[str, object]) -> "RayNodeInfo":
        """Copy only identity fields from one ray.nodes() entry, including a cached dead node."""
        if not isinstance(record, Mapping):
            raise ValueError("expected one ray.nodes() record")
        node_id, address, name = record.get("NodeID"), record.get("NodeManagerAddress"), record.get("NodeName")
        if not isinstance(node_id, str) or not isinstance(address, str):
            raise ValueError("missing or invalid Ray NodeID or NodeManagerAddress")
        if name is not None and not isinstance(name, str):
            raise ValueError("invalid Ray NodeName")
        return cls(node_id, address, name or None)


@dataclass(frozen=True)
class MachineIdentity:
    """Provider-resolved machine ID and incarnation, never required from verl."""

    machine_id: str
    incarnation: str


@dataclass(frozen=True)
class MachineHealth:
    """Time-bounded observation; expired or unknown observations are not healthy."""

    node: RayNodeInfo
    state: MachineState
    observed_at_unix_s: float
    valid_until_unix_s: float
    reason: str
    machine: MachineIdentity | None = None


@dataclass(frozen=True)
class NodeEvent:
    """One notice per machine, restricted to the subscriber's affected Ray nodes."""

    event_id: str
    kind: str
    machine: MachineIdentity
    nodes: tuple[RayNodeInfo, ...]
    observed_at_unix_s: float
    state: MachineState
    reason: str
    deadline_unix_s: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind or any(char.isspace() for char in self.kind):
            raise ValueError("event kind must be a nonempty string without whitespace")
        if not self.event_id.strip() or not self.nodes:
            raise ValueError("an event ID and affected nodes are required")
        if not math.isfinite(self.observed_at_unix_s):
            raise ValueError("invalid observation time")
        if self.deadline_unix_s is not None and not math.isfinite(self.deadline_unix_s):
            raise ValueError("invalid event deadline")


@dataclass(frozen=True)
class MachineCapacity:
    """A platform-defined compatibility profile and a count of usable devices."""

    profile: str
    device_count: int

    def __post_init__(self) -> None:
        if not self.profile.strip() or type(self.device_count) is not int or self.device_count < 1:
            raise ValueError("a non-empty profile and a positive integer device count are required")

    def satisfies(self, requirements: "MachineCapacity") -> bool:
        """A larger count cannot compensate for an incompatible profile."""
        return self.profile == requirements.profile and self.device_count >= requirements.device_count


@dataclass(frozen=True)
class RecoveryRequest:
    """Restore capacity for one machine after verified cleanup by verl.

    Approval covers this target, strategy, requirements and affected owners.
    AUTO allows the provider to repair or replace within that approval.
    """

    context: OperationContext
    node: RayNodeInfo
    strategy: RecoveryStrategy
    requirements: MachineCapacity
    authorization_ref: str


@dataclass(frozen=True)
class RecoveryOperation:
    """Success identifies a healthy machine and capacity available to this run."""

    operation_id: str
    node: RayNodeInfo
    strategy: RecoveryStrategy
    requirements: MachineCapacity | None
    state: RecoveryState
    reason: str
    machine: MachineIdentity | None = None
    result_machine: MachineIdentity | None = None
    result_capacity: MachineCapacity | None = None
    retry_after_s: float = 0.0

    @property
    def id(self) -> str:
        """Stable key for get_recovery_status, also serialized as operation_id."""
        return self.operation_id

    def __post_init__(self) -> None:
        if self.requirements is None and self.state != RecoveryState.REFUSED:
            raise ValueError("capacity requirements are missing")
        if self.state == RecoveryState.PENDING and self.machine is None:
            raise ValueError("acceptance requires a resolved source machine")
        if self.state not in (RecoveryState.REPAIRED, RecoveryState.REPLACED):
            if self.result_machine is not None or self.result_capacity is not None:
                raise ValueError("only successful recovery can return resources")
            return
        if self.machine is None or self.result_machine is None or self.result_capacity is None:
            raise ValueError("success requires both a machine identity and capacity")
        if self.requirements is None or not self.result_capacity.satisfies(self.requirements):
            raise ValueError("result does not meet capacity requirements")
        repaired = self.state == RecoveryState.REPAIRED
        if repaired != (self.machine.machine_id == self.result_machine.machine_id):
            raise ValueError("repair preserves the logical machine ID and replacement changes it")
        expected = RecoveryStrategy.REPAIR if repaired else RecoveryStrategy.REPLACE
        if self.strategy not in (RecoveryStrategy.AUTO, expected):
            raise ValueError("outcome conflicts with the requested strategy")


class InfrastructureError(RuntimeError):
    """Stable provider error, independent of platform SDK exception classes."""


class NodeEventGap(InfrastructureError):
    """Events may be missing. Reconcile platform state before resubscribing."""


class StaleMachine(InfrastructureError):
    """The expected incarnation is no longer current; reobserve before mutation."""


class ScopeDenied(InfrastructureError):
    """Run, ownership, or recovery approval is invalid."""


class IdempotencyConflict(InfrastructureError):
    """An operation ID was reused with different recovery intent."""


class UnknownOutcome(InfrastructureError):
    """Acceptance may have happened: reconcile the same operation, never a new ID."""

    def __init__(self, message: str, operation_id: str | None = None):
        super().__init__(message)
        self.operation_id = operation_id


@runtime_checkable
class InfraControlPlane(Protocol):
    """Thin provider interface; implementations do not decide application recovery."""

    api_version: str

    def subscribe_node_events(
        self, ray_node_records: Sequence[Mapping[str, object]], *, timeout_s: float = 300
    ) -> AbstractAsyncContextManager[AsyncIterator[NodeEvent]]:
        """Watch a nonempty set of raw Ray records for at most timeout_s seconds.

        Entering the context establishes the watch. Exiting it releases the watch.
        Forward unknown kinds unchanged so consumers can opt into platform extensions.
        An event never grants recovery permission or executes an application action.
        """
        ...

    async def query_machine_health(
        self, ray_node_record: Mapping[str, object], *, timeout_s: float = 10
    ) -> MachineHealth:
        """Resolve one raw ray.nodes() record in scope and return a stable node snapshot.

        Retain only the identity fields. Never infer machine identity from the IP alone.
        """
        ...

    async def recover_machine(
        self, ray_node_record: Mapping[str, object], *, timeout_s: float = 60
    ) -> RecoveryOperation:
        """Recover under a platform grant for this exact worker. Replay the original record on lost replies."""
        ...

    async def get_recovery_status(self, operation_id: str, *, timeout_s: float = 30) -> RecoveryOperation | None:
        """Lookup by original recovery ID, even if its acceptance reply was lost.

        None means no known record, not proof that a timed-out mutation did not
        execute. Do not start a different recovery on that basis.
        """
        ...


def _deadline(timeout_s: float, now: float) -> float:
    if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise TimeoutError("timeout_s must be finite and positive")
    deadline = now + timeout_s
    if not math.isfinite(deadline) or deadline <= now:
        raise TimeoutError("invalid deadline")
    return deadline


def _refused(node: RayNodeInfo, reason: str) -> RecoveryOperation:
    # No approved intent exists. Do not invent a capacity or persist an operation.
    return RecoveryOperation(uuid4().hex, node, RecoveryStrategy.AUTO, None, RecoveryState.REFUSED, reason)


def _check_deadline(context: OperationContext, now: float) -> None:
    if not all((context.run_id, context.scope, context.operation_id, context.owner_token_ref)):
        raise ScopeDenied("non-empty run, scope, operation and owner references are required")
    if not math.isfinite(context.deadline_unix_s) or now >= context.deadline_unix_s:
        raise TimeoutError("infrastructure request deadline expired or invalid")


class NoOpInfraControlPlane:
    """Default with no I/O or mutations; explicitly declines unsupported actions."""

    api_version = API_VERSION

    @asynccontextmanager
    async def subscribe_node_events(
        self, ray_node_records: Sequence[Mapping[str, object]], *, timeout_s: float = 300
    ) -> AsyncIterator[AsyncIterator[NodeEvent]]:
        """An unconfigured provider returns an empty stream without starting any task."""
        _deadline(timeout_s, time.time())
        if not ray_node_records:
            raise ValueError("at least one Ray node record is required")

        for record in ray_node_records:
            RayNodeInfo.from_ray_node(record)
        del record, ray_node_records

        async def empty() -> AsyncIterator[NodeEvent]:
            for event in ():
                yield event

        yield empty()

    async def query_machine_health(
        self, ray_node_record: Mapping[str, object], *, timeout_s: float = 10
    ) -> MachineHealth:
        """Return UNKNOWN without inventing platform health."""
        now = time.time()
        _deadline(timeout_s, now)
        node = RayNodeInfo.from_ray_node(ray_node_record)
        return MachineHealth(node, MachineState.UNKNOWN, now, now, "provider_not_configured")

    async def recover_machine(
        self, ray_node_record: Mapping[str, object], *, timeout_s: float = 60
    ) -> RecoveryOperation:
        """Decline the request without claiming to have restored capacity."""
        _deadline(timeout_s, time.time())
        return _refused(RayNodeInfo.from_ray_node(ray_node_record), "provider_not_configured")

    async def get_recovery_status(self, operation_id: str, *, timeout_s: float = 30) -> RecoveryOperation | None:
        """Return no known operation; recovery policy belongs to the caller."""
        _deadline(timeout_s, time.time())
        return None
