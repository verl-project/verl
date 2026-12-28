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

"""Explicitly injected, single-event-loop Mock Infra for provider contract tests.

Only infrastructure state is simulated. This never starts actors, repairs real
hardware, releases a placement group, or certifies model/weight readiness. The
registry is in-memory and is not a durable authorization or recovery service.
"""

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace

from .contracts import (
    API_VERSION,
    IdempotencyConflict,
    MachineCapacity,
    MachineHealth,
    MachineIdentity,
    MachineState,
    NodeEvent,
    NodeEventGap,
    OperationContext,
    RayNodeInfo,
    RecoveryOperation,
    RecoveryRequest,
    RecoveryState,
    RecoveryStrategy,
    ScopeDenied,
    StaleMachine,
    _check_deadline,
    _deadline,
)

_Inbox = asyncio.Queue[NodeEvent | NodeEventGap | StaleMachine | None]


class MockInfraControlPlane:
    """Deterministic fixture with explicit identity, ownership and approval grants.

    Fixture methods stand in for trusted platform observations, not application
    callbacks. Repeated operation IDs adopt the existing outcome; refreshed
    deadlines do not change the accepted immutable intent.
    """

    api_version = API_VERSION

    def __init__(
        self,
        run_id: str = "mock",
        scope: str = "pool",
        owner_token_ref: str = "owner",
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._owner = (run_id, scope, owner_token_ref)
        if not all(self._owner):
            raise ScopeDenied("missing mock ownership")
        self._clock = clock
        self._machines: dict[str, tuple[MachineIdentity, MachineState, MachineCapacity | None]] = {}
        self._bindings: dict[str, tuple[RayNodeInfo, MachineIdentity]] = {}
        self._busy: set[MachineIdentity] = set()
        self._retired: set[MachineIdentity] = set()
        self._approvals: dict[RecoveryRequest, MachineIdentity] = {}
        self._requests: dict[str, RecoveryRequest] = {}
        self._operations: dict[str, RecoveryOperation] = {}
        self._watches: dict[_Inbox, dict[MachineIdentity, tuple[RayNodeInfo, ...]]] = {}

    def register_machine(
        self,
        machine: MachineIdentity,
        state: MachineState = MachineState.HEALTHY,
        *,
        capacity: MachineCapacity | None = None,
    ) -> None:
        """Fixture: observe identity, health and capacity available to this run."""
        if not machine.machine_id or not machine.incarnation:
            raise ValueError("machine identity and incarnation are required")
        if machine in self._retired:
            raise StaleMachine("a replaced incarnation cannot be registered again")
        previous = self._machines.get(machine.machine_id)
        if previous and previous[0] != machine:
            self._retire(previous[0])
        self._machines[machine.machine_id] = (machine, state, capacity)

    def bind_ray_node(self, node: RayNodeInfo, machine: MachineIdentity) -> None:
        """Fixture: supply trusted inventory for this run, independently of the caller."""
        self._require_current(machine)
        binding = (node, machine)
        if self._bindings.setdefault(node.ray_node_id, binding) != binding:
            raise StaleMachine("a Ray node ID cannot be rebound to another identity")

    def _resolve(self, node: RayNodeInfo) -> MachineIdentity:
        binding = self._bindings.get(node.ray_node_id)
        if binding is None:
            raise StaleMachine("no trusted binding for this Ray node ID")
        known, machine = binding
        if node.node_ip != known.node_ip or (node.node_name and node.node_name != known.node_name):
            raise StaleMachine("Ray metadata conflicts with platform inventory")
        self._require_current(machine)
        return machine

    def set_machine_busy(self, machine: MachineIdentity, busy: bool) -> None:
        """Fixture: invalidate prior approvals when another workload starts using the machine."""
        self._require_current(machine)
        if busy:
            self._busy.add(machine)
            self._approvals = {grant: target for grant, target in self._approvals.items() if target != machine}
        else:
            self._busy.discard(machine)

    def approve(
        self,
        record: Mapping[str, object],
        *,
        operation_id: str,
        requirements: MachineCapacity,
        strategy: RecoveryStrategy = RecoveryStrategy.AUTO,
        valid_for_s: float = 60,
    ) -> None:
        """Test fixture only: issue a time-limited platform grant after simulated cleanup."""
        run, scope, owner = self._owner
        ctx = OperationContext(run, scope, operation_id, owner, _deadline(valid_for_s, self._clock()))
        self.authorize_recovery(
            RecoveryRequest(ctx, RayNodeInfo.from_ray_node(record), strategy, requirements, "mock-grant")
        )

    def authorize_recovery(self, request: RecoveryRequest) -> None:
        """Fixture: attest cleanup and permission from all affected owners for this request."""
        self._check_context(request.context)
        machine = self._resolve(request.node)
        if not request.authorization_ref or machine in self._busy:
            raise ScopeDenied("recovery requires an idle source and a valid authorization")
        if not isinstance(request.strategy, RecoveryStrategy):
            raise ValueError("unsupported recovery strategy")
        self._approvals[request] = machine

    def _check_context(self, context: OperationContext) -> None:
        _check_deadline(context, self._clock())
        if (context.run_id, context.scope, context.owner_token_ref) != self._owner:
            raise ScopeDenied("request run, scope, or ownership reference does not match")

    def _require_current(self, machine: MachineIdentity) -> None:
        current = self._machines.get(machine.machine_id)
        if current is None or current[0] != machine or machine in self._retired:
            raise StaleMachine("machine is unknown or its incarnation has changed")

    def _retire(self, machine: MachineIdentity) -> None:
        self._retired.add(machine)
        for inbox, targets in list(self._watches.items()):
            if machine in targets:
                self._close_watch(inbox, StaleMachine("watched machine changed; refresh Ray membership"))

    def _close_watch(self, inbox: _Inbox, error: NodeEventGap | StaleMachine | None = None) -> None:
        if self._watches.pop(inbox, None) is not None:
            while not inbox.empty():
                inbox.get_nowait()
            inbox.put_nowait(error)

    @asynccontextmanager
    async def subscribe_node_events(
        self, ray_node_records: Sequence[Mapping[str, object]], *, timeout_s: float = 300
    ) -> AsyncIterator[AsyncIterator[NodeEvent]]:
        """Watch future events after validating every worker against trusted inventory."""
        deadline = _deadline(timeout_s, self._clock())
        targets: dict[MachineIdentity, dict[str, RayNodeInfo]] = {}
        for record in ray_node_records:
            node = RayNodeInfo.from_ray_node(record)
            machine = self._resolve(node)
            targets.setdefault(machine, {})[node.ray_node_id] = node
        if not targets:
            raise ValueError("at least one Ray node record is required")
        del record, ray_node_records  # Keep only the normalized identities during the watch.

        inbox: _Inbox = asyncio.Queue(maxsize=64)
        self._watches[inbox] = {machine: tuple(nodes.values()) for machine, nodes in targets.items()}

        async def read() -> AsyncIterator[NodeEvent]:
            while True:
                if self._clock() >= deadline:
                    raise TimeoutError("watch expired")
                item = await asyncio.wait_for(inbox.get(), timeout=deadline - self._clock())
                if isinstance(item, NodeEvent) and inbox not in self._watches:
                    # The watch closed while the queue read was completing.
                    item = inbox.get_nowait()
                if item is None:
                    return
                if isinstance(item, Exception):
                    raise item
                if self._clock() >= deadline:
                    raise TimeoutError("watch expired")
                self._require_current(item.machine)
                yield item

        try:
            yield read()
        finally:
            self._close_watch(inbox)

    def publish_node_event(
        self,
        machine: MachineIdentity,
        kind: str,
        *,
        event_id: str,
        reason: str,
        deadline_unix_s: float | None = None,
    ) -> None:
        """Fixture: broadcast a platform observation without waiting on any subscriber."""
        self._require_current(machine)
        now = self._clock()
        state = self._machines[machine.machine_id][1]
        for inbox, targets in list(self._watches.items()):
            nodes = targets.get(machine)
            if not nodes:
                continue
            event = NodeEvent(event_id, kind, machine, nodes, now, state, reason, deadline_unix_s)
            try:
                inbox.put_nowait(event)
            except asyncio.QueueFull:
                self._close_watch(inbox, NodeEventGap("subscriber fell behind; reconcile node state"))

    async def query_machine_health(
        self, ray_node_record: Mapping[str, object], *, timeout_s: float = 10
    ) -> MachineHealth:
        """Resolve from trusted inventory, returning UNKNOWN for an unmapped node."""
        _deadline(timeout_s, self._clock())
        node = RayNodeInfo.from_ray_node(ray_node_record)
        now = self._clock()
        if node.ray_node_id not in self._bindings:
            return MachineHealth(node, MachineState.UNKNOWN, now, now, "unmapped_ray_node")
        machine = self._resolve(node)
        state = self._machines[machine.machine_id][1]
        return MachineHealth(node, state, now, now + 30, "mock_observation", machine=machine)

    async def recover_machine(
        self, ray_node_record: Mapping[str, object], *, timeout_s: float = 60
    ) -> RecoveryOperation:
        """Resolve one approved intent, or return the previously admitted result."""
        now = self._clock()
        _deadline(timeout_s, now)
        node = RayNodeInfo.from_ray_node(ray_node_record)
        for key, prior in self._requests.items():
            if prior.node == node:
                return self._operations[key]
        machine = self._resolve(node)
        grants = [
            req
            for req, target in self._approvals.items()
            if target == machine and req.node == node and req.context.deadline_unix_s > now
        ]
        if len(grants) != 1:
            raise ScopeDenied("expected exactly one live approval for this worker")
        return self._admit(grants[0])

    def _admit(self, request: RecoveryRequest) -> RecoveryOperation:
        """Validate a trusted fixture grant and enforce its immutable operation ID."""
        self._check_context(request.context)
        key = request.context.operation_id
        previous = self._requests.get(key)
        if previous is not None:
            # The owner is fixed by _check_context. Only the deadline may change.
            if replace(request, context=previous.context) != previous:
                raise IdempotencyConflict("operation ID reused with changed recovery intent")
            return self._operations[key]

        machine = self._resolve(request.node)
        if machine in self._busy or self._approvals.get(request) != machine:
            raise ScopeDenied("missing approval for this machine, strategy and capacity")
        if self._pending_on(machine):
            raise IdempotencyConflict("another recovery is pending for this machine")
        operation = RecoveryOperation(
            key,
            request.node,
            request.strategy,
            request.requirements,
            RecoveryState.PENDING,
            "mock_pending",
            machine=machine,
            retry_after_s=1,
        )
        self._requests[key] = request
        self._operations[key] = operation
        return operation

    def _pending_on(self, machine: MachineIdentity) -> bool:
        return any(
            op.state == RecoveryState.PENDING and op.machine is not None and op.machine.machine_id == machine.machine_id
            for op in self._operations.values()
        )

    async def get_recovery_status(self, operation_id: str, *, timeout_s: float = 30) -> RecoveryOperation | None:
        """Look up the original ID even if the acceptance reply was lost."""
        _deadline(timeout_s, self._clock())
        return self._operations.get(operation_id)

    def finish_recovery(self, operation_id: str, result_machine: MachineIdentity | None) -> None:
        """Fixture: supply a recovered machine, or None for a terminal failure."""
        op = self._operations[operation_id]
        if op.state != RecoveryState.PENDING:
            raise IdempotencyConflict("terminal recovery results cannot be overwritten")
        if result_machine is None:
            self._operations[operation_id] = replace(
                op, state=RecoveryState.FAILED, reason="mock_failed", retry_after_s=0
            )
            return

        self._require_current(result_machine)
        assert op.machine is not None
        if self._approvals.get(self._requests[operation_id]) != op.machine or result_machine in self._busy:
            raise ScopeDenied("source approval was revoked or result machine is busy")
        _, health, capacity = self._machines[result_machine.machine_id]
        if health != MachineState.HEALTHY:
            raise StaleMachine("result machine is unhealthy")
        repaired = op.machine.machine_id == result_machine.machine_id
        if not repaired and self._pending_on(result_machine):
            raise IdempotencyConflict("replacement is itself undergoing recovery")
        self._operations[operation_id] = replace(
            op,
            state=RecoveryState.REPAIRED if repaired else RecoveryState.REPLACED,
            result_machine=result_machine,
            result_capacity=capacity,
            reason="mock_completed",
            retry_after_s=0,
        )
        if not repaired:
            self._retire(op.machine)
        # A second operation cannot claim the same restored capacity.
        self.set_machine_busy(result_machine, True)
