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

"""CPU-only Mock Infra environment; no cluster or credentials, no simulated model.

From a source checkout: PYTHONPATH=verl/experimental python -m infra.demo
The narrowed path bypasses verl's existing root-level training imports.
"""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .contracts import (
    MachineCapacity,
    MachineIdentity,
    MachineState,
    NodeEvent,
    NodeEventType,
    RayNodeInfo,
)
from .testing import MockInfraControlPlane


async def run() -> None:
    """Exercise AUTO recovery with a platform-selected replacement."""
    infra = MockInfraControlPlane("demo-run", "demo-pool", "demo-owner", clock=lambda: 1000.0)
    # verl retains the affected worker's Ray record. Only the adapter knows the host mapping.
    ray_node_record = {
        "NodeID": "ray-worker-01",
        "NodeManagerAddress": "192.0.2.10",
        "NodeName": "worker-01",
        "Alive": False,
    }
    old = MachineIdentity("demo-cluster/node-a", "boot-a")
    new = MachineIdentity("demo-cluster/node-b", "boot-b")
    infra.register_machine(old, MachineState.UNAVAILABLE)
    # Simulated inventory is independent of the worker record supplied by verl.
    infra.bind_ray_node(RayNodeInfo("ray-worker-01", "192.0.2.10", "worker-01"), old)
    health = await infra.query_machine_health(ray_node_record)
    print(json.dumps({"event": "health", **asdict(health)}))

    # The fixture stands in for externally verified cleanup and authorization.
    required = MachineCapacity(profile="accelerator-a", device_count=8)
    infra.approve(ray_node_record, operation_id="recovery-1", requirements=required)
    pending = await infra.recover_machine(ray_node_record)
    print(json.dumps({"event": "pending", **asdict(pending)}))

    # A healthy node alone is insufficient. The platform must supply usable capacity.
    infra.register_machine(new, capacity=required)
    infra.finish_recovery(pending.id, new)
    completed = await infra.get_recovery_status(pending.id)
    assert completed is not None
    print(json.dumps({"event": "replaced", **asdict(completed)}))
    print(json.dumps({"event": "application_verification_required", "traffic_activated": False}))
    assert not {"ray", "torch", "vllm", "kubernetes"}.intersection(sys.modules)


async def run_events() -> None:
    """One trainer-side policy example. Save and reload a step counter, without a model."""
    infra = MockInfraControlPlane("demo-run", "demo-pool", "demo-owner", clock=lambda: 1000.0)
    record = {"NodeID": "trainer-01", "NodeManagerAddress": "192.0.2.20"}
    host = MachineIdentity("demo-cluster/node-c", "boot-c")
    infra.register_machine(host)
    infra.bind_ray_node(RayNodeInfo("trainer-01", "192.0.2.20"), host)

    pending: dict[str, NodeEvent] = {}
    async with infra.subscribe_node_events([record]) as events:
        # The platform repeats the same notice. Delivery requires no health poll.
        for _ in range(2):
            infra.publish_node_event(
                host,
                NodeEventType.DRAIN,
                event_id="drain-1",
                reason="scheduled maintenance",
                deadline_unix_s=1120.0,
            )
        for _ in range(2):
            event = await anext(events)
            if event.kind == NodeEventType.DRAIN:
                pending.setdefault(event.event_id, event)
        print(json.dumps({"event": "notice", **asdict(pending["drain-1"])}))
        print(json.dumps({"event": "checkpoint_requested", "deliveries": 2, "pending": len(pending)}))

        # Simulated next consistent training step. A real trainer coordinates all
        # ranks and invokes its existing checkpoint writer here, outside the listener.
        now, step = 1005.0, 42
        for notice in pending.values():
            if notice.machine != host or (notice.deadline_unix_s is not None and now >= notice.deadline_unix_s):
                continue
            with TemporaryDirectory() as directory:
                path = Path(directory) / "step.json"
                path.write_text(json.dumps({"step": step}))
                restored = json.loads(path.read_text())
                print(json.dumps({"event": "checkpoint_verified", "event_id": notice.event_id, **restored}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", action="store_true", help="Run the node-drain subscription example.")
    asyncio.run(run_events() if parser.parse_args().events else run())
