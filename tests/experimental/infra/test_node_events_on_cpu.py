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


"""Exercise live node notices without a Ray cluster or platform credentials."""

import asyncio
import json
import unittest
from dataclasses import replace

from verl.experimental.infra.contracts import (
    MachineIdentity,
    MachineState,
    NodeEventGap,
    NodeEventType,
    NoOpInfraControlPlane,
    RayNodeInfo,
    StaleMachine,
)
from verl.experimental.infra.demo import run_events
from verl.experimental.infra.testing import MockInfraControlPlane


class NodeEventTests(unittest.IsolatedAsyncioTestCase):
    """Each watch is a scoped, bounded, single-reader stream."""

    def setUp(self):
        self.now = 1000.0
        self.infra = MockInfraControlPlane("run", "pool", "owner", clock=lambda: self.now)
        self.host = MachineIdentity("host-a", "boot-1")
        self.other = MachineIdentity("host-b", "boot-1")
        self.record = {"NodeID": "ray-1", "NodeManagerAddress": "192.0.2.1"}
        self.infra.register_machine(self.host)
        self.infra.register_machine(self.other)
        self.infra.bind_ray_node(RayNodeInfo("ray-1", "192.0.2.1"), self.host)

    def publish(self, event_id="notice", machine=None):
        self.infra.publish_node_event(
            machine or self.host,
            NodeEventType.DRAIN,
            event_id=event_id,
            reason="maintenance",
            deadline_unix_s=self.now + 60,
        )

    async def test_push_before_failure_filters_hosts_and_groups_affected_workers(self):
        sibling = {"NodeID": "ray-2", "NodeManagerAddress": "192.0.2.2"}
        self.infra.bind_ray_node(RayNodeInfo.from_ray_node(sibling), self.host)
        self.publish("before-subscription")
        async with self.infra.subscribe_node_events([self.record, sibling, self.record]) as stream:
            self.record["NodeID"] = "changed"
            self.publish("unrelated", self.other)
            self.publish()
            event = await asyncio.wait_for(anext(stream), 1)
            self.assertEqual(event.event_id, "notice")
            self.assertEqual(event.state, MachineState.HEALTHY)
            self.assertEqual(event.kind, NodeEventType.DRAIN)
            self.assertEqual(event.deadline_unix_s, 1060.0)
            self.assertEqual(event.machine, self.host)
            self.assertEqual([node.ray_node_id for node in event.nodes], ["ray-1", "ray-2"])
            self.assertIsNone(await self.infra.get_recovery_status("notice"))

    async def test_health_transition_fans_out_to_independent_subscribers(self):
        async with self.infra.subscribe_node_events([self.record]) as first:
            async with self.infra.subscribe_node_events([self.record]) as second:
                self.infra.register_machine(self.host, MachineState.DEGRADED)
                self.infra.publish_node_event(
                    self.host, NodeEventType.NOT_READY, event_id="health", reason="device degraded"
                )
                event = await anext(first)
                self.assertEqual(event.kind, "NOT_READY")
                self.assertEqual(event.state, MachineState.DEGRADED)
                self.assertEqual(event, await anext(second))
            self.publish()
            self.assertEqual((await anext(first)).event_id, "notice")
            with self.assertRaises(StopAsyncIteration):
                await anext(second)

    async def test_extension_preserves_wire_name_and_stream_continues_after_unknown_kind(self):
        async with self.infra.subscribe_node_events([self.record]) as stream:
            custom = "example.org/GPU_THROTTLED"
            self.infra.publish_node_event(self.host, custom, event_id="thermal", reason="high temperature")
            self.infra.register_machine(self.host, MachineState.UNAVAILABLE)
            self.infra.publish_node_event(self.host, NodeEventType.PREEMPTED, event_id="lost", reason="reclaimed")
            extension = await anext(stream)
            self.assertEqual(extension.kind, custom)
            self.assertEqual(extension.nodes, (RayNodeInfo.from_ray_node(self.record),))
            lost = await anext(stream)
            self.assertEqual(lost.kind, "PREEMPTED")
            self.assertEqual(lost.state, MachineState.UNAVAILABLE)
            self.assertIsNone(lost.deadline_unix_s)

    async def test_invalid_kinds_are_rejected_without_closing_stream(self):
        async with self.infra.subscribe_node_events([self.record]) as stream:
            for kind in ("", " ", " DRAIN", "bad kind", None, 1):
                with self.assertRaisesRegex(ValueError, "event kind"):
                    self.infra.publish_node_event(self.host, kind, event_id="invalid", reason="test")
            self.publish()
            self.assertEqual((await anext(stream)).kind, "DRAIN")

    async def test_invalid_targets_never_open_partial_watches(self):
        for records, error in (
            ([], ValueError),
            ([self.record, {**self.record, "NodeID": "unknown"}], StaleMachine),
            ([{**self.record, "NodeManagerAddress": "192.0.2.99"}], StaleMachine),
        ):
            with self.assertRaises(error):
                async with self.infra.subscribe_node_events(records):
                    self.fail("watch unexpectedly opened")
        self.assertFalse(self.infra._watches)

    async def test_separate_runs_do_not_share_bindings(self):
        foreign = MockInfraControlPlane("other", "pool", "owner")
        with self.assertRaises(StaleMachine):
            async with foreign.subscribe_node_events([self.record]):
                self.fail("unauthorized watch")

    async def test_reboot_invalidates_queued_notices(self):
        async with self.infra.subscribe_node_events([self.record]) as stream:
            self.publish()
            self.infra.register_machine(replace(self.host, incarnation="boot-2"))
            with self.assertRaises(StaleMachine):
                await anext(stream)

    async def test_cancel_unsubscribes_while_waiting(self):
        ready = asyncio.Event()

        async def listen():
            async with self.infra.subscribe_node_events([self.record]) as stream:
                ready.set()
                async for _ in stream:
                    self.fail("unexpected delivery")

        task = asyncio.create_task(listen())
        await asyncio.wait_for(ready.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(self.infra._watches)

    async def test_slow_subscriber_gets_explicit_gap_without_blocking_others(self):
        async with self.infra.subscribe_node_events([self.record]) as slow:
            async with self.infra.subscribe_node_events([self.record]) as fast:
                for index in range(65):
                    self.publish(str(index))
                    self.assertEqual((await anext(fast)).event_id, str(index))
                with self.assertRaises(NodeEventGap):
                    await anext(slow)

    async def test_idle_watch_has_a_deadline_and_releases_resources(self):
        with self.assertRaises(TimeoutError):
            async with self.infra.subscribe_node_events([self.record], timeout_s=0.02) as stream:
                await anext(stream)
        self.assertFalse(self.infra._watches)

    async def test_expired_watch_never_yields_buffered_event(self):
        async with self.infra.subscribe_node_events([self.record]) as stream:
            self.publish()
            self.now += 301
            with self.assertRaises(TimeoutError):
                await anext(stream)

    async def test_noop_stream_is_empty(self):
        async with NoOpInfraControlPlane().subscribe_node_events([self.record]) as events:
            self.assertEqual([event async for event in events], [])


def test_demo_coalesces_duplicate_notices_before_checkpoint(capsys):
    """The application makes one safe-point decision for two deliveries."""
    asyncio.run(run_events())
    notice, requested, saved = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert notice["kind"] == "DRAIN"
    assert notice["state"] == "healthy"
    assert requested == {"event": "checkpoint_requested", "deliveries": 2, "pending": 1}
    assert saved == {"event": "checkpoint_verified", "event_id": notice["event_id"], "step": 42}
