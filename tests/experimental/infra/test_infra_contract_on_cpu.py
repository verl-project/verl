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

"""Executable provider contract: no Ray, accelerator, or platform SDK required."""

import asyncio
import json
import os
import subprocess
import sys
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from verl.experimental.infra.contracts import (
    IdempotencyConflict,
    InfraControlPlane,
    MachineCapacity,
    MachineIdentity,
    MachineState,
    NoOpInfraControlPlane,
    OperationContext,
    RayNodeInfo,
    RecoveryRequest,
    RecoveryState,
    RecoveryStrategy,
    ScopeDenied,
    StaleMachine,
    UnknownOutcome,
)
from verl.experimental.infra.testing import MockInfraControlPlane


class InfraContractTests(unittest.IsolatedAsyncioTestCase):
    """Exercise identity, authorization, capacity and asynchronous outcomes."""

    def setUp(self):
        self.now = 1000.0
        self.infra = MockInfraControlPlane("run", "pool", "owner", clock=lambda: self.now)
        self.machine = MachineIdentity("cluster/node-a", "boot-1")
        self.other = MachineIdentity("cluster/node-b", "boot-1")
        self.record = {"NodeID": "ray-1", "NodeManagerAddress": "192.0.2.10", "NodeName": "worker-1"}
        self.node = RayNodeInfo("ray-1", "192.0.2.10", "worker-1")
        self.other_node = RayNodeInfo("ray-2", "192.0.2.11", "worker-2")
        self.required = MachineCapacity("accelerator-a", 8)
        self.infra.register_machine(self.machine, MachineState.UNAVAILABLE)
        self.infra.register_machine(self.other, capacity=self.required)
        self.infra.bind_ray_node(self.node, self.machine)
        self.infra.bind_ray_node(self.other_node, self.other)
        self.context = OperationContext("run", "pool", "op", "owner", self.now + 60)
        self.request = RecoveryRequest(self.context, self.node, RecoveryStrategy.AUTO, self.required, "approval")

    async def start(self, strategy=RecoveryStrategy.AUTO):
        request = replace(self.request, strategy=strategy)
        self.infra.authorize_recovery(request)
        return await self.infra.recover_machine(self.record)

    async def status(self):
        return await self.infra.get_recovery_status("op")

    async def test_health_has_freshness_and_unknown_is_not_healthy(self):
        health = await self.infra.query_machine_health(self.record)
        self.assertEqual(health.state, MachineState.UNAVAILABLE)
        self.assertEqual(health.observed_at_unix_s, self.now)
        self.assertGreater(health.valid_until_unix_s, self.now)
        absent = await self.infra.query_machine_health({**self.record, "NodeID": "absent"})
        self.assertEqual(absent.state, MachineState.UNKNOWN)
        self.assertEqual(absent.valid_until_unix_s, self.now)

    async def test_query_snapshots_only_identity_fields_from_a_raw_record(self):
        record = {**self.record, "Resources": {"GPU": 8}, "Alive": False, "Labels": {"other": "private"}}
        health = await self.infra.query_machine_health(ray_node_record=record)
        self.assertEqual(health.node, self.node)
        self.assertEqual(set(asdict(health.node)), {"ray_node_id", "node_ip", "node_name"})
        self.assertNotIn("private", json.dumps(asdict(health)))
        self.assertEqual(record["Resources"], {"GPU": 8})
        record["NodeID"] = "another-worker"
        request = replace(self.request, node=health.node)
        self.infra.authorize_recovery(request)
        pending = await self.infra.recover_machine(self.record)
        self.assertEqual(pending.machine, self.machine)
        self.assertEqual(pending.node, self.node)

    async def test_incomplete_or_invalid_ray_record_is_rejected(self):
        for record in (
            [self.record],
            {},
            {"NodeManagerAddress": "192.0.2.10"},
            {"NodeID": "ray-1"},
            {"NodeID": " ", "NodeManagerAddress": "192.0.2.10"},
            {"NodeID": "ray-1", "NodeManagerAddress": " ", "NodeName": "worker-1"},
        ):
            with self.assertRaises(ValueError):
                await self.infra.query_machine_health(record)

    async def test_adapter_resolves_the_same_target_for_diagnosis_and_recovery(self):
        record = {"NodeID": "ray-1", "NodeManagerAddress": "192.0.2.10"}
        health = await self.infra.query_machine_health(record)
        self.assertEqual(health.machine, self.machine)
        self.assertIsNone(health.node.node_name)
        request = replace(self.request, node=health.node)
        self.infra.authorize_recovery(request)
        pending = await self.infra.recover_machine(record)
        self.assertEqual(pending.machine, health.machine)
        self.assertEqual(pending.node, health.node)

    async def test_ip_and_name_reuse_do_not_redirect_recovery(self):
        unknown = replace(self.node, ray_node_id="unmapped")
        health = await self.infra.query_machine_health({**self.record, "NodeID": "unmapped"})
        self.assertEqual(health.state, MachineState.UNKNOWN)
        self.assertIsNone(health.machine)
        self.infra.authorize_recovery(self.request)
        with self.assertRaises(StaleMachine):
            await self.infra.recover_machine({**self.record, "NodeID": unknown.ray_node_id})
        with self.assertRaises(StaleMachine):
            self.infra.bind_ray_node(self.node, self.other)
        self.assertIsNone(await self.status())

    async def test_conflicting_metadata_never_targets_another_machine(self):
        for node in (replace(self.node, node_ip=self.other_node.node_ip), replace(self.node, node_name="another")):
            with self.assertRaises(StaleMachine):
                await self.infra.query_machine_health(
                    {**self.record, "NodeManagerAddress": node.node_ip, "NodeName": node.node_name}
                )
            with self.assertRaises(StaleMachine):
                await self.infra.recover_machine(
                    {**self.record, "NodeManagerAddress": node.node_ip, "NodeName": node.node_name}
                )
        self.assertIsNone(await self.status())

    async def test_new_ray_id_after_reboot_does_not_redirect_replays(self):
        pending = await self.start()
        rebooted = replace(self.machine, incarnation="boot-2")
        new_node = replace(self.node, ray_node_id="ray-restarted")
        self.infra.register_machine(rebooted, capacity=self.required)
        self.infra.bind_ray_node(new_node, rebooted)
        self.assertEqual(
            (await self.infra.query_machine_health({**self.record, "NodeID": "ray-restarted"})).machine,
            rebooted,
        )
        with self.assertRaises(StaleMachine):
            await self.infra.query_machine_health(self.record)
        self.assertEqual(await self.infra.recover_machine(self.record), pending)
        with self.assertRaises(IdempotencyConflict):
            self.infra._admit(replace(self.request, node=new_node))
        self.infra.finish_recovery("op", rebooted)
        self.assertEqual((await self.status()).machine, self.machine)
        self.assertEqual((await self.status()).result_machine, rebooted)
        with self.assertRaises(StaleMachine):
            self.infra.register_machine(self.machine)

    async def test_two_ray_nodes_on_one_host_share_one_recovery_limit(self):
        sibling = RayNodeInfo("ray-sibling", "192.0.2.99")
        self.infra.bind_ray_node(sibling, self.machine)
        await self.start()
        other = replace(self.request, context=replace(self.context, operation_id="second"), node=sibling)
        self.infra.authorize_recovery(other)
        with self.assertRaises(IdempotencyConflict):
            await self.infra.recover_machine({"NodeID": sibling.ray_node_id, "NodeManagerAddress": sibling.node_ip})

    async def test_three_requests_and_one_subscription(self):
        expected = {"query_machine_health", "recover_machine", "get_recovery_status"}
        for provider in (InfraControlPlane, MockInfraControlPlane, NoOpInfraControlPlane):
            self.assertIn("subscribe_node_events", vars(provider))
            self.assertEqual({k for k, v in vars(provider).items() if asyncio.iscoroutinefunction(v)}, expected)
        self.assertIsInstance(self.infra, InfraControlPlane)
        self.assertIsInstance(NoOpInfraControlPlane(), InfraControlPlane)

    async def test_stale_source_cannot_be_queried_or_recovered(self):
        self.infra.authorize_recovery(self.request)
        self.infra.register_machine(replace(self.machine, incarnation="boot-2"))
        with self.assertRaises(StaleMachine):
            await self.infra.query_machine_health(self.record)
        with self.assertRaises(StaleMachine):
            await self.infra.recover_machine(self.record)
        self.assertIsNone(await self.status())

    async def test_foreign_grants_and_other_runs_are_isolated(self):
        await self.start()
        for changed in ({"run_id": "other"}, {"scope": "other"}, {"owner_token_ref": "stale"}):
            with self.assertRaises(ScopeDenied):
                self.infra.authorize_recovery(replace(self.request, context=replace(self.context, **changed)))
        other = MockInfraControlPlane("other", "pool", "owner")
        self.assertIsNone(await other.get_recovery_status("op"))
        self.assertEqual((await other.query_machine_health(self.record)).state, MachineState.UNKNOWN)
        with self.assertRaises(StaleMachine):
            await other.recover_machine(self.record)

    async def test_expired_grant_and_invalid_timeout_do_not_mutate(self):
        self.infra.approve(self.record, operation_id="op", requirements=self.required, valid_for_s=10)
        for timeout in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(TimeoutError):
                await self.infra.recover_machine(self.record, timeout_s=timeout)
        self.now += 10
        with self.assertRaises(ScopeDenied):
            await self.infra.recover_machine(self.record)
        self.assertIsNone(await self.status())

    async def test_approval_covers_strategy_capacity_and_machine(self):
        self.infra.authorize_recovery(replace(self.request, strategy=RecoveryStrategy.REPAIR))
        for request in (
            self.request,
            replace(self.request, strategy=RecoveryStrategy.REPLACE),
            replace(self.request, strategy=RecoveryStrategy.REPAIR, node=self.other_node),
            replace(self.request, strategy=RecoveryStrategy.REPAIR, requirements=MachineCapacity("accelerator-a", 16)),
        ):
            with self.assertRaises(ScopeDenied):
                self.infra._admit(request)
        self.assertIsNone(await self.status())

    async def test_busy_source_invalidates_approval(self):
        self.infra.authorize_recovery(self.request)
        self.infra.set_machine_busy(self.machine, True)
        with self.assertRaises(ScopeDenied):
            self.infra.authorize_recovery(self.request)
        self.infra.set_machine_busy(self.machine, False)
        with self.assertRaises(ScopeDenied):
            await self.infra.recover_machine(self.record)

    async def test_new_workload_after_acceptance_blocks_completion(self):
        await self.start()
        self.infra.set_machine_busy(self.machine, True)
        with self.assertRaises(ScopeDenied):
            self.infra.finish_recovery("op", self.other)
        self.assertEqual((await self.status()).state, RecoveryState.PENDING)

    async def test_same_id_accepts_refreshed_deadline_and_rejects_changed_intent(self):
        pending = await self.start()
        self.now += 120
        self.assertEqual(pending, await self.infra.recover_machine(self.record, timeout_s=120))
        for changed in (
            {"node": self.other_node},
            {"requirements": MachineCapacity("other", 8)},
            {"strategy": RecoveryStrategy.REPLACE},
            {"authorization_ref": "another"},
        ):
            with self.assertRaises(IdempotencyConflict):
                self.infra._admit(
                    replace(self.request, context=replace(self.context, deadline_unix_s=self.now + 10), **changed)
                )

    async def test_pending_recovery_blocks_second_operation_even_after_reboot(self):
        await self.start()
        second = replace(self.request, context=replace(self.context, operation_id="op2"))
        for machine in (self.machine, replace(self.machine, incarnation="boot-2")):
            self.infra.register_machine(machine)
            node = RayNodeInfo("ray-" + machine.incarnation, self.node.node_ip)
            self.infra.bind_ray_node(node, machine)
            request = replace(second, node=node)
            self.infra.authorize_recovery(request)
            with self.assertRaises(IdempotencyConflict):
                await self.infra.recover_machine({"NodeID": node.ray_node_id, "NodeManagerAddress": node.node_ip})

    async def test_lost_reply_can_be_queried_by_original_id(self):
        async def lose_response():
            await self.start()
            raise UnknownOutcome("accepted response was lost")

        with self.assertRaises(UnknownOutcome):
            await lose_response()
        status = await self.infra.get_recovery_status("op")
        self.assertEqual(status.state, RecoveryState.PENDING)
        self.assertEqual(status, await self.infra.recover_machine(self.record))
        self.assertIsNone(await self.infra.get_recovery_status("absent"))

    async def test_timeout_does_not_cancel_accepted_operation(self):
        async def delayed_response():
            await self.start()
            await asyncio.Event().wait()

        with self.assertRaises(TimeoutError):
            await asyncio.wait_for(delayed_response(), timeout=0.02)
        self.assertEqual((await self.status()).state, RecoveryState.PENDING)

    async def test_auto_repair_with_new_boot_and_extra_capacity(self):
        await self.start()
        rebooted = replace(self.machine, incarnation="boot-2")
        capacity = MachineCapacity("accelerator-a", 16)
        self.infra.register_machine(rebooted, capacity=capacity)
        self.infra.finish_recovery("op", rebooted)
        operation = await self.status()
        self.assertEqual(operation.state, RecoveryState.REPAIRED)
        self.assertEqual(operation.result_machine, rebooted)
        self.assertEqual(operation.result_capacity, capacity)
        self.assertEqual(operation, await self.infra.recover_machine(self.record))

    async def test_auto_replacement_supplies_matching_capacity(self):
        await self.start()
        self.infra.finish_recovery("op", self.other)
        result = await self.status()
        self.assertEqual(result.state, RecoveryState.REPLACED)
        self.assertEqual(result.result_machine, self.other)
        self.assertEqual(result.result_capacity, self.required)
        self.assertEqual(json.loads(json.dumps(asdict(result)))["strategy"], "auto")
        with self.assertRaises(IdempotencyConflict):
            self.infra.finish_recovery("op", None)

    async def test_replaced_source_rejects_new_operations_but_preserves_replay(self):
        second = replace(self.request, context=replace(self.context, operation_id="second"))
        await self.start()
        self.infra.authorize_recovery(second)
        self.infra.finish_recovery("op", self.other)
        self.assertEqual(await self.status(), await self.infra.recover_machine(self.record))
        with self.assertRaises(StaleMachine):
            self.infra._admit(second)
        with self.assertRaises(StaleMachine):
            self.infra.register_machine(self.machine)

    async def test_explicit_repair_cannot_substitute_a_different_machine(self):
        await self.start(RecoveryStrategy.REPAIR)
        with self.assertRaises(ValueError):
            self.infra.finish_recovery("op", self.other)
        self.infra.register_machine(self.machine, capacity=self.required)
        self.infra.finish_recovery("op", self.machine)
        self.assertEqual((await self.status()).state, RecoveryState.REPAIRED)

    async def test_explicit_replacement_requires_a_different_logical_machine(self):
        await self.start(RecoveryStrategy.REPLACE)
        rebooted = replace(self.machine, incarnation="boot-2")
        self.infra.register_machine(rebooted, capacity=self.required)
        with self.assertRaises(ValueError):
            self.infra.finish_recovery("op", rebooted)
        self.infra.finish_recovery("op", self.other)
        self.assertEqual((await self.status()).state, RecoveryState.REPLACED)

    async def test_missing_wrong_or_insufficient_capacity_remains_pending(self):
        pending = await self.start()
        for capacity in (None, MachineCapacity("accelerator-b", 16), MachineCapacity("accelerator-a", 7)):
            self.infra.register_machine(self.other, capacity=capacity)
            with self.assertRaises(ValueError):
                self.infra.finish_recovery("op", self.other)
            self.assertEqual(await self.status(), pending)

    async def test_unhealthy_busy_and_stale_results_rejected(self):
        await self.start()
        self.infra.register_machine(self.other, MachineState.DEGRADED, capacity=self.required)
        with self.assertRaises(StaleMachine):
            self.infra.finish_recovery("op", self.other)
        self.infra.register_machine(self.other, capacity=self.required)
        self.infra.set_machine_busy(self.other, True)
        with self.assertRaises(ScopeDenied):
            self.infra.finish_recovery("op", self.other)
        self.infra.register_machine(replace(self.other, incarnation="new"))
        with self.assertRaises(StaleMachine):
            self.infra.finish_recovery("op", self.other)

    async def test_two_operations_cannot_claim_the_same_capacity(self):
        await self.start()
        third = MachineIdentity("cluster/node-c", "boot-1")
        self.infra.register_machine(third, MachineState.UNAVAILABLE)
        node = RayNodeInfo("ray-3", "192.0.2.12")
        self.infra.bind_ray_node(node, third)
        request = replace(self.request, node=node, context=replace(self.context, operation_id="op2"))
        self.infra.authorize_recovery(request)
        await self.infra.recover_machine({"NodeID": node.ray_node_id, "NodeManagerAddress": node.node_ip})
        self.infra.finish_recovery("op", self.other)
        with self.assertRaises(ScopeDenied):
            self.infra.finish_recovery("op2", self.other)

    async def test_failure_has_no_usable_resources(self):
        await self.start()
        self.infra.finish_recovery("op", None)
        failed = await self.status()
        self.assertEqual(failed.state, RecoveryState.FAILED)
        self.assertIsNone(failed.result_machine)
        self.assertIsNone(failed.result_capacity)
        with self.assertRaises(ValueError):
            replace(failed, result_machine=self.other, result_capacity=self.required)

    async def test_invalid_capacity_rejected(self):
        for profile, count in (("", 1), ("x", 0), ("x", -1), ("x", True), ("x", 1.5)):
            with self.assertRaises(ValueError):
                MachineCapacity(profile, count)

    async def test_noop_never_reports_success_or_invents_health(self):
        provider = NoOpInfraControlPlane()
        health = await provider.query_machine_health(self.record)
        self.assertEqual(health.state, MachineState.UNKNOWN)
        self.assertEqual(health.node, self.node)
        self.assertIsNone(health.machine)
        result = await provider.recover_machine(self.record)
        self.assertEqual(result.state, RecoveryState.REFUSED)
        self.assertIsNone(await provider.get_recovery_status("absent"))


def test_standalone_demo_does_not_import_training_or_platform_dependencies():
    """Exercise the complete mock environment in a clean stdlib-only subprocess."""
    root = Path(__file__).resolve().parents[3]
    env = {**os.environ, "PYTHONPATH": str(root / "verl" / "experimental")}
    result = subprocess.run(
        [sys.executable, "-m", "infra.demo"], cwd=root, env=env, text=True, capture_output=True, check=True, timeout=10
    )
    events = [json.loads(line) for line in result.stdout.splitlines()]
    assert [e["event"] for e in events] == [
        "health",
        "pending",
        "replaced",
        "application_verification_required",
    ]
    assert events[0]["node"]["ray_node_id"] == "ray-worker-01"
    assert events[1]["node"] == events[0]["node"]
    assert events[1]["machine"] == events[0]["machine"]
    assert events[2]["result_capacity"] == events[1]["requirements"]
    assert events[2]["result_machine"]["machine_id"] != events[0]["machine"]["machine_id"]
    assert events[-1]["traffic_activated"] is False
