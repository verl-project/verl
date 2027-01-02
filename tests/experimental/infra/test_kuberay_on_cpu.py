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

"""Exercise the optional KubeRay provider with a scripted Kubernetes API transport."""

import asyncio
import json
import os
import time
import unittest
from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from verl.experimental.infra.contracts import (
    IdempotencyConflict,
    InfraControlPlane,
    MachineCapacity,
    MachineState,
    NodeEventGap,
    RecoveryState,
    ScopeDenied,
    StaleMachine,
    UnknownOutcome,
)

pytest.importorskip("kubernetes_asyncio")
from kubernetes_asyncio.client.exceptions import ApiException  # noqa: E402

from verl.experimental.infra import kuberay  # noqa: E402
from verl.experimental.infra.kuberay import KubeRayInfraControlPlane, WorkerGroup  # noqa: E402


def _resource(name):
    return {
        "metadata": {"name": name, "uid": name + "-uid", "resourceVersion": "20", "labels": {}, "annotations": {}},
        "spec": {},
        "status": {"conditions": [{"type": "Ready", "status": "True"}]},
    }


def _worker(name, host):
    pod = _resource(name)
    pod["metadata"].update(
        namespace="ns",
        labels={
            "infra.verl.ai/profile": "gpu",
            "ray.io/cluster": "ray",
            "ray.io/group": "train",
            "ray.io/node-type": "worker",
        },
        ownerReferences=[{"controller": True, "kind": "RayCluster", "name": "ray", "uid": "cluster"}],
    )
    pod["spec"].update(
        nodeName=host, containers=[{"name": "ray-worker", "resources": {"limits": {"nvidia.com/gpu": "8"}}}]
    )
    pod["status"].update(phase="Running", podIP="192.0.2.1")
    return pod


class _Stream:
    status = 200

    def __init__(self):
        self.queue = asyncio.Queue()
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        self.closed = True

    @property
    async def content(self):
        while True:
            yield json.dumps(await self.queue.get())

    def push(self, obj, action="MODIFIED"):
        self.queue.put_nowait(deepcopy({"type": action, "object": obj}))


class _Api:
    def __init__(self):
        self.pods = [_worker("src", "a")]
        self.streams = {"pods": _Stream()}
        self.cluster = {
            "metadata": {"uid": "cluster"},
            "spec": {"workerGroupSpecs": [{"groupName": "train", "replicas": 1}]},
        }
        self.journal = {
            "metadata": {"resourceVersion": "1"},
            "data": {"owner": json.dumps(["run", "pool", "owner", "cluster", "train"]), "operations": "{}"},
        }
        self.approval = {}
        self.evictions = []
        self.node = _resource("a")
        self.node_calls = []
        self.node_error = None
        self.error = None

    async def call_api(self, path, method, **kwargs):
        if path == "/api/v1/nodes/a":
            self.node_calls.append(method)
            if method == "GET":
                return deepcopy(self.node)
            assert method == "PATCH" and kwargs["header_params"]["Content-Type"] == "application/json-patch+json"
            assert not self.evictions
            if self.node_error:
                raise self.node_error
            uid, version, change = kwargs["body"]
            assert uid == {"op": "test", "path": "/metadata/uid", "value": self.node["metadata"]["uid"]}
            assert version == {"op": "test", "path": "/metadata/resourceVersion", "value": "20"}
            assert change["op"] == "add" and change["path"] == "/spec/taints"
            self.node["spec"]["taints"] = change["value"]
            self.node["metadata"]["resourceVersion"] = "21"
            return deepcopy(self.node)
        assert path.startswith(("/api/v1/namespaces/ns/", "/apis/ray.io/v1/namespaces/ns/")), path
        key = path.split("/")[-1]
        params = dict(kwargs["query_params"])
        if params.get("watch"):
            assert params["resourceVersion"] == "30"
            return self.streams[key]
        if method == "PUT":
            assert key == "journal"
            if kwargs["body"]["metadata"] != self.journal["metadata"]:
                raise ApiException(status=409)
            self.journal = deepcopy(kwargs["body"])
            self.journal["metadata"]["resourceVersion"] = str(int(self.journal["metadata"]["resourceVersion"]) + 1)
            return self.journal
        if method == "POST":
            assert path == "/api/v1/namespaces/ns/pods/src/eviction"
            self.evictions.append(kwargs["body"])
            if self.error:
                raise self.error
            return {"status": "Success"}
        assert method == "GET"
        if key == "pods":
            assert params["labelSelector"] == "ray.io/cluster=ray,ray.io/group=train,ray.io/node-type=worker"
            return {"items": deepcopy(self.pods), "metadata": {"resourceVersion": "30"}}
        if key == "approvals":
            return {"data": {"approval": json.dumps(self.approval)}}
        if key == "journal":
            return deepcopy(self.journal)
        if key == "ray":
            return deepcopy(self.cluster)
        raise AssertionError(path)


class KubeRayTests(unittest.IsolatedAsyncioTestCase):
    """Exercise the actual provider with deterministic API responses."""

    async def asyncSetUp(self):
        self.api = _Api()
        self.group = WorkerGroup("ns", "ray", "cluster", "train", "run", "pool", "owner")
        self.provider = self.new_provider()
        self.record = {"NodeID": "ray-a", "NodeName": "src-uid", "NodeManagerAddress": "192.0.2.1"}
        self.health = await self.provider.query_machine_health(self.record)
        self.required = MachineCapacity("gpu", 8)
        self.api.approval = {
            "cluster_uid": "cluster",
            "group": "train",
            "operation_id": "one",
            "node": asdict(self.health.node),
            "strategy": "auto",
            "requirements": {"profile": "gpu", "device_count": 8},
            "authorization_ref": "permit",
            "owner": ["run", "pool", "owner"],
            "pod_uid": "src-uid",
            "machine": asdict(self.health.machine),
            "expires_at": time.time() + 30,
        }

    def new_provider(self):
        return KubeRayInfraControlPlane(self.api, self.group, journal="journal", approvals="approvals")

    async def test_actor_resolves_id_once_and_reuses_snapshot(self):
        with patch.object(kuberay, "KubeRayInfraControlPlane", return_value=self.provider):
            actor = kuberay._KubeRayActor()
        state = SimpleNamespace(node_id="ray-a", node_ip="192.0.2.1", node_name="src-uid")
        with patch.object(kuberay, "_get_node", return_value=state) as lookup:
            health = await actor.query_machine_health("ray-a")
            self.assertEqual(health.node, self.health.node)
            self.assertEqual((await actor.query_machine_health(self.record)).machine, health.machine)
            pod = self.api.pods[0]
            pod["metadata"]["annotations"]["infra.verl.ai/event"] = json.dumps({"kind": "DRAIN", "id": "1"})
            events = actor.subscribe_node_events([health.node])
            self.assertEqual((await anext(events)).nodes, (health.node,))
            await events.aclose()
            operation = await actor.recover_machine(health.node)
            self.assertEqual(operation.id, "one")
            self.assertEqual((await actor.get_recovery_status(operation.id)).id, operation.id)
            lookup.assert_called_once_with("ray-a", 10)

    async def test_actor_rejects_missing_or_conflicting_identity(self):
        with patch.object(kuberay, "KubeRayInfraControlPlane", return_value=self.provider):
            actor = kuberay._KubeRayActor()
        for result in (None, SimpleNamespace(node_id="other")):
            with patch.object(kuberay, "_get_node", return_value=result):
                with self.assertRaises(StaleMachine):
                    await actor.query_machine_health("ray-a")
        with self.assertRaises(ValueError):
            await actor.query_machine_health("")
        with self.assertRaises(TimeoutError):
            await actor.query_machine_health("ray-a", timeout_s=0)
        self.assertFalse(self.api.evictions)

    async def test_read_only_default(self):
        provider = KubeRayInfraControlPlane(self.api, self.group)
        self.assertIsInstance(provider, InfraControlPlane)
        self.assertEqual(self.health.state, MachineState.HEALTHY)
        self.assertEqual((await provider.recover_machine(self.record)).state, RecoveryState.REFUSED)
        self.assertIsNone(await provider.get_recovery_status("one"))
        self.assertFalse(self.api.evictions)

    async def test_never_match_by_ip_only(self):
        del self.record["NodeName"]
        self.assertEqual((await self.provider.query_machine_health(self.record)).state, MachineState.UNKNOWN)
        self.api.pods[0]["metadata"]["annotations"]["infra.verl.ai/ray-node-id"] = "ray-a"
        self.assertEqual((await self.provider.query_machine_health(self.record)).machine, self.health.machine)
        self.record["NodeManagerAddress"] = "192.0.2.2"
        with self.assertRaises(StaleMachine):
            await self.provider.query_machine_health(self.record)

    async def test_foreign_worker_or_context_denied(self):
        foreign = KubeRayInfraControlPlane(
            self.api, replace(self.group, scope="other"), journal="journal", approvals="approvals"
        )
        with self.assertRaises(ScopeDenied):
            await foreign.recover_machine(self.record)
        self.api.pods[0]["metadata"]["ownerReferences"][0]["uid"] = "recreated"
        with self.assertRaises(StaleMachine):
            await self.provider.query_machine_health(self.record)

    async def test_pod_watch_extension_drain_and_preemption(self):
        pod = self.api.pods[0]
        feed = self.api.streams["pods"]
        async with self.provider.subscribe_node_events([self.record]) as events:
            pod["metadata"]["annotations"]["infra.verl.ai/event"] = json.dumps({"kind": "example.org/HOT", "id": "1"})
            feed.push(pod)
            self.assertEqual((await anext(events)).kind, "example.org/HOT")
            pod["status"]["conditions"].append(
                {"type": "DisruptionTarget", "status": "True", "reason": "PreemptionByScheduler"}
            )
            feed.push(pod)
            self.assertEqual((await anext(events)).kind, "DRAIN")
            feed.push(pod, "DELETED")
            self.assertEqual((await anext(events)).kind, "PREEMPTED")
            with self.assertRaises(StaleMachine):
                await anext(events)
        self.assertTrue(all(s.closed for s in self.api.streams.values()))

    async def test_unrelated_delete_does_not_mean_preemption(self):
        async with self.provider.subscribe_node_events([self.record]) as events:
            self.api.streams["pods"].push(self.api.pods[0], "DELETED")
            self.assertEqual((await anext(events)).kind, "NOT_READY")

    async def test_pod_readiness_and_ray_container_restart(self):
        pod = self.api.pods[0]
        pod["metadata"]["annotations"]["infra.verl.ai/ray-node-id"] = "ray-a"
        async with self.provider.subscribe_node_events([self.record]) as events:
            pod["status"]["conditions"][0]["status"] = "Unknown"
            self.api.streams["pods"].push(pod)
            event = await anext(events)
            self.assertEqual(event.kind, "NOT_READY")
            self.assertEqual(event.machine, self.health.machine)
            pod["status"]["containerStatuses"] = [{"name": "ray-worker", "restartCount": 1}]
            self.api.streams["pods"].push(pod)
            with self.assertRaises(StaleMachine):
                await anext(events)
        self.assertEqual((await self.provider.query_machine_health(self.record)).machine.incarnation, "1")
        with self.assertRaises(ScopeDenied):
            await self.provider.recover_machine(self.record)
        self.assertFalse(self.api.evictions)

    async def test_watch_gap_is_explicit(self):
        async with self.provider.subscribe_node_events([self.record]) as events:
            self.api.streams["pods"].push({"code": 410}, "ERROR")
            with self.assertRaises(NodeEventGap):
                await anext(events)

    async def test_bound_eviction_and_persistent_replay(self):
        pending = await self.provider.recover_machine(self.record)
        self.assertEqual(pending.state, RecoveryState.PENDING)
        self.assertEqual(
            self.api.evictions[0]["deleteOptions"]["preconditions"], {"uid": "src-uid", "resourceVersion": "20"}
        )
        self.assertEqual(await self.new_provider().recover_machine(self.record), pending)
        self.api.approval = {}
        self.assertEqual(await self.new_provider().recover_machine(self.record), pending)
        self.api.pods = [_worker("dst", "b")]
        self.api.pods[0]["status"]["conditions"][0]["status"] = "False"
        self.assertEqual((await self.provider.get_recovery_status("one")).state, RecoveryState.PENDING)
        self.api.pods[0]["status"]["conditions"][0]["status"] = "True"
        result = await self.new_provider().get_recovery_status("one")
        self.assertEqual(result.state, RecoveryState.REPLACED)
        self.assertEqual(result.result_machine.machine_id, "dst-uid")
        self.assertEqual(result.result_capacity, self.required)
        self.assertEqual(await self.provider.recover_machine(self.record), result)
        self.assertEqual(len(self.api.evictions), 1)

    async def test_auto_replaces_pod_even_on_same_host(self):
        await self.provider.recover_machine(self.record)
        self.api.pods = [_worker("dst", "a")]
        self.assertEqual((await self.provider.get_recovery_status("one")).state, RecoveryState.REPLACED)

        self.assertEqual(self.api.node_calls, [])

    def approve_replacement(self):
        self.api.approval.update(strategy="replace", source_node={"name": "a", "uid": "a-uid"})

    async def test_replace_quarantines_before_eviction_and_requires_new_node(self):
        self.approve_replacement()
        other = {"key": "other", "value": "existing", "effect": "NoSchedule"}
        self.api.node["spec"]["taints"] = [other]
        pending = await self.provider.recover_machine(self.record)
        self.assertEqual(self.api.node_calls, ["GET", "PATCH", "GET"])
        self.assertEqual(self.api.node["spec"]["taints"], [other, kuberay._QUARANTINE])
        self.assertEqual(len(self.api.evictions), 1)
        self.assertEqual(await self.new_provider().recover_machine(self.record), pending)
        self.assertEqual(self.api.node_calls.count("PATCH"), 1)
        self.api.pods = [_worker("dst", "b")]
        self.assertEqual((await self.new_provider().get_recovery_status("one")).state, RecoveryState.REPLACED)

    async def test_replace_rejects_same_node_even_with_a_new_pod_uid(self):
        self.approve_replacement()
        await self.provider.recover_machine(self.record)
        self.api.pods = [_worker("dst", "a")]
        result = await self.provider.get_recovery_status("one")
        self.assertEqual(result.state, RecoveryState.FAILED)
        self.assertEqual(result.reason, "unverified_node_replacement")

    async def test_replace_checks_grant_before_tainting(self):
        self.approve_replacement()
        self.api.approval["source_node"]["uid"] = "old"
        with self.assertRaises(ScopeDenied):
            await self.provider.recover_machine(self.record)
        self.assertEqual(self.api.node_calls, ["GET"])
        self.assertFalse(self.api.evictions)

    async def test_replace_rechecks_existing_taint_after_pdb_denial(self):
        self.approve_replacement()
        self.api.error = ApiException(status=429)
        await self.provider.recover_machine(self.record)
        self.api.error = None
        await self.new_provider().recover_machine(self.record)
        self.assertEqual(self.api.node_calls.count("PATCH"), 1)
        self.assertEqual(len(self.api.evictions), 2)

    async def test_replace_cannot_evict_if_patch_denied(self):
        self.approve_replacement()
        self.api.node_error = ApiException(status=403)
        with self.assertRaises(ScopeDenied):
            await self.provider.recover_machine(self.record)
        self.assertFalse(self.api.evictions)
        self.api.node_error = None
        await self.new_provider().recover_machine(self.record)
        self.assertEqual(len(self.api.evictions), 1)

    async def test_replace_checks_node_after_patch(self):
        self.approve_replacement()
        call = self.api.call_api

        async def drop_taint(path, method, **kwargs):
            result = await call(path, method, **kwargs)
            if method == "PATCH":
                self.api.node["spec"]["taints"] = []
            return result

        self.api.call_api = drop_taint
        with self.assertRaises(StaleMachine):
            await self.provider.recover_machine(self.record)
        self.assertFalse(self.api.evictions)

    async def test_insufficient_capacity_never_returned(self):
        await self.provider.recover_machine(self.record)
        self.api.pods = [_worker("dst", "b")]
        self.api.pods[0]["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] = "4"
        result = await self.provider.get_recovery_status("one")
        self.assertEqual(result.state, RecoveryState.FAILED)
        self.assertIsNone(result.result_capacity)

    async def test_missing_or_expired_approval_never_mutates(self):
        for changes in (
            {"expires_at": 0},
            {"pod_uid": "wrong"},
            {"owner": ["different"]},
            {"machine": {}},
            {"operation_id": ""},
            {"authorization_ref": ""},
            {"requirements": {"profile": "gpu", "device_count": 0}},
            {"strategy": "unexpected"},
            {"cluster_uid": "recreated"},
            {"group": "other"},
        ):
            original = self.api.approval
            self.api.approval = {**original, **changes}
            with self.assertRaises(ScopeDenied):
                await self.provider.recover_machine(self.record)
            self.api.approval = original
        self.assertFalse(self.api.evictions)
        self.assertIsNone(await self.provider.get_recovery_status("one"))

    async def test_autoscaler_is_not_supported(self):
        self.api.cluster["spec"]["enableInTreeAutoscaling"] = True
        with self.assertRaises(ScopeDenied):
            await self.provider.recover_machine(self.record)
        self.assertFalse(self.api.evictions)

    async def test_pdb_denial_does_not_force_delete(self):
        self.api.error = ApiException(status=429)
        result = await self.provider.recover_machine(self.record)
        self.assertEqual(result.state, RecoveryState.PENDING)
        self.assertEqual(result.reason, "reconcile_before_retry")
        self.api.error = None
        self.assertEqual((await self.new_provider().recover_machine(self.record)).reason, "awaiting_replacement")

    async def test_lost_write_reply_uses_original_operation(self):
        self.api.error = asyncio.TimeoutError()
        with self.assertRaises(UnknownOutcome) as caught:
            await self.provider.recover_machine(self.record)
        self.assertEqual(caught.exception.operation_id, "one")
        self.api.approval = {}
        replay = await self.new_provider().recover_machine(self.record)
        self.assertEqual(replay.id, "one")
        self.assertEqual(replay.state, RecoveryState.PENDING)
        self.api.pods = [_worker("dst", "b")]
        self.assertEqual((await self.new_provider().get_recovery_status("one")).state, RecoveryState.REPLACED)
        self.assertEqual(len(self.api.evictions), 1)

    async def test_restarted_raylet_needs_confirmed_binding(self):
        self.api.pods[0]["status"]["containerStatuses"] = [{"name": "ray-worker", "restartCount": 1}]
        with self.assertRaises(StaleMachine):
            await self.provider.recover_machine(self.record)
        self.assertFalse(self.api.evictions)

    async def test_invalid_annotation_reports_gap(self):
        self.api.pods[0]["metadata"]["annotations"]["infra.verl.ai/event"] = "bad-json"
        async with self.provider.subscribe_node_events([self.record]) as events:
            with self.assertRaises(NodeEventGap):
                await anext(events)

    async def test_parallel_change_cannot_supply_a_replacement(self):
        await self.provider.recover_machine(self.record)
        self.api.pods = [_worker("new", "a"), _worker("other", "b")]
        self.assertEqual((await self.provider.get_recovery_status("one")).state, RecoveryState.FAILED)

    async def test_same_operation_cannot_evict_new_pod_after_pdb_retry(self):
        self.api.error = ApiException(status=429)
        await self.provider.recover_machine(self.record)
        self.api.pods = [_worker("replacement", "b")]
        self.api.error = None
        await self.provider.recover_machine(self.record)
        self.assertEqual(len(self.api.evictions), 1)

    async def test_in_place_repair_declined_without_eviction(self):
        self.api.approval["strategy"] = "repair"
        op = await self.provider.recover_machine(self.record)
        self.assertEqual(op.state, RecoveryState.REFUSED)
        self.assertFalse(self.api.evictions)

    def colocate(self):
        """Model a four-worker group with a separate two-GPU allocation per Pod."""
        self.api.cluster["spec"]["workerGroupSpecs"][0]["replicas"] = 4
        self.api.pods.extend(_worker(f"peer-{i}", "a") for i in range(1, 4))
        records = []
        for i, pod in enumerate(self.api.pods):
            pod["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] = "2"
            pod["status"]["podIP"] = f"192.0.2.{i + 1}"
            records.append(
                {
                    "NodeID": self.record["NodeID"] if i == 0 else f"ray-peer-{i}",
                    "NodeName": pod["metadata"]["uid"],
                    "NodeManagerAddress": pod["status"]["podIP"],
                }
            )
        self.required = MachineCapacity("gpu", 2)
        self.api.approval["requirements"] = asdict(self.required)
        return records

    async def test_query_machine_health_distinguishes_colocated_workers(self):
        records = self.colocate()
        self.api.pods[2]["status"]["conditions"][0]["status"] = "False"
        observations = [await self.provider.query_machine_health(r) for r in records]
        self.assertEqual([o.machine.machine_id for o in observations], [r["NodeName"] for r in records])
        self.assertEqual([o.node.node_name for o in observations], [r["NodeName"] for r in records])
        self.assertEqual(
            [o.state for o in observations],
            [MachineState.HEALTHY, MachineState.HEALTHY, MachineState.DEGRADED, MachineState.HEALTHY],
        )
        with self.assertRaises(StaleMachine):
            await self.provider.query_machine_health({**records[2], "NodeName": records[1]["NodeName"]})

    async def test_subscribe_node_events_isolates_each_pod(self):
        records = self.colocate()
        async with self.provider.subscribe_node_events(records) as events:
            pod = self.api.pods[2]
            pod["metadata"]["annotations"]["infra.verl.ai/event"] = json.dumps({"kind": "DRAIN", "id": "drain"})
            self.api.streams["pods"].push(pod)
            event = await asyncio.wait_for(anext(events), 2)
            self.assertEqual(event.kind, "DRAIN")
            self.assertEqual([n.node_name for n in event.nodes], [records[2]["NodeName"]])
            self.assertEqual(event.machine.machine_id, records[2]["NodeName"])
            peer = self.api.pods[1]
            peer["status"]["conditions"][0]["status"] = "False"
            self.api.streams["pods"].push(peer)
            event = await asyncio.wait_for(anext(events), 2)
            self.assertEqual(event.kind, "NOT_READY")
            self.assertEqual(event.state, MachineState.DEGRADED)
            self.assertEqual([n.node_name for n in event.nodes], [records[1]["NodeName"]])
            self.api.streams["pods"].push(pod, "DELETED")
            removed = await asyncio.wait_for(anext(events), 2)
            self.assertEqual(removed.reason, "worker_removed")
            self.assertEqual([n.node_name for n in removed.nodes], [records[2]["NodeName"]])

    async def test_recover_machine_approval_is_for_one_pod(self):
        records = self.colocate()
        with self.assertRaises(ScopeDenied):
            await self.provider.recover_machine(records[1])
        self.assertFalse(self.api.evictions)
        pending = await self.provider.recover_machine(self.record)
        self.assertEqual(pending.state, RecoveryState.PENDING)
        self.assertEqual(await self.new_provider().recover_machine(self.record), pending)
        self.assertEqual(len(self.api.evictions), 1)
        self.assertEqual(
            self.api.evictions[0]["deleteOptions"]["preconditions"], {"uid": "src-uid", "resourceVersion": "20"}
        )

    async def test_get_recovery_status_waits_for_one_compatible_ready_worker(self):
        self.colocate()
        self.assertIsNone(await self.provider.get_recovery_status("one"))
        await self.provider.recover_machine(self.record)
        self.api.pods.pop(0)
        self.assertEqual((await self.provider.get_recovery_status("one")).state, RecoveryState.PENDING)
        dst = _worker("dst", "a")
        dst["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] = "2"
        dst["status"]["conditions"][0]["status"] = "False"
        self.api.pods.append(dst)
        self.assertEqual((await self.provider.get_recovery_status("one")).state, RecoveryState.PENDING)
        dst["status"]["conditions"][0]["status"] = "True"
        result = await self.new_provider().get_recovery_status("one")
        self.assertEqual(result.state, RecoveryState.REPLACED)
        self.assertEqual(result.result_capacity, self.required)
        self.assertEqual(result.result_machine.machine_id, "dst-uid")
        self.assertEqual(await self.provider.get_recovery_status("one"), result)
        self.assertEqual(len(self.api.evictions), 1)

    async def test_all_methods_work_without_host_information(self):
        pod = self.api.pods[0]
        del pod["spec"]["nodeName"]
        pod["status"]["conditions"][0]["status"] = "False"
        health = await self.provider.query_machine_health(self.record)
        self.assertEqual(health.machine.machine_id, pod["metadata"]["uid"])
        async with self.provider.subscribe_node_events([self.record]) as events:
            self.assertEqual((await anext(events)).machine, health.machine)
        await self.provider.recover_machine(self.record)
        self.api.pods = [_worker("dst", "unused")]
        del self.api.pods[0]["spec"]["nodeName"]
        result = await self.provider.get_recovery_status("one")
        self.assertEqual(result.state, RecoveryState.REPLACED)

    async def test_profile_is_checked_on_replacement_pod(self):
        await self.provider.recover_machine(self.record)
        self.api.pods = [_worker("dst", "a")]
        del self.api.pods[0]["metadata"]["labels"]["infra.verl.ai/profile"]
        result = await self.provider.get_recovery_status("one")
        self.assertEqual(result.state, RecoveryState.FAILED)
        self.assertEqual(result.reason, "incompatible_capacity")

    async def test_unlabelled_pods_only_offer_generic_device_capacity(self):
        del self.api.pods[0]["metadata"]["labels"]["infra.verl.ai/profile"]
        with self.assertRaises(ScopeDenied):
            await self.provider.recover_machine(self.record)
        self.api.approval["requirements"] = asdict(MachineCapacity("nvidia.com/gpu", 8))
        self.assertEqual((await self.provider.recover_machine(self.record)).state, RecoveryState.PENDING)
        self.api.pods = [_worker("dst", "a")]
        del self.api.pods[0]["metadata"]["labels"]["infra.verl.ai/profile"]
        self.assertEqual((await self.provider.get_recovery_status("one")).state, RecoveryState.REPLACED)

    async def test_one_ray_id_cannot_subscribe_to_two_pods(self):
        records = self.colocate()
        records[1]["NodeID"] = records[0]["NodeID"]
        with self.assertRaises(StaleMachine):
            async with self.provider.subscribe_node_events(records):
                self.fail("duplicate Ray ID accepted")

    async def test_colocated_recovery_fails_if_another_worker_disappears(self):
        self.colocate()
        await self.provider.recover_machine(self.record)
        self.api.pods.pop(1)
        self.api.pods[0] = _worker("dst", "a")
        result = await self.provider.get_recovery_status("one")
        self.assertEqual(result.state, RecoveryState.FAILED)
        self.assertEqual(result.reason, "ambiguous_group_change")
        self.assertIsNone(result.result_capacity)

    async def test_same_notice_key_on_different_pods_is_scoped_by_uid(self):
        records = self.colocate()
        for pod in self.api.pods:
            pod["metadata"]["annotations"]["infra.verl.ai/event"] = json.dumps({"kind": "DRAIN", "id": "planned"})
        async with self.provider.subscribe_node_events(records[:2]) as events:
            notices = [await asyncio.wait_for(anext(events), 2) for _ in range(2)]
        self.assertEqual(len({event.event_id for event in notices}), 2)
        self.assertCountEqual([event.machine.machine_id for event in notices], [r["NodeName"] for r in records[:2]])
        for event in notices:
            self.assertEqual(len(event.nodes), 1)
            self.assertEqual(event.nodes[0].node_name, event.machine.machine_id)

    async def test_colocated_recovery_cannot_borrow_capacity_from_peers(self):
        self.colocate()
        self.api.approval["requirements"]["device_count"] = 8
        with self.assertRaises(ScopeDenied):
            await self.provider.recover_machine(self.record)
        self.api.approval["requirements"]["device_count"] = 2
        self.assertFalse(self.api.evictions)
        await self.provider.recover_machine(self.record)
        self.api.pods[0] = _worker("dst", "a")
        self.api.pods[0]["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] = "1"
        result = await self.provider.get_recovery_status("one")
        self.assertEqual(result.state, RecoveryState.FAILED)
        self.assertIsNone(result.result_capacity)

    async def test_colocated_recovery_does_not_succeed_while_peer_is_terminating(self):
        self.colocate()
        await self.provider.recover_machine(self.record)
        self.api.pods[0] = _worker("dst", "a")
        self.api.pods[1]["metadata"]["deletionTimestamp"] = "2026-12-28T00:00:00Z"
        result = await self.provider.get_recovery_status("one")
        self.assertEqual(result.state, RecoveryState.FAILED)
        self.assertEqual(result.reason, "ambiguous_group_change")
        self.assertIsNone(result.result_capacity)

    async def test_zero_argument_adapter_and_client_lifetime(self):
        from unittest.mock import MagicMock

        from verl.experimental.infra import kuberay

        env = {"RAY_NAMESPACE": "ns", "RAY_CLUSTER": "ray", "RAYCLUSTER_UID": "cluster", "RAY_POD_GROUP": "train"}
        managed = MagicMock()
        managed.__aenter__.return_value = self.api
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(kuberay.config, "load_incluster_config"),
            patch.object(kuberay, "ApiClient", return_value=managed),
        ):
            infra = KubeRayInfraControlPlane()
            self.assertEqual((await infra.query_machine_health(self.record)).machine, self.health.machine)
            self.assertEqual((await infra.recover_machine(self.record)).state, RecoveryState.REFUSED)
            async with infra.subscribe_node_events([self.record]) as events:
                self.api.streams["pods"].push(self.api.pods[0], "DELETED")
                self.assertEqual((await anext(events)).kind, "NOT_READY")
            self.assertEqual(managed.__aexit__.await_count, 2)
            os.environ.update(VERL_INFRA_JOURNAL="journal", VERL_INFRA_APPROVALS="approvals")
            with self.assertRaises(ValueError):
                KubeRayInfraControlPlane()
            os.environ.update(VERL_INFRA_RUN_ID="run", VERL_INFRA_SCOPE="pool", VERL_INFRA_OWNER_REF="owner")
            operation = await KubeRayInfraControlPlane().recover_machine(self.record)
            self.assertEqual(operation.id, "one")
            self.assertEqual(await KubeRayInfraControlPlane().get_recovery_status(operation.id), operation)
            self.assertEqual(managed.__aexit__.await_count, 4)

    async def test_retry_cannot_switch_intent(self):
        self.api.error = ApiException(status=429)
        await self.provider.recover_machine(self.record)
        for key in ("operation_id", "authorization_ref"):
            old = self.api.approval[key]
            self.api.approval[key] = "changed"
            with self.assertRaises(IdempotencyConflict):
                await self.new_provider().recover_machine(self.record)
            self.api.approval[key] = old
        self.assertEqual(len(self.api.evictions), 1)

    async def test_bad_deadlines_do_not_start_io(self):
        for value in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(TimeoutError):
                await self.provider.recover_machine(self.record, timeout_s=value)
            with self.assertRaises(TimeoutError):
                await self.provider.query_machine_health(self.record, timeout_s=value)
            with self.assertRaises(TimeoutError):
                await self.provider.get_recovery_status("one", timeout_s=value)
            with self.assertRaises(TimeoutError):
                async with self.provider.subscribe_node_events([self.record], timeout_s=value):
                    self.fail("expired subscription")
        self.assertFalse(self.api.evictions)
        self.assertEqual(self.api.journal["data"]["operations"], "{}")

    async def test_concurrent_replay_during_eviction_uses_journal(self):
        posting = asyncio.Event()
        release = asyncio.Event()
        call = self.api.call_api

        async def pause_post(path, method, **kwargs):
            if method == "POST":
                posting.set()
                await asyncio.wait_for(release.wait(), 2)
            return await call(path, method, **kwargs)

        self.api.call_api = pause_post
        first = asyncio.create_task(self.provider.recover_machine(self.record))
        try:
            await asyncio.wait_for(posting.wait(), 1)
            replay = await self.new_provider().recover_machine({**self.record, "Alive": False})
            self.assertEqual(replay.state, RecoveryState.PENDING)
        finally:
            release.set()
            result = await first
        self.assertEqual(replay.id, result.id)
        self.assertEqual(len(self.api.evictions), 1)

    async def test_revoked_after_admission_cannot_evict(self):
        call = self.api.call_api

        async def revoke_after_write(path, method, **kwargs):
            result = await call(path, method, **kwargs)
            if method == "PUT":
                self.api.approval = {}
            return result

        self.api.call_api = revoke_after_write
        with self.assertRaises(ScopeDenied):
            await self.provider.recover_machine(self.record)
        previous = await self.new_provider().recover_machine(self.record)
        self.assertEqual(previous.id, "one")
        self.assertEqual(previous.state, RecoveryState.PENDING)
        self.assertFalse(self.api.evictions)
