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

"""Opt-in 4 x 2 GPU test. Create an isolated RayCluster and evict exactly one worker."""

import asyncio
import json
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import pytest

from verl.experimental.infra.contracts import (
    MachineCapacity,
    MachineState,
    NodeEventType,
    RecoveryState,
    ScopeDenied,
)

pytest.importorskip("kubernetes_asyncio")
import yaml  # noqa: E402
from kubernetes_asyncio import client, config  # noqa: E402
from kubernetes_asyncio.client.exceptions import ApiException  # noqa: E402

from verl.experimental.infra.kuberay import KubeRayInfraControlPlane, WorkerGroup  # noqa: E402

# Query live Ray membership independently of the adapter's Kubernetes inventory.
_RAY_MEMBERS = """
import json, ray, time
ray.init(address="auto", logging_level="ERROR")
for _ in range(30):
    workers = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU")]
    if len(workers) == 4 and all(n["Resources"]["GPU"] == 2 for n in workers):
        break
    time.sleep(1)
else:
    raise RuntimeError("Expected four live Ray workers with two GPUs each")
print(json.dumps([{k: n[k] for k in ("NodeID","NodeName","NodeManagerAddress")} for n in workers]))
"""


async def _members(ns, head):
    cmd = [
        "kubectl",
        "--kubeconfig",
        os.environ["KUBECONFIG"],
        "-n",
        ns,
        "exec",
        head,
        "-c",
        "ray-head",
        "--",
        "python",
        "-c",
        _RAY_MEMBERS,
    ]
    output = await asyncio.to_thread(subprocess.check_output, cmd, text=True, timeout=45)
    records = json.loads(output)
    assert len({r["NodeID"] for r in records}) == len({r["NodeName"] for r in records}) == 4
    return {r["NodeName"]: r for r in records}


async def _ready(core, ns, cluster_uid):
    while True:
        pods = (await core.list_namespaced_pod(ns, label_selector="ray.io/cluster=infra-test")).items
        if len(pods) == 5 and all(
            not p.metadata.deletion_timestamp
            and any(c.type == "Ready" and c.status == "True" for c in p.status.conditions or [])
            for p in pods
        ):
            break
        await asyncio.sleep(2)
    assert all(
        any(
            ref.controller and ref.uid == cluster_uid and ref.kind == "RayCluster"
            for ref in p.metadata.owner_references
        )
        for p in pods
    )
    (head,) = [p for p in pods if p.metadata.labels["ray.io/node-type"] == "head"]
    workers = {p.metadata.uid: p for p in pods if p.metadata.labels["ray.io/node-type"] == "worker"}
    return head, workers


async def _exercise(api, ns, uid):
    core = client.CoreV1Api(api)
    head, workers = await _ready(core, ns, uid)
    before = await _members(ns, head.metadata.name)
    assert before.keys() == workers.keys()
    target = sorted(workers)[1]
    pod = workers[target]
    label = os.getenv("VERL_KUBERAY_PROFILE_LABEL", "infra.verl.ai/profile")
    group = WorkerGroup(ns, "infra-test", uid, "train", ns, "train", "test-owner", profile_label=label)
    profile = pod.metadata.labels.get(label, group.device_resource)
    owner = [ns, "train", "test-owner"]
    for name, data in (
        ("journal", {"owner": json.dumps([*owner, uid, "train"]), "operations": "{}"}),
        ("approvals", {"approval": "{}"}),
    ):
        await core.create_namespaced_config_map(ns, {"metadata": {"name": name}, "data": data})

    def provider():
        return KubeRayInfraControlPlane(api, group, journal="journal", approvals="approvals")

    infra = provider()
    observations = {k: await infra.query_machine_health(r) for k, r in before.items()}
    assert all(h.state == MachineState.HEALTHY for h in observations.values())
    health = observations[target]
    assert health.machine and all(h.machine.machine_id == k for k, h in observations.items())
    print("query_machine_health: 4 healthy workers with distinct Pod UIDs", flush=True)

    # Simulate a platform maintenance notice on an idle Pod. No direct Pod deletion.
    async with infra.subscribe_node_events(list(before.values())) as events:
        notice = json.dumps({"kind": "DRAIN", "id": "planned-test", "reason": "maintenance"})
        await core.patch_namespaced_pod(
            pod.metadata.name, ns, {"metadata": {"uid": target, "annotations": {"infra.verl.ai/event": notice}}}
        )
        event = await asyncio.wait_for(anext(events), 30)
        assert event.kind == NodeEventType.DRAIN and event.nodes == (health.node,)
        assert event.machine == health.machine and event.reason == "maintenance"
    print("subscribe_node_events: DRAIN for exactly one worker", flush=True)

    with pytest.raises(ScopeDenied):
        await infra.recover_machine(before[target])
    assert await infra.get_recovery_status("restore") is None
    # This fixture acts as the independent approver only for this fresh test namespace.
    approval = {
        "cluster_uid": uid,
        "group": "train",
        "operation_id": "restore",
        "owner": owner,
        "pod_uid": target,
        "machine": asdict(health.machine),
        "node": asdict(health.node),
        "strategy": "auto",
        "requirements": {"profile": profile, "device_count": 2},
        "authorization_ref": "permit",
        "expires_at": time.time() + 90,
    }
    await core.patch_namespaced_config_map("approvals", ns, {"data": {"approval": json.dumps(approval)}})
    start = time.monotonic()
    pending = await infra.recover_machine(before[target])
    assert pending.state == RecoveryState.PENDING and pending.reason == "awaiting_replacement"
    assert await provider().recover_machine(before[target]) == pending
    print("recover_machine: unapproved request denied, approved eviction pending, replay stable", flush=True)

    # The recovery gate depends only on the public status API, even after recreating the adapter.
    restarted = provider()
    while True:
        result = await restarted.get_recovery_status(pending.id)
        assert result is not None
        if result.state != RecoveryState.PENDING:
            break
        await asyncio.sleep(result.retry_after_s)
    assert result.state == RecoveryState.REPLACED
    assert result.result_machine != health.machine and result.result_capacity == MachineCapacity(profile, 2)
    assert await provider().get_recovery_status(pending.id) == result
    print(f"get_recovery_status: replaced, 2 GPUs, {time.monotonic() - start:.1f}s after request", flush=True)

    # Verify the adapter's result against the independent Kubernetes and Ray observations.
    new_head, current = await _ready(core, ns, uid)
    assert new_head.metadata.uid == head.metadata.uid and workers.keys() - current.keys() == {target}
    (new_uid,) = current.keys() - workers.keys()
    assert result.result_machine.machine_id == new_uid
    after = await _members(ns, new_head.metadata.name)
    assert after.keys() == current.keys()
    assert all(before[k] == after[k] for k in before if k != target)
    assert after[new_uid]["NodeID"] not in {r["NodeID"] for r in before.values()}
    assert (await restarted.query_machine_health(before[target])).state == MachineState.UNKNOWN
    current_health = await restarted.query_machine_health(after[new_uid])
    assert current_health.state == MachineState.HEALTHY and current_health.machine == result.result_machine
    print("Verified unchanged head and 3 peers, one new Ray node, 8 GPUs", flush=True)


async def _wait_deleted(core, ns):
    while True:
        try:
            await core.read_namespace(ns)
        except ApiException as exc:
            if exc.status != 404:
                raise
            return
        await asyncio.sleep(2)


async def _run(manifest):
    spec = yaml.safe_load(Path(manifest).read_text())["spec"]
    (group,) = spec["workerGroupSpecs"]
    assert group["groupName"] == "train" and group["replicas"] == 4
    assert group["rayStartParams"]["node-name"] == "$POD_UID"
    assert not spec.get("enableInTreeAutoscaling")
    assert group["template"]["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] in (2, "2")
    for entry in (spec["headGroupSpec"], group):
        assert all("hostPath" not in v for v in entry["template"]["spec"].get("volumes", []))
    await config.load_kube_config(config_file=os.environ["KUBECONFIG"])
    async with client.ApiClient() as api:
        core = client.CoreV1Api(api)
        namespace = await core.create_namespace({"metadata": {"generateName": "verl-infra-e2e-"}})
        ns = namespace.metadata.name
        try:
            cluster = await client.CustomObjectsApi(api).create_namespaced_custom_object(
                "ray.io",
                "v1",
                ns,
                "rayclusters",
                {
                    "apiVersion": "ray.io/v1",
                    "kind": "RayCluster",
                    "metadata": {"name": "infra-test", "namespace": ns},
                    "spec": spec,
                },
            )
            await asyncio.wait_for(_exercise(api, ns, cluster["metadata"]["uid"]), timeout=600)
        finally:
            await core.delete_namespace(ns, body={"preconditions": {"uid": namespace.metadata.uid}})
            await asyncio.wait_for(_wait_deleted(core, ns), timeout=180)
            print("Verified test namespace deleted", flush=True)


@pytest.mark.skipif(not os.getenv("VERL_KUBERAY_TEST_MANIFEST"), reason="requires an opt-in disposable KubeRay cluster")
def test_kuberay_four_interface_recovery():
    asyncio.run(_run(os.environ["VERL_KUBERAY_TEST_MANIFEST"]))
