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

"""Opt-in KubeRay adapter for one dedicated, fixed-size RayCluster worker group."""

import asyncio
import json
import math
import os
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from urllib.parse import quote

from aiohttp import ClientError
from kubernetes_asyncio import config
from kubernetes_asyncio.client import ApiClient, Configuration
from kubernetes_asyncio.client.exceptions import ApiException

from .contracts import (
    API_VERSION,
    IdempotencyConflict,
    InfrastructureError,
    MachineCapacity,
    MachineHealth,
    MachineIdentity,
    MachineState,
    NodeEvent,
    NodeEventGap,
    NodeEventType,
    OperationContext,
    RayNodeInfo,
    RecoveryOperation,
    RecoveryRequest,
    RecoveryState,
    RecoveryStrategy,
    ScopeDenied,
    StaleMachine,
    UnknownOutcome,
    _check_deadline,
    _deadline,
    _refused,
)

_PREFIX = "infra.verl.ai/"
_QUARANTINE = {"key": _PREFIX + "quarantined", "value": "true", "effect": "NoSchedule"}


@dataclass(frozen=True)
class WorkerGroup:
    """Trusted deployment configuration. The RayCluster UID pins its lifetime."""

    namespace: str
    cluster: str
    cluster_uid: str
    group: str
    run_id: str
    scope: str
    owner_token_ref: str
    device_resource: str = "nvidia.com/gpu"
    profile_label: str = "infra.verl.ai/profile"


def _condition(obj, name):
    return next((c for c in obj.get("status", {}).get("conditions", []) if c["type"] == name), {})


def _machine(pod):
    """Each worker Pod is one logical Ray node. Track restarts of its Ray container only."""
    name = pod["spec"]["containers"][0]["name"]
    statuses = pod.get("status", {}).get("containerStatuses", [])
    restarts = next((c["restartCount"] for c in statuses if c["name"] == name), 0)
    return MachineIdentity(pod["metadata"]["uid"], str(restarts))


def _health(pod):
    if pod["status"].get("phase") in ("Failed", "Succeeded"):
        return MachineState.UNAVAILABLE, "worker_terminated"
    if pod["metadata"].get("deletionTimestamp") or _condition(pod, "DisruptionTarget").get("status") == "True":
        return MachineState.DEGRADED, "worker_draining"
    if pod["status"].get("phase") != "Running" or _condition(pod, "Ready").get("status") != "True":
        return MachineState.DEGRADED, "worker_not_ready"
    return MachineState.HEALTHY, "worker_ready"


def _notices(pod, deleted):
    """Yield signals for this worker Pod only."""
    meta = pod["metadata"]
    disruption = _condition(pod, "DisruptionTarget")
    targeted = disruption.get("status") == "True"
    terminal = deleted or pod["status"].get("phase") in ("Failed", "Succeeded")
    if terminal:
        preempted = targeted and disruption.get("reason") == "PreemptionByScheduler"
        kind = NodeEventType.PREEMPTED if preempted else NodeEventType.NOT_READY
        yield kind, "worker_removed", None, "removed"
        return
    raw = meta.get("annotations", {}).get(_PREFIX + "event")
    if raw:
        try:
            data = json.loads(raw)
            event_id, kind = data["id"], data["kind"]
            reason, deadline = data.get("reason", "platform"), data.get("deadline_unix_s")
            if not all(isinstance(v, str) and v.strip() for v in (event_id, kind, reason)):
                raise ValueError("invalid event fields")
            if any(c.isspace() for c in kind) or (
                deadline is not None and (type(deadline) not in (int, float) or not math.isfinite(deadline))
            ):
                raise ValueError("invalid event kind or deadline")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise NodeEventGap("invalid infrastructure event annotation") from exc
        yield kind, reason, deadline, event_id
    if targeted or meta.get("deletionTimestamp"):
        timestamp = meta.get("deletionTimestamp")
        deadline = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp() if timestamp else None
        yield (
            NodeEventType.DRAIN,
            disruption.get("reason", "terminating"),
            deadline,
            str(timestamp or disruption.get("lastTransitionTime")),
        )
    ready = _condition(pod, "Ready")
    if ready.get("status") != "True" or pod["status"].get("phase") != "Running":
        yield NodeEventType.NOT_READY, ready.get("reason", "not_ready"), None, str(ready.get("lastTransitionTime"))


def _env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"missing deployment setting {name}")
    return value


class KubeRayInfraControlPlane:
    """Pod provider for one worker group. Use remote() to share it across Ray processes."""

    api_version = API_VERSION

    @staticmethod
    def remote(*, host_node_id: str):
        """Start a job-owned actor on the trusted Ray node with the adapter's service account."""
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        if not ray.is_initialized() or not host_node_id:
            raise ValueError("connect to Ray and supply the adapter host node ID")
        placement = NodeAffinitySchedulingStrategy(node_id=host_node_id, soft=False)
        return ray.remote(num_cpus=0, scheduling_strategy=placement, max_task_retries=0)(_KubeRayActor).remote()

    def __init__(
        self,
        client: ApiClient | None = None,
        group: WorkerGroup | None = None,
        *,
        journal: str | None = None,
        approvals: str | None = None,
    ):
        if group is None:
            if journal is None and approvals is None:
                journal = os.getenv("VERL_INFRA_JOURNAL")
                approvals = os.getenv("VERL_INFRA_APPROVALS")
            uid = _env("RAYCLUSTER_UID")
            name = _env("RAY_POD_GROUP")
            group = WorkerGroup(
                namespace=_env("RAY_NAMESPACE"),
                cluster=_env("RAY_CLUSTER"),
                cluster_uid=uid,
                group=name,
                run_id=_env("VERL_INFRA_RUN_ID") if journal else uid,
                scope=os.getenv("VERL_INFRA_SCOPE", name),
                owner_token_ref=_env("VERL_INFRA_OWNER_REF") if journal else uid,
            )
        if bool(journal) != bool(approvals) or (journal and journal == approvals):
            raise ValueError("use separate journal and approval ConfigMaps or leave both unset")
        if not all(
            (
                group.namespace,
                group.cluster,
                group.cluster_uid,
                group.group,
                group.run_id,
                group.scope,
                group.owner_token_ref,
            )
        ):
            raise ValueError("incomplete worker group configuration")
        self._client = client
        self._group = group
        self._journal = journal
        self._approvals = approvals

    @asynccontextmanager
    async def _session(self):
        if self._client is not None:
            yield _KubeRaySession(self._client, self._group, self._journal, self._approvals)
            return
        configuration = Configuration()
        config.load_incluster_config(client_configuration=configuration)
        async with ApiClient(configuration) as client:
            yield _KubeRaySession(client, self._group, self._journal, self._approvals)

    def _context(self, key: str, timeout_s: float) -> OperationContext:
        g = self._group
        return OperationContext(g.run_id, g.scope, key, g.owner_token_ref, _deadline(timeout_s, time.time()))

    async def query_machine_health(
        self, ray_node_record: Mapping[str, object], *, timeout_s: float = 10
    ) -> MachineHealth:
        """Read the Pod matching this Ray record inside the trusted group."""
        ctx = self._context("query", timeout_s)
        async with self._session() as session:
            return await session.query_machine_health(ctx, ray_node_record)

    @asynccontextmanager
    async def subscribe_node_events(
        self, ray_node_records: Sequence[Mapping[str, object]], *, timeout_s: float = 300
    ) -> AsyncIterator[AsyncIterator[NodeEvent]]:
        """Keep the client open until the subscription exits, including cancellation."""
        ctx = self._context("watch", timeout_s)
        async with self._session() as session:
            async with session.subscribe_node_events(ctx, ray_node_records) as events:
                del ray_node_records
                yield events

    async def recover_machine(
        self, ray_node_record: Mapping[str, object], *, timeout_s: float = 60
    ) -> RecoveryOperation:
        """Use the durable operation or an independently issued grant for this Ray worker."""
        ctx = self._context("admission", timeout_s)
        node = RayNodeInfo.from_ray_node(ray_node_record)
        if not self._journal:
            return _refused(node, "read_only")
        async with self._session() as session:
            return await session.recover(ctx, node)

    async def get_recovery_status(self, operation_id: str, *, timeout_s: float = 30) -> RecoveryOperation | None:
        """Reconcile the original operation without issuing an eviction."""
        ctx = self._context(operation_id, timeout_s)
        if not self._journal:
            return None
        async with self._session() as session:
            return await session.get_recovery_status(ctx, operation_id)


def _get_node(node_id: str, timeout: int):
    from ray.util.state import get_node

    return get_node(id=node_id, timeout=timeout)


def _record(node: RayNodeInfo | Mapping[str, object]) -> Mapping[str, object]:
    if isinstance(node, RayNodeInfo):
        return {"NodeID": node.ray_node_id, "NodeManagerAddress": node.node_ip, "NodeName": node.node_name}
    return node


class _KubeRayActor:
    """Keep Kubernetes credentials, HTTP sessions and watch iterators on the actor host."""

    def __init__(self):
        self.provider = KubeRayInfraControlPlane()

    async def query_machine_health(self, node: str | Mapping[str, object], *, timeout_s: float = 10) -> MachineHealth:
        """Resolve an ID once. A supplied Ray record also works without the Dashboard."""
        if isinstance(node, str):
            if not node.strip():
                raise ValueError("missing Ray node ID")
            deadline = _deadline(timeout_s, time.monotonic())
            state = await asyncio.wait_for(asyncio.to_thread(_get_node, node, math.ceil(timeout_s)), timeout_s)
            if state is None or state.node_id != node:
                raise StaleMachine("Ray cannot verify the requested node ID")
            node = {"NodeID": state.node_id, "NodeManagerAddress": state.node_ip, "NodeName": state.node_name}
            timeout_s = deadline - time.monotonic()
        return await self.provider.query_machine_health(node, timeout_s=timeout_s)

    async def subscribe_node_events(
        self, nodes: Sequence[RayNodeInfo | Mapping[str, object]], *, timeout_s: float = 300
    ) -> AsyncIterator[NodeEvent]:
        """Stream events through Ray, closing the Kubernetes watch on cancellation."""
        async with self.provider.subscribe_node_events([_record(n) for n in nodes], timeout_s=timeout_s) as events:
            async for event in events:
                yield event

    async def recover_machine(
        self, node: RayNodeInfo | Mapping[str, object], *, timeout_s: float = 60
    ) -> RecoveryOperation:
        """Replay the observed identity even if Ray no longer retains the source node."""
        return await self.provider.recover_machine(_record(node), timeout_s=timeout_s)

    async def get_recovery_status(self, operation_id: str, *, timeout_s: float = 30) -> RecoveryOperation | None:
        return await self.provider.get_recovery_status(operation_id, timeout_s=timeout_s)


class _KubeRaySession:
    """Kubernetes calls for a single request or watch."""

    def __init__(self, client, group, journal, approvals):
        self.client = client
        self.group = group
        self.journal = journal
        self.approvals = approvals
        self.ns = "/api/v1/namespaces/" + quote(group.namespace, safe="")
        self.pods = self.ns + "/pods"
        self.selector = {
            "labelSelector": f"ray.io/cluster={group.cluster},ray.io/group={group.group},ray.io/node-type=worker"
        }

    def _remaining(self, ctx):
        now = time.time()
        _check_deadline(ctx, now)
        g = self.group
        if (ctx.run_id, ctx.scope, ctx.owner_token_ref) != (g.run_id, g.scope, g.owner_token_ref):
            raise ScopeDenied("request outside configured worker group")
        return ctx.deadline_unix_s - now

    async def _call(self, ctx, path, *, params=None, method="GET", body=None, watch=False):
        timeout = min(self._remaining(ctx), 40 if watch else 10)
        try:
            return await self.client.call_api(
                path,
                method,
                query_params=list((params or {}).items()),
                body=body,
                header_params={
                    "Accept": "application/json",
                    "Content-Type": "application/json-patch+json" if method == "PATCH" else "application/json",
                },
                auth_settings=["BearerToken"],
                response_types_map={200: "object", 201: "object", 202: "object"},
                _return_http_data_only=True,
                _preload_content=not watch,
                _request_timeout=timeout,
            )
        except ApiException as exc:
            if exc.status in (401, 403):
                raise ScopeDenied("Kubernetes denied the request") from exc
            if exc.status == 404 and method == "GET":
                raise StaleMachine("Kubernetes object missing") from exc
            if exc.status == 409 and method == "PUT":
                raise IdempotencyConflict("journal changed, reconcile the original operation") from exc
            if method == "POST" and exc.status in (404, 409, 429):
                return {"retry": exc.status}
            if method == "GET":
                raise InfrastructureError(f"Kubernetes read failed ({exc.status})") from exc
            raise UnknownOutcome("reconcile the original operation ID") from exc
        except (ClientError, asyncio.TimeoutError) as exc:
            if method == "GET":
                raise InfrastructureError("Kubernetes transport failure") from exc
            raise UnknownOutcome("lost Kubernetes write response") from exc

    def _owned(self, pod):
        g = self.group
        meta = pod["metadata"]
        labels = meta.get("labels", {})
        return (
            meta["namespace"] == g.namespace
            and labels.get("ray.io/cluster") == g.cluster
            and labels.get("ray.io/group") == g.group
            and labels.get("ray.io/node-type") == "worker"
            and any(
                ref.get("controller")
                and ref["kind"] == "RayCluster"
                and ref["uid"] == g.cluster_uid
                and ref["name"] == g.cluster
                for ref in meta.get("ownerReferences", [])
            )
        )

    async def _inventory(self, ctx):
        data = await self._call(ctx, self.pods, params=self.selector)
        if data["metadata"].get("continue") or any(not self._owned(p) for p in data["items"]):
            raise StaleMachine("incomplete or foreign worker inventory")
        return {p["metadata"]["uid"]: p for p in data["items"]}, data["metadata"]["resourceVersion"]

    def _resolve(self, node, pods):
        matches = []
        for uid, pod in pods.items():
            ray_id = pod["metadata"].get("annotations", {}).get(_PREFIX + "ray-node-id")
            if ray_id == node.ray_node_id or uid == node.node_name:
                if (ray_id and ray_id != node.ray_node_id) or node.node_ip != pod["status"].get("podIP"):
                    raise StaleMachine("Ray identity disagrees with Pod inventory")
                if node.node_name and node.node_name not in (uid, node.node_ip, pod["metadata"]["name"]):
                    raise StaleMachine("Ray node name disagrees with Pod inventory")
                if not ray_id and _machine(pod).incarnation != "0":
                    raise StaleMachine("restarted Pod requires a fresh Ray node ID binding")
                matches.append(pod)
        if len(matches) > 1:
            raise StaleMachine("ambiguous Ray worker binding")
        return matches[0] if matches else None

    async def query_machine_health(
        self, context: OperationContext, ray_node_record: Mapping[str, object]
    ) -> MachineHealth:
        """Verify the Pod binding and observe the worker Pod."""
        node = RayNodeInfo.from_ray_node(ray_node_record)
        pods, _ = await self._inventory(context)
        pod = self._resolve(node, pods)
        if pod is None:
            now = time.time()
            return MachineHealth(node, MachineState.UNKNOWN, now, now, "unmapped_ray_node")
        state, reason = _health(pod)
        now = time.time()
        return MachineHealth(node, state, now, now + 10, reason, _machine(pod))

    async def _watch(self, ctx, version):
        # Resume ordinary server-side timeouts at the last version. Never hide a gap.
        while True:
            query = dict(
                self.selector, watch="true", resourceVersion=version, timeoutSeconds=30, allowWatchBookmarks="true"
            )
            response = await self._call(ctx, self.pods, params=query, watch=True)
            async with response:
                if response.status != 200:
                    raise NodeEventGap(f"watch rejected ({response.status})")
                async for line in response.content:
                    change = json.loads(line)
                    if change["type"] == "ERROR":
                        raise NodeEventGap("Kubernetes watch expired or failed")
                    obj = change["object"]
                    version = obj["metadata"]["resourceVersion"]
                    if change["type"] != "BOOKMARK":
                        yield change["type"], obj
            await asyncio.sleep(0.1)

    @asynccontextmanager
    async def subscribe_node_events(
        self, context: OperationContext, ray_node_records: Sequence[Mapping[str, object]]
    ) -> AsyncIterator[AsyncIterator[NodeEvent]]:
        """Observe one Ray node per worker Pod, resuming from the Pod list version."""
        if not ray_node_records:
            raise ValueError("at least one Ray node record is required")
        pods, pod_version = await self._inventory(context)
        targets: dict[str, RayNodeInfo] = {}
        for record in ray_node_records:
            node = RayNodeInfo.from_ray_node(record)
            pod = self._resolve(node, pods)
            if pod is None:
                raise StaleMachine("unmapped worker")
            uid = pod["metadata"]["uid"]
            if targets.setdefault(uid, node) != node:
                raise StaleMachine("conflicting Ray identities for one Pod")
        if len({node.ray_node_id for node in targets.values()}) != len(targets):
            raise StaleMachine("one Ray node ID cannot identify multiple Pods")
        del ray_node_records, record
        watch = self._watch(context, pod_version)

        async def read():
            active = {}
            pending = list(targets)
            deleted = False
            while True:
                while pending:
                    uid = pending.pop()
                    pod = pods[uid]
                    state = MachineState.UNAVAILABLE if deleted else _health(pod)[0]
                    current = set()
                    for kind, reason, deadline, key in _notices(pod, deleted):
                        event_id = f"{uid}/{kind}/{key}"
                        if event_id not in active.get(uid, ()) and event_id not in current:
                            self._remaining(context)
                            yield NodeEvent(
                                event_id, kind, _machine(pod), (targets[uid],), time.time(), state, reason, deadline
                            )
                        current.add(event_id)
                    if deleted:
                        raise StaleMachine("worker removed, refresh membership")
                    active[uid] = current
                timeout = self._remaining(context)
                try:
                    action, obj = await asyncio.wait_for(anext(watch), timeout)
                except (ClientError, InfrastructureError, ValueError, KeyError, TypeError) as exc:
                    raise NodeEventGap("watch interrupted, reconcile before resubscribing") from exc
                uid = obj["metadata"]["uid"]
                if uid not in targets:
                    continue
                if not self._owned(obj):
                    raise StaleMachine("worker ownership changed")
                deleted = action == "DELETED"
                if not deleted and (
                    self._resolve(targets[uid], {uid: obj}) is None or _machine(obj) != _machine(pods[uid])
                ):
                    raise StaleMachine("worker binding changed")
                pods[uid] = obj
                pending.append(uid)

        stream = read()
        try:
            yield stream
        finally:
            await stream.aclose()
            await watch.aclose()

    def _config(self, name):
        return self.ns + "/configmaps/" + quote(name, safe="")

    def _intent(self, req):
        # The deadline may be refreshed on retry. Authorization references are opaque.
        return {
            "cluster_uid": self.group.cluster_uid,
            "group": self.group.group,
            "operation_id": req.context.operation_id,
            "node": asdict(req.node),
            "strategy": req.strategy.value,
            "requirements": asdict(req.requirements),
            "authorization_ref": req.authorization_ref,
        }

    async def _load(self, ctx):
        cm = await self._call(ctx, self._config(self.journal))
        data = cm["data"]
        expected = [ctx.run_id, ctx.scope, ctx.owner_token_ref, self.group.cluster_uid, self.group.group]
        if json.loads(data["owner"]) != expected:
            raise ScopeDenied("journal belongs to a different deployment")
        return cm, json.loads(data["operations"])

    async def _save(self, ctx, cm, operations):
        # PUT checks resourceVersion, serializing admissions across concurrent callers.
        cm["data"]["operations"] = json.dumps(operations, separators=(",", ":"))
        return await self._call(ctx, self._config(self.journal), method="PUT", body=cm)

    async def _approval(self, ctx):
        cm = await self._call(ctx, self._config(self.approvals))
        try:
            approval = json.loads(cm.get("data", {}).get("approval", "{}"))
            expiry = approval.pop("expires_at", 0)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ScopeDenied("malformed recovery approval") from exc
        if (
            not isinstance(approval, dict)
            or type(expiry) not in (float, int)
            or not math.isfinite(expiry)
            or time.time() >= expiry
        ):
            raise ScopeDenied("missing or expired recovery approval")
        return approval

    async def _authorize(self, req, source):
        approval = await self._approval(req.context)
        expected = {
            **self._intent(req),
            **source,
            "owner": [req.context.run_id, req.context.scope, req.context.owner_token_ref],
        }
        if approval != expected:
            raise ScopeDenied("need independent approval for this exact worker and intent")

    async def _source_node(self, ctx, name):
        """Read only the Kubernetes Node hosting the approved worker."""
        if not name:
            raise StaleMachine("replacement requires a scheduled worker")
        node = await self._call(ctx, "/api/v1/nodes/" + quote(name, safe=""))
        meta = node["metadata"]
        if meta["name"] != name or not meta.get("uid") or meta.get("deletionTimestamp"):
            raise StaleMachine("invalid source Node identity")
        return node

    async def _quarantine(self, ctx, node):
        """Preserve other taints and never overwrite a concurrent Node change."""
        meta = node["metadata"]
        taints = node["spec"].get("taints") or []
        if _QUARANTINE not in taints:
            if any(t["key"] == _QUARANTINE["key"] and t["effect"] == _QUARANTINE["effect"] for t in taints):
                raise ScopeDenied("conflicting quarantine taint")
            patch = [
                {"op": "test", "path": "/metadata/uid", "value": meta["uid"]},
                {"op": "test", "path": "/metadata/resourceVersion", "value": meta["resourceVersion"]},
                {"op": "add", "path": "/spec/taints", "value": [*taints, _QUARANTINE]},
            ]
            await self._call(ctx, "/api/v1/nodes/" + quote(meta["name"], safe=""), method="PATCH", body=patch)
        current = await self._source_node(ctx, meta["name"])
        if current["metadata"]["uid"] != meta["uid"] or _QUARANTINE not in (current["spec"].get("taints") or []):
            raise StaleMachine("source Node quarantine could not be verified")

    async def _replicas(self, ctx):
        g = self.group
        cluster = await self._call(ctx, f"/apis/ray.io/v1/namespaces/{g.namespace}/rayclusters/{g.cluster}")
        spec = cluster["spec"]
        group = next((w for w in spec["workerGroupSpecs"] if w["groupName"] == g.group), None)
        if (
            cluster["metadata"]["uid"] != g.cluster_uid
            or cluster["metadata"].get("deletionTimestamp")
            or spec.get("enableInTreeAutoscaling")
            or spec.get("suspend")
            or spec.get("managedBy") not in (None, "ray.io/kuberay-operator")
            or not group
            or group.get("suspend")
            or group.get("numOfHosts", 1) != 1
            or group.get("scaleStrategy", {}).get("workersToDelete")
        ):
            raise ScopeDenied("requires a dedicated, active, fixed-size KubeRay worker group")
        count = group.get("replicas", 0)
        if count < 1 or not group.get("minReplicas", 0) <= count <= group.get("maxReplicas", count):
            raise ScopeDenied("invalid worker group size")
        return count

    def _capacity(self, pod, required):
        """A trusted Pod label can refine the device resource into a compatibility class."""
        resources = pod["spec"]["containers"][0].get("resources", {})
        key = self.group.device_resource
        limit = str(resources.get("limits", {}).get(key, "0"))
        request = str(resources.get("requests", {}).get(key, limit))
        profile = pod["metadata"]["labels"].get(self.group.profile_label, key)
        if (
            profile != required.profile
            or request != limit
            or not limit.isdecimal()
            or int(limit) < required.device_count
        ):
            return None
        return MachineCapacity(profile, int(limit))

    @staticmethod
    def _operation(entry):
        intent = entry["intent"]
        if entry["source"]["machine"]["machine_id"] != entry["source"]["pod_uid"]:
            raise StaleMachine("incompatible journal identity, reconcile the original operation")
        state = RecoveryState(entry["state"])
        return RecoveryOperation(
            intent["operation_id"],
            RayNodeInfo(**intent["node"]),
            RecoveryStrategy(intent["strategy"]),
            MachineCapacity(**intent["requirements"]),
            state,
            entry["reason"],
            MachineIdentity(**entry["source"]["machine"]),
            MachineIdentity(**entry["result"]) if "result" in entry else None,
            MachineCapacity(**entry["capacity"]) if "capacity" in entry else None,
            retry_after_s=5 if state == RecoveryState.PENDING else 0,
        )

    async def recover(self, ctx, node):
        # A reply can be lost before the caller knows the ID. Resolve the original
        # Ray record against the journal before consulting a possibly rotated grant.
        cm, ops = await self._load(ctx)
        identity = asdict(node)
        matches = [op for op in ops.values() if op["intent"]["node"] == identity]
        if len(matches) > 1:
            raise IdempotencyConflict("ambiguous recovery history for this worker")
        entry = matches[0] if matches else None
        if entry and (entry["state"] != RecoveryState.PENDING or not entry.get("retryable")):
            return self._operation(entry)
        approval = await self._approval(ctx)
        try:
            key = approval["operation_id"]
            ref = approval["authorization_ref"]
            if not all(isinstance(value, str) and value.strip() for value in (key, ref)):
                raise ValueError("invalid operation ID or approval reference")
            request = RecoveryRequest(
                replace(ctx, operation_id=key),
                node,
                RecoveryStrategy(approval["strategy"]),
                MachineCapacity(**approval["requirements"]),
                ref,
            )
        except (KeyError, AttributeError, TypeError, ValueError) as exc:
            raise ScopeDenied("invalid approved recovery intent") from exc
        if approval.get("node") != identity:
            raise ScopeDenied("approval targets another Ray worker")
        try:
            return await self._admit(request, cm, ops, entry)
        except UnknownOutcome as exc:
            raise UnknownOutcome(str(exc), key) from exc

    async def _admit(self, request, cm, ops, entry):
        ctx = request.context
        key = ctx.operation_id
        intent = self._intent(request)
        if entry:
            if entry["intent"] != intent or ops.get(key) is not entry:
                raise IdempotencyConflict("changed recovery intent")
        elif key in ops:
            raise IdempotencyConflict("operation ID already belongs to another worker")
        elif request.strategy == RecoveryStrategy.REPAIR:
            return RecoveryOperation(
                key,
                request.node,
                request.strategy,
                request.requirements,
                RecoveryState.REFUSED,
                "cannot_repair_pod_in_place",
            )
        elif any(op["state"] == RecoveryState.PENDING for op in ops.values()):
            raise IdempotencyConflict("another recovery is pending in this group")

        count = await self._replicas(ctx)
        pods, _ = await self._inventory(ctx)
        if entry and entry["source"]["pod_uid"] not in pods:
            return self._operation(entry)
        pod = self._resolve(request.node, pods)
        if pod is None:
            raise StaleMachine("no bound worker")
        meta = pod["metadata"]
        source = {"pod_uid": meta["uid"], "machine": asdict(_machine(pod))}
        if request.strategy == RecoveryStrategy.REPLACE:
            host = await self._source_node(ctx, pod["spec"].get("nodeName"))
            source["source_node"] = {key: host["metadata"][key] for key in ("name", "uid")}
        if entry and (entry["source"] != source or entry["baseline"] != sorted(pods)):
            raise StaleMachine("admitted worker inventory changed")
        if (
            len(pods) != count
            or any(p["metadata"].get("deletionTimestamp") for p in pods.values())
            or not self._capacity(pod, request.requirements)
        ):
            raise ScopeDenied("requires stable inventory and compatible devices")
        await self._authorize(request, source)
        if not entry:
            entry = ops[key] = {
                "intent": intent,
                "source": source,
                "baseline": sorted(pods),
                "state": RecoveryState.PENDING,
                "reason": "eviction_requested",
            }
        if request.strategy == RecoveryStrategy.REPLACE:
            # A lost PATCH reply is safe to retry by reading the same Node. Only
            # the journal CAS below can authorize an eviction after verification.
            entry.update(retryable=True, reason="quarantine_pending")
            cm = await self._save(ctx, cm, ops)
            await self._authorize(request, source)
            await self._quarantine(ctx, host)
            entry["quarantined"] = True
        entry.pop("retryable", None)
        entry["reason"] = "eviction_requested"
        # Claim the submission by resourceVersion before POST. A lost response
        # leaves a non-retryable pending entry until the calling module reconciles it.
        await self._save(ctx, cm, ops)
        cm, ops = await self._load(ctx)
        entry = ops[key]
        if entry["intent"] != intent or entry["source"] != source:
            raise IdempotencyConflict("journal changed after admission")
        if entry["state"] != RecoveryState.PENDING or entry.get("evicted"):
            return self._operation(entry)
        await self._authorize(request, source)
        path = self.pods + "/" + quote(meta["name"], safe="") + "/eviction"
        response = await self._call(
            ctx,
            path,
            method="POST",
            body={
                "apiVersion": "policy/v1",
                "kind": "Eviction",
                "metadata": {"name": meta["name"], "namespace": self.group.namespace},
                "deleteOptions": {"preconditions": {"uid": meta["uid"], "resourceVersion": meta["resourceVersion"]}},
            },
        )
        if response.get("retry"):
            entry.update(retryable=True, reason="reconcile_before_retry")
            await self._save(ctx, cm, ops)
            return self._operation(entry)
        entry.update(evicted=True, reason="awaiting_replacement")
        await self._save(ctx, cm, ops)
        return self._operation(entry)

    async def get_recovery_status(self, context: OperationContext, operation_id: str) -> RecoveryOperation | None:
        """Reconcile a UID-pinned worker replacement and persist the terminal result."""
        self._remaining(context)
        if not self.journal:
            return None
        cm, ops = await self._load(context)
        if operation_id not in ops:
            return None
        entry = ops[operation_id]
        op = self._operation(entry)
        if op.state != RecoveryState.PENDING:
            return op
        count = await self._replicas(context)
        pods, _ = await self._inventory(context)
        baseline = set(entry["baseline"])
        old = entry["source"]["pod_uid"]
        added = pods.keys() - baseline
        peers = baseline - {old}
        if (
            count != len(baseline)
            or not peers.issubset(pods)
            or len(added) > 1
            or any(pods[uid]["metadata"].get("deletionTimestamp") for uid in peers)
        ):
            entry.update(state=RecoveryState.FAILED, reason="ambiguous_group_change")
        elif old in pods or not added:
            return op
        else:
            pod = pods[added.pop()]
            if _health(pod)[0] != MachineState.HEALTHY:
                return op
            capacity = self._capacity(pod, op.requirements)
            if op.strategy == RecoveryStrategy.REPLACE and (
                not entry.get("quarantined")
                or not pod["spec"].get("nodeName")
                or pod["spec"]["nodeName"] == entry["source"]["source_node"]["name"]
            ):
                entry.update(state=RecoveryState.FAILED, reason="unverified_node_replacement")
            elif not capacity:
                entry.update(state=RecoveryState.FAILED, reason="incompatible_capacity")
            else:
                entry.update(
                    state=RecoveryState.REPLACED,
                    reason="worker_ready",
                    result=asdict(_machine(pod)),
                    capacity=asdict(capacity),
                )
        await self._save(context, cm, ops)
        return self._operation(entry)
