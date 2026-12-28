# KubeRay worker recovery adapter

Last updated: 12/29/2026.

## 1. Adapter overview

Trainer and Rollout share one `InfraControlPlane`. KubeRay is one implementation. `KubeRayInfraControlPlane` provides worker Pod health checks, event subscriptions, replacement requests and status tracking. The design uses **one shared adapter actor per RayCluster**. Trainer, rollout and critic components use the same handle and identify affected workers by Ray node ID. Each worker Pod represents one Ray node and can host multiple actors.

Under [RFC #8380](https://github.com/verl-project/verl/issues/8380), trainer and rollout each own fault detection and recovery decisions. The job driver starts the adapter in the existing Ray cluster and distributes its handle. The adapter requires no separate service.

**Cluster-wide design.** The actor verifies the RayCluster UID, lists and watches all worker Pods in that cluster, and indexes them by Ray node ID and Pod UID. It reads the target Pod’s `ray.io/group` label to determine group membership. Callers supply no group name. Subscribers receive events only for the nodes they selected.

**Implementation status.** The draft supports a shared actor and lookup by node ID within one configured worker group. Cross-group discovery, a shared index and concurrent recovery across groups are planned. Running the current patch requires the additional single-group setting in Section 4.4.

For example, at Level 2 the rollout module drains the affected replica, removes it from weight synchronization and releases its resources. If a Pod replacement is required, the adapter requests eviction after platform approval. The KubeRay Operator restores the desired replica count. At Level 3 the rollout module checks Ray capacity, rebuilds the replica, synchronizes weights and verifies readiness before resuming traffic.

## 2. API reference

The [infrastructure contract](infra_control_plane.md) has four operations. The Ray actor exposes them through `.remote(...)`. A single call returns an awaitable object reference. A subscription streams references. Replacement and status tracking require the settings in Section 5. The default is read-only.

| Method | Purpose | Input | Return value |
| --- | --- | --- | --- |
| `query_machine_health(node_id)` | Check the worker Pod | Ray node ID or existing raw Ray record | `MachineHealth` |
| `subscribe_node_events(nodes)` | Observe drain, preemption and readiness | Nonempty list of node snapshots or raw records | Stream of `NodeEvent` references |
| `recover_machine(health.node)` | Request approved eviction | Original node snapshot or raw record | `RecoveryOperation` |
| `get_recovery_status(operation_id)` | Check replacement progress and device capacity | Original recovery operation ID | `RecoveryOperation` or `None` |

## 3. Python integration examples

After an inference timeout, rollout recovery locates the affected actor through Ray and checks its Pod. During normal operation the module can also subscribe to events in a background task. Once it confirms the need for replacement and obtains platform approval, it requests replacement and tracks progress.

The example driver is connected to Ray and runs on the Ray head Pod configured in Section 4. The driver creates `infra` once and passes its handle to trainer, rollout and critic components. A driver running elsewhere supplies the ID of the configured management node. Hard node affinity keeps the adapter off the workers subject to replacement.

```python
import asyncio

import ray
from verl.experimental.infra.kuberay import KubeRayInfraControlPlane

host_node_id = ray.get_runtime_context().get_node_id()
infra = KubeRayInfraControlPlane.remote(host_node_id=host_node_id)
```

`host_node_id` selects the adapter host. The following `node_id` identifies the affected worker. Statements with `await` run in async functions. Consumers reuse the handle. Calling the factory again creates another actor. The actor shares its owner’s lifetime. After actor loss the driver creates and distributes a new handle. Consumers reconcile outstanding operations and resubscribe.

### 3.1 Pod health checks with `query_machine_health`

`query_machine_health` reads the Pod phase, readiness and disruption conditions. A ready Pod can still host a failed actor, so diagnosis may continue at the process, request queue or service level.

Pass the affected node ID directly. The adapter uses [Ray State API](https://docs.ray.io/en/master/core/api/doc/ray.util.state.get_node.html) `get_node(id=node_id)` to obtain the name and IP, then verifies the Pod UID, IP and cluster ownership. The caller needs no node scan or placement cache. The default 10-second `timeout_s` budget covers both lookups.

ID lookup requires access to the Ray Dashboard and State API. Passing an existing trusted raw node record bypasses this lookup. If Ray has discarded the node and no record is available, reconcile membership before considering eviction.

```python
health = await infra.query_machine_health.remote(node_id)
```

**Locating a worker by actor ID.** If a failure reports only an `actor_id`, the module can look up the actor’s placement and pass its node ID to the adapter without contacting the failed actor.

```python
async def query_by_actor_id(infra, actor_id):
    from ray.util.state import get_actor

    if not actor_id:
        raise LookupError("Missing Ray actor ID")
    actor = await asyncio.to_thread(get_actor, id=actor_id, timeout=5)
    if actor is None or not actor.node_id:
        raise LookupError("Ray cannot identify the actor's node")
    return await infra.query_machine_health.remote(actor.node_id)
```

The State API returns the current placement. An actor may have moved after a restart. Missing or uncertain placement requires membership reconciliation before eviction. Neither list position nor IP address alone establishes identity.

**Health results and follow-up actions.** Observations for mapped Pods expire after 10 seconds. A single request timeout does not establish the need for replacement.

| Result | Recommended action |
| --- | --- |
| `worker_ready` | The Pod is ready. Check for actor exits, queued requests or dependency timeouts. |
| `worker_not_ready` or `worker_draining` | Inspect readiness and drain notices. Identify affected replicas and decide whether to stop routing to them. |
| `worker_terminated` | The Pod has terminated. Replica recovery depends on the current replacement status in KubeRay. |
| `unmapped_ray_node` or a `StaleMachine` exception | The Pod is missing or the evidence conflicts. Refresh membership and verify the binding before considering eviction. |

### 3.2 Node event subscriptions with `subscribe_node_events`

`subscribe_node_events` watches the workers assigned to the current workload. The listener enqueues notices. The consumer uses the event type and remaining time to decide when to checkpoint, change routing or probe a replica.

Subscribe with node snapshots such as `[health.node]` or an existing list of raw records. The consumer awaits each event reference, feeds a bounded queue and cancels the remote stream on exit. The default subscription lifetime is 300 seconds.

```python
async def listen(infra, nodes, mailbox):
    events = infra.subscribe_node_events.remote(nodes)
    try:
        async for ref in events:
            mailbox.put_nowait(await ref)
    finally:
        ray.cancel(events)
```

A separate task reads notifications with `event = await mailbox.get()` and deduplicates them by `event.event_id`. Each notice identifies one Pod and one subscribed Ray node. The adapter reports active conditions on entry and retains no durable event history. Overflow, gaps, expiration or membership changes require reconciliation before resubscription. Section 4.5 describes the event types.

### 3.3 Pod replacement with `recover_machine`

`recover_machine` requests eviction using the original `health.node` snapshot from Section 3.1. The application must first isolate affected actors, verify cleanup and obtain platform approval as described in Section 5. The adapter checks the approved target, capacity, strategy and operation ID. It journals the intent before requesting eviction with Pod UID and resource version preconditions. The default timeout is 60 seconds.

```python
operation = await infra.recover_machine.remote(health.node)
```

The calling module retains `operation.id` for status checks in Section 3.4. Read-only mode returns `REFUSED`. Invalid approval raises `ScopeDenied`.

### 3.4 Replacement status with `get_recovery_status`

`get_recovery_status` looks up the original operation ID, including after a restart of the calling component. Polling neither contacts the failed actor nor issues an eviction. Each lookup defaults to 30 seconds.

```python
status = await infra.get_recovery_status.remote(operation.id)
```

For `PENDING`, the calling module polls at the interval specified by `retry_after_s` within the recovery budget. After a lost response, the lookup can use `UnknownOutcome.operation_id` or the ID in the platform grant. If the ID is unavailable, replaying the original node snapshot checks the journal first. The workload stays isolated while the outcome is uncertain. Section 5.6 defines retry and rejoin conditions.

## 4. Read-only deployment configuration

This section binds cluster and node identities and grants the adapter’s Ray head Pod read-only access. Section 4.4 separates the cluster settings from the additional setting required to run the current patch.

### 4.1 Cluster identity and group discovery

The namespace, RayCluster name and UID define the management scope. The adapter accepts only worker Pods controlled by that RayCluster. It excludes head Pods and Pods from other clusters.

KubeRay copies the `groupName` of each Pod template in `spec.workerGroupSpecs[]` to the Pod’s `ray.io/group` label. This label identifies a template. A verl role can span templates and a template can host several roles.

In the proposed design, Pods A and B belong to one group and C and D to another. When rollout reports B’s node ID, the shared actor identifies the first group and checks its approval, replacement capacity and remaining members. The second group can recover independently. A missing or conflicting binding blocks eviction until membership is reconciled.

The example uses RayCluster `demo` in namespace `training`. The reader can list all Pods in that namespace. In a shared namespace, an admission policy must restrict eviction to workers owned by the task.

The RayCluster manifest specifies the namespace and name in `metadata.namespace` and `metadata.name`. Accounts with cluster-wide list access can also retrieve both values with `kubectl get rayclusters -A`.

The following commands list the cluster UID, template groups, Pod labels and owner UIDs. The deployment account needs permission to read the RayCluster and list Pods.

```bash
kubectl -n training get raycluster demo \
  -o 'custom-columns=NAME:.metadata.name,CLUSTER_UID:.metadata.uid,GROUPS:.spec.workerGroupSpecs[*].groupName'
kubectl -n training get pods \
  -l 'ray.io/cluster=demo,ray.io/node-type=worker' \
  -o 'custom-columns=POD:.metadata.name,GROUP:.metadata.labels.ray\.io/group,POD_UID:.metadata.uid,OWNER_UID:.metadata.ownerReferences[*].uid'
```

With the Pod UID binding in Section 4.2, the target row has a `POD_UID` matching `health.node.node_name` and an `OWNER_UID` matching the cluster’s `CLUSTER_UID`. The `GROUP` column identifies the Pod group.

| Deployment value | Configuration | Lifetime |
| --- | --- | --- |
| Pod label `GROUP` | Identifies the recovery group internally. | Follows the Pod template. |
| RayCluster `CLUSTER_UID` | Supplies `RAYCLUSTER_UID` for verification against the Pod’s controller owner reference. | Stable across worker replacements. A recreated cluster receives a new UID. |
| Worker `POD_UID` | Kubernetes injects the value used as Ray `NodeName` in Section 4.2. | Every replacement gets a new Pod UID. |

### 4.2 Ray node and Pod identity binding

The adapter matches the Pod UID or a trusted Ray node ID annotation to avoid misidentifying a worker after IP reuse.

Each worker needs a distinct Ray node ID and a verified Pod UID binding, regardless of placement. Four workers on the same host have four identities. A Pod notice and an eviction approval each apply to just one worker. Capacity is measured on its replacement alone. Four two-GPU Pods cannot satisfy a request for an eight-GPU replacement Pod.

Merge these fields into each managed worker template. Preserve existing group names, replica counts, images, resource requests and scheduling policy. The generated Ray start command must expand the environment variable. The worker’s `node_name` from `get_node(id=node_id)` should then match its Pod UID.

```yaml
rayStartParams:
  node-name: "$POD_UID"
template:
  spec:
    restartPolicy: Never
    containers:
      - name: ray-worker
        env:
          - name: POD_UID
            valueFrom:
              fieldRef:
                fieldPath: metadata.uid
```

Alternatively, have a trusted platform controller maintain the Pod annotation `infra.verl.ai/ray-node-id` with the current Ray node ID. In this mode NodeName can be absent, the Pod UID, Pod name or Pod IP. A conflicting annotation or address fails closed. An IP alone is insufficient. Use the annotation for Pods with container restarts and refresh it whenever the raylet changes. Always get raw worker records from the trusted Ray inventory. The binding does not authenticate arbitrary user input.

The contract maps `machine_id` to the Pod UID and `incarnation` to the decimal restart count of the first (Ray) container, initially `"0"`. A replacement receives a new UID even if its name or IP is reused. If the Pod disappears before admission, reconcile with the operator. Never evict another Pod based on a stale binding.

### 4.3 Read-only permissions for the adapter

The actor lists and watches Pods with its host Pod’s service account. Read-only operations and `AUTO` need no Kubernetes Node access. In this example the Ray head Pod holds the credentials. The trainer and rollout modules only need the handle for these calls.

The example `examples/infra/kuberay-rbac.yaml` uses namespace `training`, RayCluster `demo` and service account `verl-infra`. Only the reader role is bound by default. To reuse an existing account, omit the sample ServiceAccount object and specify the actual account and namespace in the RoleBinding subjects and the command in Section 5.2. Install the SDK wherever the adapter module is imported, including the driver and the adapter actor. The second runs from an authorized deployment terminal.

```bash
uv pip install kubernetes-asyncio==36.1.0
# After adapting names and reviewing permissions
kubectl apply -f examples/infra/kuberay-rbac.yaml
```

### 4.4 Adapter environment variables

The cluster-wide design uses three environment variables to identify the RayCluster. Merge this fragment into `spec.headGroupSpec.template.spec` of the RayCluster. This example names the Ray container `ray-head`. Use the existing container name and preserve its image, arguments, environment and sibling containers.

Replace `<CLUSTER_UID>` with the full UID from Section 4.1. For a different management node, configure its Pod template and supply its Ray ID in Section 3. Processes using the same Pod credentials share these privileges.

```yaml
serviceAccountName: verl-infra
containers:
  - name: ray-head
    env:
      - name: RAY_NAMESPACE
        value: "training"
      - name: RAY_CLUSTER
        value: "demo"
      - name: RAYCLUSTER_UID
        value: "<CLUSTER_UID>"
```

**Additional setting for the current single-group patch.** Add an entry named `RAY_POD_GROUP` to the same container’s `env` list. Set its value to the `GROUP` from Section 4.1, for example `gpu-pool`. The current actor cannot initialize without this value. All actors started on that head inherit the same setting. Remove it once automatic group discovery is implemented.

The settings take effect when the actor host Pod is updated. For `unmapped_ray_node`, check the worker’s `NodeName` and Pod IP. A `StaleMachine` error requires a fresh comparison of the UIDs in Section 4.1.

**Cluster recreation.** Recreating a RayCluster under the same name requires closing the old watch and reconciling outstanding operations. After verifying the new cluster in Section 4.1, the deployment owner updates the UID and worker records and provisions a fresh journal and approvals. Refreshing the UID by name on each retry could redirect an old operation to the new cluster.

### 4.5 Node event types and platform notices

The adapter derives node events from the Pod deletion timestamp, phase and conditions. The platform can also publish advance warnings and custom events through Pod annotations.

- `DRAIN` covers a Pod deletion timestamp or active `DisruptionTarget`. Kubernetes may provide very little lead time.
- `PREEMPTED` requires terminal or deleted Pod evidence with `DisruptionTarget=True` and `PreemptionByScheduler`. An ordinary removal is reported as `NOT_READY`.
- `NOT_READY` also covers a missing, false or unknown Ready condition. A Ray container restart or changed worker binding invalidates the watch.
- A trusted platform can publish an early warning or a custom kind as a JSON string in the Pod annotation `infra.verl.ai/event`. Give each new notice a distinct ID, remove obsolete annotations and allow only trusted writers. This is one current observation per object. An optional `deadline_unix_s` gives the action deadline in UTC seconds.

```json
{"id":"maintenance-17","kind":"DRAIN","reason":"scheduled maintenance","deadline_unix_s":1900000000}
```

Write this custom event separately. The annotation holds one JSON object at a time.

```json
{"id":"thermal-8","kind":"example.org/GPU_THROTTLED","reason":"device throttled"}
```

At a training safe point, the trainer checks membership and available time before coordinating a checkpoint across ranks. Rollout decides whether to drain requests, probe a replica or start recovery. The adapter only reports events.

## 5. Pod replacement and authorization

This section covers platform approval, journaling and eviction privileges. The cluster-wide design serializes recovery within each worker group and allows independent groups to proceed concurrently. The adapter records the original group for each operation ID so that callers can check progress after the Pod disappears. Replacement requires a fixed-size group dedicated to the run.

The ConfigMap and RBAC examples below apply to the current single-group patch using `gpu-pool`. Section 4 is sufficient for observation. In read-only mode, `recover_machine` returns `REFUSED`.

The affected verl module decides whether to request replacement. An administrator grants eviction permissions to the service account used by the adapter. An independent platform approver verifies the target Pod and required capacity. A permission grant or a `DRAIN` event alone cannot trigger eviction. The adapter verifies approval when the module calls `recover_machine`.

### 5.1 Operation journal and approval record

The current patch uses a pair of ConfigMaps for the run’s configured group. The journal supports progress tracking across timeouts and restarts. The grant authorizes one operation.

| ConfigMap | Contents | Writer |
| --- | --- | --- |
| `verl-infra-journal` | Operation ID, source Pod UID, peer UIDs and progress. | Adapter |
| `verl-infra-approvals` | Target Pod, strategy, capacity, operation ID and grant expiry. An empty record grants no permission. | Independent platform approver |

The administrator runs these commands once per new deployment. The cluster UID must match Section 4.4. Existing objects require an ownership and pending-operation check to avoid resetting an active journal.

```bash
CLUSTER_UID=$(kubectl -n training get raycluster demo -o jsonpath='{.metadata.uid}')
test -n "$CLUSTER_UID" || exit 1
OWNER=$(printf '["run-1","pool","owner-1","%s","gpu-pool"]' "$CLUSTER_UID")
kubectl -n training create configmap verl-infra-journal \
  --from-literal=owner="$OWNER" \
  --from-literal=operations='{}'
kubectl -n training create configmap verl-infra-approvals \
  --from-literal=approval='{}'
```

The following entries extend the actor host container’s `env` list in Section 4.4 and take effect after redeployment. Both ConfigMap names must match the Role. The run ID, scope and owner reference must match the first three fields of the journal owner and the grant. The scope defaults to the Pod group name. Omitting both ConfigMap names keeps the adapter read-only.

```yaml
- name: VERL_INFRA_JOURNAL
  value: "verl-infra-journal"
- name: VERL_INFRA_APPROVALS
  value: "verl-infra-approvals"
- name: VERL_INFRA_RUN_ID
  value: "run-1"
- name: VERL_INFRA_SCOPE
  value: "pool"
- name: VERL_INFRA_OWNER_REF
  value: "owner-1"
```

### 5.2 Eviction permissions

The binding allows the `verl-infra` service account to read approvals, update the journal, inspect the named RayCluster and request eviction. The sample role grants eviction throughout the namespace. A dedicated namespace or a policy restricting eviction to this workload must be in place before binding.

The following command binds the `verl-infra-recovery` Role from Section 4.3 to the example account. Processes with access to the same credentials share its permissions. In a shared Pod or Ray cluster, retain read-only access if eviction privileges cannot be restricted to trusted callers. Suspend concurrent resizing, rolling updates and other evictions in the same group during recovery.

```bash
kubectl -n training create rolebinding verl-infra-recovery \
  --role=verl-infra-recovery --serviceaccount=training:verl-infra
```

### 5.3 Approval for a single replacement

A grant specifies the target Pod, strategy and required device capacity. After the application isolates the workload, the platform approver verifies cleanup, ownership and the Pod binding. The approver stores the following JSON as a string in `data.approval` of `verl-infra-approvals`. The adapter reads and verifies the grant directly.

The sample grant has expired and cannot authorize eviction. The `cluster_uid` field identifies the RayCluster. Both `pod_uid` and `machine.machine_id` identify the affected Pod. The `expires_at` field specifies a short-lived deadline in Unix seconds. The adapter verifies approval before journaling and again before eviction.

```json
{
  "owner": ["run-1", "pool", "owner-1"],
  "cluster_uid": "CLUSTER_UID", "group": "gpu-pool",
  "operation_id": "recover-7", "authorization_ref": "ticket-7",
  "node": {"ray_node_id": "RAY_ID", "node_ip": "192.0.2.1", "node_name": "POD_UID"},
  "pod_uid": "POD_UID",
  "machine": {"machine_id": "POD_UID", "incarnation": "0"},
  "strategy": "auto", "requirements": {"profile": "NVIDIA-H100-80GB-HBM3", "device_count": 8},
  "expires_at": 1
}
```

### 5.4 Quarantine before moving to another Node

The platform approves `REPLACE` only when a worker must move to another Kubernetes Node. Check all workloads on the source Node and spare capacity elsewhere. Set `strategy` to `replace` in Section 5.3 and merge the following field into that same grant. Use the original Pod’s `spec.nodeName` and the Kubernetes Node’s `metadata.uid`.

```json
{"source_node": {"name": "worker-a", "uid": "<NODE_UID>"}}
```

The default RBAC grants no Node access. For moves, an administrator separately grants the adapter service account `get` and `patch` on approved Nodes. This ClusterRole fragment uses `resourceNames` to restrict the targets. Bind it separately with a ClusterRoleBinding. Node patch access covers other fields, so use admission policy to limit changes to the quarantine taint. Keep read-only access where credentials cannot be isolated.

```yaml
rules:
  - apiGroups: [""]
    resources: ["nodes"]
    resourceNames: ["worker-a"]
    verbs: ["get", "patch"]
```

The adapter checks the grant, journals the operation and applies `infra.verl.ai/quarantined=true:NoSchedule` with Node UID and resource version checks. It preserves existing taints and verifies the result before requesting eviction. This taint affects new placements across the Node. Existing Pods keep running. The worker template must avoid tolerating the taint or pinning the replacement to that Node. The platform removes the taint after verifying repair.

For `quarantine_pending`, reconcile the Node identity, permissions and grant before replaying the original snapshot. For `reconcile_before_retry` after a disruption budget rejection, retry the same operation when the budget permits. Polling never submits an eviction.

### 5.5 Submission of an approved request

After approval, the module invokes `operation = await infra.recover_machine.remote(health.node)` with the original node snapshot as described in Section 3.3. In this example, the adapter reads operation ID `recover-7` and a minimum of eight GPUs of the specified model on one Pod from the grant.

### 5.6 Replacement results and application readiness

The calling module tracks replacement through `get_recovery_status` in Section 3.4. `REPLACED` confirms Pod readiness and capacity. Application checks for membership, weights and service readiness still precede training or traffic resumption.

| Result | Recommended action |
| --- | --- |
| `REFUSED` or `ScopeDenied` | Check the adapter configuration, RoleBinding, group ownership and approval. No replacement capacity has been confirmed. |
| `PENDING` or a lost response | Keep the original operation ID. Check the journal and Pod before retrying. Respect the disruption budget. |
| `FAILED` | Keep the workload isolated. Check whether another worker changed or the replacement lacks the requested devices. |
| `REPLACED` | Verify Ray registration, reserve resources, restore training state or synchronize weights, then verify application health. |

The journal allows one pending operation per group. Polling never evicts a Pod. Only an explicit retryable rejection allows another eviction attempt, with the original Pod and a matching live grant. Limit retries and escalate stalled operations. Plan journal archival before reaching the ConfigMap size limit.

KubeRay maintains the replica count. `AUTO` replaces a Pod and permits placement on the original Node. `REPLACE` also requires a different `spec.nodeName`. An unverifiable move returns `FAILED` with `unverified_node_replacement`. Eviction cannot preserve the Pod UID, so the adapter refuses `REPAIR`.

Success requires unchanged peer UIDs, exactly one new Running and Ready Pod, and sufficient devices assigned to its first Ray container. By default, a request for `nvidia.com/gpu` works on Pods without a profile label. For a specific model, set the trusted Pod template label `infra.verl.ai/profile` to the required profile, such as `NVIDIA-H100-80GB-HBM3` in the approval above. The adapter checks the label on both the original and replacement Pods. A missing label only offers the generic device resource name. Enforce the label through deployment and scheduling policy. Before restoring traffic the module must verify actual Ray membership, available capacity, topology, ranks, weight version and serving readiness.

## 6. Validation and testing

This section covers CPU tests for the four methods and an optional live test for Kubernetes eviction and KubeRay replacement.

### 6.1 CPU tests

The CPU tests use simulated Kubernetes responses to verify identity matching, subscriptions, approval checks and replacement results without cluster access.

```bash
.venv/bin/python -m pytest -q tests/experimental/infra/test_kuberay_on_cpu.py
```

The filters `-k query_machine_health`, `-k subscribe_node_events`, `-k recover_machine` and `-k get_recovery_status` select tests for individual methods.

### 6.2 Optional live cluster test

The live test verifies that replacing one worker Pod preserves the identities of the three other workers and the head. It evicts an idle worker and requires an isolated test cluster. The test calls the local provider directly. It does not exercise cross-group discovery or concurrent recovery through the shared actor.

`test_kuberay_live.py` creates a temporary namespace, deploys a fresh RayCluster, publishes a test DRAIN notice, simulates a trusted approver, evicts a single idle worker through the adapter, and polls a newly constructed adapter by operation ID. It checks the three unaffected Ray identities, the new Ray member and capacity, then deletes its namespace using a UID precondition. This exercises infrastructure recovery separately from PPO training.

The test requires a single kubeconfig file, kubectl and a trusted RayCluster manifest. It reads only the manifest’s `spec` and expects the following configuration.

- The test fixture uses the group name `train` with four fixed worker Pods and two GPUs per Pod. This name applies only to the test.
- The CPU head container is named `ray-head`. All five Pods may share one host. The image must include Python and Ray. Workers use the Pod UID binding in Section 4.2. The manifest must omit `hostPath` volumes.
- The test account needs permission to create and delete the temporary namespace, manage RayClusters and ConfigMaps, read and watch Pods, annotate and evict Pods, and inspect Ray membership through `exec`.

The live test is skipped by default. The following environment variables select the test cluster and manifest.

```bash
export KUBECONFIG=/path/to/test-kubeconfig
export VERL_KUBERAY_TEST_MANIFEST=/path/to/test-raycluster.yaml
# Override VERL_KUBERAY_PROFILE_LABEL if the worker Pod uses another profile label.
.venv/bin/python -m pytest -qs tests/experimental/infra/test_kuberay_live.py
```

Before deployment, exercise a real worker group, disruption budget, Pod failure, watch reconnection, replacement capacity and the application rejoin gate in a disposable cluster. See [KubeRay worker groups](https://docs.ray.io/en/latest/cluster/kubernetes/user-guides/config.html), [Pod disruption conditions](https://kubernetes.io/docs/concepts/workloads/pods/disruptions/) and [the eviction API](https://kubernetes.io/docs/concepts/scheduling-eviction/api-eviction/).
