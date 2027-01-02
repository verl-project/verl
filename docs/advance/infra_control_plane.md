# Experimental machine recovery for fault tolerance

Last updated: 12/29/2026.

Under [RFC #8380](https://github.com/verl-project/verl/issues/8380), the trainer and rollout modules each detect failures and orchestrate their own recovery inside verl. Trainer and Rollout share one `InfraControlPlane`, which defines the Python contract for infrastructure operations. The [KubeRay design](kuberay_infra.md) uses one shared adapter actor per RayCluster. The driver creates it once and passes its handle to trainer, rollout and critic components. The platform manages infrastructure, while verl chooses when to isolate workers, checkpoint, rebuild and resume.

The experimental package (`verl.infrastructure/v1alpha1`) supplies the protocol, a NoOp implementation and a single-process test fixture. Existing trainer, rollout and Ray behavior stays unchanged until the relevant module integrates a provider. The examples illustrate that integration.

The proposed actor watches worker Pods across the cluster, verifies their controller UID and resolves each node’s group from its Pod label. Subscriptions filter by node. Recovery is serialized within each group and can proceed independently across groups. The current implementation supports one configured group. The examples below use the local provider contract. Section 3 of the [KubeRay guide](kuberay_infra.md) shows the remote calls.

## Interface

| Method | Inputs | Result |
| --- | --- | --- |
| `subscribe_node_events(ray_node_records)` | Nonempty sequence of raw `ray.nodes()` records | Async context manager yielding a stream of scoped `NodeEvent` observations. |
| `query_machine_health(ray_node_record)` | One entry from `ray.nodes()` | `MachineHealth` with observation and expiration times. Treat expired and unknown evidence as inconclusive. |
| `recover_machine(ray_node_record)` | Original worker record. The platform provides the approved strategy, capacity and stable operation ID. | `RecoveryOperation`. The provider can acknowledge with `PENDING` before doing physical work. |
| `get_recovery_status(operation_id)` | The original recovery ID, even if the acceptance reply was lost | Current operation or `None` if the record is unknown. |

### Resolving the affected worker

Pass the **affected worker's** raw `ray.nodes()` entry directly to `query_machine_health`. With only a node ID, the KubeRay actor calls `ray.util.state.get_node(id=node_id)` on demand, including for dead nodes retained by Ray. The actor accepts the resulting `health.node` snapshot for subscriptions and recovery. If the worker's identity cannot be verified, reconcile membership before requesting recovery. Avoid substituting the calling process’s own node. The adapter extracts `NodeID`, `NodeManagerAddress` and optional `NodeName` inside the query, then returns an immutable snapshot in `health.node`. It does not retain the raw dictionary or forward unrelated fields such as resource and label maps. The contract has no Ray import.

The adapter resolves the Ray node ID within the authenticated run and cluster scope using trusted inventory, such as a mapping from Ray worker to Pod UID and Ray container restart count in KubeRay. Each KubeRay worker Pod is one logical machine, independent of its physical placement. It checks the reported address and name against the worker record. A Pod IP can differ from the host IP. An IP or hostname alone cannot identify the target. The caller never constructs a platform machine ID or boot identifier.

An unmapped node yields `UNKNOWN` on health lookup and cannot initiate recovery. Conflicting metadata or a stale incarnation raises `StaleMachine`. Revalidate the binding and approval on acceptance and persist the resolved source with the operation. Replays and status queries use that record even if the Ray node disappears. Multiple Ray nodes on one machine share its recovery limit. The platform may restore capacity before the replacement registers with Ray.

### Choosing a strategy

The platform approves a strategy and device requirements for one worker. The adapter checks the grant before admitting an operation.

| Strategy | Permitted success | Identity rule |
| --- | --- | --- |
| `REPAIR` | `REPAIRED` | Preserve the logical machine ID. A reboot may change the incarnation. |
| `REPLACE` | `REPLACED` | Supply a different logical machine. Rebooting the source is insufficient. |
| `AUTO` | Either outcome | Both options must be authorized. The provider chooses which to perform. |

`MachineCapacity(profile, device_count)` describes a platform-defined compatibility class and a minimum count of devices on **one** machine. Providers must agree with the caller on profile semantics, such as device type, memory and local interconnect. For a successful operation, `result_machine` must be current and healthy, and `result_capacity` must be available to the requesting run, with the same profile and at least the required count. Eight devices of another profile cannot satisfy the request. A released, merely registered or partially provisioned host cannot complete recovery.

## Lifecycle and ownership

In the proposed Level 2 and Level 3 flows, each module owns its membership and application state. For example, rollout can remove an unhealthy replica at Level 2 and rejoin it at Level 3. A machine replacement is optional and requires platform approval. The rollout design places replica recovery within the existing manager in [RFC #8691](https://github.com/verl-project/verl/issues/8691).

1. The affected verl module detects a component failure and checks machine health. A healthy host may only need a process restart. A health lookup alone never authorizes a mutation.
2. If machine recovery is needed, verl isolates affected workers, handles in-flight requests, removes them from weight synchronization, verifies teardown and manages its own allocations and Ray reservations. Marking a slot unavailable ([#8411](https://github.com/verl-project/verl/pull/8411)) does not free a placement group. Coordinate all affected users of a shared node before machine-level work.
3. The module submits a single authorized recovery request. The platform coordinates old-machine disposition, repair or replacement, and provisioning. No separate release is required. Intentional scale-down is outside the API.
4. The module polls within its recovery budget. It may proceed only on `REPAIRED` or `REPLACED`. A successful record describes the capacity at completion. Recheck current identity and availability before consuming it.
5. The application resource adapter verifies actual Ray capacity, reserves compatible resources and checks any cross-node topology constraints. The trainer rebuilds its process group and restores training state. Rollout rebuilds affected replicas, synchronizes weights and checks the version, generation and health before enabling traffic.

## Caller example

The example receives a provider configured inside the calling verl module. Use the same worker record for diagnosis and recovery. The provider binds the run and ownership at construction and manages deadlines. The optional keyword `timeout_s` defaults to 10 seconds for a query, 300 for a subscription, 60 for admission and 30 for a status lookup.

```python
async def diagnose(provider, ray_node_record):
    return await provider.query_machine_health(ray_node_record)


async def request_capacity(provider, ray_node_record):
    # Call only after isolation, cleanup and external approval for this worker.
    operation = await provider.recover_machine(ray_node_record)
    return operation


async def check_progress(provider, operation):
    return await provider.get_recovery_status(operation.id)
```

Retain `operation.id` (serialized as `operation_id`). For `PENDING`, honor `retry_after_s` within a bounded budget. A timeout, cancellation or missing record leaves the outcome uncertain. Reconcile the ID from the grant or `UnknownOutcome.operation_id`. If the ID is unavailable, replay the original record with the same provider scope. The adapter checks the journal before considering a new submission. Keep the original worker isolated while the result is uncertain. `FAILED` and `REFUSED` return no usable capacity. The NoOp provider reports `UNKNOWN` health, refuses recovery and returns `None` for status.

## Subscribe to infrastructure notices

A verl module can subscribe at worker placement, while all nodes are healthy. The adapter validates the complete set of Ray records before opening the watch. Each event identifies a machine and its incarnation, the subscribed Ray nodes on that host, event ID, observation time, current health, reason and an optional action deadline. A provider that models a shared host as one machine lists both subscribed workers in a single notice. KubeRay reports each worker Pod separately. No application action or recovery authority is encoded in an event.

| Platform observation | Possible trainer response | Possible rollout response |
| --- | --- | --- |
| `DRAIN` — planned removal, including advance warning of preemption | Request a coordinated checkpoint if the ranks are available and time permits | Stop new traffic and drain in-flight requests |
| `PREEMPTED` — capacity already reclaimed | Report lost members and assess recovery from the last completed checkpoint | Remove affected replicas and redispatch eligible requests |
| `NOT_READY` — node is currently unready | Probe health and membership before escalating | Suspend routing and recheck readiness |

`NodeEvent.kind` is a case-sensitive string without whitespace. The three standard names above are the exact wire values. Use a provider namespace for extensions, such as `example.org/GPU_THROTTLED`. Adapters pass unfamiliar names through unchanged. Consumers can register a handler by exact name without changing the protocol or importing a platform SDK. Ignore unhandled kinds and continue consuming the stream. Event names describe observations independently of the `MachineState` health snapshot.

An asynchronous listener in the calling module feeds events to the training loop at safe points. This example uses a bounded application mailbox. The same event can arrive more than once.

```python
import asyncio

from verl.experimental.infra.contracts import NodeEventGap, NodeEventType


async def listen(provider, ray_node_records, mailbox):
    async with provider.subscribe_node_events(ray_node_records) as events:
        async for event in events:
            try:
                mailbox.put_nowait(event)
            except asyncio.QueueFull as exc:
                raise NodeEventGap("reconcile node state before reconnecting") from exc


def at_safe_point(mailbox, recovery):
    # The application supplies these callbacks and opts into the last extension.
    handlers = {
        NodeEventType.DRAIN: recovery.request_checkpoint_if_time_permits,
        NodeEventType.PREEMPTED: recovery.report_lost_members,
        NodeEventType.NOT_READY: recovery.request_health_probe,
        "example.org/GPU_THROTTLED": recovery.record_throttling,
    }
    for _ in range(mailbox.qsize()):
        event = mailbox.get_nowait()
        if not recovery.is_current(event) or recovery.already_handled(event.event_id):
            continue
        handler = handlers.get(event.kind)
        if handler is not None:
            handler(event)
            recovery.mark_handled(event.event_id)
```

The example assumes one event loop. The calling module supplies the callbacks on `recovery` and records accepted decisions. A synchronous trainer or separate actor needs a thread-safe or actor mailbox. The callbacks enqueue decisions. Before executing a checkpoint, reconcile the full batch, membership, incarnation and time budget. A later PREEMPTED invalidates an outstanding DRAIN for the same machine incarnation. Report member loss to the module’s recovery logic immediately if a failed rank prevents reaching a safe point. Coalesce duplicate requests and use the trainer's existing coordinated checkpoint path across ranks. If time is insufficient, choose a bounded fallback. A notice never initiates a machine mutation by itself.

The subscription timeout limits the watch lifetime. Event deadlines describe platform timing independently. Exit the context on cancellation or membership change. On timeout, `StaleMachine` or `NodeEventGap`, reconcile current inventory and outstanding platform notices, then reopen with fresh records and a new deadline. Health alone cannot reveal every pending drain. Production adapters need a reconciliation or replay strategy for disconnects. The mock delivers only future events and reports a gap if a subscriber exceeds 64 queued notices. NoOp yields an empty stream and needs no reconnect loop. Outbound fault reporting remains a separate integration.

## Run the CPU demo

From the source root, use Python 3.12 and pytest. The restricted import path loads the standard-library-only fixture independently of the training stack.

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python pytest
PYTHONPATH=verl/experimental .venv/bin/python -m infra.demo
PYTHONPATH=verl/experimental .venv/bin/python -m infra.demo --events
.venv/bin/python -m pytest -q tests/experimental/infra
```

The default demo prints four JSON records. It observes an unavailable node, submits an `AUTO` request for eight devices, observes a replacement with matching capacity and ends with `traffic_activated=false`. Fixture methods such as `bind_ray_node`, `approve`, `register_machine` and `finish_recovery` simulate trusted platform events. Applications cannot grant themselves approval through the public methods.

The `--events` demo publishes the same planned drain twice while the host is healthy. A sample trainer defers the decision to its next simulated step boundary, writes the step counter to a temporary JSON file once and reads it back. This verifies the event path without running a model or writing distributed weights.

## Production adapter checklist

- Map advance warnings to `DRAIN` and completed reclamations to `PREEMPTED`. Test custom kinds and confirm an unknown kind cannot trigger a checkpoint, initiate recovery or terminate a watch.
- Authenticate callers and verify the run, scope, owner, target incarnation, cleanup evidence, requested capacity, permitted strategies and approval lifetime. Opaque references alone are insufficient. Revalidate before destructive actions.
- Persist the operation and immutable intent before physical work. Scope IDs by ownership. Replays with a refreshed deadline must return the recorded operation. Reject a changed target, strategy, requirements or approval under an accepted ID.
- Serialize overlapping actions on the same machine, including across reboots. Prevent multiple requests from claiming the same replacement capacity. Bound transport and SDK calls separately from the caller's deadline.
- Validate profile compatibility, machine health and capacity dedicated to the requesting run. Exercise partial provisioning, loss of an acceptance reply, provider restart, stale identities, concurrent requests and missing Ray resources.
- Agree on the profile vocabulary, authorization source, operation retention and capacity lifetime with the owners of the trainer and rollout modules. Test the incoming subscription separately from outbound fault reporting.

The mock stores observations and approvals in memory on one event loop. It provides no real cluster authentication, durable journal, hardware repair, Ray scheduling or model verification.
