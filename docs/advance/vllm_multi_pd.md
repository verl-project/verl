# vLLM multi-prefill / multi-decode rollout

Last updated: 12/31/2026.

A PD replica contains `N` independent prefill engines and `M` independent decode engines. Every prefill can hand a request to any decode in its own replica. Each engine runs on one node with rollout DP=PP=1. GPU NIXL and Mooncake groups fit on one node. Ascend MooncakeConnectorV2 groups can span multiple nodes.

Ascend PD requires explicitly setting `rollout.disaggregation.transfer_backend: mooncake`. Configuring `nixl` raises an assertion before port reservation or engine creation; it does not automatically switch backends. GPU continues to support both NIXL and Mooncake.

## Configuration and resource layout

One 16-device group, with two P and two D engines using TP4:

```yaml
actor_rollout_ref:
  rollout:
    name: vllm
    tensor_model_parallel_size: 4
    data_parallel_size: 1
    pipeline_model_parallel_size: 1
    disable_log_stats: false
    disaggregation:
      enabled: true
      prefill_replicas: 2
      decode_replicas: 2
      decode_tensor_model_parallel_size: 4
      transfer_backend: mooncake
```

Supply the model, training configuration and resource pool as usual. The footprint is `N * P_TP + M * D_TP`. A null decode TP inherits prefill TP. Increasing engine counts does not provision additional devices automatically.

| Group-local worker ranks | Engine | TP ranks | Trainer IPC base rank |
| --- | --- | --- | --- |
| 0–3 | P0 | 0–3 | 0 |
| 4–7 | P1 | 0–3 | 4 |
| 8–11 | D0 | 0–3 | 8 |
| 12–15 | D1 | 0–3 | 12 |

`vLLMPDReplica.launch_servers()` slices workers in this order and creates distinct engine IDs and side-channel ports. It verifies the placement of the workers assigned to each node. Ascend MooncakeConnectorV2 reserves a contiguous range of `tp + 1` ports per engine, without an extra bootstrap range or bootstrap environment override. GPU Mooncake keeps each P's bootstrap endpoint on that P's assigned port. A bind race remains between releasing the reserved ports and starting an engine. With `kv_cache_pool.enabled=true`, each engine wraps its P2P connector and a shared Store connector in a MultiConnector. See [KV cache offload](../perf/rollout_kv_offload.md).

## Ascend across nodes

A group larger than one node uses the same replica, router and weight adapters as a single-node group. For each role, TP must divide the per-node device count and the role must fill a whole number of nodes. Size the job for an integral number of groups. Worker ranks within each group run in prefill order followed by decode order.

For 2P4D on two nodes with eight NPUs each, merge these fields into the training config.

```yaml
trainer:
  nnodes: 2
  n_gpus_per_node: 8
actor_rollout_ref:
  rollout:
    name: vllm
    tensor_model_parallel_size: 4
    disaggregation:
      enabled: true
      transfer_backend: mooncake
      prefill_replicas: 2
      decode_replicas: 4
      decode_tensor_model_parallel_size: 2
```

For standalone inference, set `rollout.nnodes=2` and `rollout.n_gpus_per_node=8`. Both nodes must advertise distinct reachable Ray IPs. Standalone placement strictly packs each node's workers. For hybrid training, pass workers in trainer rank order. Each server uses its node's IP and local device IDs. Each node's first worker allocates the local port ranges together. Mooncake V2 sends the producer's native `remote_host` and `remote_port` to the consumer.

| Node | Engines | Group ranks | Weight IPC bases |
| --- | --- | --- | --- |
| First | P0, P1 | 0–7 | 0, 4 |
| Second | D0, D1, D2, D3 | 8–15 | 8, 10, 12, 14 |

KV lifetimes and read timeouts remain under the native connector’s control. Validate the connector’s behavior on link failure before deploying across nodes.

## Request path

```text
Agent / Gateway -> LLMServerClient -> existing global request router
                                      |                 |
                                     P0                P1
                                      \                 /
                                       -> D0 or D1 -> result
```

1. `RolloutReplica.get_request_server_endpoints()` returns the ordinary single entry; the PD override returns every P address/handle collected during launch. `LLMServerManager` registers these in the existing router. D engines are not direct generation entries. Obtain PD addresses through the endpoint methods; the inherited single `server_address` property is not populated for PD. The legacy `server_handle` property still refers to P0.
2. With the default global router, an existing routing key stays on its P while the affinity entry is valid; new keys choose a least-inflight entry. `full_determinism` or a configured router can change this policy. The inflight count covers the complete P-to-D call, not just prefill computation.
3. Each P receives all D peers in its group. It selects D, computes local prefill, and passes KV transfer metadata to D through `_pd_dispatch()`. The metadata identifies the originating P; the connector transfers the KV data. Results return through P and the client. The disposable one-token P leg ignores EOS without changing D's sampling parameters. An aborted P leg returns directly without attempting decode.
4. Each P selects D engines with its own round-robin cursor. This revision does not load a configurable D selector or maintain D reservation accounting. Multiple P engines can select the same D concurrently; load-aware, session-aware and cache-aware D scheduling are deferred to a separate change. The existing outer request router still selects P entries.

## Weight synchronization and lifecycle

`ServerAdapter` maps trainer ranks to `(replica, role, engine index, TP-local rank)`. Only TP rank 0 controls each engine's weight-update RPC; every rank retains its own weight payload endpoint. Receiving workers compute `VERL_ZMQ_BASE_TRAINER_RANK + local_rank`. Job ID and replica rank are also included in the IPC path, so matching senders and receivers address the same colocated worker without colliding with another group.

One-P configurations preserve existing actor names. Multi-P names include the P engine index; D actor names keep the existing convention. The bucketed weight-transfer protocol is unchanged.

Before `sleep()` or `release_kv_cache()`, the trainer must quiesce new generation. The PD override drains every P and every D. On Ascend with `kv_cache_pool.enabled=true`, it then calls `disconnect_kv_transfer_peers` on every engine so Store send queues drain and Mooncake peers drop before weights change. With Mooncake (including Ascend's MooncakeConnectorV2), all D sleep or release calls complete before any P sleep or release begins; a D failure prevents the P call. Native NIXL sleeps or releases all engines after the drains. When a pool holds several replicas, `LLMServerManager` drains every replica, then disconnects every replica that supports `disconnect_kv_transfer_peers`, and only then sleeps or releases them. Resume keeps the existing barrier: resume every engine, then open admission gates.

`abort_all_requests` finishes every prefill server before starting any decode server, including when several prefills share the replica. An aborted prefill output returns to the caller and does not start decode. Cancellation, cache release, weight updates and transport lifetime still require target-device validation.

## Per-role tuning and metrics

These optional fields inherit the common rollout configuration by default:

```yaml
disaggregation:
  prefill_gpu_memory_utilization: null
  decode_gpu_memory_utilization: null
  prefill_engine_kwargs: {}
  decode_engine_kwargs: {}
```

For example, `prefill_engine_kwargs: {max_num_batched_tokens: 65536}` changes P's vLLM batch-token budget. Each role gets a deep copy of the common engine kwargs; a missing or null `engine_kwargs.vllm` is treated as an empty mapping. Non-null role overrides replace individual keys, including whole nested objects. Memory fractions must be in `(0, 1]`. An explicit `prefill_gpu_memory_utilization` or `decode_gpu_memory_utilization` takes precedence over memory fractions in both common and role engine kwargs, including their dashed spellings. Leaving the explicit role fraction null preserves the existing engine-kwargs precedence. Use the explicit topology fields for TP and engine counts; role overrides reject conflicting parallelism, worker-extension and connector configuration in both underscore and dashed spellings. Existing common `engine_kwargs` must also agree with the planned topology.

For a controlled PD/non-PD comparison, align batch-token budgets and memory fractions before attributing a throughput difference to separation. This feature does not claim a speedup for SWE or other workloads.

Automatic monitoring includes all P/D. Multi-P RL-Insight labels are `0-prefill0`, `0-prefill1`, `0-decode0`, and `0-decode1`, plus `pd_role` and `pd_index`. One-P groups keep `0-prefill`. See [RL-Insight setup](rl_insight.md) for enable flags and network prerequisites. Standalone Prometheus receives addresses; hardware exporters are configured separately.

## Validation scope

CPU contracts execute production Python methods with fake Ray boundaries: 1P3D, 2P2D, 3P1D, two- and four-node 2P4D, asymmetric TP, all-rank sender/receiver mapping across two groups, endpoint discovery, independent ports, role-config isolation and sleep ordering/failure. They do not start vLLM engines, transfer native KV, or establish GPU/Ascend correctness or performance. Complete an on-device smoke run, weight-update/sleep cycle and generation check with a compatible backend stack before relying on a deployment.
