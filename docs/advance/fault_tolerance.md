# Fault Tolerance

Last updated: 12/25/2026.

Fault tolerance keeps an RL job running when one of its processes fails. Without it, a process-level fault ends the job. It has to be restarted from its latest checkpoint, which loses the steps trained since. With fault tolerance on, verl detects the failed member, recovers it in place, and lets the rest of the job keep running.

The feature is opt-in and off by default. With it off, nothing changes.

## Rollout Fault Tolerance

A *replica* is one inference-engine instance together with its server actors and weight-sync workers. When one fails, verl stops routing requests to it, rebuilds it in place, and returns it to service, while the trainer and the other replicas keep running.

### Scope

Rollout fault tolerance lands in stages. This page describes the first one. The table shows where each scenario stands today; a scenario that is not covered is refused with `NotImplementedError` when the trainer is constructed, before any engine launches.

| Scenario | Status | Requirement or reason |
| -------- | ------ | ---------------------- |
| `separate_async` trainer mode | Covered | Without hybrid switching |
| Standalone replica | Covered | On one node; the pool may span nodes |
| vLLM engine | Covered | With the `mp` executor |
| Full, merged weights | Covered | |
| Checkpoint engine | Covered | Any registered one except those refused below |
| SGLang rollout | Planned | |
| PD disaggregation | Planned | |
| Node failure | Planned | Taken offline, then rebuilt elsewhere |
| Quantized rollout | Planned | To be evaluated first |
| `sync`, `colocate_async`, hybrid switching | Not yet supported | Replicas share GPUs with the trainer |
| A replica that spans nodes | Not yet supported | A restart covers one node only |
| Other engines and executors | Not yet supported | |
| Unmerged LoRA | Not yet supported | |
| `naive`, `delta_sharded`, `kimi_ckpt_engine` | Not yet supported | Cannot follow a change of sync members |
| vLLM-native weight transfers | Not yet supported | No fenced communication group |

A replica fits on one node when `tensor_model_parallel_size × data_parallel_size × pipeline_model_parallel_size` is at most `rollout.n_gpus_per_node`; the pool itself may span nodes (`rollout.nnodes`). For vLLM, leave `engine_kwargs.vllm.distributed_executor_backend` unset or set it to `mp`.

A replica is always rebuilt on the node it failed on, so a replica whose node died is not rebuilt.

### Enable Fault Tolerance

```bash
trainer.v1.trainer_mode=separate_async \
actor_rollout_ref.rollout.fault_tolerance.enabled=True
```

This is all it takes. A rebuilt replica then recovers its weights at the next weight sync. To let it recover without waiting for one, add checkpoint cold start (see [Weight Recovery](#weight-recovery)).

A rebuild confirms through Ray's state API that the old actors are gone. The API is served by the head node's dashboard, and the rollout manager is not pinned to a node. On more than one node, start the head with `--dashboard-host=0.0.0.0` as in [Multinode Training](../start/multinode.rst). Where the dashboard is not reachable, detection still works, but a failed replica goes `DEAD` without being rebuilt, and training continues on the survivors.

### How a Failure Is Handled

Three components share the work:

- **Rollout manager** (`LLMServerManager`, one Ray actor per job) owns the load balancer and runs the fault supervisor. It is the only writer of load-balancer registrations.
- **Rollout client** (`LLMServerClient`, in each agent-loop worker) replays a request that hit a failed engine.
- **Weight sync** (`CheckpointEngineManager`) reaches the replicas the pool offers at each update.

Recovery of a failed replica takes five steps, numbered in the figure:

![Components and the five recovery steps](images/fault_tolerance/recovery_flow.svg)

1. **Detect.** Every `probe_interval_s`, the manager probes every replica.
2. **Convict and isolate.** The replica is removed from the load balancer and fenced out of the next weight sync.
3. **Rebuild.** The whole replica is restarted on its node. verl does not try to tell which component failed: server actors, engine processes and weight-sync workers are all replaced.
4. **Recover weights.** From the latest checkpoint if it is usable on the replica's node, otherwise from the next weight sync.
5. **Return.** The replica passes a health check and a version check, and is registered again.

The supervisor's work runs on its own asyncio tasks, so probing and rebuilding never block request routing on the manager.

### Fault Detection

Detection has a single channel: the manager polls. Clients do not report failures; they only replay. Each round checks, for every replica, the state of its Ray actors and then the engine's health (`check_health`): whether the engine process is alive, and, on vLLM >= 0.35, whether it can still run a small generation. The generation check is skipped while a weight sync has the engine paused.

| Probe result | Convicted | Latency with defaults |
| ------------ | --------- | --------------------- |
| Ray reports an actor dead (`ActorGCSDead`), or the engine is (`EngineDeadError`) | In that round | up to about 30 s |
| Anything else, such as a probe timeout | After two failed rounds | up to about 60 s |

The second rule keeps a transient failure from restarting a healthy replica: one healthy round resets the count. A conviction is final: an isolated replica is not probed again, it is rebuilt.

### Recovery

#### Replica States

![Replica states and recovery routes](images/fault_tolerance/replica_recovery.svg)

| State | Meaning |
| ----- | ------- |
| `SERVING` | Registered with the load balancer |
| `ISOLATED` | Convicted: out of the load balancer and of the weight sync, waiting to be restarted |
| `RESTARTING` | Being torn down and relaunched |
| `COLD_START` | Relaunched without weights, waiting for the next weight sync |
| `VERIFYING` | Holds weights, being checked before it is registered |
| `DEAD` | Terminal: not rebuilt again |

#### Restart

The restart runs where the replica lives and replaces all of it:

1. Shut the server actor down and verify that its engine processes exit, then kill the actor.
2. Confirm, from the replica's node, that the old server process is gone.
3. Kill the weight-sync workers and recreate them on the same GPUs and ranks.
4. Remove stale weight-transfer sockets and relaunch the server actors.

The teardown is verified, not assumed. If the old processes cannot be confirmed gone, the replica goes `DEAD` instead of relaunching on devices that may still be in use. Any other restart failure leaves it `ISOLATED`, and the next polling round retries.

Each replica has a restart budget: at most `max_restarts` restarts within a sliding one-hour window, at least 30 s apart. A replica that exhausts it goes `DEAD`.

A restart also waits for a weight sync in flight to end. The replica's workers may be inside a collective, and killing them would fail the sync for every member.

#### Weight Recovery

A rebuilt replica has no weights. There are two routes:

- **Checkpoint cold start.** Taken when `weight_source=checkpoint` and the latest checkpoint on the replica's node holds a usable weight export. The new engine loads the export and is stamped with the checkpoint's step. It passes the health check and is registered right away, and trails the trainer by up to the save interval until the next weight sync.
- **Next weight sync.** Taken in every other case: no usable export, or `weight_source=next_weight_sync`. The replica is relaunched empty (`COLD_START`) and becomes a target of the next weight sync. It is registered when that sync completes.

Checkpoint cold start needs:

- `hf_model` in `actor_rollout_ref.actor.checkpoint.save_contents`. The default `['model', 'optimizer', 'extra']` has none.
- A written `latest_checkpointed_iteration.txt`, so no `async_save`.
- `trainer.default_local_dir` as an absolute path, readable on every rollout node. With replicas on several nodes, put it on storage that they all share.

The export is checked on the replica's node before it is used: tokenizer files, a `config.json`, and a complete set of weight shards. An export that fails the check, for example one torn by a save in progress, is not used, and the replica takes the other route.

A rebuilt replica that waits for a weight sync returns to service only after a sync that included it has completed, and only if it reports exactly the version that sync installed. A replica that finished rebuilding in the middle of a sync was not a member of that sync and holds no weights; without the version check it would serve with stale ones.

### Weight Sync Under Faults

Every weight update asks the pool which replicas to reach. The pool answers after a fresh detection round, so a replica that died since the last poll is left out, and the survivors sync without waiting for its rebuild. A rebuilt replica joins the next sync as a target.

Each conviction and each change of the target set raises a *fencing generation*. The next sync then builds its communication group under a name never used before, so no replica reuses a group that still contains a dead member.

One update under fault tolerance:

| Step | Bound | On overrun |
| ---- | ----- | ---------- |
| Quiesce: pause generation, release KV cache | 120 s | The job fails |
| Build the communication group | 600 s | The job fails |
| Transfer and commit, all or nothing | 1800 s | The attempt is retried |
| Finalize | 30 s | Logged; the update still succeeds |
| Resume generation | 120 s | The job fails |

- A failed attempt is retried after a 30 s grace, with whatever replicas the pool offers then and under a new fenced name. The limit is three attempts. A failed attempt leaves every replica on its last installed version.
- A quiesce, group build or resume that overruns its bound fails the job at once. The manager cannot un-wedge a stuck worker; the job has to be restarted from a checkpoint.
- If no replica can receive the update because all are being rebuilt, the update waits for up to 30 minutes for one to recover, then fails. This wait does not count as an attempt.
- If every replica is `DEAD`, the update fails at once.

### Request Replay

A request that hits a failed engine, through an engine-death exception or an `engine_failed` receipt from the server, is not given up at once:

1. The client waits one `probe_interval_s`, doubled after each failed replay (5 s, 10 s, 20 s by default). The wait lets the manager's next poll remove the failed replica from routing.
2. It replays the same request, avoiding the server that just failed, so it is routed to a healthy replica. Tokens produced by the failed attempt are discarded, and the request starts over.
3. A request is replayed at most `max_request_replays` times, within 5 minutes. Beyond that it fails: the sample is marked as failed and the dataloader replaces it. Training is not interrupted.

A request that finds no server at all, because every replica is being rebuilt, waits the same 5 minutes for one to come back.

### When the Job Fails

Fault tolerance fails closed instead of waiting forever:

- **Every replica is `DEAD`.** The pool is marked fatal. New requests fail at once, the next weight update fails, and a trainer waiting for samples fails at its next check.
- **Every replica is unavailable (`COLD_START` or `DEAD`) for 300 s, with no weight sync in flight.** Only a trainer that is blocked waiting for samples acts on it, at its next check. A trainer that is still stepping is not affected: its next weight sync recovers those replicas.

A trainer waiting for samples keeps no clock of its own. Every 120 s it asks the manager for a verdict, and raises `RuntimeError` when there is one.

Not bounded, and known:

- A stall while every replica is `SERVING`, for example in the dataloader or the agent loop.
- A rollout manager that stops answering: each verdict read gives up after 120 s, and the trainer keeps waiting.
- A relaunch that never returns: the replica stays `RESTARTING`, which is neither probed nor counted as unavailable.

### Configuration

```yaml
actor_rollout_ref:
  rollout:
    fault_tolerance:
      enabled: false             # master switch
      weight_source: checkpoint  # checkpoint | next_weight_sync
      max_restarts: 3            # restarts per replica within a sliding 1-hour window
      probe_interval_s: 5.0      # detection polling interval (seconds)
      max_request_replays: 3     # replays per request on engine failures
```

| Parameter | Default | Description |
| --------- | ------- | ----------- |
| `enabled` | `false` | Master switch |
| `weight_source` | `checkpoint` | Where a rebuilt replica gets its weights |
| `max_restarts` | `3` | Restarts per replica within a sliding hour |
| `probe_interval_s` | `5.0` | Detection polling interval, and the first replay wait |
| `max_request_replays` | `3` | Replays per request on engine failures |

- With `enabled` on, request replay is always on, and `enable_pool` / `disable_pool` are refused for the supervised pool.
- `weight_source=checkpoint` tries a cold start from the latest checkpoint and falls back to the next weight sync. `next_weight_sync` always waits for the next weight sync.

Every other timeout in this document is an internal constant.

### Observability

Recovery can be followed in the logs of the rollout manager. The lines below are abbreviated; `<replica>` is the replica's rank and suffix.

| Log line | Meaning |
| -------- | ------- |
| `replica <replica>: probe failure <class> (round 1 of 2)` | An unproven failure. The replica is restarted only if the next round fails too |
| `replica <replica> confirmed dead (source=..., error=...)` | Convicted. Recovery is scheduled |
| `membership change re-fenced: weight-sync group generation -> N` | The set of replicas in the weight sync changed |
| `checkpoint cold start from <path> (version N)`, or `replica <replica> relaunched without a checkpoint weight source` | Which weight-recovery route was taken |
| `replica <replica> recovered via checkpoint cold start at version N`, or `replica <replica> recovered at version N (verified, registered)` | The replica is back in the load balancer |
| `rollout request <id> hit an engine failure (...); replay 1/3 in 5s` | A request is being replayed |
| `weight sync attempt 1/3 failed (...)` | A weight sync is being retried |
| `restart budget exhausted for replica <replica>`, `all rollout replicas are DEAD` | Terminal states |

### Known Limitations

- **A fault inside a weight sync, before the trainer has published.** The trainer's sending process and the other replicas' workers sit in one collective with the dead member, which user space cannot leave. The job fails closed once the backend's collective timeout expires (about 10 minutes on the verification cluster, with `HCCL_EXEC_TIMEOUT=600`), and has to be restarted from a checkpoint. After the trainer has published, a convicted replica is dropped instead, and the attempt is retried.
- **An engine that is alive but no longer generating.** Detecting it needs vLLM >= 0.35. Older versions detect dead engines only, and training waits. This detection has not been verified on a real engine yet.
- **Outside this stage.** SGLang, PD disaggregation, node failures and trainer fault tolerance are planned for later stages; see [Scope](#scope).

### Hardware Verification

Exercised end to end on Ascend NPU, on a single 8-card node and on a pair of them, with Megatron training, vLLM rollout and either the `nccl` or the `sharded_p2p` checkpoint engine:

- **Kill and rebuild.** The engine process, the server actor and the weight-sync worker were killed between two syncs. The other replicas kept serving and the job finished. The rebuilt replica returned through a checkpoint cold start and through the next weight sync.
- **Recovery time.** With Qwen3-0.6B and two TP2 replicas on a single node, a killed replica was back about 3 min 41 s after the kill with `nccl`, and about 4 min 18 s with `sharded_p2p`, through the next weight sync. Most of that was the engine restart, and the step time did not change.
- **Restart budget exhausted.** The replica went `DEAD` and was not rebuilt again, while training continued on the other replicas.

Other hardware and backend combinations are covered by unit tests only.
