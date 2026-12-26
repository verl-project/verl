# V1 Async Trainer

Last updated: 12/14/2026.

The V1 trainer provides two asynchronous PPO training modes under the standard `verl.trainer.main_ppo` entry point:

- `colocate_async` runs generation and training on the same GPU pool.
- `separate_async` runs generation continuously on standalone rollout GPUs and trains on a hybrid GPU pool. The trainer GPUs run no inference engine by default; setting `trainer.v1.separate_async.hybrid_rollout.enable_switch=True` additionally colocates hybrid replicas on the training GPUs and lends them to generation between steps.

Both modes use the V1 `TransferQueue`, the streaming dataloader actor, and the partial rollout client. This guide explains their execution model, configuration, and tuning.

## Choose a Trainer Mode

Set the mode with `trainer.v1.trainer_mode`.


| Mode                         | Rollout resources                                                  | Typical use                                                                                   |
| ---------------------------- | ------------------------------------------------------------------ | --------------------------------------------------------------------------------------------- |
| `sync`                       | Hybrid rollout replicas colocated with the trainer                 | Baseline PPO and workloads where strict synchronization is preferred                          |
| `colocate_async`             | Hybrid rollout replicas colocated with the trainer                 | Use watermark refill + partial rollout to accelerate.                                         |
| `separate_async`             | Standalone rollout replicas only                                   | Trainer GPUs never run an inference engine; separate resources without switch and offload costs. |
| `separate_async` with switch | Standalone rollout replicas plus hybrid trainer replicas           | Reduce trainer idle time when it's hard to set a perfect rollouter-trainer ratio.             |


`colocate_async` and `separate_async` both enable partial-rollout through `FullyAsyncLLMServerClient`. If generation is aborted during a mode transition, completed tokens are retained and the remaining generation is retried. A resumed trajectory can therefore span multiple model versions.

![v1_trainer_timeline](images/v1_trainer/v1_trainer.svg)

### Suspend idle NCCL communicators on shared GPUs

Set `trainer.enable_comm_suspend=True` to release NCCL's dynamic GPU buffers during
the other engine's active phase. The default is off. This applies to NVIDIA GPUs
in `sync` and `colocate_async` with `actor_rollout_ref.rollout.free_cache_engine=True`.
The switch leaves separate pools, dynamic borrowing, disaggregated prefill/decode
and weight-transfer communicators unchanged.

| Engine | Communicators |
| --- | --- |
| FSDP, VeOmni | Initialized groups from the actor and colocated reference meshes, including a mesh using WORLD |
| Megatron | Initialized model-parallel collective groups from Megatron Core |
| vLLM | Native `enable_nccl_comm_suspend` with sleep mode and `naive` or `vllm_ipc`. Explicit engine options take precedence. |

With SGLang and `naive`, only training groups can suspend. SGLang keeps its
existing memory management and its NCCL communicators stay active.

Training communicator suspension requires PyTorch 2.12 or later with NCCL
`suspend`, `resume` and `memory_stats` support, Gloo, and NCCL 2.29.7 or later.
verl uses `torch.distributed.get_backend_impl` when available and falls back to
`ProcessGroup._get_backend` on PyTorch 2.12 and 2.13.
Leave cuMem and the NCCL memory manager enabled.
Use a vLLM build with native suspend support (0.30+). Unsupported or cold groups stay
active. The trainer never warms up a communicator solely to suspend it.

Training groups can sleep during rollout initialization. In each step the trainer
finishes weight export and offload before suspending its groups, then restores the
rollout KV cache. The trainer resumes its groups only after rollout sleeps. Separate
CPU collectives check group membership and propagate transition failures. Restart
the workers after a failed transition.

Set `VERL_LOGGING_LEVEL=INFO` and check `comm_suspend` events for both directions.
`suspendable_bytes` measures NCCL buffers, and other allocations can affect the
change in free GPU memory. Compare step time and peak memory with the switch off
on the same workload before increasing the cache budget.

## The V1 Training Loop

Choose how optimizer mini-batches are formed with `trainer.v1.mini_batch_mode`:

- `fixed_trajectory` (default) uses `M = ppo_mini_batch_size * actor_rollout_ref.rollout.n`
  trajectories per optimizer update, and a UID may cross a boundary. Each role pads
  only to its own multiple of `M`. For `T` materialized trajectories that role performs
  `ceil(T / M)` updates per PPO epoch. For example, with 14 trajectories, actor `M=4`
  and critic `M=6`, the actor dispatches 16 rows and the critic dispatches 18.
- `fixed_sample` treats `ppo_mini_batch_size` as a source-prompt/UID sample count. All
  trajectories from one UID stay in the same mini-batch, so trajectory counts vary. If
  `R` sampled UID groups materialize at least one trajectory, the actor performs
  `ceil(R / ppo_mini_batch_size)` optimizer updates per PPO epoch.

The controller keeps the original trajectory keys for advantage computation, KL control
and metrics. It balances each inference batch for its own DP mesh and each update
window independently using equal-size Karmarkar–Karp (KK) partitions. Actor and
critic can use different DP sizes, mini-batch sizes and shuffle settings.

The driver estimates each trajectory's cost from the executing model's FLOPs
estimator in the `FlopsCounter` registry. Actor and reference share the actor
model config; critic uses its own. The driver evaluates each distinct length
once without querying accelerator throughput. Unregistered or incomplete models
use the hidden-size/full-attention-ratio fallback; callers without a model config
retain the legacy workload formula.

`fixed_sample` shuffles whole UID groups independently each epoch. For multiple
shuffled `fixed_trajectory` epochs, the driver reproduces the rank-seeded
DataLoader membership, then redistributes each resulting optimizer mini-batch.
Only multiple shuffled epochs require a separate dispatch per epoch.

All engines receive ordinary equal DP shards. Each worker consumes consecutive
windows with the driver's row counts, then its engine splits the local rows into
micro-batches using its existing token budget, alignment and ordering logic.

Inference and `fixed_sample` windows get temporary zero-loss padding for their
role's row constraints. Static batching requires a multiple of
`DP * force_group_size * micro_batch_size_per_gpu * VPP_micro_batch_divisor`.
For example, 10 rows with DP=2, static micro-batch size=2, and VPP divisor=2 pad
to 16, giving four micro-batches per rank. The divisor is 1 without virtual
pipelining. Dynamic Megatron VPP rounds variable-sized windows to a multiple of
`DP * force_group_size * VPP_micro_batch_divisor`; the engine checks token
budgets and actual micro-batch counts. `fixed_trajectory` preserves its configured
window size, rejects incompatible row constraints, and pads only the tail
(before shuffle, if enabled). Sequence-normalized losses use real global
trajectory counts for each optimizer update.

KK balancing is independent of the loss function. As with existing dynamic
batching, losses using local means, token selection, or importance-weight
normalization can depend on micro-batch membership. For algorithms such as
`kl-conv` and `clip-conv`, gradients depend on micro-batch partitioning.

The built-in sync sampler can keep failed prompt groups that produced no trajectories by setting
`trainer.v1.sampler.sync_refill_failed_groups=false`. Under `fixed_sample`, only
materialized UID groups are trained and the final sample mini-batch may be smaller.
Setting the option to `true` replaces empty failed groups and preserves the
configured sample count at the cost of additional synchronous rollout work. Under
`fixed_trajectory`, failures and multi-output expansion instead change the materialized
trajectory count; refilling empty groups does not guarantee a fixed optimizer
step count when prompts emit different numbers of trajectories.

Each global step consumes `data.train_batch_size` samples. For `sync` and `colocate_async`,
`parameter_sync_step=1`. `separate_async` streams `ppo_mini_batch_size` source prompts through the
controller at a time and overlaps rollout with training. Its configuration enforces:

```text
data.train_batch_size
  = trainer.v1.separate_async.parameter_sync_step
    × actor_rollout_ref.actor.ppo_mini_batch_size
```

More generally, the controller divides a global step into `parameter_sync_step` local updates:

```text
local batch size
  = data.train_batch_size / parameter_sync_step
```

For example, a train batch of 64 with a PPO mini-batch of 16 requires `parameter_sync_step=4`.
With `fixed_sample`, each local update normally corresponds to one sample-count optimizer update
per PPO epoch. With `fixed_trajectory`, variable-output expansion can produce more than one
trajectory-count optimizer update inside that local batch; parameter synchronization still follows
`parameter_sync_step`. When `ppo_epochs > 1`, each local batch completes all PPO epochs before the
next local batch is processed (e.g., `batch1 × 3, batch2 × 3, ...`), and non-divisible local
batches may be padded to the required multiple.

## Partial Rollout and Staleness

Partial rollout is part of the V1 async client behavior rather than a V1 configuration switch. When a request is aborted:

1. Tokens and log probabilities produced before the abort are retained.
2. The client retries the unfinished trajectory through the load balancer.
3. The resumed request may run with a newer model version.
4. The KV cache is reconstructed for the retained prefix before decoding continues.

This avoids dropping long-running trajectories during rollout/trainer transitions, at the cost of extra prefill work and within-trajectory policy-version changes.

### Off-policy control

The V1 sampler controls staleness in model-version units:


| Parameter                                     | Default | Meaning                                                                                                                                                                                                                                                                                    |
| --------------------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `trainer.v1.sampler.max_off_policy_threshold` | `8`     | Maximum model versions from prompt dispatch to being trained before staleness handling is triggered. `null` disables off-policy version control entirely: no samples are dropped or awaited for staleness                                                                                  |
| `trainer.v1.sampler.max_off_policy_strategy`  | `drop`  | `drop` evicts stale finished prompt groups as a whole; `wait` blocks for threshold-reaching in-flight groups instead of dropping them and requires a threshold of at least `2`, because watermark refill always keeps prompts in flight. Ignored when `max_off_policy_threshold` is `null` |
| `trainer.v1.sampler.poll_interval`            | `2.0`   | Seconds between TransferQueue polls while waiting for rollouts. Short steps (fast generation, small models) gain from a shorter interval such as `0.1`; `separate_async` counts a step as idle when its sample wait exceeds one poll interval                                              |


Monitor both forms of off-policy behavior:

- `training/off_policy/trajectory_spans/*`: number of model versions used within one trajectory. `1` means that the trajectory was generated entirely with one version.
- `training/off_policy/trajectory_staleness/*`: gap between the newest version used by a trajectory and the current training version.
- `training/off_policy/trajectory_staleness_worst/*`: gap between the oldest version used by a trajectory and the current training version.



### Prompt refilling and checkpoint recovery

TransferQueue is the replay storage, and `StreamingDataloaderAsync` owns its control plane: it registers submitted prompts, polls prompt/session metadata, evicts terminal groups, reissues in-flight prompts on restore, and checkpoints TransferQueue state. The key and tag protocol shared with AgentLoop workers and the trainer lives in `verl/trainer/ppo/v1/tq_schema.py`. Each coordinator pass runs one non-blocking `poll_once(global_steps, partition_id, target_count)` and, once a request is ready, `materialize_sampleable(...)`. 

On each pass the coordinator synchronizes TransferQueue metadata and classifies terminal groups. A training group is evicted when any of the following applies:

- Its prompt age exceeds `max_off_policy_threshold` while `max_off_policy_strategy=drop`.
- It is removed by the configured DAPO group filter.
- Its rollout finishes with `failure`.

The reasons are unioned before eviction, so a group matching multiple conditions is removed only once. Terminal-group eviction does not create refill credit: its sessions already released their in-flight slots as they completed.

The coordinator continuously dispatches new prompts as session slots become free. Session-watermark refill applies to the training partition; validation does not dispatch replacement prompts.

With `max_off_policy_strategy=wait`, stale groups are not evicted. Instead, sampling blocks when an in-flight prompt reaches the threshold, allowing it to finish and remain trainable. DAPO-filtered and failed terminal groups are still evicted normally.

With `max_off_policy_threshold=null` (set via `trainer.v1.sampler.max_off_policy_threshold=null`), off-policy version control is disabled entirely: no samples are dropped or awaited for staleness.

When async trainer saves a checkpoint, pending and running groups have already consumed dataloader entries, so their missing sessions are reissued from saved prompts during `load_checkpoint` recovery. Finished sessions and their trajectories are preserved, even inside a partially completed group. During recovery, finished sessions are renumbered into the tail of each group, including their markers, trajectory keys and session ID fields. Partial writes from unfinished sessions are cleared. The empty prefix is regenerated using the existing per-prompt `__rollout_n__` override; the configured training group size is unchanged. A group becomes sampleable only after all its sessions finish. Normal watermark refill starts after recovery dispatch and counts only unfinished sessions, including those in pending groups.

### StreamingDataloader actor

![v1_streaming_dataloader_flow](images/v1_trainer/v1_streaming_dataloader_flow.svg)

All V1 trainer modes run rollout data iteration and replay sampling in a CPU Ray actor:

```yaml
trainer:
  v1:
    colocate_async:
      watermark_batches: 2
    separate_async:
      watermark_batches: 2
      max_outstanding_batches: 4
```

The actor owns the train `StatefulDataLoader`, the TransferQueue replay control plane, and `AgentLoopManagerTQ`. `sync` uses `StreamingDataloader`, which dispatches prompts on demand inside `sample()`, polls directly until the batch (plus any DAPO/failure replacements) is ready, and leaves nothing in flight once fulfilled. Both async modes use its `StreamingDataloaderAsync` subclass, which runs a single-concurrency asyncio background coordinator to keep the session watermark in flight between requests.

Custom samplers (`trainer.v1.sampler.custom_sampler`) subclass `StreamingDataloader` for `sync` or `StreamingDataloaderAsync` for async modes. They override sampling hooks such as `_terminal_eviction_reasons` and `_select_prompt_uids` (async subclasses may also override `poll_once` and `materialize_sampleable`), keeping the coordinator-owned watermark contract.

Trainer code uses these actor methods:

- `sample` submits a request and blocks on its future until the coordinator can return enough prompt groups.
- `save_checkpoint` saves the dataloader cursor and, in async modes, a TransferQueue snapshot while the coordinator is paused.
- `load_checkpoint` restores both before the coordinator resumes normal operation.
- Separate Async only: `count_sampleable` and `wait_sampleable` report or wait for sampleable train groups without consuming them. `separate_async` uses them to decide when lent Hybrid GPUs return to training. Each is served by a regular coordinator pass, so it also applies that pass's evictions; `count_sampleable` leaves accrued eviction metrics for the next `sample` or `wait_sampleable`.

Model and optimizer checkpointing remain in the trainer. The latest-checkpoint marker is updated only after both the model save and the actor's dataloader/TransferQueue save succeed.
Sync checkpoints contain only `data.pt`. Async checkpoints additionally contain the TransferQueue snapshot and reissue only unfinished sessions of pending/running prompts. Async restore requires `data.pt` to keep the dataloader cursor consistent with restored TransferQueue state.
The actor is hard-affined to the TaskRunner node so local datasets, `data.pt`, and the latest-checkpoint marker share the same filesystem view.
`skip.rollout_tq` replays cached train batches directly from the actor's `sample` boundary. Sync mode permits arbitrary cache steps; async modes require a fully cached or fully uncached contiguous prefix from the current fresh-training start, because streaming prefetch does not preserve a step-to-prompt correspondence.

The async coordinator runs a pass on each `sample`, `count_sampleable`, `wait_sampleable`, or `load_checkpoint` call, and every `poll_interval`. A pass syncs TransferQueue metadata, evicts terminal groups, serves the pending request once enough groups are sampleable (otherwise the request waits for a later pass), and then refills prompts. Refill starts once `load_checkpoint` has restored train state, and a validation request pauses it until the next train request.

Async rollout concurrency is measured in unfinished session slots:

```text
pending_slots = pending_prompt_count * rollout.n
running_slots = sum(rollout.n - completed_entries for running prompts)
watermark_sessions = watermark_batches * train_batch_size * default_rollout.n
free_slots = max(0, watermark_sessions - pending_slots - running_slots)
outstanding_groups = pending + running + finished/failed groups awaiting sampling
admission = max(0, max_outstanding_batches * train_batch_size - outstanding_groups)  # separate_async only
num_prompts = min(floor(free_slots / rollout.n), admission)
```

Each session creates one metadata-only `{uid}_{session_id}` entry with `status=running`, then updates it after all trajectory writes settle; `finished` and `failure` session statuses both release one slot. Finished and failed prompt groups occupy no rollout slots, but in `separate_async` they still count toward `max_outstanding_batches` until they are sampled or evicted. Async trainers require a fixed train `rollout.n` and fetch one prompt per dataloader call (other `data.gen_batch_size` values are overridden to `1`), so refill dispatches whole prompt groups.

`colocate_async` has no outstanding cap: generation runs only while the trainer blocks in `sample`, so rollout can never outpace training. Groups left unconsumed after a sample are the ones that finished within the final poll interval, fewer than one watermark, so unconsumed groups won't grow endlessly.

In `separate_async` the two limits govern different regimes. Prompt staleness (steps from dispatch to training) is roughly the number of unconsumed groups divided by `train_batch_size`:

- When rollout is slower than training, groups are sampled as soon as they finish, the watermark binds, and staleness stays near `watermark_batches`.
- When rollout outpaces training, finished groups wait for the trainer. Without a cap they would accumulate indefinitely, growing staleness and TransferQueue memory and, under `drop`, wasting generation on groups that are later evicted. The cap holds the unconsumed groups near `max_outstanding_batches` batches, so staleness settles near that value while leaving capacity for a full training batch.

Keep `max_outstanding_batches` at least `max(1, watermark_batches)` (enforced), so sampling and hybrid switching can wait for a full training batch without exhausting capacity and preferably one batch above it, so groups waiting for a full batch do not reduce rollout concurrency. Keep it at most `max_off_policy_threshold - 1` so steady-state staleness stays within the off-policy threshold (a warning is logged otherwise). Set it to `null` to disable the cap.

Each coordinator pass synchronizes TransferQueue metadata once and reuses that snapshot for request handling and refill.

`watermark_batches` replaces the old warmup-batch setting: it defines the steady-state in-flight session target rather than a one-time startup submission.
At comparable average concurrency (`watermark_batches` is roughly the old `num_warmup_batches + 0.5` under uniform completion timing), continuous refill keeps `trajectory_staleness` similar while mean `trajectory_spans` and `trajectory_staleness_worst` can be about `0.5` model versions higher.

Trajectory tensors remain in TransferQueue and do not cross the actor boundary. Validation keeps its dataloader in the trainer but sends each validation batch through the actor's `sample` method, so the actor remains the sole owner of `AgentLoopManagerTQ`.

### Separate Async training Granularity and Decoupled PPO

`separate_async` uses a mini-batch training granularity, trying to overlap rollout and training in the same step. When a mini-batch is samplable, it is trained at once. This advances the timing of `update_weights` and reduces staleness.

When `separate_async` recomputes old log probabilities, actor weights may change between controller-level mini-batches. To keep the same `pi_old` for the entire `parameter_sync_step` cycle, the first mini-batch copies `pi_old` to CPU and computes with the weights already on GPU. Before each later mini-batch, the trainer:

1. Copies the current updated weights to CPU.
2. Restores `pi_old` to GPU and computes old log probabilities.
3. Restores the current weights to GPU and clears their temporary CPU copy.

For `N` mini-batches, this results in `N` `save_model_to_cpu` calls and `2 * (N - 1)` `restore_model_from_cpu` calls. The old-policy weights themselves are saved once and restored `N - 1` times; the remaining calls preserve the current weights around old-log-probability computation. For example, four mini-batches make four save calls and six restore calls, of which one save and three restores transfer `pi_old`.

These transfers and old log prob computings are skipped when `algorithm.rollout_correction.bypass_mode=True`.


## Separate Async Step Switching (experimental)

Enable step switching with:

```bash
trainer.v1.separate_async.hybrid_rollout.enable_switch=True
```

`enable_switch` also *creates* the hybrid replicas: without it, no inference engine exists on the training GPUs at all, so warmup and validation generation are served by the standalone pool alone.

The switch addresses a specific idle window: after a PPO step finishes, the trainer may have to wait for standalone rollout to produce enough sampleable groups for the next step. During that window, the trainer's hybrid replicas can join rollout generation next to the standalone pool and help generate samples.

![separate_async_switch_timeline](images/v1_trainer/sepa_switch.svg)

The upper timeline shows `separate_async` without switching; the lower timeline shows hybrid GPUs joining rollout during idle windows when switching is enabled.

### Switch to trainer threshold

The trainer converts `switch_threshold_ratio` into a number of sampleable groups:

```text
target = round(switch_threshold_ratio × train_batch_size)
threshold = clamp(target, one_mini_batch, train_batch_size)
```

`switch_threshold_ratio` defines the target number of prompt groups ready for sampling before switching to trainer. At the end of a step, if the next step's buffer already meets the target or is expected to reach it soon without hybrid assistance (that is, the estimated benefit of lending does not exceed the measured switch cost), the hybrid replicas remain in trainer mode. If the buffer is below the target and switch is enabled, the hybrid replicas enter rollout mode and switch back to trainer mode once the target is reached. The one-mini-batch floor guarantees that at least one mini-batch is ready to train immediately.

### Adaptive threshold

Since the sample-length distribution can evolve throughout RL training, the resource balance required by rollout and training can shift over time. The switch threshold therefore adapts to observed trainer idle time instead of assuming a fixed optimal resource split.

With `adaptive_switch_threshold=True`, the threshold ratio reacts to observed sample wait. A step is idle when its total sample wait exceeds `trainer.v1.sampler.poll_interval` (default 2 s), the streaming dataloader's TransferQueue poll period:

- After `switch_threshold_release_steps` consecutive idle steps, increase the ratio by `switch_threshold_step_up`, capped at `1.0`.
- After `switch_threshold_release_steps` consecutive non-idle steps, decrease the ratio by `switch_threshold_step_down`, floored at `1 / parameter_sync_step`.

The release interval applies in both directions and prevents noisy steps from changing the threshold.

### Switch configuration

All settings under `trainer.v1.separate_async.hybrid_rollout` are ignored unless `enable_switch=True`, but `switch_threshold_ratio` and `switch_cost_window_size` are always validated.


| Parameter                        | Default | Description                                                                          |
| -------------------------------- | ------- | ------------------------------------------------------------------------------------ |
| `enable_switch`                  | `false` | Allow hybrid trainer replicas to help rollout between steps                          |
| `switch_threshold_ratio`         | `0.4`   | Target sampleable fraction before hybrid replicas are reclaimed; must be in `(0, 1]` |
| `adaptive_switch_threshold`      | `true`  | Adapt the reclaim threshold from observed trainer idle time                          |
| `switch_threshold_step_up`       | `0.05`  | Ratio increase after sustained idle                                                  |
| `switch_threshold_step_down`     | `0.03`  | Ratio decrease after sustained calm                                                  |
| `switch_threshold_release_steps` | `2`     | Consecutive idle or calm steps required before adjustment                            |
| `switch_cost_window_size`        | `3`     | Number of recent transition costs used by the decision                               |


Temporarily, step switching cannot be combined with rollout PD disaggregation.

## Separate Async without Hybrid Replicas (default)

`separate_async` creates no rollout replicas on the training GPUs unless `trainer.v1.separate_async.hybrid_rollout.enable_switch=True`:

- No inference engine is initialized on the training GPUs; rollout (including warmup and validation) is served exclusively by the standalone rollout pool.
- The mode-switch hooks (`switch_to_rollout` / `switch_to_trainer`) and load-balancer updates are no-ops.

Without hybrid replicas, warmup takes longer (standalone pool only) and validation runs on the standalone pool while it keeps producing training data. In exchange, every training step avoids the colocated engine's costs: no engine init, no startup weight sync, and no `param_offload` / `optimizer_offload` or GPU headroom reserved for replica wake-ups.

Without hybrid replicas, the standalone rollout replicas also start while the trainer workers load their models (after the placement groups of the trainer, reward model and teacher pools are reserved), instead of after the trainer is ready. Set `trainer.v1.separate_async.parallel_rollout_init=False` to start them after the trainer workers. With `enable_switch=True` they start while the hybrid replicas are created and the checkpoint loads.

## Configuration

### Colocate async

Add the following overrides to an existing V1 PPO launch:

```bash
trainer.v1.trainer_mode=colocate_async \
trainer.v1.colocate_async.watermark_batches=2
```

Watermark refill starts generation before the first training step, reducing the initial empty-buffer wait. Fractional values are supported: the target is rounded to a whole number of sessions, and refill submits whole prompt groups only.

### Separate async

The following example uses two trainer nodes and two standalone rollout nodes:

```bash
trainer.v1.trainer_mode=separate_async \
trainer.nnodes=2 \
trainer.n_gpus_per_node=8 \
actor_rollout_ref.rollout.nnodes=2 \
actor_rollout_ref.rollout.n_gpus_per_node=8 \
actor_rollout_ref.rollout.checkpoint_engine.backend=nccl \
data.train_batch_size=64 \
actor_rollout_ref.actor.ppo_mini_batch_size=16 \
trainer.v1.separate_async.parameter_sync_step=4 \
trainer.v1.separate_async.watermark_batches=2
```

`watermark_batches` also accepts fractional values (see [colocate async](#colocate-async)).

Hybrid replicas use `actor_rollout_ref.rollout.gpu_memory_utilization`. To give dedicated standalone rollout GPUs a different memory budget, set the existing `standalone_gpu_memory_utilization` override:

```bash
actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
actor_rollout_ref.rollout.standalone_gpu_memory_utilization=0.85
```

Choose both fractions for the memory available on their respective GPU pools. By default, `standalone_gpu_memory_utilization` follows `gpu_memory_utilization`. Setting it to `null` also falls back to `gpu_memory_utilization`. The override applies whether or not hybrid replicas are enabled, and does not change the trainer's or hybrid replicas' configuration.

`separate_async` requires a non-`naive` checkpoint-engine backend such as `nccl`, `nixl`, or `mooncake` for standalone rollout weight synchronization.

To enable step switching, add:

```bash
trainer.v1.separate_async.hybrid_rollout.enable_switch=True \
trainer.v1.separate_async.hybrid_rollout.adaptive_switch_threshold=True
```

## Observability and Tuning

Start with the following timing metrics:

- `timing_s/gen`: trainer time spent sampling trainable mini-batches, summed over the step. In `separate_async`, this is idle time for the training GPUs; enabling switching lets hybrid replicas generate during part of that wait. In `colocate_async`, it also includes aborting and sleeping rollout replicas.
- `timing_s/update_actor`: actor update time.
- `timing_s/update_weights`: weight synchronization time; in `separate_async` it covers the standalone rollout replicas.
- `timing_s/switch_wait`: time during which lent hybrid replicas help fill the switch-to-trainer threshold. (It is not idle.)
- `timing_s/switch_to_rollout`: trainer-to-rollout transition time, including load-balancer registration, sticky-cache clearing, hybrid weight update, and generation resume.
- `timing_s/switch_to_trainer`: rollout-to-trainer transition time, including load-balancer removal, request abort, and hybrid replica sleep.

When switching is enabled, inspect:

- `separate_async/switch/threshold_ratio`
- `separate_async/switch/wait_samples`
- `separate_async/switch/idle`
- `separate_async/decision/sampleable_count`
- `separate_async/decision/remaining`
- `separate_async/decision/per_sample_time_seconds`
- `separate_async/decision/effective_switch_cost_seconds`
- `separate_async/decision/should_switch_to_rollout`

Practical tuning order:

1. Balance trainer and standalone rollout resources before enabling switching.
2. Set `parameter_sync_step` from the required batch-size invariant.
3. Choose `max_off_policy_threshold` and `drop` or `wait` from the workload's policy-lag tolerance.
4. Enable switching when `timing_s/gen` shows sustained trainer idle time.

## Checkpoint and Validation Behavior

When the installed TransferQueue supports checkpointing, V1 async checkpoints persist its state alongside model and dataloader state. Finished sessions are restored directly. Only unfinished sessions of pending and running prompts are cleared and reissued after resume, preserving completed siblings after packing them into the tail of each group.

Validation shares the same AgentLoop and rollout server pool with unfinished training trajectories. Existing partial trajectories continue running, but the coordinator pauses train polling and refill from the first validation request until the next train request. `timing_s/testing` therefore still includes contention from pre-existing train trajectories without dispatching additional train prompts.

In `separate_async` with `enable_switch=True`, validation makes hybrid replicas available for rollout if they are currently in trainer mode. Without it there are no hybrid replicas and validation is served by the standalone pool.

## Benchmark

### V1 trainer all modes

The three modes were compared over their first 150 steps with the same four-node budget. `sync` and `colocate_async` used all four nodes as hybrid resources, while `separate_async` used two hybrid trainer nodes and two standalone rollout nodes.

- Qwen3.5-35B-A3B with Megatron training (TP2 PP2 CP2 EP4) and vLLM rollout (TP4).
- `train_batch_size=64`, `ppo_mini_batch_size=16`, and `parameter_sync_step=4`.
- DAPO-Math-17k, max_prompt_length=2048, max_response_length=32768
- Decoupled PPO enabled


| Mode             | Resource split          | 150-step training time | Aggregate tokens/s | Mean response length |
| ---------------- | ----------------------- | ---------------------- | ------------------ | -------------------- |
| `sync`           | 4 hybrid                | 22.79 h                | 12,053             | 12,720               |
| `colocate_async` | 4 hybrid                | 14.72 h (-35.4%)       | 18,852 (+56.4%)    | 12,854               |
| `separate_async` | 2 hybrid + 2 standalone | 14.10 h (-38.1%)       | 18,829 (+56.2%)    | 12,288               |


![v1_modes_quality_step](images/v1_trainer/v1_modes_quality_step.png)

![v1_modes_timing_components](images/v1_trainer/v1_modes_timing_components.png)

![v1_modes_offpolicy](images/v1_trainer/v1_modes_offpolicy.png)

![v1_modes_policy_alignment](images/v1_trainer/v1_modes_policy_alignment.png)

### Separate_async switching

The step switch was evaluated for the first 100 steps of two otherwise identical runs:

- 3 × 8 H100 GPUs: two trainer/hybrid nodes and one standalone rollout node.
- Qwen3.5-35B-A3B with Megatron training (TP2 PP2 CP2 EP8) and vLLM rollout (TP4).
- `train_batch_size=64`, `ppo_mini_batch_size=16`, and `parameter_sync_step=4`.
- DAPO-Math-17k, max_prompt_length=2048, max_response_length=32768
- Decoupled PPO disabled


| Mode        | Resource split          | 100-step training time | Aggregate tokens/s | Mean response length | Mean reward |
| ----------- | ----------------------- | ---------------------- | ------------------ | -------------------- | ----------- |
| `no-switch` | 2 hybrid + 1 standalone | 13.15 h                | 14,604             | 13,343               | 0.7755      |
| `switch`    | 2 hybrid + 1 standalone | 11.79 h (-10.3%)       | 16,445 (+12.6%)    | 13,478               | 0.7762      |

![switch_quality_step](images/v1_trainer/switch_quality_step.png)

![switch_timing_components](images/v1_trainer/switch_timing_components.png)

![switch_offpolicy](images/v1_trainer/switch_offpolicy.png)
