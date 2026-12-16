# Separate Python environments for vLLM rollout

Last updated: 12/16/2026.

[RPC and runtime design discussion](https://github.com/verl-project/verl/issues/8388)

Use `actor_rollout_ref.rollout.runtime.py_executable` to launch vLLM in a prebuilt
Python environment. The training environment can omit both `vllm` and `vllm_ascend`.
Leaving the field null preserves Ray's interpreter selection.

## Configure an Ascend job

Source CANN before starting Ray. Create the environments with uv at stable paths on
each assigned node. Use matching Python, Ray, PyTorch, `torch_npu`, CANN and verl
versions. Install vLLM and its matching Ascend plugin only in the rollout environment.
Both environments need access to the model path.

Start the driver with the training interpreter. Merge the following settings into
an existing V1 recipe. Keep the recipe's trainer mode and device allocation.

```yaml
ray_kwargs:
  ray_init:
    runtime_env:
      py_executable: /opt/verl/.venv-train/bin/python
actor_rollout_ref:
  rollout:
    name: vllm
    runtime:
      py_executable: /opt/verl/.venv-rollout/bin/python
      startup_timeout_s: 600
```

The rollout value must be a single absolute POSIX executable path. Preserve the
venv symlink. A node may have a different filesystem from the driver. Ray starts
the launcher on the target node and the launcher checks its interpreter before
importing the server class. Ray-managed `pip`, `uv` and `conda` package installs
conflict with this override. Preparing a venv with the uv CLI is supported.

### Shared NPUs

With `trainer.v1.trainer_mode=sync` or `colocate_async`, use the existing
`naive` checkpoint engine. A hybrid replica borrows the training workers.
The adapter in each worker stays in training Python. The inference server and
its engine subprocesses use rollout Python on the same devices.

```text
training Python                           rollout Python
ActorRolloutRefWorker + ServerAdapter     vLLMHttpServer + engine workers
    |----------- control RPCs -------------------->|
    |----------- local IPC or shared memory ------>|
    |<---------- completion -----------------------|
```

Before training, the existing trainer pauses generation and releases memory.
After the optimizer step, the leader starts `update_weights_from_ipc` and each
rank streams buckets through `BucketedWeightSender`. The sender uses shared
memory on platforms without device IPC. The server clears stale cache entries
and records the new step. Training offload and rank synchronization precede
restoring KV cache and resuming generation.

### Dedicated NPUs

For a standalone replica on a separate pool, configure both the pool and its
transfer backend explicitly. This example uses one training NPU and one rollout
NPU on the same host.

```yaml
trainer:
  nnodes: 1
  n_gpus_per_node: 1
  v1:
    trainer_mode: separate_async
    separate_async:
      parameter_sync_step: 1
actor_rollout_ref:
  rollout:
    nnodes: 1
    n_gpus_per_node: 1
    checkpoint_engine:
      backend: hccl_native
```

```text
training Python                   rollout Python
checkpoint sender  -- HCCL -->    CheckpointEngineWorker  -- local IPC / SHM -->  vLLM
```

The `hccl_native` backend uses a dedicated TCP store and `torch_npu` HCCL
process group on both sides. The trainer and receiver can have independent
default groups. Trainer rank 0 broadcasts weight buckets. The receiver ranks
participate in the same order, then feed the local vLLM adapter. Group reuse
and per-update teardown are supported. This backend relies on the
`torch_npu._C._distributed_c10d.ProcessGroupHCCL` binding. Verify that the
installed version provides it. The existing Ascend `nccl` configuration still
uses the vLLM Ascend communicator and requires its dependencies in the trainer.

## Backend integration

The unit of selection is a process. The common plan depends on the replica mode
after placement has been resolved.

| Replica mode | Checkpoint worker | Server |
| --- | --- | --- |
| `HYBRID` | Existing training worker, no override | Rollout interpreter |
| `STANDALONE` | New worker, rollout interpreter | Rollout interpreter |
| `COLOCATED` | New worker in a shared placement group, rollout interpreter | Rollout interpreter |

`colocate_async` uses `HYBRID`. `COLOCATED` is a separate replica API.

```python
from verl.workers.config import RolloutRuntimeConfig
from verl.workers.rollout import RolloutMode, RolloutRuntimePlan

runtime = RolloutRuntimeConfig(py_executable="/opt/verl/.venv-rollout/bin/python")
plan = RolloutRuntimePlan.for_replica(
    runtime, RolloutMode.HYBRID, inherited_runtime_env={"py_executable": "/opt/verl/.venv-train/bin/python"}
)
assert plan.worker_py_executable is None
server_env = plan.server_runtime_env({"env_vars": {"VERL_REPLICA_RANK": "0"}})
```

- Call `RolloutReplica.runtime_plan()` in the replica controller. Pass the worker
  override to `RayWorkerGroup` only for new actors. Per-rank options retain
  profiling, rank assignments and platform variables.
- Compose the server environment from the existing actor-local options. Ray
  inherits job settings such as `working_dir`. Keep hard node affinity, visibility,
  actor names and RPC concurrency.
- The split path uses a zero-CPU `RolloutServerLauncher` on each server node.
  It imports the backend in rollout Python and returns the native actor handle.
  Subsequent requests call the server directly. The replica keeps the launcher
  alive. On failed pool creation the manager kills launched servers and owners
  and preserves borrowed workers. The startup timeout covers server launch.
- Keep the replica registry and training adapter importable without inference
  packages. The worker extension applies the NPU patches before model loading.
  A training process looking up a named actor may lack the actor's Python
  signature. Use keyword arguments for those RPCs.

The override currently supports vLLM's asynchronous service with multiprocessing.
Prefill/decode disaggregation, other inference backends and Ray-based vLLM
executors are rejected. Mixed pools with the hybrid switch enabled, multi-node
placement and mismatched framework versions need separate validation.

## Reproduce the checks

Run from the repository root with the checkout on `PYTHONPATH`. Use absolute
interpreter paths and an existing local model. The CPU probe exercises the
launcher, a real Ray worker group, package visibility and Python subprocesses.

```bash
export PYTHONPATH="$PWD"
export TRAIN_PYTHON=/opt/verl/.venv-train/bin/python
export ROLLOUT_PYTHON=/opt/verl/.venv-rollout/bin/python
export MODEL_PATH=/models/Qwen3-0.6B

"$TRAIN_PYTHON" tests/workers/rollout/run_runtime_probe.py --rollout-python "$ROLLOUT_PYTHON"

ASCEND_RT_VISIBLE_DEVICES=0,1 VERL_ROLLOUT_PYTHON="$ROLLOUT_PYTHON" \
  "$TRAIN_PYTHON" -m pytest -q -s tests/checkpoint_engine/test_hccl_native_on_npu.py

script=tests/special_npu/run_qwen3_06b_split_runtime.sh
ASCEND_RT_VISIBLE_DEVICES=0 bash "$script" sync
ASCEND_RT_VISIBLE_DEVICES=0 bash "$script" colocate_async
ASCEND_RT_VISIBLE_DEVICES=0,1 bash "$script" separate_async
```

The NPU smoke test uses a synthetic prompt set and deterministic scores to
exercise two GRPO updates with FSDP2. It checks both gradient norms and retains
the trainer log in a temporary directory. Run the modes sequentially. The script
lets Ray set each worker's NPU mask so nonzero physical device IDs map to
process-local IDs. For a production evaluation, compare log probabilities on
a fixed continuation, validate checkpoint restore and monitor memory across
longer runs. The smoke test does not measure task accuracy.
