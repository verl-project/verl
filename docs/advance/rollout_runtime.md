# Python runtimes for rollout replicas

Last updated: 12/15/2026.

This design follows [RFC 8388](https://github.com/verl-project/verl/issues/8388).
The first step provides a Python API for choosing the interpreter of each new Ray actor,
a worker-group option, and a CPU probe. The vLLM changes below are a proposed integration.
The PPO configuration does **not** expose a rollout interpreter override yet.

## Decide by process ownership

Ray chooses an interpreter when it starts a process. A replica can reuse a trainer's devices
while running its server in another Python environment. A method executed inside a training
worker must use that worker's interpreter.

| V1 trainer mode | Replica initialization | Training worker | Rollout checkpoint worker | Server and engine children |
| --- | --- | --- | --- | --- |
| `sync`, `colocate_async` | `init_hybrid_pool` → `init_hybrid` or `init_hybrid_colocated` | Training Python | Reuses the training worker | Rollout Python |
| `separate_async` with the switch off | `init_standalone_pool` → `prepare_standalone` | Training Python | New actor in rollout Python | Rollout Python |

The first row uses `RolloutMode.HYBRID`. The similarly named `RolloutMode.COLOCATED` creates
new workers in a shared placement group, so those workers can use the override.
Reward and teacher replicas should opt in independently. When
`trainer.v1.separate_async.hybrid_rollout.enable_switch` is enabled, the trainer can create
both kinds of replicas. Resolve each separately and gate that combination on a mixed-pool test.

## Common Python interface

The backend receives a resolved mode and the effective inherited Ray runtime environment.
Resolve the plan before requesting new actors. A backend can use the same calls for
vLLM and SGLang without depending on either package.

```python
from verl.workers.config import RolloutRuntimeConfig
from verl.workers.rollout import RolloutMode, RolloutRuntimePlan

runtime = RolloutRuntimeConfig(py_executable="/opt/verl/.venv-rollout/bin/python")
job_env = {"py_executable": "/opt/verl/.venv-train/bin/python"}
plan = RolloutRuntimePlan.for_replica(
    runtime, RolloutMode.HYBRID, inherited_runtime_env=job_env
)
assert plan.worker_py_executable is None
server_env = plan.server_runtime_env({"env_vars": {"VERL_REPLICA_RANK": "0"}})
assert server_env["py_executable"] == runtime.py_executable
```

- `RolloutRuntimeConfig` accepts one absolute POSIX executable path. Preserve the venv symlink.
  The driver may have no access to a rollout node's filesystem. Validate syntax locally and
  check the executable on the target node. A missing override leaves Ray inheritance intact.
- `RolloutRuntimePlan.for_replica` accepts the dataclass, a dictionary or a Hydra
  `DictConfig`. Pass the job environment after platform defaults and user overrides are
  composed, including any parent actor overrides. Reject Ray `pip`, `conda` or `uv`
  package installation alongside an explicit interpreter. Provisioning a venv with
  the uv command line works independently of Ray's `uv` option.
- `plan.server_runtime_env(actor_env)` returns a new top-level mapping. Apply it to
  each actor's existing options, preserving platform and profiling settings. Ray handles
  inheritance of job options such as `working_dir`. Avoid copying the job environment
  into the actor options.
- Pass `worker_py_executable=plan.worker_py_executable` to `RayWorkerGroup` only when
  creating workers. Its `_create_worker` method builds a fresh environment for each rank.
  Setting the override on the shared `RayClassWithInitArgs` template earlier would lose it
  when the per-rank environment replaces that mapping. Attaching to existing handles or
  names with an override raises an error.

### Proposed PPO configuration

Start the driver in the training venv. Prepare both environments with uv at fixed paths on
their assigned nodes. Use matching Python, Ray, PyTorch, `torch_npu`, CANN and verl versions.
Install vLLM and its Ascend plugin only in the rollout venv. Source CANN before starting Ray.
Use the same settings for either placement.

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
```

Expose `runtime` in `RolloutConfig` and `rollout.yaml` when a backend consumes it.
Use a default factory, the Hydra target `verl.workers.config.RolloutRuntimeConfig` and
a null default for the executable. Regenerate trainer configs with
`scripts/generate_trainer_config.sh`. Reject unsupported backends or in-process engines
when the override is set. The trainer mode, pool sizes, scheduling and transport stay in
their existing configuration sections.

## vLLM integration on Ascend

### Place the import boundary before actor creation

`LLMServerManager` currently resolves the replica class in the manager.
`replica.py::_load_vllm` reaches `vllm_async_server.py`, which imports vLLM at module load.
Applying the override only to `vLLMHttpServer.options()` would be too late.

1. Move the controller portion of `vLLMReplica` into a module that loads without inference
   packages. Keep placement decisions there. Read node and accelerator IDs from workers,
   preserve hard node affinity, bundle indices, concurrency, actor names and the Ray namespace.
2. For a split launch, create a job-scoped, zero-CPU launcher actor on the target node
   with the server plan. Pass serializable options and config. Inside the launcher,
   import the server class, apply backend patches before engine creation and create the
   existing server actor with the same plan. Return its native handle so generation,
   pause and weight-update RPCs keep their current signatures. Keep the launcher alive
   for the server's lifetime. The default path can continue creating the server directly.
3. Preserve `ray_noset_envvars()`, `rollout_env_vars()`, device visibility, CANN paths,
   job and replica IDs. Verify the interpreter and device mapping in engine subprocesses.
   For Python subprocesses use `sys.executable`. A backend starting additional Ray workers
   must verify their inherited runtime too.

### Shared NPUs

```text
training Python                         rollout Python, same NPUs
ActorRolloutRefWorker + ServerAdapter   vLLMHttpServer + engine workers
    |----------- control RPCs ------------------>|
    |----------- local IPC or shared memory ---->|
    |<---------- completion ---------------------|
```

`ActorRolloutRefWorker.init_model` constructs a local `ServerAdapter`.
Importing the adapter currently runs `vllm/__init__.py`, including its NPU patch and
version lookup. Even importing `vllm.utils.bucketed_weight_transfer` executes the parent
initializer. Keep the adapter and sender importable with just the training dependencies.
Defer the version check and patches to the rollout process. Exercise the adapter import
with both inference packages absent before launching any model.

For the existing local `naive` update path, keep the following ordering.

1. Pause submissions, drain or abort in-flight generation using the trainer's existing
   policy and release memory before training. Keep the sleep-level decision in vLLM.
2. After the optimizer step, wake the weight buffers. The leader initiates
   `update_weights_from_ipc`. Each rank streams buckets via `BucketedWeightSender` using
   the job, replica and local rank to select the endpoint. Keep the shared-memory fallback
   for platforms without device IPC.
3. Wait for receiver completion, invalidate stale cache entries and publish the new step.
   Finish training offload and synchronize ranks before restoring KV cache and reopening
   generation. A failed rank must prevent the new version from being served.

### Dedicated NPUs

```text
training Python                  rollout Python, separate pool
checkpoint sender  -- HCCL -->   CheckpointEngineWorker  -- local IPC / SHM -->  vLLM
```

Pass the worker override when `RolloutReplica.prepare_standalone` builds its
`RayWorkerGroup`. Keep the existing placement groups and the manager's parallel startup.
The receiver runs the local adapter, so both transfer hops must finish before generation
uses the new version.

The Ascend sender still needs work. `hccl_checkpoint_engine.py` imports vLLM's
`StatelessProcessGroup`, and `stateless_init_process_group` in
`verl/utils/distributed/distributed.py` constructs a communicator from `vllm_ascend`.
Moving the annotation import alone leaves a runtime dependency.

Prototype a transport behind `checkpoint_engine.custom_backend_module` with a distinct
registration key. Use an independent rendezvous store and a matching HCCL communicator
on **both** sides. The trainer and receiver can have different default process groups,
so a subgroup of the training world cannot span them. Keep the current contract for
initialization, readiness all-reduce, bucket broadcast, completion and teardown. Preserve
sender rank 0, receiver ranks 1 through R, iterator consumption by non-senders, metadata
ordering and buffer reuse. Validate group reuse and rebuild before replacing the existing
implementation. Selecting a Python runtime should never silently change the transport.

## Verification and failure handling

Run the CPU probe from the training environment with this checkout installed or on
`PYTHONPATH`. It starts a local Ray job, uses a real CPU-only `RayWorkerGroup` for the
receiver and substitutes probe actors for the servers. It checks interpreter paths,
module discovery, environment variables and Python child processes. It loads no model.

```bash
PYTHONPATH="$PWD" /opt/verl/.venv-train/bin/python tests/workers/rollout/run_runtime_probe.py \
  --rollout-python /opt/verl/.venv-rollout/bin/python \
  --rollout-only-modules vllm vllm_ascend
```

Before enabling a backend, run these additional checks.

| Check | Expected evidence |
| --- | --- |
| Preflight before model load | On each assigned node, check executable access, actual backend imports and compatible package versions. Report node, role, PID, interpreter and visible devices. |
| Shared pool | Same device IDs in distinct processes. Repeat train and generate cycles, track peak memory, test IPC and its shared-memory fallback. |
| Dedicated pool | Disjoint device IDs. Initialize HCCL from the training venv, transfer multiple buckets and confirm receipt inside vLLM. |
| Correctness | Generate, train, synchronize, generate again. Compare log probabilities on a fixed continuation with the updated policy. Repeat after checkpoint restore and with the override unset. |
| Failure | Inject a missing executable, failed import and startup timeout. Extend `LLMServerManager._kill_launched_actors` to clean up launchers and servers, including partial launches. Release only owned workers and placement groups. Keep borrowed training handles usable. |

Start with a small FSDP2 model and tensor parallel size one. For a larger shared-pool
case, `examples/grpo_trainer/run_qwen3_8_flash_next_veomni.sh` selects VeOmni,
`colocate_async`, two nodes of eight devices and vLLM tensor parallel size four.
Running it with `--cfg job` checks Hydra composition only. A training run also requires
compatible kernels, model weights, Geo3K data and available devices.
