# Separate Python environments for vLLM rollout

Last updated: 12/17/2026.

[RPC and runtime design discussion](https://github.com/verl-project/verl/issues/8388)

Existing single-environment jobs need no changes. Leave
`actor_rollout_ref.rollout.runtime.py_executable` unset to keep Ray's inherited
interpreter. The transfer backend determines which packages training Python needs.

## Isolate training and rollout with Ray and uv

The interpreter override requires Ray 2.43.0 or later in both environments.
Use uv to provision them before starting Ray. As described in
[Anyscale's guide to uv and Ray](https://www.anyscale.com/blog/uv-ray-pain-free-python-dependencies-in-clusters),
Ray can select a Python executable per actor. Here the job defaults to training
Python and new rollout actors override `runtime_env.py_executable`. Pass absolute
interpreter paths, preserving the venv symlinks. Commands such as `uv run` are
not accepted in the rollout setting.

On Ascend, source CANN and match Python, Ray, PyTorch, `torch_npu`, CANN and verl
versions. Install vLLM and its matching Ascend plugin in rollout Python.
The shared-device FSDP2 example with `naive` can omit both packages in training.
For dedicated NPUs with HCCL, install a compatible pair in training Python too.
Both environments need the model path. Provide training Python on every schedulable
Ray node, including dedicated rollout nodes, since helper tasks such as port
discovery inherit the job environment. Rollout nodes also need rollout Python.

Start the driver with training Python and merge these settings into a V1 recipe.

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

The server checks its interpreter on the rollout node. The timeout covers server
startup after placement and worker allocation.
Ray-managed `pip`, `uv` and `conda` installs conflict with this override.

## Device placement

| V1 trainer mode | Checkpoint worker | Transfer to vLLM |
| --- | --- | --- |
| `sync`, `colocate_async` | Existing training worker | `naive` over local IPC or shared memory |
| `separate_async` | New worker in rollout Python | `nccl` (HCCL on Ascend) to the receiver, then local IPC or shared memory |

In both cases the Ray server actor and its engine processes use rollout Python.
The replica controller and training adapter can import the server class without
loading vLLM. `RolloutReplica.get_runtime_env()` adds the interpreter to the
actor's existing options. Hybrid replicas reuse training workers unchanged.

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
    tensor_model_parallel_size: 1
    checkpoint_engine:
      backend: nccl
```

On Ascend, `nccl` selects `HCCLCheckpointEngine` with or
without an interpreter override. The sender and receiver use vLLM's
`StatelessProcessGroup` and vllm-ascend's `PyHcclCommunicator`. If the two
environments use different vLLM versions, run the transfer test below to
check the pair before training.

## Compatibility

The override supports vLLM's async server with multiprocessing. Prefill/decode
disaggregation and Ray-based vLLM executors such as `sharded_rdt` are unsupported.

Keep vLLM in training Python for FSDP `batch_invariant`, native vLLM checkpoint
backends such as `vllm_ipc` and `vllm_nccl`, and the DeepSeek V4 config fallback
when Transformers cannot load the model. Megatron MoE LoRA with shared outer
adapters can also need the vLLM registry to choose the correct weight layout.

## Reproduce the checks

Run from the repository root with the model available locally. Choose idle NPUs
and run the modes sequentially. The transfer test checks exact tensor equality
with group reuse and rebuild. The smoke script checks for two GRPO steps with
positive, finite gradient norms using synthetic prompts and deterministic scores.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TRAIN_PYTHON=/opt/verl/.venv-train/bin/python
export ROLLOUT_PYTHON=/opt/verl/.venv-rollout/bin/python
export MODEL_PATH=/models/Qwen3-0.6B

ASCEND_RT_VISIBLE_DEVICES=0,1 VERL_ROLLOUT_PYTHON="$ROLLOUT_PYTHON" \
  "$TRAIN_PYTHON" -m pytest -q -s tests/checkpoint_engine/test_hccl_split_runtime_on_npu.py

script=tests/special_npu/run_qwen3_06b_split_runtime.sh
ASCEND_RT_VISIBLE_DEVICES=0 bash "$script" sync
ASCEND_RT_VISIBLE_DEVICES=0 bash "$script" colocate_async
ASCEND_RT_VISIBLE_DEVICES=0,1 bash "$script" separate_async
```
