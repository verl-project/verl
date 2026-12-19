# NCCL Communicator Suspend/Resume (Megatron)

Last updated: 12/14/2026.

## Overview

In colocated (hybrid) RL training, Megatron training workers and the rollout engine (vLLM / SGLang) share the same GPUs across alternating training and rollout phases. Even after Megatron offloads model parameters and optimizer states to CPU, its warmed-up NCCL communicators (TP, PP, DP, CP, EP) retain dynamic GPU communication buffers throughout the rollout phase.

Using NCCL 2.29.7+ (`ncclCommSuspend` / `ncclCommResume`), verl can release this idle NCCL buffer memory right before rollout allocates its KV cache and reclaim it when rollout goes back to sleep. On 8xH100 (TP=2, PP=2, DP=2), this frees ~7 GB/rank for dense models and ~9.5 GB/rank for MoE models, directly increasing available KV-cache headroom during rollout (see [RFC #6266](https://github.com/verl-project/verl/issues/6266)).

## Requirements

- **NCCL >= 2.29.7** (ships in `uv.lock` and the stable vLLM/SGLang Dockerfiles via `nvidia-nccl-cu13>=2.29.7`). On older NCCL versions, the feature gracefully no-ops and logs a warning.
- **Megatron training backend** (`actor_rollout_ref.actor.strategy=megatron`). Other training backends default to a no-op.
- **Colocated / hybrid rollout mode** (`HYBRID` or `COLOCATED`). Enabling `suspend_nccl_comms=true` with pure `STANDALONE` rollout raises a `ValueError` because nothing on the training GPUs can use the freed memory.

## Usage

The feature is **off by default**. Opt in via the actor config:

```bash
python3 -m verl.trainer.main_ppo \
  --config-path=config \
  --config-name=ppo_megatron_trainer.yaml \
  actor_rollout_ref.actor.suspend_nccl_comms=true \
  ...
```

## How It Works

1. **Communicator discovery (`verl/workers/engine/megatron/utils/nccl_suspend.py`)**:
   Reflects over `megatron.core.parallel_state` `_*GROUP*` globals (excluding `_*GLOO*` and the default `WORLD` communicator), deduplicating by `ncclComm_t` handle.
2. **Same-library `dlopen` (`verl/utils/distributed/nccl_suspend.py`)**:
   Locates the exact `libnccl` shared library already mapped into the process by PyTorch via `psutil.Process().memory_maps()` before calling `ncclCommSuspend(comm, NCCL_SUSPEND_MEM)` and `ncclCommResume(comm)`.
3. **Phase-boundary orchestration**:
   - **Training -> Rollout**:
     - In `naive` colocated sync (`ActorRolloutRefWorker.update_weights`), training NCCL communicators are suspended immediately after weight gathering and CPU offload, and **before** the barrier and `rollout.resume(tags=["kv_cache"])`, so KV cache allocation runs at the lowest possible GPU memory floor.
     - In `vllm_ipc` (`CheckpointEngineManager._update_weights_vllm_native`) and coupled checkpoint-engine sync (`CheckpointEngineManager._commit_update`), training NCCL communicators are suspended right after weight-sync finalization and before KV cache restoration.
   - **Rollout -> Training**:
     - `CheckpointEngineManager.sleep_replicas` resumes the suspended training NCCL communicators right after the rollout pool/replicas finish sleeping.

Both suspend and resume operations are idempotent.

## Scope and Limitations

- **Supported**: Megatron training-side NCCL communicators in colocated / hybrid mode.
- **Not yet covered**: FSDP / TorchTitan / VeOmni training backends, rollout-side (vLLM / SGLang) NCCL communicator suspension.

## Verification

- **Multi-GPU Megatron communicator test** (verifies memory release, idempotency, post-resume collectives, and repeated cycles):

```bash
torchrun --nproc_per_node=8 tests/special_distributed/test_nccl_suspend_megatron.py
```

- **Megatron + vLLM E2E test**:

```bash
SUSPEND_NCCL_COMMS=True TOTAL_TRAIN_STEPS=2 MODEL_ID=Qwen/Qwen3-0.6B \
  bash tests/special_e2e/run_ppo_trainer_megatron.sh
```
