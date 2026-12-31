# SAPO (Smooth Advantage Policy Optimization)

SAPO replaces PPO's ratio clipping with a smooth, `tau`-parameterized surrogate objective.

Reference: [Revisiting Policy Gradient Methods for Large Language Models](https://arxiv.org/pdf/2511.20347).

## Canonical Scripts

| Script | Model | Infer | Train | Platform | Task |
|---------------------------------------------|--------------------|-------|-------|------------------|-----------------------------|
| `run_qwen3_8b_fsdp.sh` | Qwen3-8B | vLLM | FSDP2 | Ascend (8 NPUs) | RLVR (GSM8K + MATH) |
| `run_qwen3_30b_a3b_fsdp.sh` | Qwen3-30B-A3B-Base | vLLM | FSDP2 | NVIDIA (8 GPUs) | RLVR (DAPO-Math-17k / AIME) |
| `run_qwen3_4b_fsdp.sh` | Qwen3-4B-Instruct-2507 | vLLM | FSDP2 | Ascend 910C (16 NPUs) | RLVR (GSM8K + MATH) |
| `run_qwen3_5_27b_fsdp.sh` | Qwen3.5-27B | vLLM | FSDP2 | Ascend 910C (16 NPUs) | RLVR (GSM8K + MATH) |
| `run_qwen3_8_27b_fsdp.sh` | Qwen3.8-27B | vLLM | FSDP2 | Ascend 910C (16 NPUs) | RLVR (GSM8K + MATH) |
| `run_qwen4_35b_a3b_fsdp.sh` | Qwen4-35B-A3B (MoE) | vLLM | FSDP2 | Ascend 910C (16 NPUs) | RLVR (GSM8K + MATH) |

## Key Flags

- `actor_rollout_ref.actor.policy_loss.loss_mode=sapo`
- `actor_rollout_ref.actor.tau_pos=1.0`
- `actor_rollout_ref.actor.tau_neg=1.05`

Note: SAPO disables ratio clipping; no `clip_ratio_low/high` needed. `tau_pos`/`tau_neg`
are actor-level config keys; the two legacy NVIDIA/Ascend scripts still pass the older
`+actor_rollout_ref.actor.policy_loss.tau_*` path, which should not be used for new runs.

## Ascend 910C RLVR Scripts (16 NPUs)

The four new scripts for Qwen3-4B, Qwen3.5-27B, Qwen3.8-27B and
Qwen4-35B-A3B target a single-node 16-NPU Ascend 910C setup and run RLVR on
GSM8K + MATH with rule-based verifiable rewards:

- **Data**: `data.train_files`/`data.val_files` combine GSM8K and MATH parquet files;
  override with `GSM8K_TRAIN_FILE`, `GSM8K_TEST_FILE`, `MATH_TRAIN_FILE`, `MATH_TEST_FILE`.
- **Reward**: `compute_score` from `rlvr_reward.py` in this directory (override with
  `REWARD_FILE`). It dispatches on `data_source` and handles both GSM8K
  (`#### answer`) and MATH (`\boxed{answer}` / `Answer: ...`), returning 1.0/0.0.
- **Algorithm**: GRPO advantage estimator with fixed KL penalty in reward
  (`algorithm.use_kl_in_reward=True`, `algorithm.kl_ctrl.type=fixed`,
  `KL_COEF=0.001`); `ACTOR_LR=1e-6`, `ENTROPY_COEFF=0`.

### Model-specific defaults

| Script | Default `MODEL_PATH` | vLLM `GEN_TP` | `ALL_OFFLOAD` | `ROLLOUT_N` | Notes |
|---------------------------------------------|--------------------------|---------------|---------------|-------------|-------|
| `run_qwen3_4b_fsdp.sh` | `Qwen3/Qwen3-4B-Instruct-2507` | 2 | False | 8 | Dense, packed sequences + dynamic batching |
| `run_qwen3_5_27b_fsdp.sh` | `Qwen/Qwen3.5-27B` | 4 | True | 5 | GDN hybrid attention, MTP disabled |
| `run_qwen3_8_27b_fsdp.sh` | `Qwen/Qwen3.8-27B` | 4 | True | 5 | GDN hybrid attention, MTP disabled |
| `run_qwen4_35b_a3b_fsdp.sh` | `Qwen/Qwen4-35B-A3B` | 8 | True | 5 | MoE, MTP drafter disabled |

Common defaults unless overridden:

- **Parallel layout**: FSDP2 full shard across all 16 NPUs (`FSDP_SIZE=16`, `SP=1`),
  `trainer.device=npu`, `trainer.nnodes=1`, `trainer.n_gpus_per_node=16`.
- **Batching/lengths**: `MAX_PROMPT_LENGTH=1024`, `MAX_RESPONSE_LENGTH=2048`,
  `VLLM_MAX_MODEL_LEN=4096`, `TOTAL_EPOCHS=20`, `SAVE_FREQ=5`, `TEST_FREQ=5`.
- **Memory**: 4B runs without offload; 27B/MoE enable FSDP2 param/optimizer/policy
  offload, gradient checkpointing, and explicit per-NPU micro-batch sizes.
- **Thinking / reasoning**: 27B scripts default `ENABLE_THINKING=False`; the Qwen4
  script defaults `REASONING_EFFORT=off`. Increase `MAX_RESPONSE_LENGTH` and enable
  thinking/reasoning for long chain-of-thought RL.
- **Requirements**: Ascend NPU only (scripts check `import torch_npu`). Qwen4-35B-A3B
  also requires transformers / vLLM / vllm-ascend versions supporting `qwen4_moe`.

### Running

```bash
# e.g. Qwen3-4B on a single 16-NPU Ascend 910C node
bash examples/sapo_trainer/run_qwen3_4b_fsdp.sh

# override any knob via environment variables
MODEL_PATH=/path/to/model TRAIN_BATCH_SIZE=128 bash examples/sapo_trainer/run_qwen3_4b_fsdp.sh
```

All scripts launch in the background with `nohup`; logs go to
`${TRAIN_DIR}/logs/train.log`, checkpoints to `${TRAIN_DIR}/ckpts`, and rollout data
to `${TRAIN_DIR}/rollouts`. Extra Hydra overrides can be passed as script arguments.
