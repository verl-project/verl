# MXFP8 RL on AMD ROCm

Last updated: 12/14/2026

AMD Instinct MI350 / MI355 (gfx950) decode the OCP MXFP8 format natively: E4M3 elements with one E8M0 scale per
32-element block. This page records running the [MXFP8 RL](mxfp8.md) recipe, Transformer Engine's MXFP8 training
recipe with an MXFP8 rollout, on gfx950, model by model. The rollout quantization interface is described in
[Low-Precision Rollout and Quantization-Aware Training](qat.md).

## Requirements

- AMD Instinct MI350 / MI355 (gfx950)
- The `docker/rocm/Dockerfile.rocm103` image (ROCm 10.3, built on `rocm/primus:v26.10` with vLLM 0.34), with the vLLM
  patches in `docker/rocm/patches/` applied as the Dockerfile describes
- `NVTE_ROCM_ENABLE_MXFP8=1`

## Configuration

The same as on Blackwell (see [MXFP8 RL](mxfp8.md#configuration)), plus the ROCm Megatron attention backend:

```yaml
actor_rollout_ref.actor.megatron.override_transformer_config:
  fp8: "e4m3"
  fp8_recipe: "mxfp8"
  attention_backend: fused   # the image exports NVTE_FLASH_ATTN=0 / NVTE_FUSED_ATTN=1

actor_rollout_ref.rollout.quantization:
  linear: MXFP8
  moe: MXFP8
```

With the Transformer Engine in the `docker/rocm/Dockerfile.rocm103` image, an MXFP8 GEMM whose shape HipKittens does
not cover falls back to a kernel that rocRoller generates on the CPU at run time, minutes per kernel. verl pads each
expert's tokens for MXFP8 on ROCm (`moe_router_padding_for_fp8=True`), and the example script sets the remaining
options (below); its header lists the shape rules.

## Rollout

The rollout runs vLLM with AITER enabled: `VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1`. The example script runs
one vLLM engine per GPU (`tensor_model_parallel_size=1`, `gpu_memory_utilization=0.6`) with AITER's unified attention
(`engine_kwargs.vllm.attention_backend=ROCM_AITER_UNIFIED_ATTN`).

## Example: Qwen3-30B-A3B on DAPO-Math-17k

`examples/mxfp8/run_qwen3_30b_a3b_megatron_rocm.sh` is the ROCm version of the
[Blackwell example](mxfp8.md#example-qwen3-30b-a3b-on-dapo-math-17k) for one 4×MI355X node: GRPO on Qwen3-30B-A3B
(MoE, 128 experts, top-8) with DAPO-Math-17k, MXFP8 end to end, experts included; `PRECISION=bf16` runs the same job
in BF16. The task settings are the upstream ones: 64 prompts × 8 responses per step, prompts and responses up to 1024
and 8192 tokens, dynamic batching at 20,480 tokens per GPU, learning rate 1e-6, KL loss 0.001 (`low_var_kl`), no
validation set. The script reads DAPO-Math-17k in verl's format from `TRAIN_FILE`.

```bash
export VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1   # rollout MoE on AITER, as in the results below
export RAY_worker_niceness=0                             # Ray workers at normal CPU priority, as in the results below
COMMON=(SEED=42 TOTAL_TRAINING_STEPS=50 MODEL_PATH=Qwen/Qwen3-30B-A3B TRAIN_FILE=$HOME/data/dapo-math-17k/train.parquet)
env "${COMMON[@]}" PRECISION=mxfp8 bash examples/mxfp8/run_qwen3_30b_a3b_megatron_rocm.sh
env "${COMMON[@]}" PRECISION=bf16 bash examples/mxfp8/run_qwen3_30b_a3b_megatron_rocm.sh
```

`SEED` fixes the data order so steps pair across runs. The script's defaults fit one 4×MI355X node: training
TP1 × EP4 × ETP1 with selective recompute of `core_attn` and `moe_act` and the whole optimizer on the CPU; the rollout
on four vLLM engines with TP1, `gpu_memory_utilization=0.6` and AITER's unified attention (`ROLLOUT_TP`,
`ROLLOUT_GPU_MEM_UTIL`, `ROLLOUT_ATTN_BACKEND`; see [Rollout](#rollout)). By precision it sets:

| `PRECISION` | Settings |
|---|---|
| `mxfp8` | `NVTE_ROCM_ENABLE_MXFP8=1`; experts on HipKittens' grouped MXFP8 GEMM (`NVTE_USE_HIPKITTENS_GROUPED_GEMM=1`); `moe_router_padding_for_fp8=True`; `pad_to_length=True` with `PAD_TO_LENGTH_BUCKET=512` for the dense GEMMs; the reference model in MXFP8 too |
| `bf16` | experts on Transformer Engine's CK grouped GEMM (`NVTE_USE_CK_GROUPED_GEMM=1`) |

### Results

**Configuration**

- One 4×MI355X machine, the same four GPUs for both runs, back to back; `SEED=42`, so steps pair across runs;
  50 steps
- The script's defaults (above); the rollout MoE on AITER (`VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1`)
- The `docker/rocm/Dockerfile.rocm103` image with its vLLM 0.34 patches
- `RAY_worker_niceness=0`: Ray starts its workers at niceness 15 by default, and with the optimizer offloaded to the
  CPU, other processes on a shared node then stretch the training phases of some steps; on a dedicated node the
  setting makes no difference
- DAPO-Math-17k deduplicated to its 17,398 unique prompts
- W&B project [wei-cai/verl_mxfp8_rocm_mi355](https://wandb.ai/wei-cai/verl_mxfp8_rocm_mi355); runs
  [BF16 (`qwen3_30b_a3b_dapo_bf16_mi355x4_tp1`)](https://wandb.ai/wei-cai/verl_mxfp8_rocm_mi355/runs/94bcbict) and
  [MXFP8 (`qwen3_30b_a3b_dapo_mxfp8_mi355x4_tp1`)](https://wandb.ai/wei-cai/verl_mxfp8_rocm_mi355/runs/g407tt6x)

"X/Y" is training precision X, rollout precision Y. Step 1 is left out of the means: it includes one-time loading and
compilation (436 s for BF16, 434 s for MXFP8).

| mean of steps 2–50 | BF16/BF16 | MXFP8/MXFP8 |
|---|---|---|
| step time (s) | 322.5 | 314.4 |
| generation (s) | 138.7 | 120.5 |
| `update_actor` (s) | 109.4 | 112.6 |
| throughput (tokens/s/GPU) | 2427 | 2529 |
| `rollout_corr/kl` | 0.0021 | 0.0066 |
| score | 0.159 | 0.119 |

![Qwen3-30B-A3B on DAPO-Math-17k, 4×MI355X, BF16 vs MXFP8, per step](https://github.com/user-attachments/assets/966afd3f-5a37-485c-894b-6d4576fd0c05)
*Per step on one 4×MI355X machine. Blue: BF16, vermillion: MXFP8 end to end. W&B:
[wei-cai/verl_mxfp8_rocm_mi355](https://wandb.ai/wei-cai/verl_mxfp8_rocm_mi355)*

Results and observations:

- Generation is 13.2% shorter in MXFP8 and the step 2.5% shorter (per-step ratio median 0.977); MXFP8 is faster in
  all 49 paired steps for both. `update_actor` takes 2.9% longer. Throughput is 4.2% higher; it counts prompt
  and response tokens per GPU-second, so MXFP8's slightly longer responses in these runs (6,062 against 5,965 tokens)
  also raise it.
- Training proceeds alike over the 50 steps: the score rises to about 0.27–0.33 and the responses shorten from about
  6,300 to 5,400–5,600 tokens in both runs.
- The rollout–trainer mismatch grows in both runs as training proceeds and stays at about 3× BF16's (0.0044 against
  0.0015 over steps 2–10, 0.0082 against 0.0027 over steps 41–50).
