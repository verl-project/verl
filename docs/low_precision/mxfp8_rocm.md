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

Notes:

- On gfx950 Transformer Engine runs an MXFP8 GEMM on HipKittens only when its token and feature dimensions are
  multiples of 256 (K a multiple of 128); otherwise rocRoller generates a kernel on the CPU at run time, minutes per
  kernel. verl pads each expert's tokens to 256 for MXFP8 on ROCm (`moe_router_padding_for_fp8=True`); the example
  script sets the remaining options (below).
- The reference model runs in MXFP8 too. The example script sets its MXFP8 options explicitly: setting any key of
  the ref's `override_transformer_config` replaces the dict it would otherwise inherit from the actor.
- `VLLM_ROCM_MXFP8_BLOCK32_SCALES=0` (the image's default; the example script exports it too) keeps vLLM's per-row
  MXFP8 weight scales, so the weight refit works after vLLM starts on dummy weights.

## Rollout

The rollout runs vLLM with AITER enabled: `VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1`. The example script runs
it on one vLLM engine per GPU (`tensor_model_parallel_size=1`) with AITER's unified attention
(`engine_kwargs.vllm.attention_backend=ROCM_AITER_UNIFIED_ATTN`):

- TP1 has no per-layer all-reduce and no per-step logits all-gather. Decode reads the weights at every step, and
  MXFP8 weights are half the bytes of BF16 ones, so dropping the communication more than pays for each GPU reading
  the whole model, for MXFP8 more than for BF16.
- Each GPU holds the whole model, so the rollout gets `gpu_memory_utilization=0.6` for the KV cache.
- The image sets `CU_NUM=0`: the base image sets `CU_NUM=304`, the MI300X count, and AITER keys its tuned configs and
  JIT kernels on it; with 0 AITER reads 256 from MI350X / MI355X. Without it a BF16 rollout at TP1 fails to build an
  AITER GEMM ("unregistered OPUS namespace a16w16/gfx950/304").

## Example: Qwen3-30B-A3B on DAPO-Math-17k

`examples/mxfp8/run_qwen3_30b_a3b_megatron_rocm.sh` is the ROCm version of the
[Blackwell example](mxfp8.md#example-qwen3-30b-a3b-on-dapo-math-17k) for one 4×MI355X node: GRPO on Qwen3-30B-A3B
(MoE, 128 experts, top-8) with DAPO-Math-17k, MXFP8 end to end, experts included; `PRECISION=bf16` runs the same job
in BF16. The task settings are the upstream ones: 64 prompts × 8 responses per step, prompts and responses up to 1024
and 8192 tokens, dynamic batching at 20,480 tokens per GPU, learning rate 1e-6, KL loss 0.001 (`low_var_kl`), no
validation set. The script reads DAPO-Math-17k in verl's format from `TRAIN_FILE`.

```bash
export VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1   # rollout MoE on AITER, as in the results below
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
- DAPO-Math-17k deduplicated to its 17,398 unique prompts
- W&B project [wei-cai/verl_mxfp8_rocm_mi355](https://wandb.ai/wei-cai/verl_mxfp8_rocm_mi355); runs
  [BF16 (`qwen3_30b_a3b_dapo_bf16_mi355x4_tp1`)](https://wandb.ai/wei-cai/verl_mxfp8_rocm_mi355/runs/rj9mccqa) and
  [MXFP8 (`qwen3_30b_a3b_dapo_mxfp8_mi355x4_tp1`)](https://wandb.ai/wei-cai/verl_mxfp8_rocm_mi355/runs/fmuqt4c7)

"X/Y" is training precision X, rollout precision Y. Step 1 is left out of the means: it includes one-time loading and
compilation (436 s for BF16, 420 s for MXFP8).

| mean of steps 2–50 | BF16/BF16 | MXFP8/MXFP8 |
|---|---|---|
| step time (s) | 323.5 | 312.3 |
| generation (s) | 138.9 | 119.5 |
| `old_log_prob` (s) | 35.7 | 36.6 |
| ref (s) | 35.9 | 37.9 |
| `update_actor` (s) | 110.2 | 112.6 |
| `update_weights` (s) | 2.2 | 5.2 |
| throughput (tokens/s/GPU) | 2434 | 2489 |
| `rollout_corr/kl` | 0.0021 | 0.0066 |
| score | 0.147 | 0.152 |
| response length (tokens) | 5991 | 5921 |
| `max_memory_reserved` (GB) | 161 | 171 |

| | BF16/BF16 | MXFP8/MXFP8 |
|---|---|---|
| score, mean of steps 2–10 → 41–50 | 0.003 → 0.289 | −0.007 → 0.331 |
| response length, steps 2–10 → 41–50 | 6248 → 5508 | 6225 → 5289 |
| `rollout_corr/kl`, steps 2–10 → 41–50 | 0.0015 → 0.0026 | 0.0044 → 0.0083 |

![Qwen3-30B-A3B on DAPO-Math-17k, 4×MI355X, BF16 vs MXFP8, per step](https://github.com/user-attachments/assets/08761b49-7a8f-4616-92ba-0d7c40e861cf)
*Per step on one 4×MI355X machine. Blue: BF16, vermillion: MXFP8 end to end. W&B:
[wei-cai/verl_mxfp8_rocm_mi355](https://wandb.ai/wei-cai/verl_mxfp8_rocm_mi355)*

Results and observations:

- Generation is 14.0% shorter in MXFP8 (faster in all 49 paired steps). End to end the step takes 3.5% less (the
  per-step ratio has a median of 0.978, and MXFP8 is faster in 39 of the 49 paired steps) and throughput is 2.3%
  higher; `update_actor` takes 2.2% longer, `old_log_prob` and ref 3–6% longer, and `update_weights` 3.0 s longer.
- BF16 step 33 had a one-off slow `update_actor` (191 s against a median of 109 s); without it the BF16 means are
  322.0 s per step and 2446 tokens/s/GPU.
- Against the results this page showed for the previous defaults (two TP2 vLLM engines, vLLM's default attention
  backend, `gpu_memory_utilization=0.4`; runs on an earlier verl revision), generation is 13.5% shorter in MXFP8
  (138.2 → 119.5 s) and 7.8% shorter in BF16 (150.6 → 138.9 s), and the MXFP8 lead in generation grows from 8.2% to
  14.0%.
- Training follows BF16 over the 50 steps: the score rises to about 0.29–0.33 and the responses shorten from about
  6,200 to 5,300–5,500 tokens in both runs.
- The rollout–trainer mismatch grows in both runs as training proceeds and stays at about 3× BF16's (0.0044 against
  0.0015 over steps 2–10, 0.0083 against 0.0026 over steps 41–50).
