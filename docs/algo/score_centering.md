# Recipe: Score Centering

Last updated: 01/02/2027.

This page presents end-to-end **Score Centering** ([Marek & Ryabinin, 2026](https://arxiv.org/abs/2609.20807)) recipes in `verl`. See the [Rollout Correction Guide](rollout_corr.md) for configuration keys and metrics.

---

## Math Reasoning

### 1. Setup

#### 1.1 Data

- **Training set**: [`Jiawei415/DPAO_filter`](https://huggingface.co/datasets/Jiawei415/DPAO_filter) (`12,691` deduplicated prompts). See [DAPO-Math Variants](../data/dapo_math_variants.md).
- **Validation set**: **AIME 2024–2026** (`90` problems across six sessions). See [AIME Variants](../data/aime_variants.md).

#### 1.2 Model

- **Base model**: `Qwen/Qwen3-30B-A3B-Base`.
- **Context length**: `32,768` tokens (`1,024` prompt + `31,744` response).

#### 1.3 RL Algorithm

- **Advantage estimator**: RLOO (`adv_estimator=rloo`).
- Score Centering supports `fsdp`, `fsdp2`, `veomni`, `megatron`, and `torchtitan` actors. TorchTitan supports `pad_to_length` with both head-tail and contiguous context parallelism.
- **Score Centering** (`score_centering=True`, `topk_log_probs=128`): Configured via `SC_MODE`:
  - **`sc`**: Score Centering (`rollout_is=null`).
  - **`sc_tis`**: Score Centering + token-level TIS (`rollout_is=token`, `rollout_is_threshold=2.0`).
  - **`sc_mis`**: Score Centering + token-level MIS (`rollout_is=token`, `rollout_is_threshold="0.5_5.0"`).

#### 1.4 Quantization

Routed MoE experts are quantized directly from `FP32` master weights (`export_fp32_master_weights=True`), while dense layers remain in `BF16`:

- **`FP8_BLOCK` (`W8A8`, default)**: `128 × 128` block-scaled `FP8` weights and dynamic `1 × 128` `FP8` activations, with `BF16` KV cache (`ROLLOUT_KV_CACHE_DTYPE=auto`).
- **`MXFP4A16` (`W4A16`, optional)**: Weight-only 4-bit `MXFP4` weights via Marlin with `BF16` expert activations (`ROLLOUT_QUANT_MOE=MXFP4A16`, or `ROLLOUT_QUANT_MOE=MXFP4 ROLLOUT_QUANT_MOE_ACTIVATION=bf16`).

#### 1.5 Hyperparameters

- **Batch size**: `32` prompts × `16` rollouts = `512` responses/step (`ppo_mini_batch_size=32`, `temperature=1.0`, `top_p=1.0`).
- **Optimizer**: AdamW with constant learning rate `1e-6`.
- **Training schedule**: `1,760` steps on `64×H100` GPUs (`colocate_async`), saving checkpoints every `80` steps.
- **Evaluation sampling**: `32` responses/problem at `temperature=0.7` and `top_p=0.95`.

See `examples/rollout_correction/run_qwen3_30b_a3b_score_centering.sh` for all remaining defaults.

### 2. Results

![AIME 2024–2026 Score Centering Trajectories](images/score_centering_aime_32k.svg)

### 3. Reproduction

Prepare the datasets via [DAPO-Math Variants](../data/dapo_math_variants.md) and [AIME Variants](../data/aime_variants.md), then launch `examples/rollout_correction/run_qwen3_30b_a3b_score_centering.sh`:

```bash
# 1. Launch training (SC_MODE: sc | sc_tis | sc_mis; pass ROLLOUT_QUANT_MOE=MXFP4A16 for W4A16 rollout)
SC_MODE=sc bash examples/rollout_correction/run_qwen3_30b_a3b_score_centering.sh

# 2. Evaluate a saved HF checkpoint
VAL_ONLY=True \
    MODEL_PATH=checkpoints/verl_score_centering_math/qwen3_30b_a3b_sc_32k/global_step_1680/actor/model/huggingface \
    VAL_FILE=~/data/aime/aime2024-2026.parquet \
    VAL_DATA_DIR=~/eval_results/step_1680 \
    bash examples/rollout_correction/run_qwen3_30b_a3b_score_centering.sh
```
