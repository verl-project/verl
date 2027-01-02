# MXFP4 MoE QAT on Blackwell

Last updated: 12/28/2026

MXFP4 is the OCP microscaling FP4 format: E2M1 elements with one E8M0 scale per 32-element block. In verl it covers
the routed experts of MoE models. The rollout serves MXFP4 expert weights, quantized on the trainer side, and
DeepGEMM quantizes the expert activations to FP8 at run time. Transformer Engine has no MXFP4 training, so training
stays in BF16; with QAT, the routed experts are fake-quantized during training: their weights exactly as the
exported rollout weights, their inputs to MXFP8, close to the rollout's FP8 activations.

The rollout quantization interface shared by all formats, the kernel defaults and the format details are described
in [Low-Precision Rollout and Quantization-Aware Training](qat.md). For MXFP8 end to end, see
[MXFP8 RL on Blackwell](mxfp8.md).

## Requirements

- Blackwell GPUs for the rollout: the MXFP4-weight × FP8-activation experts are served by vLLM's DeepGEMM FP4 MoE
  kernel (SM100/SM120). Hopper has no such kernel and is outside this recipe; see [qat.md](qat.md).
- Training: the Megatron-Bridge model path; QAT uses NVIDIA ModelOpt.
- Rollout: vLLM (the version verl locks). W4A16 needs vLLM 0.36.0rc0 or later, which is newer than the locked version:
  install it separately and run the example script with `VERL_USE_UV=0`.

## Configuration

```yaml
# MXFP4 rollout experts; dense layers stay in BF16
actor_rollout_ref.rollout.quantization:
  linear: null
  moe: MXFP4
  # moe_activation: bf16   # optional: BF16 expert inputs (W4A16), with qat.mode: mxfp4_w4a16

# optional: MXFP4 QAT on the routed experts
actor_rollout_ref.actor.megatron.qat:
  enable: True
  mode: mxfp4        # mxfp4_mxfp8 also trains the dense layers with MXFP8 QAT (vLLM: linear: MXFP8)
```

Notes:

- `lm_head`, the token embedding, MoE routers and every dense layer stay in BF16 on the rollout and in training.
- ModelOpt installs the fake quantizers; they run verl's TileLang MXFP4 kernel, the one the trainer-side exporter
  uses without dequantization, so the QAT forward and the exported rollout weights agree bit for bit (see
  [qat.md](qat.md)). The experts' inputs are fake-quantized to MXFP8 (1x32 blocks), while the rollout's DeepGEMM
  kernel quantizes them to FP8 in 1x128 groups with E8M0 scales.
- QAT quantizes the Transformer Engine modules of the layer spec that Megatron-Bridge builds for the model, the
  grouped expert linears included, so tensor and expert parallelism can be combined. All expert weights of a grouped
  linear are fake-quantized in one kernel launch.
- QAT and Transformer Engine FP8 training are mutually exclusive; the engine refuses the combination.
- `moe_activation: bf16` with `qat.mode: mxfp4_w4a16` runs the MXFP4 experts as W4A16: the rollout and the QAT quantize
  only their weights and keep their inputs in BF16. The example script runs this pair as `PRECISION=mxfp4_w4a16_qat`.
  verl refuses a QAT mode that does not match the rollout quantization. This QAT mode needs these settings (or an
  equivalent `config_file`) even if the checkpoint itself is W4A16, and the vLLM rollout: SGLang is not supported.
- For W4A16 set through `rollout.quantization`, verl starts vLLM with `quantization_config.moe.activation: null`, which
  asks it not to quantize the expert inputs. A `quantization_config` set in `rollout.engine_kwargs.vllm` replaces this
  request. Older vLLM versions ignore it and may silently quantize the inputs, so verl refuses these settings on vLLM
  before 0.36.0rc0. A checkpoint's own W4A16 config gets neither the request nor this check.
- W4A16 on NVIDIA GPUs (untested with verl) needs `rollout.engine_kwargs.vllm.moe_backend: auto`, because verl's default,
  `deep_gemm`, has no kernel with BF16 inputs. The example script sets it.
- W4A16 on ROCm needs vLLM and AITER versions with support for these experts, pending upstream. Without it, vLLM stops
  with an error when its AITER MoE is enabled.

## Example: Qwen3-30B-A3B on DAPO-Math-17k

[`examples/mxfp4/run_qwen3_30b_a3b_megatron.sh`](https://github.com/verl-project/verl/blob/main/examples/mxfp4/run_qwen3_30b_a3b_megatron.sh)
is the MXFP4 counterpart of the MXFP8 Qwen3-30B-A3B example, with the same data and hyper-parameters on one
4-GPU Blackwell node (tested on 4×B300; 4×B200 untested): training TP2 × EP2 with full recompute and the whole
optimizer on the CPU, the rollout vLLM with TP2. `PRECISION` selects the arm: `mxfp4_qat` (MXFP4 rollout experts and
MXFP4 QAT), `mxfp4_w4a16_qat` (the same with BF16 expert inputs), `mxfp4` (MXFP4 rollout experts only) and `bf16` (the
baseline). The script reads DAPO-Math-17k in verl's format from `TRAIN_FILE`, as
[verl-recipe's `dapo/prepare_dapo_data.sh`](https://github.com/verl-project/verl-recipe/blob/main/dapo/prepare_dapo_data.sh)
downloads it, and runs without a validation set.

```bash
PRECISION=mxfp4_qat TOTAL_TRAINING_STEPS=10 bash examples/mxfp4/run_qwen3_30b_a3b_megatron.sh
VERL_USE_UV=0 PRECISION=mxfp4_w4a16_qat TOTAL_TRAINING_STEPS=10 bash examples/mxfp4/run_qwen3_30b_a3b_megatron.sh
PRECISION=mxfp4 TOTAL_TRAINING_STEPS=10 bash examples/mxfp4/run_qwen3_30b_a3b_megatron.sh
PRECISION=bf16 TOTAL_TRAINING_STEPS=10 bash examples/mxfp4/run_qwen3_30b_a3b_megatron.sh
```

### Results

**Configuration**

- One 4×B300 machine for every arm, the same seed and data order, so steps pair across arms; 10 steps
- The script's hyper-parameters, as in the MXFP8 example: 64 prompts × 8 responses per step, prompts and responses up
  to 1024 and 8192 tokens, dynamic batching at 20,480 tokens per GPU, learning rate 1e-6; DAPO-Math-17k deduplicated
  to its 17,398 unique prompts
- verl main `e41dd697` plus this PR; the versions verl locks: vLLM 0.32.0, Transformer Engine
  2.20.2, Megatron-Core 0.19.2, Megatron-Bridge 0.6.2, ModelOpt 0.47.0, TileLang 0.1.15

"X/Y" is training precision X, rollout precision Y; BF16+QAT trains in BF16 with MXFP4 QAT on the routed experts.

| mean of steps 1–10 | BF16/BF16 | BF16/MXFP4 | BF16+QAT/MXFP4 |
|---|---|---|---|
| step time (s) | 827 | 848 | 1000 |
| generation (s) | 107 | 114 | 115 |
| `old_log_prob` (s) | 118 | 118 | 149 |
| `ref` (s) | 113 | 117 | 130 |
| `update_actor` (s) | 476 | 477 | 582 |
| `update_weights` (s) | 8 | 18 | 19 |
| `rollout_corr/kl` | 0.0018 | 0.0150 | 0.0030 |
| score | −0.195 | −0.161 | −0.183 |
| response length | 6517 | 6411 | 6438 |

The QAT arm's steps 1–4 overlapped another tenant on the same node (the machine's other four GPUs at 100 %), so they
are slower than the rest; its steps 5–10 ran on an idle machine. The same six steps for all three arms:

| mean of steps 5–10 | BF16/BF16 | BF16/MXFP4 | BF16+QAT/MXFP4 |
|---|---|---|---|
| step time (s) | 818 | 833 | 900 |
| `old_log_prob` (s) | 117 | 116 | 135 |
| `update_actor` (s) | 472 | 468 | 511 |
| `rollout_corr/kl` | 0.0018 | 0.0153 | 0.0030 |

![Qwen3-30B-A3B on DAPO-Math-17k, MXFP4 and QAT, per step](https://github.com/user-attachments/assets/e1ca6340-8646-4e11-abd5-d5413275d26b)
*Per step on one 4×B300 machine; the shaded steps of the QAT arm shared the node. wandb:
[QAT](https://wandb.ai/train0z5a/verl_grpo_dapo_mxfp4/runs/z52e8qr2),
[MXFP4](https://wandb.ai/train0z5a/verl_grpo_dapo_mxfp4/runs/mzx5r4ys),
[BF16](https://wandb.ai/train0z5a/verl_grpo_dapo_mxfp4/runs/xd7yxpnw)*

Results and observations:

- QAT cuts the rollout–trainer mismatch of the MXFP4 rollout by 80 %, to 1.7× the BF16 arm's. Per step,
  `rollout_corr/kl` ranged 0.0028–0.0033 with QAT, 0.0135–0.0173 without it and 0.0016–0.0020 in BF16.
- On the six idle steps QAT costs 8 % over the MXFP4 rollout alone (900 s vs 833 s; `old_log_prob` +19 s,
  `update_actor` +43 s); the ten-step means above include four contended QAT steps and show 18 %.
- The TileLang grouped export of the expert weights is why the MXFP4 arms' `update_weights` is 18–19 s here; the
  earlier per-expert export cost 45–46 s.
- The MXFP4 rollout does not speed this job up: generation takes about as long as in BF16 (+6 s) and the expert
  export adds about 10 s per step.
- Ten steps are enough for speed and mismatch, not for the score.
