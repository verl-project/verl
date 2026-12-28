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
- Or AMD gfx950 GPUs for the rollout: vLLM's own compressed-tensors W4A8 MXFP4 method serves the experts through
  AITER's a8w4 fused MoE, which quantizes the expert inputs to FP8 in 1x32 blocks with E8M0 scales (MXFP8, the
  format of the QAT input fake quant). vLLM uses it only with `VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1`,
  which the example script exports on ROCm; without them vLLM emulates the experts with BF16 inputs. On ROCm the
  script also sets Megatron's `attention_backend=fused`, which the ROCm images' `NVTE_FUSED_ATTN=1` requires, and runs
  the image's python instead of `uv run` (the uv extras in `uv.lock` are CUDA builds). verl's TileLang MXFP4 kernels
  (the weight export and the QAT fake quant) also need two fixes to TileLang's HIP codegen that no TileLang release
  has yet: [tile-ai/tilelang#5298](https://github.com/tile-ai/tilelang/pull/5298), without which the export fails to
  compile, and [tile-ai/tilelang#5299](https://github.com/tile-ai/tilelang/pull/5299), without which a block whose
  amax is `6 * 2^k` gets twice its scale.
- Training: the Megatron-Bridge model path; QAT uses NVIDIA ModelOpt.
- Rollout: vLLM (the version verl locks).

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
- `moe_activation: bf16` requests BF16 inputs for the MXFP4 experts (W4A16): the rollout scheme has no input
  quantization, and the QAT mode `mxfp4_w4a16` fake-quantizes only the expert weights. verl refuses a QAT mode that
  does not match the rollout quantization; the example script runs this pair as `PRECISION=mxfp4_w4a16_qat`. verl
  leaves such experts, those of a `config_file` included, to vLLM's own compressed-tensors MXFP4 MoE method and starts
  vLLM with `quantization_config.moe.activation: null`, vLLM's explicit request for unquantized expert inputs: without
  it, vLLM may quantize the inputs of these weight-only experts. A `quantization_config` set in
  `rollout.engine_kwargs.vllm` replaces the request, and vLLM 0.34.0 gets none, since it refuses one under verl's
  direct weight reload.
- vLLM reads that request from 0.36.0rc0 on
  ([vllm-project/vllm#71570](https://github.com/vllm-project/vllm/pull/71570)). vLLM 0.34 and 0.35 (verl locks 0.35.0)
  ignore it and pick the experts' kernel by `moe_backend` and GPU. On CUDA, they quantize the expert inputs to FP8 with
  verl's default `moe_backend`, `deep_gemm`, on SM10x and SM12x, and to MXFP4 with `auto` or `marlin` on SM10x and
  SM11x (B200 and B300 are SM100 and SM103). The rollout would then not match the `mxfp4_w4a16` QAT, so verl raises
  instead of starting it.
- W4A16 on B200 and B300 therefore needs vLLM 0.36.0rc0 or later and `rollout.engine_kwargs.vllm.moe_backend: auto`,
  with which vLLM picks a kernel that keeps BF16 inputs; with `deep_gemm` it refuses the request. This is untested
  with verl on NVIDIA GPUs. On ROCm, W4A16 needs vLLM and AITER versions with ROCm support for these experts, pending
  upstream; without them, vLLM 0.34 to 0.36.0 stop with an error when vLLM's AITER MoE is enabled.

## Example: Qwen3-30B-A3B on DAPO-Math-17k

[`examples/mxfp4/run_qwen3_30b_a3b_megatron.sh`](https://github.com/verl-project/verl/blob/main/examples/mxfp4/run_qwen3_30b_a3b_megatron.sh)
is the MXFP4 counterpart of the MXFP8 Qwen3-30B-A3B example, with the same data and hyper-parameters on one
4-GPU Blackwell node (tested on 4×B300; 4×B200 untested): training TP2 × EP2 with full recompute and the whole
optimizer on the CPU, the rollout vLLM with TP2. `PRECISION` selects the arm: `mxfp4_qat` (MXFP4 rollout experts and
MXFP4 QAT), `mxfp4` (MXFP4 rollout experts only) and `bf16` (the baseline). The script reads DAPO-Math-17k in verl's
format from `TRAIN_FILE`, as
[verl-recipe's `dapo/prepare_dapo_data.sh`](https://github.com/verl-project/verl-recipe/blob/main/dapo/prepare_dapo_data.sh)
downloads it, and runs without a validation set.

```bash
PRECISION=mxfp4_qat TOTAL_TRAINING_STEPS=10 bash examples/mxfp4/run_qwen3_30b_a3b_megatron.sh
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

## Example on ROCm: Qwen3-30B-A3B on DAPO-Math-17k

[`examples/mxfp4/run_qwen3_30b_a3b_megatron_rocm.sh`](https://github.com/verl-project/verl/blob/main/examples/mxfp4/run_qwen3_30b_a3b_megatron_rocm.sh)
is the ROCm version of the example above for one node with four gfx950 GPUs, with the defaults of the ROCm MXFP8
example (see [MXFP8 RL on AMD ROCm](mxfp8_rocm.md)): training TP1 × EP4 × ETP1 with selective recompute of
`core_attn` and `moe_act`, the whole optimizer on the CPU and the BF16 expert GEMMs on Transformer Engine's CK grouped
GEMM (`NVTE_USE_CK_GROUPED_GEMM=1`); the rollout on four vLLM engines with TP1, `gpu_memory_utilization=0.6` and
AITER's unified attention. `PRECISION` selects the arm: `mxfp4_qat`, `mxfp4_w4a16_qat`, `mxfp4` and `bf16` as above,
and `mxfp4_w4a16` (W4A16 rollout experts without QAT). The `bf16` arm passes `main_ppo` the same arguments as the ROCm
MXFP8 example's `bf16` arm, apart from the W&B project name. The MXFP4 arms export
`VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1` unless they are set; the `bf16` arm leaves them to the caller, as
the MXFP8 script does.

Besides the gfx950 requirements above, the MXFP4 arms need:

- W4A8 (`mxfp4_qat`, `mxfp4`): going by vLLM's source, the version verl locks is enough. vLLM 0.35.0 has the
  compressed-tensors W4A8 MXFP4 method ([vllm-project/vllm#59815](https://github.com/vllm-project/vllm/pull/59815)) and
  picks AITER's a8w4 fused MoE for it on gfx950, but has not been run there. The arm was tested on gfx950 with vLLM
  built from source, at v0.36.0 and at `0ee82a2db9` of
  [vllm-project/vllm#72541](https://github.com/vllm-project/vllm/pull/72541), and AITER main plus
  [ROCm/aiter#9336](https://github.com/ROCm/aiter/pull/9336). vLLM's own 0.36.0 packages and images, and the AITER
  release they pin, are untested.
- W4A16 (`mxfp4_w4a16_qat`, `mxfp4_w4a16`): vLLM with
  [vllm-project/vllm#72541](https://github.com/vllm-project/vllm/pull/72541), for vLLM to accept verl's request for
  BF16 expert inputs, and AITER with [ROCm/aiter#9336](https://github.com/ROCm/aiter/pull/9336), for AITER to run SiLU
  experts with BF16 inputs and MXFP4 weights on gfx950. Neither is merged yet, so no release of vLLM or AITER has
  them; vLLM 0.36.0 stops with an error at startup.

The CK grouped GEMM needs Transformer Engine 2.21
([ROCm/TransformerEngine#783](https://github.com/ROCm/TransformerEngine/pull/783)), which `rocm/primus:v26.10` has. With
an older one, `run_qwen3_30b_a3b_megatron.sh` can stop in the QAT arm with `OutOfResources: shared memory` if
`NVTE_USE_GROUPED_GEMM_TRITON=1`, as in `docker/rocm/Dockerfile.rocm`; set it to 0.

`docker/rocm/Dockerfile.rocm103` (vLLM 0.34.0, TileLang 0.1.15) does not meet these requirements yet.

```bash
export VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1   # the MXFP4 arms default to these, the bf16 arm does not
COMMON=(SEED=42 TOTAL_TRAINING_STEPS=10 MODEL_PATH=Qwen/Qwen3-30B-A3B TRAIN_FILE=$HOME/data/dapo-math-17k/train.parquet)
env "${COMMON[@]}" PRECISION=mxfp4_qat bash examples/mxfp4/run_qwen3_30b_a3b_megatron_rocm.sh
env "${COMMON[@]}" PRECISION=mxfp4_w4a16_qat bash examples/mxfp4/run_qwen3_30b_a3b_megatron_rocm.sh
env "${COMMON[@]}" PRECISION=mxfp4 bash examples/mxfp4/run_qwen3_30b_a3b_megatron_rocm.sh
env "${COMMON[@]}" PRECISION=mxfp4_w4a16 bash examples/mxfp4/run_qwen3_30b_a3b_megatron_rocm.sh
env "${COMMON[@]}" PRECISION=bf16 bash examples/mxfp4/run_qwen3_30b_a3b_megatron_rocm.sh
```

`SEED` fixes the data order so steps pair across runs; as in the MXFP8 script, it is unset by default.
