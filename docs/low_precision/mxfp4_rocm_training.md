# W4A4 MXFP4 MoE Training and Rollout on AMD gfx950

Last updated: 12/29/2026

This recipe runs the routed experts of an MoE model in real MXFP4 on both sides: the trainer's expert GEMMs take
MXFP4 weights and MXFP4 activations (W4A4), and the vLLM rollout serves the same experts on AITER's a4w4 fused MoE.
Parameters stay BF16; attention, routers, norms, embeddings and the LM head run in BF16.

Megatron-Core's FP4 recipes are Transformer Engine's, and Transformer Engine's MXFP4 recipe rounds the activation
scales differently from AITER, so verl implements this one: verl's MXFP4 quantization (the kernel that exports the
rollout weights) and Primus-Turbo's MXFP4 grouped GEMM.

For MXFP4 rollout with BF16 training (optionally with QAT), see [MXFP4 MoE QAT](mxfp4_qat.md); for NVFP4 training
on Blackwell, see [NVFP4 RL on Blackwell](nvfp4.md).

## Requirements

- AMD Instinct MI350 / MI355 (gfx950) GPUs.
- vLLM with compressed-tensors' MXFP4 MoE on its MXFP4 backend selection, from
  [vllm-project/vllm#56523](https://github.com/vllm-project/vllm/pull/56523) (v0.36.0rc0 and later): it serves the
  W4A4 experts with `CompressedTensorsW4A4Mxfp4MoEMethod` on AITER (`AITER_MXFP4_MXFP4`). This recipe runs vLLM
  `0ee82a2db9`, the head of [vllm-project/vllm#72541](https://github.com/vllm-project/vllm/pull/72541), the version
  verl's MXFP4 W4A16 mode needs; W4A4 itself does not depend on that pull request.
- AITER with the a4w4 MXFP4 fused MoE that vLLM's `AITER_MXFP4_MXFP4` backend calls. W4A4 needs no unmerged AITER
  change; this recipe runs AITER main `20732cb6ae`.
- TileLang with [tile-ai/tilelang#5298](https://github.com/tile-ai/tilelang/pull/5298) and
  [tile-ai/tilelang#5299](https://github.com/tile-ai/tilelang/pull/5299) for verl's MXFP4 kernels on gfx950 (merged
  after TileLang 0.1.16: build TileLang from main until a release has them).
- Primus-Turbo built from source: main at `faf26172` or later with these changes, not merged yet:
  - [Primus-Turbo#960](https://github.com/AMD-AGI/Primus-Turbo/pull/960): it runs under FlyDSL 0.6, which AITER main
    pins;
  - [Primus-Turbo#962](https://github.com/AMD-AGI/Primus-Turbo/pull/962): `grouped_gemm_fp4` returns its FP32
    accumulator (`out_dtype=torch.float32`);
  - [Primus-Turbo#963](https://github.com/AMD-AGI/Primus-Turbo/pull/963): `grouped_gemm_fp4` takes operands quantized
    elsewhere with 1x32 blocks as they are, here verl's, and skips its backward-only quantization when no gradient is
    needed;
  - [Primus-Turbo#964](https://github.com/AMD-AGI/Primus-Turbo/pull/964): `grouped_gemm_variable_k`, the per-group
    `a.T @ b` of the BF16 grouped GEMM, is a public op;
  - for `fp4_backward: mxfp4`, [Primus-Turbo#961](https://github.com/AMD-AGI/Primus-Turbo/pull/961): the grouped MXFP4
    quantizer compiles once for every token count rather than for each new one (the experts see a new token count in
    almost every call).
- Megatron backend with grouped-GEMM experts (`moe_grouped_gemm=True`), SwiGLU experts without biases, hidden and
  expert FFN sizes that are multiples of 128, expert tensor parallelism 1, dtype BF16, no ModelOpt QAT; vLLM rollout
  with `VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1`.

## Configuration

```yaml
actor_rollout_ref:
  actor:
    megatron:
      override_transformer_config:
        fp4: e2m1
        fp4_recipe: mxfp4
        fp4_backward: dequantized   # or mxfp4
  rollout:
    quantization:
      moe: MXFP4
      moe_activation: mxfp4         # MXFP4 expert inputs (W4A4)
```

- `fp4`, `fp4_recipe` and `fp4_backward` select verl's implementation and are not passed to Megatron-Core. Every
  routed expert of the model is converted; the trainer rejects a rollout that does not serve all of them in W4A4.
- `fp4_backward: dequantized` (the default) runs Primus-Turbo's BF16 grouped GEMMs on the dequantized forward
  operands: the quantization is straight-through, as in NVFP4 training with Transformer Engine's
  `NVTE_BACKWARD_OVERRIDE=dequantized`.
- `fp4_backward: mxfp4` runs `grouped_gemm_fp4`'s own MXFP4 backward, Primus-Turbo's MXFP4 training recipe: dgrad
  on the output gradient and the weight quantized along the output features, wgrad on the output gradient and the
  input quantized along each expert's tokens, both after a deterministic 16-point Hadamard transform that cancels in
  the contraction. It differs from that recipe in one way: the forward weight must be the 1x32-block weight the
  rollout serves, so the weight for dgrad is quantized again with 1x32 blocks along the output features, where
  Primus-Turbo quantizes a weight once in 32x32 blocks for both directions. Stochastic rounding of the gradients, an
  option of that recipe, stays off, so runs are reproducible.
- The experts keep their MXFP4 operands for the backward rather than the BF16 activation, so the `moe_act`
  selective recompute does not apply to them; `core_attn` and full recompute work as usual.

## Numerics

The trainer computes what AITER's a4w4 fused MoE computes, so the rollout and the forward passes in training agree:

- weights and activations are quantized in 1x32 blocks with E8M0 scale `ceil_pow2(amax / 6)` and elements rounded
  to nearest even, by verl's `fp4_quant`, the kernel that exports the rollout weights;
- the gate/up GEMM accumulates in FP32 and `silu(gate) * up` is taken on the FP32 result before it is rounded to
  BF16 and quantized; the down GEMM accumulates in FP32 and the router probability scales its FP32 result.

With one expert per token the trainer's MoE output is bit-identical to AITER's; with several, the two differ only by
the rounding of AITER's top-k sum (`tests/utils/real_mxfp4/test_mxfp4_grouped_mlp_on_gpu.py`).

## Example

[`examples/real_mxfp4/run_qwen3_30b_a3b_megatron.sh`](https://github.com/verl-project/verl/blob/main/examples/real_mxfp4/run_qwen3_30b_a3b_megatron.sh)
runs GRPO on Qwen3-30B-A3B with DAPO-Math-17k on one 4-GPU node, with the defaults of the ROCm MXFP8 example
([`examples/mxfp8/run_qwen3_30b_a3b_megatron_rocm.sh`](https://github.com/verl-project/verl/blob/main/examples/mxfp8/run_qwen3_30b_a3b_megatron_rocm.sh));
`PRECISION=bf16` is the BF16 baseline and `FP4_BACKWARD` picks the backward. The reference model runs the same W4A4
forward as the actor.

```bash
MODEL_PATH=/models/Qwen3-30B-A3B TRAIN_FILE=/data/dapo-math-17k.parquet \
PRECISION=real_mxfp4 FP4_BACKWARD=dequantized \
  bash examples/real_mxfp4/run_qwen3_30b_a3b_megatron.sh
```
