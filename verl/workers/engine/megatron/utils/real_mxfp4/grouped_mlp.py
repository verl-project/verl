# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""W4A4 MXFP4 routed-expert MLP on gfx950, numerically matched to AITER's fused MoE.

The forward computes what AITER's a4w4 ``fused_moe`` computes at inference, so
the rollout and the trainer see the same expert outputs:

1. the input and the gate/up weights are quantized to MXFP4 (1x32 groups, E8M0
   scale ``ceil_pow2(amax / 6)``, elements rounded to nearest even) by verl's
   ``fp4_quant``, which also exports the weights to the rollout;
2. the gate/up GEMM accumulates in FP32 and ``silu(gate) * up`` is taken on the
   FP32 result, then rounded to BF16;
3. that activation and the down weights are quantized the same way, the down
   GEMM accumulates in FP32 and the router probability scales its FP32 result.

The GEMMs are Primus-Turbo's MXFP4 grouped GEMM (``grouped_gemm_fp4`` with an
FP32 output) on these operands. The quantization is straight-through, and the
backward is selected per run:

* ``dequantized``: Primus-Turbo's BF16 grouped GEMMs on the dequantized forward
  operands, as in NVFP4 training with Transformer Engine's
  ``NVTE_BACKWARD_OVERRIDE=dequantized``.
* ``mxfp4``: ``grouped_gemm_fp4``'s own MXFP4 backward. dgrad takes the output
  gradient and the weight quantized along the output features (1x32 blocks);
  wgrad takes the output gradient and the input quantized along each expert's
  tokens, both after Primus-Turbo's deterministic 16-point Hadamard transform,
  which cancels in the contraction. Stochastic rounding is off.
"""

import functools
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from verl.workers.qat.kernel.fp4 import fp4_quant

from .config import BACKWARD_MODES

__all__ = ["mxfp4_grouped_mlp"]


@functools.cache
def _turbo() -> SimpleNamespace:
    import primus_turbo.pytorch as turbo
    from primus_turbo.pytorch.core import QuantizedTensor, QuantizedTensorPair
    from primus_turbo.pytorch.core.low_precision import Float4QuantConfig, ScalingGranularity, ScalingRecipe

    return SimpleNamespace(
        ops=turbo.ops,
        QuantizedTensor=QuantizedTensor,
        QuantizedTensorPair=QuantizedTensorPair,
        mx=ScalingGranularity.MX_BLOCKWISE,
        recipe=ScalingRecipe,
        config=Float4QuantConfig(use_gradient_sr=False),
    )


def _operand(data: torch.Tensor, scale: torch.Tensor, group_lens=None, group_offs=None):
    """verl's MXFP4 ``(data, scale)``, quantized along the last dimension, as a Primus-Turbo GEMM operand."""
    pt = _turbo()
    # scale_rounding_mode keeps its default: Primus-Turbo has no value for ceil_pow2(amax / 6), and its GEMMs take
    # quantized operands as they are.
    return pt.QuantizedTensor(
        data,
        scale,
        shape=torch.Size((*data.shape[:-1], data.shape[-1] * 2)),
        orig_dtype=torch.bfloat16,
        dest_dtype=torch.float4_e2m1fn_x2,
        granularity=pt.mx,
        block_size=32,
        scaling_recipe=pt.recipe(),
        quantized_axis=-1,
        orig_group_lens=group_lens,
        orig_group_offs=group_offs,
        group_lens=group_lens,
        group_offs=group_offs,
        is_grouped_tensor=group_lens is not None,
    )


def _gemm_fp32(a, a_scale, b, b_scale, group_lens, group_offs):
    """``out[rows of g] = a[rows of g] @ b[g]^T`` in FP32, both operands verl's MXFP4 along the contraction."""
    return _turbo().ops.grouped_gemm_fp4(
        _operand(a, a_scale, group_lens, group_offs),
        _operand(b, b_scale),
        group_lens,
        group_offs,
        trans_b=True,
        out_dtype=torch.float32,
    )


def _dequantize(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    pt = _turbo()
    return pt.ops.dequantize_fp4(data, torch.bfloat16, pt.mx, block_size=32, axis=data.ndim - 1, scale_inv=scale)


class _DequantizedBackwardGemm(torch.autograd.Function):
    """``x @ weight^T`` per group on their MXFP4 operands; the backward runs in BF16 on the operands dequantized.

    ``x`` and ``weight`` only carry the autograd edges: the forward reads their quantized copies.
    """

    @staticmethod
    def forward(ctx, x, weight, x_q, x_scale, weight_q, weight_scale, group_lens, group_offs):
        ctx.save_for_backward(x_q, x_scale, weight_q, weight_scale, group_lens, group_offs)
        return _gemm_fp32(x_q, x_scale, weight_q, weight_scale, group_lens, group_offs)

    @staticmethod
    def backward(ctx, grad_out):
        x_q, x_scale, weight_q, weight_scale, group_lens, group_offs = ctx.saved_tensors
        ops = _turbo().ops
        grad_out = grad_out.to(torch.bfloat16)
        grad_x = ops.grouped_gemm(grad_out, _dequantize(weight_q, weight_scale), group_lens, group_offs, trans_b=False)
        # [G, N, K]: per group, (x^T @ grad_out)^T
        grad_weight = ops.grouped_gemm_variable_k(
            _dequantize(x_q, x_scale), grad_out, group_lens, group_offs, trans_c=True
        )
        return grad_x, grad_weight, None, None, None, None, None, None


class _MXFP4Operands(torch.autograd.Function):
    """``t``'s operands for ``grouped_gemm_fp4``, straight-through: their gradient is ``t``'s.

    The row-wise copy, which the forward reads, is verl's MXFP4 ``(data, scale)``. With ``needs_backward``, the
    column-wise copy that the backward GEMM reads comes from Primus-Turbo's quantizer: an activation (``group_lens``
    given) along each expert's tokens after the Hadamard transform, a weight along its output features.
    """

    @staticmethod
    def forward(ctx, t, data, scale, group_lens, group_offs, needs_backward):
        # the column-wise copy gets no gradient; autograd would otherwise pass a full-size zero tensor for it
        ctx.set_materialize_grads(False)
        pt = _turbo()
        rowwise = _operand(data, scale, group_lens, group_offs)
        if not needs_backward:
            return rowwise, None
        columnwise = pt.QuantizedTensor.quantize(
            t.detach(),
            torch.float4_e2m1fn_x2,
            pt.mx,
            axis=-2,
            group_lens=group_lens,
            block_size=32,
            scaling_recipe=pt.recipe(use_rht=group_lens is not None),
        )
        ctx.mark_non_differentiable(columnwise)
        return rowwise, columnwise

    @staticmethod
    def backward(ctx, grad_rowwise, grad_columnwise):
        return grad_rowwise, None, None, None, None, None


def _mxfp4_backward_gemm(x, weight, x_q, x_scale, weight_q, weight_scale, group_lens, group_offs, *, needs_backward):
    """``x @ weight^T`` per group in FP32 on the MXFP4 operands, differentiated by ``grouped_gemm_fp4`` in MXFP4."""
    pt = _turbo()
    return pt.ops.grouped_gemm_fp4(
        pt.QuantizedTensorPair(*_MXFP4Operands.apply(x, x_q, x_scale, group_lens, group_offs, needs_backward)),
        pt.QuantizedTensorPair(*_MXFP4Operands.apply(weight, weight_q, weight_scale, None, None, needs_backward)),
        group_lens,
        group_offs,
        trans_b=True,
        out_dtype=torch.float32,
        config=pt.config,
    )


class _SwiGLU(torch.autograd.Function):
    """``silu(gate) * up`` on the FP32 gate/up output, rounded to BF16; the backward reads that output in BF16."""

    @staticmethod
    def forward(ctx, h):
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(h.to(torch.bfloat16))
        gate, up = h.chunk(2, dim=-1)
        return (F.silu(gate) * up).to(torch.bfloat16)

    @staticmethod
    def backward(ctx, grad):
        (h,) = ctx.saved_tensors
        gate, up = h.float().chunk(2, dim=-1)
        sigmoid = torch.sigmoid(gate)
        grad = grad.float()
        grad_gate = grad * up * sigmoid * (1.0 + gate * (1.0 - sigmoid))
        grad_up = grad * gate * sigmoid
        return torch.cat([grad_gate, grad_up], dim=-1)


class _ApplyProbs(torch.autograd.Function):
    """``probs * y`` on the FP32 down GEMM output ``y``, rounded to BF16.

    The backward recomputes ``y`` from its MXFP4 operands, which costs one MXFP4 GEMM and spares keeping a
    ``[tokens, hidden]`` tensor until the backward.
    """

    @staticmethod
    def forward(ctx, y, probs, act_q, act_scale, weight_q, weight_scale, group_lens, group_offs):
        ctx.save_for_backward(probs, act_q, act_scale, weight_q, weight_scale, group_lens, group_offs)
        return (y * probs.unsqueeze(-1)).to(torch.bfloat16)

    @staticmethod
    def backward(ctx, grad_out):
        probs, *operands = ctx.saved_tensors
        grad_out = grad_out.float()
        grad_probs = None
        if ctx.needs_input_grad[1]:
            grad_probs = (grad_out * _gemm_fp32(*operands)).sum(dim=-1).to(probs.dtype)
        return grad_out * probs.unsqueeze(-1), grad_probs, None, None, None, None, None, None


class _NoTokens(torch.autograd.Function):
    """The MLP of a rank whose experts got no tokens: an empty output, and zero gradients for every input."""

    @staticmethod
    def forward(ctx, x, probs, fc1_weight, fc2_weight):
        ctx.inputs = [(t.shape, t.dtype) for t in (x, probs, fc1_weight, fc2_weight)]
        return x.new_zeros(0, fc2_weight.shape[1])

    @staticmethod
    def backward(ctx, grad_out):
        return tuple(grad_out.new_zeros(shape, dtype=dtype) for shape, dtype in ctx.inputs)


def mxfp4_grouped_mlp(
    x: torch.Tensor,
    probs: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    fc1_weights: list[torch.Tensor],
    fc2_weights: list[torch.Tensor],
    backward: str,
) -> torch.Tensor:
    """``probs * (MXFP4(silu(gate) * up) @ fc2^T)`` with ``gate, up = MXFP4(x) @ MXFP4(fc1)^T``, per expert.

    ``x`` is ``[tokens, hidden]`` (BF16) with the tokens grouped by expert and ``probs`` their router
    probabilities; ``group_lens`` (int64, on the GPU) holds the tokens of each expert and ``group_offs``
    (``[0, *cumsum]``) their offsets. ``fc1_weights`` are the experts' ``[2 * ffn, hidden]`` gate/up projections
    (gate rows first), ``fc2_weights`` their ``[hidden, ffn]`` down projections; ``hidden`` and ``ffn`` must be
    multiples of 128. ``backward`` is one of ``BACKWARD_MODES``.
    """
    if backward not in BACKWARD_MODES:
        raise ValueError(f"MXFP4 backward must be one of {BACKWARD_MODES}, got {backward!r}")
    fc1_weight, fc2_weight = torch.stack(fc1_weights), torch.stack(fc2_weights)
    if x.shape[0] == 0:
        # fp4_quant cannot launch on an empty input
        return _NoTokens.apply(x, probs, fc1_weight, fc2_weight)
    if backward == "dequantized":
        gemm = _DequantizedBackwardGemm.apply
    else:
        # The column-wise copies only serve the backward, e.g. not log-probs under no_grad.
        needs_backward = torch.is_grad_enabled() and any(t.requires_grad for t in (x, probs, fc1_weight, fc2_weight))
        gemm = functools.partial(_mxfp4_backward_gemm, needs_backward=needs_backward)
    x, probs = x.contiguous(), probs.contiguous()
    with torch.no_grad():
        x_q, w1_q = fp4_quant(x), fp4_quant(fc1_weight)
    h = gemm(x, fc1_weight, *x_q, *w1_q, group_lens, group_offs)
    act = _SwiGLU.apply(h)
    with torch.no_grad():
        act_q, w2_q = fp4_quant(act), fp4_quant(fc2_weight)
    y = gemm(act, fc2_weight, *act_q, *w2_q, group_lens, group_offs)
    return _ApplyProbs.apply(y, probs, *act_q, *w2_q, group_lens, group_offs)
