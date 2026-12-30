# Copyright 2026 Individual Contributor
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
"""TileLang split-half RoPE for packed Hugging Face Qwen3 and Llama attention."""

import sys
from contextvars import ContextVar
from functools import lru_cache, wraps
from types import MethodType

import torch

from verl.utils.distributed.device import get_torch_device

_ACTIVE = ContextVar("verl_tilelang_rope", default=False)


@lru_cache(maxsize=64)
def _kernel(device, q_heads, k_heads, dim, backward):
    from verl.workers.kernel.rope_cuda import rotary_qk

    with get_torch_device().device(device):
        return rotary_qk(q_heads, k_heads, dim, backward)


def _rotate(q, k, cos, sin, backward):
    kernel = _kernel(q.device, q.shape[1], k.shape[1], q.shape[-1], backward)
    out_q, out_k = kernel(q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), cos, sin)
    return out_q.transpose(1, 2), out_k.transpose(1, 2)


class _RotaryQK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _rotate(q, k, cos, sin, False)

    @staticmethod
    def backward(ctx, dq, dk):
        cos, sin = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Preserve higher-order derivatives on the native torch path.
            def adjoint(grad):
                a, b = (grad * sin[:, None]).chunk(2, dim=-1)
                return grad * cos[:, None] + torch.cat((b, -a), dim=-1)

            return adjoint(dq), adjoint(dk), None, None
        dq, dk = _rotate(dq, dk, cos, sin, True)
        return dq, dk, None, None


def _supported(q, k, cos, sin):
    # Only packed BSHD projections, transposed to BHSD by the HF attention layer.
    # Keep eager behavior for partial or learnable rotary embeddings and other layouts.
    return (
        q.is_cuda
        and q.dtype == k.dtype == cos.dtype == sin.dtype == torch.bfloat16
        and q.device == k.device == cos.device == sin.device
        and not (cos.requires_grad or sin.requires_grad)
        and q.ndim == k.ndim == 4
        and q.shape[0] == k.shape[0] == 1
        and q.shape[-1] in (64, 128, 256)
        and q.shape[2:] == k.shape[2:]
        and cos.shape == sin.shape == (1, q.shape[2], q.shape[3])
        and cos.is_contiguous()
        and sin.is_contiguous()
        and q.stride(1) == k.stride(1) == q.size(-1)
        and q.stride(-1) == k.stride(-1) == 1
        and q.numel() > 0
        and k.numel() > 0
        and q.numel() + k.numel() < 2**31
    )


def _attention_forward(self, *args, **kwargs):
    # Enter at the attention module, so checkpoint recomputation gets the same scope.
    if torch.compiler.is_compiling():
        return type(self).forward(self, *args, **kwargs)
    token = _ACTIVE.set(True)
    try:
        return type(self).forward(self, *args, **kwargs)
    finally:
        _ACTIVE.reset(token)


def patch_tilelang_rope(model):
    """Enable the fast path only inside opted-in, stock attention instances."""
    module_name = type(model).__module__
    if module_name not in ("transformers.models.qwen3.modeling_qwen3", "transformers.models.llama.modeling_llama"):
        return
    module = sys.modules[module_name]
    original = module.apply_rotary_pos_emb
    if not getattr(original, "_verl_tilelang", False):
        if getattr(original, "__module__", None) != module_name:
            return  # Preserve custom kernels such as Liger.

        @wraps(original)
        def apply(q, k, cos, sin, *args, **kwargs):
            if (
                not torch.compiler.is_compiling()
                and _ACTIVE.get()
                and not args
                and not kwargs
                and _supported(q, k, cos, sin)
            ):
                return _RotaryQK.apply(q, k, cos, sin)
            return original(q, k, cos, sin, *args, **kwargs)

        apply._verl_tilelang = True
        module.apply_rotary_pos_emb = apply

    for layer in model.model.layers:
        attn = layer.self_attn
        if type(attn).__module__ == module_name and "forward" not in vars(attn):
            attn.forward = MethodType(_attention_forward, attn)
