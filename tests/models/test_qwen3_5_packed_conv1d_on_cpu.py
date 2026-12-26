# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""CPU unit tests for Qwen3.5 single-launch packed causal conv1d fallback."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from verl.workers.engine.fsdp.models.qwen3_5 import _packed_causal_conv1d_fallback, _split_packed_args


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("kernel_size,dilation", [(4, 1), (3, 2), (1, 1)])
@pytest.mark.parametrize("seqlens", [[37, 64, 1, 100, 3, 25], [128], [4, 0, 7]])
def test_packed_causal_conv1d_fallback_matches_per_segment(bias, dtype, kernel_size, dilation, seqlens):
    """Verify forward/backward equivalence against the per-segment conv1d loop."""
    torch.manual_seed(0)
    channels = 32
    padding = (kernel_size - 1) * dilation
    conv = nn.Conv1d(
        channels,
        channels,
        kernel_size=kernel_size,
        groups=channels,
        padding=padding,
        dilation=dilation,
        bias=bias,
    ).to(dtype)

    cu = [0]
    for length in seqlens:
        cu.append(cu[-1] + length)
    total_tokens = cu[-1]
    cu_t = torch.tensor(cu, dtype=torch.long)

    x_ref = torch.randn(1, channels, total_tokens, dtype=dtype, requires_grad=True)
    x_new = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(1, channels, total_tokens, dtype=dtype)

    ref_outs = [
        F.silu(conv(seg)[:, :, : seg.shape[-1]])
        for (seg,) in _split_packed_args(cu_t, (x_ref,), cu_seqlens_cpu=cu_t, dim=2)
        if seg.shape[-1] > 0
    ]
    y_ref = torch.cat(ref_outs, dim=-1)
    y_ref.backward(grad_out)
    w_grad_ref = conv.weight.grad.clone()
    b_grad_ref = conv.bias.grad.clone() if bias else None

    conv.zero_grad()
    call_count = 0
    orig_forward = conv.forward

    def counting_conv(inp):
        nonlocal call_count
        call_count += 1
        return orig_forward(inp)

    mod = SimpleNamespace(conv1d=conv)
    conv.forward = counting_conv
    try:
        y_new = _packed_causal_conv1d_fallback(mod, x_new, cu_t, cu_seqlens_cpu=cu_t)
        y_new.backward(grad_out)
    finally:
        conv.forward = orig_forward

    assert call_count == 1
    # Forward output and input gradients are computed per-token and should match tightly.
    fwd_atol, fwd_rtol = (1e-6, 1e-5) if dtype == torch.float32 else (1e-3, 1e-3)
    torch.testing.assert_close(y_new, y_ref, atol=fwd_atol, rtol=fwd_rtol)
    torch.testing.assert_close(x_new.grad, x_ref.grad, atol=fwd_atol, rtol=fwd_rtol)

    # Parameter gradients reduce across all T tokens; single-pass reduction vs per-segment
    # accumulation can differ by ~1 ULP of the accumulated gradient magnitude.
    param_atol, param_rtol = (1e-5, 1e-4) if dtype == torch.float32 else (1e-1, 5e-2)
    torch.testing.assert_close(conv.weight.grad, w_grad_ref, atol=param_atol, rtol=param_rtol)
    if bias:
        torch.testing.assert_close(conv.bias.grad, b_grad_ref, atol=param_atol, rtol=param_rtol)


def test_packed_causal_conv1d_fallback_nonstandard_padding_uses_loop():
    """Verify non-causal conv1d configs safely fall back to the per-segment loop."""
    torch.manual_seed(0)
    conv = nn.Conv1d(8, 8, kernel_size=4, groups=8, padding=2, bias=False)
    mod = SimpleNamespace(conv1d=conv)
    cu = torch.tensor([0, 5, 12], dtype=torch.long)
    x = torch.randn(1, 8, 12)

    ref_outs = [
        F.silu(conv(seg)[:, :, : seg.shape[-1]]) for (seg,) in _split_packed_args(cu, (x,), cu_seqlens_cpu=cu, dim=2)
    ]
    y_ref = torch.cat(ref_outs, dim=-1)
    y_new = _packed_causal_conv1d_fallback(mod, x, cu, cu_seqlens_cpu=cu)
    torch.testing.assert_close(y_new, y_ref, atol=0, rtol=0)


def test_packed_causal_conv1d_fallback_separator_overflow_no_nan():
    """Verify fp16 overflow in discarded separator positions cannot produce NaN grads."""
    conv = nn.Conv1d(1, 1, kernel_size=4, groups=1, padding=3, bias=False).half()
    with torch.no_grad():
        conv.weight.copy_(torch.tensor([[[2.0, 0.0, 0.0, 0.0]]], dtype=torch.float16))
    mod = SimpleNamespace(conv1d=conv)

    # Last token of segment 0 hits separator index (L0 + 2) via weight[0] -> 2 * 40000 = inf in fp16,
    # while all retained segment outputs stay finite (0.0).
    x = torch.zeros(1, 1, 6, dtype=torch.float16)
    x[0, 0, 2] = 40000.0
    x.requires_grad_(True)
    cu = torch.tensor([0, 3, 6], dtype=torch.long)

    y = _packed_causal_conv1d_fallback(mod, x, cu, cu_seqlens_cpu=cu)
    y.backward(torch.ones_like(y))

    assert torch.isfinite(y).all()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(conv.weight.grad).all()
