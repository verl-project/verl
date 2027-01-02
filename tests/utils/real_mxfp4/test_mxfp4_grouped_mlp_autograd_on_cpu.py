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

"""The autograd of the W4A4 MXFP4 routed-expert MLP, on the CPU with the MXFP4 kernels replaced by exact stand-ins.

With the quantization as the identity, the dequantized backward is the gradient of the BF16 MLP, so these tests check
how the pieces are wired: the operands of each GEMM, SwiGLU on the FP32 gate/up output, the router probabilities on
the down projection's output, and a gradient for every expert weight. The MXFP4 backward runs inside Primus-Turbo's
grouped_gemm_fp4 and is tested on gfx950 (test_mxfp4_grouped_mlp_on_gpu.py).
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from verl.workers.engine.megatron.utils.real_mxfp4 import grouped_mlp

NUM_EXPERTS, HIDDEN, FFN = 4, 64, 32
LENS = [5, 0, 7, 3]


def _groups(group_offs):
    return list(zip(group_offs[:-1].tolist(), group_offs[1:].tolist(), strict=True))


def _gemm_fp32(a, a_scale, b, b_scale, group_lens, group_offs):
    out = torch.empty(a.shape[0], b.shape[1])
    for g, (start, end) in enumerate(_groups(group_offs)):
        out[start:end] = a[start:end].float() @ b[g].float().t()
    return out


def _grouped_gemm(a, b, group_lens, group_offs, trans_b=False):
    assert not trans_b
    out = torch.empty(a.shape[0], b.shape[-1], dtype=a.dtype)
    for g, (start, end) in enumerate(_groups(group_offs)):
        out[start:end] = (a[start:end].float() @ b[g].float()).to(a.dtype)
    return out


def _grouped_gemm_variable_k(a, b, group_lens, group_offs, trans_c=False):
    out = torch.stack([a[start:end].float().t() @ b[start:end].float() for start, end in _groups(group_offs)])
    return (out.transpose(1, 2) if trans_c else out).contiguous().to(a.dtype)


@pytest.fixture
def exact_kernels(monkeypatch):
    ops = SimpleNamespace(grouped_gemm=_grouped_gemm, grouped_gemm_variable_k=_grouped_gemm_variable_k)
    monkeypatch.setattr(grouped_mlp, "_turbo", lambda: SimpleNamespace(ops=ops))
    monkeypatch.setattr(grouped_mlp, "fp4_quant", lambda t: (t.detach().clone(), torch.ones(())))
    monkeypatch.setattr(grouped_mlp, "_dequantize", lambda data, scale: data.bfloat16())
    monkeypatch.setattr(grouped_mlp, "_gemm_fp32", _gemm_fp32)


def _inputs(lens):
    torch.manual_seed(0)
    group_lens = torch.tensor(lens)
    rows = sum(lens)
    x = torch.randn(rows, HIDDEN).bfloat16().requires_grad_()
    probs = torch.rand(rows).requires_grad_()
    fc1 = [(torch.randn(2 * FFN, HIDDEN) * HIDDEN**-0.5).bfloat16().requires_grad_() for _ in range(NUM_EXPERTS)]
    fc2 = [(torch.randn(HIDDEN, FFN) * FFN**-0.5).bfloat16().requires_grad_() for _ in range(NUM_EXPERTS)]
    return x, probs, group_lens, F.pad(group_lens.cumsum(0), (1, 0)), fc1, fc2


def _reference(x, probs, group_offs, fc1, fc2):
    """The BF16 MLP in FP32, with the forward's rounding of the activation to BF16 straight-through."""
    x = x.detach().float().requires_grad_()
    probs = probs.detach().clone().requires_grad_()
    fc1 = [w.detach().float().requires_grad_() for w in fc1]
    fc2 = [w.detach().float().requires_grad_() for w in fc2]
    outs = []
    for g, (start, end) in enumerate(_groups(group_offs)):
        gate, up = (x[start:end] @ fc1[g].t()).chunk(2, dim=-1)
        act = F.silu(gate) * up
        act = act + (act.bfloat16().float() - act).detach()
        outs.append(act @ fc2[g].t())
    return torch.cat(outs) * probs[:, None], (x, probs, fc1, fc2)


def _relative_error(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def test_dequantized_backward_is_the_gradient_of_the_mlp(exact_kernels):
    x, probs, group_lens, group_offs, fc1, fc2 = _inputs(LENS)
    out = grouped_mlp.mxfp4_grouped_mlp(x, probs, group_lens, group_offs, fc1, fc2, "dequantized")
    grad = torch.randn_like(out)
    out.backward(grad)
    ref, (ref_x, ref_probs, ref_fc1, ref_fc2) = _reference(x, probs, group_offs, fc1, fc2)
    ref.backward(grad.float())

    assert out.dtype == torch.bfloat16 and _relative_error(out, ref) < 1e-2
    assert _relative_error(x.grad, ref_x.grad) < 2e-2
    assert _relative_error(probs.grad, ref_probs.grad) < 1e-2
    for g in (0, 2, 3):
        assert _relative_error(fc1[g].grad, ref_fc1[g].grad) < 2e-2
        assert _relative_error(fc2[g].grad, ref_fc2[g].grad) < 2e-2
    # the expert without tokens gets zero gradients rather than none
    assert torch.count_nonzero(fc1[1].grad) == 0 and torch.count_nonzero(fc2[1].grad) == 0


def test_no_grad_forward_matches_and_keeps_no_graph(exact_kernels):
    x, probs, group_lens, group_offs, fc1, fc2 = _inputs(LENS)
    with torch.no_grad():
        no_grad = grouped_mlp.mxfp4_grouped_mlp(x, probs, group_lens, group_offs, fc1, fc2, "dequantized")
    assert no_grad.grad_fn is None
    out = grouped_mlp.mxfp4_grouped_mlp(x, probs, group_lens, group_offs, fc1, fc2, "dequantized")
    torch.testing.assert_close(no_grad, out, rtol=0, atol=0)


@pytest.mark.parametrize("backward", ["dequantized", "mxfp4"])
def test_no_tokens_give_zero_gradients(exact_kernels, backward):
    x, probs, group_lens, group_offs, fc1, fc2 = _inputs([0] * NUM_EXPERTS)
    out = grouped_mlp.mxfp4_grouped_mlp(x, probs, group_lens, group_offs, fc1, fc2, backward)
    assert out.shape == (0, HIDDEN)
    out.sum().backward()
    assert x.grad.shape == x.shape and probs.grad.shape == probs.shape
    for w in (*fc1, *fc2):
        assert w.grad.shape == w.shape and torch.count_nonzero(w.grad) == 0


def test_unknown_backward_is_rejected(exact_kernels):
    with pytest.raises(ValueError, match="must be one of"):
        grouped_mlp.mxfp4_grouped_mlp(*_inputs(LENS), "bf16")
