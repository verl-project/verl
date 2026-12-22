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

"""W4A4 MXFP4 routed-expert MLP on gfx950: forward against an FP32 emulation and AITER's a4w4 fused MoE, and the
gradients of both backward modes."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("primus_turbo")
if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
    pytest.skip("W4A4 MXFP4 training needs a gfx950 GPU", allow_module_level=True)

from verl.workers.engine.megatron.utils.real_mxfp4.grouped_mlp import mxfp4_grouped_mlp  # noqa: E402
from verl.workers.qat.kernel.fp4 import fp4_quant  # noqa: E402

NUM_EXPERTS, HIDDEN, FFN, TOPK = 8, 512, 256, 2


def _qdq(t: torch.Tensor) -> torch.Tensor:
    return fp4_quant(t, dequant=True).float()


def _problem(tokens, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(tokens, HIDDEN, device="cuda").bfloat16()
    w13 = (torch.randn(NUM_EXPERTS, 2 * FFN, HIDDEN, device="cuda") * HIDDEN**-0.5).bfloat16()
    w2 = (torch.randn(NUM_EXPERTS, HIDDEN, FFN, device="cuda") * FFN**-0.5).bfloat16()
    logits = torch.randn(tokens, NUM_EXPERTS, device="cuda")
    logits[:, 3] = -1e9  # an expert without tokens
    topk_w, topk_ids = logits.softmax(-1).topk(TOPK, dim=-1)
    topk_w = topk_w / topk_w.sum(-1, keepdim=True)
    order = torch.argsort(topk_ids.flatten(), stable=True)
    lens = torch.bincount(topk_ids.flatten(), minlength=NUM_EXPERTS).long()
    return x, w13, w2, topk_w, topk_ids, order, lens, F.pad(lens.cumsum(0), (1, 0))


def _emulate(x_perm, probs, lens, w13, w2):
    outs, start = [], 0
    for g, n in enumerate(lens.tolist()):
        if n == 0:  # fp4_quant launches no kernel for an empty input
            continue
        h = _qdq(x_perm[start : start + n]) @ _qdq(w13[g]).t()
        start += n
        gate, up = h.chunk(2, dim=-1)
        act = (F.silu(gate) * up).bfloat16()
        outs.append(_qdq(act) @ _qdq(w2[g]).t())
    return (torch.cat(outs) * probs[:, None]).bfloat16()


@pytest.mark.parametrize("tokens", [61, 1000])
def test_forward_matches_fp32_emulation(tokens):
    x, w13, w2, topk_w, _, order, lens, offs = _problem(tokens)
    x_perm, probs = x[order // TOPK], topk_w.flatten()[order]
    with torch.no_grad():
        out = mxfp4_grouped_mlp(x_perm, probs, lens, offs, list(w13.unbind(0)), list(w2.unbind(0)), "dequantized")
    torch.testing.assert_close(out, _emulate(x_perm, probs, lens, w13, w2), rtol=0, atol=0)


def test_forward_matches_aiter_a4w4_fused_moe():
    aiter_fused_moe = pytest.importorskip("aiter.fused_moe")
    from aiter import ActivationType, QuantType, dtypes
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility.fp4_utils import e8m0_shuffle

    x, w13, w2, topk_w, topk_ids, order, lens, offs = _problem(500)
    # one route per token, so AITER sums nothing across routes and both sides must agree exactly
    top1 = topk_ids[:, :1].contiguous()
    order, lens = torch.argsort(top1.flatten(), stable=True), torch.bincount(top1.flatten(), minlength=NUM_EXPERTS)
    offs = F.pad(lens.cumsum(0), (1, 0)).long()
    ones = torch.ones(x.shape[0], device="cuda")
    with torch.no_grad():
        ours = mxfp4_grouped_mlp(x[order], ones, lens.long(), offs, list(w13.unbind(0)), list(w2.unbind(0)), "mxfp4")
    ours = torch.empty_like(ours).index_copy_(0, order, ours)

    def rollout_weights(w):
        packed, scale = fp4_quant(w)
        shuffled = shuffle_weight(packed.view(torch.float4_e2m1fn_x2), layout=(16, 16))
        shuffled.is_shuffled = True
        rows = w.shape[0] * w.shape[1]
        return shuffled, e8m0_shuffle(scale.view(rows, -1)).view(*w.shape[:2], -1)

    # vLLM's AITER_MXFP4_MXFP4 experts: the weights as above, MXFP4 activations requested explicitly
    (w1q, w1s), (w2q, w2s) = rollout_weights(w13), rollout_weights(w2)
    theirs = aiter_fused_moe.fused_moe(
        x, w1q, w2q, ones[:, None], top1.int(), None, ActivationType.Silu, QuantType.per_1x32, False, w1s, w2s,
        None, None, dtype=torch.bfloat16, quant_dtype_a=dtypes.fp4x2,
    )  # fmt: skip
    torch.testing.assert_close(ours, theirs, rtol=0, atol=0)


def _grads(backward, x_perm, probs, lens, offs, w13, w2, grad_out):
    x_perm = x_perm.detach().requires_grad_()
    probs = probs.detach().requires_grad_()
    fc1 = [w.detach().requires_grad_() for w in w13.unbind(0)]
    fc2 = [w.detach().requires_grad_() for w in w2.unbind(0)]
    out = mxfp4_grouped_mlp(x_perm, probs, lens, offs, fc1, fc2, backward)
    out.backward(grad_out)
    grads = x_perm.grad, probs.grad, torch.stack([w.grad for w in fc1]), torch.stack([w.grad for w in fc2])
    return out, grads


def _reference_grads(x_perm, probs, lens, w13, w2, grad_out):
    """Gradients of the quantized forward, taken in FP32 w.r.t. the dequantized operands."""
    x_perm = x_perm.float().requires_grad_()
    probs = probs.detach().clone().requires_grad_()
    w13, w2 = w13.float().requires_grad_(), w2.float().requires_grad_()

    def ste(t):
        return t + (_qdq(t.detach().bfloat16()) - t).detach()

    outs, start = [], 0
    for g, n in enumerate(lens.tolist()):
        if n == 0:
            continue
        h = ste(x_perm[start : start + n]) @ ste(w13[g]).t()
        start += n
        gate, up = h.chunk(2, dim=-1)
        act = F.silu(gate) * up
        act = act + (act.bfloat16().float() - act).detach()
        outs.append(ste(act) @ ste(w2[g]).t())
    (torch.cat(outs) * probs[:, None]).backward(grad_out.float())
    return x_perm.grad, probs.grad, w13.grad, w2.grad


@pytest.mark.parametrize("backward, tolerance", [("dequantized", 0.02), ("mxfp4", 0.35)])
def test_backward_against_fp32_reference(backward, tolerance):
    x, w13, w2, topk_w, _, order, lens, offs = _problem(1000)
    x_perm, probs = x[order // TOPK], topk_w.flatten()[order]
    grad_out = torch.randn(x_perm.shape[0], HIDDEN, device="cuda").bfloat16()
    _, got = _grads(backward, x_perm, probs, lens, offs, w13, w2, grad_out)
    want = _reference_grads(x_perm, probs, lens, w13, w2, grad_out)
    for name, a, b in zip(("x", "probs", "fc1", "fc2"), got, want, strict=True):
        error = ((a.float() - b).norm() / b.norm()).item()
        # probs only depend on the forward, which both modes compute exactly
        limit = 1e-5 if name == "probs" else tolerance
        assert error < limit, f"{backward} grad {name}: relative error {error:.3e}"
    assert torch.equal(got[2][3], torch.zeros_like(got[2][3]))


def test_backward_modes_share_the_forward():
    x, w13, w2, topk_w, _, order, lens, offs = _problem(1000)
    x_perm, probs = x[order // TOPK], topk_w.flatten()[order]
    grad_out = torch.randn(x_perm.shape[0], HIDDEN, device="cuda").bfloat16()
    dequantized, _ = _grads("dequantized", x_perm, probs, lens, offs, w13, w2, grad_out)
    mxfp4, _ = _grads("mxfp4", x_perm, probs, lens, offs, w13, w2, grad_out)
    torch.testing.assert_close(mxfp4, dequantized, rtol=0, atol=0)


@pytest.mark.parametrize("backward", ["dequantized", "mxfp4"])
def test_forward_does_not_depend_on_grad_mode(backward):
    x, w13, w2, topk_w, _, order, lens, offs = _problem(64)
    x_perm, probs = x[order // TOPK], topk_w.flatten()[order]
    fc1 = [w.detach().requires_grad_() for w in w13.unbind(0)]
    fc2 = [w.detach().requires_grad_() for w in w2.unbind(0)]
    with torch.no_grad():
        no_grad = mxfp4_grouped_mlp(x_perm, probs, lens, offs, fc1, fc2, backward)
    assert no_grad.grad_fn is None
    out = mxfp4_grouped_mlp(x_perm, probs, lens, offs, fc1, fc2, backward)
    torch.testing.assert_close(no_grad, out, rtol=0, atol=0)


def test_mxfp4_backward_quantizes_its_operands_only_for_a_backward(monkeypatch):
    from primus_turbo.pytorch.core import QuantizedTensor

    calls = []
    quantize = QuantizedTensor.quantize.__func__

    def counting_quantize(cls, *args, **kwargs):
        calls.append(kwargs.get("group_lens") is not None)
        return quantize(cls, *args, **kwargs)

    monkeypatch.setattr(QuantizedTensor, "quantize", classmethod(counting_quantize))
    x, w13, w2, topk_w, _, order, lens, offs = _problem(64)
    x_perm, probs = x[order // TOPK], topk_w.flatten()[order]
    fc1 = [w.detach().requires_grad_() for w in w13.unbind(0)]
    fc2 = [w.detach().requires_grad_() for w in w2.unbind(0)]
    with torch.no_grad():
        mxfp4_grouped_mlp(x_perm, probs, lens, offs, fc1, fc2, "mxfp4")
    assert calls == []
    # with a backward, the column-wise copies of both GEMMs' activations and weights, and nothing that
    # grouped_gemm_fp4 would derive itself
    mxfp4_grouped_mlp(x_perm, probs, lens, offs, fc1, fc2, "mxfp4").sum().backward()
    assert sorted(calls) == [False, False, True, True]


@pytest.mark.parametrize("backward", ["dequantized", "mxfp4"])
def test_no_tokens(backward):
    _, w13, w2, *_ = _problem(4)
    lens = torch.zeros(NUM_EXPERTS, dtype=torch.long, device="cuda")
    x = torch.empty(0, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    probs = torch.empty(0, device="cuda", requires_grad=True)
    fc1 = [w.detach().requires_grad_() for w in w13.unbind(0)]
    out = mxfp4_grouped_mlp(x, probs, lens, F.pad(lens.cumsum(0), (1, 0)), fc1, list(w2.unbind(0)), backward)
    out.sum().backward()
    assert out.shape == (0, HIDDEN) and torch.count_nonzero(fc1[0].grad) == 0
