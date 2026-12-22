# Copyright 2026 Amazon.com Inc and/or its affiliates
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
"""Preserve logit-gradient residuals through the BF16 fused head backward."""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _assert_gradient(actual, expected):
    a, b = actual.double(), expected.double()
    delta = a - b
    assert torch.isfinite(a).all()
    assert (delta.norm() / b.norm().clamp_min(1e-30)).item() <= 0.005
    assert delta.abs().max().item() <= 0.02 * b.abs().max().item() + 1e-7


def _split(x):
    high = x.bfloat16()
    residual = x - high.float()
    middle = residual.bfloat16()
    low = (residual - middle.float()).bfloat16()
    return torch.stack((high, middle, low))


def test_retains_gradient_residual_after_cancellation():
    from verl.workers.kernel.linear_cross_entropy.triton.compensated_mm import compensated_mm

    a = torch.tensor([[1.0, -0.999]], device="cuda")
    b = torch.ones((2, 65), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((1, 65), device="cuda")
    compensated_mm(_split(a), b, out)
    reference = a @ b.float()
    _assert_gradient(out, reference)
    # A single BF16 cast discards the entire nonzero result in this case.
    assert torch.count_nonzero(a.bfloat16() @ b) == 0
    assert torch.count_nonzero(out) == out.numel()


@pytest.mark.parametrize("vocab", [512, 9777])
def test_identical_head_rows_have_zero_hidden_gradient(vocab):
    """A shared logit shift cannot change the selected log probability."""
    from verl.workers.kernel.linear_cross_entropy import linear_cross_entropy

    hidden = torch.zeros(67, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.ones(vocab, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    labels = torch.arange(67, device="cuda") % weight.shape[0]
    logprobs, _ = linear_cross_entropy(hidden, weight, labels, impl_backend="triton")
    (-logprobs.mean()).backward()

    # Every logit has the same dependence on hidden, so the exact gradient is
    # zero. Rounding the selected-logit derivative to BF16 before the GEMM
    # destroys its cancellation with the other vocabulary entries.
    torch.testing.assert_close(hidden.grad.float(), torch.zeros_like(hidden.float()), rtol=0, atol=1e-7)


@pytest.mark.parametrize("vocab", [512, 9777])
def test_fused_gradients_preserve_bf16_rounding(vocab):
    """Check both gradient products against an independent FP64 head oracle."""
    from verl.workers.kernel.linear_cross_entropy import linear_cross_entropy

    generator = torch.Generator().manual_seed(1)
    hidden = torch.randn(67, 128, generator=generator).bfloat16().cuda().requires_grad_()
    weight = (torch.randn(vocab, 128, generator=generator) * 0.02).bfloat16().cuda().requires_grad_()
    labels = torch.randint(vocab, (67,), generator=generator).cuda()
    factors = torch.arange(67, device="cuda").remainder(5).float() / 4
    upstream = -factors / factors.sum()
    logprobs, _ = linear_cross_entropy(hidden, weight, labels, impl_backend="triton")
    logprobs.backward(upstream)

    # Use the exact BF16 operands and FP32 upstream derivative, but compute
    # normalization and both products in FP64. This reference does not use
    # the split or compensated-matmul implementation.
    h, w = hidden.detach().double(), weight.detach().double()
    probabilities = (h @ w.T).softmax(-1)
    derivative = -probabilities * upstream.double()[:, None]
    derivative.scatter_add_(1, labels[:, None], upstream.double()[:, None])
    expected_hidden = (derivative @ w).to(hidden.dtype)
    expected_weight = (derivative.T @ h).to(weight.dtype)
    live = factors > 0
    agreement = {}
    for name, actual, expected in (
        ("hidden", hidden.grad[live], expected_hidden[live]),
        ("weight", weight.grad, expected_weight),
    ):
        _assert_gradient(actual, expected)
        # FP32 arithmetic can land on the other side of a BF16 rounding
        # boundary. Allow a small fraction, but reject the widespread loss
        # of residuals caused by rounding dlogits to a single BF16 plane.
        agreement[name] = (actual == expected).float().mean().item()
    assert all(fraction >= 0.99 for fraction in agreement.values()), agreement


@pytest.mark.parametrize("vocab", [512, 9777])
@pytest.mark.parametrize("return_fp32", [False, True])
def test_split_backward_honors_requested_gradient_dtype(vocab, return_fp32, monkeypatch):
    from verl.workers.kernel.linear_cross_entropy.triton import lce_cuda

    monkeypatch.setattr(lce_cuda._config, "_backward", lce_cuda.BackwardEnum._Split_Dlogits_N)
    generator = torch.Generator().manual_seed(1)
    hidden = torch.randn(67, 128, generator=generator).bfloat16().cuda()
    weight = (torch.randn(vocab, 128, generator=generator) * 0.02).bfloat16().cuda()
    labels = torch.randint(vocab, (67, 1), generator=generator).cuda()
    reduction = lce_cuda.get_entropy_reduction_enum_number("none")
    _, _, maximum, accumulate, entropy_b = lce_cuda.efficient_entropy_forward(hidden, weight, labels, reduction)
    upstream = -torch.linspace(0.5, 1.5, 67, device="cuda")[:, None] / 67
    d_hidden, d_weight, d_bias = lce_cuda.efficient_entropy_backward(
        upstream,
        torch.zeros(67, device="cuda"),
        hidden,
        weight,
        labels,
        maximum,
        accumulate,
        entropy_b,
        reduction,
        should_return_fp32_grad=return_fp32,
    )

    expected_dtype = torch.float32 if return_fp32 else torch.bfloat16
    assert d_hidden.dtype == d_weight.dtype == expected_dtype
    assert d_bias is None
    h, w = hidden.double(), weight.double()
    derivative = -(h @ w.T).softmax(-1) * upstream.double()
    derivative.scatter_add_(1, labels, upstream.double())
    _assert_gradient(d_hidden, (derivative @ w).to(expected_dtype))
    _assert_gradient(d_weight, (derivative.T @ h).to(expected_dtype))


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_compensated_matmul_tails_strides_and_accumulation(transpose, dtype):
    from verl.workers.kernel.linear_cross_entropy.triton.compensated_mm import compensated_mm

    torch.manual_seed(79)
    a = torch.randn((97, 17) if transpose else (17, 97), device="cuda")
    if transpose:
        a = a.T
    b = torch.randn((65, 97), device="cuda", dtype=torch.bfloat16).T
    old = torch.randn((17, 65), device="cuda", dtype=dtype)
    out = old.clone()
    parts = _split(a.T).transpose(1, 2) if transpose else _split(a)
    compensated_mm(parts, b, out, add=True)
    _assert_gradient(out, (a @ b.float() + old.float()).to(dtype))


@pytest.mark.parametrize("vocab", [512, 9777])
@pytest.mark.parametrize("entropy", [False, True])
@pytest.mark.parametrize("head_grad", [False, True])
def test_fused_bf16_full_gradients_match_fp32(vocab, entropy, head_grad):
    from verl.workers.kernel.linear_cross_entropy import linear_cross_entropy

    torch.manual_seed(83)
    hidden = torch.randn(67, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(vocab, 128, device="cuda", dtype=torch.bfloat16) * 0.02
    labels = torch.randint(vocab, (67,), device="cuda")
    factors = torch.arange(67, device="cuda").remainder(5).float() / 4
    entropy_factors = torch.linspace(-0.01, 0.02, 67, device="cuda")
    outputs = []
    for fused in [False, True]:
        x = hidden.clone().requires_grad_()
        w = weight.clone().requires_grad_(head_grad)
        if fused:
            logp, ent = linear_cross_entropy(x, w, labels, impl_backend="triton")
        else:
            logits = F.linear(x.float(), w.float())
            logp = -F.cross_entropy(logits, labels, reduction="none")
            all_logp = logits.log_softmax(-1)
            ent = -(all_logp.exp() * all_logp).sum(-1)
        loss = -(logp * factors).sum() / factors.sum()
        if entropy:
            loss += (ent * entropy_factors).sum()
        loss.backward()
        outputs.append((loss.detach(), x.grad, w.grad))
    torch.testing.assert_close(outputs[1][0], outputs[0][0], rtol=0, atol=2e-5)
    _assert_gradient(outputs[1][1], outputs[0][1])
    if head_grad:
        _assert_gradient(outputs[1][2], outputs[0][2])
