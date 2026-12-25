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
"""GPU tests for the FlashKL Triton kernel."""

import math

import pytest
import torch

from verl.workers.kernel.flash_kl.reference import flash_kl_reference

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="A CUDA GPU is required",
)


def _naive_kl(hidden_p, weight_p, hidden_q, weight_q):
    z_p = hidden_p.float() @ weight_p.float().t()
    z_q = hidden_q.float() @ weight_q.float().t()
    log_p = torch.log_softmax(z_p, dim=-1)
    log_q = torch.log_softmax(z_q, dim=-1)
    kl_pq = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
    kl_qp = (log_q.exp() * (log_q - log_p)).sum(dim=-1)
    return kl_pq, kl_qp


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("is_reverse", [False, True])
def test_flash_kl_matches_reference(dtype, is_reverse):
    triton = pytest.importorskip("triton")  # noqa: F841
    from verl.workers.kernel.flash_kl.triton import flash_kl

    torch.manual_seed(0)
    device = "cuda"
    num_tokens, dim, vocab = 33, 64, 1000  # vocab is intentionally not a multiple of BLOCK_V
    hp = torch.randn(num_tokens, dim, device=device).to(dtype)
    wp = torch.randn(vocab, dim, device=device).to(dtype)
    hq = torch.randn(num_tokens, dim, device=device).to(dtype)
    wq = torch.randn(vocab, dim, device=device).to(dtype)

    kl, lse_p, lse_q = flash_kl(hp, wp, hq, wq, is_reverse=is_reverse)
    ref_kl, ref_lse_p, ref_lse_q = flash_kl_reference(hp, wp, hq, wq, is_reverse=is_reverse)

    tol = 1e-2 if dtype == torch.float32 else 5e-2
    torch.testing.assert_close(kl, ref_kl, atol=tol, rtol=tol)
    torch.testing.assert_close(lse_p, ref_lse_p, atol=tol, rtol=tol)
    torch.testing.assert_close(lse_q, ref_lse_q, atol=tol, rtol=tol)


def test_flash_kl_matches_naive_full_logits():
    pytest.importorskip("triton")
    from verl.workers.kernel.flash_kl.triton import flash_kl

    torch.manual_seed(1)
    device = "cuda"
    num_tokens, dim, vocab = 8, 32, 257
    hp = torch.randn(num_tokens, dim, device=device)
    wp = torch.randn(vocab, dim, device=device)
    hq = torch.randn(num_tokens, dim, device=device)
    wq = torch.randn(vocab, dim, device=device)

    kl_pq, kl_qp = _naive_kl(hp, wp, hq, wq)
    kl, _, _ = flash_kl(hp, wp, hq, wq)
    kl_rev, _, _ = flash_kl(hp, wp, hq, wq, is_reverse=True)

    torch.testing.assert_close(kl, kl_pq, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(kl_rev, kl_qp, atol=1e-2, rtol=1e-2)


def test_identical_distributions_have_zero_kl():
    pytest.importorskip("triton")
    from verl.workers.kernel.flash_kl.triton import flash_kl

    torch.manual_seed(2)
    device = "cuda"
    hidden = torch.randn(6, 16, device=device)
    weight = torch.randn(53, 16, device=device)
    kl, _, _ = flash_kl(hidden, weight, hidden, weight)
    torch.testing.assert_close(kl, torch.zeros(6, device=device), atol=1e-4, rtol=0)


@pytest.mark.parametrize("is_reverse", [False, True])
def test_large_shared_logit_offset_is_centered(is_reverse):
    # Both distributions are uniform. At 2**27 float32 rounds
    # lse_q = 2**27 + log(2) up to 2**27, so KL has to be assembled from
    # centered terms instead of subtracting the log-sum-exp values.
    pytest.importorskip("triton")
    from verl.workers.kernel.flash_kl.triton import flash_kl

    hidden = torch.tensor([[1.0]], device="cuda", dtype=torch.float32)
    weight_p = torch.tensor([[0.0], [0.0]], device="cuda", dtype=torch.float32)
    weight_q = torch.tensor([[2.0**27], [2.0**27]], device="cuda", dtype=torch.float32)

    kl, _, _ = flash_kl(hidden, weight_p, hidden, weight_q, is_reverse=is_reverse)
    torch.testing.assert_close(kl, torch.zeros(1, device="cuda"), atol=1e-5, rtol=0)


@pytest.mark.parametrize("is_reverse", [False, True])
def test_representable_large_offset_keeps_small_logit_spread(is_reverse):
    # z_p = [0, 1] and z_q = [2**21, 2**21 + 1]: float32 lse values sit on a
    # 0.25 grid at this offset, yet both distributions are identical.
    pytest.importorskip("triton")
    from verl.workers.kernel.flash_kl.triton import flash_kl

    hidden = torch.tensor([[1.0, 0.0]], device="cuda", dtype=torch.float32)
    weight_p = torch.tensor([[0.0, 1.0], [1.0, 0.0]], device="cuda", dtype=torch.float32)
    weight_q = weight_p + 2.0**21

    kl, _, _ = flash_kl(hidden, weight_p, hidden, weight_q, is_reverse=is_reverse)
    torch.testing.assert_close(kl, torch.zeros(1, device="cuda"), atol=1e-5, rtol=0)


def test_float32_inputs_keep_full_precision():
    # tl.dot defaults to TF32 for float32 inputs, which drops the 2**-12
    # increments below and returns KL == 0 instead of ~0.110944.
    pytest.importorskip("triton")
    from verl.workers.kernel.flash_kl.triton import flash_kl

    hidden = torch.ones(1, 8192, device="cuda", dtype=torch.float32)
    hidden[:, 1::2] = -1.0
    weight_p = torch.ones(2, 8192, device="cuda", dtype=torch.float32)
    weight_p[1, 0::2] = 1.0 + 2.0**-12
    weight_q = torch.ones(2, 8192, device="cuda", dtype=torch.float32)

    kl, lse_p, _ = flash_kl(hidden, weight_p, hidden, weight_q)
    ref_kl, ref_lse_p, _ = flash_kl_reference(hidden, weight_p, hidden, weight_q)
    torch.testing.assert_close(kl, ref_kl, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lse_p, ref_lse_p, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(kl, torch.full_like(kl, 0.110944), atol=1e-4, rtol=0)


def test_large_vocab_offsets_do_not_overflow_int32():
    # Row 131072 * stride 16384 = 2**31 would wrap in int32 and read out of
    # bounds; the kernel must widen offsets to int64.
    pytest.importorskip("triton")
    from verl.workers.kernel.flash_kl.triton import flash_kl

    vocab_size, hidden_size = 131073, 16384
    if torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory < 16 * 1024**3:
        pytest.skip("needs ~9 GiB for the two weight matrices")

    device = "cuda"
    hidden = torch.zeros(4, hidden_size, device=device, dtype=torch.bfloat16)
    weight_p = torch.zeros(vocab_size, hidden_size, device=device, dtype=torch.bfloat16)
    weight_q = torch.zeros(vocab_size, hidden_size, device=device, dtype=torch.bfloat16)

    kl, _, _ = flash_kl(hidden, weight_p, hidden, weight_q)
    torch.testing.assert_close(kl, torch.zeros(4, device=device), atol=1e-5, rtol=0)


@pytest.mark.parametrize("is_reverse", [False, True])
def test_extreme_finite_logits_do_not_nan(is_reverse):
    # Centering the -2e38 logit overflows to -inf; identical finite-logit
    # distributions must still return zero rather than NaN.
    pytest.importorskip("triton")
    from verl.workers.kernel.flash_kl.triton import flash_kl

    hidden = torch.tensor([[1.0]], device="cuda", dtype=torch.float32)
    weight = torch.tensor([[-2e38], [2e38]], device="cuda", dtype=torch.float32)

    kl, _, _ = flash_kl(hidden, weight, hidden, weight, is_reverse=is_reverse)
    torch.testing.assert_close(kl, torch.zeros(1, device="cuda"), atol=1e-5, rtol=0)


def test_extreme_asymmetric_logits():
    # p = [0.5, 0.5] and q = [0, 1]: the centered q logit overflows to -inf,
    # so KL(P || Q) is +inf in float32 while KL(Q || P) = log 2.
    pytest.importorskip("triton")
    from verl.workers.kernel.flash_kl.triton import flash_kl

    hidden = torch.tensor([[1.0]], device="cuda", dtype=torch.float32)
    weight_p = torch.tensor([[0.0], [0.0]], device="cuda", dtype=torch.float32)
    weight_q = torch.tensor([[-2e38], [2e38]], device="cuda", dtype=torch.float32)

    kl_pq, _, _ = flash_kl(hidden, weight_p, hidden, weight_q)
    kl_qp, _, _ = flash_kl(hidden, weight_p, hidden, weight_q, is_reverse=True)

    assert torch.isinf(kl_pq).all() and (kl_pq > 0).all()
    torch.testing.assert_close(kl_qp, torch.tensor([math.log(2.0)], device="cuda"), atol=1e-5, rtol=1e-5)


def test_swapped_extreme_logits_are_infinite():
    pytest.importorskip("triton")
    from verl.workers.kernel.flash_kl.triton import flash_kl

    hidden = torch.tensor([[1.0]], device="cuda", dtype=torch.float32)
    weight_p = torch.tensor([[-2e38], [2e38]], device="cuda", dtype=torch.float32)
    weight_q = torch.tensor([[2e38], [-2e38]], device="cuda", dtype=torch.float32)

    kl_pq, _, _ = flash_kl(hidden, weight_p, hidden, weight_q)
    kl_qp, _, _ = flash_kl(hidden, weight_p, hidden, weight_q, is_reverse=True)

    assert torch.isinf(kl_pq).all() and (kl_pq > 0).all()
    assert torch.isinf(kl_qp).all() and (kl_qp > 0).all()
