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
"""CPU tests for the FlashKL chunked reference implementation.

The Triton kernel itself is covered by ``test_flash_kl_on_gpu.py``; this file
checks the online log-sum-exp / KL math of the reference used as the oracle.
"""

import math

import pytest
import torch

from verl.workers.kernel.flash_kl.reference import flash_kl_reference


def _naive_kl(hidden_p, weight_p, hidden_q, weight_q):
    z_p = hidden_p.float() @ weight_p.float().t()
    z_q = hidden_q.float() @ weight_q.float().t()
    log_p = torch.log_softmax(z_p, dim=-1)
    log_q = torch.log_softmax(z_q, dim=-1)
    kl_pq = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
    kl_qp = (log_q.exp() * (log_q - log_p)).sum(dim=-1)
    return kl_pq, kl_qp, torch.logsumexp(z_p, dim=-1), torch.logsumexp(z_q, dim=-1)


@pytest.mark.parametrize(("num_tokens", "dim", "vocab"), [(4, 8, 37), (7, 16, 128), (1, 32, 100)])
@pytest.mark.parametrize("chunk_size", [1, 16, 64, 1024])
def test_reference_matches_naive(num_tokens, dim, vocab, chunk_size):
    torch.manual_seed(0)
    hidden_p = torch.randn(num_tokens, dim)
    weight_p = torch.randn(vocab, dim)
    hidden_q = torch.randn(num_tokens, dim)
    weight_q = torch.randn(vocab, dim)

    kl_pq_ref, kl_qp_ref, lse_p_ref, lse_q_ref = _naive_kl(hidden_p, weight_p, hidden_q, weight_q)
    kl, lse_p, lse_q = flash_kl_reference(hidden_p, weight_p, hidden_q, weight_q, chunk_size=chunk_size)

    torch.testing.assert_close(kl, kl_pq_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lse_p, lse_p_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lse_q, lse_q_ref, atol=1e-5, rtol=1e-5)

    kl_rev, _, _ = flash_kl_reference(hidden_p, weight_p, hidden_q, weight_q, is_reverse=True, chunk_size=chunk_size)
    torch.testing.assert_close(kl_rev, kl_qp_ref, atol=1e-5, rtol=1e-5)

    kl_pq, kl_qp, _, _ = flash_kl_reference(
        hidden_p, weight_p, hidden_q, weight_q, chunk_size=chunk_size, return_both=True
    )
    torch.testing.assert_close(kl_pq, kl_pq_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(kl_qp, kl_qp_ref, atol=1e-5, rtol=1e-5)


def test_identical_distributions_have_zero_kl():
    torch.manual_seed(1)
    hidden = torch.randn(6, 16)
    weight = torch.randn(53, 16)
    kl, _, _ = flash_kl_reference(hidden, weight, hidden, weight, chunk_size=8)
    torch.testing.assert_close(kl, torch.zeros(6), atol=1e-5, rtol=0)

    kl_rev, _, _ = flash_kl_reference(hidden, weight, hidden, weight, is_reverse=True, chunk_size=8)
    torch.testing.assert_close(kl_rev, torch.zeros(6), atol=1e-5, rtol=0)


def test_reference_is_chunk_size_invariant():
    torch.manual_seed(2)
    hidden_p = torch.randn(5, 12)
    weight_p = torch.randn(75, 12)
    hidden_q = torch.randn(5, 12)
    weight_q = torch.randn(75, 12)
    base = flash_kl_reference(hidden_p, weight_p, hidden_q, weight_q, chunk_size=64)
    for chunk_size in (1, 7, 32, 75, 1000):
        out = flash_kl_reference(hidden_p, weight_p, hidden_q, weight_q, chunk_size=chunk_size)
        for a, b in zip(base, out, strict=True):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("chunk_size", [1, 2, 1024])
def test_large_shared_logit_offset_is_centered(chunk_size):
    # Both distributions are uniform. At 2**27 float32 rounds
    # lse_q = 2**27 + log(2) up to 2**27, so KL has to be assembled from
    # centered terms instead of subtracting the log-sum-exp values.
    hidden = torch.tensor([[1.0]])
    weight_p = torch.tensor([[0.0], [0.0]])
    weight_q = torch.tensor([[2.0**27], [2.0**27]])

    kl_pq, kl_qp, _, _ = flash_kl_reference(hidden, weight_p, hidden, weight_q, chunk_size=chunk_size, return_both=True)

    torch.testing.assert_close(kl_pq, torch.zeros(1), atol=1e-5, rtol=0)
    torch.testing.assert_close(kl_qp, torch.zeros(1), atol=1e-5, rtol=0)


@pytest.mark.parametrize("chunk_size", [1, 2, 1024])
def test_representable_large_offset_keeps_small_logit_spread(chunk_size):
    # z_p = [0, 1] and z_q = [2**21, 2**21 + 1]: the offset is large enough
    # that float32 lse values sit on a 0.25 grid, but both distributions are
    # identical, so both KL directions must still be zero.
    hidden = torch.tensor([[1.0, 0.0]])
    weight_p = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    weight_q = weight_p + 2.0**21

    kl_pq, kl_qp, _, _ = flash_kl_reference(hidden, weight_p, hidden, weight_q, chunk_size=chunk_size, return_both=True)

    torch.testing.assert_close(kl_pq, torch.zeros(1), atol=1e-5, rtol=0)
    torch.testing.assert_close(kl_qp, torch.zeros(1), atol=1e-5, rtol=0)


@pytest.mark.parametrize("chunk_size", [1, 2])
@pytest.mark.parametrize("is_reverse", [False, True])
def test_extreme_finite_logits_do_not_nan(chunk_size, is_reverse):
    # Centering the -2e38 logit overflows to -inf; identical finite-logit
    # distributions must still return zero rather than NaN.
    hidden = torch.tensor([[1.0]])
    weight = torch.tensor([[-2e38], [2e38]])

    kl, _, _ = flash_kl_reference(hidden, weight, hidden, weight, is_reverse=is_reverse, chunk_size=chunk_size)

    torch.testing.assert_close(kl, torch.zeros(1), atol=1e-5, rtol=0)


@pytest.mark.parametrize("chunk_size", [1, 2])
def test_extreme_asymmetric_logits(chunk_size):
    # p = [0.5, 0.5] and q = [0, 1]: the centered q logit overflows to -inf,
    # so KL(P || Q) is +inf in float32 while KL(Q || P) = log 2.
    hidden = torch.tensor([[1.0]])
    weight_p = torch.tensor([[0.0], [0.0]])
    weight_q = torch.tensor([[-2e38], [2e38]])

    kl_pq, kl_qp, _, _ = flash_kl_reference(hidden, weight_p, hidden, weight_q, chunk_size=chunk_size, return_both=True)

    assert torch.isinf(kl_pq).all() and (kl_pq > 0).all()
    torch.testing.assert_close(kl_qp, torch.tensor([math.log(2.0)]), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("chunk_size", [1, 2])
def test_swapped_extreme_logits_are_infinite(chunk_size):
    hidden = torch.tensor([[1.0]])
    weight_p = torch.tensor([[-2e38], [2e38]])
    weight_q = torch.tensor([[2e38], [-2e38]])

    kl_pq, kl_qp, _, _ = flash_kl_reference(hidden, weight_p, hidden, weight_q, chunk_size=chunk_size, return_both=True)

    assert torch.isinf(kl_pq).all() and (kl_pq > 0).all()
    assert torch.isinf(kl_qp).all() and (kl_qp > 0).all()
