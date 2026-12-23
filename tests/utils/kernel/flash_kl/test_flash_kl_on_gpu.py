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
