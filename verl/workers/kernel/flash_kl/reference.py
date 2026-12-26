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
"""Pure-PyTorch reference for the FlashKL kernel.

Computes the per-token KL divergence between two categorical distributions
defined by ``(hidden_p, weight_p)`` and ``(hidden_q, weight_q)`` without ever
materializing the full ``[num_tokens, vocab_size]`` logits: the vocabulary is
streamed in chunks while a running log-sum-exp and the weighted logit
difference are updated online.
"""

import torch

__all__ = ["flash_kl_reference"]


@torch.no_grad()
def flash_kl_reference(
    hidden_p: torch.Tensor,
    weight_p: torch.Tensor,
    hidden_q: torch.Tensor,
    weight_q: torch.Tensor,
    is_reverse: bool = False,
    chunk_size: int = 1024,
    return_both: bool = False,
):
    """Chunked online KL divergence over the vocabulary dimension.

    .. math::
        \\mathrm{KL}(P \\| Q) = \\sum_v p_v \\big((z_{p,v} - m_p) - (z_{q,v} - m_q)\\big)
            + \\log s_q - \\log s_p

    where ``z_p = hidden_p @ weight_p.T``, ``z_q = hidden_q @ weight_q.T``,
    ``m = max_v z_v`` and ``s = sum_v exp(z_v - m)``. Working with centered
    logits avoids cancellation when both distributions share a large offset.

    Args:
        hidden_p: ``[num_tokens, hidden]`` hidden states of distribution ``P``.
        weight_p: ``[vocab_size, hidden]`` projection weights of distribution ``P``.
        hidden_q: ``[num_tokens, hidden]`` hidden states of distribution ``Q``.
        weight_q: ``[vocab_size, hidden]`` projection weights of distribution ``Q``.
        is_reverse: if True, return ``KL(Q || P)`` instead of ``KL(P || Q)``.
        chunk_size: number of vocabulary entries processed per chunk.
        return_both: if True, return ``(kl_pq, kl_qp)`` instead of a single KL.

    Returns:
        ``(kl, lse_p, lse_q)`` (or ``(kl_pq, kl_qp, lse_p, lse_q)`` when
        ``return_both`` is True), each of shape ``[num_tokens]`` in float32.
    """
    num_tokens = hidden_p.shape[0]
    vocab_size = weight_p.shape[0]
    device = hidden_p.device

    m_p = torch.full((num_tokens,), float("-inf"), device=device, dtype=torch.float32)
    s_p = torch.zeros(num_tokens, device=device, dtype=torch.float32)
    acc = torch.zeros(num_tokens, device=device, dtype=torch.float32)
    m_q = torch.full((num_tokens,), float("-inf"), device=device, dtype=torch.float32)
    s_q = torch.zeros(num_tokens, device=device, dtype=torch.float32)
    acc_q = torch.zeros(num_tokens, device=device, dtype=torch.float32)

    hp = hidden_p.float()
    hq = hidden_q.float()

    for start in range(0, vocab_size, chunk_size):
        end = min(start + chunk_size, vocab_size)
        z_p = hp @ weight_p[start:end].float().t()  # [num_tokens, chunk]
        z_q = hq @ weight_q[start:end].float().t()

        m_p_new = torch.maximum(m_p, z_p.max(dim=1).values)
        m_q_new = torch.maximum(m_q, z_q.max(dim=1).values)
        alpha_p = torch.exp(m_p - m_p_new)
        alpha_q = torch.exp(m_q - m_q_new)
        dp = m_p - m_p_new
        dq = m_q - m_q_new

        # Re-center the accumulated sums on the new maxima. Keeping the
        # weighted logit difference centered means a large shared logit offset
        # cancels in ``dp - dq`` instead of losing precision inside the
        # rounded log-sum-exp values. Terms whose rescaling factor underflows
        # to zero are discarded instead of being multiplied by a possibly
        # non-finite shift (0 * inf = NaN).
        shift_p = torch.where(s_p > 0, s_p * (dp - dq), torch.zeros_like(s_p))
        shift_q = torch.where(s_q > 0, s_q * (dq - dp), torch.zeros_like(s_q))
        acc = torch.where(alpha_p > 0, alpha_p * (acc + shift_p), torch.zeros_like(acc))
        acc_q = torch.where(alpha_q > 0, alpha_q * (acc_q + shift_q), torch.zeros_like(acc_q))
        s_p = s_p * alpha_p
        s_q = s_q * alpha_q

        zp = z_p - m_p_new[:, None]
        zq = z_q - m_q_new[:, None]
        w_p = torch.exp(zp)
        w_q = torch.exp(zq)
        # Mask zero-weight terms separately per direction: a zero weight makes
        # a -inf - -inf difference harmless (contribution 0), while a nonzero
        # weight next to an overflowed -inf on the other side is a genuine
        # +inf difference.
        diff_p = torch.where(w_p > 0, zp - zq, torch.zeros_like(zp))
        diff_q = torch.where(w_q > 0, zq - zp, torch.zeros_like(zq))
        s_p = s_p + w_p.sum(dim=1)
        s_q = s_q + w_q.sum(dim=1)
        acc = acc + (w_p * diff_p).sum(dim=1)
        acc_q = acc_q + (w_q * diff_q).sum(dim=1)
        m_p = m_p_new
        m_q = m_q_new

    log_s_p = torch.log(s_p)
    log_s_q = torch.log(s_q)
    lse_p = m_p + log_s_p
    lse_q = m_q + log_s_q
    kl_pq = acc / s_p + (log_s_q - log_s_p)
    kl_qp = acc_q / s_q + (log_s_p - log_s_q)

    if return_both:
        return kl_pq, kl_qp, lse_p, lse_q
    kl = kl_qp if is_reverse else kl_pq
    return kl, lse_p, lse_q
