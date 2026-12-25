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
"""FlashKL: fused matrix-multiply + log-sum-exp + KL divergence Triton kernel.

Given two hidden-state matrices and their vocabulary projections,
``z_p = hidden_p @ weight_p.T`` and ``z_q = hidden_q @ weight_q.T``, this kernel
computes the per-token KL divergence between the two categorical distributions
without ever materializing the ``[num_tokens, vocab_size]`` logits.

The vocabulary is tiled into ``BLOCK_V``-wide blocks and streamed through an
online log-sum-exp (the same rescaling trick used by FlashAttention), so the
memory footprint is ``O(1)`` per token with respect to the vocabulary size.

For ``p_v = exp(z_{p,v}) / Z_p`` and ``Z_p = sum_v exp(z_{p,v})``::

    KL(P || Q) = sum_v p_v ((z_{p,v} - m_p) - (z_{q,v} - m_q))
        + log s_q - log s_p

where ``m = max_v z_v`` and ``s = sum_v exp(z_v - m)``. The weighted logit
difference stays in centered coordinates, so a large shared logit offset
cancels before it can lose precision in the log-sum-exp values.
"""

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover - triton is optional
    HAVE_TRITON = False

__all__ = ["flash_kl", "HAVE_TRITON"]


if HAVE_TRITON:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 16, "BLOCK_V": 64, "BLOCK_K": 64}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 16, "BLOCK_V": 128, "BLOCK_K": 64}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 32, "BLOCK_V": 64, "BLOCK_K": 64}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_M": 32, "BLOCK_V": 128, "BLOCK_K": 64}, num_stages=2, num_warps=8),
        ],
        key=["N", "V", "D"],
    )
    @triton.jit
    def _flash_kl_fwd_kernel(
        H_P,
        W_P,
        H_Q,
        W_Q,
        KL,
        LSE_P,
        LSE_Q,
        N,
        V,
        D,
        stride_hp_n,
        stride_hp_d,
        stride_wp_v,
        stride_wp_d,
        stride_hq_n,
        stride_hq_d,
        stride_wq_v,
        stride_wq_d,
        IS_REVERSE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        # int64 offsets: vocab_size * hidden can exceed 2**31 for large models.
        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_v = tl.arange(0, BLOCK_V).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        mask_m = offs_m < N

        neg_inf = float("-inf")
        m_p = tl.full([BLOCK_M], neg_inf, dtype=tl.float32)
        s_p = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M], dtype=tl.float32)
        m_q = tl.full([BLOCK_M], neg_inf, dtype=tl.float32)
        s_q = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc_q = tl.zeros([BLOCK_M], dtype=tl.float32)

        for v_start in range(0, V, BLOCK_V):
            v = v_start + offs_v
            mask_v = v < V

            z_p = tl.zeros([BLOCK_M, BLOCK_V], dtype=tl.float32)
            z_q = tl.zeros([BLOCK_M, BLOCK_V], dtype=tl.float32)
            for k_start in range(0, D, BLOCK_K):
                k = k_start + offs_k
                mask_k = k < D
                mask_hk = mask_m[:, None] & mask_k[None, :]
                mask_wk = mask_v[:, None] & mask_k[None, :]
                hp = tl.load(H_P + offs_m[:, None] * stride_hp_n + k[None, :] * stride_hp_d, mask=mask_hk, other=0.0)
                wp = tl.load(W_P + v[:, None] * stride_wp_v + k[None, :] * stride_wp_d, mask=mask_wk, other=0.0)
                hq = tl.load(H_Q + offs_m[:, None] * stride_hq_n + k[None, :] * stride_hq_d, mask=mask_hk, other=0.0)
                wq = tl.load(W_Q + v[:, None] * stride_wq_v + k[None, :] * stride_wq_d, mask=mask_wk, other=0.0)
                z_p = tl.dot(hp, tl.trans(wp), z_p, input_precision="ieee")
                z_q = tl.dot(hq, tl.trans(wq), z_q, input_precision="ieee")

            # Invalid vocabulary columns must not contribute to max/sum.
            z_p = tl.where(mask_v[None, :], z_p, neg_inf)
            z_q = tl.where(mask_v[None, :], z_q, neg_inf)

            # Online log-sum-exp for P and Q with the weighted logit difference
            # kept in centered coordinates (see the module docstring).
            m_p_new = tl.maximum(m_p, tl.max(z_p, axis=1))
            m_q_new = tl.maximum(m_q, tl.max(z_q, axis=1))
            alpha_p = tl.exp(m_p - m_p_new)
            alpha_q = tl.exp(m_q - m_q_new)
            dp = m_p - m_p_new
            dq = m_q - m_q_new
            shift_p = tl.where(s_p > 0, s_p * (dp - dq), 0.0)
            shift_q = tl.where(s_q > 0, s_q * (dq - dp), 0.0)
            # Discard terms whose rescaling factor underflows to zero instead
            # of multiplying them by a possibly non-finite shift.
            acc = tl.where(alpha_p > 0, alpha_p * (acc + shift_p), 0.0)
            acc_q = tl.where(alpha_q > 0, alpha_q * (acc_q + shift_q), 0.0)
            s_p = s_p * alpha_p
            s_q = s_q * alpha_q

            zp = z_p - m_p_new[:, None]
            zq = z_q - m_q_new[:, None]
            w_p = tl.exp(zp)
            w_q = tl.exp(zq)
            # Mask zero-weight terms separately per direction: a zero weight
            # makes a -inf - -inf difference harmless, while a nonzero weight
            # next to an overflowed -inf on the other side is a genuine +inf.
            diff_p = tl.where(w_p > 0, zp - zq, 0.0)
            diff_q = tl.where(w_q > 0, zq - zp, 0.0)
            s_p = s_p + tl.sum(w_p, axis=1)
            s_q = s_q + tl.sum(w_q, axis=1)
            acc = acc + tl.sum(w_p * diff_p, axis=1)
            acc_q = acc_q + tl.sum(w_q * diff_q, axis=1)
            m_p = m_p_new
            m_q = m_q_new

        log_s_p = tl.log(s_p)
        log_s_q = tl.log(s_q)
        lse_p = m_p + log_s_p
        lse_q = m_q + log_s_q
        kl_pq = acc / s_p + (log_s_q - log_s_p)
        kl_qp = acc_q / s_q + (log_s_p - log_s_q)
        if IS_REVERSE:
            kl = kl_qp
        else:
            kl = kl_pq

        tl.store(KL + offs_m, kl, mask=mask_m)
        tl.store(LSE_P + offs_m, lse_p, mask=mask_m)
        tl.store(LSE_Q + offs_m, lse_q, mask=mask_m)


def flash_kl(
    hidden_p: torch.Tensor,
    weight_p: torch.Tensor,
    hidden_q: torch.Tensor,
    weight_q: torch.Tensor,
    is_reverse: bool = False,
):
    """Fused KL divergence between two vocabularies without full logits.

    Args:
        hidden_p: ``[num_tokens, hidden]`` hidden states of distribution ``P``.
        weight_p: ``[vocab_size, hidden]`` projection weights of ``P``.
        hidden_q: ``[num_tokens, hidden]`` hidden states of distribution ``Q``.
        weight_q: ``[vocab_size, hidden]`` projection weights of ``Q``.
        is_reverse: if True, compute ``KL(Q || P)`` instead of ``KL(P || Q)``.

    Returns:
        ``(kl, lse_p, lse_q)``, each a float32 tensor of shape ``[num_tokens]``.
    """
    if not HAVE_TRITON:
        raise ImportError("flash_kl requires triton")
    if hidden_p.ndim != 2 or weight_p.ndim != 2:
        raise ValueError(f"expected 2-D tensors, got {hidden_p.shape} and {weight_p.shape}")
    if hidden_p.shape != hidden_q.shape or weight_p.shape != weight_q.shape:
        raise ValueError("hidden/weight shapes must match between P and Q")
    if hidden_p.shape[1] != weight_p.shape[1]:
        raise ValueError(f"hidden size mismatch: {hidden_p.shape[1]} vs {weight_p.shape[1]}")

    hidden_p = hidden_p.contiguous()
    weight_p = weight_p.contiguous()
    hidden_q = hidden_q.contiguous()
    weight_q = weight_q.contiguous()

    num_tokens, dim = hidden_p.shape
    vocab_size = weight_p.shape[0]
    device = hidden_p.device
    kl = torch.empty(num_tokens, device=device, dtype=torch.float32)
    lse_p = torch.empty_like(kl)
    lse_q = torch.empty_like(kl)

    grid = lambda meta: (triton.cdiv(num_tokens, meta["BLOCK_M"]),)  # noqa: E731
    _flash_kl_fwd_kernel[grid](
        hidden_p,
        weight_p,
        hidden_q,
        weight_q,
        kl,
        lse_p,
        lse_q,
        num_tokens,
        vocab_size,
        dim,
        hidden_p.stride(0),
        hidden_p.stride(1),
        weight_p.stride(0),
        weight_p.stride(1),
        hidden_q.stride(0),
        hidden_q.stride(1),
        weight_q.stride(0),
        weight_q.stride(1),
        IS_REVERSE=is_reverse,
    )
    return kl, lse_p, lse_q
