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
"""Learner-recomputed sampling support for temperature-scaled, full-vocabulary logits."""

import math
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint


def _work_dtype(tensor: torch.Tensor) -> torch.dtype:
    if not tensor.is_floating_point():
        raise ValueError("expected a floating-point tensor")
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def _check_rows(logits: torch.Tensor, labels: torch.Tensor, chunk_size: int) -> torch.Tensor:
    if logits.ndim < 1 or logits.shape[-1] == 0 or logits.shape[:-1] != labels.shape:
        raise ValueError("logits must have shape (*labels.shape, vocab_size) with a nonempty vocabulary")
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive number of rows")
    if labels.is_floating_point() or labels.is_complex() or labels.dtype == torch.bool:
        raise ValueError("labels must contain integer token IDs")
    labels = labels.long()
    if ((labels < 0) | (labels >= logits.shape[-1])).any():
        raise ValueError("labels contain a token ID outside the vocabulary")
    return labels


def _chunked(kernel, chunk_size, logits, labels):
    if labels.numel() <= chunk_size:
        if torch.is_grad_enabled() and logits.requires_grad:
            # Save views of the original inputs. Rebuild the vocabulary-sized workspace for one chunk in backward.
            return checkpoint(kernel, logits, labels, use_reentrant=False, preserve_rng_state=False)
        return kernel(logits, labels)

    # Split into views even when the batch/sequence axes are transposed. Flattening those axes could copy all logits.
    rows_per_item = math.prod(labels.shape[1:])
    if rows_per_item > chunk_size:
        parts = [t.unbind(0) for t in (logits, labels)]
        join = torch.stack
    else:
        parts = [t.split(chunk_size // rows_per_item, dim=0) for t in (logits, labels)]
        join = torch.cat
    results = (_chunked(kernel, chunk_size, *block) for block in zip(*parts, strict=True))
    masses, memberships = zip(*results, strict=True)
    return join(masses), join(memberships)


def _current_mass(logits, labels, *, top_p, top_k, min_p, include_sampled):
    scores = logits.to(_work_dtype(logits))
    # Cancel a common offset before subtracting the two log normalizers.
    scores = scores - scores.detach().amax(dim=-1, keepdim=True)
    with torch.no_grad():
        candidates = scores
        if min_p > 0:
            # vLLM's GPU min_p kernel compares raw logits with max_logit + log(min_p).
            # Testing probabilities can give a different decision at a floating-point boundary.
            cutoff = logits.amax(dim=-1, keepdim=True).to(scores.dtype) + scores.new_tensor(min_p).log()
            candidates = scores.masked_fill(logits < cutoff, -torch.inf)
        if top_k < scores.shape[-1] or top_p < 1:
            ranked, ids = candidates.sort(dim=-1, descending=True, stable=True)
            ranked, ids = ranked[..., :top_k], ids[..., :top_k]
            selected = ranked.isfinite()
            if top_p < 1:
                # Compare the mass BEFORE each token to p times the post-min_p, post-top_k total.
                cumulative = ranked.exp().cumsum(dim=-1)
                selected[..., 1:] &= cumulative[..., :-1] < top_p * cumulative[..., -1:]
            keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, ids, selected)
        else:
            keep = candidates.isfinite()

        sampled = labels.unsqueeze(-1)
        in_support = keep.gather(-1, sampled).squeeze(-1)
        if include_sampled:
            keep.scatter_(-1, sampled, True)

    mass = scores.masked_fill(~keep, -torch.inf).logsumexp(-1) - scores.logsumexp(-1)
    return mass, in_support


def compute_vllm_truncation_mask_and_log_mass(
    logits: torch.Tensor,
    labels: torch.Tensor,
    top_p: float = 1.0,
    top_k: int = -1,
    min_p: float = 0.0,
    chunk_size: int = 1024,
    *,
    include_sampled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return log p(S) and sampled-label membership with the same leading shape as logits.

    Each final axis must contain the full, already temperature-scaled vocabulary. Apply min_p, top_k,
    then top_p. Equal logits retain ascending token-ID order and the token reaching the nucleus threshold
    stays in S. The mass is differentiable for a locally fixed support. With include_sampled it uses
    the union of S and the label, while membership always refers to S. Both -1 and 0 disable top-k.
    """
    labels = _check_rows(logits, labels, chunk_size)
    if not 0 < top_p <= 1 or not 0 <= min_p <= 1:
        raise ValueError("expected 0 < top_p <= 1 and 0 <= min_p <= 1")
    if type(top_k) is not int or top_k < -1:
        raise ValueError("top_k must be -1, 0 or a positive integer")
    vocab_size = logits.shape[-1]
    top_k = min(top_k, vocab_size) if top_k > 0 else vocab_size
    if top_k == vocab_size and top_p == 1 and min_p == 0:
        # An empty reduction has a zero derivative and never reads or converts the vocabulary.
        return logits[..., :0].sum(-1, dtype=_work_dtype(logits)), torch.ones_like(labels, dtype=torch.bool)
    kernel = partial(_current_mass, top_p=top_p, top_k=top_k, min_p=min_p, include_sampled=include_sampled)
    return _chunked(kernel, chunk_size, logits, labels)
