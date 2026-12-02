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
"""Learner-recomputed sampling support for full-vocabulary logits."""

import math
from collections.abc import Sequence
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint

from verl.utils.torch_functional import scale_logits_for_sampling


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


def _chunked(kernel, chunk_size, logits, labels, *row_tensors):
    inputs = (logits, labels, *row_tensors)
    if labels.numel() <= chunk_size:
        if torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
            # Save views of the original inputs. Rebuild the vocabulary-sized workspace for one chunk in backward.
            return checkpoint(kernel, *inputs, use_reentrant=False, preserve_rng_state=False)
        return kernel(*inputs)

    # Split into views even when the batch/sequence axes are transposed. Flattening those axes could copy all logits.
    rows_per_item = math.prod(labels.shape[1:])
    if rows_per_item > chunk_size:
        parts = [t.unbind(0) for t in inputs]
        join = torch.stack
    else:
        parts = [t.split(chunk_size // rows_per_item, dim=0) for t in inputs]
        join = torch.cat
    results = (_chunked(kernel, chunk_size, *block) for block in zip(*parts, strict=True))
    masses, memberships = zip(*results, strict=True)
    return join(masses), join(memberships)


def _current_mass(logits, labels, temperature=None, *, top_p, top_k, min_p, include_sampled, valid_vocab_size, banned):
    scores = scale_logits_for_sampling(logits, temperature, _work_dtype(logits))

    # The full-policy denominator includes the provider's masked slots. Give an entirely -inf input
    # row a finite placeholder so its zero gradient stays defined.
    empty_full = scores.detach().amax(dim=-1, keepdim=True).isneginf()
    full_lse = scores.masked_fill(empty_full, 0.0).logsumexp(-1)
    masked_scores = scores
    if valid_vocab_size < scores.shape[-1] or banned:
        masked_scores = scores.clone()
        if valid_vocab_size < scores.shape[-1]:
            masked_scores[..., valid_vocab_size:] = -torch.inf
        if banned:
            masked_scores[..., banned] = -torch.inf

    with torch.no_grad():
        candidates = masked_scores
        if min_p > 0:
            cutoff = masked_scores.amax(dim=-1, keepdim=True) + masked_scores.new_tensor(min_p).log()
            candidates = masked_scores.masked_fill(masked_scores < cutoff, -torch.inf)
        if top_k < scores.shape[-1] or top_p < 1:
            ranked, ids = candidates.sort(dim=-1, descending=True, stable=True)
            selected = ranked.isfinite()
            if top_k < scores.shape[-1]:
                selected &= ranked >= ranked[..., top_k - 1 : top_k]
            if top_p < 1:
                # Normalize within the remaining candidates, even if a masked logit dwarfs them all.
                # Reuse the sort buffer for the prefix sums.
                masked_probs = ranked.masked_fill_(~selected, -torch.inf)
                masked_max = masked_probs[..., :1]
                masked_probs.sub_(torch.where(masked_max.isfinite(), masked_max, 0.0))
                cumulative = masked_probs.exp_().cumsum_(dim=-1)
                selected[..., 1:] &= cumulative[..., :-1] < top_p * cumulative[..., -1:]
            keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, ids, selected)
        else:
            keep = candidates.isfinite()

        sampled = labels.unsqueeze(-1)
        in_support = keep.gather(-1, sampled).squeeze(-1)
        if include_sampled:
            keep.scatter_(-1, sampled, masked_scores.gather(-1, sampled).isfinite())
        empty = ~keep.any(dim=-1, keepdim=True)

    support_scores = masked_scores.masked_fill(~keep, -torch.inf)
    support_lse = support_scores.masked_fill_(empty, 0.0).logsumexp(-1)
    return (support_lse - full_lse).masked_fill(empty.squeeze(-1), -torch.inf), in_support


def compute_vllm_truncation_mask_and_log_mass(
    logits: torch.Tensor,
    labels: torch.Tensor,
    top_p: float = 1.0,
    top_k: int = -1,
    min_p: float = 0.0,
    chunk_size: int = 1024,
    *,
    include_sampled: bool = False,
    temperature: torch.Tensor | float | None = None,
    valid_vocab_size: int | None = None,
    banned_token_ids: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return log p(S) and sampled-label membership with the same leading shape as logits.

    Scale each full-vocabulary row in fp32 (fp64 for double inputs), mask provider-excluded IDs,
    then apply min_p, top_k including cutoff ties, and top_p. The nucleus breaks ties by ascending
    token ID and includes the token reaching the threshold. The mass is relative to the unmasked
    full policy and differentiable for a locally fixed support. With include_sampled, a provider-valid
    label also enters the normalizer. Membership always refers to S. Both -1 and 0 disable top-k.
    """
    labels = _check_rows(logits, labels, chunk_size)
    if not 0 < top_p <= 1 or not 0 <= min_p <= 1:
        raise ValueError("expected 0 < top_p <= 1 and 0 <= min_p <= 1")
    if type(top_k) is not int or top_k < -1:
        raise ValueError("top_k must be -1, 0 or a positive integer")
    if valid_vocab_size is not None and (type(valid_vocab_size) is not int or valid_vocab_size < 0):
        raise ValueError("valid_vocab_size must be a non-negative integer or None")
    if torch.is_tensor(temperature) and temperature.shape != labels.shape:
        raise ValueError("tensor temperature must have the same shape as labels")
    vocab_size = logits.shape[-1]
    valid_vocab_size = vocab_size if valid_vocab_size is None else valid_vocab_size
    banned = [] if banned_token_ids is None else [tid for tid in banned_token_ids if 0 <= tid < vocab_size]
    top_k = min(top_k, vocab_size) if top_k > 0 else vocab_size
    if top_k == vocab_size and top_p == 1 and min_p == 0 and valid_vocab_size >= vocab_size and not banned:
        # An empty reduction has a zero derivative and never reads or converts the vocabulary.
        mass = logits[..., :0].sum(-1, dtype=_work_dtype(logits))
        if torch.is_tensor(temperature) and temperature.requires_grad:
            mass = mass + temperature.unsqueeze(-1)[..., :0].sum(-1, dtype=mass.dtype)
        return mass, torch.ones_like(labels, dtype=torch.bool)
    kernel = partial(
        _current_mass,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        include_sampled=include_sampled,
        valid_vocab_size=valid_vocab_size,
        banned=banned,
    )
    if torch.is_tensor(temperature):
        return _chunked(kernel, chunk_size, logits, labels, temperature)
    return _chunked(partial(kernel, temperature=temperature), chunk_size, logits, labels)
