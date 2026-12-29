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
    return tuple(join(values) for values in zip(*results, strict=True))


def scale_logits_for_sampling(
    logits: torch.Tensor, temperature: torch.Tensor | float | None, dtype: torch.dtype
) -> torch.Tensor:
    """Promote a vocabulary chunk before scaling, using vLLM's unscaled scores below the greedy threshold."""
    scores = logits.to(dtype)
    if torch.is_tensor(temperature):
        temp = torch.where(temperature < 1e-5, 1.0, temperature.to(dtype)).unsqueeze(-1)
        if temp.requires_grad:
            # An excluded logit is constant at -inf. Avoid 0 * -inf in the temperature derivative.
            excluded = scores.isneginf()
            return (scores.masked_fill(excluded, 0.0) / temp).masked_fill_(excluded, -torch.inf)
        return scores / temp
    if temperature is not None and temperature >= 1e-5 and temperature != 1.0:
        return scores / float(temperature)
    return scores


def compute_full_policy_scores(
    logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: torch.Tensor | None = None,
    *,
    calculate_entropy: bool = False,
    calculate_sum_pi_squared: bool = False,
    chunk_size: int = 1024,
) -> dict[str, torch.Tensor]:
    """Score the unmasked actor and reference identically, without a full-batch fp32 copy."""

    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive number of rows")

    def score_chunk(rows, ids, temp=None):
        scores = scale_logits_for_sampling(rows, temp, _work_dtype(rows))
        # Do not backpropagate through log_softmax([-inf, ...]). No action
        # can be sampled on an empty row. Its regularizers contribute zero.
        empty = scores.detach().amax(dim=-1, keepdim=True).isneginf()
        log_probs = scores.masked_fill(empty, 0).log_softmax(-1)
        sampled = log_probs.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        result = [sampled.masked_fill(empty.squeeze(-1), 0)]
        if calculate_entropy or calculate_sum_pi_squared:
            probs = log_probs.exp().masked_fill(empty, 0)
            if calculate_entropy:
                # Use the limiting value 0 for p log p at excluded tokens.
                result.append(-(probs * log_probs.masked_fill(log_probs.isneginf(), 0)).sum(-1))
            if calculate_sum_pi_squared:
                result.append(probs.square().sum(-1))
        return tuple(result)

    names = ["log_probs"]
    if calculate_entropy:
        names.append("entropy")
    if calculate_sum_pi_squared:
        names.append("sum_pi_squared")
    args = () if temperature is None else (temperature,)
    values = _chunked(score_chunk, chunk_size, logits, labels, *args)
    return dict(zip(names, values, strict=True))


@torch.no_grad()
def _select_support(scores, sampled, top_p, top_k, min_p, valid_vocab_size, banned, include_sampled):
    """Select a locally fixed support and release the sort buffers before scoring."""
    candidates = scores
    if valid_vocab_size < scores.shape[-1] or banned or min_p > 0:
        candidates = scores.clone()
        if valid_vocab_size < scores.shape[-1]:
            candidates[..., valid_vocab_size:] = -torch.inf
        if banned:
            candidates[..., banned] = -torch.inf
    eligible = candidates.gather(-1, sampled).isfinite()
    if min_p > 0:
        cutoff = candidates.amax(dim=-1, keepdim=True) + candidates.new_tensor(min_p).log()
        candidates.masked_fill_(candidates < cutoff, -torch.inf)
    if top_k < scores.shape[-1] or top_p < 1:
        ranked, ids = candidates.sort(dim=-1, descending=True, stable=True)
        # The native vLLM Triton sampler trims cutoff ties to the remaining
        # slots in token-ID order. The PyTorch fallback keeps extra ties.
        ranked, ids = ranked[..., :top_k], ids[..., :top_k]
        selected = ranked.isfinite()
        if top_p < 1:
            # Reuse the sort buffer for prefix sums, relative to the largest eligible logit.
            ranked.masked_fill_(~selected, -torch.inf)
            peak = ranked[..., :1]
            ranked.sub_(torch.where(peak.isfinite(), peak, 0.0))
            cumulative = ranked.exp_().cumsum_(dim=-1)
            selected[..., 1:] &= cumulative[..., :-1] < top_p * cumulative[..., -1:]
        keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, ids, selected)
    else:
        keep = candidates.isfinite()
    in_support = keep.gather(-1, sampled).squeeze(-1)
    if include_sampled:
        keep.scatter_(-1, sampled, eligible)
    return keep, in_support


def _score_chunk(
    logits,
    labels,
    temperature=None,
    *,
    top_p,
    top_k,
    min_p,
    include_sampled,
    valid_vocab_size,
    banned,
    return_log_probs,
):
    scores = scale_logits_for_sampling(logits, temperature, _work_dtype(logits))

    # Center each normalizer at its own maximum. A large excluded logit must not
    # erase the differences between the eligible logits in floating point.
    full_max = scores.detach().amax(dim=-1, keepdim=True)
    empty_full = full_max.isneginf()
    full_max = full_max.masked_fill(empty_full, 0)
    full_lse = (scores - full_max).masked_fill_(empty_full, 0).logsumexp(-1)
    sampled = labels.unsqueeze(-1)
    if top_k == scores.shape[-1] and top_p == 1 and min_p == 0 and valid_vocab_size >= scores.shape[-1] and not banned:
        # With no filtering the sampled score already has the full normalizer.
        value = scores.gather(-1, sampled)
        mass = scores[..., :0].sum(-1).masked_fill(empty_full.squeeze(-1), -torch.inf)
        conditional = (value - full_max).squeeze(-1) - full_lse
        return mass, value.squeeze(-1).isfinite(), conditional

    keep, in_support = _select_support(scores, sampled, top_p, top_k, min_p, valid_vocab_size, banned, include_sampled)
    empty = ~keep.any(dim=-1, keepdim=True)

    # Never differentiate logsumexp over an all -inf row, even when its
    # contribution is later multiplied by a zero loss mask.
    support_scores = scores.masked_fill(~keep, -torch.inf).masked_fill_(empty, 0)
    support_max = support_scores.detach().amax(dim=-1, keepdim=True)
    centered = support_scores.sub_(support_max)
    support_lse = centered.logsumexp(-1)
    log_mass = (support_max - full_max).squeeze(-1) + (support_lse - full_lse)
    log_mass = log_mass.masked_fill(empty.squeeze(-1), -torch.inf)
    if not return_log_probs:
        return log_mass, in_support

    # Score the label directly on the retained logits. Subtracting log_mass
    # from a full-vocabulary log-prob can cancel every significant bit.
    conditional = centered.gather(-1, sampled).squeeze(-1) - support_lse
    return log_mass, in_support, conditional.masked_fill(empty.squeeze(-1), -torch.inf)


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
    return_log_probs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return log p(S) and sampled-label membership with the same leading shape as logits.

    Scale each full-vocabulary row in fp32 (fp64 for double inputs), mask provider-excluded IDs,
    then apply min_p, top_k and top_p. Rank ties by ascending token ID and include the token
    reaching the cumulative probability threshold. The mass is relative to the unmasked
    full policy and differentiable for a locally fixed support. With include_sampled, a provider-valid
    label also enters the normalizer. Membership always refers to S. Both -1 and 0 disable top-k.

    With return_log_probs, also return the sampled log-probability on the effective support.
    It is -inf for hard exclusions and for ordinary misses unless include_sampled is set.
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
    banned = [] if banned_token_ids is None else list(banned_token_ids)
    if any(type(tid) is not int or not -vocab_size <= tid < vocab_size for tid in banned):
        raise ValueError("banned_token_ids must contain valid vocabulary indices")
    # The provider uses index_fill_ on the full logits axis, including negative indices.
    banned = [tid % vocab_size for tid in banned]
    top_k = min(top_k, vocab_size) if top_k > 0 else vocab_size
    if (
        not return_log_probs
        and top_k == vocab_size
        and top_p == 1
        and min_p == 0
        and valid_vocab_size >= vocab_size
        and not banned
    ):
        # No sort or vocabulary conversion. A sampled -inf is still excluded.
        mass = logits[..., :0].sum(-1, dtype=_work_dtype(logits))
        if torch.is_tensor(temperature) and temperature.requires_grad:
            mass = mass + temperature.unsqueeze(-1)[..., :0].sum(-1, dtype=mass.dtype)
        finite = logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1).isfinite()
        empty = logits.detach().amax(dim=-1).isneginf()
        return mass.masked_fill(empty, -torch.inf), finite
    kernel = partial(
        _score_chunk,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        include_sampled=include_sampled,
        valid_vocab_size=valid_vocab_size,
        banned=banned,
        return_log_probs=return_log_probs,
    )
    if torch.is_tensor(temperature):
        return _chunked(kernel, chunk_size, logits, labels, temperature)
    return _chunked(partial(kernel, temperature=temperature), chunk_size, logits, labels)
