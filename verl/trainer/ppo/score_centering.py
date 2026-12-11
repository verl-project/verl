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
"""Score centering for training-inference mismatch (https://arxiv.org/abs/2609.20807).

The sampler's top-k head is exact; its tail is modeled as the trainer's tail rescaled to the
sampler's tail mass, so the centering term only needs the k head log-probs of the trainer.
When the recorded head is verified to cover the whole sampling support, the trainer is
renormalized over that support. Otherwise the recorded head and trainer tail supply the
predefined approximation; an incomplete head is never treated as the whole support.
"""

import math
from collections.abc import Callable
from typing import Optional

import torch
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import ppo_clip_ratios
from verl.trainer.ppo.rollout_corr_helper import _parse_rollout_is_threshold
from verl.utils.tensor.padding import no_padding_2_padding
from verl.workers.config import ActorConfig
from verl.workers.engine.fsdp.utils.ulysses import get_ulysses_sequence_parallel_world_size, slice_input_tensor
from verl.workers.utils.losses import ppo_loss

TOPK_LOG_PROB_CHUNK_SIZE = 4096


def dummy_rollout_topk(
    num_rows: int, k: int, device: Optional[torch.device] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a uniform top-k head for rows the loss masks out (e.g. prompt or padding positions).

    Args:
        num_rows: Number of rows to fill.
        k: Head size.
        device: Device for the returned tensors, default None (CPU).

    Returns:
        Tuple containing:
            ids: Token ids 0..k-1 repeated per row, shape (num_rows, k), dtype int32.
            log_probs: Uniform log-probs -log(k), shape (num_rows, k), dtype float32.
    """
    ids = torch.arange(k, dtype=torch.int32, device=device).expand(num_rows, k).clone()
    log_probs = torch.full((num_rows, k), -math.log(k), dtype=torch.float32, device=device)
    return ids, log_probs


def pad_rollout_topk(
    response_topk_ids: torch.Tensor | list, response_topk_log_probs: torch.Tensor | list, prompt_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lay the sampler's response-token heads over the unpadded prompt+response sequence.

    Response token r is predicted by the logits row ``prompt_length - 1 + r``, so its sampler head
    goes there; the other rows get the uniform dummy head.

    Args:
        response_topk_ids: Sampler top-k token ids per response token, shape (R, k), array-like of ints.
        response_topk_log_probs: Sampler top-k log-probs matching ``response_topk_ids``, shape (R, k).
        prompt_length: Number of prompt tokens.

    Returns:
        Tuple containing:
            ids: Full-sequence top-k ids, shape (prompt_length + R, k), dtype int32.
            log_probs: Full-sequence top-k log-probs matching ``ids``, same shape, dtype float32.
    """
    ids = torch.as_tensor(response_topk_ids, dtype=torch.int32)
    log_probs = torch.as_tensor(response_topk_log_probs, dtype=torch.float32)
    response_length, k = ids.shape
    full_ids, full_log_probs = dummy_rollout_topk(prompt_length + response_length, k)
    start = prompt_length - 1
    full_ids[start : start + response_length] = ids
    full_log_probs[start : start + response_length] = log_probs
    return full_ids, full_log_probs


def _vocab_start(vocab_size: int, process_group) -> int:
    if process_group is None:
        return 0
    return torch.distributed.get_rank(process_group) * vocab_size


def _all_reduce(tensor: torch.Tensor, op, process_group) -> None:
    if process_group is not None and torch.distributed.get_world_size(process_group) > 1:
        torch.distributed.all_reduce(tensor, op=op, group=process_group)


def _local_ids(token_ids: torch.Tensor, vocab_start: int, vocab_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    local_mask = (token_ids >= vocab_start) & (token_ids < vocab_start + vocab_size)
    return (token_ids - vocab_start).clamp(0, vocab_size - 1), local_mask


class _TopKLogProbsFromLogits(torch.autograd.Function):
    """log_softmax(logits).gather(ids) with a bounded fp32 workspace in forward and backward.

    Only the original logits, the ids and two scalars per row are saved; the softmax is
    recomputed per chunk in backward. Under vocab parallelism each rank holds a contiguous
    vocab shard: the row maximum and normalizer are all-reduced across the group and ids
    outside the local shard contribute zero to the summed gather.
    """

    @staticmethod
    def forward(ctx, logits, token_ids, chunk_size, process_group):
        n, vocab_size = logits.shape
        vocab_start = _vocab_start(vocab_size, process_group)
        chunk_size = chunk_size if chunk_size > 0 else max(n, 1)
        output = torch.empty(token_ids.shape, device=logits.device, dtype=torch.float32)
        maxima = torch.empty((n, 1), device=logits.device, dtype=torch.float32)
        denominators = torch.empty_like(maxima)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            work = logits[start:end].to(dtype=torch.float32, copy=True)
            maximum, pivot = work.max(dim=-1, keepdim=True)
            _all_reduce(maximum, torch.distributed.ReduceOp.MAX, process_group)
            empty = maximum.isneginf()
            maximum.masked_fill_(empty, 0.0)
            local_ids, local_mask = _local_ids(token_ids[start:end], vocab_start, vocab_size)
            targets = work.gather(-1, local_ids).masked_fill_(~local_mask, 0.0)
            _all_reduce(targets, torch.distributed.ReduceOp.SUM, process_group)
            work.sub_(maximum).exp_()
            unit = (work.gather(-1, pivot) == 1.0).float()  # Split off the unit pivots.
            parts = torch.cat((unit, work.scatter_add_(-1, pivot, -unit).sum(dim=-1, keepdim=True)), dim=-1)
            _all_reduce(parts, torch.distributed.ReduceOp.SUM, process_group)
            units, rest = parts.split(1, dim=-1)
            denominator = ((units - 1.0) + rest).log1p().masked_fill_(empty, float("inf"))
            output[start:end] = (targets - maximum) - denominator
            maxima[start:end] = maximum
            denominators[start:end] = denominator
            del work
        ctx.save_for_backward(logits, token_ids, maxima, denominators)
        ctx.chunk_size = chunk_size
        ctx.vocab_start = vocab_start
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        logits, token_ids, maxima, denominators = ctx.saved_tensors
        n, vocab_size = logits.shape
        grad_input = torch.empty_like(logits)
        for start in range(0, n, ctx.chunk_size):
            end = min(start + ctx.chunk_size, n)
            work = logits[start:end].to(dtype=torch.float32, copy=True)
            log_z = denominators[start:end]
            work.sub_(maxima[start:end]).sub_(log_z)  # Adding log_z to the maximum can round it away.
            peak, pivot = work.max(dim=-1, keepdim=True)
            grad = grad_output[start:end].float().masked_fill(log_z.isposinf(), 0.0)
            work.exp_()
            work.mul_(-grad.sum(dim=-1, keepdim=True))
            local_ids, local_mask = _local_ids(token_ids[start:end], ctx.vocab_start, vocab_size)
            work.scatter_add_(-1, local_ids, grad.masked_fill(~local_mask, 0.0))
            hit = token_ids[start:end] == ctx.vocab_start + pivot
            own = grad.masked_fill(~hit, 0.0).sum(dim=-1, keepdim=True)
            other = grad.masked_fill(hit, 0.0).sum(dim=-1, keepdim=True)
            work.scatter_(-1, pivot, -peak.expm1() * own - peak.exp() * other)
            grad_input[start:end] = work
            del work
        # every rank differentiates the same replicated output, so no all-reduce here
        return grad_input, None, None, None


def topk_log_probs_from_logits(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    chunk_size: int = TOPK_LOG_PROB_CHUNK_SIZE,
    process_group: Optional[torch.distributed.ProcessGroup] = None,
) -> torch.Tensor:
    """Compute full-vocab-normalized log-probs of ``logits`` at ``token_ids``, chunked for memory.

    Equivalent to ``torch.log_softmax(logits, dim=-1).gather(-1, token_ids)`` but never
    materializes the full (N, V) softmax at once: the normalizer is recomputed per chunk in
    forward and backward, bounding the extra fp32 workspace to (chunk_size, V).

    Args:
        logits: Trainer logits, shape (N, V), any float dtype. With ``process_group``, the
            local vocab shard of rank r covers global ids ``[r * V, (r + 1) * V)``.
        token_ids: Global token ids to gather, shape (N, k), any integer dtype.
        chunk_size: Number of rows processed per chunk. Default: 4096.
        process_group: Vocab-parallel group the logits are sharded over, default None (full vocab).

    Returns:
        Log-probs of ``token_ids`` under the full-vocab softmax of ``logits``, shape (N, k),
        dtype float32, with gradient to ``logits``, identical on every rank of the group.
    """
    token_ids = token_ids.long()
    vocab = logits.size(-1) * (torch.distributed.get_world_size(process_group) if process_group is not None else 1)
    if ((token_ids < 0) | (token_ids >= vocab)).any():
        raise ValueError("token_ids contain an ID outside the logits vocabulary")
    return _TopKLogProbsFromLogits.apply(logits, token_ids, chunk_size, process_group)


def score_centering_weight_fn(
    rollout_is: Optional[str], rollout_is_threshold: str | float
) -> Callable[..., torch.Tensor]:
    """Build the token-level IS rule as a function of a ratio, shared by the head and sampled token.

    Args:
        rollout_is: None for no IS weight, "token" for TIS or IcePop depending on
            ``rollout_is_threshold``.
        rollout_is_threshold: Threshold specification, see ``_parse_rollout_is_threshold``: a
            single float or float-like string upper-clamps (TIS); a "lower_upper" string zeros
            ratios outside the band (IcePop).

    Returns:
        A function mapping a ratio tensor to its weight tensor of the same shape. It also takes
        the token's advantage, which these rules do not use.
    """
    if rollout_is is None:
        return lambda ratio, advantage=None: torch.ones_like(ratio)
    upper, lower = _parse_rollout_is_threshold(rollout_is_threshold)
    if lower is None:
        return lambda ratio, advantage=None: ratio.clamp(max=upper)
    return lambda ratio, advantage=None: torch.where(
        (ratio >= lower) & (ratio <= upper), ratio, torch.zeros_like(ratio)
    )


def score_centering_ppo_clip_weight_fn(
    clip_ratio_low: float, clip_ratio_high: float, clip_ratio_c: float
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Build the PPO-clip rule as a function of a ratio and the token's advantage.

    The clipped loss is a policy gradient weighted by the ratio where the clip is inactive and
    by zero where it is active, and which side is clipped depends on the advantage sign. The loss
    also has no gradient where its log-ratio clamp to [-20, 20] is active, and half of it at
    ``ratio == clip_ratio_c``, where it takes the minimum of two equal terms.

    Args:
        clip_ratio_low: Lower clip range, the loss keeps ratios above ``1 - clip_ratio_low``
            for negative advantages.
        clip_ratio_high: Upper clip range, the loss keeps ratios below ``1 + clip_ratio_high``
            for non-negative advantages.
        clip_ratio_c: Dual-clip bound, the loss keeps ratios below it for negative advantages.

    Returns:
        A function mapping a ratio tensor and a broadcastable advantage tensor to the weight
        tensor of the ratio's shape.
    """
    clamp_lower, clamp_upper = math.exp(-20.0), math.exp(20.0)
    upper = min(1 + clip_ratio_high, clamp_upper)
    negative_lower, negative_upper = max(1 - clip_ratio_low, clamp_lower), min(clip_ratio_c, clamp_upper)

    def weight_fn(ratio: torch.Tensor, advantage: torch.Tensor) -> torch.Tensor:
        negative = advantage < 0
        kept = torch.where(
            negative,
            (ratio >= negative_lower) & (ratio <= negative_upper),
            (ratio >= clamp_lower) & (ratio <= upper),
        )
        weight = torch.where(kept, ratio, torch.zeros_like(ratio))
        return torch.where(negative & (ratio == clip_ratio_c), weight / 2, weight)

    return weight_fn


def _tail_mass_f64(log_probs: torch.Tensor) -> torch.Tensor:
    """Compute the complement without first rounding the largest probability to one."""
    if log_probs.size(-1) == 0:
        return log_probs.new_ones(log_probs.shape[:-1], dtype=torch.float64)
    lp = log_probs.detach().double()
    peak, pivot = lp.max(dim=-1, keepdim=True)
    rest = lp.exp().scatter_(-1, pivot, 0.0).sum(-1)
    return (-peak.squeeze(-1).expm1() - rest).clamp_min(0.0)


def score_centering_correction(
    train_head_log_probs: torch.Tensor,
    sampler_head_log_probs: torch.Tensor,
    weight_fn: Callable[..., torch.Tensor],
    eps: float = 1e-6,
    advantages: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the per-token centering term ``sum_H sg[q w - alpha p] log p`` and the head masses.

    The sampler's tail (outside the top-k head H) is modeled as the trainer's tail rescaled by
    ``alpha = rho * weight_fn(1 / rho)`` with ``rho = (1 - q_mass) / (1 - p_mass)``, so the
    correction only needs the k head log-probs of both distributions. When the head covers the
    whole vocabulary, ``rho`` is ill-conditioned and the correction's value is not meaningful;
    only its gradient is (it still matches the exact full-vocabulary centering term).

    Args:
        train_head_log_probs: Trainer's full-vocab-normalized log-probs at the head ids,
            shape (N, k), any float dtype, with gradient to the trainer logits.
        sampler_head_log_probs: Actual sampler log-probs at the same head ids, shape (N, k).
            For incomplete truncated-support records, the trainer's full-vocabulary tail is
            the proxy: its mass may include tokens outside the unknown sampler support.
        weight_fn: Weight rule applied to the ratio p/q on the head and to the modeled tail's
            ratio, as returned by ``score_centering_weight_fn`` or
            ``score_centering_ppo_clip_weight_fn``.
        eps: Numerical floor for the tail masses in ``rho``. Default: 1e-6.
        advantages: Advantage of each row's sampled token, shape (N,), for weight rules that
            depend on it. Default: None.

    Returns:
        Tuple containing:
            correction: Centering term to subtract from the policy-gradient loss, shape (N,),
                dtype float32, with gradient to the trainer logits.
            sampler_head_mass: Sampler's head probability mass, shape (N,), dtype float32.
            train_head_mass: Trainer's head probability mass, shape (N,), dtype float32.
    """
    p_tail = _tail_mass_f64(train_head_log_probs).clamp_min(eps)
    train_head_log_probs = train_head_log_probs.float()
    with torch.no_grad():
        p = train_head_log_probs.exp()
        q = sampler_head_log_probs.float().exp()
        p_mass, q_mass = p.sum(-1), q.sum(-1)
        rho = (_tail_mass_f64(sampler_head_log_probs).clamp_min(eps) / p_tail).float()
        alpha = rho * weight_fn(1.0 / rho, advantages)
        log_ratio = train_head_log_probs - sampler_head_log_probs.float()
        head_weights = weight_fn(
            log_ratio.masked_fill(sampler_head_log_probs == float("-inf"), -torch.inf).exp(),
            None if advantages is None else advantages.unsqueeze(-1),
        )
        residual = q * head_weights - alpha.unsqueeze(-1) * p
    zero = residual == 0
    underflow = zero & train_head_log_probs.isneginf() & sampler_head_log_probs.isfinite() & (head_weights > 0)
    correction = (residual * train_head_log_probs.masked_fill(zero, 0.0)).masked_fill(underflow, -torch.inf).sum(-1)
    return correction, q_mass, p_mass


def score_centering_support_correction(
    train_head_log_probs: torch.Tensor,
    sampler_head_log_probs: torch.Tensor,
    weight_fn: Callable[..., torch.Tensor],
    advantages: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the centering term over the sampler's support held in the head.

    Slots with ``-inf`` sampler log-prob lie outside the support S. The trainer is renormalized
    over S, ``p^S = p / p(S)``, and the term is ``sum_S sg[q w - (sum_S q w) p^S] log p^S``, whose
    gradient is the exact centering term of the policy restricted to S.
    Trainer-masked actions contribute no weight to this baseline.

    Args:
        train_head_log_probs: Trainer's full-vocab-normalized log-probs at the head ids,
            shape (N, k), any float dtype, with gradient to the trainer logits.
        sampler_head_log_probs: Sampler's support-normalized log-probs at the same head ids,
            ``-inf`` outside the support, shape (N, k), any float dtype.
        weight_fn: Weight rule applied to the ratio p^S/q on the support, as returned by
            ``score_centering_weight_fn`` or ``score_centering_ppo_clip_weight_fn``.
        advantages: Advantage of each row's sampled token, shape (N,), for weight rules that
            depend on it. Default: None.

    Returns:
        Tuple containing:
            correction: Centering term to subtract from the policy-gradient loss, shape (N,),
                dtype float32, with gradient to the trainer logits.
            log_support_mass: ``log p(S)``, shape (N,), dtype float32, with gradient to the
                trainer logits; subtracted from the sampled token's log-prob to score it under p^S.
            sampler_head_mass: Sampler's head probability mass, shape (N,), dtype float32.
    """
    sampler_head_log_probs = sampler_head_log_probs.float()
    in_support = sampler_head_log_probs != float("-inf")
    train_head_log_probs = train_head_log_probs.float().masked_fill(~in_support, float("-inf"))
    active = train_head_log_probs != float("-inf")
    empty = ~active.any(-1)
    log_support_mass = train_head_log_probs.masked_fill(empty.unsqueeze(-1), 0.0).logsumexp(-1)
    train_support_log_probs = train_head_log_probs - log_support_mass.unsqueeze(-1)
    with torch.no_grad():
        q = sampler_head_log_probs.exp()
        ratio = (train_support_log_probs - sampler_head_log_probs).masked_fill(~active, float("-inf")).exp()
        weighted = torch.where(
            active,
            q * weight_fn(ratio, None if advantages is None else advantages.unsqueeze(-1)),
            0.0,
        )  # Center only over the intersection.
        residual = weighted - weighted.sum(-1, keepdim=True) * train_support_log_probs.exp()
    correction = (residual * train_support_log_probs.masked_fill(residual == 0, 0.0)).sum(-1)
    mass = q.sum(-1)
    return correction.masked_fill(~mass.isfinite(), torch.nan), log_support_mass.masked_fill(empty, -torch.inf), mass


def score_centering_auto_correction(
    train_head_log_probs: torch.Tensor,
    sampler_head_log_probs: torch.Tensor,
    weight_fn: Callable[..., torch.Tensor],
    support_complete: torch.Tensor,
    advantages: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align to verified support per token, otherwise use the trainer-tail approximation.

    Coverage comes from the probability-record provider, not a configured top-k inequality
    or a head mass close to one. The recording head is the current support budget. Missing
    complete-support evidence selects the existing full-vocabulary trainer-tail proxy,
    with full-vocabulary trainer normalization for both centering and sampled scoring.

    Args:
        train_head_log_probs: Full-vocabulary-normalized trainer head, shape (N, k).
        sampler_head_log_probs: Actual processed sampler head, shape (N, k).
        weight_fn: Token-level weighting rule.
        support_complete: Verified complete-support receipts, bool tensor of shape (N,).
        advantages: Advantage of each row's sampled token, shape (N,), for weight rules that
            depend on it. Default: None.

    Returns:
        Correction, sampled-score log-normalizer shift (zero for approximate rows), sampler
        head mass, and trainer's full-vocabulary probability mass on the recorded support/head.
    """
    # Neutralize only unselected inputs so neither branch poisons the other's backward.
    aligned, train, sampler = support_complete.unsqueeze(-1), train_head_log_probs, sampler_head_log_probs
    correction, sampler_mass, train_mass = score_centering_correction(
        train.masked_fill(aligned, -torch.inf),
        sampler.masked_fill(aligned, -torch.inf),
        weight_fn,
        advantages=advantages,
    )
    support_correction, log_support_mass, support_sampler_mass = score_centering_support_correction(
        train.masked_fill(~aligned, -torch.inf),
        sampler.masked_fill(~aligned, -torch.inf),
        weight_fn,
        advantages=advantages,
    )
    return (
        torch.where(support_complete, support_correction, correction),
        log_support_mass.masked_fill(log_support_mass == -torch.inf, 0.0),
        torch.where(support_complete, support_sampler_mass, sampler_mass),
        torch.where(support_complete, log_support_mass.detach().exp(), train_mass),
    )


def _pad_packed_rows(tensor: torch.Tensor, pad_size: int, value: float | int | bool = 0) -> torch.Tensor:
    if not pad_size:
        return tensor
    shape = list(tensor.shape)
    shape[1] = pad_size
    padding = torch.full(shape, value, dtype=tensor.dtype, device=tensor.device)
    return torch.cat((tensor, padding), dim=1)


def _response_to_packed_rows(response_values: torch.Tensor, data: TensorDict) -> torch.Tensor:
    """Lay per-response-token values over the packed rows that predict them, zero elsewhere.

    The inverse of ``no_padding_2_padding``, which the loss uses to read model outputs back.
    """
    input_ids = data["input_ids"]
    rows = torch.arange(input_ids.values().shape[0], device=response_values.device)
    response_rows = no_padding_2_padding(rows, data)
    is_response = no_padding_2_padding(torch.ones_like(rows, dtype=torch.bool), data)
    packed = response_values.new_zeros(rows.shape)
    packed[response_rows[is_response]] = response_values[is_response]
    return torch.nested.nested_tensor_from_jagged(packed, input_ids.offsets())


def score_centering_logits_processor(
    student_logits: Optional[torch.Tensor],
    data: TensorDict,
    config: ActorConfig,
    data_format: str = "thd",
    student_topk_log_probs: Optional[torch.Tensor] = None,
    quant_align_size: Optional[int] = None,
    min_local_rows: Optional[int] = None,
    cp_layout: str = "zigzag",
    local_cp_size: Optional[int] = None,
    pad_to_length_bucket: Optional[int] = None,
) -> dict[str, torch.Tensor]:
    """Per-token centering term from the trainer logits, in the engine's logits-processor slot.

    Args:
        student_logits: Trainer logits, already temperature-scaled, shape (1, nnz/sp, V); under the
            megatron strategy the local vocab-parallel shard, shape (1, nnz/cp, V/tp).
        data: Micro input batch, holding the nested ``rollout_topk_ids``/``rollout_topk_log_probs``
            sampler heads of shape [B, j, k] and the optional ``rollout_support_complete`` receipts.
            With ``loss_type="ppo_clip"`` also the per-response-token ``advantages``.
        config: Actor configuration, used for ``strategy`` and ``policy_loss.rollout_correction``.
        data_format: "thd" or "bshd". Only "thd" is supported.
        quant_align_size, pad_to_length_bucket, cp_layout, local_cp_size: how the Megatron engine packed
            the student inputs, so the sampler heads are packed into the same rows as ``student_logits``.

    Returns:
        Dict with, each of shape (1, nnz/sp):
            sc_correction: Centering term, with gradient to ``student_logits``.
            sc_sampler_head_mass: Sampler's head probability mass, detached.
            sc_train_head_mass: Trainer's head probability mass, detached.
            sc_log_support_mass: Trainer's log support mass for aligned rows, zero otherwise.
            sc_support_aligned: Fraction indicator for verified support alignment.
            sc_sampler_tail_mass: Sampler probability mass outside the recorded head.
            sc_support_unknown: Approximate rows with near-unit head mass but no coverage proof.
    """
    if data_format != "thd":
        raise NotImplementedError("score centering supports the thd (remove padding) format only.")
    receipt = data.get("rollout_support_complete", None)
    rollout_correction = config.policy_loss.rollout_correction
    advantages = None
    if rollout_correction.get("loss_type", "ppo_clip") == "ppo_clip":
        # the clip rule of a row follows the advantage sign of the token that row predicts
        advantages = _response_to_packed_rows(data.select("advantages").to_padded_tensor()["advantages"], data)
    process_group = None
    if config.strategy == "megatron":
        from megatron.core.parallel_state import get_tensor_model_parallel_group

        from verl.workers.engine.megatron.models.util import preprocess_thd_engine

        thd_kwargs = dict(
            quant_align_size=quant_align_size,
            min_local_rows=min_local_rows,
            pad_to_length_bucket=pad_to_length_bucket,
            local_cp_size=local_cp_size,
            cp_layout=cp_layout,
        )
        topk_ids, *_ = preprocess_thd_engine(data["rollout_topk_ids"], pre_process=True, **thd_kwargs)
        topk_log_probs, *_ = preprocess_thd_engine(data["rollout_topk_log_probs"], pre_process=True, **thd_kwargs)
        if receipt is not None:
            support_complete, *_ = preprocess_thd_engine(receipt, pre_process=True, **thd_kwargs)
        if advantages is not None:
            advantages, *_ = preprocess_thd_engine(advantages, pre_process=True, **thd_kwargs)
        process_group = get_tensor_model_parallel_group()
    else:
        topk_ids = data["rollout_topk_ids"].values().unsqueeze(0)
        topk_log_probs = data["rollout_topk_log_probs"].values().unsqueeze(0)
        if receipt is not None:
            support_complete = receipt.values().unsqueeze(0)
        if advantages is not None:
            advantages = advantages.values().unsqueeze(0)

        if pad_to_length_bucket is not None:
            static_pad_size = (-topk_ids.shape[1]) % pad_to_length_bucket
            topk_ids = _pad_packed_rows(topk_ids, static_pad_size)
            topk_log_probs = _pad_packed_rows(
                topk_log_probs, static_pad_size, value=-math.log(topk_log_probs.shape[-1])
            )
            if receipt is not None:
                support_complete = _pad_packed_rows(support_complete, static_pad_size, value=False)
            if advantages is not None:
                advantages = _pad_packed_rows(advantages, static_pad_size)

        sp_size = get_ulysses_sequence_parallel_world_size()
        if sp_size > 1:
            sp_pad_size = (-topk_ids.shape[1]) % sp_size
            topk_ids = _pad_packed_rows(topk_ids, sp_pad_size)
            topk_log_probs = _pad_packed_rows(topk_log_probs, sp_pad_size, value=-math.log(topk_log_probs.shape[-1]))
            if receipt is not None:
                support_complete = _pad_packed_rows(support_complete, sp_pad_size, value=False)
            if advantages is not None:
                advantages = _pad_packed_rows(advantages, sp_pad_size)
            topk_ids = slice_input_tensor(topk_ids, dim=1, padding=False)
            topk_log_probs = slice_input_tensor(topk_log_probs, dim=1, padding=False)
            if receipt is not None:
                support_complete = slice_input_tensor(support_complete, dim=1, padding=False)
            if advantages is not None:
                advantages = slice_input_tensor(advantages, dim=1, padding=False)
    if receipt is None:
        support_complete = torch.zeros(topk_ids.shape[:2], device=topk_ids.device, dtype=torch.bool)
    if advantages is not None:
        weight_fn = score_centering_ppo_clip_weight_fn(*ppo_clip_ratios(config))
        advantages = advantages.squeeze(0)
    else:
        weight_fn = score_centering_weight_fn(
            rollout_correction.get("rollout_is", None), rollout_correction.get("rollout_is_threshold", 2.0)
        )
    if student_topk_log_probs is None:
        if student_logits is None:
            raise ValueError("Either student_logits or student_topk_log_probs must be provided")
        train_head_log_probs = topk_log_probs_from_logits(
            student_logits.squeeze(0), topk_ids.squeeze(0), process_group=process_group
        )
    else:
        if student_logits is not None:
            raise ValueError("Provide either student_logits or student_topk_log_probs, not both")
        if student_topk_log_probs.shape != topk_ids.shape:
            raise ValueError("student_topk_log_probs must match the aligned rollout_topk_ids shape")
        train_head_log_probs = student_topk_log_probs.squeeze(0)
    complete = support_complete.squeeze(0)
    sampler_lp = topk_log_probs.squeeze(0)
    in_head = sampler_lp != float("-inf")  # Rollout records use -inf for dummy slots.
    correction, log_support_mass, sampler_head_mass, train_head_mass = score_centering_auto_correction(
        train_head_log_probs.masked_fill(~in_head, -torch.inf), sampler_lp, weight_fn, complete, advantages
    )
    has_overlap = (in_head & train_head_log_probs.isfinite()).any(-1) & log_support_mass.isfinite()
    tail_mass = _tail_mass_f64(sampler_lp).float().masked_fill(~sampler_head_mass.isfinite(), float("nan"))
    return {
        "sc_correction": correction.unsqueeze(0),
        "sc_sampler_head_mass": sampler_head_mass.unsqueeze(0),
        "sc_train_head_mass": train_head_mass.unsqueeze(0),
        "sc_log_support_mass": log_support_mass.unsqueeze(0),
        "sc_support_aligned": (complete & has_overlap & sampler_head_mass.isfinite()).float().unsqueeze(0),
        "sc_sampler_tail_mass": tail_mass.unsqueeze(0),
        "sc_support_unknown": ((~complete) & (tail_mass <= 1e-6)).float().unsqueeze(0),
    }


def score_centering_ppo_loss(
    config: ActorConfig,
    model_output: dict = None,
    data: TensorDict = None,
    dp_group=None,
    student_logits: torch.Tensor = None,
    student_topk_log_probs: torch.Tensor = None,
    data_format: str = "thd",
    quant_align_size: Optional[int] = None,
    min_local_rows: Optional[int] = None,
    cp_layout: str = "zigzag",
    local_cp_size: Optional[int] = None,
    pad_to_length_bucket: Optional[int] = None,
):
    """Actor loss function used both for the logits processor and the final policy loss.
    - student_logits is not None, compute the centering term in the logits processor.
    - student_logits is None, compute the final policy loss.

    Args:
        config: Actor configuration.
        model_output: Model output, including log_probs and sc_correction.
        data: Micro input batch, contains the nested rollout top-k head.
        dp_group: Data parallel group for ``ppo_loss``.
        student_logits: (1, nnz/sp, V).
        data_format: "thd" or "bshd". Only "thd" is supported.
        quant_align_size, pad_to_length_bucket, cp_layout, local_cp_size: how the Megatron engine packed
            the student inputs, see ``score_centering_logits_processor``.

    Returns:
        student_logits is not None: dict from ``score_centering_logits_processor``.
        student_logits is None: the (loss, metrics) tuple from ``ppo_loss``.
    """
    if student_logits is not None or student_topk_log_probs is not None:
        return score_centering_logits_processor(
            student_logits,
            data,
            config,
            data_format,
            student_topk_log_probs=student_topk_log_probs,
            quant_align_size=quant_align_size,
            min_local_rows=min_local_rows,
            pad_to_length_bucket=pad_to_length_bucket,
            cp_layout=cp_layout,
            local_cp_size=local_cp_size,
        )
    rollout_correction = config.policy_loss.get("rollout_correction", None) or {}
    if rollout_correction.get("score_centering", False) and "sc_correction" not in model_output:
        # an entrypoint that never sets the micro-batch flag would otherwise train plain bypass PG
        raise RuntimeError(
            "score centering is enabled but the logits processor did not run: the trainer must set the "
            "score_centering micro-batch flag (supported by the v1 trainer only)."
        )
    if "sc_log_support_mass" in model_output:
        # score the sampled token under the trainer renormalized over the sampler's support; the engines
        # nest each output on its own offsets, so the shift is applied to the flat values
        model_output = dict(model_output)
        log_probs, log_support_mass = model_output["log_probs"], model_output.pop("sc_log_support_mass")
        model_output["log_probs"] = torch.nested.nested_tensor_from_jagged(
            log_probs.values() - log_support_mass.values(), log_probs.offsets()
        )
    return ppo_loss(config, model_output, data, dp_group)
