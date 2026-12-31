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

    Backward saves the logits, ids and a few scalars per row, and reconstructs the softmax
    per chunk. Under vocab parallelism each rank holds a contiguous
    vocab shard: the row maximum and normalizer are all-reduced across the group and ids
    outside the local shard contribute zero to the summed gather.
    """

    @staticmethod
    def forward(ctx, logits, token_ids, chunk_size, process_group, has_sampled_token):
        n, vocab_size = logits.shape
        vocab_start = _vocab_start(vocab_size, process_group)
        chunk_size = chunk_size if chunk_size > 0 else max(n, 1)
        output = torch.empty(token_ids.shape, device=logits.device, dtype=torch.float32)
        maxima = torch.empty((n, 1), device=logits.device, dtype=torch.float32)
        denominators = torch.empty_like(maxima)
        # A different all-reduce size can change the fp32 summation order across TP ranks.
        # Preserve Megatron CE's full-row reduction for the sample with one scalar per row.
        separate_sum = has_sampled_token and process_group is not None and n > chunk_size
        sampled_denominators = torch.empty_like(maxima) if separate_sum else None
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            work = logits[start:end].to(dtype=torch.float32, copy=True)
            maximum = work.max(dim=-1, keepdim=True).values
            _all_reduce(maximum, torch.distributed.ReduceOp.MAX, process_group)
            local_ids, local_mask = _local_ids(token_ids[start:end], vocab_start, vocab_size)
            targets = work.gather(-1, local_ids).masked_fill_(~local_mask, 0.0)
            _all_reduce(targets, torch.distributed.ReduceOp.SUM, process_group)
            work.sub_(maximum).exp_()
            denominator = work.sum(dim=-1, keepdim=True)
            if separate_sum:
                sampled_denominators[start:end] = denominator
            _all_reduce(denominator, torch.distributed.ReduceOp.SUM, process_group)
            output[start:end] = targets - maximum
            head = output[start:end, :-1] if separate_sum else output[start:end]
            head.sub_(denominator.log())
            maxima[start:end] = maximum
            denominators[start:end] = denominator
            del work
        if separate_sum:
            _all_reduce(sampled_denominators, torch.distributed.ReduceOp.SUM, process_group)
            output[:, -1:].sub_(sampled_denominators.log())
        ctx.save_for_backward(logits, token_ids, maxima, denominators, sampled_denominators)
        # The joint backward needs two fp32 tiles. Keep their combined size
        # within the same row budget as the head-only backward.
        ctx.chunk_size = max(1, min(n, chunk_size) // 2) if has_sampled_token else chunk_size
        ctx.vocab_start = vocab_start
        ctx.has_sampled_token = has_sampled_token
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        logits, token_ids, maxima, denominators, sampled_denominators = ctx.saved_tensors
        n, vocab_size = logits.shape
        grad_input = torch.empty_like(logits)
        for start in range(0, n, ctx.chunk_size):
            end = min(start + ctx.chunk_size, n)
            work = logits[start:end].to(dtype=torch.float32, copy=True)
            work.sub_(maxima[start:end]).exp_()
            grad = grad_output[start:end].float()
            local_ids, local_mask = _local_ids(token_ids[start:end], ctx.vocab_start, vocab_size)
            if ctx.has_sampled_token:
                # Match Megatron's separate cross-entropy VJP. Round each branch to the
                # logits dtype *before* adding, including when the sampled id is in the head.
                normalizer = sampled_denominators if sampled_denominators is not None else denominators
                sampled = work.div(normalizer[start:end])
                sampled.scatter_add_(-1, local_ids[:, -1:], -local_mask[:, -1:].float())
                grad_input[start:end] = sampled.mul_(-grad[:, -1:])
                del sampled
                grad, local_ids, local_mask = grad[:, :-1].contiguous(), local_ids[:, :-1], local_mask[:, :-1]
            work.div_(denominators[start:end]).mul_(-grad.sum(dim=-1, keepdim=True))
            work.scatter_add_(-1, local_ids, grad.masked_fill(~local_mask, 0.0))
            if ctx.has_sampled_token:
                grad_input[start:end].add_(work.to(logits.dtype))
            else:
                grad_input[start:end] = work
            del work
        # every rank differentiates the same replicated output, so no all-reduce here
        return grad_input, None, None, None, None


def topk_log_probs_from_logits(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    chunk_size: int = TOPK_LOG_PROB_CHUNK_SIZE,
    process_group: Optional[torch.distributed.ProcessGroup] = None,
    *,
    sampled_token_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute full-vocab-normalized log-probs of ``logits`` at ``token_ids``, chunked for memory.

    Equivalent to ``torch.log_softmax(logits, dim=-1).gather(-1, token_ids)`` but never
    materializes the full (N, V) softmax at once: the normalizer is recomputed per chunk in
    forward and backward, bounding the extra fp32 workspace to (chunk_size, V).

    Args:
        logits: Trainer logits, shape (N, V), any float dtype. With ``process_group``, the
            local vocab shard of rank r covers global ids ``[r * V, (r + 1) * V)``.
        sampled_token_ids: Optional (N,) global ids. Append their log-probs as a separate last column.
        token_ids: Global token ids to gather, shape (N, k), any integer dtype.
        chunk_size: Number of rows processed per chunk. Default: 4096.
        process_group: Vocab-parallel group the logits are sharded over, default None (full vocab).

    Returns:
        Log-probs under the full-vocab softmax, shape (N, k) or (N, k + 1) with sampled ids,
        dtype float32, with gradient to ``logits``, identical on every rank of the group.
    """
    if sampled_token_ids is not None:
        token_ids = torch.cat((token_ids, sampled_token_ids.unsqueeze(-1)), dim=-1)
    return _TopKLogProbsFromLogits.apply(
        logits, token_ids.long(), chunk_size, process_group, sampled_token_ids is not None
    )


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
    train_head_log_probs = train_head_log_probs.float()
    with torch.no_grad():
        p = train_head_log_probs.exp()
        q = sampler_head_log_probs.float().exp()
        p_mass, q_mass = p.sum(-1), q.sum(-1)
        rho = (1 - q_mass).clamp_min(eps) / (1 - p_mass).clamp_min(eps)
        alpha = rho * weight_fn(1.0 / rho, advantages)
        head_weights = weight_fn(
            (train_head_log_probs - sampler_head_log_probs.float()).exp(),
            None if advantages is None else advantages.unsqueeze(-1),
        )
        residual = q * head_weights - alpha.unsqueeze(-1) * p
    correction = (residual * train_head_log_probs).sum(-1)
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
    in_support = sampler_head_log_probs.isfinite()
    train_head_log_probs = train_head_log_probs.float().masked_fill(~in_support, float("-inf"))
    log_support_mass = train_head_log_probs.logsumexp(-1)
    train_support_log_probs = (train_head_log_probs - log_support_mass.unsqueeze(-1)).masked_fill(~in_support, 0.0)
    with torch.no_grad():
        q = sampler_head_log_probs.exp()
        ratio = torch.where(in_support, (train_support_log_probs - sampler_head_log_probs).exp(), torch.ones_like(q))
        weighted = q * weight_fn(ratio, None if advantages is None else advantages.unsqueeze(-1))
        residual = weighted - weighted.sum(-1, keepdim=True) * train_support_log_probs.exp() * in_support
    correction = (residual * train_support_log_probs).sum(-1)
    return correction, log_support_mass, q.sum(-1)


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
    correction, sampler_mass, train_mass = score_centering_correction(
        train_head_log_probs, sampler_head_log_probs, weight_fn, advantages=advantages
    )
    # Unselected support calculations must also be finite: a malformed/empty support may
    # otherwise propagate NaN gradients through torch.where's unselected branch.
    safe_sampler = torch.where(
        support_complete.unsqueeze(-1),
        sampler_head_log_probs,
        torch.full_like(sampler_head_log_probs, -math.log(sampler_head_log_probs.shape[-1])),
    )
    support_correction, log_support_mass, _ = score_centering_support_correction(
        train_head_log_probs, safe_sampler, weight_fn, advantages
    )
    return (
        torch.where(support_complete, support_correction, correction),
        torch.where(support_complete, log_support_mass, torch.zeros_like(log_support_mass)),
        sampler_mass,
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
    sampled_token_ids: Optional[torch.Tensor] = None,
) -> dict[str, torch.Tensor]:
    """Per-token centering term from the trainer logits, in the engine's logits-processor slot.

    Args:
        student_logits: Trainer logits, already temperature-scaled, shape (1, nnz/sp, V); under the
            megatron strategy the local vocab-parallel shard, shape (1, nnz/cp, V/tp).
        sampled_token_ids: Optional packed, already shifted labels matching the rows of ``student_logits``.
        data: Micro input batch, holding the nested ``rollout_topk_ids``/``rollout_topk_log_probs``
            sampler heads of shape [B, j, k] and the optional ``rollout_support_complete`` receipts.
            With ``loss_type="ppo_clip"`` also the per-response-token ``advantages``.
        config: Actor configuration, used for ``strategy`` and ``policy_loss.rollout_correction``.
        data_format: "thd" or "bshd". Only "thd" is supported.
        quant_align_size, pad_to_length_bucket, cp_layout, local_cp_size: how the Megatron engine packed
            the student inputs, so the sampler heads are packed into the same rows as ``student_logits``.

    Returns:
        Dict with, each of shape (1, nnz/sp):
            log_probs: Sampled log-probabilities, only when ``sampled_token_ids`` is supplied.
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
    outputs = {}
    if student_topk_log_probs is None:
        if student_logits is None:
            raise ValueError("Either student_logits or student_topk_log_probs must be provided")
        train_head_log_probs = topk_log_probs_from_logits(
            student_logits.squeeze(0),
            topk_ids.squeeze(0),
            process_group=process_group,
            sampled_token_ids=sampled_token_ids.squeeze(0) if sampled_token_ids is not None else None,
        )
        if sampled_token_ids is not None:
            outputs["log_probs"] = train_head_log_probs[:, -1].unsqueeze(0)
            train_head_log_probs = train_head_log_probs[:, :-1]
    else:
        if sampled_token_ids is not None:
            raise ValueError("sampled_token_ids requires student_logits")
        if student_logits is not None:
            raise ValueError("Provide either student_logits or student_topk_log_probs, not both")
        if student_topk_log_probs.shape != topk_ids.shape:
            raise ValueError("student_topk_log_probs must match the aligned rollout_topk_ids shape")
        train_head_log_probs = student_topk_log_probs.squeeze(0)
    complete = support_complete.squeeze(0)
    correction, log_support_mass, sampler_head_mass, train_head_mass = score_centering_auto_correction(
        train_head_log_probs, topk_log_probs.squeeze(0), weight_fn, complete, advantages
    )
    tail_mass = (1 - sampler_head_mass).clamp(min=0)
    return {
        **outputs,
        "sc_correction": correction.unsqueeze(0),
        "sc_sampler_head_mass": sampler_head_mass.unsqueeze(0),
        "sc_train_head_mass": train_head_mass.unsqueeze(0),
        "sc_log_support_mass": log_support_mass.unsqueeze(0),
        "sc_support_aligned": complete.float().unsqueeze(0),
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
    sampled_token_ids: Optional[torch.Tensor] = None,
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
        sampled_token_ids: Packed labels for the non-fused Megatron logits processor.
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
            sampled_token_ids=sampled_token_ids,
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
    return ppo_loss(config, model_output, data, dp_group)
