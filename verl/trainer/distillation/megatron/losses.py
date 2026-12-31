# Copyright 2025 Bytedance Ltd. and/or its affiliates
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


from typing import Optional

import torch

from verl.trainer.distillation.tail_kl import compute_tail_aware_logit_gradient, compute_tail_bucket_kl
from verl.workers.config import DistillationConfig, DistillationLossConfig
from verl.workers.engine.megatron.models.util import preprocess_thd_engine


def vocab_parallel_log_softmax(
    vp_logits: torch.Tensor,
) -> torch.Tensor:
    """Compute FP32 log probabilities without overlapping full-shard temporaries."""
    from megatron.core.parallel_state import get_tensor_model_parallel_group

    group = get_tensor_model_parallel_group()
    if vp_logits.dtype == torch.float64:
        vp_logits = vp_logits.float()
    # The maximum is an input value. Promote just the row maxima so the
    # subtraction and all subsequent operations run in FP32.
    logits_max = vp_logits.amax(dim=-1, keepdim=True).float()
    torch.distributed.all_reduce(logits_max, op=torch.distributed.ReduceOp.MAX, group=group)

    # Release the exponential workspace before forming the result. Repeating
    # the shift preserves very small log probabilities even if exp underflows.
    sum_exp = (vp_logits - logits_max).exp_().sum(dim=-1, keepdim=True)
    torch.distributed.all_reduce(sum_exp, op=torch.distributed.ReduceOp.SUM, group=group)
    return (vp_logits - logits_max).sub_(sum_exp.log())


class _VocabParallelKLDivergence(torch.autograd.Function):
    """
    Adapted from:
      https://github.com/verl-project/verl-recipe/blob/ccdb8d140dfc540761a9b209b854dbd2c0011e7e/gkd/megatron/megatron_kl_loss.py.
    """

    @staticmethod
    def forward(
        ctx,
        vp_logits: torch.Tensor,
        target_topk_logps: torch.Tensor,
        target_topk_indices: torch.Tensor,
        log_prob_min_clamp: Optional[float],
        include_tail: bool,
        tail_mass_eps: float,
    ):
        """
        NOTE:
          - `target_topk_*` (indices/logprobs) are in *global vocab* coordinates.
          - `vp_logits` are the *local shard* of the vocab-parallel logits on this TP rank.
          This function masks out target top-k entries that do not belong to the local shard.
        """
        from megatron.core.parallel_state import (
            get_tensor_model_parallel_group,
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )
        from megatron.core.tensor_parallel.utils import VocabUtility

        # Compute softmax over vocab-parallel logits
        vp_source_logps = vocab_parallel_log_softmax(vp_logits)

        # Find the vocab range owned by this partition
        rank = get_tensor_model_parallel_rank()
        world_size = get_tensor_model_parallel_world_size()
        partition_vocab_size = vp_logits.size(-1)
        vocab_start_index, vocab_end_index = VocabUtility.vocab_range_from_per_partition_vocab_size(
            partition_vocab_size, rank, world_size
        )

        target_topk_indices_global = target_topk_indices

        # Which target top-k indices fall into this partition's vocab range?
        topk_indices_in_vocab_mask = (target_topk_indices >= vocab_start_index) & (
            target_topk_indices < vocab_end_index
        )

        # Convert global indices -> local indices for this shard.
        # For indices not on this shard, set index=0 as a dummy (and mask them out later).
        target_topk_logps = target_topk_logps.clone()
        target_topk_indices = (target_topk_indices - vocab_start_index).long()
        target_topk_indices[~topk_indices_in_vocab_mask] = 0

        # Target probs/logps (teacher distribution restricted to top-k), masked to this shard.
        # Compute the logging metric before clamping and masking so it represents the original
        # mass of the provided top-k distribution (global), independent of TP sharding.
        target_topk_mass = torch.sum(torch.exp(target_topk_logps.float()), dim=-1)
        if log_prob_min_clamp is not None:
            target_topk_logps = target_topk_logps.clamp_min(log_prob_min_clamp)
        target_topk_logps = target_topk_logps.float()
        target_topk_probs = torch.exp(target_topk_logps)
        target_topk_probs[~topk_indices_in_vocab_mask] = 0
        target_topk_logps[~topk_indices_in_vocab_mask] = 0

        # Gather source log probabilities at the target top-k indices (local indices)
        topk = target_topk_indices.size(-1)
        vp_source_topk_logps = vp_source_logps.gather(-1, target_topk_indices)

        if include_tail and log_prob_min_clamp is not None:
            raise ValueError(
                "Tail-aware top-k KL requires log_prob_min_clamp=None because per-entry clamping "
                "breaks the coarse-grained probability distribution."
            )

        # For logging: mass of student probs that lands on the teacher's top-k indices.
        # Compute it before clamping; entries outside this TP shard contribute zero.
        vp_source_topk_probs = vp_source_topk_logps.exp() * topk_indices_in_vocab_mask  # (b, s, topk)
        per_token_topk_mass = torch.sum(vp_source_topk_probs, dim=-1)  # (b, s)
        torch.distributed.all_reduce(
            per_token_topk_mass,
            op=torch.distributed.ReduceOp.SUM,
            group=get_tensor_model_parallel_group(),
        )

        # `active_mask` tracks entries that should receive gradient.
        # If clamping is enabled, entries with log p_i <= clamp have zero gradient w.r.t. logits.
        active_mask = topk_indices_in_vocab_mask
        if log_prob_min_clamp is not None:
            active_mask = active_mask & (vp_source_topk_logps > log_prob_min_clamp)
            vp_source_topk_logps = vp_source_topk_logps.clamp_min(log_prob_min_clamp)
            target_active_probs = target_topk_probs.clone()
            target_active_probs[~active_mask] = 0
            target_active_mass = target_active_probs.sum(dim=-1)
            torch.distributed.all_reduce(
                target_active_mass,
                op=torch.distributed.ReduceOp.SUM,
                group=get_tensor_model_parallel_group(),
            )
        else:
            target_active_mass = target_topk_mass

        # For out-of-shard entries, log p is set to 0 so they contribute nothing after all-reduce.
        vp_source_topk_logps[~topk_indices_in_vocab_mask] = 0

        #   This computes the forward KL: KL(P || Q), where
        #     P = target distribution (teacher top-k probs) and
        #     Q = source distribution (student probs at those indices).
        per_token_kl_loss = torch.sum(
            target_topk_probs * (target_topk_logps - vp_source_topk_logps),
            dim=-1,
        )  # (b, s)

        torch.distributed.all_reduce(
            per_token_kl_loss,
            op=torch.distributed.ReduceOp.SUM,
            group=get_tensor_model_parallel_group(),
        )

        tail_loss = torch.zeros_like(per_token_kl_loss)
        if include_tail:
            tail_loss = compute_tail_bucket_kl(
                student_topk_mass=per_token_topk_mass,
                teacher_topk_mass=target_topk_mass,
                tail_mass_eps=tail_mass_eps,
            )
            per_token_kl_loss = per_token_kl_loss + tail_loss

        # Compute the student's global top-k ids from per-rank vocab-shard candidates.
        local_topk = min(topk, partition_vocab_size)
        local_student_topk_logps, local_student_topk_ids = torch.topk(vp_source_logps, k=local_topk, dim=-1)
        local_student_topk_ids = local_student_topk_ids + vocab_start_index
        gathered_student_topk_logps = [torch.empty_like(local_student_topk_logps) for _ in range(world_size)]
        gathered_student_topk_ids = [torch.empty_like(local_student_topk_ids) for _ in range(world_size)]
        torch.distributed.all_gather(
            gathered_student_topk_logps, local_student_topk_logps, group=get_tensor_model_parallel_group()
        )
        torch.distributed.all_gather(
            gathered_student_topk_ids, local_student_topk_ids, group=get_tensor_model_parallel_group()
        )
        student_topk_logps = torch.cat(gathered_student_topk_logps, dim=-1)
        student_topk_ids = torch.cat(gathered_student_topk_ids, dim=-1)
        _, student_topk_positions = torch.topk(student_topk_logps, k=topk, dim=-1)
        student_topk_ids = torch.gather(student_topk_ids, dim=-1, index=student_topk_positions)

        per_target_token_kl = target_topk_probs * (target_topk_logps - vp_source_topk_logps)
        torch.distributed.all_reduce(
            per_target_token_kl,
            op=torch.distributed.ReduceOp.SUM,
            group=get_tensor_model_parallel_group(),
        )

        # Diagnostics for tracking teacher/student top-k overlap in OPD, following
        # "Rethinking On-Policy Distillation of Large Language Models" (arXiv:2604.13016).
        overlap_mask = (target_topk_indices_global.unsqueeze(-1) == student_topk_ids.unsqueeze(-2)).any(dim=-1)
        overlap_count = overlap_mask.sum(dim=-1)
        overlap_token_advantage_sum = (-per_target_token_kl * overlap_mask).sum(dim=-1)
        overlap_token_advantage = overlap_token_advantage_sum / overlap_count.clamp_min(1)
        overlap_token_advantage = torch.where(
            overlap_count > 0, overlap_token_advantage, torch.zeros_like(overlap_token_advantage)
        )

        # Both gather and topk have copied the selected values. Reuse the
        # private log-probability buffer for the per-token derivative; never
        # write to the model's logits, which may also feed the policy loss.
        ctx.logits_dtype = vp_logits.dtype
        if ctx.needs_input_grad[0]:
            probs = vp_source_logps.exp_()
            if include_tail:
                derivative = compute_tail_aware_logit_gradient(
                    student_probs=probs,
                    teacher_topk_probs=target_topk_probs,
                    teacher_topk_indices=target_topk_indices,
                    teacher_topk_mask=active_mask,
                    student_topk_mass=per_token_topk_mass,
                    teacher_topk_mass=target_topk_mass,
                    tail_mass_eps=tail_mass_eps,
                )
            else:
                # dKL/dz_j = p_j * sum(active q) - active q_j. Repeated ids
                # add, including a real token zero next to masked placeholders.
                derivative = probs.mul_(target_active_mass.unsqueeze(-1))
                derivative.scatter_add_(-1, target_topk_indices, -target_topk_probs * active_mask)
            ctx.save_for_backward(derivative)

        per_token_topk_mass = per_token_topk_mass.detach()
        target_topk_mass = target_topk_mass.detach()
        overlap_count = overlap_count.detach()
        overlap_token_advantage = overlap_token_advantage.detach()
        tail_loss = tail_loss.detach()
        ctx.mark_non_differentiable(
            per_token_topk_mass, target_topk_mass, overlap_count, overlap_token_advantage, tail_loss
        )

        return (
            per_token_kl_loss,
            per_token_topk_mass,
            target_topk_mass,
            overlap_count,
            overlap_token_advantage,
            tail_loss,
        )

    @staticmethod
    def backward(
        ctx,
        grad_loss: torch.Tensor,
        grad_source_mass: torch.Tensor,
        grad_target_mass: torch.Tensor,
        grad_overlap_count: torch.Tensor,
        grad_overlap_token_advantage: torch.Tensor,
        grad_tail_loss: torch.Tensor,
    ):
        if not ctx.needs_input_grad[0]:
            return (None,) * 6
        (derivative,) = ctx.saved_tensors
        # Apply arbitrary upstream weights in FP32. Write the result directly
        # in the input dtype, keeping the saved derivative intact for reuse.
        if torch.is_grad_enabled():
            grad_input = (derivative * grad_loss.unsqueeze(-1)).to(ctx.logits_dtype)
        else:
            grad_input = torch.empty_like(derivative, dtype=ctx.logits_dtype)
            torch.mul(derivative, grad_loss.unsqueeze(-1), out=grad_input)
        return grad_input, None, None, None, None, None


def compute_forward_kl_topk(
    student_logits: torch.Tensor | None,
    teacher_topk_log_probs: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    config: DistillationConfig,
    data_format: str,
    *,
    student_topk_log_probs: torch.Tensor | None = None,
    include_tail: bool = False,
    quant_align_size: Optional[int] = None,
    min_local_rows: Optional[int] = None,
    cp_layout: str = "zigzag",
    local_cp_size: Optional[int] = None,
    pad_to_length_bucket: Optional[int] = None,
) -> dict[str, torch.Tensor]:
    """Compute truncated or tail-aware teacher-top-k KL with the Megatron backend.

    Args:
        student_logits: (bsz, seqlen/cp_size, vocab_size/tp_size).
        teacher_topk_log_probs: (bsz, seqlen, topk).
        teacher_topk_ids: (bsz, seqlen, topk).
        config: distillation config, providing ``log_prob_min_clamp`` and ``tail_mass_eps``.
        data_format: Only "thd" is supported.
        include_tail: whether to collapse all non-top-k tokens into one aggregate
            bucket, which turns the truncated objective into the exact forward KL
            between the two coarse-grained ``K + 1``-class distributions.
            Selected by ``loss_mode=forward_kl_topk_tail``.
        quant_align_size: the alignment the model forward padded the student's packed inputs to for the
            low-precision GEMMs (``verl.workers.engine.megatron.models.util.get_thd_quant_align_size``), so that the
            teacher tensors are packed into the same rows as ``student_logits``.
        pad_to_length_bucket: the static bucket alignment applied to the student's total packed length.
        cp_layout, local_cp_size: how the model forward split the student's THD rows across CP ranks (the row
            layout, and the dynamic CP group size when dynamic CP scheduled the micro-batch). With another
            layout or group, the teacher rows can match ``student_logits`` in shape but hold other tokens.

    Returns:
    - distillation_losses: (bsz, seqlen/cp_size)
    - student_mass: (bsz, seqlen/cp_size)
    - teacher_mass: (bsz, seqlen/cp_size)
    - tail_loss: (bsz, seqlen/cp_size), only when ``include_tail=True``
    """
    assert teacher_topk_log_probs.is_nested and teacher_topk_ids.is_nested

    # 1. split across cp groups (bsz, seqlen, topk) => (bsz, seqlen/cp_size, topk)
    if data_format != "thd":
        raise ValueError(f"Only data_format='thd' is supported, got {data_format!r}")
    # packed exactly like the student's inputs in the model forward
    thd_kwargs = dict(
        quant_align_size=quant_align_size,
        min_local_rows=min_local_rows,
        pad_to_length_bucket=pad_to_length_bucket,
        local_cp_size=local_cp_size,
        cp_layout=cp_layout,
    )
    teacher_topk_log_probs_cp_split, *_ = preprocess_thd_engine(teacher_topk_log_probs, pre_process=True, **thd_kwargs)
    teacher_topk_ids_cp_split, *_ = preprocess_thd_engine(teacher_topk_ids, pre_process=True, **thd_kwargs)
    student_values = student_logits if student_logits is not None else student_topk_log_probs
    if student_values is None:
        raise ValueError("Either student_logits or student_topk_log_probs must be provided")
    assert teacher_topk_log_probs_cp_split.shape[:2] == teacher_topk_ids_cp_split.shape[:2] == student_values.shape[:2]

    # 2. compute token-wise KL divergence across tp groups
    distillation_loss_config: DistillationLossConfig = config.distillation_loss
    if student_topk_log_probs is None:
        distillation_losses, student_mass, teacher_mass, overlap_count, overlap_token_advantage, tail_loss = (
            _VocabParallelKLDivergence.apply(
                student_logits,
                teacher_topk_log_probs_cp_split,
                teacher_topk_ids_cp_split,
                distillation_loss_config.log_prob_min_clamp,
                include_tail,
                distillation_loss_config.tail_mass_eps,
            )
        )
    else:
        if student_logits is not None:
            raise ValueError("Provide either student_logits or student_topk_log_probs, not both")
        if student_topk_log_probs.shape != teacher_topk_log_probs_cp_split.shape:
            raise ValueError("student_topk_log_probs must match the aligned teacher top-k shape")
        student_logps = student_topk_log_probs.float()
        teacher_logps = teacher_topk_log_probs_cp_split.float()
        student_mass = student_logps.exp().sum(dim=-1)
        teacher_mass = teacher_logps.exp().sum(dim=-1)
        tail_loss = None
        if include_tail:
            if distillation_loss_config.log_prob_min_clamp is not None:
                raise ValueError(
                    "Tail-aware top-k KL requires log_prob_min_clamp=None because per-entry clamping "
                    "breaks the coarse-grained probability distribution."
                )
            topk_loss = (teacher_logps.exp() * (teacher_logps - student_logps)).sum(dim=-1)
            tail_loss = compute_tail_bucket_kl(
                student_topk_mass=student_mass,
                teacher_topk_mass=teacher_mass,
                tail_mass_eps=distillation_loss_config.tail_mass_eps,
            )
            distillation_losses = topk_loss + tail_loss
        else:
            if distillation_loss_config.log_prob_min_clamp is not None:
                student_logps = student_logps.clamp_min(distillation_loss_config.log_prob_min_clamp)
                teacher_logps = teacher_logps.clamp_min(distillation_loss_config.log_prob_min_clamp)
            distillation_losses = (teacher_logps.exp() * (teacher_logps - student_logps)).sum(dim=-1)
        overlap_count = None
        overlap_token_advantage = None

    outputs = {
        "distillation_losses": distillation_losses,
        "student_mass": student_mass,
        "teacher_mass": teacher_mass,
    }
    if overlap_count is not None:
        outputs["overlap_count"] = overlap_count
        outputs["overlap_token_advantage"] = overlap_token_advantage
    if include_tail:
        outputs["tail_loss"] = tail_loss
    return outputs
