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


from functools import partial

import torch
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import (
    agg_loss,
    compute_policy_loss_bypass_with_mask,
    compute_value_loss,
    get_policy_loss_fn,
    get_policy_loss_spec,
    kl_penalty,
    policy_support_mask,
)
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.logger.metric import AggregationType, Metric
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import no_padding_2_padding
from verl.utils.tensor.torch_functional import masked_mean, masked_sum
from verl.workers.config import ActorConfig, CriticConfig


def sft_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    dp_size = data["dp_size"]
    batch_num_tokens = data["batch_num_tokens"]

    log_prob = model_output["log_probs"]

    if pad_mode == DatasetPadMode.NO_PADDING:
        # log_prob and loss mask are nested tensors of shape [bsz, j1]
        # for each sample, loss mask shape is [1, prompt_length + response_length]
        loss_mask = data["loss_mask"]

        log_prob_flatten = log_prob.values()
        loss_mask_flatten = loss_mask.values()

        # left-shift the loss mask by one token to align with log_prob
        loss_mask_flatten = torch.roll(loss_mask_flatten, shifts=-1, dims=0)

        # NOTE: loss is averaged over all tokens in the batch across all data parallel groups,
        # For FSDP backend, the loss is directly used for backward; while for Megatron backend,
        # the loss should be scaled by `num_microbatches` for pp schedule.
        loss = -masked_sum(log_prob_flatten, loss_mask_flatten) / batch_num_tokens * dp_size
    else:
        response_mask = data["response_mask"].to(bool)
        loss = -masked_sum(log_prob, response_mask) / batch_num_tokens * dp_size

    return loss, {}


def get_ppo_batch_prepare_fn(config: ActorConfig):
    """Bind the optional policy loss hook to the same actor config used by ppo_loss."""
    spec = get_policy_loss_spec(config.policy_loss.get("loss_mode", "vanilla"))
    return partial(spec.prepare_mini_batch, config=config) if spec.prepare_mini_batch is not None else None


def ppo_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    """Computes ppo loss from model output (log_prob, entropy, values, etc. ) and old_log_probs from data."""
    full_log_probs = model_output["log_probs"]
    if "sc_log_support_mass" in model_output:
        # Match the sampler's support for policy gradients and rollout comparisons, but keep
        # full-vocabulary normalization for reference KL. Subtract flat values since offsets may differ.
        policy_log_probs = full_log_probs.values() - model_output["sc_log_support_mass"].values()
        log_prob = no_padding_2_padding(policy_log_probs, data)
        kl_log_prob = no_padding_2_padding(full_log_probs, data) if config.use_kl_loss else None
    else:
        log_prob = kl_log_prob = no_padding_2_padding(full_log_probs, data)

    entropy = model_output.get("entropy", None)
    if entropy is not None:
        entropy = no_padding_2_padding(entropy, data)
    sc_outputs = {
        key: no_padding_2_padding(model_output[key], data)
        for key in (
            "sc_correction",
            "sc_sampler_head_mass",
            "sc_train_head_mass",
            "sc_support_aligned",
            "sc_sampler_tail_mass",
            "sc_support_unknown",
        )
        if key in model_output
    }

    # global batch info for loss aggregation
    config.global_batch_info["dp_size"] = data["dp_size"]
    config.global_batch_info["batch_num_tokens"] = data["batch_num_tokens"]
    config.global_batch_info["global_batch_size"] = data["global_batch_size"]
    config.global_batch_info["loss_scale_factor"] = config.loss_scale_factor

    # assumes that if any of the global batch info is set, the policy_loss_fn will
    # normalize using dp_size/global_bsz/global_token; in this case, metric aggregation should be SUM
    # to reflect the mean loss over the global batch
    if (
        data["dp_size"] > 1
        or data["batch_num_tokens"] is not None
        or data["global_batch_size"] is not None
        or config.loss_scale_factor is not None
    ):
        metric_aggregation = AggregationType.SUM
    else:
        metric_aggregation = AggregationType.MEAN

    loss_mode = config.policy_loss.get("loss_mode", "vanilla")
    policy_loss_fn = get_policy_loss_fn(loss_mode)
    spec = get_policy_loss_spec(loss_mode)
    policy_loss_kwargs = {"sc_correction": sc_outputs["sc_correction"]} if sc_outputs else {}
    if spec.prepare_mini_batch is not None:
        policy_loss_kwargs.update(tu.get_non_tensor_data(data, "loss_batch_info", {}))

    # select fields and convert to padded tensor
    fields = ["response_mask", "old_log_probs", "advantages"]
    rc = config.policy_loss.get("rollout_correction") or {}
    recompute = rc.get("support_mode") == "recompute"
    if recompute:
        mass = no_padding_2_padding(model_output["log_support_mass"], data)
        membership = no_padding_2_padding(model_output["in_support"], data).bool()
        conditional = no_padding_2_padding(model_output["truncated_log_probs"], data)
        fields.extend(k for k in ("old_truncated_log_probs", "old_in_support", "rollout_response_mask") if k in data)
    if "rollout_is_weights" in data:
        fields.append("rollout_is_weights")
    fields.extend(key for key in spec.extra_tensor_fields if key in data)
    if "ref_log_prob" in data:
        fields.append("ref_log_prob")
    data = data.select(*fields).to_padded_tensor()

    response_mask = data["response_mask"].to(bool)
    # compute policy loss
    old_log_prob = data["old_log_probs"]
    advantages = data["advantages"]
    rollout_is_weights = data.get("rollout_is_weights", None)
    for key in spec.extra_tensor_fields:
        policy_loss_kwargs[key] = data.get(key, None)

    loss_agg_mode = config.loss_agg_mode

    metrics = {}
    pg_log_prob = log_prob
    bypass = loss_mode == "bypass_mode"
    if recompute:
        sampled = data.get("rollout_response_mask", response_mask).bool()
        sequences = sampled.any(-1)
        # A finite conditional score already accounts for include_sampled. It
        # can never restore an invalid vocabulary slot or a nonfinite logit.
        valid = conditional.isfinite()
        pg_log_prob = conditional.masked_fill(~valid, 0)
        if not bypass:
            old_conditional = data["old_truncated_log_probs"]
            old_valid = old_conditional.isfinite()
            old_log_prob = old_conditional.masked_fill(~old_valid, 0)
            response_mask = response_mask & policy_support_mask(valid & old_valid, sampled, rc)

        with torch.no_grad():
            missed = sampled & ~membership
            old_in = data.get("old_in_support", torch.ones_like(membership))
            # Sum numerators and denominators independently across uneven microbatches and DP ranks.
            metrics.update(
                Metric.from_dict(
                    {
                        "trunc_pg/_tokens": sampled.sum(),
                        "trunc_pg/_sequences": sequences.sum(),
                        "trunc_pg/_out_of_support_token_frac": missed.sum(),
                        "trunc_pg/_out_of_support_seq_frac": missed.any(-1).sum(),
                        "trunc_pg/_full_tail_mass": masked_sum(-mass.expm1(), sampled),
                        "trunc_pg/_support_change_rate": ((old_in != membership) & sampled).sum(),
                    },
                    aggregation=AggregationType.SUM,
                )
            )

    loss_kwargs = dict(
        old_log_prob=old_log_prob,
        log_prob=pg_log_prob,
        advantages=advantages,
        response_mask=response_mask,
        loss_agg_mode=loss_agg_mode,
        config=config,
    )
    if recompute and bypass:
        pg_loss, pg_metrics, response_mask = compute_policy_loss_bypass_with_mask(**loss_kwargs, in_support=valid)
        accepted_seq = (~sampled | response_mask.bool()).all(-1) & sequences
        metrics["trunc_pg/_rs_acceptance"] = Metric(AggregationType.SUM, accepted_seq.sum())
    else:
        pg_loss, pg_metrics = policy_loss_fn(**loss_kwargs, rollout_is_weights=rollout_is_weights, **policy_loss_kwargs)

    # Plain policy metrics are local means. A loss can provide its own aggregation via Metric.
    metrics.update(Metric.from_dict(pg_metrics, aggregation=AggregationType.MEAN))
    metrics["actor/pg_loss"] = Metric(value=pg_loss, aggregation=metric_aggregation)
    # Response tokens whose update-forward log-prob is not bitwise equal to old_log_probs. The count is
    # summed across microbatches; it is scaled by dp_size so the worker's DP mean yields the global count.
    old_logprobs_mismatch = ((pg_log_prob.float() != old_log_prob.float()) & response_mask).sum()
    metrics["actor/old_logprobs_mismatch_count"] = Metric(
        value=old_logprobs_mismatch * config.global_batch_info["dp_size"], aggregation=AggregationType.SUM
    )
    if sc_outputs:
        for key in (
            "sc_sampler_head_mass",
            "sc_train_head_mass",
            "sc_support_aligned",
            "sc_sampler_tail_mass",
            "sc_support_unknown",
        ):
            if key not in sc_outputs:
                continue
            if key in ("sc_support_aligned", "sc_sampler_tail_mass", "sc_support_unknown"):
                # Sum globally normalized token contributions across microbatches; the
                # worker's DP mean then yields a token-weighted fraction, even for uneven rows.
                global_tokens = config.global_batch_info["batch_num_tokens"]
                value = agg_loss(
                    sc_outputs[key],
                    response_mask,
                    "token-mean",
                    dp_size=config.global_batch_info["dp_size"],
                    batch_num_tokens=global_tokens,
                )
                aggregation = AggregationType.SUM if global_tokens is not None else AggregationType.MEAN
            else:
                value = masked_mean(sc_outputs[key], response_mask)
                aggregation = AggregationType.MEAN
            metrics[f"actor/{key}"] = Metric(value=value, aggregation=aggregation)
    policy_loss = pg_loss

    # add entropy loss
    if entropy is not None:
        entropy_loss = agg_loss(
            loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode, **config.global_batch_info
        )
        entropy_coeff = config.entropy_coeff
        policy_loss -= entropy_coeff * entropy_loss
        metrics["actor/entropy_loss"] = Metric(value=entropy_loss, aggregation=metric_aggregation)

    # add kl loss
    if config.use_kl_loss:
        ref_log_prob = data["ref_log_prob"]
        if recompute:
            # Avoid infinities inside nonlinear KL penalties on vetoed actions.
            kl_log_prob = kl_log_prob.masked_fill(~response_mask, 0)
            ref_log_prob = ref_log_prob.masked_fill(~response_mask, 0)
        # compute kl loss
        kld = kl_penalty(logprob=kl_log_prob, ref_logprob=ref_log_prob, kl_penalty=config.kl_loss_type)
        kl_loss = agg_loss(
            loss_mat=kld, loss_mask=response_mask, loss_agg_mode=config.loss_agg_mode, **config.global_batch_info
        )

        policy_loss += kl_loss * config.kl_loss_coef
        metrics["kl_loss"] = Metric(value=kl_loss, aggregation=metric_aggregation)
        metrics["kl_coef"] = config.kl_loss_coef

    return policy_loss, metrics


def value_loss(config: CriticConfig, model_output, data: TensorDict, dp_group=None):
    """value loss

    Args:
        config: CriticConfig
        model_output: model output from the model
        data: the input to the model
        dp_group: data paralle group

    Returns:
        value loss
    """
    vpreds = no_padding_2_padding(model_output["values"], data)  # (bsz, response_length)

    # Normalize the value loss over the global mini-batch (dp_size / batch_num_tokens /
    # global_batch_size) instead of the local micro-batch, so the accumulated critic gradient is
    # invariant to how the mini-batch is split into micro-batches (as the actor's ppo_loss does).
    dp_size = data["dp_size"]
    batch_num_tokens = data["batch_num_tokens"]
    global_batch_size = data["global_batch_size"]

    # When the loss is normalized over the global batch, each micro-batch contributes a partial sum,
    # so the loss metric must be aggregated with SUM to reflect the global-batch mean.
    if (
        dp_size > 1
        or batch_num_tokens is not None
        or global_batch_size is not None
        or config.loss_scale_factor is not None
    ):
        metric_aggregation = AggregationType.SUM
    else:
        metric_aggregation = AggregationType.MEAN

    # select fields and convert to padded tensor
    data = data.select("values", "returns", "response_mask").to_padded_tensor()
    values = data["values"]
    returns = data["returns"]
    response_mask = data["response_mask"].to(bool)

    vf_loss, vf_clipfrac = compute_value_loss(
        vpreds=vpreds,
        values=values,
        returns=returns,
        response_mask=response_mask,
        cliprange_value=config.cliprange_value,
        loss_agg_mode=config.loss_agg_mode,
        dp_size=dp_size,
        batch_num_tokens=batch_num_tokens,
        global_batch_size=global_batch_size,
        loss_scale_factor=config.loss_scale_factor,
    )

    metrics = {
        "critic/vf_loss": Metric(value=vf_loss, aggregation=metric_aggregation),
        "critic/vf_clipfrac": vf_clipfrac.detach().item(),
        "critic/vpred_mean": masked_mean(vpreds, response_mask).detach().item(),
    }

    return vf_loss, metrics
