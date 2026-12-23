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
    compute_value_loss,
    get_policy_loss_fn,
    get_policy_loss_spec,
    kl_penalty,
)
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.logger.metric import AggregationType, Metric
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import no_padding_2_padding
from verl.utils.tensor.torch_functional import masked_mean, masked_sum
from verl.workers.config import ActorConfig, CriticConfig


def _scalar_metadata(data: TensorDict, key: str, default=None):
    """Read scalar/non-tensor metadata without assuming one transport backend."""
    value = tu.get_non_tensor_data(data=data, key=key, default=default)
    if value is default and key in data:
        value = data[key]
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass
    return value


def _count_valid_segments(
    segment_ids: torch.Tensor,
    response_mask: torch.Tensor,
    segment_feedback_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Count observed rollout-owned macro actions, ignoring padding/missing labels."""
    counts = []
    for row, (ids, mask) in enumerate(zip(segment_ids, response_mask, strict=True)):
        active = ids[mask & (ids >= 0)]
        if segment_feedback_mask is not None and active.numel():
            feedback = segment_feedback_mask[row].to(torch.bool)
            # Ragged TransferQueue microbatches may carry a feedback mask
            # narrower than the token-aligned segment ids.  Missing entries
            # are unqueried and must be excluded without indexing past the
            # transported mask.
            in_range = active < feedback.shape[0]
            labels = torch.zeros_like(in_range)
            if torch.any(in_range):
                labels[in_range] = feedback[active[in_range]]
            active = active[labels]
        counts.append(torch.as_tensor(torch.unique(active).numel(), device=segment_ids.device))
    return torch.stack(counts).sum() if counts else segment_ids.new_zeros(())


def sft_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    dp_size = _scalar_metadata(data, "dp_size", 1)
    batch_num_tokens = _scalar_metadata(data, "batch_num_tokens", None)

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
    log_prob = no_padding_2_padding(model_output["log_probs"], data)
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

    # Read transport metadata before selecting/padding the tensor fields below.
    # ``TensorDict.select`` intentionally drops non-selected metadata; using
    # ``data["dp_size"]`` after that conversion therefore fails for the FSDP
    # actor path (where dp_size is attached as non-tensor metadata).
    dp_size = _scalar_metadata(data, "dp_size", 1)
    batch_num_tokens = _scalar_metadata(data, "batch_num_tokens", None)
    global_batch_size = _scalar_metadata(data, "global_batch_size", None)

    # global batch info for loss aggregation
    config.global_batch_info["dp_size"] = dp_size
    config.global_batch_info["batch_num_tokens"] = batch_num_tokens
    config.global_batch_info["global_batch_size"] = global_batch_size
    config.global_batch_info["loss_scale_factor"] = config.loss_scale_factor

    # assumes that if any of the global batch info is set, the policy_loss_fn will
    # normalize using dp_size/global_bsz/global_token; in this case, metric aggregation should be SUM
    # to reflect the mean loss over the global batch
    if (
        dp_size > 1
        or batch_num_tokens is not None
        or global_batch_size is not None
        or config.loss_scale_factor is not None
    ):
        metric_aggregation = AggregationType.SUM
    else:
        metric_aggregation = AggregationType.MEAN

    loss_mode = config.policy_loss.get("loss_mode", "vanilla")
    spec = get_policy_loss_spec(loss_mode)
    policy_loss_kwargs = {"sc_correction": sc_outputs["sc_correction"]} if sc_outputs else {}
    if spec.prepare_mini_batch is not None:
        policy_loss_kwargs.update(tu.get_non_tensor_data(data, "loss_batch_info", {}))

    # select fields and convert to padded tensor
    fields = ["response_mask", "old_log_probs", "advantages"]
    use_polyseg_loss = loss_mode == "polyseg"
    if use_polyseg_loss and "segment_ids" in data:
        fields.append("segment_ids")
    if use_polyseg_loss and "segment_feedback_mask" in data:
        fields.append("segment_feedback_mask")
    if "rollout_is_weights" in data:
        fields.append("rollout_is_weights")
    fields.extend(key for key in spec.extra_tensor_fields if key in data)
    if "ref_log_prob" in data:
        fields.append("ref_log_prob")
    # Capture rollout boundary ids before padding.  They are a required actor
    # input for PolySeg; ``compute_segment_policy_loss`` has a historical
    # smoke-test fallback, but production PPO must never use it.
    global_macro_batch_size = None
    if use_polyseg_loss:
        if "segment_ids" not in data:
            raise ValueError(
                "PolySeg actor PPO requires rollout-owned segment_ids; "
                "event boundaries must not be inferred from response masks"
            )
        global_macro_batch_size = _scalar_metadata(data, "global_macro_batch_size", None)
        if global_macro_batch_size is None:
            global_macro_batch_size = _scalar_metadata(data, "batch_num_segments", None)

    data = data.select(*fields).to_padded_tensor()

    response_mask = data["response_mask"].to(bool)
    # compute policy loss
    old_log_prob = data["old_log_probs"]
    advantages = data["advantages"]
    rollout_is_weights = data.get("rollout_is_weights", None)
    for key in spec.extra_tensor_fields:
        policy_loss_kwargs[key] = data.get(key, None)

    loss_agg_mode = config.loss_agg_mode

    if use_polyseg_loss:
        from verl.trainer.ppo.polyseg import compute_segment_policy_loss

        pg_loss, pg_metrics = compute_segment_policy_loss(
            old_log_prob=old_log_prob,
            log_prob=log_prob,
            token_advantages=advantages,
            response_mask=response_mask,
            segment_ids_tensor=data["segment_ids"],
            segment_feedback_mask=data.get("segment_feedback_mask"),
            num_segments=int(config.get("polyseg_num_segments", 4)),
            clip_ratio=config.clip_ratio,
            rollout_is_weights=rollout_is_weights,
        )
        # ``compute_segment_policy_loss`` returns a local mean over valid macro
        # actions.  Rescale it to the global macro denominator so uneven
        # segment counts across micro-batches/ranks cannot change the gradient.
        local_macro_count = _count_valid_segments(
            data["segment_ids"], response_mask, data.get("segment_feedback_mask")
        ).to(pg_loss.dtype)
        if global_macro_batch_size is None:
            if dp_size > 1:
                raise ValueError(
                    "global_macro_batch_size is required for PolySeg actor PPO when dp_size > 1"
                )
            global_macro_batch_size = local_macro_count
        global_macro_batch_size = torch.as_tensor(
            global_macro_batch_size, dtype=pg_loss.dtype, device=pg_loss.device
        ).clamp_min(1)
        pg_loss = pg_loss * local_macro_count / global_macro_batch_size * dp_size
        pg_metrics = {key.replace("segment/", "actor/"): value.detach().item() for key, value in pg_metrics.items()}
    else:
        policy_loss_fn = get_policy_loss_fn(loss_mode)
        pg_loss, pg_metrics = policy_loss_fn(
            old_log_prob=old_log_prob,
            log_prob=log_prob,
            advantages=advantages,
            response_mask=response_mask,
            loss_agg_mode=loss_agg_mode,
            config=config,
            rollout_is_weights=rollout_is_weights,
            **policy_loss_kwargs,
        )

    # Plain policy metrics are local means. A loss can provide its own aggregation via Metric.
    metrics = Metric.from_dict(pg_metrics, aggregation=AggregationType.MEAN)
    metrics["actor/pg_loss"] = Metric(value=pg_loss, aggregation=metric_aggregation)
    # Response tokens whose update-forward log-prob is not bitwise equal to old_log_probs. The count is
    # summed across microbatches; it is scaled by dp_size so the worker's DP mean yields the global count.
    old_logprobs_mismatch = ((log_prob.float() != old_log_prob.float()) & response_mask).sum()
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
        # compute kl loss
        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=config.kl_loss_type)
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
    dp_size = _scalar_metadata(data, "dp_size", 1)
    batch_num_tokens = _scalar_metadata(data, "batch_num_tokens", None)
    global_batch_size = _scalar_metadata(data, "global_batch_size", None)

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
