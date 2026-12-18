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
from verl.utils.distributed.device import get_torch_device
from verl.utils.logger.metric import AggregationType, Metric
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import no_padding_2_padding, response_from_nested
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


def get_loss_scale_factor(config, data):
    """Resolve Dr.GRPO's fixed horizon before micro-batch padding can change it."""
    if config.loss_agg_mode != "seq-mean-token-sum-norm" or config.loss_scale_factor is not None:
        return config.loss_scale_factor
    horizon = tu.get_non_tensor_data(data, "rollout_response_length", None)
    if horizon is None or horizon <= 0:
        raise ValueError("Set loss_scale_factor or pass the configured rollout_response_length for Dr.GRPO")
    return horizon


def needs_current_policy(config):
    """Only Cov selection and normalized bypass REINFORCE require another forward."""
    mode = config.policy_loss.get("loss_mode", "vanilla")
    correction = config.policy_loss.get("rollout_correction", None) or {}
    return mode in ("clip_cov", "kl_cov") or (
        mode == "bypass_mode"
        and correction.get("loss_type", "ppo_clip") == "reinforce"
        and correction.get("rollout_is") is not None
        and correction.get("rollout_is_threshold", 2.0) is not None
        and correction.get("rollout_is_batch_normalize", False)
    )


def _sum(stats, dp_group, dp_size):
    if dp_size > 1:
        torch.distributed.all_reduce(stats, group=dp_group)
    return stats


def _flatten(tensor):
    return tensor.values() if tensor.is_nested else tensor.reshape(-1)


def _token_ids(data, device):
    mask = data["response_mask"]
    sample_ids = data.get("loss_sample_id")
    if sample_ids is None:
        raise ValueError("Cov needs loss_sample_id assigned before DP dispatch")
    sample_ids = sample_ids.to(device=device, dtype=torch.int64)
    if ((sample_ids < 0) | (sample_ids >= 2**31)).any():
        raise ValueError("loss_sample_id must be in [0, 2**31)")
    if mask.is_nested:
        lengths = mask.offsets().diff().to(device)
        offsets = mask.offsets().to(device)
    else:
        lengths = torch.full((len(mask),), mask.shape[-1], device=device, dtype=torch.int64)
        offsets = torch.nn.functional.pad(lengths.cumsum(0), (1, 0))
    positions = torch.arange(int(offsets[-1]), device=device) - torch.repeat_interleave(offsets[:-1], lengths)
    if (positions >= 2**32).any():
        raise ValueError("Response positions must fit in 32 bits")
    return torch.repeat_interleave(sample_ids, lengths) * 2**32 + positions


def _order(ids, scores, descending):
    # Stable score ordering with token identity as the secondary key, including ties.
    by_id = torch.argsort(ids, stable=True)
    return by_id[torch.argsort(scores[by_id], descending=descending, stable=True)]


def _gather_candidates(ids, scores, dp_group, dp_size):
    """Gather at most the global quota per rank, rather than every response token."""
    if dp_size == 1:
        return ids, scores
    size = torch.tensor([ids.numel()], device=ids.device, dtype=torch.int64)
    sizes = [torch.empty_like(size) for _ in range(dp_size)]
    torch.distributed.all_gather(sizes, size, group=dp_group)
    lengths = [int(item.item()) for item in sizes]
    width = max(lengths)
    if width == 0:
        return ids, scores
    padded_ids = torch.nn.functional.pad(ids, (0, width - len(ids)))
    padded_scores = torch.nn.functional.pad(scores, (0, width - len(scores)))
    all_ids = [torch.empty_like(padded_ids) for _ in sizes]
    all_scores = [torch.empty_like(padded_scores) for _ in sizes]
    torch.distributed.all_gather(all_ids, padded_ids, group=dp_group)
    torch.distributed.all_gather(all_scores, padded_scores, group=dp_group)
    return (
        torch.cat([item[:length] for item, length in zip(all_ids, lengths, strict=True)]),
        torch.cat([item[:length] for item, length in zip(all_scores, lengths, strict=True)]),
    )


@torch.no_grad()
def prepare_cov_loss_window(data: TensorDict, log_prob, *, config, dp_group=None, dp_size=1):
    """Select Cov tokens once using global means, quota and immutable token identities."""
    device = log_prob.device
    mask = _flatten(data["response_mask"]).to(device).bool()
    logp = _flatten(log_prob).double()
    old = _flatten(data["old_log_probs"]).to(device).double()
    adv = _flatten(data["advantages"]).to(device).double()
    ids = _token_ids(data, device)
    stats = _sum(torch.stack([adv[mask].sum(), logp[mask].sum(), mask.sum().double()]), dp_group, dp_size)
    count = int(stats[2].item())
    cov = (adv - stats[0] / stats[2].clamp_min(1)) * (logp - stats[1] / stats[2].clamp_min(1))
    mode = config.policy_loss.get("loss_mode")
    ratio = config.policy_loss.get(f"{mode}_ratio", None)
    ratio = 0.0002 if ratio is None else ratio
    if not 0 < ratio <= 1:
        raise ValueError("Cov selection ratio must be in (0, 1]")
    quota = min(count, max(1, int(ratio * count))) if count else 0
    if mode == "clip_cov":
        lb = config.policy_loss.get("clip_cov_lb", None)
        ub = config.policy_loss.get("clip_cov_ub", None)
        lower = config.clip_ratio_low if config.clip_ratio_low is not None else config.clip_ratio
        upper = config.clip_ratio_high if config.clip_ratio_high is not None else config.clip_ratio
        policy_ratio = (logp - old).exp()
        clipped = -adv * policy_ratio.clamp(1 - lower, 1 + upper) > -adv * policy_ratio
        candidates = mask & ~clipped & (cov > (1.0 if lb is None else lb)) & (cov < (5.0 if ub is None else ub))
        # A stateless permutation key: independent of row order, packing and RNG consumption.
        seed = int(tu.get_non_tensor_data(data, "loss_selection_seed", 0))
        sample, position = ids // 2**32, ids % 2**32
        key = (sample * 104729 + position * 130363 + seed % 2147483647) % 2147483647
        key = ((key ^ (key >> 16)) * 73244475) % 2147483647
        key = ((key ^ (key >> 16)) * 73244475) % 2147483647
        scores = (key ^ (key >> 16)).double()
        descending = False
    elif mode == "kl_cov":
        candidates, scores, descending = mask, cov, True
    else:
        raise ValueError(f"Unsupported Cov mode: {mode}")
    candidate_ids, candidate_scores = ids[candidates], scores[candidates]
    local = _order(candidate_ids, candidate_scores, descending)[:quota]
    selected_ids, selected_scores = _gather_candidates(candidate_ids[local], candidate_scores[local], dp_group, dp_size)
    selected_ids = selected_ids[_order(selected_ids, selected_scores, descending)[:quota]]
    selected = torch.isin(ids, selected_ids) & mask
    original_mask = data["response_mask"]
    selected = selected.to(original_mask.device)
    data["cov_selected_mask"] = (
        torch.nested.nested_tensor_from_jagged(selected, original_mask.offsets())
        if original_mask.is_nested
        else selected.reshape_as(original_mask)
    )
    return {}


@torch.no_grad()
def prepare_is_loss_window(data: TensorDict, log_prob, *, config, dp_group=None, dp_size=1):
    """Normalize truncated current-policy IS weights over the original window, before RS."""
    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_weights

    correction = config.policy_loss["rollout_correction"]
    level = correction["rollout_is"]
    stats = torch.zeros(2, device=log_prob.device, dtype=torch.float64)
    for logp, old, mask in zip(
        log_prob.unbind(), data["old_log_probs"].unbind(), data["response_mask"].unbind(), strict=True
    ):
        mask = mask.to(logp.device)
        weights, _ = compute_rollout_correction_weights(
            (logp - old.to(logp.device)).unsqueeze(0),
            mask.unsqueeze(0),
            rollout_is=level,
            rollout_is_threshold=correction.get("rollout_is_threshold", 2.0),
            compute_metrics=False,
        )
        if level == "token":
            stats[0] += weights.double().sum()
            stats[1] += mask.sum()
        else:
            stats[0] += weights.double().sum() / mask.sum().clamp_min(1)
            stats[1] += mask.any()
    stats = _sum(stats, dp_group, dp_size)
    mean = stats[0] / stats[1].clamp_min(1)
    return {"rollout_is_norm_factor": mean.item() if mean > 1e-8 else 1.0}


def get_policy_loss_prepare_fn(config: ActorConfig):
    """Bind policy-owned statistics or a mini-batch hook to the actor configuration."""
    if needs_current_policy(config):
        mode = config.policy_loss.get("loss_mode")
        prepare = prepare_cov_loss_window if mode in ("clip_cov", "kl_cov") else prepare_is_loss_window
        return partial(prepare, config=config)
    spec = get_policy_loss_spec(config.policy_loss.get("loss_mode", "vanilla"))
    return partial(spec.prepare_mini_batch, config=config) if spec.prepare_mini_batch is not None else None


class _CurrentPolicyPrepareFn(partial):
    """Mark a worker preparation hook that needs the engine and logits processor."""

    needs_current_policy = True


def prepare_policy_loss_window(data: TensorDict, *, config, engine, loss_function=None, dp_group=None, dp_size=1):
    """Run a no-grad engine forward with the training budget, before the optimizer step."""
    if getattr(engine.engine_config, "dynamic_context_parallel", False):
        raise ValueError("Current-policy window statistics are not supported with dynamic CP")
    if getattr(engine, "enable_routing_replay", False) or getattr(
        getattr(engine.model_config, "mtp", None), "enable", False
    ):
        raise ValueError("Current-policy window statistics require routing replay and MTP disabled")
    inference_data = data.clone(recurse=False)
    tu.assign_non_tensor(
        inference_data,
        calculate_entropy=False,
        calculate_sum_pi_squared=False,
        distillation_use_topk=False,
        distillation_only=False,
    )

    def statistics_forward(**kwargs):
        # The logits processor still runs for score centering; skip the final policy loss.
        if kwargs.get("student_logits") is not None or kwargs.get("student_topk_log_probs") is not None:
            if loss_function is None:
                raise ValueError("Score centering requires the actor logits processor in the statistics forward")
            return loss_function(**kwargs)
        logp = kwargs["model_output"]["log_probs"]
        values = logp.values() if logp.is_nested else logp
        return values.sum() * 0, {}

    device = get_torch_device()
    devices = [device.current_device()] if device.is_available() else []
    with torch.no_grad(), torch.random.fork_rng(devices=devices, device_type=device.__name__.split(".")[-1]):
        output = engine.infer_batch(inference_data, loss_function=statistics_forward)
    if not output:
        # Non-output pipeline stages have separate DP groups and no policy statistics.
        return {}
    model_output = output["model_output"]
    logp = model_output["log_probs"]
    if "sc_log_support_mass" in model_output:
        logp = torch.nested.nested_tensor_from_jagged(
            logp.values() - model_output["sc_log_support_mass"].values(), logp.offsets()
        )
    response_logp = response_from_nested(logp, data["response_mask"])
    prepare = get_policy_loss_prepare_fn(config)
    return prepare(data, response_logp, dp_group=dp_group, dp_size=dp_size)


def get_ppo_batch_prepare_fn(config: ActorConfig):
    """Bind the optional policy loss hook to the same actor config used by ppo_loss."""
    if needs_current_policy(config):
        return _CurrentPolicyPrepareFn(prepare_policy_loss_window, config=config)
    return get_policy_loss_prepare_fn(config)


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

    # global batch info for loss aggregation
    config.global_batch_info["dp_size"] = data["dp_size"]
    config.global_batch_info["batch_num_tokens"] = data["batch_num_tokens"]
    config.global_batch_info["global_batch_size"] = data["global_batch_size"]
    config.global_batch_info["loss_scale_factor"] = get_loss_scale_factor(config, data)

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
    policy_loss_kwargs.update(tu.get_non_tensor_data(data, "loss_batch_info", {}))
    if loss_mode == "bypass_mode":
        policy_loss_kwargs["dp_group"] = dp_group

    # select fields and convert to padded tensor
    fields = ["response_mask", "old_log_probs", "advantages"]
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
    dp_size = data["dp_size"]
    batch_num_tokens = data["batch_num_tokens"]
    global_batch_size = data["global_batch_size"]
    loss_scale_factor = get_loss_scale_factor(config, data)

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
        loss_scale_factor=loss_scale_factor,
    )

    metrics = {
        "critic/vf_loss": Metric(value=vf_loss, aggregation=metric_aggregation),
        "critic/vf_clipfrac": vf_clipfrac.detach().item(),
        "critic/vpred_mean": masked_mean(vpreds, response_mask).detach().item(),
    }

    return vf_loss, metrics
