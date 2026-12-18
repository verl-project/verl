# Copyright 2026 Individual Contributor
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

"""Detached policy statistics shared by one optimizer update, before micro-batching."""

import torch
from tensordict import TensorDict

from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_weights
from verl.utils.distributed.device import get_torch_device
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import response_from_nested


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
        return _flatten(logp).sum() * 0, {}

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
    if config.policy_loss.get("loss_mode") in ("clip_cov", "kl_cov"):
        return prepare_cov_loss_window(data, response_logp, config=config, dp_group=dp_group, dp_size=dp_size)
    return prepare_is_loss_window(data, response_logp, config=config, dp_group=dp_group, dp_size=dp_size)
