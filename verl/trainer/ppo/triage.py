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
"""TRIAGE: direction-aware training-inference mismatch stabilization (https://arxiv.org/abs/2610.07043).

Both terms use the learner-sampler gap ``delta = log_prob - rollout_log_prob`` over non-overlapping
segments that start at each response's first valid token.

- Gate: in segments with negative mean advantage, tokens with a negative gap are down-weighted
  according to the segment's mean gap and its number of deep-tail tokens. The weights are detached.
- Repair: a one-sided pseudo-Huber penalty on the mean gap of positive-advantage segments, averaged
  over all valid repair segments of the optimizer update.
"""

import torch
from tensordict import TensorDict

from verl.utils.distributed.device import get_device_id
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.config.actor import ActorConfig, TriageConfig


def get_triage_config(config: ActorConfig) -> TriageConfig:
    """Use the dataclass defaults when a custom policy loss config omits the TRIAGE block."""
    return omega_conf_to_dataclass(config.policy_loss.get("triage"), TriageConfig)


def prepare_triage_mini_batch(
    data: TensorDict, config: ActorConfig, dp_group: torch.distributed.ProcessGroup | None, dp_size: int
) -> dict[str, int]:
    """Count valid Repair segments across the update before splitting it into micro-batches."""
    triage = get_triage_config(config)
    if triage.repair_coef == 0:
        return {}
    response_mask = data.select("response_mask").to_padded_tensor()["response_mask"]
    count = count_segments(response_mask, triage.repair_segment_size)
    if dp_size > 1:
        count = count.to(get_device_id())
        torch.distributed.all_reduce(count, group=dp_group)
    return {"num_repair_segments": count.item()}


def _segment_ids(active: torch.Tensor, segment_size: int) -> tuple[torch.Tensor, int]:
    """Count positions from the first valid token, preserving gaps inside the response mask."""
    width = active.shape[-1]
    if width == 0:
        return torch.empty_like(active, dtype=torch.int64), 0
    num_segments = (width + segment_size - 1) // segment_size
    first_valid = active.to(torch.int64).argmax(dim=-1, keepdim=True)
    positions = torch.arange(width, device=active.device).unsqueeze(0)
    ids = (positions - first_valid).clamp_min(0) // segment_size
    return ids, num_segments


def _segment_sums(values: torch.Tensor, ids: torch.Tensor, num_segments: int) -> torch.Tensor:
    out = values.new_zeros(values.shape[0], num_segments)
    return out.scatter_add_(1, ids, values)


def count_segments(response_mask: torch.Tensor, segment_size: int) -> torch.Tensor:
    """Number of segments holding at least one valid token, summed over the batch."""
    active = response_mask > 0
    ids, size = _segment_ids(active, segment_size)
    return (_segment_sums(active.float(), ids, size) > 0).sum()


def _segment_stats(delta: torch.Tensor, advantages: torch.Tensor, active: torch.Tensor, segment_size: int):
    """Compute the mean gap and total advantage for each segment."""
    ids, size = _segment_ids(active, segment_size)
    # Ignore non-finite padding and accumulate in at least fp32, including for the Repair gradient.
    dtype = torch.float64 if delta.dtype == torch.float64 else torch.float32
    gap = torch.where(active, delta.to(dtype), 0.0)
    advantage = torch.where(active, advantages.detach().to(dtype), 0.0)
    counts = _segment_sums(active.to(dtype), ids, size)
    mean_gap = _segment_sums(gap, ids, size) / counts.clamp_min(1)
    return ids, mean_gap, _segment_sums(advantage, ids, size)


@torch.no_grad()
def compute_gate_weights(
    delta: torch.Tensor, advantages: torch.Tensor, response_mask: torch.Tensor, config: TriageConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-response normalized weights and the tokens down-weighted before normalization."""
    active = response_mask > 0
    ids, mean_gap, advantage_sum = _segment_stats(delta, advantages, active, config.gate_segment_size)
    tail = active & (delta < config.gate_tail_gap_threshold)
    tail_count = _segment_sums(tail.float(), ids, mean_gap.shape[1])

    mean_weight = torch.where(mean_gap < config.gate_mean_gap_threshold, config.gate_mean_gap_weight, 1.0)
    mean_weight = torch.where(mean_gap < config.gate_severe_gap_threshold, config.gate_severe_weight, mean_weight)
    tail_fraction = (tail_count / config.gate_tail_count).clamp(max=1.0)
    # Keep the severe weight representable even when 1 - weight rounds to 1 in fp32.
    tail_weight = (1.0 - tail_fraction) + config.gate_severe_weight * tail_fraction
    segment_weight = torch.where(advantage_sum < 0, torch.minimum(mean_weight, tail_weight), 1.0)
    raw = torch.where(active & (delta < 0), segment_weight.gather(1, ids), 1.0)

    # Preserve each response's total weight before applying any rollout correction.
    mass = (raw * active).sum(dim=1, keepdim=True)
    scale = active.sum(dim=1, keepdim=True) / mass.clamp_min(config.gate_severe_weight)
    return torch.where(active, raw * scale, 1.0), raw < 1


def compute_repair_penalty(
    delta: torch.Tensor, advantages: torch.Tensor, response_mask: torch.Tensor, config: TriageConfig
) -> torch.Tensor:
    """Sum the one-sided pseudo-Huber penalties on positive-advantage segments."""
    _, mean_gap, advantage_sum = _segment_stats(delta, advantages, response_mask > 0, config.repair_segment_size)
    beta = config.repair_huber_beta
    violation = torch.relu(config.repair_gap_threshold - mean_gap)
    penalty = beta**2 * (torch.sqrt(1.0 + (violation / beta).square()) - 1.0)
    return (penalty * (advantage_sum > 0)).sum()
