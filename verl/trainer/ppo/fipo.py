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

"""Future-KL Influenced Policy Optimization (https://arxiv.org/abs/2603.19835)."""

import math

import torch
from omegaconf import DictConfig

from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.config.actor import ActorConfig, FipoConfig

__all__ = ["get_fipo_config", "compute_discounted_future_kl", "compute_fipo_influence"]


def get_fipo_config(config: ActorConfig | DictConfig) -> FipoConfig:
    """Use the dataclass defaults when a custom policy loss config omits the FIPO block."""
    return omega_conf_to_dataclass(config.get("policy_loss", {}).get("fipo"), FipoConfig)


def compute_discounted_future_kl(
    log_ratio: torch.Tensor,
    response_mask: torch.Tensor,
    decay_rate: float,
    participation_mask: torch.Tensor | None = None,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Sum signed log-ratios from each response position onward with a half-life of decay_rate tokens.

    Both masks select contributions. Gaps still count toward the discount, and only the response mask
    selects output positions. For a fixed chunk size the reverse pass takes linear time in response length.

    Args:
        log_ratio (torch.Tensor): Signed log-ratios of shape (batch_size, response_length).
        response_mask (torch.Tensor): Positive entries mark valid tokens, same shape as log_ratio.
        decay_rate (float): Positive, finite half-life in tokens.
        participation_mask (torch.Tensor, optional): Additional mask of the same shape selecting
            contributions. Defaults to all valid tokens.
        chunk_size (int, optional): Positive block width for the reverse pass. Defaults to 128.

    Returns:
        torch.Tensor: Discounted suffix sums including the current token, with the input shape and
        zeros outside the response mask. Uses float64 for float64 input and float32 otherwise.
    """
    if log_ratio.ndim != 2 or response_mask.shape != log_ratio.shape:
        raise ValueError("log_ratio and response_mask must have the same 2D shape.")
    if participation_mask is not None and participation_mask.shape != log_ratio.shape:
        raise ValueError("participation_mask must have the same shape as log_ratio.")
    if isinstance(decay_rate, bool) or not math.isfinite(decay_rate) or decay_rate <= 0:
        raise ValueError("decay_rate must be finite and positive.")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    batch_size, response_len = log_ratio.shape
    compute_dtype = torch.float64 if log_ratio.dtype == torch.float64 else torch.float32
    if batch_size == 0 or response_len == 0:
        return torch.empty_like(log_ratio, dtype=compute_dtype)

    active = response_mask > 0
    contrib_mask = active if participation_mask is None else active & (participation_mask > 0)
    delta = torch.where(contrib_mask, log_ratio.to(compute_dtype), 0.0)

    # Bound log_gamma so even a subnormal half-life gives exp(0) on the diagonal.
    block_len = min(chunk_size, response_len)
    log_gamma = max(-math.log(2.0) / float(decay_rate), -torch.finfo(compute_dtype).max)
    positions = torch.arange(block_len, device=log_ratio.device, dtype=compute_dtype)
    dist = positions.unsqueeze(0) - positions.unsqueeze(1)
    decay = torch.where(dist >= 0, torch.exp(log_gamma * dist.clamp_min(0)), 0.0)
    tail_pow = torch.exp(log_gamma * (block_len - positions))

    # For [start, end), add the discounted boundary value F_end to the within-block sum.
    future_kl = torch.empty_like(delta)
    carry = delta.new_zeros(batch_size)
    with torch.autocast(device_type=log_ratio.device.type, enabled=False):
        for end in range(response_len, 0, -block_len):
            start = max(0, end - block_len)
            width = end - start
            local = torch.matmul(delta[:, start:end], decay[:width, :width].transpose(0, 1))
            chunk = local + carry.unsqueeze(1) * tail_pow[-width:]
            future_kl[:, start:end] = chunk
            carry = chunk[:, 0]
    return torch.where(active, future_kl, 0.0)


@torch.no_grad()
def compute_fipo_influence(
    log_ratio: torch.Tensor,
    ratio: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    config: FipoConfig,
    clip_ratio_c: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return detached influence weights and per-token diagnostics for a padded batch of responses.

    Ratios above the dual-clip bound can be excluded from the discounted sum. The safety cap applies
    after range clipping and only to negative-advantage tokens with high importance ratios.

    Args:
        log_ratio (torch.Tensor): Signed log-ratios of shape (batch_size, response_length).
        ratio (torch.Tensor): Corresponding exponentiated ratios, same shape as log_ratio.
        advantages (torch.Tensor): Per-token advantages, same shape as log_ratio.
        response_mask (torch.Tensor): Positive entries mark valid tokens, same shape as log_ratio.
        config (FipoConfig): Discount, influence clipping, and safety settings.
        clip_ratio_c (float, optional): Positive, finite dual-clip bound. None disables exclusion.

    Returns:
        tuple: Detached weights in the log_ratio dtype (one outside the mask) and a dictionary
        containing future_kl, influence_weight, and the boolean masks safety_triggered, clipped,
        and participating. All tensors have the same shape as log_ratio.
    """
    if log_ratio.ndim != 2 or not (log_ratio.shape == ratio.shape == advantages.shape == response_mask.shape):
        raise ValueError("log_ratio, ratio, advantages and response_mask must have the same 2D shape.")
    if clip_ratio_c is not None and (
        isinstance(clip_ratio_c, bool) or not math.isfinite(clip_ratio_c) or clip_ratio_c <= 0
    ):
        raise ValueError("clip_ratio_c must be finite and positive.")

    active = response_mask > 0
    participating = active
    if config.dual_clip_participation_mask and clip_ratio_c is not None:
        participating = active & (ratio <= clip_ratio_c)
    future_kl = compute_discounted_future_kl(
        log_ratio, active, config.decay_rate, participation_mask=participating, chunk_size=config.chunk_size
    )
    # Keep exp(future_kl) well inside the compute dtype's finite range so downstream PPO products and sums stay finite.
    safe_log_max = math.log(torch.finfo(future_kl.dtype).max) * 0.5
    max_exp_input = min(config.max_future_kl, safe_log_max)
    weight = torch.exp(future_kl.clamp(min=-config.max_future_kl, max=max_exp_input))
    if config.clip_range is not None:
        lower = 1.0 if config.clip_high_only else max(0.0, 1.0 - config.clip_range)
        upper = 1.0 + config.clip_range
        clipped = active & ((weight < lower) | (weight > upper))
        weight = weight.clamp(min=lower, max=upper)
    else:
        clipped = torch.zeros_like(active)

    if config.safety_threshold is not None:
        safety_triggered = active & (advantages < 0) & (ratio > config.safety_threshold)
        weight = torch.where(safety_triggered, weight.clamp(min=config.safety_min_weight, max=1.0), weight)
    else:
        safety_triggered = torch.zeros_like(active)

    # With range clipping disabled even exp(20) exceeds the largest finite fp16 value.
    if log_ratio.dtype == torch.float16:
        weight = weight.clamp_max(torch.finfo(torch.float16).max)
    weight = torch.where(active, weight, 1.0).to(log_ratio.dtype)
    return weight, {
        "future_kl": future_kl,
        "influence_weight": weight.to(future_kl.dtype),
        "safety_triggered": safety_triggered,
        "clipped": clipped,
        "participating": participating,
    }
