#
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import hashlib
from typing import Optional

import torch
import torch.distributed as dist

_LIGER_FUNCTION = None
_LIGER_SINGLE_RANK_FUNCTION = None


def _require_liger_runtime():
    global _LIGER_FUNCTION

    if _LIGER_FUNCTION is not None:
        return _LIGER_FUNCTION

    try:
        from liger_kernel.ops import LigerFusedLinearScaledCrossEntropyTPFunction
    except ImportError as exc:
        raise RuntimeError("The Liger TP-FLSCE backend requires `liger-kernel==0.8.6`") from exc

    _LIGER_FUNCTION = LigerFusedLinearScaledCrossEntropyTPFunction
    return _LIGER_FUNCTION


def _require_liger_single_rank_runtime():
    global _LIGER_SINGLE_RANK_FUNCTION

    if _LIGER_SINGLE_RANK_FUNCTION is not None:
        return _LIGER_SINGLE_RANK_FUNCTION

    try:
        from liger_kernel.ops import LigerFusedLinearScaledCrossEntropyFunction
    except ImportError as exc:
        raise RuntimeError("The Liger FLSCE backend requires `liger-kernel==0.8.6`") from exc

    _LIGER_SINGLE_RANK_FUNCTION = LigerFusedLinearScaledCrossEntropyFunction
    return _LIGER_SINGLE_RANK_FUNCTION


def configure_liger_flsce(
    *,
    max_tokens: int,
    hidden_size: int,
    local_vocab_size: int,
    process_group: dist.ProcessGroup,
    device: torch.device,
) -> bool:
    """Configure Liger collectively on WORLD, including non-output PP stages.

    Args:
        max_tokens (int): The maximum number of tokens to process.
        hidden_size (int): The hidden size of the model.
        local_vocab_size (int): The local vocabulary size.
        process_group (dist.ProcessGroup): The process group to use.
        device (torch.device): The device to use.

    Returns:
        bool: True if the configuration was successful, False otherwise.
    """
    if not all(
        isinstance(value, int) and not isinstance(value, bool) and value > 0
        for value in (max_tokens, hidden_size, local_vocab_size)
    ):
        raise ValueError("Liger TP-FLSCE workspace dimensions must be positive integers")
    if process_group is None:
        raise ValueError("A tensor-parallel process group is required to configure Liger TP-FLSCE")
    try:
        from liger_kernel.ops.configure import FusedLinearCrossEntropyConfig, configure
    except ImportError as exc:
        raise RuntimeError(
            "Megatron's Liger backend requires `liger-kernel==0.8.6` with the public configure API."
        ) from exc

    partitions = [None] * dist.get_world_size()
    dist.all_gather_object(partitions, tuple(dist.get_process_group_ranks(process_group)))
    partition_id = hashlib.sha256(repr(partitions).encode("ascii")).hexdigest()
    group_name = f"verl_tp_{partition_id}"
    return configure(
        process_groups={group_name: process_group},
        bootstrap_group=dist.group.WORLD,
        device=device,
        flsce=FusedLinearCrossEntropyConfig(
            max_tokens=max_tokens,
            hidden_size=hidden_size,
            local_vocab_size=local_vocab_size,
            group=group_name,
        ),
    )


def linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    reduction: str,
    dist_process_group: Optional[dist.ProcessGroup] = None,
    *,
    bias: Optional[torch.Tensor] = None,
    softcap: Optional[float] = None,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute target log-probabilities and entropy with Liger FLSCE / TP-FLSCE.

    Args:
        hidden: Hidden states with shape ``(tokens, hidden_size)`` or
            ``(batch, sequence, hidden_size)``.
        weight: Vocabulary weight matrix with shape
            ``(vocab_size, hidden_size)`` (or ``(local_vocab_size, hidden_size)``
            when ``dist_process_group`` is provided).
        labels: One global vocabulary index per token, or non-TP queries with
            shape ``hidden.shape[:-1] + (num_labels,)``. Column zero is the target;
            remaining columns are selected token IDs. A target of ``ignore_index`` masks
            the entire row, including selected log-probabilities and entropy.
        temperature: Positive logits scaling temperature.
        reduction: Output reduction. Only ``"none"`` is supported.
        dist_process_group: Optional tensor-parallel process group. When ``None``,
            uses single-rank ``LigerFusedLinearScaledCrossEntropyFunction``.
        bias: Not supported by Liger FLSCE; raises ``NotImplementedError`` if provided.
        softcap: Not supported by Liger FLSCE; raises ``NotImplementedError`` if provided.
        ignore_index: Target index masked out from outputs and gradients. Defaults to ``-100``.

    Returns:
        A pair containing per-token target log-probabilities and entropy.
    """
    if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
        raise TypeError(f"ignore_index must be an int, got {type(ignore_index)}")
    if bias is not None:
        raise NotImplementedError("The Liger FLSCE backend does not support lm_head bias")
    if softcap is not None:
        raise NotImplementedError("The Liger FLSCE backend does not support logit softcapping")
    if not isinstance(reduction, str):
        raise TypeError(f"reduction must be a string, got {type(reduction)}")
    if reduction.lower() != "none":
        raise NotImplementedError("The Liger FLSCE backend currently supports reduction='none' only")
    if hidden.ndim not in (2, 3):
        raise ValueError(f"hidden must be 2D or 3D, got shape {tuple(hidden.shape)}")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D, got shape {tuple(weight.shape)}")

    original_hidden_shape = hidden.shape
    original_labels_shape = labels.shape
    num_tokens = hidden.numel() // hidden.shape[-1]
    multi_label = labels.ndim == hidden.ndim and labels.shape[:-1] == hidden.shape[:-1]
    if multi_label:
        if labels.shape[-1] == 0:
            raise ValueError("The Liger FLSCE backend requires at least one label per token")
        if dist_process_group is not None:
            raise ValueError("The Liger TP-FLSCE backend only supports one label per token")
    elif original_labels_shape != original_hidden_shape[:-1] and not (
        labels.ndim == 1 and labels.numel() == num_tokens
    ):
        raise ValueError(
            f"Incompatible shapes: hidden={tuple(original_hidden_shape)} vs labels={tuple(original_labels_shape)}. "
            "Expected labels.shape to match hidden.shape[:-1], have an additional label axis, "
            "or be 1D with num_tokens elements."
        )

    hidden = hidden.reshape(-1, hidden.shape[-1])
    labels = labels.reshape(-1, labels.shape[-1]).to(torch.int64) if multi_label else labels.reshape(-1).to(torch.int64)
    if hidden.shape[0] != labels.shape[0]:
        raise ValueError(f"hidden has {hidden.shape[0]} tokens, but labels has {labels.shape[0]} elements")
    if hidden.shape[0] == 0:
        raise ValueError("The Liger FLSCE backend requires at least one token")

    if multi_label and labels.shape[-1] > 1:
        nll, entropy, selected_log_probs = _require_liger_single_rank_runtime().apply(
            hidden,
            weight,
            labels[:, 0],
            temperature=temperature,
            ignore_index=ignore_index,
            return_entropy=True,
            selected_token_ids=labels[:, 1:],
        )
        log_probs = torch.cat((-nll[:, None], selected_log_probs), dim=-1)
        return log_probs.reshape(original_labels_shape), entropy.reshape(original_hidden_shape[:-1])

    labels = labels.reshape(-1)
    if dist_process_group is None:
        nll, entropy = _require_liger_single_rank_runtime().apply(
            hidden,
            weight,
            labels,
            temperature=temperature,
            ignore_index=ignore_index,
            return_entropy=True,
        )
    else:
        nll, entropy = _require_liger_runtime().apply(
            hidden,
            weight,
            labels,
            dist_process_group,
            temperature=temperature,
            ignore_index=ignore_index,
            return_entropy=True,
        )
    return (-nll).reshape(original_labels_shape), entropy.reshape(original_hidden_shape[:-1])
