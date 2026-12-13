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
"""Parameter and buffer split/copy helpers for vLLM weight updates."""

import torch

WeightUpdate = tuple[str, torch.Tensor]


def split_buffer_updates(
    model: torch.nn.Module, weights: list[WeightUpdate]
) -> tuple[list[WeightUpdate], list[WeightUpdate], dict[str, torch.Tensor]]:
    """Split incoming weight updates into parameter and buffer updates.

    Returns the parameter updates, the buffer updates, and the model's
    ``named_buffers`` map so callers can reuse it without re-iterating.
    """
    named_buffers = dict(model.named_buffers())
    param_updates, buffer_updates = [], []
    for name, tensor in weights:
        if name in named_buffers:
            buffer_updates.append((name, tensor))
        else:
            param_updates.append((name, tensor))
    return param_updates, buffer_updates, named_buffers


@torch.no_grad()
def apply_buffer_updates(
    model: torch.nn.Module,
    buffer_updates: list[WeightUpdate],
    named_buffers: dict[str, torch.Tensor] | None = None,
) -> int:
    """Copy updated buffer tensors into the target model in-place."""
    if not buffer_updates:
        return 0

    if named_buffers is None:
        named_buffers = dict(model.named_buffers())
    loaded = 0
    for name, tensor in buffer_updates:
        if name not in named_buffers:
            continue

        target = named_buffers[name]
        if target.shape != tensor.shape:
            raise ValueError(
                f"Buffer shape mismatch for {name}: expected {tuple(target.shape)}, got {tuple(tensor.shape)}"
            )

        source = tensor.to(device=target.device, dtype=target.dtype, non_blocking=False)
        target.copy_(source, non_blocking=False)
        loaded += 1

    return loaded


def share_draft_source_lm_heads(drafter: torch.nn.Module | None) -> bool:
    """Swap an MTP drafter's quantized lm_head copies for their unquantized source heads before a reload.

    With ``speculative_config.draft_lm_head_quantization`` the drafter holds a quantized copy of the target
    lm_head, which has no loadable ``lm_head.weight``, so loading the checkpoint-named weights into the drafter
    fails. vLLM's own weight-update path loads through the source head and re-derives the copy afterwards; this
    does the same for verl's reload. A no-op (returns False) without a drafter or on vLLM versions without
    draft lm_head quantization.
    """
    if drafter is None:
        return False
    try:
        from vllm.model_executor.layers.quantization.online.lm_head import share_source_lm_heads
    except ImportError:
        return False
    share_source_lm_heads(drafter)
    return True


def restore_draft_lm_heads(drafter: torch.nn.Module | None, refresh: bool, vllm_config=None) -> None:
    """Undo :func:`share_draft_source_lm_heads`; with ``refresh``, re-derive the quantized copies in place from
    the reloaded source heads (CUDA graphs keep valid addresses). Re-deriving builds quantized layers, so it runs
    under ``vllm_config`` as vLLM's own weight-update path does. Pass ``refresh=False`` when the reload failed
    and the source heads may be half-loaded. Safe to call when nothing was swapped."""
    if drafter is None:
        return
    try:
        from vllm.model_executor.layers.quantization.online.lm_head import restore_quantized_lm_heads
    except ImportError:
        return
    if refresh and vllm_config is not None:
        from vllm.config import set_current_vllm_config

        with set_current_vllm_config(vllm_config):
            restore_quantized_lm_heads(drafter, refresh=True)
    else:
        restore_quantized_lm_heads(drafter, refresh=refresh)
