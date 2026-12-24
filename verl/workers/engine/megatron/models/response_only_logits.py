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
"""Sparse response-only LM-head projection and log-prob helpers for Megatron THD forward."""

from __future__ import annotations

import inspect
import logging
import os
from contextlib import contextmanager
from typing import Optional

import torch
from megatron.core import parallel_state as mpu
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
from torch.nested._internal.nested_tensor import NestedTensor

from verl.workers.engine.megatron.utils.megatron_utils import unwrap_model

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_UNSUPPORTED_OUTPUT_LAYER_CLASS_NAMES = frozenset(
    {
        "LinearForLastLayer",
        "_Ernie55MultimaxOutputLayer",
    }
)
_GATHER_SP_SUPPORTS_GROUP = "group" in inspect.signature(gather_from_sequence_parallel_region).parameters


def find_sparse_compatible_output_layer(model: torch.nn.Module) -> Optional[torch.nn.Module]:
    """Locate a compatible Megatron ``output_layer`` on the last pipeline stage, or return ``None``.

    Args:
        model: Potentially DDP/Float16Module-wrapped Megatron model chunk.

    Returns:
        The underlying ``output_layer`` module if eligible for sparse row selection, else ``None``.
    """
    unwrapped = unwrap_model(model)
    lm = getattr(unwrapped, "language_model", None)
    if lm is None:
        lm = unwrapped
    if not getattr(lm, "post_process", False):
        return None
    layer = getattr(lm, "output_layer", None)
    if layer is None:
        return None
    if hasattr(layer, "lora_A") or type(layer).__name__ in _UNSUPPORTED_OUTPUT_LAYER_CLASS_NAMES:
        return None
    return layer


def build_thd_response_selection(
    input_ids: torch.Tensor,
    loss_mask: Optional[torch.Tensor],
    cu_seqlens_padded: torch.Tensor,
    response_attention_mask: Optional[torch.Tensor] = None,
) -> Optional[tuple[torch.Tensor, bool]]:
    """Compute packed THD indices whose logits contribute to RL or SFT losses/metrics.

    Supports both RL response-only ``loss_mask`` (including multi-turn trajectories with internal
    zero spans for tool/environment observations) and SFT full-sequence ``loss_mask``.

    Args:
        input_ids: Nested jagged tensor of token IDs with per-sample lengths ``L_b``.
        loss_mask: Nested jagged tensor or 2D padded tensor marking loss-active tokens.
        cu_seqlens_padded: Cumulative padded sequence offsets ``[batch_size + 1]`` in the packed THD buffer.
        response_attention_mask: Optional 2D mask giving valid response lengths when ``loss_mask`` is padded.

    Returns:
        Tuple ``(s_idx, is_placeholder)`` where ``s_idx`` is a 1D ``torch.long`` index tensor into the
        packed THD sequence dimension and ``is_placeholder`` is ``True`` only when zero tokens are active
        in the entire micro-batch (a single index ``0`` is projected to keep collectives/autograd valid
        and zeroed out afterward), or ``None`` if inputs are incompatible.
    """
    if loss_mask is None or cu_seqlens_padded is None or not getattr(input_ids, "is_nested", False):
        return None

    seq_lens = [int(x) for x in input_ids.offsets().diff().tolist()]
    batch_size = len(seq_lens)
    if batch_size == 0 or cu_seqlens_padded.numel() != batch_size + 1:
        return None

    mask_pieces: list[torch.Tensor] = []
    resp_lens: list[int] = []
    if isinstance(loss_mask, NestedTensor) or getattr(loss_mask, "is_nested", False):
        resp_offsets = [int(x) for x in loss_mask.offsets().tolist()]
        if len(resp_offsets) != batch_size + 1:
            return None
        mask_vals_cpu = loss_mask.values().detach().to("cpu")
        for b in range(batch_size):
            st, ed = resp_offsets[b], resp_offsets[b + 1]
            resp_lens.append(ed - st)
            mask_pieces.append(mask_vals_cpu[st:ed])
    else:
        if loss_mask.ndim != 2 or loss_mask.shape[0] != batch_size:
            return None
        if response_attention_mask is not None:
            if (
                isinstance(response_attention_mask, NestedTensor)
                or getattr(response_attention_mask, "is_nested", False)
                or response_attention_mask.shape != loss_mask.shape
            ):
                return None
            resp_lens = [int(x) for x in response_attention_mask.detach().to(torch.int32).sum(dim=-1).cpu().tolist()]
        else:
            resp_lens = [int(loss_mask.shape[1])] * batch_size
        mask_cpu = loss_mask.detach().to("cpu")
        for b in range(batch_size):
            r_len = resp_lens[b]
            if r_len < 0 or r_len > mask_cpu.shape[1]:
                return None
            mask_pieces.append(mask_cpu[b, :r_len])

    cu_list = [int(x) for x in cu_seqlens_padded.detach().cpu().tolist()]
    total_padded_len = cu_list[-1]
    if total_padded_len <= 0:
        return None

    s_parts: list[torch.Tensor] = []
    for b, (seq_len, resp_len) in enumerate(zip(seq_lens, resp_lens, strict=True)):
        if seq_len <= 0 or resp_len < 0 or resp_len > seq_len:
            return None
        if resp_len == 0:
            continue

        mb = mask_pieces[b]
        cu_start = cu_list[b]

        if resp_len < seq_len:
            # RL response-only mask: sample b has prompt_len = seq_len - resp_len >= 1.
            # response_from_nested / no_padding_2_padding reads [seq_len - resp_len - 1 : seq_len - 1].
            start = seq_len - resp_len - 1
            rel = torch.nonzero(mb != 0, as_tuple=False).squeeze(-1).to(torch.long)
            if rel.numel() > 0:
                s_parts.append(cu_start + start + rel)
        else:
            # SFT full-sequence mask (resp_len == seq_len): sft_loss left-shifts flattened loss_mask by 1.
            if seq_len > 1:
                rel = torch.nonzero(mb[1:] != 0, as_tuple=False).squeeze(-1).to(torch.long)
                if rel.numel() > 0:
                    s_parts.append(cu_start + rel)
            next_mb = mask_pieces[(b + 1) % batch_size]
            if next_mb.numel() > 0 and bool((next_mb[0] != 0).item()):
                s_parts.append(torch.tensor([cu_start + seq_len - 1], dtype=torch.long))

    device = input_ids.device
    if not s_parts:
        return torch.zeros((1,), dtype=torch.long, device=device), True
    return torch.cat(s_parts, dim=0).to(device, non_blocking=True), False


def prepare_thd_response_only_selection(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    loss_mask: Optional[torch.Tensor],
    cu_seqlens_padded: torch.Tensor,
    response_attention_mask: Optional[torch.Tensor] = None,
) -> Optional[tuple[torch.Tensor, bool, int]]:
    """Validate runtime preconditions and build sparse THD selection indices.

    Args:
        model: Megatron model chunk on the current pipeline stage.
        input_ids: Nested jagged tensor of input token IDs.
        loss_mask: Loss mask tensor for the micro-batch.
        cu_seqlens_padded: Packed THD cumulative padded offsets.
        response_attention_mask: Optional 2D response mask when ``loss_mask`` is padded.

    Returns:
        ``(s_idx, is_placeholder, total_padded_len)`` if eligible, otherwise ``None``.
    """
    if mpu.get_context_parallel_world_size() > 1:
        logger.warning_once("response_only_logits=True does not support context_parallel_size > 1; using full logits.")
        return None
    if find_sparse_compatible_output_layer(model) is None:
        logger.warning_once(
            "response_only_logits=True requires a standard Megatron output_layer without LoRA; using full logits."
        )
        return None
    selection = build_thd_response_selection(
        input_ids=input_ids,
        loss_mask=loss_mask,
        cu_seqlens_padded=cu_seqlens_padded,
        response_attention_mask=response_attention_mask,
    )
    if selection is None:
        logger.warning_once("response_only_logits=True could not align loss_mask with input_ids; using full logits.")
        return None
    s_idx, is_placeholder = selection
    total_padded_len = int(cu_seqlens_padded[-1].item())
    return s_idx, is_placeholder, total_padded_len


@contextmanager
def sparse_thd_output_layer_context(model: torch.nn.Module, s_idx: torch.Tensor):
    """Temporarily wrap ``model``'s ``output_layer.forward`` to project only ``s_idx`` packed rows.

    When ``output_layer.sequence_parallel`` is enabled, hidden states are all-gathered across the TP
    group with ``tensor_parallel_output_grad=False`` (backward local split, zero communication) before
    indexing ``s_idx``, and ``output_layer`` runs with ``sequence_parallel=False`` so backward all-reduces
    only the ``K = len(s_idx)`` active hidden-state gradients across TP ranks.

    Args:
        model: Megatron model chunk on the last pipeline stage.
        s_idx: 1D ``torch.long`` indices of active rows in the packed THD sequence.

    Yields:
        A mutable state dict ``{"invoked": bool}`` indicating whether the wrapped ``output_layer`` ran.
    """
    layer = find_sparse_compatible_output_layer(model)
    state = {"invoked": False}
    if layer is None:
        yield state
        return

    orig_forward = layer.forward

    def _sparse_forward(input_: torch.Tensor, weight: Optional[torch.Tensor] = None, runtime_gather_output=None):
        state["invoked"] = True
        orig_sp = bool(getattr(layer, "sequence_parallel", False))
        if orig_sp:
            gather_kwargs = {"tensor_parallel_output_grad": False}
            tp_group = getattr(layer, "tp_group", None)
            if tp_group is not None and _GATHER_SP_SUPPORTS_GROUP:
                gather_kwargs["group"] = tp_group
            full_in = gather_from_sequence_parallel_region(input_, **gather_kwargs)
            selected = full_in.index_select(0, s_idx)
            layer.sequence_parallel = False
            try:
                return orig_forward(selected, weight=weight, runtime_gather_output=runtime_gather_output)
            finally:
                layer.sequence_parallel = True

        selected = input_.index_select(0, s_idx)
        return orig_forward(selected, weight=weight, runtime_gather_output=runtime_gather_output)

    layer.forward = _sparse_forward
    try:
        yield state
    finally:
        layer.forward = orig_forward


def slice_sparse_thd_processor_args(
    args: dict[str, torch.Tensor],
    s_idx: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Slice packed ``[1, total_padded_len, ...]`` logits-processor arguments to ``[1, K, ...]``.

    Args:
        args: Dictionary of preprocessed THD arguments (such as ``label`` and ``temperature``).
        s_idx: 1D ``torch.long`` active indices along dimension 1.

    Returns:
        Dictionary with packed sequence arguments indexed by ``s_idx``.
    """
    sliced: dict[str, torch.Tensor] = {}
    for key, val in args.items():
        if isinstance(val, torch.Tensor) and val.ndim >= 2 and val.shape[0] == 1:
            sliced[key] = val.index_select(1, s_idx)
        else:
            sliced[key] = val
    return sliced


def scatter_sparse_thd_processor_outputs(
    output_dict: dict[str, torch.Tensor],
    s_idx: torch.Tensor,
    total_padded_len: int,
    is_placeholder: bool = False,
) -> dict[str, torch.Tensor]:
    """Scatter sparse ``[1, K, ...]`` outputs back into ``[1, total_padded_len, ...]`` zero buffers.

    Args:
        output_dict: Dictionary of sparse outputs from ``logits_processor`` (e.g. ``log_probs``, ``entropy``).
        s_idx: 1D ``torch.long`` active indices along dimension 1.
        total_padded_len: Full packed THD length expected by ``postprocess_thd_engine``.
        is_placeholder: If ``True``, multiplies the placeholder element by ``0.0`` so outputs are exact zeros
            while preserving the autograd graph.

    Returns:
        Dictionary of full-length packed THD tensors ready for ``postprocess_thd_engine``.
    """
    scattered: dict[str, torch.Tensor] = {}
    for key, val in output_dict.items():
        if isinstance(val, torch.Tensor) and val.ndim >= 2 and val.shape[0] == 1 and val.shape[1] == s_idx.numel():
            src = val * 0.0 if is_placeholder else val
            buf = torch.zeros((1, total_padded_len, *val.shape[2:]), dtype=val.dtype, device=val.device)
            scattered[key] = buf.index_copy(1, s_idx, src)
        else:
            scattered[key] = val
    return scattered
