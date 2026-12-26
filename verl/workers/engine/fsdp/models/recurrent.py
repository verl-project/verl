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
"""Keep packed sequences apart in the recurrent and short-convolution layers of hybrid models.

Attention separates packed sequences by their ``position_ids``. Mamba, gated delta net and short-convolution
layers do not read them, so their state runs from one sequence of the packed row into the next. Attention does
the same under flash attention in the models that do not pass the ``position_ids`` on. The layers listed below
are called with one sequence per batch row instead. They are causal, so the tokens to the right of a sequence
in its row cannot change its output, and their outputs go back to the packed positions.

Under Ulysses SP the layer input is gathered first. A rank computes only the sequences that have tokens in its
own slice, up to the end of that slice.

FSDP units inside these layers, such as LoRA adapters under FSDP1, gather their parameters at every call. All ranks
then agree on the number of calls first.
"""

import logging
import os
from functools import partial, wraps
from itertools import pairwise
from typing import Optional

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.nn.functional import all_gather

from verl.workers.engine.fsdp.utils.fsdp_utils import FSDPModule
from verl.workers.engine.fsdp.utils.ulysses import (
    get_ulysses_sequence_parallel_group,
    get_ulysses_sequence_parallel_rank,
    get_ulysses_sequence_parallel_world_size,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_LAYER_TYPES_WITH_STATE = {"conv", "hybrid", "hybrid_sliding", "linear_attention"}
_LAYERS_WITHOUT_SEQUENCE_BOUNDARIES = frozenset(
    {
        "BailingHybridDeltaAttention",
        "BambaMixer",
        "FalconH1Mixer",
        "GraniteMoeHybridMambaLayer",
        "JambaMambaMixer",
        "KimiLinearDeltaAttention",
        "LaraMiniGatedDeltaNet",
        "Lfm2MoeShortConv",
        "Lfm2ShortConv",
        "Lfm3ShortConv",
        "MiniMaxLightningAttention",
        "NemotronHMamba2Mixer",
        "OlmoHybridGatedDeltaNet",
        "Qwen3NextGatedDeltaNet",
        "ZambaMambaMixer",
        # Attention layers that do not get the position_ids from their models.
        "DoryAttention",
        "GPTBigCodeAttention",
        "GraniteMoeHybridAttention",
        "ZambaAttention",
        "ZayaAttention",  # also has a convolution
    }
)
_BOUNDARIES_OF_THE_PACKED_ROW = (
    "position_ids",
    "seq_idx",
    "cu_seq_lens_q",
    "cu_seq_lens_k",
    "max_length_q",
    "max_length_k",
)


class _PackedLayout:
    """Where the sequences of the current packed row are, as index tensors shared by all layers."""

    def __init__(self):
        self.batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.restore: Optional[torch.Tensor] = None

    def update(self, offsets: list[int], device: torch.device, same_calls_on_all_ranks: bool = False) -> None:
        sp_size = get_ulysses_sequence_parallel_world_size()
        start, stop = 0, offsets[-1]
        if sp_size > 1:
            local_length = offsets[-1] // sp_size
            start = get_ulysses_sequence_parallel_rank() * local_length
            stop = start + local_length
        spans = [(lo, min(hi, stop)) for lo, hi in pairwise(offsets) if lo < stop and hi > max(lo, start)]
        spans.sort(key=lambda span: span[0] - span[1])

        self.batches, positions = [], []
        while spans:
            # Rows of one batch differ in length by less than a factor of two, which bounds the padding.
            width = spans[0][1] - spans[0][0]
            rows = [span for span in spans if 2 * (span[1] - span[0]) > width]
            spans = spans[len(rows) :]
            first, last = torch.tensor(rows).unsqueeze(-1).unbind(1)
            index = first + torch.arange(width)
            index_is_ours = ((index >= start) & (index < last)).flatten()
            positions.append(index.flatten()[index_is_ours])
            self.batches.append(
                (
                    index.clamp(max=offsets[-1] - 1).to(device, non_blocking=True),
                    index_is_ours.nonzero().squeeze(-1).to(device, non_blocking=True),
                )
            )
        self.restore = torch.cat(positions).argsort().to(device, non_blocking=True)

        if same_calls_on_all_ranks:
            # Ranks with fewer batches repeat the first token and keep nothing of it.
            calls = torch.tensor(len(self.batches), device=device)
            dist.all_reduce(calls, op=dist.ReduceOp.MAX)
            nothing = torch.zeros(0, dtype=torch.long, device=device)
            self.batches += [(nothing.new_zeros(1, 1), nothing)] * (calls.item() - len(self.batches))


def _have_fsdp_units_inside(layers: list[torch.nn.Module]) -> bool:
    return any(isinstance(module, FSDP | FSDPModule) for layer in layers for module in layer.modules())


def _gather_packed(tensor: torch.Tensor) -> torch.Tensor:
    if get_ulysses_sequence_parallel_world_size() == 1:
        return tensor
    # The backward sums the gradients of all ranks, since each of them reads the whole row.
    return torch.cat(all_gather(tensor.contiguous(), group=get_ulysses_sequence_parallel_group()), dim=1)


def _mask_rows(mask, index: torch.Tensor):
    """Cut the rows of ``index`` out of a (1, 1, length, length) mask. Flash attention gets no mask."""
    if isinstance(mask, dict):
        return {key: _mask_rows(value, index) for key, value in mask.items()}
    return mask if mask is None else mask[0, 0, index.unsqueeze(2), index.unsqueeze(1)].unsqueeze(1)


def _forward_one_sequence_per_row(forward, layout: _PackedLayout, hidden_states, *args, **kwargs):
    if not layout.batches:
        return forward(hidden_states, *args, **kwargs)
    hidden_states = _gather_packed(hidden_states)
    # Every row below is one whole sequence, which is what flash attention assumes without boundaries, and Ulysses
    # must not redistribute it.
    kwargs = {name: value for name, value in kwargs.items() if name not in _BOUNDARIES_OF_THE_PACKED_ROW}
    position_embeddings = kwargs.pop("position_embeddings", None)
    if position_embeddings is not None:
        position_embeddings = tuple(_gather_packed(tensor) for tensor in position_embeddings)

    attention_mask = kwargs.get("attention_mask")

    outputs = []
    for index, keep in layout.batches:
        if attention_mask is not None:
            kwargs["attention_mask"] = _mask_rows(attention_mask, index)
        if position_embeddings is not None:
            kwargs["position_embeddings"] = tuple(tensor[0, index] for tensor in position_embeddings)
        output = forward(hidden_states[0, index], *args, **kwargs)
        is_tuple = isinstance(output, tuple)
        outputs.append((output[0] if is_tuple else output).flatten(0, 1)[keep])
    output = torch.cat(outputs)[layout.restore].unsqueeze(0)
    return (output, None) if is_tuple else output


def patch_layers_without_sequence_boundaries(model: torch.nn.Module) -> bool:
    """Call the recurrent layers of ``model`` with one packed sequence per row.

    Returns:
        True if the model has such layers. Its forward then takes the ``cu_seqlens`` of the packed row.
    """
    layers = [module for module in model.modules() if type(module).__name__ in _LAYERS_WITHOUT_SEQUENCE_BOUNDARIES]
    if not layers:
        if _LAYER_TYPES_WITH_STATE.intersection(getattr(model.config.get_text_config(), "layer_types", None) or ()):
            logger.warning(
                "%s has recurrent or convolution layers that verl does not know. Packed sequences may leak into "
                "each other there.",
                type(model).__name__,
            )
        return False

    # The layout stays after the forward: activation checkpointing calls the layers again in the backward.
    layout = _PackedLayout()
    for layer in layers:
        layer.forward = wraps(layer.forward)(partial(_forward_one_sequence_per_row, layer.forward, layout))

    model_forward = model.forward

    @wraps(model_forward)
    def forward(*args, cu_seqlens=None, cu_seqlens_cpu=None, **kwargs):
        if cu_seqlens is None:
            layout.batches = []
        else:
            offsets = cu_seqlens if cu_seqlens_cpu is None else cu_seqlens_cpu
            layout.update(offsets.tolist(), cu_seqlens.device, _have_fsdp_units_inside(layers))
        return model_forward(*args, **kwargs)

    model.forward = forward
    return True
