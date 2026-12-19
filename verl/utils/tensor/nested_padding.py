# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Per-document padding helpers for packed (nested/jagged) micro-batches.

A packed micro-batch stores variable-length documents in a ``torch.nested``
jagged tensor whose ``offsets()`` mark the document boundaries. Some packed
runtimes (e.g. the context-parallel TND split) cut the token stream at fixed
compression-unit boundaries, so every document length must be a multiple of a
model-provided value. The helpers here append (and later drop) per-document
padding while leaving tensors that carry a different layout (response-side
tensors such as ``old_log_probs``) untouched.

They are plain tensor transforms on purpose: no model, engine or accelerator
dependency, so they can be unit-tested on CPU and reused by any engine whose
packed runtime needs aligned documents.
"""

from __future__ import annotations

import torch

from verl.utils.tensor import tensordict_utils as tu


def pad_nested_to_multiple(micro_batch, multiple: int) -> None:
    """Pad every nested per-token tensor in ``micro_batch`` to a multiple of ``multiple``.

    The packed runtime cuts the packed stream at compression-unit boundaries,
    so every document length must be divisible by the model's compression-ratio
    LCM. Padding is appended per document; only nested tensors that share
    ``input_ids``' offsets are touched (response-side tensors such as
    ``old_log_probs`` keep their own layout).

    Args:
        micro_batch: A ``TensorDict`` holding at least a nested ``input_ids``.
        multiple: The alignment unit (a model constant, e.g. the compression-ratio LCM).
            Values <= 1 make this function a no-op.
    """
    input_ids = micro_batch.get("input_ids")
    if not isinstance(input_ids, torch.Tensor) or not input_ids.is_nested or multiple <= 1:
        return

    offsets = input_ids.offsets()
    lengths = offsets.diff()
    new_lengths = (lengths + multiple - 1) // multiple * multiple
    if torch.equal(new_lengths, lengths):
        return

    new_offsets = torch.cat([offsets.new_zeros(1), torch.cumsum(new_lengths, dim=0)])
    pad_token_id = tu.get_non_tensor_data(data=micro_batch, key="pad_token_id", default=0)
    fill_values = {"input_ids": pad_token_id, "token_types": -1}
    for key in list(micro_batch.keys()):
        tensor = micro_batch.get(key)
        if not isinstance(tensor, torch.Tensor) or not tensor.is_nested:
            continue
        if not torch.equal(tensor.offsets(), offsets):
            continue
        values = tensor.values()
        chunks = []
        for start, length, target in zip(offsets[:-1].tolist(), lengths.tolist(), new_lengths.tolist(), strict=True):
            chunks.append(values[start : start + length])
            if target > length:
                fill = fill_values.get(key, 0)
                chunks.append(values.new_full((target - length, *values.shape[1:]), fill))
        micro_batch[key] = torch.nested.nested_tensor_from_jagged(torch.cat(chunks), new_offsets)


def trim_nested_to_offsets(tensor: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Drop the per-document padding appended before the packed split.

    Args:
        tensor: A nested (jagged) tensor whose documents are currently longer than
            ``offsets`` describes (the padded layout).
        offsets: The original (unpadded) document offsets.

    Returns:
        A nested tensor with exactly ``offsets`` document boundaries, or ``tensor``
        itself when its layout already matches.
    """
    padded_offsets = tensor.offsets()
    if torch.equal(padded_offsets, offsets):
        return tensor

    lengths = offsets.diff().tolist()
    starts = padded_offsets[:-1].tolist()
    values = tensor.values()
    chunks = [values[start : start + length] for start, length in zip(starts, lengths, strict=True)]
    return torch.nested.nested_tensor_from_jagged(torch.cat(chunks), offsets)
