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

"""Batch surgery for the DeepSeek-V4.1 packed-TND engine.

These helpers turn one verl packed micro-batch into the single packed token
stream the FSDP-Turbo TND runtime expects (and back). They are plain tensor
transforms on purpose: no fsdp_turbo import and no accelerator access, so they
can be unit-tested on CPU and the engine module stays about wiring.
"""

from __future__ import annotations

import logging
import os
from dataclasses import replace

import torch

from verl.utils.tensor import tensordict_utils as tu

logger = logging.getLogger(__name__)


def pad_nested_to_multiple(micro_batch, multiple: int) -> None:
    """Pad every nested per-token tensor to a multiple of ``multiple``.

    The packed-TND runtime cuts the packed stream at compression-unit
    boundaries, so every document length must be divisible by the model's
    compression-ratio LCM. Padding is appended per document; only nested
    tensors that share ``input_ids``' offsets are touched (response-side
    tensors such as ``old_log_probs`` keep their own layout).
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
    """Drop the per-document padding appended before the packed-TND split."""
    padded_offsets = tensor.offsets()
    if torch.equal(padded_offsets, offsets):
        return tensor

    lengths = offsets.diff().tolist()
    starts = padded_offsets[:-1].tolist()
    values = tensor.values()
    chunks = [values[start : start + length] for start, length in zip(starts, lengths, strict=True)]
    return torch.nested.nested_tensor_from_jagged(torch.cat(chunks), offsets)


def normalize_dsv41_images(images):
    """Rehydrate DeepSeek-V4.1 ``ImageInput`` records that crossed a boundary as dicts.

    Pydantic's ``model_dump`` (``AgentLoopOutput.as_dict``) and the TransferQueue's
    object serialization can turn the dataclass image records into plain dicts.
    The model's ``merge_image_embeddings`` indexes ``img.patches``/``img.types``,
    so rebuild the dataclass here (and restore the bf16 patch dtype) instead of
    failing at the first training forward.
    """
    from fsdp_turbo.models.deepseek.deepseek_v41.image_processor import ImageInput

    normalized = []
    for sample in images:
        records = []
        for image in sample or ():
            if isinstance(image, dict):
                records.append(
                    ImageInput(
                        start=int(image["start"]),
                        patches=torch.as_tensor(image["patches"]).to(torch.bfloat16),
                        n_vit_h=int(image["n_vit_h"]),
                        n_vit_w=int(image["n_vit_w"]),
                        types=torch.as_tensor(image["types"], dtype=torch.long),
                    )
                )
            else:
                records.append(image)
        normalized.append(records)
    return normalized


def tnd_sample_layout(micro_batch, padded_lens):
    """Per-sample real token counts and prompt left padding.

    A padded verl batch carries ``prompts`` [B, prompt_len] with the prompt side
    left-padded and the response side right-padded; the real token count is the
    sum of both ``attention_mask`` halves (same convention as
    ``no_padding_2_padding``). The packed micro-batch has no dense prompts, in
    which case every left pad is zero.
    """
    prompts = micro_batch.get("prompts")
    mask = micro_batch.get("attention_mask")
    if (
        isinstance(prompts, torch.Tensor)
        and isinstance(mask, torch.Tensor)
        and not prompts.is_nested
        and not mask.is_nested
    ):
        prompt_len = int(prompts.shape[1])
        prompt_lens = mask[:, :prompt_len].sum(dim=1)
        response_lens = mask[:, prompt_len:].sum(dim=1)
        real_lens = [int(x) for x in (prompt_lens + response_lens).tolist()]
        left_pads = [prompt_len - int(x) for x in prompt_lens.tolist()]
        if len(real_lens) == len(padded_lens):
            return real_lens, left_pads
    return list(padded_lens), [0] * len(padded_lens)


def pack_tnd_vision_inputs(model_inputs, micro_batch, offsets) -> None:
    """Fold the per-sample VL records into the single packed TND stream.

    ``super().prepare_model_inputs`` merges ``multi_modal_inputs`` into
    ``model_inputs`` as a dense [B, L] ``token_types`` map plus one image-record
    list per sample. Packed TND is one batch element, so:

    * ``token_types`` is copied into the packed [1, total] stream (the model's
      per-position type map), and
    * every image record's ``start`` is shifted by its document's offset in the
      packed stream (minus the prompt's left padding, which the agent loop's
      coordinates include but the packed stream does not), then all records are
      merged into one entry in document order -- the order the model's
      per-document record flattening expects.
    """
    total = int(offsets[-1].item())
    padded_lens = [int(x) for x in offsets.diff().tolist()]
    real_lens, left_pads = tnd_sample_layout(micro_batch, padded_lens)

    token_types = model_inputs.get("token_types")
    if token_types is not None and not getattr(token_types, "is_nested", False):
        packed = token_types.new_full((1, total), -1)
        start = 0
        for row, (length, real, left_pad) in enumerate(zip(padded_lens, real_lens, left_pads)):
            take = max(0, min(real, length, int(token_types.shape[1]) - left_pad))
            if take:
                packed[0, start : start + take] = token_types[row, left_pad : left_pad + take]
            start += length
        model_inputs["token_types"] = packed

    images = model_inputs.get("images")
    if images is None:
        return
    starts = [int(x) for x in offsets[:-1].tolist()]
    merged = []
    for index, sample in enumerate(images):
        shift = starts[index] - (left_pads[index] if index < len(left_pads) else 0)
        for image in sample or ():
            if isinstance(image, dict):
                image = dict(image)
                image["start"] = int(image["start"]) + shift
            else:
                image = replace(image, start=image.start + shift)
            merged.append(image)
    model_inputs["images"] = normalize_dsv41_images([merged])
    if os.environ.get("VERL_DSV41_RL_TND_DEBUG") == "1":
        logger.info(
            "[DSV41 TND] samples=%d total=%d padded=%s real=%s left_pad=%s images=%d",
            len(padded_lens),
            total,
            padded_lens,
            real_lens,
            left_pads,
            len(merged),
        )
