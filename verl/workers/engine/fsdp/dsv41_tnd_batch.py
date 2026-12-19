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

The generic per-document pad/trim transforms now live in
``verl.utils.tensor.nested_padding`` so other packed runtimes can reuse them;
this module only keeps the DeepSeek-V4.1-specific layout surgery.
"""

from __future__ import annotations

import logging
import os
from dataclasses import replace

import torch

logger = logging.getLogger(__name__)


def normalize_dsv41_images(images):
    """Rehydrate DeepSeek-V4.1 ``ImageInput`` records that crossed a boundary as dicts.

    Pydantic's ``model_dump`` (``AgentLoopOutput.as_dict``) and the TransferQueue's
    object serialization can turn the dataclass image records into plain dicts.
    The model's ``merge_image_embeddings`` indexes ``img.patches``/``img.types``,
    so rebuild the dataclass here (and restore the bf16 patch dtype) instead of
    failing at the first training forward.
    """
    from verl.utils.tokenizer.deepseek_v41_image_processor import ImageInput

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
