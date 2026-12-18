# Copyright 2026
"""Processor glue for the DeepSeek-V4.1 vision-language checkpoints.

The released checkpoint ships image preprocessing as plain functions
(``image_processor.py``), not a HuggingFace ``ProcessorMixin``: transformers'
``AutoProcessor`` therefore has nothing to load and verl would create the
dataset with ``processor=None``, which cannot place image spans.

The image math is verl-owned (``deepseek_v41_image_processor.py``, vendored from
the reference implementation) and the V4.1 chat markup is rendered by the verl
encoder, so this module needs neither ``fsdp_turbo`` (only importable inside the
training launch environment) nor ``vllm`` at data/rollout time:

* ``apply_chat_template(messages, add_generation_prompt=True, tokenize=False)``
  renders the V4.1 role markers with the verl DeepSeek-V4 encoder plus the V4.1
  numeric reasoning-effort preamble, matching what the vLLM
  ``tokenizer_mode="deepseek_v41"`` engine renders. Image content parts become
  ``<｜deepseek_image｜>`` placeholders.
* ``__call__(text=..., images=...)`` expands every placeholder into
  ``[IMAGE_START] + ([IMAGE] * n_w + [IMAGE_NEW_LINE]) * n_h + [IMAGE_END]``
  and returns, per sample, the reference model's VL inputs:
  ``input_ids`` / ``attention_mask`` / ``token_types`` / ``images``.

The expansion is identical to what the vLLM rollout engine does, so the
trainer recomputes probabilities on exactly the token stream the engine
generated from.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from transformers import BatchFeature

from verl.utils.tokenizer.deepseek_v41_image_processor import prepare_vl_inputs

logger = logging.getLogger(__name__)

IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"
TEXT_TYPE = -1


class _ImageProcessorProxy:
    """Minimal ``image_processor`` surface looked up by verl's dataset/agent loop."""

    def __init__(self, patch_size: int):
        self.patch_size = int(patch_size)


class VLBatchFeature(BatchFeature):
    """``BatchFeature`` whose ``images`` entry stays a list of per-sample lists.

    ``convert_to_tensors`` would try to stack the variable-shaped per-image
    records; they are not tensors and are consumed as objects by the FSDPTurbo
    adapter, so keep them out of the conversion.
    """

    def convert_to_tensors(self, tensor_type=None):
        images = self.data.pop("images", None)
        try:
            converted = super().convert_to_tensors(tensor_type=tensor_type)
        finally:
            if images is not None:
                self.data["images"] = images
        if images is not None:
            converted.data["images"] = images
        return converted


def _flatten_content(content: Any) -> str:
    """Render a message content (str or typed part list) as text with image markers.

    Matches vLLM's ``_normalize_messages``: content parts are joined with
    ``"\\n\\n"`` and image parts become ``<｜deepseek_image｜>``.  Byte-exact
    agreement with the reference encoder matters here: the RL prompt must be
    the same string the vLLM tokenizer-mode would render.
    """
    if isinstance(content, str):
        return content
    pieces: list[str] = []
    for part in content or []:
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")
        if part_type in {"image", "image_url", "input_image", "image_pil"}:
            pieces.append(IMAGE_PLACEHOLDER)
        elif part_type in {"text", "input_text", "output_text"}:
            pieces.append(part.get("text", ""))
    return "\n\n".join(pieces)


class DeepSeekV41VLProcessor:
    """Processor facade backed by the verl-owned VL preprocessing."""

    def __init__(self, tokenizer, model_args, *, thinking: bool = False):
        self.tokenizer = tokenizer
        self.model_args = model_args
        self.thinking = bool(thinking)
        self.image_token_id = int(model_args.image_token_id)
        self.image_token = IMAGE_PLACEHOLDER
        self.image_processor = _ImageProcessorProxy(model_args.vision_patch_size)
        # The tokenizer may carry a jinja template; this processor renders through
        # encode_messages instead, so expose it only for code that probes for one.
        self.chat_template = None

    # ------------------------------------------------------------------ chat
    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
        thinking: bool | None = None,
        drop_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        tools=None,
        **kwargs,
    ):
        """Render OpenAI-style messages with the verl V4.1 encoder.

        The verl ``encode_messages`` emits the V4 role/turn markup; the V4.1
        numeric ``Reasoning Effort`` preamble is layered on top (thinking mode
        only), matching the vLLM ``tokenizer_mode="deepseek_v41"`` output that the
        rollout engine tokenizes. ``_flatten_content`` first turns image parts
        into ``<｜deepseek_image｜>`` because the verl text encoder would
        otherwise drop non-text parts.
        """
        from verl.utils.tokenizer.deepseek import encode_messages

        del kwargs, tools
        rendered_messages = [
            {"role": message["role"], "content": _flatten_content(message.get("content", ""))} for message in messages
        ]
        if enable_thinking is None:
            enable_thinking = thinking if thinking is not None else self.thinking
        # The engine-side reference (vLLM deepseek_v41) defaults to ``high``; the
        # verl V4 encoder defaults to ``low`` (empty preamble), so pin the same
        # default here to keep rollout and training prompts identical.
        if reasoning_effort is None:
            reasoning_effort = "high"
        text = encode_messages(
            rendered_messages,
            add_generation_prompt=add_generation_prompt,
            add_bos_token=True,
            enable_thinking=bool(enable_thinking),
            drop_thinking=bool(True if drop_thinking is None else drop_thinking),
            reasoning_effort=reasoning_effort,
        )
        if enable_thinking:
            # V4.1 thinking mode carries a numeric effort preamble right after
            # BOS. The verl V4 encoder writes the V4 long-text preamble instead;
            # strip it and insert the V4.1 numeric form so the rendered string
            # matches the reference engine byte for byte.
            from verl.utils.tokenizer.deepseek import BOS_TOKEN, REASONING_EFFORT_PROMPTS, _resolve_reasoning_effort

            resolved = _resolve_reasoning_effort(reasoning_effort)
            v4_preamble = REASONING_EFFORT_PROMPTS[resolved] if resolved is not None else ""
            prefix = BOS_TOKEN + v4_preamble
            if not text.startswith(prefix):
                raise RuntimeError("Unexpected DeepSeek-V4.1 preamble layout; encoder and processor drifted.")
            budget = {"low": 50, "high": 75, "max": 100}.get(resolved, 75)
            text = BOS_TOKEN + f"Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n" + text[len(prefix) :]
        if tokenize:
            return self.tokenizer.encode(text, add_special_tokens=False)
        return text

    # -------------------------------------------------------------- preprocess
    def __call__(
        self,
        text=None,
        images=None,
        videos=None,
        audio=None,
        return_tensors: str = "pt",
        padding: str = "longest",
        truncation: bool = False,
        max_length: int | None = None,
        **kwargs,
    ) -> VLBatchFeature:
        """Expand image placeholders into the reference model's VL token stream."""
        del videos, audio, kwargs

        if return_tensors not in (None, "pt"):
            raise ValueError("DeepSeekV41VLProcessor only supports return_tensors='pt'.")
        prompts = [text] if isinstance(text, str) else list(text or [])
        flat_images = list(images or [])
        image_offset = 0
        token_rows: list[list[int]] = []
        type_rows: list[list[int]] = []
        samples_images: list[list[Any]] = []

        for prompt in prompts:
            prompt = "" if prompt is None else str(prompt)
            image_count = prompt.count(IMAGE_PLACEHOLDER)
            prompt_images = flat_images[image_offset : image_offset + image_count]
            image_offset += image_count
            tokens, token_types, image_inputs = prepare_vl_inputs(
                prompt, prompt_images, self.tokenizer, self.model_args
            )
            if truncation and max_length is not None and len(tokens) > max_length:
                raise ValueError(
                    "Truncating a DeepSeek-V4.1 image span would corrupt token alignment; "
                    f"prompt has {len(tokens)} tokens > max_length={max_length}."
                )
            token_rows.append(list(tokens))
            type_rows.append(list(token_types))
            samples_images.append(list(image_inputs) if image_inputs else [])

        if image_offset != len(flat_images):
            raise ValueError(
                f"Prompts contain {image_offset} image placeholders but received {len(flat_images)} images."
            )
        if padding not in ("longest", "max_length", None):
            raise ValueError(f"Unsupported padding={padding!r}; use 'longest'.")

        max_len = max((len(row) for row in token_rows), default=0)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0

        input_ids, attention_mask, token_types = [], [], []
        for tokens, types in zip(token_rows, type_rows):
            pad = max_len - len(tokens)
            input_ids.append(tokens + [pad_id] * pad)
            attention_mask.append([1] * len(tokens) + [0] * pad)
            token_types.append(types + [TEXT_TYPE] * pad)

        return VLBatchFeature(
            {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                "token_types": torch.tensor(token_types, dtype=torch.long),
                "images": samples_images,
            }
        )


def build_deepseek_v41_vl_processor(tokenizer, model_path: str, *, thinking: bool = False):
    """Build the processor from the checkpoint directory's ``config.json``."""
    from verl.utils.tokenizer.deepseek_v41_image_processor import build_vision_config

    model_args = build_vision_config(model_path)
    if not model_args.vision_enabled:
        raise ValueError(f"{model_path} has no vision tower; refusing to build a VL processor.")
    token_id = tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
    if token_id != model_args.image_token_id:
        raise ValueError(f"Tokenizer image token id {token_id} does not match model id {model_args.image_token_id}.")
    return DeepSeekV41VLProcessor(tokenizer, model_args, thinking=thinking)


__all__ = [
    "DeepSeekV41VLProcessor",
    "build_deepseek_v41_vl_processor",
    "IMAGE_PLACEHOLDER",
]
