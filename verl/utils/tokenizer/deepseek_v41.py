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
"""Backend-agnostic prompt encoding and multimodal processor for DeepSeek-V4.1.

Adapted from the official DeepSeek-V4.1 reference encoder (``encoding/encoding.py``)
and image processor (``inference/image_processor.py``, ``inference/generate.py``).
This module has zero training-backend dependencies (no VeOmni / Megatron imports)
so FSDP, Megatron, VeOmni, vLLM, and SGLang share one canonical implementation.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Optional
from urllib.request import urlopen

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoTokenizer, BaseImageProcessor, BatchFeature, ProcessorMixin

from .continuous_token import ContinuousTokenBuilder, MergeResult, require_token_id
from .tokenizer import normalize_token_ids

# =============================================================================
# Special tokens and V4.1 constants
# =============================================================================

BOS_TOKEN = "<｜begin▁of▁sentence｜>"
EOS_TOKEN = "<｜end▁of▁sentence｜>"
SYSTEM_TOKEN = "<｜System｜>"
USER_TOKEN = "<｜User｜>"
ASSISTANT_TOKEN = "<｜Assistant｜>"
LATEST_REMINDER_TOKEN = "<｜latest_reminder｜>"
THINK_START_TOKEN = "<think>"
THINK_END_TOKEN = "</think>"
DSML_TOKEN = "｜DSML｜"

IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"
DEFAULT_IMAGE_TOKEN_ID = 129264
IMAGE_TAG_PATTERN = re.compile(r"<image>(.*?)</image>", re.DOTALL)

# V4.1 DSML tag names (leading-space tag names relative to V4).
_TOOL_CALLS_BLOCK_NAME = " calls"
_TOOL_CALL_TAG_NAME = " invoke"
_TOOL_PARAM_TAG_NAME = " parameter"

TASK_TOKENS: dict[str, str] = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}

# Image token type ids matching inference/image_processor.py.
TEXT = -1
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)

# Numeric reasoning effort (V4.1).
REASONING_EFFORT_TEMPLATE = (
    "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
)
REASONING_EFFORT_MAPPINGS: dict[str, int] = {
    "low": 50,
    "high": 75,
    "xhigh": 75,
    "max": 100,
}
DEFAULT_REASONING_EFFORT = "high"

_TOOLS_TEMPLATE = (
    "## Tools\n\n"
    "You have access to a set of tools to help answer the user's question. "
    'You can invoke tools by writing a "<{dsml_token}{tc_block_name}>" block like the following:\n\n'
    "<{dsml_token}{tc_block_name}>\n"
    '<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME">\n'
    '<{dsml_token}{tool_parameter_tag_name} name="$PARAMETER_NAME" string="true|false">'
    "$PARAMETER_VALUE</{dsml_token}{tool_parameter_tag_name}>\n"
    "...\n"
    "</{dsml_token}{tool_call_tag_name}>\n"
    '<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME2">\n'
    "...\n"
    "</{dsml_token}{tool_call_tag_name}>\n"
    "</{dsml_token}{tc_block_name}>\n\n"
    'String parameters should be specified as is and set `string="true"`. '
    "For all other types (numbers, booleans, arrays, objects), "
    'pass the value in JSON format and set `string="false"`.\n\n'
    "If thinking_mode is enabled (triggered by {thinking_start_token}), "
    "you MUST output your complete reasoning inside {thinking_start_token}...{thinking_end_token} "
    "BEFORE any tool calls or final response.\n\n"
    "Otherwise, output directly after {thinking_end_token} with tool calls or final response.\n\n"
    "### Available Tool Schemas\n\n"
    "{tool_schemas}\n\n"
    "You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"
)

_RESPONSE_FORMAT_TEMPLATE = (
    "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}"
)


def _to_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return json.dumps(value, ensure_ascii=True)


# =============================================================================
# Image preprocessing (mirrors inference/image_processor.py)
# =============================================================================


@dataclass
class ImageInput:
    """Expanded image span metadata matching ``inference/image_processor.py``."""

    start: int
    patches: torch.Tensor
    n_vit_h: int
    n_vit_w: int
    types: torch.Tensor


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    """Total LLM tokens occupied by one image: start + rows*(cols + newline) + end."""
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_height: int, best_width: int, patch_size: int, downsample_ratio: int) -> tuple[int, int]:
    """Token grid the aligner produces from a patch grid of this pixel size."""
    return (
        math.ceil((best_height // patch_size) / downsample_ratio),
        math.ceil((best_width // patch_size) / downsample_ratio),
    )


def solve_resize_ratio(
    height: int,
    width: int,
    patch_size: int,
    downsample_ratio: int,
    max_n_token: int,
) -> tuple[int, int]:
    """Largest aspect-preserving pixel size whose token grid fits in ``max_n_token``."""
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return math.floor(height * beta / patch_size) * patch_size, math.floor(width * beta / patch_size) * patch_size


def safe_resize(
    height: int,
    width: int,
    best_height: int,
    best_width: int,
    patch_size: int,
    downsample_ratio: int,
    max_n_token: int,
) -> tuple[int, int, int, int]:
    """Shrink the pixel size until the image costs at most ``max_n_token`` LLM tokens."""
    n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token)
        n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
        assert num_image_tokens(n_llm_h, n_llm_w) <= max_n_token
    return n_llm_h, n_llm_w, best_height, best_width


def plan_image_grid(
    width: int,
    height: int,
    *,
    patch_size: int = 14,
    downsample_ratio: int = 3,
    max_image_tokens: int = 1024,
    min_pixels: int = 295936,
    max_wh_ratio: float | None = None,
) -> tuple[int, int, int, int]:
    """Resize plan for an image of ``(width, height)``."""
    p = patch_size
    if max_wh_ratio is not None and width > height * max_wh_ratio:
        width = int(height * max_wh_ratio)
    if 0 < width * height < min_pixels:
        ratio = (min_pixels / (width * height)) ** 0.5
        width = int(width * ratio)
        height = int(height * ratio)
    best_width = math.ceil(width / p) * p
    best_height = math.ceil(height / p) * p
    return safe_resize(height, width, best_height, best_width, p, downsample_ratio, max_image_tokens)


def image_token_types(n_llm_h: int, n_llm_w: int) -> torch.Tensor:
    """Layout of token types for one image span."""
    types = [IMAGE_START]
    types += ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h
    types.append(IMAGE_END)
    return torch.tensor(types, dtype=torch.int64)


def load_pil_image(item: Any) -> Image.Image:
    """Load a PIL RGB image from a PIL object, path, URL, data URL, bytes, or dict record."""
    if isinstance(item, Image.Image):
        return item.convert("RGB")
    if isinstance(item, bytes):
        with Image.open(io.BytesIO(item)) as img:
            return img.convert("RGB")
    if isinstance(item, str):
        if item.startswith("data:"):
            header, _, payload = item.partition(",")
            if ";base64" not in header:
                raise ValueError(f"Unsupported data URL encoding: {header}")
            with Image.open(io.BytesIO(base64.b64decode(payload))) as img:
                return img.convert("RGB")
        if item.startswith(("http://", "https://")):
            with urlopen(item, timeout=30) as response:
                data = response.read()
            with Image.open(io.BytesIO(data)) as img:
                return img.convert("RGB")
        with Image.open(item) as img:
            return img.convert("RGB")
    if isinstance(item, dict):
        if item.get("image") is not None:
            return load_pil_image(item["image"])
        if item.get("bytes") is not None:
            return load_pil_image(item["bytes"])
        if item.get("data") is not None:
            raw = item["data"]
            raw_bytes = raw if isinstance(raw, bytes) else base64.b64decode(raw)
            return load_pil_image(raw_bytes)
        source = item.get("source")
        if isinstance(source, dict):
            if source.get("data") is not None:
                raw = source["data"]
                raw_bytes = raw if isinstance(raw, bytes) else base64.b64decode(raw)
                return load_pil_image(raw_bytes)
            if source.get("url"):
                return load_pil_image(source["url"])
        image_url = item.get("image_url")
        if isinstance(image_url, dict) and image_url.get("url"):
            return load_pil_image(image_url["url"])
        if isinstance(image_url, str) and image_url:
            return load_pil_image(image_url)
        if item.get("url"):
            return load_pil_image(item["url"])
        if item.get("path"):
            return load_pil_image(item["path"])
    raise TypeError(f"Unsupported image input for DeepseekV41ImageProcessor: {type(item)!r}")


class DeepseekV41ImageProcessor(BaseImageProcessor):
    """Pure PIL/NumPy/PyTorch image preprocessor matching ``inference/image_processor.py``."""

    model_input_names = ["pixel_values", "image_grid_hw"]

    def __init__(
        self,
        patch_size: int = 14,
        downsample_ratio: int = 3,
        max_image_tokens: int = 1024,
        min_pixels: int = 295936,
        max_wh_ratio: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.patch_size = int(patch_size)
        self.downsample_ratio = int(downsample_ratio)
        self.max_image_tokens = int(max_image_tokens)
        self.min_pixels = int(min_pixels)
        self.max_wh_ratio = max_wh_ratio

    def preprocess_one(self, image: Any) -> tuple[torch.Tensor, int, int, int, int]:
        """Resize, pad, normalize, and patchify a single image.

        Returns:
            ``(patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w)`` where ``patches`` has
            shape ``[n_vit_h * n_vit_w, 3, patch_size, patch_size]`` in ``float32``.
        """
        pil_img = load_pil_image(image)
        p = self.patch_size
        n_llm_h, n_llm_w, best_height, best_width = plan_image_grid(
            pil_img.width,
            pil_img.height,
            patch_size=p,
            downsample_ratio=self.downsample_ratio,
            max_image_tokens=self.max_image_tokens,
            min_pixels=self.min_pixels,
            max_wh_ratio=self.max_wh_ratio,
        )
        n_vit_h, n_vit_w = best_height // p, best_width // p
        if self.max_wh_ratio is not None and pil_img.width >= self.max_wh_ratio * pil_img.height:
            pil_img = pil_img.resize((best_width, best_height))
        else:
            pil_img = ImageOps.pad(pil_img, (best_width, best_height), color=(127, 127, 127))
        x = torch.from_numpy(np.asarray(pil_img, dtype=np.float32)).permute(2, 0, 1) / 255.0
        x = (x - 0.5) / 0.5
        patches = x.reshape(3, n_vit_h, p, n_vit_w, p).permute(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3, p, p)
        return patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w


# =============================================================================
# V4.1 prompt encoding (mirrors encoding/encoding.py)
# =============================================================================


def _split_tool_name(name: str, namespace: Optional[str] = None) -> tuple[Optional[str], str]:
    prefix, separator, bare_name = name.partition("::")
    if separator:
        assert namespace in (None, prefix), f"Conflicting tool namespaces: {namespace} != {prefix}"
        namespace, name = prefix, bare_name
    assert "::" not in name, f"Tool name must not contain '::': {name}"
    assert namespace is None or "::" not in namespace, f"Tool namespace must not contain '::': {namespace}"
    return namespace, name


def _tool_name_for_encoding(tool: dict[str, Any]) -> str:
    namespace = tool.get("namespace")
    if isinstance(namespace, dict):
        namespace = namespace["name"]
    namespace, name = _split_tool_name(tool["name"], namespace)
    return name if namespace is None else f"{namespace}::{name}"


def _tools_from_openai_format(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    functions = []
    for tool in tools:
        function = dict(tool.get("function", tool))
        if tool.get("namespace") is not None:
            function["namespace"] = tool["namespace"]
        function["name"] = _tool_name_for_encoding(function)
        namespace = function.pop("namespace", None)
        if isinstance(namespace, dict) and namespace.get("description"):
            function["description"] = namespace["description"] + "\n" + (function.get("description") or "")
        functions.append(function)
    return functions


def _tool_calls_from_openai_format(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    calls = []
    for tool_call in tool_calls:
        function = tool_call.get("function", tool_call)
        namespace, name = _split_tool_name(function["name"], tool_call.get("namespace") or function.get("namespace"))
        call: dict[str, Any] = {"name": name, "arguments": function.get("arguments", {})}
        if namespace is not None:
            call["namespace"] = namespace
        calls.append(call)
    return calls


def _render_reasoning_effort(index: int, thinking_mode: str, effort: str | int | None) -> str:
    if effort is None:
        effort = DEFAULT_REASONING_EFFORT
    if not ((type(effort) is int and 1 <= effort <= 100) or effort in REASONING_EFFORT_MAPPINGS):
        raise ValueError(
            f"Invalid reasoning effort for deepseek_v41: {effort!r}, "
            f"expected int in [1, 100] or one of {list(REASONING_EFFORT_MAPPINGS)}"
        )
    budget = REASONING_EFFORT_MAPPINGS[effort] if isinstance(effort, str) else effort
    if index == 0 and thinking_mode == "thinking":
        return REASONING_EFFORT_TEMPLATE.format(budget=budget)
    return ""


def _render_v41_tools(tools: list[dict[str, Any]]) -> str:
    tools_json = [_to_json(t) for t in tools]
    return _TOOLS_TEMPLATE.format(
        tool_schemas="\n".join(tools_json),
        dsml_token=DSML_TOKEN,
        tc_block_name=_TOOL_CALLS_BLOCK_NAME,
        tool_call_tag_name=_TOOL_CALL_TAG_NAME,
        tool_parameter_tag_name=_TOOL_PARAM_TAG_NAME,
        thinking_start_token=THINK_START_TOKEN,
        thinking_end_token=THINK_END_TOKEN,
    )


def _encode_arguments_to_dsml(tool_call: dict[str, Any]) -> str:
    arguments = tool_call.get("arguments", {})
    if not isinstance(arguments, dict):
        for _ in range(2):
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except Exception:
                    break
            else:
                break
        if not isinstance(arguments, dict):
            arguments = {"arguments": tool_call.get("arguments")}

    parts = []
    for k, v in arguments.items():
        is_str = "true" if isinstance(v, str) else "false"
        val = v if isinstance(v, str) else _to_json(v)
        parts.append(
            f'<{DSML_TOKEN}{_TOOL_PARAM_TAG_NAME} name="{k}" string="{is_str}">'
            f"{val}</{DSML_TOKEN}{_TOOL_PARAM_TAG_NAME}>"
        )
    return "\n".join(parts)


def merge_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge tool messages into user ``content_blocks`` matching ``encoding/encoding.py``."""
    merged: list[dict[str, Any]] = []
    for msg in messages:
        msg = copy.deepcopy(msg)
        role = msg.get("role")
        if role == "tool":
            content = msg.get("content", "")
            if msg.get("content_blocks") and not isinstance(msg.get("content"), str):
                content = msg["content_blocks"]
            tool_block = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": content,
            }
            if merged and merged[-1].get("role") == "user" and "content_blocks" in merged[-1]:
                merged[-1]["content_blocks"].append(tool_block)
            else:
                merged.append({"role": "user", "content_blocks": [tool_block]})
        elif role == "user":
            content_blocks = msg.get("content_blocks")
            if content_blocks is None:
                content = msg.get("content", "")
                content_blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
            if (
                merged
                and merged[-1].get("role") == "user"
                and "content_blocks" in merged[-1]
                and merged[-1].get("task") is None
            ):
                merged[-1]["content_blocks"].extend(content_blocks)
            else:
                msg["content_blocks"] = content_blocks
                merged.append(msg)
        else:
            merged.append(msg)
    return merged


def sort_tool_results_by_call_order(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort ``tool_result`` blocks in user turns to match preceding assistant ``tool_calls``."""
    last_tool_call_order: dict[str, int] = {}
    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            last_tool_call_order = {}
            for idx, tc in enumerate(msg["tool_calls"]):
                tc_id = tc.get("id") or tc.get("function", {}).get("id", "")
                if tc_id:
                    last_tool_call_order[tc_id] = idx
        elif role == "user" and msg.get("content_blocks"):
            tool_blocks = [b for b in msg["content_blocks"] if b.get("type") == "tool_result"]
            if len(tool_blocks) > 1 and last_tool_call_order:
                sorted_blocks = sorted(
                    tool_blocks,
                    key=lambda b: last_tool_call_order.get(b.get("tool_use_id", ""), 0),
                )
                sorted_idx = 0
                new_blocks = []
                for block in msg["content_blocks"]:
                    if block.get("type") == "tool_result":
                        new_blocks.append(sorted_blocks[sorted_idx])
                        sorted_idx += 1
                    else:
                        new_blocks.append(block)
                msg["content_blocks"] = new_blocks
    return messages


def _is_image_block(block: Any) -> bool:
    return isinstance(block, dict) and block.get("type") in ("image", "image_url")


def _extract_image_payload(block: dict[str, Any]) -> Any:
    """Extract an image payload from an OpenAI, Anthropic, or verl image block.

    Returns ``None`` when the block is a bare placeholder (``{"type": "image"}``)
    whose payload is supplied externally via ``images=[...]``.
    """
    if block.get("type") == "image_url":
        image_url = block.get("image_url")
        if isinstance(image_url, str):
            return {"type": "image", "url": image_url}
        if isinstance(image_url, dict) and image_url.get("url"):
            return {"type": "image", "url": image_url["url"]}
        return None
    if block.get("image") is not None:
        return block["image"]
    for key in ("source", "url", "data", "bytes", "path"):
        if block.get(key) is not None:
            return {key: block[key]}
    return None


def _process_image_blocks(
    blocks: list[Any],
    image_placeholder: str = IMAGE_PLACEHOLDER,
) -> tuple[list[Any], list[Any]]:
    new_blocks: list[Any] = []
    images: list[Any] = []
    for block in blocks:
        if not isinstance(block, dict):
            new_blocks.append(block)
            continue
        if _is_image_block(block):
            new_blocks.append({"type": "text", "text": image_placeholder})
            payload = _extract_image_payload(block)
            if payload is not None:
                images.append(payload)
        elif block.get("type") == "tool_result" and isinstance(block.get("content"), list):
            block = copy.copy(block)
            block["content"], nested_images = _process_image_blocks(block["content"], image_placeholder)
            new_blocks.append(block)
            images.extend(nested_images)
        elif block.get("type") == "text":
            text = block.get("text") or ""
            if image_placeholder in text:
                raise ValueError(
                    f"Text block contains image placeholder {image_placeholder!r}: {text[:100]!r}. "
                    "Images should be provided as separate image content blocks."
                )
            new_blocks.append(block)
        else:
            new_blocks.append(block)
    return new_blocks, images


def _validate_no_image_sp_tokens(msg: dict[str, Any]) -> None:
    content = msg.get("content")
    if isinstance(content, str) and IMAGE_PLACEHOLDER in content:
        raise ValueError(
            f"Message content contains image special token {IMAGE_PLACEHOLDER!r}. "
            "Images should be provided as image content blocks."
        )
    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and IMAGE_PLACEHOLDER in reasoning:
        raise ValueError(f"reasoning_content contains image special token {IMAGE_PLACEHOLDER!r}")


def _process_image_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[Any]]:
    processed: list[dict[str, Any]] = []
    images: list[Any] = []
    for msg in messages:
        msg = copy.deepcopy(msg)
        _validate_no_image_sp_tokens(msg)
        if isinstance(msg.get("content"), list) and "content_blocks" not in msg:
            msg["content_blocks"] = msg.pop("content")
        if msg.get("content_blocks"):
            msg["content_blocks"], message_images = _process_image_blocks(msg["content_blocks"])
            images.extend(message_images)
            if not isinstance(msg.get("content"), str):
                texts = [
                    block.get("text", "")
                    for block in msg["content_blocks"]
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                msg["content"] = "\n\n".join(texts)
        processed.append(msg)
    return processed, images


def _find_last_user_index(messages: list[dict[str, Any]]) -> int:
    for idx in range(len(messages) - 1, -1, -1):
        role = messages[idx].get("role")
        if role == "user" or (role == "system" and idx > 0):
            content_blocks = messages[idx].get("content_blocks")
            if content_blocks and not any(
                block.get("type") in ("text", "image", "image_url") for block in content_blocks
            ):
                continue
            return idx
    return -1


def _drop_thinking_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    last_user_idx = _find_last_user_index(messages)
    keep_roles = {"user", "system", "tool", "latest_reminder", "direct_search_results"}
    result = []
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role in keep_roles or idx >= last_user_idx:
            result.append(msg)
        elif role == "assistant":
            msg = copy.copy(msg)
            msg.pop("reasoning_content", None)
            result.append(msg)
    return result


def _render_message(
    index: int,
    messages: list[dict[str, Any]],
    *,
    thinking_mode: str,
    drop_thinking: bool = True,
    reasoning_effort: str | int | None = None,
    add_generation_prompt: bool = True,
) -> str:
    msg = messages[index]
    last_user_idx = _find_last_user_index(messages)

    role = msg.get("role")
    content = msg.get("content")
    tools = msg.get("tools")
    response_format = msg.get("response_format")
    tool_calls = msg.get("tool_calls")
    reasoning_content = msg.get("reasoning_content") or msg.get("reasoning")
    wo_eos = msg.get("wo_eos", False)

    if tools:
        tools = _tools_from_openai_format(tools)
    if tool_calls:
        tool_calls = _tool_calls_from_openai_format(tool_calls)

    reasoning_effort_prompt = _render_reasoning_effort(index, thinking_mode, reasoning_effort)
    prompt = SYSTEM_TOKEN if index == 0 and (reasoning_effort_prompt or role == "system") else ""
    prompt += reasoning_effort_prompt

    if role == "system":
        if index > 0:
            prompt += SYSTEM_TOKEN
        prompt += content or ""
        if tools:
            prompt += "\n\n" + _render_v41_tools(tools)
        if response_format:
            prompt += "\n\n" + _RESPONSE_FORMAT_TEMPLATE.format(schema=_to_json(response_format))

    elif role == "user":
        prompt += USER_TOKEN
        content_blocks = msg.get("content_blocks")
        if content_blocks:
            parts = []
            for block in content_blocks:
                block_type = block.get("type")
                if block_type == "text":
                    parts.append(block.get("text", ""))
                elif block_type == "tool_result":
                    tool_content = block.get("content", "")
                    if isinstance(tool_content, list):
                        text_parts = [
                            b.get("text", "") if b.get("type") == "text" else f"[Unsupported {b.get('type')}]"
                            for b in tool_content
                        ]
                        tool_content = "\n\n".join(text_parts)
                    parts.append(f"<tool_result>{tool_content}</tool_result>")
                else:
                    parts.append(f"[Unsupported {block_type}]")
            prompt += "\n\n".join(parts)
        else:
            prompt += content or ""

    elif role == "latest_reminder":
        prompt += LATEST_REMINDER_TOKEN + (content or "")

    elif role == "assistant":
        thinking_part = ""
        tc_content = ""
        if tool_calls:
            tc_list = [
                f'<{DSML_TOKEN}{_TOOL_CALL_TAG_NAME} name="{_tool_name_for_encoding(tc)}">\n'
                f"{_encode_arguments_to_dsml(tc)}\n"
                f"</{DSML_TOKEN}{_TOOL_CALL_TAG_NAME}>"
                for tc in tool_calls
            ]
            tc_content = (
                f"\n\n<{DSML_TOKEN}{_TOOL_CALLS_BLOCK_NAME}>\n"
                + "\n".join(tc_list)
                + f"\n</{DSML_TOKEN}{_TOOL_CALLS_BLOCK_NAME}>"
            )

        summary_content = content or ""
        rc = reasoning_content or ""
        prev_has_task = index - 1 >= 0 and messages[index - 1].get("task") is not None
        if thinking_mode == "thinking" and not prev_has_task:
            if not drop_thinking or index > last_user_idx:
                thinking_part = f"{rc}{THINK_END_TOKEN}"

        prompt += f"{thinking_part}{summary_content}{tc_content}"
        if not wo_eos:
            prompt += EOS_TOKEN
    else:
        raise ValueError(f"Unsupported DeepSeek-V4.1 role: {role!r}")

    is_last = index + 1 == len(messages)
    if not is_last and messages[index + 1].get("role") not in ("assistant", "latest_reminder"):
        return prompt
    if is_last and not add_generation_prompt:
        return prompt

    task = msg.get("task")
    if task is not None:
        if task not in TASK_TOKENS:
            raise ValueError(f"Invalid DeepSeek-V4.1 task: {task!r}. Valid tasks: {sorted(TASK_TOKENS)}")
        task_sp_token = TASK_TOKENS[task]
        if task == "action":
            prompt += ASSISTANT_TOKEN + (THINK_START_TOKEN if thinking_mode == "thinking" else THINK_END_TOKEN)
        prompt += task_sp_token
    elif role == "user" or (role == "system" and index > 0):
        prompt += ASSISTANT_TOKEN
        if not drop_thinking and thinking_mode == "thinking":
            prompt += THINK_START_TOKEN
        elif drop_thinking and thinking_mode == "thinking" and index >= last_user_idx:
            prompt += THINK_START_TOKEN
        else:
            prompt += THINK_END_TOKEN

    return prompt


def encode_v41_messages(
    messages: list[dict[str, Any]],
    *,
    tools: Optional[list[dict[str, Any]]] = None,
    context: Optional[list[dict[str, Any]]] = None,
    thinking_mode: str = "thinking",
    drop_thinking: bool = True,
    add_bos_token: bool = True,
    add_generation_prompt: bool = True,
    reasoning_effort: str | int | None = None,
    return_multi_modal_data: bool = False,
) -> Any:
    """Encode OpenAI-format messages into DeepSeek-V4.1 prompt format.

    When ``context`` is provided, only the trailing ``messages`` slice is rendered
    against the full conversation context (matching ``encoding/encoding.py``'s
    incremental continuation semantics).
    """
    if thinking_mode not in ("chat", "thinking"):
        raise ValueError(f"Invalid thinking_mode {thinking_mode!r}; expected 'chat' or 'thinking'.")

    ctx_msgs = copy.deepcopy(list(context or []))
    cur_msgs = copy.deepcopy(list(messages))

    # Attach top-level tools onto the first system message (or prepend a system message)
    # when not already present on a message, matching encoding/encoding.py's load_cases().
    if tools:
        target_list = ctx_msgs if ctx_msgs else cur_msgs
        if target_list and target_list[0].get("role") == "system":
            if not target_list[0].get("tools"):
                target_list[0]["tools"] = copy.deepcopy(tools)
        elif not ctx_msgs:
            cur_msgs.insert(0, {"role": "system", "content": "", "tools": copy.deepcopy(tools)})

    for msg in ctx_msgs + cur_msgs:
        _validate_no_image_sp_tokens(msg)

    merged_ctx = merge_tool_messages(ctx_msgs)
    merged_cur = merge_tool_messages(cur_msgs)
    sorted_all = sort_tool_results_by_call_order(merged_ctx + merged_cur)
    merged_cur = sorted_all[len(merged_ctx) :]

    processed_ctx, _ = _process_image_messages(merged_ctx) if merged_ctx else ([], [])
    processed_cur, images = _process_image_messages(merged_cur)

    full_messages = processed_ctx + processed_cur
    prompt = BOS_TOKEN if add_bos_token and len(processed_ctx) == 0 else ""

    effective_drop_thinking = drop_thinking
    if any(m.get("tools") for m in full_messages):
        effective_drop_thinking = False

    if thinking_mode == "thinking" and effective_drop_thinking:
        full_messages = _drop_thinking_messages(full_messages)
        num_to_render = len(full_messages) - len(_drop_thinking_messages(processed_ctx))
        context_len = len(full_messages) - num_to_render
    else:
        num_to_render = len(processed_cur)
        context_len = len(processed_ctx)

    for idx in range(num_to_render):
        prompt += _render_message(
            idx + context_len,
            full_messages,
            thinking_mode=thinking_mode,
            drop_thinking=effective_drop_thinking,
            reasoning_effort=reasoning_effort,
            add_generation_prompt=add_generation_prompt,
        )

    if return_multi_modal_data:
        return prompt, {"images": images}
    return prompt


# =============================================================================
# Multimodal Processor (mirrors inference/generate.py + image_processor.py)
# =============================================================================


def _extract_images_and_clean_messages(
    conversation: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[Any]]:
    """Strip inline image payloads while keeping ``{"type": "image"}`` placeholders for Jinja."""
    cleaned: list[dict[str, Any]] = []
    images: list[Any] = []
    for msg in conversation:
        content = msg.get("content")
        if isinstance(content, list):
            new_content = []
            for part in content:
                if _is_image_block(part):
                    payload = _extract_image_payload(part)
                    if payload is not None:
                        images.append(payload)
                    new_content.append({"type": "image"})
                else:
                    new_content.append(part)
            cleaned.append({**msg, "content": new_content})
        else:
            cleaned.append(msg)
    return cleaned, images


class DeepseekV41Processor(ProcessorMixin):
    """Backend-agnostic HuggingFace-style multimodal processor for DeepSeek-V4.1.

    Expands each ``<｜deepseek_image｜>`` placeholder in text to the exact number
    of image span tokens ``n_llm_h * (n_llm_w + 1) + 2`` matching
    ``inference/image_processor.py:prepare_vl_inputs``, and emits ``pixel_values``
    ``[total_patches, 3, patch_size, patch_size]`` plus ``image_grid_hw``
    ``[num_images, 2]`` alongside ``input_ids`` and ``attention_mask``.
    """

    attributes = ["image_processor", "tokenizer"]
    image_processor_class = "DeepseekV41ImageProcessor"
    tokenizer_class = "AutoTokenizer"

    def __init__(
        self,
        image_processor: DeepseekV41ImageProcessor,
        tokenizer: Any,
        image_token: str | None = None,
        image_token_id: int = DEFAULT_IMAGE_TOKEN_ID,
    ) -> None:
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.image_token_id = int(image_token_id)
        if image_token is None:
            resolved = tokenizer.convert_ids_to_tokens(self.image_token_id) if tokenizer is not None else None
            image_token = resolved if isinstance(resolved, str) and resolved else IMAGE_PLACEHOLDER
        self.image_token = image_token
        self.chat_template = getattr(tokenizer, "chat_template", None)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike,
        **kwargs: Any,
    ) -> DeepseekV41Processor:
        tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path, **kwargs)
        config_path = os.path.join(os.fspath(pretrained_model_name_or_path), "config.json")
        vision_cfg: dict[str, Any] = {}
        image_token_id = DEFAULT_IMAGE_TOKEN_ID
        if os.path.isfile(config_path):
            with open(config_path, encoding="utf-8") as f:
                raw_cfg = json.load(f)
            vision_cfg = raw_cfg.get("vision_config") or {}
            image_token_id = int(raw_cfg.get("image_token_id", DEFAULT_IMAGE_TOKEN_ID))

        image_processor = DeepseekV41ImageProcessor(
            patch_size=int(vision_cfg.get("patch_size", 14)),
            downsample_ratio=int(vision_cfg.get("downsample_ratio", 3)),
            max_image_tokens=int(vision_cfg.get("max_image_tokens", 1024)),
            min_pixels=int(vision_cfg.get("min_pixels", 295936)),
            max_wh_ratio=vision_cfg.get("max_wh_ratio"),
        )
        return cls(
            image_processor=image_processor,
            tokenizer=tokenizer,
            image_token_id=image_token_id,
        )

    def prepare_vl_inputs(
        self,
        prompt: str,
        images: list[Any] | None = None,
        *,
        add_special_tokens: bool = False,
    ) -> tuple[list[int], list[int], list[ImageInput] | None]:
        """Reference-parity helper mirroring ``inference/image_processor.py:prepare_vl_inputs``."""
        image_list = list(images or [])
        prompt_tokens = self.tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
        num_placeholders = sum(tok == self.image_token_id for tok in prompt_tokens)
        if num_placeholders != len(image_list):
            raise ValueError(f"Found {num_placeholders} image tokens but got {len(image_list)} images")

        tokens: list[int] = []
        token_types: list[int] = []
        image_inputs: list[ImageInput] = []
        image_iter = iter(image_list)
        for tok in prompt_tokens:
            if tok != self.image_token_id:
                tokens.append(tok)
                token_types.append(TEXT)
                continue
            patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = self.image_processor.preprocess_one(next(image_iter))
            types = image_token_types(n_llm_h, n_llm_w)
            image_inputs.append(ImageInput(len(tokens), patches, n_vit_h, n_vit_w, types))
            tokens.extend([self.image_token_id] * types.numel())
            token_types.extend(types.tolist())
        return tokens, token_types, image_inputs or None

    def _expand_image_tokens(self, texts: list[str], span_lengths: list[int]) -> list[str]:
        idx = 0
        expanded: list[str] = []
        placeholder = self.image_token
        for text in texts:
            parts = text.split(placeholder)
            if len(parts) == 1:
                expanded.append(text)
                continue
            out = [parts[0]]
            for part in parts[1:]:
                if idx >= len(span_lengths):
                    raise ValueError(
                        f"Text contains more {placeholder!r} placeholders than provided images ({len(span_lengths)})."
                    )
                out.append(placeholder * span_lengths[idx])
                out.append(part)
                idx += 1
            expanded.append("".join(out))
        if idx != len(span_lengths):
            raise ValueError(
                f"Provided {len(span_lengths)} images but text contained only {idx} {placeholder!r} placeholders."
            )
        return expanded

    def __call__(
        self,
        text: str | list[str] | None = None,
        images: Any = None,
        videos: Any = None,
        padding: bool | str = False,
        truncation: bool | str = False,
        max_length: int | None = None,
        add_special_tokens: bool = True,
        return_tensors: str | None = "pt",
        **kwargs: Any,
    ) -> BatchFeature:
        if videos:
            raise ValueError("DeepseekV41Processor does not support video inputs.")
        if text is None:
            raise ValueError("DeepseekV41Processor requires `text`.")

        single_text = isinstance(text, str)
        texts = [text] if single_text else list(text)

        pixel_values: torch.Tensor | None = None
        image_grid_hw: torch.Tensor | None = None
        if images is not None:
            image_list = list(images) if isinstance(images, list | tuple) else [images]
            if image_list:
                patches_list: list[torch.Tensor] = []
                grids_list: list[list[int]] = []
                span_lengths: list[int] = []
                for img in image_list:
                    patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = self.image_processor.preprocess_one(img)
                    patches_list.append(patches)
                    grids_list.append([int(n_vit_h), int(n_vit_w)])
                    span_lengths.append(num_image_tokens(n_llm_h, n_llm_w))
                texts = self._expand_image_tokens(texts, span_lengths)
                pixel_values = torch.cat(patches_list, dim=0)
                image_grid_hw = torch.tensor(grids_list, dtype=torch.long)

        tok_input: str | list[str] = texts[0] if (single_text and return_tensors is None) else texts
        encoded = self.tokenizer(
            tok_input,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            add_special_tokens=add_special_tokens,
            return_tensors=return_tensors,
        )
        data = dict(encoded)
        if pixel_values is not None and image_grid_hw is not None:
            data["pixel_values"] = pixel_values
            data["image_grid_hw"] = image_grid_hw
        return BatchFeature(data=data, tensor_type=return_tensors)

    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]] | list[list[dict[str, Any]]],
        chat_template: str | None = None,
        add_generation_prompt: bool = False,
        tokenize: bool = False,
        padding: bool | str = False,
        truncation: bool = False,
        max_length: int | None = None,
        return_tensors: str | None = None,
        return_dict: bool = False,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> Any:
        is_batched = bool(conversation) and isinstance(conversation[0], list | tuple)
        conversations = list(conversation) if is_batched else [conversation]

        rendered_texts: list[str] = []
        all_images: list[Any] = []
        use_jinja = chat_template is not None or getattr(self.tokenizer, "chat_template", None) is not None

        if use_jinja:
            template_kwargs = dict(kwargs)
            if chat_template is not None:
                template_kwargs["chat_template"] = chat_template
            if tools is not None:
                template_kwargs["tools"] = tools
            for conv in conversations:
                clean_conv, conv_images = _extract_images_and_clean_messages(list(conv))
                rendered = self.tokenizer.apply_chat_template(
                    clean_conv,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                    **template_kwargs,
                )
                rendered_texts.append(rendered)
                all_images.extend(conv_images)
        else:
            enable_thinking = kwargs.get("enable_thinking", kwargs.get("thinking", True))
            thinking_mode = "thinking" if enable_thinking else "chat"
            drop_thinking = bool(kwargs.get("drop_thinking", True))
            reasoning_effort = kwargs.get("reasoning_effort")
            for conv in conversations:
                rendered, mm = encode_v41_messages(
                    list(conv),
                    tools=tools,
                    thinking_mode=thinking_mode,
                    drop_thinking=drop_thinking,
                    add_bos_token=True,
                    add_generation_prompt=add_generation_prompt,
                    reasoning_effort=reasoning_effort,
                    return_multi_modal_data=True,
                )
                rendered_texts.append(rendered)
                all_images.extend(mm["images"])

        if not tokenize:
            return rendered_texts if is_batched else rendered_texts[0]

        batch_text: str | list[str] = rendered_texts if is_batched else rendered_texts[0]
        if return_dict:
            return self(
                text=rendered_texts if (is_batched or return_tensors is not None) else rendered_texts[0],
                images=all_images or None,
                padding=padding,
                truncation=truncation,
                max_length=max_length,
                add_special_tokens=False,
                return_tensors=return_tensors,
            )

        out = self(
            text=batch_text,
            images=all_images or None,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            add_special_tokens=False,
            return_tensors=return_tensors,
        )
        return out["input_ids"]

    def batch_decode(self, *args: Any, **kwargs: Any):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args: Any, **kwargs: Any):
        return self.tokenizer.decode(*args, **kwargs)


# =============================================================================
# Continuous Token builders (mirroring verl/utils/tokenizer/deepseek.py)
# =============================================================================


class DeepSeekV41ContinuousTokenBuilder(ContinuousTokenBuilder):
    """DeepSeek-V4.1 turn boundary handling, rendered by :func:`encode_v41_messages`.

    Mirrors :class:`verl.utils.tokenizer.deepseek.DeepSeekV4ContinuousTokenBuilder`:
    renders directly through :func:`encode_v41_messages` (V4.1 DSML tag names,
    numeric reasoning effort, mid-conversation ``<｜System｜>`` messages, and
    merged tool results) rather than diffing two ``apply_chat_template`` renders.

    Assistant turns end with ``<｜end▁of▁sentence｜>``, so that token is inserted
    when generation stopped before emitting it.
    """

    def __init__(self, tokenizer: Any, **kwargs: Any):
        super().__init__(tokenizer, **kwargs)
        self._eos_id = require_token_id(tokenizer, EOS_TOKEN)
        template_kwargs = self.chat_template_kwargs
        thinking_mode = template_kwargs.get("thinking_mode")
        if thinking_mode is not None:
            if thinking_mode not in ("chat", "thinking"):
                raise ValueError(f"Invalid thinking_mode {thinking_mode!r}; expected 'chat' or 'thinking'.")
            self._thinking_mode = thinking_mode
        else:
            enable_thinking = template_kwargs.get("enable_thinking", template_kwargs.get("thinking", False))
            self._thinking_mode = "thinking" if enable_thinking else "chat"
        self._drop_thinking = bool(template_kwargs.get("drop_thinking", True))
        self._reasoning_effort = template_kwargs.get("reasoning_effort")
        if self._reasoning_effort == "none":
            self._thinking_mode, self._reasoning_effort = "chat", None

    def build_initial_tokens(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        audios: list[Any] | None = None,
        mm_inputs_out: dict[str, Any] | None = None,
    ) -> list[int]:
        del images, videos, audios, mm_inputs_out
        return self._encode(messages, tools=tools, context=None, add_bos_token=True)

    def tokenize_context_incremental_messages(
        self,
        previous_messages: list[dict[str, Any]],
        updated_messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        self._assert_append_only(previous_messages, updated_messages)
        appended_messages = updated_messages[len(previous_messages) :]
        if not appended_messages:
            return []
        if appended_messages[-1].get("role") == "assistant":
            raise ValueError("Continuous Token context incremental messages cannot end with assistant")
        self._assert_prefix_is_stable(previous_messages, tools=tools)
        return self._encode(
            appended_messages,
            tools=tools,
            context=previous_messages,
            add_bos_token=False,
        )

    def _encode(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        context: list[dict[str, Any]] | None,
        add_bos_token: bool,
    ) -> list[int]:
        text = encode_v41_messages(
            messages,
            tools=tools,
            context=context,
            thinking_mode=self._thinking_mode,
            drop_thinking=self._drop_thinking,
            add_bos_token=add_bos_token,
            add_generation_prompt=True,
            reasoning_effort=self._reasoning_effort,
            return_multi_modal_data=False,
        )
        return normalize_token_ids(self.tokenizer.encode(text, add_special_tokens=False))

    def _assert_prefix_is_stable(
        self,
        previous_messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
    ) -> None:
        if not (self._thinking_mode == "thinking" and self._drop_thinking):
            return
        if tools or any(message.get("tools") for message in previous_messages):
            return
        if any(message.get("role") == "assistant" for message in previous_messages):
            raise ValueError(
                "DeepSeek-V4.1 Continuous Token cannot append after an assistant turn when thinking is "
                "enabled and drop_thinking is on, because dropping reasoning would rewrite the "
                "committed prefix. Pass tools, or set drop_thinking=False in chat_template_kwargs."
            )

    def _merge_context_token_ids(
        self,
        runtime_token_ids: list[int],
        appended_token_ids: list[int],
        *,
        previous_messages: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> MergeResult:
        del kwargs
        prefix = list(runtime_token_ids)
        inserted_token_ids: list[int] = []
        previous_role = previous_messages[-1].get("role") if previous_messages else None
        # EOS closes an assistant turn; user/tool runs flow directly into the next assistant turn.
        if appended_token_ids and previous_role == "assistant" and prefix[-1:] != [self._eos_id]:
            prefix.append(self._eos_id)
            inserted_token_ids.append(self._eos_id)
        return MergeResult(
            token_ids=prefix + list(appended_token_ids),
            appended_token_count=len(appended_token_ids),
            kind="context",
            inserted_token_ids=inserted_token_ids,
        )


class DeepSeekV41VLContinuousTokenBuilder(DeepSeekV41ContinuousTokenBuilder):
    """DeepSeek-V4.1 multimodal Continuous Token builder backed by :class:`DeepseekV41Processor`.

    Renders prompts via :func:`encode_v41_messages` and expands ``<｜deepseek_image｜>``
    spans via :class:`DeepseekV41Processor` (matching ``inference/generate.py`` and
    ``inference/image_processor.py:prepare_vl_inputs``). Incremental context turns
    encode only the newly appended messages and their images so earlier images are
    never reprocessed.
    """

    def __init__(
        self,
        tokenizer: Any,
        processor: Any,
        *,
        mm_processor_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ):
        super().__init__(tokenizer, **kwargs)
        self.processor = processor
        self.mm_processor_kwargs = mm_processor_kwargs or {}

    @classmethod
    def supports_multimodal(cls) -> bool:
        return True

    def _render_v41_with_images(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        context: list[dict[str, Any]] | None,
        add_bos_token: bool,
        images: list[Any] | None = None,
        mm_inputs_out: dict[str, Any] | None = None,
    ) -> list[int]:
        prompt, mm_data = encode_v41_messages(
            messages,
            tools=tools,
            context=context,
            thinking_mode=self._thinking_mode,
            drop_thinking=self._drop_thinking,
            add_bos_token=add_bos_token,
            add_generation_prompt=True,
            reasoning_effort=self._reasoning_effort,
            return_multi_modal_data=True,
        )
        resolved_images = list(images) if images is not None else mm_data["images"]
        if not resolved_images and mm_inputs_out is None:
            return normalize_token_ids(self.tokenizer.encode(prompt, add_special_tokens=False))

        return_tensors = "pt" if mm_inputs_out is not None else None
        out = self.processor(
            text=prompt,
            images=resolved_images or None,
            add_special_tokens=False,
            return_tensors=return_tensors,
        )
        if mm_inputs_out is not None:
            mm_inputs_out.update({k: v for k, v in out.items() if k != "input_ids"})
        return normalize_token_ids(out["input_ids"])

    @staticmethod
    def _bind_images_to_messages(
        messages: list[dict[str, Any]],
        images: list[Any],
    ) -> list[dict[str, Any]]:
        bound = list(messages)
        img_idx = 0
        for msg_idx, message in enumerate(messages):
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for blk_idx, block in enumerate(content):
                if isinstance(block, dict) and block.get("type") in ("image", "image_url"):
                    if img_idx >= len(images):
                        raise ValueError("Continuous Token image data must align with message blocks")
                    if bound[msg_idx] is message:
                        bound[msg_idx] = {**message, "content": list(content)}
                    bound[msg_idx]["content"][blk_idx] = {**block, "image": images[img_idx]}
                    img_idx += 1
        if img_idx != len(images):
            raise ValueError("Continuous Token image data must align with message blocks")
        return bound

    def build_initial_tokens(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        audios: list[Any] | None = None,
        mm_inputs_out: dict[str, Any] | None = None,
    ) -> list[int]:
        if videos:
            raise ValueError("DeepSeek-V4.1 does not support video inputs.")
        if audios:
            raise ValueError("DeepSeek-V4.1 does not support audio inputs.")
        return self._render_v41_with_images(
            messages,
            tools=tools,
            context=None,
            add_bos_token=True,
            images=images,
            mm_inputs_out=mm_inputs_out,
        )

    def merge_context_tokens(
        self,
        previous_messages: list[dict[str, Any]],
        updated_messages: list[dict[str, Any]],
        runtime_token_ids: list[int],
        *,
        tools: list[dict[str, Any]] | None = None,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        audios: list[Any] | None = None,
    ) -> MergeResult:
        if videos:
            raise ValueError("DeepSeek-V4.1 does not support video inputs.")
        if audios:
            raise ValueError("DeepSeek-V4.1 does not support audio inputs.")
        self._assert_append_only(previous_messages, updated_messages)
        bound_updated = (
            self._bind_images_to_messages(updated_messages, images) if images is not None else list(updated_messages)
        )
        bound_previous = bound_updated[: len(previous_messages)]
        appended_messages = bound_updated[len(previous_messages) :]
        if not appended_messages:
            return MergeResult(token_ids=list(runtime_token_ids), appended_token_count=0, kind="context")
        if appended_messages[-1].get("role") == "assistant":
            raise ValueError("Continuous Token context incremental messages cannot end with assistant")
        self._assert_prefix_is_stable(bound_previous, tools=tools)

        appended_ids = self._render_v41_with_images(
            appended_messages,
            tools=tools,
            context=bound_previous,
            add_bos_token=False,
            images=None,
            mm_inputs_out=None,
        )
        return self._merge_context_token_ids(
            runtime_token_ids,
            appended_ids,
            previous_messages=bound_previous,
            appended_messages=appended_messages,
        )


__all__ = [
    "ASSISTANT_TOKEN",
    "BOS_TOKEN",
    "DEFAULT_IMAGE_TOKEN_ID",
    "DEFAULT_REASONING_EFFORT",
    "DSML_TOKEN",
    "EOS_TOKEN",
    "IMAGE",
    "IMAGE_END",
    "IMAGE_NEW_LINE",
    "IMAGE_PLACEHOLDER",
    "IMAGE_START",
    "ImageInput",
    "LATEST_REMINDER_TOKEN",
    "REASONING_EFFORT_MAPPINGS",
    "SYSTEM_TOKEN",
    "TASK_TOKENS",
    "TEXT",
    "THINK_END_TOKEN",
    "THINK_START_TOKEN",
    "USER_TOKEN",
    "DeepSeekV41ContinuousTokenBuilder",
    "DeepSeekV41VLContinuousTokenBuilder",
    "DeepseekV41ImageProcessor",
    "DeepseekV41Processor",
    "encode_v41_messages",
    "image_token_types",
    "llm_grid",
    "load_pil_image",
    "merge_tool_messages",
    "num_image_tokens",
    "plan_image_grid",
    "safe_resize",
    "solve_resize_ratio",
    "sort_tool_results_by_call_order",
]
