# Copyright 2026 Huawei Technologies Co., Ltd.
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

"""DeepSeek-V4.1 image preprocessing (vendored from the official release).

An image becomes a `n_vit_h x n_vit_w` patch grid for the ViT and a `n_llm_h x n_llm_w` token grid
after the 3x3 aligner downsample, which the LLM sees as

    [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]

Every one of those positions carries `image_token_id` in `input_ids`; only the token type tells them
apart. The IMAGE slots are filled with aligner rows in reading order.

The preprocessing core is from the official DeepSeek-V4.1-Flash
``inference/image_processor.py`` (MD5 f75d9d4d93984f4e50aedfb9a4663a1f).
Differences from that file are limited to integration adapters:

* ``IMAGE_PLACEHOLDER`` is defined locally (the official module imports it from
  ``encoding``).
* ``load_image_bytes`` also accepts in-memory ``PIL.Image``/``str``/``bytes``
  inputs and normalizes them to the official record-dict format.
* ``VisionConfig``/``vision_config_from_hf_config``/``build_vision_config`` at
  the end build the ``args`` object from a checkpoint ``config.json`` instead of
  the official ``ModelArgs`` loader.
"""

import base64
import io
import math
from dataclasses import dataclass
from urllib.request import urlopen

import numpy as np
import torch
from PIL import Image, ImageOps

TEXT = -1
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)
IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"


@dataclass
class ImageInput:
    start: int
    patches: torch.Tensor
    n_vit_h: int
    n_vit_w: int
    types: torch.Tensor


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_height: int, best_width: int, patch_size: int, downsample_ratio: int):
    """Token grid the aligner produces from a patch grid of this pixel size."""
    return math.ceil((best_height // patch_size) / downsample_ratio), math.ceil(
        (best_width // patch_size) / downsample_ratio
    )


def solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token):
    """Largest aspect-preserving pixel size whose token grid still fits in max_n_token."""
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:  # very tall: collapse to a single column
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:  # very wide: collapse to a single row
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return math.floor(height * beta / patch_size) * patch_size, math.floor(width * beta / patch_size) * patch_size


def safe_resize(height, width, best_height, best_width, patch_size, downsample_ratio, max_n_token):
    """Shrink the pixel size until the image costs at most max_n_token LLM tokens."""
    n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token)
        n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
        assert num_image_tokens(n_llm_h, n_llm_w) <= max_n_token
    return n_llm_h, n_llm_w, best_height, best_width


def load_image_bytes(record) -> bytes:
    """Load image bytes from raw/base64 data, an Anthropic source, URL, or path.

    Also accepts an in-memory ``PIL.Image``, bare URL/path string, or raw bytes
    as passed by verl's dataset/processor layer.
    """
    if isinstance(record, Image.Image):
        image_buffer = io.BytesIO()
        record.save(image_buffer, format="PNG")
        record = {"data": image_buffer.getvalue()}
    elif isinstance(record, str):
        record = {"url": record}
    elif isinstance(record, bytes):
        record = {"data": record}
    data = record.get("data")
    if isinstance(data, bytes):
        return data
    if isinstance(data, str):
        return base64.b64decode(data)

    source = record.get("source")
    if isinstance(source, dict):
        if source.get("data") is not None:
            return base64.b64decode(source["data"])
        if source.get("url"):
            return load_image_bytes({"url": source["url"]})

    url = record.get("url")
    if isinstance(url, str) and url:
        if url.startswith("data:"):
            header, _, payload = url.partition(",")
            if ";base64" not in header:
                raise ValueError(f"Unsupported data URL encoding: {header}")
            return base64.b64decode(payload)
        if url.startswith(("http://", "https://")):
            with urlopen(url, timeout=30) as response:
                return response.read()
        with open(url, "rb") as file:
            return file.read()

    raise ValueError(f"Cannot load image from record: {list(record.keys())}")


def plan_image_grid(width: int, height: int, args):
    """Resize plan for an image of the given original size; a pure function of its arguments."""
    p = args.vision_patch_size
    if args.vision_max_wh_ratio is not None and width > height * args.vision_max_wh_ratio:
        width = height * args.vision_max_wh_ratio
    if 0 < width * height < args.vision_min_pixels:
        ratio = (args.vision_min_pixels / (width * height)) ** 0.5
        width = int(width * ratio)
        height = int(height * ratio)
    best_width = math.ceil(width / p) * p
    best_height = math.ceil(height / p) * p
    return safe_resize(height, width, best_height, best_width, p, args.vision_downsample_ratio, args.vision_max_n_token)


def load_image(record, args):
    """Load and transform one image record into ViT patches."""
    p = args.vision_patch_size
    with Image.open(io.BytesIO(load_image_bytes(record))) as source:
        image = source.convert("RGB")
    n_llm_h, n_llm_w, best_height, best_width = plan_image_grid(image.width, image.height, args)
    n_vit_h, n_vit_w = best_height // p, best_width // p
    if args.vision_max_wh_ratio is not None and image.width >= args.vision_max_wh_ratio * image.height:
        image = image.resize((best_width, best_height))
    else:
        image = ImageOps.pad(image, (best_width, best_height), color=(127, 127, 127))
    x = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255
    x = ((x - 0.5) / 0.5).to(torch.bfloat16)
    patches = x.reshape(3, n_vit_h, p, n_vit_w, p).permute(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3, p, p)
    return patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w


def image_token_types(n_llm_h: int, n_llm_w: int) -> torch.Tensor:
    """Default layout: the aligner grid in reading order, one IMAGE_NEW_LINE per row."""
    types = [IMAGE_START]
    types += ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h
    types.append(IMAGE_END)
    return torch.tensor(types, dtype=torch.int64)


def prepare_vl_inputs(prompt, images, tokenizer, args):
    """Tokenize `prompt`, expanding each image placeholder token into its image span.

    Returns (tokens, token_types, image_inputs). Image-span positions carry `args.image_token_id` in
    `tokens` and are distinguished only by `token_types` (TEXT elsewhere). `image_inputs` is None when
    the prompt has no images."""
    # The placeholder is spelled differently across tokenizer revisions, so the id comes from the
    # config; only cross-check it when this tokenizer does know the training-time spelling.
    image_token_id = args.image_token_id
    placeholder_id = tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
    if placeholder_id is not None and placeholder_id != tokenizer.unk_token_id:
        assert placeholder_id == image_token_id, (placeholder_id, image_token_id)
    prompt_tokens = tokenizer.encode(prompt)
    num_placeholders = sum(token == image_token_id for token in prompt_tokens)
    if num_placeholders != len(images):
        raise ValueError(f"Found {num_placeholders} image tokens but got {len(images)} images")
    if num_placeholders and not args.vision_enabled:
        raise ValueError("The model config has no vision tower (vision_n_layers == 0) but the prompt contains images")

    tokens, token_types, image_inputs = [], [], []
    image_iter = iter(images)
    for tok in prompt_tokens:
        if tok != image_token_id:
            tokens.append(tok)
            token_types.append(TEXT)
            continue
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = load_image(next(image_iter), args)
        types = image_token_types(n_llm_h, n_llm_w)
        image_inputs.append(ImageInput(len(tokens), patches, n_vit_h, n_vit_w, types))
        tokens += [image_token_id] * types.numel()
        token_types += types.tolist()
    return tokens, token_types, image_inputs or None


@dataclass(frozen=True)
class VisionConfig:
    """Vision-side subset of DeepSeek-V4.1 ``config.json`` used by image preprocessing.

    Field names follow the reference ``ModelArgs`` convention so the vendored
    preprocessing functions above keep working unchanged.
    """

    vision_enabled: bool
    image_token_id: int
    vision_patch_size: int
    vision_downsample_ratio: int
    vision_max_n_token: int
    vision_min_pixels: int
    vision_max_wh_ratio: float | None
    vision_n_layers: int = 0
    vision_dim: int = 0
    vision_n_heads: int = 0
    vision_inter_dim: int = 0
    vision_rope_theta: float = 10000.0


def vision_config_from_hf_config(config: dict, *, vision_n_layers: int | None = None) -> VisionConfig:
    """Build a :class:`VisionConfig` from the checkpoint ``config.json`` mapping.

    The mapping mirrors FSDPTurbo ``adapter._model_args_kwargs_from_hf_config``:
    ``vision_config.*`` uses HuggingFace field names and the image token id lives at
    the config root. ``vision_n_layers`` defaults to the config value so
    ``vision_enabled`` stays consistent with the trainer (``> 0`` enables vision).
    """
    vision = config.get("vision_config") or {}
    if vision_n_layers is None:
        vision_n_layers = int(vision.get("num_hidden_layers", 0))
    return VisionConfig(
        vision_enabled=vision_n_layers > 0,
        image_token_id=int(config.get("image_token_id", 129264)),
        vision_patch_size=int(vision.get("patch_size", 14)),
        vision_downsample_ratio=int(vision.get("downsample_ratio", 3)),
        vision_max_n_token=int(vision.get("max_image_tokens", vision.get("max_num_tokens", 1024))),
        vision_min_pixels=int(vision.get("min_pixels", 544 * 544)),
        vision_max_wh_ratio=vision.get("max_wh_ratio"),
        vision_n_layers=vision_n_layers,
        vision_dim=int(vision.get("hidden_size", 0)),
        vision_n_heads=int(vision.get("num_attention_heads", 0)),
        vision_inter_dim=int(vision.get("intermediate_size", 0)),
        vision_rope_theta=float(vision.get("rope_theta", 10000.0)),
    )


def build_vision_config(model_path: str) -> VisionConfig:
    """Read ``<model_path>/config.json`` and build the vision preprocessing config."""
    import json
    import os

    config_file = os.path.join(model_path, "config.json")
    if not os.path.isfile(config_file):
        raise FileNotFoundError(f"DeepSeek-V4.1 config.json not found: {config_file}")
    with open(config_file, encoding="utf-8") as handle:
        return vision_config_from_hf_config(json.load(handle))


__all__ = [
    "IMAGE",
    "IMAGE_END",
    "IMAGE_NEW_LINE",
    "IMAGE_PLACEHOLDER",
    "IMAGE_START",
    "ImageInput",
    "TEXT",
    "VisionConfig",
    "build_vision_config",
    "image_token_types",
    "load_image",
    "prepare_vl_inputs",
    "vision_config_from_hf_config",
]
