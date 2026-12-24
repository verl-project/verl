# Copyright 2026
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

"""CPU tests for the verl-owned DeepSeek-V4.1 image preprocessing.

These tests are intentionally independent of FSDPTurbo: the preprocessing module
must import and run on a node where the training engine package is absent.
"""

from __future__ import annotations

import pytest
from PIL import Image

from verl.utils.tokenizer.deepseek_v41_image_processor import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    IMAGE_PLACEHOLDER,
    TEXT,
    VisionConfig,
    image_token_types,
    prepare_vl_inputs,
    vision_config_from_hf_config,
)


class _FakeTokenizer:
    """Minimal tokenizer: the image placeholder maps to a dedicated id."""

    def __init__(self, image_token_id: int = 129264):
        self.image_token_id = image_token_id
        self.unk_token_id = 0

    def convert_tokens_to_ids(self, token: str):
        return self.image_token_id if token == IMAGE_PLACEHOLDER else None

    def encode(self, text: str):
        # Text is mapped to small ids; the placeholder becomes image_token_id.
        if IMAGE_PLACEHOLDER not in text:
            return [1] * max(1, len(text))
        before, _, after = text.partition(IMAGE_PLACEHOLDER)
        return [1] * len(before) + [self.image_token_id] + [1] * len(after)


def _vision_config(**overrides):
    base = dict(
        vision_enabled=True,
        image_token_id=129264,
        vision_patch_size=14,
        vision_downsample_ratio=3,
        vision_max_n_token=1024,
        vision_min_pixels=544 * 544,
        vision_max_wh_ratio=None,
    )
    base.update(overrides)
    return VisionConfig(**base)


def test_image_token_types_layout():
    types = image_token_types(2, 3)
    # START + (IMAGE * 3 + NEW_LINE) * 2 + END
    expected = [IMAGE_START] + [IMAGE] * 3 + [IMAGE_NEW_LINE] + [IMAGE] * 3 + [IMAGE_NEW_LINE] + [IMAGE_END]
    assert types.tolist() == expected
    assert types.numel() == 10  # 2 delimiters + 2 rows x (3 patches + 1 newline)


def test_prepare_vl_inputs_text_only_is_all_text_types():
    tokenizer = _FakeTokenizer()
    tokens, token_types, image_inputs = prepare_vl_inputs("hello world", [], tokenizer, _vision_config())
    assert image_inputs is None
    # Every position is TEXT (-1): this is what pure-text samples of a VL run
    # must emit so mixed text/image batches keep one token_types row per sample.
    assert token_types == [TEXT] * len(tokens)


def test_prepare_vl_inputs_expands_placeholder():
    tokenizer = _FakeTokenizer()
    image = Image.new("RGB", (64, 64), color=(127, 127, 127))
    prompt = "look" + IMAGE_PLACEHOLDER + "describe"
    tokens, token_types, image_inputs = prepare_vl_inputs(prompt, [image], tokenizer, _vision_config())
    assert image_inputs is not None and len(image_inputs) == 1
    record = image_inputs[0]
    span = int(record.types.numel())
    # Image span replaces exactly one placeholder token.
    assert len(tokens) == len(token_types)
    assert tokens.count(tokenizer.image_token_id) == span
    assert token_types[: record.start] == [TEXT] * record.start
    assert token_types[record.start : record.start + span] == record.types.tolist()
    assert all(t == TEXT for t in token_types[record.start + span :])
    # The span layout is internally consistent: one delimiter pair plus the
    # patch grid with row separators.
    assert span == record.types.numel()
    assert record.types[0].item() == IMAGE_START and record.types[-1].item() == IMAGE_END
    assert record.n_vit_h > 0 and record.n_vit_w > 0


def test_prepare_vl_inputs_rejects_placeholder_count_mismatch():
    tokenizer = _FakeTokenizer()
    image = Image.new("RGB", (64, 64))
    with pytest.raises(ValueError, match="image tokens"):
        prepare_vl_inputs("no placeholder", [image], tokenizer, _vision_config())
    with pytest.raises(ValueError, match="image tokens"):
        prepare_vl_inputs(IMAGE_PLACEHOLDER, [], tokenizer, _vision_config())


def test_vision_config_from_hf_config_matches_reference_defaults():
    config = {
        "model_type": "deepseek_v41",
        "image_token_id": 129264,
        "vision_config": {
            "num_hidden_layers": 32,
            "hidden_size": 1024,
            "num_attention_heads": 16,
            "intermediate_size": 2816,
            "patch_size": 14,
            "rope_theta": 10000,
            "downsample_ratio": 3,
            "max_image_tokens": 1024,
            "min_pixels": 295936,
            "max_wh_ratio": None,
        },
    }
    vision = vision_config_from_hf_config(config)
    assert vision.vision_enabled
    assert vision.image_token_id == 129264
    assert vision.vision_n_layers == 32
    assert vision.vision_dim == 1024
    assert vision.vision_n_heads == 16
    assert vision.vision_inter_dim == 2816
    assert vision.vision_patch_size == 14
    assert vision.vision_rope_theta == 10000.0
    assert vision.vision_downsample_ratio == 3
    assert vision.vision_max_n_token == 1024
    assert vision.vision_min_pixels == 295936
    assert vision.vision_max_wh_ratio is None


def test_vision_config_disabled_without_vision_section():
    vision = vision_config_from_hf_config({"model_type": "deepseek_v41"})
    assert not vision.vision_enabled
    assert vision.image_token_id == 129264
