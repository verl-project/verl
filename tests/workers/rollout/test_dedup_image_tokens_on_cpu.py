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

from types import SimpleNamespace

import pytest

from verl.utils.tokenizer import collapse_vision_tokens
from verl.workers.rollout.utils import dedup_image_tokens, prepare_rollout_prompt_ids

START, END, IMAGE_PAD, VIDEO_PAD = 151652, 151653, 151655, 151656
BOI, IMAGE, EOI = 255999, 258880, 258882


class Qwen2_5_VLProcessor(SimpleNamespace):
    """Stand in for the Hugging Face processor without loading a checkpoint."""


class Gemma4Processor(SimpleNamespace):
    """Stands in for transformers' Gemma4Processor, which the dedup matches by class name."""


def make_gemma4_processor(cls=Gemma4Processor):
    tokenizer = SimpleNamespace(convert_tokens_to_ids={"<|image>": BOI, "<image|>": EOI}.get)
    return cls(tokenizer=tokenizer, image_token_id=IMAGE, boi_token="<|image>", eoi_token="<image|>")


def image_block(num_soft_tokens: int) -> list[int]:
    return [BOI] + [IMAGE] * num_soft_tokens + [EOI]


def test_qwen_image_and_video_pads_collapse_to_one_pad():
    processor = Qwen2_5_VLProcessor(image_token_id=IMAGE_PAD, video_token_id=VIDEO_PAD)
    prompt_ids = [1, START, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, END, START, VIDEO_PAD, VIDEO_PAD, END, 2]

    assert dedup_image_tokens(prompt_ids, processor) == [1, START, IMAGE_PAD, END, START, VIDEO_PAD, END, 2]
    mixed = [IMAGE_PAD, IMAGE_PAD, VIDEO_PAD, VIDEO_PAD, 7, 7]
    assert dedup_image_tokens(mixed, processor) == [IMAGE_PAD, VIDEO_PAD, 7, 7]


def test_processor_subclass_with_string_tokens_preserves_boundaries():
    class CustomProcessor(Qwen2_5_VLProcessor):
        pass

    tokenizer = SimpleNamespace(convert_tokens_to_ids={"<image>": IMAGE_PAD, "<video>": VIDEO_PAD}.get)
    processor = CustomProcessor(tokenizer=tokenizer, image_token="<image>", video_token="<video>")
    ids = [1, IMAGE_PAD, IMAGE_PAD, VIDEO_PAD, VIDEO_PAD, END, START, IMAGE_PAD, 7, 7]
    assert dedup_image_tokens(ids, processor) == [1, IMAGE_PAD, VIDEO_PAD, END, START, IMAGE_PAD, 7, 7]


def test_custom_processor_uses_registered_hf_family(monkeypatch):
    from transformers.models.auto.processing_auto import PROCESSOR_MAPPING_NAMES

    monkeypatch.setitem(PROCESSOR_MAPPING_NAMES, "custom_vl", "Qwen3VLProcessor")
    processor = SimpleNamespace(config=SimpleNamespace(model_type="custom_vl"), image_token_id=IMAGE_PAD)
    assert dedup_image_tokens([START, IMAGE_PAD, IMAGE_PAD, END], processor) == [START, IMAGE_PAD, END]


def test_collapse_image_only_processor_does_not_opt_it_into_rollout_dedup():
    processor = SimpleNamespace(image_token_id=IMAGE_PAD)
    ids = [IMAGE_PAD, IMAGE_PAD, VIDEO_PAD, VIDEO_PAD]
    assert collapse_vision_tokens(ids, processor) == [IMAGE_PAD, VIDEO_PAD, VIDEO_PAD]
    assert dedup_image_tokens(ids, processor) == ids
    assert collapse_vision_tokens([], processor) == []
    assert collapse_vision_tokens(ids, None) == ids


def test_each_gemma4_image_block_collapses_to_one_image_token():
    prompt_ids = [1, 2] + image_block(256) + image_block(256) + [3]

    assert dedup_image_tokens(prompt_ids, make_gemma4_processor()) == [1, 2, IMAGE, IMAGE, 3]


def test_sglang_preserves_gemma4_boundaries_for_each_image():
    trajectory = [1] + image_block(3) + image_block(2) + [7, 7]
    compact = dedup_image_tokens(trajectory, make_gemma4_processor(), preserve_image_boundaries=True)
    assert compact == [1, BOI, IMAGE, EOI, BOI, IMAGE, EOI, 7, 7]

    widths = iter([3, 2])
    expanded = [token for token in compact for _ in range(next(widths) if token == IMAGE else 1)]
    assert expanded == trajectory


def test_processor_hook_receives_expanded_prompt_and_preserves_adjacent_images():
    expanded = [START, IMAGE_PAD, IMAGE_PAD, END] * 2

    def prepare(ids):
        assert ids == expanded
        return [IMAGE_PAD, IMAGE_PAD]

    processor = Qwen2_5_VLProcessor(
        image_token_id=IMAGE_PAD, video_token_id=VIDEO_PAD, prepare_rollout_prompt_ids=prepare
    )
    assert prepare_rollout_prompt_ids(expanded, processor, has_media=True) == [IMAGE_PAD, IMAGE_PAD]


def test_invalid_media_block_is_not_silently_reinterpreted():
    def prepare(ids):
        raise ValueError("Incomplete media block")

    processor = SimpleNamespace(prepare_rollout_prompt_ids=prepare)
    ids = [START, IMAGE_PAD, IMAGE_PAD]
    with pytest.raises(ValueError, match="Incomplete media block"):
        prepare_rollout_prompt_ids(ids, processor, has_media=True)
    assert prepare_rollout_prompt_ids(ids, processor, has_media=False) == ids


def test_other_processors_are_untouched():
    prompt_ids = [1] + image_block(3) + [2]

    assert dedup_image_tokens(prompt_ids, make_gemma4_processor(SimpleNamespace)) == prompt_ids
    assert dedup_image_tokens(prompt_ids, None) == prompt_ids
