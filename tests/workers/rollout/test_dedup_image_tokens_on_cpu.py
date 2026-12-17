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

from verl.workers.rollout.utils import dedup_image_tokens

START, END, IMAGE_PAD, VIDEO_PAD = 151652, 151653, 151655, 151656
BOI, IMAGE, EOI = 255999, 258880, 258882
DSV41_IMAGE = 129264


class Qwen2_5_VLProcessor(SimpleNamespace):
    """Stands in for transformers' Qwen2_5_VLProcessor, which the dedup matches by class name."""


class Gemma4Processor(SimpleNamespace):
    """Stands in for transformers' Gemma4Processor, which the dedup matches by class name."""


class DeepseekV41Processor(SimpleNamespace):
    """Stands in for verl's DeepseekV41Processor, which the dedup matches by class name."""


class Step5Processor(SimpleNamespace):
    """Stand in for FSDPTurbo's Step5Processor without importing the backend."""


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


def test_deepseek_v41_image_pads_collapse_to_one_pad():
    processor = DeepseekV41Processor(image_token_id=DSV41_IMAGE)
    text_only = [0, 1, 10, 11]
    assert dedup_image_tokens(text_only, processor, image_count=0) == text_only

    single_image = [0, 1] + [DSV41_IMAGE] * 198 + [10, 11]
    assert dedup_image_tokens(single_image, processor) == [0, 1, DSV41_IMAGE, 10, 11]
    assert dedup_image_tokens(single_image, processor, image_count=1) == [0, 1, DSV41_IMAGE, 10, 11]

    separated_multi_image = [0] + [DSV41_IMAGE] * 4 + [10] + [DSV41_IMAGE] * 3 + [11]
    assert dedup_image_tokens(separated_multi_image, processor, image_count=2) == [0, DSV41_IMAGE, 10, DSV41_IMAGE, 11]

    # DeepSeek-V4.1 has no image boundary tokens, so adjacent images without separating
    # tokens collapse into a single placeholder and fail fast when image_count is provided.
    adjacent_multi_image = [0] + [DSV41_IMAGE] * 7 + [11]
    with pytest.raises(ValueError, match="Prompt has 1 image placeholders but received 2 images"):
        dedup_image_tokens(adjacent_multi_image, processor, image_count=2)


def test_step5_image_blocks_are_collapsed_only_for_image_requests():
    expanded = [1] + image_block(3) + image_block(2) + [2]
    compact = [1, IMAGE, IMAGE, 2]
    processor = Step5Processor(image_token_id=IMAGE, collapse_image_tokens=lambda ids: compact)
    assert dedup_image_tokens(expanded, processor, image_count=2) == compact
    assert dedup_image_tokens(expanded, processor, image_count=0) == expanded
    assert dedup_image_tokens(expanded, processor) == expanded
    assert dedup_image_tokens(expanded, processor, preserve_image_boundaries=True) == expanded
    with pytest.raises(ValueError, match="2 image placeholders but received 1"):
        dedup_image_tokens(expanded, processor, image_count=1)


def test_unknown_processor_cannot_opt_in_by_method_name():
    processor = SimpleNamespace(image_token_id=IMAGE, collapse_image_tokens=lambda ids: [IMAGE])
    with pytest.raises(NotImplementedError, match="SimpleNamespace"):
        dedup_image_tokens(image_block(3), processor, image_count=1)


def test_other_processors_are_untouched():
    prompt_ids = [1] + image_block(3) + [2]

    assert dedup_image_tokens(prompt_ids, make_gemma4_processor(SimpleNamespace)) == prompt_ids
    assert dedup_image_tokens(prompt_ids, make_gemma4_processor(SimpleNamespace), image_count=0) == prompt_ids
    assert dedup_image_tokens(prompt_ids, None) == prompt_ids
    assert dedup_image_tokens(prompt_ids, None, image_count=0) == prompt_ids


def test_unadapted_processor_raises_on_multimodal_request():
    prompt_ids = [1, 2, 3]

    with pytest.raises(NotImplementedError, match="SimpleNamespace"):
        dedup_image_tokens(prompt_ids, SimpleNamespace(), image_count=1)
    with pytest.raises(NotImplementedError, match="NoneType"):
        dedup_image_tokens(prompt_ids, None, image_count=1)
