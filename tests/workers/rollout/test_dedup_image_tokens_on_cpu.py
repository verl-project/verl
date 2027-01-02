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
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from verl.utils.tokenizer.deepseek import expand_image_tokens
from verl.utils.tokenizer.deepseek_v41 import (
    EOS_TOKEN,
    IMAGE_PLACEHOLDER,
    DeepseekV41ImageProcessor,
    DeepseekV41Processor,
    DeepSeekV41VLContinuousTokenBuilder,
)
from verl.workers.rollout.utils import dedup_image_tokens

START, END, IMAGE_PAD, VIDEO_PAD = 151652, 151653, 151655, 151656
BOI, IMAGE, EOI = 255999, 258880, 258882
DSV41_IMAGE = 129264


class Qwen2_5_VLProcessor(SimpleNamespace):
    """Stands in for transformers' Qwen2_5_VLProcessor, which the dedup matches by class name."""


class Glm5NextProcessor(SimpleNamespace):
    """Stands in for the GLM-5.3-Flash processor."""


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


def test_glm_collapses_repeated_pads_and_keeps_distinct_adjacent_pads():
    processor = Glm5NextProcessor(image_token_id=IMAGE_PAD, video_token_id=VIDEO_PAD)
    prompt_ids = [1, START, IMAGE_PAD, IMAGE_PAD, VIDEO_PAD, VIDEO_PAD, END, 2]

    assert dedup_image_tokens(prompt_ids, processor) == [1, START, IMAGE_PAD, VIDEO_PAD, END, 2]


def test_deepseek_v41_image_spans_survive_the_engine_boundary():
    """The builder expands image spans, the engine needs one placeholder per image, and both give the same sequence."""
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    backend = Tokenizer(models.BPE(vocab={char: index for index, char in enumerate(alphabet)}, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    tokenizer.add_tokens([EOS_TOKEN, IMAGE_PLACEHOLDER], special_tokens=True)
    image_id = tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
    processor = DeepseekV41Processor(DeepseekV41ImageProcessor(), tokenizer, image_token_id=image_id)
    builder = DeepSeekV41VLContinuousTokenBuilder(tokenizer, processor)

    images = [Image.new("RGB", (640, 480)), Image.new("RGB", (300, 900))]
    content = [{"type": "image"}, {"type": "image"}, {"type": "text", "text": "Compare them."}]
    prompt_ids = builder.build_initial_tokens([{"role": "user", "content": content}], images=images)
    engine_ids = dedup_image_tokens(prompt_ids, processor, image_count=len(images))

    assert prompt_ids.count(image_id) > engine_ids.count(image_id) == len(images)
    grids = processor(text=[processor.image_token * len(images)], images=images)["image_grid_hw"]
    for ids in (prompt_ids, engine_ids):
        expanded, types, _ = expand_image_tokens(torch.tensor(ids), grids, image_id, 3)
        assert expanded[0].tolist() == prompt_ids
        assert ((types[0] >= 0) == (expanded[0] == image_id)).all()


def test_deepseek_v41_text_only_sample_keeps_a_sampled_image_token():
    """SGLang can sample the image token; one stray token must not fail the whole rollout batch."""
    image_id = 129264
    ids = torch.tensor([5, image_id, 7])
    expanded, types, source_rows = expand_image_tokens(ids, torch.empty((0, 2), dtype=torch.long), image_id, 3)
    assert expanded.tolist() == [ids.tolist()]
    assert types.tolist() == [[-1, -1, -1]]
    assert source_rows.tolist() == [0, 1, 2]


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
    processor = DeepseekV41Processor(DeepseekV41ImageProcessor(), None, image_token_id=DSV41_IMAGE)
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
