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

import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2_5_VLProcessor,
    Qwen2VLImageProcessor,
    Qwen2VLProcessor,
    Qwen2VLVideoProcessor,
    Qwen3VLProcessor,
)

from verl.experimental.agent_loop.agent_loop import AgentLoopWorker


@pytest.fixture(params=[Qwen2VLProcessor, Qwen2_5_VLProcessor, Qwen3VLProcessor], ids=lambda cls: cls.__name__)
def processor(request):
    return _make_processor(request.param)


def _make_processor(processor_cls, *, special_vision_tokens=True):
    # Use real processors with a tiny local tokenizer: no model download or GPU is needed.
    special_tokens = [
        "<|image_pad|>",
        "<|video_pad|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|im_start|>",
        "<|im_end|>",
    ]
    vocab = {token: idx for idx, token in enumerate(["[UNK]", "user", "describe", "assistant", *special_tokens])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        additional_special_tokens=special_tokens if special_vision_tokens else special_tokens[2:],
    )
    if not special_vision_tokens:
        tokenizer.add_tokens(special_tokens[:2], special_tokens=False)
    return processor_cls(
        image_processor=Qwen2VLImageProcessor(size={"shortest_edge": 56 * 56, "longest_edge": 112 * 112}),
        tokenizer=tokenizer,
        video_processor=Qwen2VLVideoProcessor(),
    )


@pytest.mark.parametrize("num_images", [1, 2])
def test_recompute_image_inputs_preserves_special_placeholders(processor, num_images):
    images = [
        Image.new("RGB", (56 + 28 * idx, 56), color=color) for idx, color in enumerate(["red", "blue"][:num_images])
    ]
    image_block = "<|vision_start|><|image_pad|><|vision_end|>"
    text = "<|im_start|>user describe " + image_block * num_images + "<|im_end|><|im_start|>assistant"
    original = processor(text=[text], images=images, return_tensors="pt")
    input_ids = original["input_ids"].clone()
    assert (input_ids == processor.image_token_id).sum() > num_images
    assert "<|image_pad|>" not in processor.tokenizer.decode(input_ids[0], skip_special_tokens=True)

    worker = SimpleNamespace(processor=processor, tokenizer=processor.tokenizer)
    output = SimpleNamespace(multi_modal_data={"images": images}, mm_processor_kwargs={})
    actual = AgentLoopWorker._compute_multi_modal_inputs(worker, output, input_ids)

    torch.testing.assert_close(actual["pixel_values"], original["pixel_values"])
    torch.testing.assert_close(actual["image_grid_thw"], original["image_grid_thw"])
    torch.testing.assert_close(actual["images_seqlens"], original["image_grid_thw"][:, 1:].prod(-1))
    torch.testing.assert_close(input_ids, original["input_ids"])
    assert "input_ids" not in actual
    assert "attention_mask" not in actual


@pytest.mark.parametrize("processor_cls", [Qwen2VLProcessor, Qwen2_5_VLProcessor], ids=lambda cls: cls.__name__)
def test_recompute_video_inputs_preserves_special_placeholders(processor_cls):
    processor = _make_processor(processor_cls)
    videos = [np.zeros((2, 56, 56, 3), dtype=np.uint8)]
    text = "<|im_start|>user describe <|vision_start|><|video_pad|><|vision_end|><|im_end|>"
    kwargs = {"do_sample_frames": False, "size": {"shortest_edge": 56 * 56, "longest_edge": 56 * 56}}
    original = processor(text=[text], videos=videos, return_tensors="pt", **kwargs)
    input_ids = original["input_ids"].clone()
    assert (input_ids == processor.video_token_id).sum() > len(videos)

    worker = SimpleNamespace(processor=processor, tokenizer=processor.tokenizer)
    output = SimpleNamespace(multi_modal_data={"videos": videos}, mm_processor_kwargs=kwargs)
    actual = AgentLoopWorker._compute_multi_modal_inputs(worker, output, input_ids)

    torch.testing.assert_close(actual["pixel_values_videos"], original["pixel_values_videos"])
    torch.testing.assert_close(actual["video_grid_thw"], original["video_grid_thw"])
    torch.testing.assert_close(input_ids, original["input_ids"])


def test_recompute_text_only_inputs_with_processor(processor):
    original = processor(text=["<|im_start|>user describe<|im_end|>"], return_tensors="pt")
    input_ids = original["input_ids"].clone()
    worker = SimpleNamespace(processor=processor, tokenizer=processor.tokenizer)
    output = SimpleNamespace(multi_modal_data=None, mm_processor_kwargs={})

    actual = AgentLoopWorker._compute_multi_modal_inputs(worker, output, input_ids)

    torch.testing.assert_close(actual["mm_token_type_ids"], original["mm_token_type_ids"])
    torch.testing.assert_close(input_ids, original["input_ids"])


def test_recompute_image_inputs_still_collapses_non_special_placeholders():
    processor = _make_processor(Qwen2VLProcessor, special_vision_tokens=False)
    images = [Image.new("RGB", (56, 56), color="red")]
    original = processor(text=["<|vision_start|><|image_pad|><|vision_end|>"], images=images, return_tensors="pt")
    input_ids = original["input_ids"].clone()
    assert processor.tokenizer.decode(input_ids[0], skip_special_tokens=True).count("<|image_pad|>") > 1
    worker = SimpleNamespace(processor=processor, tokenizer=processor.tokenizer)
    output = SimpleNamespace(multi_modal_data={"images": images}, mm_processor_kwargs={})

    actual = AgentLoopWorker._compute_multi_modal_inputs(worker, output, input_ids)

    torch.testing.assert_close(actual["pixel_values"], original["pixel_values"])
    torch.testing.assert_close(actual["image_grid_thw"], original["image_grid_thw"])
    torch.testing.assert_close(input_ids, original["input_ids"])
