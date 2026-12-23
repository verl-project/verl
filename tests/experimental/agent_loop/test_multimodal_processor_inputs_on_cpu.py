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
    Qwen3VLVideoProcessor,
)

from verl.experimental.agent_loop import agent_loop
from verl.experimental.agent_loop.agent_loop import AgentLoopWorker


class CustomVideoProcessor(Qwen3VLProcessor):
    """A checkpoint-defined subclass that inherits Qwen3-VL's timestamped video blocks."""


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
        video_processor=Qwen3VLVideoProcessor(cap_pixels_per_frame=True)
        if issubclass(processor_cls, Qwen3VLProcessor)
        else Qwen2VLVideoProcessor(),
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


@pytest.mark.parametrize(
    ("processor_cls", "frames"),
    [(Qwen2VLProcessor, 2), (Qwen2_5_VLProcessor, 2), (CustomVideoProcessor, 2), (CustomVideoProcessor, 4)],
)
def test_recompute_video_inputs_preserves_special_placeholders(processor_cls, frames):
    processor = _make_processor(processor_cls)
    videos = [np.zeros((frames, 56, 56, 3), dtype=np.uint8)]
    text = "<|im_start|>user describe <|vision_start|><|video_pad|><|vision_end|><|im_end|>"
    kwargs = {"do_sample_frames": False, "size": {"shortest_edge": 56 * 56, "longest_edge": 112 * 112}}
    original = processor(text=[text], videos=videos, return_tensors="pt", **kwargs)
    input_ids = original["input_ids"].clone()
    assert (input_ids == processor.video_token_id).sum() > len(videos)

    worker = SimpleNamespace(processor=processor, tokenizer=processor.tokenizer)
    output = SimpleNamespace(multi_modal_data={"videos": videos}, mm_processor_kwargs=kwargs)
    actual = AgentLoopWorker._compute_multi_modal_inputs(worker, output, input_ids)

    torch.testing.assert_close(actual["pixel_values_videos"], original["pixel_values_videos"])
    torch.testing.assert_close(actual["video_grid_thw"], original["video_grid_thw"])
    torch.testing.assert_close(actual["mm_token_type_ids"], original["mm_token_type_ids"])
    torch.testing.assert_close(input_ids, original["input_ids"])


@pytest.mark.parametrize("frame_counts", [(2,), (3,), (4,), (4, 6), (6, 2)])
@pytest.mark.parametrize("with_metadata", [False, True])
@pytest.mark.parametrize("with_images", [False, True])
@pytest.mark.parametrize("flat_input", [False, True])
def test_recompute_qwen3_video_inputs_per_media(monkeypatch, frame_counts, with_metadata, with_images, flat_input):
    processor = _make_processor(Qwen3VLProcessor)
    videos = [np.full((frames, 56, 56, 3), 40 * idx, dtype=np.uint8) for idx, frames in enumerate(frame_counts)]
    if with_metadata:
        videos = [
            (
                video,
                {
                    "total_num_frames": 20 + 2 * frames,
                    "fps": 12.0,
                    "frames_indices": [10 + 2 * idx for idx in range(frames)],
                },
            )
            for video, frames in zip(videos, frame_counts, strict=True)
        ]
    images = [Image.new("RGB", (56, 56), color=color) for color in ["red", "blue"]] if with_images else None
    image_block = "<|vision_start|><|image_pad|><|vision_end|>" if with_images else ""
    video_block = "<|vision_start|><|video_pad|><|vision_end|>"
    text = (
        "<|im_start|>user describe "
        + image_block
        + video_block * len(videos)
        + image_block
        + "<|im_end|><|im_start|>assistant describe<|im_end|>"
    )
    kwargs = {
        "do_sample_frames": False,
        "size": {"shortest_edge": 56 * 56, "longest_edge": 56 * 56},
        "return_mm_token_type_ids": True,
    }
    original = agent_loop.build_multimodal_processor_inputs(
        processor, text=[text], images=images, videos=videos, mm_processor_kwargs=kwargs
    )
    input_ids = original["input_ids"].clone()
    if flat_input:
        input_ids = input_ids.squeeze(0)
    assert original["video_grid_thw"][:, 0].tolist() == [(frames + 1) // 2 for frames in frame_counts]

    # Observe the processor input while still running its real preprocessing and validation.
    processor_texts = []
    build_inputs = agent_loop.build_multimodal_processor_inputs

    def capture_inputs(processor, **kwargs):
        processor_texts.extend(kwargs["text"])
        return build_inputs(processor, **kwargs)

    monkeypatch.setattr(agent_loop, "build_multimodal_processor_inputs", capture_inputs)
    worker = SimpleNamespace(processor=processor, tokenizer=processor.tokenizer)
    output = SimpleNamespace(multi_modal_data={"videos": videos, "images": images}, mm_processor_kwargs=kwargs)
    actual = AgentLoopWorker._compute_multi_modal_inputs(worker, output, input_ids)

    assert len(processor_texts) == 1
    assert processor_texts[0].count(processor.video_token) == len(videos)
    assert processor_texts[0].count(processor.image_token) == len(images or [])
    torch.testing.assert_close(actual["pixel_values_videos"], original["pixel_values_videos"])
    torch.testing.assert_close(actual["video_grid_thw"], original["video_grid_thw"])
    torch.testing.assert_close(actual["mm_token_type_ids"], original["mm_token_type_ids"])
    if with_images:
        torch.testing.assert_close(actual["pixel_values"], original["pixel_values"])
        torch.testing.assert_close(actual["image_grid_thw"], original["image_grid_thw"])
    assert input_ids.ndim == (1 if flat_input else 2)
    torch.testing.assert_close(input_ids.reshape(1, -1), original["input_ids"])
    assert "input_ids" not in actual
    assert "attention_mask" not in actual


def test_recompute_text_only_inputs_with_processor(processor):
    original = processor(text=["<|im_start|>user describe<|im_end|>"], return_tensors="pt")
    input_ids = original["input_ids"].clone()
    worker = SimpleNamespace(processor=processor, tokenizer=processor.tokenizer)
    output = SimpleNamespace(multi_modal_data=None, mm_processor_kwargs={})

    actual = AgentLoopWorker._compute_multi_modal_inputs(worker, output, input_ids)

    torch.testing.assert_close(actual["mm_token_type_ids"], original["mm_token_type_ids"])
    torch.testing.assert_close(input_ids, original["input_ids"])


def test_native_processor_uses_text_with_custom_model_type():
    processor = _make_processor(Qwen3VLProcessor)
    processor.config = SimpleNamespace(model_type="custom_vl")
    worker = SimpleNamespace(processor=processor, tokenizer=processor.tokenizer)
    output = SimpleNamespace(multi_modal_data=None, mm_processor_kwargs={})
    original = processor(text=["user describe"], return_tensors="pt")

    actual = AgentLoopWorker._compute_multi_modal_inputs(worker, output, original["input_ids"])

    torch.testing.assert_close(actual["mm_token_type_ids"], original["mm_token_type_ids"])


def test_processor_with_explicit_token_input_skips_decode():
    class TokenProcessor:
        image_token_id = 11
        video_token_id = 12

        def __call__(self, *, input_ids, **kwargs):
            from transformers import BatchFeature

            return BatchFeature({"received_ids": input_ids})

    worker = SimpleNamespace(processor=TokenProcessor(), tokenizer=None)
    output = SimpleNamespace(multi_modal_data=None, mm_processor_kwargs={})
    ids = torch.tensor([[1, 11, 11, 12, 12, 2]])
    actual = AgentLoopWorker._compute_multi_modal_inputs(worker, output, ids)
    assert actual["received_ids"].tolist() == [1, 11, 12, 2]
    assert ids.tolist() == [[1, 11, 11, 12, 12, 2]]


def test_processor_requiring_text_keeps_special_tokens():
    class TextProcessor:
        def __call__(self, *, text, input_ids=None, **kwargs):
            assert input_ids is None
            return text

    def decode(ids, *, skip_special_tokens):
        assert not skip_special_tokens
        assert ids == [11, 12]
        return "<image><video>"

    processor = TextProcessor()
    tokenizer = SimpleNamespace(decode=decode)
    actual = agent_loop.build_multimodal_processor_inputs(processor, input_ids=[11, 12], tokenizer=tokenizer)
    assert actual == ["<image><video>"]
    with pytest.raises(ValueError, match="either text or input_ids"):
        agent_loop.build_multimodal_processor_inputs(processor, text=["prompt"], input_ids=[11, 12])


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
