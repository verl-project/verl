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

import re
from types import SimpleNamespace

import pytest

from verl.utils.tokenizer import decode_multimodal_input_ids, hf_processor
from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder
from verl.utils.tokenizer.deepseek import (
    EOS_TOKEN,
    DeepSeekV4ContinuousTokenBuilder,
    DeepSeekV4VLContinuousTokenBuilder,
    encode_messages,
)

IMAGE_ID = 129264
IMAGE_SPAN = [129261, 129257, 129257, 129258, 129260]


class _Tokenizer:
    special_ids = {EOS_TOKEN: 200001, "<image>": IMAGE_ID}

    def encode(self, text, add_special_tokens=False):
        parts = re.split(f"({re.escape(EOS_TOKEN)}|<image>)", text)
        return [token for part in parts for token in self._encode_part(part)]

    def _encode_part(self, part):
        return [self.special_ids[part]] if part in self.special_ids else [ord(char) for char in part]

    def decode(self, ids, skip_special_tokens=False):
        names = {value: key for key, value in self.special_ids.items()}
        return "".join(names[token] if token in names else chr(token) for token in ids)

    def convert_tokens_to_ids(self, token):
        return self.special_ids.get(token)


class _Processor:
    image_processor = object()
    image_token_id = IMAGE_ID

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        kwargs.pop("tokenize", None)
        kwargs.pop("return_dict", None)
        rendered_messages = []
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, list):
                content = "".join("<image>" if block["type"] == "image" else block["text"] for block in content)
            rendered_messages.append({**message, "content": content})
        return encode_messages(rendered_messages, **kwargs)

    def __call__(self, *, text, images=None, **kwargs):
        self.calls.append({"images": images, **kwargs})
        ids = self.tokenizer.encode(text[0])
        expanded = [token for token_id in ids for token in (IMAGE_SPAN if token_id == IMAGE_ID else [token_id])]
        return {"input_ids": [expanded], "patches": [len(images or [])]}

    def collapse_media_blocks(self, ids):
        result = []
        for token_id in ids:
            if token_id == IMAGE_SPAN[0]:
                result.append(IMAGE_ID)
            elif token_id not in IMAGE_SPAN:
                result.append(token_id)
        return result


def _image_message(role="user", count=1):
    return {"role": role, "content": [{"type": "image", "image": f"image-{index}"} for index in range(count)]}


def test_vision_factory_keeps_text_only_builder_and_requires_processor():
    tokenizer = _Tokenizer()
    assert type(create_continuous_token_builder(tokenizer, hf_model_type="deepseek_v4")) is (
        DeepSeekV4ContinuousTokenBuilder
    )
    with pytest.raises(ValueError, match="requires a processor"):
        create_continuous_token_builder(tokenizer, model_family="deepseekv4vl")


@pytest.mark.parametrize("family", ["auto", "deepseekv4vl"])
def test_vision_initial_tokens_preserve_adjacent_images(family):
    tokenizer = _Tokenizer()
    processor = _Processor(tokenizer)
    builder = create_continuous_token_builder(
        tokenizer,
        hf_model_type="deepseek_v4",
        model_family=family,
        processor=processor,
        mm_processor_kwargs={"max_pixels": 1024},
    )
    assert isinstance(builder, DeepSeekV4VLContinuousTokenBuilder)
    features = {}
    ids = builder.build_initial_tokens([_image_message(count=2)], images=["image-0", "image-1"], mm_inputs_out=features)
    assert ids.count(IMAGE_SPAN[0]) == 2
    assert features == {"patches": [2]}
    assert processor.calls[-1]["max_pixels"] == 1024
    text = decode_multimodal_input_ids(tokenizer, processor, [ids], num_images=2)
    assert tokenizer.encode(text).count(IMAGE_ID) == 2
    assert "<image><image>" in text


@pytest.mark.parametrize("role", ["user", "tool"])
def test_vision_incremental_image_uses_processor_and_preserves_eos(role):
    tokenizer = _Tokenizer()
    builder = DeepSeekV4VLContinuousTokenBuilder(tokenizer, _Processor(tokenizer))
    prompt = [_image_message()]
    previous = prompt + [{"role": "assistant", "content": "answer"}]
    updated = previous + [_image_message(role)]
    runtime_ids = builder.build_initial_tokens(prompt, images=["image-0"]) + tokenizer.encode("answer")
    result = builder.merge_context_tokens(previous, updated, runtime_ids)
    assert result.token_ids == builder.build_initial_tokens(updated, images=["image-0", "image-0"])
    assert result.inserted_token_ids == [tokenizer.convert_tokens_to_ids(EOS_TOKEN)]
    assert result.token_ids.count(IMAGE_SPAN[0]) == 2


def test_vision_incremental_noop_and_assistant_guard():
    tokenizer = _Tokenizer()
    builder = DeepSeekV4VLContinuousTokenBuilder(tokenizer, _Processor(tokenizer))
    previous = [_image_message()]
    assert builder.tokenize_context_incremental_messages(previous, previous) == []
    with pytest.raises(ValueError, match="cannot end with assistant"):
        builder.tokenize_context_incremental_messages(previous, previous + [{"role": "assistant", "content": "x"}])


def test_vision_rejects_thinking_prefix_rewrite():
    tokenizer = _Tokenizer()
    builder = DeepSeekV4VLContinuousTokenBuilder(
        tokenizer, _Processor(tokenizer), chat_template_kwargs={"enable_thinking": True}
    )
    previous = [_image_message(), {"role": "assistant", "content": "answer", "reasoning_content": "reason"}]
    with pytest.raises(ValueError, match="would rewrite the committed prefix"):
        builder.tokenize_context_incremental_messages(previous, previous + [_image_message()])


@pytest.mark.parametrize("nested", [False, True])
def test_generic_placeholder_collapse_keeps_existing_image_video_behavior(nested):
    tokenizer = _Tokenizer()
    processor = SimpleNamespace(image_token_id=IMAGE_ID, video_token_id=200002)
    ids = [65, IMAGE_ID, IMAGE_ID, 200002, 200002, 65, IMAGE_ID]
    text = decode_multimodal_input_ids(tokenizer, processor, [ids] if nested else ids)
    assert tokenizer.encode(text) == [65, IMAGE_ID, 200002, 65, IMAGE_ID]


def test_processor_hook_error_is_not_swallowed():
    def collapse(ids):
        raise ValueError("invalid media span")

    processor = SimpleNamespace(collapse_media_blocks=collapse)
    with pytest.raises(ValueError, match="invalid media span"):
        decode_multimodal_input_ids(_Tokenizer(), processor, IMAGE_SPAN)


@pytest.mark.parametrize("strip_image", [False, True])
def test_processor_hook_rejects_missing_or_stripped_placeholders(strip_image):
    tokenizer = _Tokenizer()
    processor = _Processor(tokenizer)
    if strip_image:
        decode = tokenizer.decode
        tokenizer.decode = lambda ids, **kwargs: decode(ids, **kwargs).replace("<image>", "")
    with pytest.raises(RuntimeError, match="image placeholders did not survive"):
        decode_multimodal_input_ids(tokenizer, processor, IMAGE_SPAN, num_images=1 if strip_image else 2)


@pytest.mark.parametrize("class_name", ["DeepseekV4Processor", "DeepseekV4VLProcessor"])
def test_hf_processor_accepts_vision_without_mrope_binding(monkeypatch, class_name):
    import transformers

    processor = type(class_name, (), {"image_processor": object()})()
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *args, **kwargs: processor)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *args, **kwargs: SimpleNamespace())
    assert hf_processor("test/deepseek-v4-vision") is processor
    assert not hasattr(processor, "get_rope_index")
