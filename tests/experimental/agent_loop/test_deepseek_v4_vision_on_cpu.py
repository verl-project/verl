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

from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import BatchFeature, PreTrainedTokenizerFast

from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
from verl.utils.tokenizer import hf_processor
from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder
from verl.utils.tokenizer.deepseek import (
    EOS_TOKEN,
    DeepSeekV4ContinuousTokenBuilder,
    DeepSeekV4VLContinuousTokenBuilder,
    encode_messages,
)

IMAGE_SPAN = [129257, 129258, 129259, 129258, 129261]


@pytest.fixture
def tokenizer():
    # A local byte vocabulary round-trips the DeepSeek template without a model download.
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=EOS_TOKEN)
    tokenizer.add_tokens(["<image>"])
    return tokenizer


class _Processor:
    image_processor = object()

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.image_token_id = tokenizer.convert_tokens_to_ids("<image>")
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
        self.calls.append({"text": text[0], "images": images, **kwargs})
        ids = self.tokenizer.encode(text[0])
        expanded = []
        for token in ids:
            expanded.extend(IMAGE_SPAN if token == self.image_token_id else [token])
        return BatchFeature({"input_ids": [expanded], "patches": [len(images or [])]})

    def collapse_media_blocks(self, ids):
        result = []
        for token in ids:
            if token == IMAGE_SPAN[0]:
                result.append(self.image_token_id)
            elif token not in IMAGE_SPAN:
                result.append(token)
        return result


def _image_message(role="user", count=1):
    return {"role": role, "content": [{"type": "image", "image": f"image-{index}"} for index in range(count)]}


def _recompute_inputs(processor, ids, images):
    worker = SimpleNamespace(processor=processor, tokenizer=processor.tokenizer)
    output = SimpleNamespace(multi_modal_data={"images": images}, mm_processor_kwargs={})
    return AgentLoopWorker._compute_multi_modal_inputs(worker, output, torch.tensor(ids))


def test_vision_factory_keeps_text_only_builder_and_requires_processor(tokenizer):
    assert type(create_continuous_token_builder(tokenizer, hf_model_type="deepseek_v4")) is (
        DeepSeekV4ContinuousTokenBuilder
    )
    with pytest.raises(ValueError, match="requires a processor"):
        create_continuous_token_builder(tokenizer, model_family="deepseekv4vl")


@pytest.mark.parametrize("family", ["auto", "deepseekv4vl"])
def test_vision_initial_tokens_preserve_adjacent_images(tokenizer, family):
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
    rebuilt = _recompute_inputs(processor, [ids], ["image-0", "image-1"])
    assert rebuilt["patches"].tolist() == [2]
    assert "<image><image>" in processor.calls[-1]["text"]


@pytest.mark.parametrize("role", ["user", "tool"])
def test_vision_incremental_image_uses_processor_and_preserves_eos(tokenizer, role):
    builder = DeepSeekV4VLContinuousTokenBuilder(tokenizer, _Processor(tokenizer))
    prompt = [_image_message()]
    previous = prompt + [{"role": "assistant", "content": "answer"}]
    updated = previous + [_image_message(role)]
    runtime_ids = builder.build_initial_tokens(prompt, images=["image-0"]) + tokenizer.encode("answer")
    result = builder.merge_context_tokens(previous, updated, runtime_ids)
    assert result.token_ids == builder.build_initial_tokens(updated, images=["image-0", "image-0"])
    assert result.inserted_token_ids == [tokenizer.convert_tokens_to_ids(EOS_TOKEN)]
    assert result.token_ids.count(IMAGE_SPAN[0]) == 2


def test_vision_incremental_noop_and_assistant_guard(tokenizer):
    builder = DeepSeekV4VLContinuousTokenBuilder(tokenizer, _Processor(tokenizer))
    previous = [_image_message()]
    assert builder.tokenize_context_incremental_messages(previous, previous) == []
    with pytest.raises(ValueError, match="cannot end with assistant"):
        builder.tokenize_context_incremental_messages(previous, previous + [{"role": "assistant", "content": "x"}])


def test_vision_rejects_thinking_prefix_rewrite(tokenizer):
    builder = DeepSeekV4VLContinuousTokenBuilder(
        tokenizer, _Processor(tokenizer), chat_template_kwargs={"enable_thinking": True}
    )
    previous = [_image_message(), {"role": "assistant", "content": "answer", "reasoning_content": "reason"}]
    with pytest.raises(ValueError, match="would rewrite the committed prefix"):
        builder.tokenize_context_incremental_messages(previous, previous + [_image_message()])


def test_processor_hook_error_is_not_swallowed(tokenizer):
    def collapse(ids):
        raise ValueError("invalid media span")

    processor = SimpleNamespace(tokenizer=tokenizer, collapse_media_blocks=collapse)
    with pytest.raises(ValueError, match="invalid media span"):
        _recompute_inputs(processor, IMAGE_SPAN, ["image-0"])


@pytest.mark.parametrize(
    "images, strip_image", [(None, False), ([], False), (None, True), ([], True), (["a", "b"], False), (["a"], True)]
)
def test_processor_hook_rejects_mismatched_placeholders(tokenizer, images, strip_image):
    if strip_image:
        tokenizer.add_tokens(["<image>"], special_tokens=True)
    processor = _Processor(tokenizer)
    with pytest.raises(RuntimeError, match="image placeholders"):
        _recompute_inputs(processor, IMAGE_SPAN, images)
    assert not processor.calls


@pytest.mark.parametrize("class_name", ["DeepseekV4Processor", "DeepseekV4VLProcessor"])
def test_hf_processor_accepts_vision_without_mrope_binding(monkeypatch, class_name):
    import transformers

    processor = type(class_name, (), {"image_processor": object()})()
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *args, **kwargs: processor)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *args, **kwargs: SimpleNamespace())
    assert hf_processor("test/deepseek-v4-vision") is processor
    assert not hasattr(processor, "get_rope_index")
