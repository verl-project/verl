# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from verl.utils.model_adapters import KimiK3Adapter


@pytest.mark.parametrize("text", ["<|kimi_image_placeholder|> count", ["<|kimi_image_placeholder|> count"]])
def test_image_processor_receives_text_batch(text):
    class Processor:
        def __call__(self, *, medias, text, **kwargs):
            assert text == ["<|kimi_image_placeholder|> count"]
            assert sum(sample.count("<|kimi_image_placeholder|>") for sample in text) == len(medias)
            return {"input_ids": [[1, 2]]}

    image = object()
    result = KimiK3Adapter(Processor())(text=text, images=[image])
    assert result == {"input_ids": [[1, 2]]}


def test_text_only_adapter_preserves_tokenizer_input():
    calls = []
    processor = SimpleNamespace(tokenizer=lambda **kwargs: calls.append(kwargs) or {"input_ids": [1]})
    assert KimiK3Adapter(processor)(text=["hello"]) == {"input_ids": [1]}
    assert calls == [{"text": "hello"}]


@pytest.mark.parametrize("wrapped", [False, True])
def test_k31_uses_standard_vllm_image_modality(wrapped):
    from verl.utils.model_adapters import get_vllm_adapter

    image = object()
    media = {"type": "image", "image": image} if wrapped else image
    assert get_vllm_adapter("kimi_k31").build_vllm_multimodal_data([media]) == {"image": [image]}
    assert get_vllm_adapter("kimi_k3").build_vllm_multimodal_data([image]) == {
        "vision_chunk": [{"type": "image", "image": image}]
    }


@pytest.mark.parametrize("pads", [1, 3])
def test_k31_restores_native_image_placeholder(pads):
    from verl.utils.model_adapters import get_vllm_adapter

    class Tokenizer:
        def encode(self, text):
            return list(text.encode())

        def decode(self, ids):
            return bytes(ids).decode()

    tokenizer = Tokenizer()
    prompt = "before<|media_begin|>image 448x448<|media_content|>" + "<|media_pad|>" * pads + "<|media_end|>after"
    ids = tokenizer.encode(prompt)
    result = get_vllm_adapter("kimi_k31").prepare_vllm_prompt_ids(ids, tokenizer, [object()])
    assert tokenizer.decode(result) == "before<|kimi_image_placeholder|>after"
    assert get_vllm_adapter("kimi_k31").prepare_vllm_prompt_ids(ids, tokenizer, None) is ids


@pytest.mark.parametrize("model_type", ["kimi_k3", "kimi_k31"])
def test_processor_reconstruction_preserves_media_order(model_type):
    from verl.utils.model_adapters import get_vllm_adapter

    class Tokenizer:
        def decode(self, token_ids, *, skip_special_tokens):
            assert token_ids == [1, 2, 3]
            assert skip_special_tokens is False
            return (
                "before<|media_begin|>image 448x448<|media_content|>"
                "<|media_pad|><|media_end|>between"
                "<|media_begin|>image 224x448<|media_content|>"
                "<|media_pad|><|media_end|>after"
            )

    adapter = get_vllm_adapter(model_type)(object())
    text = adapter.decode_for_processor(Tokenizer(), [1, 2, 3])
    assert text == "before<|kimi_image_placeholder|>between<|kimi_image_placeholder|>after"


def test_default_processor_reconstruction_still_skips_special_tokens():
    from verl.utils.model_adapters import ProcessorAdapter

    class Tokenizer:
        def decode(self, token_ids, *, skip_special_tokens):
            assert token_ids == [1, 2]
            assert skip_special_tokens is True
            return "plain text"

    assert ProcessorAdapter(object()).decode_for_processor(Tokenizer(), [1, 2]) == "plain text"
