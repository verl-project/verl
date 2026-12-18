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

from verl.utils.tokenizer.continuous_token import DeepSeekVL2ContinuousTokenBuilder


class _TokenizerWithoutChatTemplate:
    """VL2 tokenizers have no chat template; the processor owns all rendering."""

    unk_token_id = None

    def convert_tokens_to_ids(self, token):
        return 100 if token == DeepSeekVL2ContinuousTokenBuilder._EOS_TOKEN else None

    def encode(self, text, add_special_tokens=False):
        return [101]


class _RecordingVL2Processor:
    def __init__(self):
        self.calls = []

    def __call__(self, *, conversations, images, force_batchify):
        self.calls.append((conversations, images, force_batchify))
        return SimpleNamespace(input_ids=torch.tensor([[7, 8, 9]]))


def test_deepseek_vl2_text_only_build_initial_tokens_uses_processor():
    processor = _RecordingVL2Processor()
    builder = DeepSeekVL2ContinuousTokenBuilder(tokenizer=_TokenizerWithoutChatTemplate(), processor=processor)

    token_ids = builder.build_initial_tokens([{"role": "user", "content": "hello"}])

    assert token_ids == [7, 8, 9]
    assert len(processor.calls) == 1
    conversations, images, force_batchify = processor.calls[0]
    assert conversations == [
        {"role": "<|User|>", "content": "hello", "images": []},
        {"role": "<|Assistant|>", "content": ""},
    ]
    assert images == []
    assert force_batchify is True


def test_deepseek_vl2_rejects_tool_schemas():
    processor = _RecordingVL2Processor()
    builder = DeepSeekVL2ContinuousTokenBuilder(tokenizer=_TokenizerWithoutChatTemplate(), processor=processor)
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]

    with pytest.raises(ValueError, match="does not support tool schemas"):
        builder.build_initial_tokens([{"role": "user", "content": "hello"}], tools=tools)
    assert processor.calls == []
