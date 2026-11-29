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
"""CPU unit tests for ``InklingToolParser``."""

import asyncio
import json

from verl.experimental.agent_loop.tool_parser import FunctionCall, InklingToolParser, ToolParser


class _FakeTokenizer:
    """Minimal tokenizer stub for CPU testing of InklingToolParser."""

    def __init__(
        self,
        decoded: str,
        end_sampling_id: int | None = 200005,
        pad_token: str | None = "<|pad|>",
        unk_token_id: int | None = 0,
        vocab: dict[str, int] | None = None,
    ) -> None:
        self._decoded = decoded
        self._end_sampling_id = end_sampling_id
        self.pad_token = pad_token
        self.unk_token_id = unk_token_id
        if vocab is not None:
            self._vocab = vocab
        elif end_sampling_id is not None:
            self._vocab = {"<|content_model_end_sampling|>": end_sampling_id}
        else:
            self._vocab = {}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def convert_tokens_to_ids(self, token: str):
        if token in self._vocab:
            return self._vocab[token]
        return self.unk_token_id

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        assert skip_special_tokens is False
        return self._decoded


def test_registry_and_stop_token_ids():
    """Verify parser registration under 'inkling' and stop_token_ids handling."""
    tok = _FakeTokenizer("", end_sampling_id=200005)
    parser = ToolParser.get_tool_parser("inkling", tok)
    assert isinstance(parser, InklingToolParser)
    assert parser.stop_token_ids == [200005]

    # Absent token must not fall back to unk_token_id (e.g., 0).
    tok_missing = _FakeTokenizer("", end_sampling_id=None, unk_token_id=0)
    parser_missing = InklingToolParser(tok_missing)
    assert parser_missing.stop_token_ids == []

    # Present token with ID 0 must still be preserved.
    tok_zero = _FakeTokenizer("", end_sampling_id=0, unk_token_id=0)
    parser_zero = InklingToolParser(tok_zero)
    assert parser_zero.stop_token_ids == [0]


def test_extract_thinking_text_and_multiple_tool_calls():
    """Extract thinking, visible text, and multiple JSON tool calls cleanly."""
    raw = (
        "<|message_model|><|content_thinking|>Check files first.<|end_message|>"
        "<|message_model|><|content_text|>Running commands.<|end_message|>"
        '<|message_model|>bash<|content_invoke_tool_json|>{"name":"bash","args":{"cmd":"ls -la"}}<|end_message|>'
        '<|message_model|>read<|content_invoke_tool_json|>{"name":"read","arguments":{"path":"a.py"}}<|end_message|>'
        "<|content_model_end_sampling|><|pad|>"
    )
    parser = InklingToolParser(_FakeTokenizer(raw))
    content, calls = asyncio.run(parser.extract_tool_calls([1, 2, 3]))

    assert content == "<think>Check files first.</think>Running commands."
    assert calls == [
        FunctionCall(name="bash", arguments=json.dumps({"cmd": "ls -la"}, ensure_ascii=False)),
        FunctionCall(name="read", arguments=json.dumps({"path": "a.py"}, ensure_ascii=False)),
    ]


def test_skips_malformed_tool_call_but_preserves_valid_calls():
    """Malformed JSON or missing 'name' is skipped without dropping valid calls."""
    raw = (
        "<|message_model|>bad<|content_invoke_tool_json|>{not valid json<|end_message|>"
        '<|message_model|>noname<|content_invoke_tool_json|>{"args":{"x":1}}<|end_message|>'
        '<|message_model|>ok<|content_invoke_tool_json|>{"name":"submit","args":"{\\"ok\\":true}"}<|end_message|>'
        "<|content_model_end_sampling|>"
    )
    parser = InklingToolParser(_FakeTokenizer(raw))
    content, calls = asyncio.run(parser.extract_tool_calls([1]))

    assert content == ""
    assert calls == [FunctionCall(name="submit", arguments='{"ok":true}')]


def test_truncated_response_fallback_strips_control_tokens():
    """Truncated output without <|end_message|> falls back to clean plain text."""
    raw = "<|message_model|><|content_text|>Partial answer before length cutoff"
    parser = InklingToolParser(_FakeTokenizer(raw))
    content, calls = asyncio.run(parser.extract_tool_calls([1, 2]))

    assert content == "Partial answer before length cutoff"
    assert calls == []


def test_preserves_unfinished_text_after_completed_segments():
    """Trailing truncated text after completed thinking/text is preserved, while unfinished tool JSON is dropped."""
    raw_after_think = (
        "<|message_model|><|content_thinking|>Plan<|end_message|><|message_model|><|content_text|>Partial answer"
    )
    content, calls = asyncio.run(InklingToolParser(_FakeTokenizer(raw_after_think)).extract_tool_calls([1]))
    assert content == "<think>Plan</think>Partial answer"
    assert calls == []

    raw_truncated_tool = (
        "<|message_model|><|content_thinking|>Plan<|end_message|>"
        '<|message_model|>bash<|content_invoke_tool_json|>{"name":"bash","args":{"cmd":"ls'
    )
    content2, calls2 = asyncio.run(InklingToolParser(_FakeTokenizer(raw_truncated_tool)).extract_tool_calls([1]))
    assert content2 == "<think>Plan</think>"
    assert calls2 == []
