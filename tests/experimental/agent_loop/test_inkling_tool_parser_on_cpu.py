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

    def __init__(self, decoded: str, end_sampling_id: int | None = 200005, pad_token: str | None = "<|pad|>") -> None:
        self._decoded = decoded
        self._end_sampling_id = end_sampling_id
        self.pad_token = pad_token

    def convert_tokens_to_ids(self, token: str):
        if token == "<|content_model_end_sampling|>":
            return self._end_sampling_id
        return None

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        assert skip_special_tokens is False
        return self._decoded


def test_registry_and_stop_token_ids():
    """Verify parser registration under 'inkling' and stop_token_ids handling."""
    tok = _FakeTokenizer("", end_sampling_id=200005)
    parser = ToolParser.get_tool_parser("inkling", tok)
    assert isinstance(parser, InklingToolParser)
    assert parser.stop_token_ids == [200005]

    tok_missing = _FakeTokenizer("", end_sampling_id=None)
    parser_missing = InklingToolParser(tok_missing)
    assert parser_missing.stop_token_ids == []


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
