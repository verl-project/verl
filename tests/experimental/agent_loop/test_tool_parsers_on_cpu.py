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
"""CPU tests for the DeepSeek-V4 tool parser and the Gemma 4 stop-token guard.

The parsers consume untrusted model output, so these tests pin down the
DeepSeek-V4 argument grammar (``string="true"`` keeps text verbatim,
``string="false"`` JSON-decodes) and the reasoning/turn-token stripping that
the parser relies on. They need no GPU, tokenizer files or network access.
"""

import asyncio
import json

from verl.experimental.agent_loop.tool_parser import DeepSeekV4ToolParser, Gemma4ToolParser

# DeepSeek-V4 delimits its DSML markup with the full-width vertical bar (U+FF5C)
# and separates the EOS token words with the lower one eighth block (U+2581).
# They are spelled with escapes so the tests do not depend on source encoding.
_DSML = "\uff5cDSML\uff5c"
_EOS = "<\uff5cend\u2581of\u2581sentence\uff5c>"


class _FakeTokenizer:
    """Minimal tokenizer: ``decode`` returns a fixed string."""

    pad_token = "<pad>"

    def __init__(self, text: str):
        self.text = text

    def decode(self, response_ids: list[int], skip_special_tokens: bool = False) -> str:
        del response_ids, skip_special_tokens
        return self.text

    def convert_tokens_to_ids(self, token: str) -> int:
        del token
        return 1


class _FakeTokenizerWithoutStopToken(_FakeTokenizer):
    def convert_tokens_to_ids(self, token: str):
        del token
        return None


def _parse(parser_cls, response_text: str):
    parser = parser_cls(_FakeTokenizer(response_text))
    return asyncio.run(parser.extract_tool_calls([1, 2, 3]))


def _arguments(function_call) -> dict:
    return json.loads(function_call.arguments)


def _dsml_tool_calls(body: str) -> str:
    return f"<{_DSML}tool_calls>{body}</{_DSML}tool_calls>"


def _dsml_invoke(name: str, params: str = "") -> str:
    return f'<{_DSML}invoke name="{name}">{params}</{_DSML}invoke>'


def _dsml_param(name: str, value: str, is_string: bool) -> str:
    flag = "true" if is_string else "false"
    return f'<{_DSML}parameter name="{name}" string="{flag}">{value}</{_DSML}parameter>'


# --------------------------------------------------------------------------- #
# DeepSeek-V4
# --------------------------------------------------------------------------- #


def test_deepseek_v4_distinguishes_string_and_json_parameters():
    body = _dsml_invoke(
        "get_weather",
        _dsml_param("zip", "3", is_string=True)
        + _dsml_param("days", "3", is_string=False)
        + _dsml_param("tags", '["a", "b"]', is_string=False),
    )
    content, calls = _parse(DeepSeekV4ToolParser, _dsml_tool_calls(body))

    assert content == ""
    assert [call.name for call in calls] == ["get_weather"]
    # "3" is valid JSON, so the string-typed parameter only stays a string if the
    # parser honors string="true" instead of decoding every value.
    assert _arguments(calls[0]) == {"zip": "3", "days": 3, "tags": ["a", "b"]}


def test_deepseek_v4_keeps_raw_value_when_json_is_invalid():
    body = _dsml_invoke("search", _dsml_param("query", "not json", is_string=False))
    _, calls = _parse(DeepSeekV4ToolParser, _dsml_tool_calls(body))

    assert _arguments(calls[0]) == {"query": "not json"}


def test_deepseek_v4_parses_multiple_invokes():
    body = _dsml_invoke("first", _dsml_param("a", "1", is_string=False)) + _dsml_invoke("second")
    _, calls = _parse(DeepSeekV4ToolParser, _dsml_tool_calls(body))

    assert [call.name for call in calls] == ["first", "second"]
    assert _arguments(calls[0]) == {"a": 1}
    assert _arguments(calls[1]) == {}


def test_deepseek_v4_strips_reasoning_and_turn_tokens():
    body = _dsml_invoke("ping")
    # The EOS token sits inside the retained answer, so it is only removed by the
    # explicit turn-token cleanup; reasoning stripping alone would not drop it.
    text = f"reasoning</think>final{_EOS} answer\n\n{_dsml_tool_calls(body)}"
    content, calls = _parse(DeepSeekV4ToolParser, text)

    assert content == "final answer"
    assert [call.name for call in calls] == ["ping"]


def test_deepseek_v4_removes_padding_tokens():
    body = _dsml_invoke("ping", _dsml_param("q", "x", is_string=True))
    text = f"<pad>answer{_dsml_tool_calls(body)}<pad>"
    content, calls = _parse(DeepSeekV4ToolParser, text)

    # The padding that precedes the answer must be gone from the returned content;
    # otherwise the cleanup loop could be deleted without any test noticing.
    assert content == "answer"
    assert _arguments(calls[0]) == {"q": "x"}


def test_deepseek_v4_returns_text_when_there_is_no_tool_call():
    content, calls = _parse(DeepSeekV4ToolParser, "just a plain answer")

    assert content == "just a plain answer"
    assert calls == []


# --------------------------------------------------------------------------- #
# Gemma 4 stop-token guard
# --------------------------------------------------------------------------- #


def test_gemma4_stop_token_ids_returns_the_stop_token_when_present():
    parser = Gemma4ToolParser(_FakeTokenizer(""))

    assert parser.stop_token_ids == [1]


def test_gemma4_stop_token_ids_is_empty_when_the_token_is_unknown():
    """A tokenizer without ``<tool_call|>`` must not inject a bogus stop token."""
    parser = Gemma4ToolParser(_FakeTokenizerWithoutStopToken(""))

    assert parser.stop_token_ids == []
