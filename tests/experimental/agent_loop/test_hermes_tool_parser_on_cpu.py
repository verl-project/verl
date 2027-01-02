# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import asyncio
import json
from unittest.mock import Mock

from verl.experimental.agent_loop.tool_parser import HermesToolParser


def _extract(text):
    tokenizer = Mock()
    tokenizer.decode.return_value = text
    return asyncio.run(HermesToolParser(tokenizer).extract_tool_calls([1]))


def test_literal_call_tags_in_json_string():
    snippet = 'print("example: <tool_call>hello</tool_call>")'
    payload = json.dumps({"name": "write", "arguments": {"code": snippet}}, indent=2)
    content, calls = _extract(f"before<tool_call>\n{payload}\n</tool_call>after")
    assert content == "beforeafter"
    assert [call.name for call in calls] == ["write"]
    assert json.loads(calls[0].arguments) == {"code": snippet}


def test_embedded_end_tag_followed_by_another_call():
    first = '<tool_call>{"name":"search","arguments":{"q":"</tool_call>"}}</tool_call>'
    second = '<tool_call>{"name":"next","arguments":{}}</tool_call>'
    content, calls = _extract(first + " and " + second)
    assert content == " and "
    assert [call.name for call in calls] == ["search", "next"]


def test_invalid_payload_does_not_hide_next_call():
    invalid = '<tool_call>{"name":"bad","arguments":{}} extra</tool_call>'
    valid = '<tool_call>{"name":"ok","arguments":{}}</tool_call>'
    content, calls = _extract(invalid + valid + "tail<tool_call>")
    assert content == "tail<tool_call>"
    assert [call.name for call in calls] == ["ok"]


def test_unterminated_string_does_not_swallow_next_call():
    broken = '<tool_call>{"name":"bad","arguments":{"q":"unfinished</tool_call>'
    valid = '<tool_call>{"name":"ok","arguments":{}}</tool_call>'
    content, calls = _extract("prefix" + broken + valid)
    assert content == "prefix"
    assert [call.name for call in calls] == ["ok"]


def test_missing_name_preserves_original_recovery_boundary():
    invalid = '<tool_call>{"arguments":{"q":"</tool_call>"}}</tool_call>'
    content, calls = _extract(invalid + "tail")
    assert content == '"}}</tool_call>tail'
    assert calls == []
