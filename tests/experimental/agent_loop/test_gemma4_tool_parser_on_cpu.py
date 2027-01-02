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
"""CPU unit tests for ``Gemma4ToolParser``."""

import json
import unittest

from verl.experimental.agent_loop.tool_parser import Gemma4ToolParser


class _FakeGemma4Tokenizer:
    pad_token = "<pad>"
    unk_token_id = 3

    def __init__(self, text: str = "", stop_id: int | None = 49):
        self.text = text
        self.stop_id = stop_id

    def decode(self, response_ids: list[int], skip_special_tokens: bool = False) -> str:
        del response_ids, skip_special_tokens
        return self.text

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self.stop_id if token == "<tool_call|>" else self.unk_token_id


class TestGemma4ToolParserOnCpu(unittest.IsolatedAsyncioTestCase):
    """Verify Gemma4 tool-call extraction for multiline strings, nested containers, and edge cases."""

    async def test_multiline_string_with_braces_commas_and_colons(self) -> None:
        code = 'def f(x):\n    d = {"a": 1, "b": 2}\n    return d'
        raw = (
            "Checking code. "
            f'<|tool_call>call:edit_file{{path:<|"|>src/app.py<|"|>,code:<|"|>{code}<|"|>,apply:true}}\n'
            "<tool_call|><pad>"
        )
        parser = Gemma4ToolParser(_FakeGemma4Tokenizer(raw))
        content, calls = await parser.extract_tool_calls([1, 2, 3])

        assert content == "Checking code. "
        assert len(calls) == 1
        assert calls[0].name == "edit_file"
        assert json.loads(calls[0].arguments) == {"path": "src/app.py", "code": code, "apply": True}

    async def test_nested_objects_arrays_and_delimited_keys(self) -> None:
        raw = (
            "<|tool_call>call:search{"
            'filter:{tags:[<|"|>rl, vlm<|"|>,<|"|>a]b<|"|>],bounds:[1,-2.5,true,null]},'
            '<|"|>x-header<|"|>:<|"|>02138<|"|>}'
            "<tool_call|>"
        )
        parser = Gemma4ToolParser(_FakeGemma4Tokenizer(raw))
        _, calls = await parser.extract_tool_calls([1])

        assert len(calls) == 1
        assert calls[0].name == "search"
        assert json.loads(calls[0].arguments) == {
            "filter": {"tags": ["rl, vlm", "a]b"], "bounds": [1, -2.5, True, None]},
            "x-header": "02138",
        }

    async def test_hyphenated_dotted_names_turn_end_and_multiple_calls(self) -> None:
        raw = (
            '<|tool_call>call:get-weather{city:<|"|>London<|"|>}\n<tool_call|>'
            "<|tool_call>call:broken_without_braces<tool_call|>"
            "<|tool_call>call:clock.now{}<turn|>"
        )
        parser = Gemma4ToolParser(_FakeGemma4Tokenizer(raw))
        _, calls = await parser.extract_tool_calls([1, 2])

        assert [(c.name, json.loads(c.arguments)) for c in calls] == [
            ("get-weather", {"city": "London"}),
            ("clock.now", {}),
        ]

    async def test_multiline_string_and_malformed_inputs(self) -> None:
        code = 'def f(x):\n    d = {"a": 1, "b": 2}\n    return d'
        raw = f'<|tool_call>call:run_python{{code:<|"|>{code}<|"|>}}<tool_call|>'
        parser = Gemma4ToolParser(_FakeGemma4Tokenizer(raw))
        _, calls = await parser.extract_tool_calls([1])

        assert len(calls) == 1
        assert json.loads(calls[0].arguments) == {"code": code}
        assert parser._parse_arguments(":[t:[]") == {}
        assert parser._parse_arguments("a:]b,c:1,val:nan") == {"a": "", "c": 1, "val": "nan"}

    async def test_terminators_inside_delimited_strings_do_not_truncate_block(self) -> None:
        raw = (
            '<|tool_call>call:echo{text:<|"|>literal <tool_call|> and <turn|> text<|"|>}<tool_call|>'
            '<|tool_call>call:next{msg:<|"|>after <turn|> marker<|"|>}<turn|>'
        )
        parser = Gemma4ToolParser(_FakeGemma4Tokenizer(raw))
        _, calls = await parser.extract_tool_calls([1, 2])

        assert [(c.name, json.loads(c.arguments)) for c in calls] == [
            ("echo", {"text": "literal <tool_call|> and <turn|> text"}),
            ("next", {"msg": "after <turn|> marker"}),
        ]

    def test_stop_token_ids_handles_none_and_unk_tokenizer(self) -> None:
        assert Gemma4ToolParser(None).stop_token_ids == []
        assert Gemma4ToolParser(_FakeGemma4Tokenizer(stop_id=None)).stop_token_ids == []
        assert Gemma4ToolParser(_FakeGemma4Tokenizer(stop_id=3)).stop_token_ids == []
        assert Gemma4ToolParser(_FakeGemma4Tokenizer(stop_id=49)).stop_token_ids == [49]


if __name__ == "__main__":
    unittest.main()
