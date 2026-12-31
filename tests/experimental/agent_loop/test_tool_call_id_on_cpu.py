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

import unittest
from types import SimpleNamespace
from typing import Any

from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall, KimiToolParser
from verl.experimental.agent_loop.tools.schemas import OpenAIFunctionToolSchema, ToolResponse


class _FakeTokenizer:
    pad_token = "<pad>"

    def __init__(self, text: str):
        self.text = text

    def decode(self, response_ids: list[int], skip_special_tokens: bool = False) -> str:
        del response_ids, skip_special_tokens
        return self.text

    def convert_tokens_to_ids(self, token: str) -> int:
        return 151645 if token == "<|im_end|>" else -1


def _make_tool_schema(name: str, required: list[str] | None = None) -> OpenAIFunctionToolSchema:
    return OpenAIFunctionToolSchema.model_validate(
        {
            "type": "function",
            "function": {
                "name": name,
                "description": "tool used by CPU tests",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string"},
                    },
                    "required": required or [],
                },
            },
        }
    )


class TestToolCallIdOnCpu(unittest.IsolatedAsyncioTestCase):
    async def test_kimi_tool_parser_preserves_model_emitted_tool_call_id(self) -> None:
        raw_tool_call_id = "call-get_weather-0"
        response_text = (
            "Let me check."
            "<|tool_calls_section_begin|>"
            f"<|tool_call_begin|>{raw_tool_call_id}"
            '<|tool_call_argument_begin|>{"city":"Seattle","unit":"celsius"}'
            "<|tool_call_end|>"
            "<|tool_calls_section_end|>"
            "<|im_end|>"
        )
        parser = KimiToolParser(_FakeTokenizer(response_text))

        content, tool_calls = await parser.extract_tool_calls([1, 2, 3], tools=[_make_tool_schema("get_weather")])

        assert content == "Let me check."
        assert len(tool_calls) == 1
        assert tool_calls[0].name == "get_weather"
        assert tool_calls[0].arguments == '{"city": "Seattle", "unit": "celsius"}'
        assert tool_calls[0].tool_call_id == raw_tool_call_id

    async def test_kimi_tool_parser_resolves_tool_names_that_contain_each_other(self) -> None:
        # ``search`` is a substring of ``web_search``, and both accept the same required argument.
        tools = [
            _make_tool_schema("search", required=["city"]),
            _make_tool_schema("web_search", required=["city", "unit"]),
        ]
        cases = [
            # Kimi's own id format, calling the longer tool with only one of its required arguments.
            ("functions.web_search:0", '{"city":"Seattle"}', "web_search"),
            ("functions.web_search:0", '{"city":"Seattle","unit":"celsius"}', "web_search"),
            ("functions.search:1", '{"city":"Seattle"}', "search"),
            # Other id spellings still fall back to the name found inside the id.
            ("call-web_search-0", '{"city":"Seattle"}', "web_search"),
            ("call-search-0", '{"city":"Seattle","unit":"celsius"}', "search"),
        ]
        for raw_tool_call_id, arguments, expected_name in cases:
            with self.subTest(raw_tool_call_id=raw_tool_call_id, arguments=arguments):
                response_text = (
                    "<|tool_calls_section_begin|>"
                    f"<|tool_call_begin|>{raw_tool_call_id}"
                    f"<|tool_call_argument_begin|>{arguments}"
                    "<|tool_call_end|>"
                    "<|tool_calls_section_end|>"
                    "<|im_end|>"
                )
                parser = KimiToolParser(_FakeTokenizer(response_text))

                _, tool_calls = await parser.extract_tool_calls([1, 2, 3], tools=tools)

                assert len(tool_calls) == 1
                assert tool_calls[0].name == expected_name
                assert tool_calls[0].tool_call_id == raw_tool_call_id

    async def test_kimi_tool_parser_keeps_ambiguous_tool_names_for_schema_matching(self) -> None:
        cases = [
            # The index of ``call-search-0`` is not part of the tool name ``search_0``.
            ("search", ["city"], "search_0", ["unit"], "call-search-0", '{"city":"Seattle"}', "search"),
            ("search", ["city"], "search_0", ["unit"], "call-search_0-0", '{"unit":"celsius"}', "search_0"),
            # A tool name that ends in a number is still found in an id without an index.
            ("search", ["city"], "search_0", ["unit"], "call-search_0", '{"unit":"celsius"}', "search_0"),
            ("search", ["city"], "step_1", ["unit"], "call-step-1", '{"city":"Seattle"}', "step_1"),
            ("lookup", ["city"], "search_0", ["unit"], "call-search_0", '{"city":"Seattle"}', "search_0"),
            # A ``-`` in the id still stands for a ``_`` in the name.
            ("search", ["city"], "web_search", ["unit"], "call-web-search-0", '{"city":"Seattle"}', "web_search"),
            # Names that differ only by case are told apart by their required arguments.
            ("SEARCH", ["unit"], "search", ["city"], "call-search-0", '{"city":"Seattle"}', "search"),
            ("SEARCH", ["unit"], "search", ["city"], "call-search-0", '{"unit":"celsius"}', "SEARCH"),
            ("SEARCH", ["unit"], "search", ["city"], "functions.SEARCH:0", '{"city":"Seattle"}', "SEARCH"),
        ]
        for first, first_required, second, second_required, raw_tool_call_id, arguments, expected_name in cases:
            with self.subTest(tools=(first, second), raw_tool_call_id=raw_tool_call_id, arguments=arguments):
                tools = [
                    _make_tool_schema(first, required=first_required),
                    _make_tool_schema(second, required=second_required),
                ]
                response_text = (
                    "<|tool_calls_section_begin|>"
                    f"<|tool_call_begin|>{raw_tool_call_id}"
                    f"<|tool_call_argument_begin|>{arguments}"
                    "<|tool_call_end|>"
                    "<|tool_calls_section_end|>"
                    "<|im_end|>"
                )
                parser = KimiToolParser(_FakeTokenizer(response_text))

                _, tool_calls = await parser.extract_tool_calls([1, 2, 3], tools=tools)

                assert len(tool_calls) == 1
                assert tool_calls[0].name == expected_name
                assert tool_calls[0].tool_call_id == raw_tool_call_id

    def test_build_assistant_message_preserves_tool_call_id(self) -> None:
        loop = SimpleNamespace(max_parallel_calls=2)
        agent_data = SimpleNamespace(
            tool_calls=[
                FunctionCall(name="get_weather", arguments='{"city": "Seattle"}', tool_call_id="call-get_weather-0"),
                FunctionCall(name="search", arguments='{"query": "forecast"}'),
            ]
        )

        message = ToolAgentLoop._build_assistant_message(loop, "Checking.", agent_data)

        assert message["role"] == "assistant"
        assert message["content"] == "Checking."
        assert message["tool_calls"][0] == {
            "type": "function",
            "function": {"name": "get_weather", "arguments": {"city": "Seattle"}},
            "id": "call-get_weather-0",
        }
        assert message["tool_calls"][1] == {
            "type": "function",
            "function": {"name": "search", "arguments": {"query": "forecast"}},
        }

    async def test_processing_tools_state_adds_tool_call_id_to_tool_message(self) -> None:
        captured_messages: list[dict[str, Any]] = []

        async def call_tool(
            tool_call: FunctionCall, tools_kwargs: dict[str, Any], agent_data: SimpleNamespace
        ) -> tuple[ToolResponse, float, dict[str, Any]]:
            del tool_call, tools_kwargs, agent_data
            return ToolResponse(text='{"temperature": 26.1}'), 1.0, {}

        async def ct_merge_context_msg(
            previous_messages: list[dict[str, Any]],
            updated_messages: list[dict[str, Any]],
            runtime_token_ids: list[int],
            response_mask: list[int],
            response_logprobs: Any = None,
            *,
            tools: Any = None,
        ):
            del previous_messages, response_logprobs, tools
            captured_messages.extend(updated_messages)
            merge_result = SimpleNamespace(token_ids=list(runtime_token_ids) + [41, 42])
            return merge_result, list(response_mask) + [0, 0], None

        loop = SimpleNamespace(
            max_parallel_calls=1,
            processor=None,
            tool_parser_name="qwen3_coder",
            response_length=128,
            tool_schemas=[],
            _assert_mm_supported=lambda has_multi_modal: None,
            ct_merge_context_msg=ct_merge_context_msg,
            _call_tool=call_tool,
        )
        agent_data = SimpleNamespace(
            messages=[
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": {"city": "Seattle"}},
                            "id": "call-get_weather-0",
                        }
                    ],
                },
            ],
            tool_calls=[
                FunctionCall(name="get_weather", arguments='{"city": "Seattle"}', tool_call_id="call-get_weather-0")
            ],
            tools_kwargs={},
            metrics={},
            tool_rewards=[],
            prompt_ids=[1, 2, 3],
            response_mask=[],
            response_logprobs=[],
            routed_experts=None,
            image_data=None,
            user_turns=0,
        )

        state = await ToolAgentLoop._handle_processing_tools_state(loop, agent_data)

        assert state == AgentState.GENERATING
        assert agent_data.messages[-1] == {
            "role": "tool",
            "content": '{"temperature": 26.1}',
            "tool_call_id": "call-get_weather-0",
        }
        assert captured_messages[-1] == agent_data.messages[-1]
        assert agent_data.prompt_ids == [1, 2, 3, 41, 42]
        assert agent_data.response_mask == [0, 0]
        assert agent_data.tool_rewards == [1.0]


if __name__ == "__main__":
    unittest.main()
