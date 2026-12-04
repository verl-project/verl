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

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.workers.rollout.replica import TokenOutput


def _make_tool_agent_loop(prompt_tokens: list[int], generated_tokens: list[int]) -> ToolAgentLoop:
    loop = ToolAgentLoop.__new__(ToolAgentLoop)
    loop.processor = None
    loop.mm_processor_kwargs = {}
    loop.rollout_config = SimpleNamespace(full_determinism=False)
    loop.prompt_length = 32
    loop.response_length = 32
    loop.max_assistant_turns = None
    loop.max_user_turns = None
    loop.tools = {}
    loop.tool_schemas = []
    loop.tool_parser = SimpleNamespace(
        stop_token_ids=[],
        extract_tool_calls=AsyncMock(return_value=("", [])),
    )
    loop.server_manager = SimpleNamespace(
        generate=AsyncMock(return_value=TokenOutput(token_ids=list(generated_tokens))),
    )
    loop._assert_mm_supported = lambda _has_mm: None
    loop.build_sglang_video_payload = lambda _video_data, _mm_inputs: None
    loop.ct_build_initial_tokens = AsyncMock(return_value=list(prompt_tokens))

    async def _ct_merge_assistant_token(
        prompt_ids, response_ids, response_mask, response_logprobs, assistant_logprobs=None
    ):
        merged = list(prompt_ids) + list(response_ids)
        new_mask = list(response_mask) + [1] * len(response_ids)
        return SimpleNamespace(token_ids=merged), new_mask, response_logprobs

    loop.ct_merge_assistant_token = _ct_merge_assistant_token
    return loop


def test_tool_agent_loop_empty_generation_returns_empty_response_ids():
    """Empty generation (len(response_mask) == 0) must not copy prompt_ids via [-0:]."""
    prompt_tokens = [101, 102, 103, 104, 105]
    loop = _make_tool_agent_loop(prompt_tokens=prompt_tokens, generated_tokens=[])

    output = asyncio.run(
        loop.run(
            sampling_params={"temperature": 0.0},
            raw_prompt=[{"role": "user", "content": "hi"}],
        )
    )

    assert output.prompt_ids == prompt_tokens
    assert output.response_ids == []
    assert output.response_mask == []


def test_tool_agent_loop_non_empty_generation_splits_prompt_and_response():
    prompt_tokens = [101, 102, 103]
    generated_tokens = [201, 202]
    loop = _make_tool_agent_loop(prompt_tokens=prompt_tokens, generated_tokens=generated_tokens)

    output = asyncio.run(
        loop.run(
            sampling_params={"temperature": 0.0},
            raw_prompt=[{"role": "user", "content": "hi"}],
        )
    )

    assert output.prompt_ids == prompt_tokens
    assert output.response_ids == generated_tokens
    assert output.response_mask == [1, 1]
