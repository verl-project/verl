# Copyright 2026 Individual Contributor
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

import pytest

from verl.experimental.agent_loop.tool_agent_loop import AgentData, ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall
from verl.utils.tokenizer.continuous_token import ContinuousTokenBuilder
from verl.workers.rollout.replica import TokenOutput


async def _generate_turns(*outputs: TokenOutput) -> AgentData:
    loop = object.__new__(ToolAgentLoop)
    loop.loop = asyncio.get_running_loop()
    loop.continuous_token_builder = ContinuousTokenBuilder(tokenizer=None)
    loop.server_manager = SimpleNamespace(generate=AsyncMock(side_effect=outputs))
    loop.response_length = 64
    loop.max_assistant_turns = len(outputs)
    loop.max_user_turns = None
    loop.max_parallel_calls = 1
    loop.tools = {}
    loop.tool_parser = SimpleNamespace(
        stop_token_ids=[],
        extract_tool_calls=AsyncMock(return_value=("", [FunctionCall(name="lookup", arguments="{}")])),
    )
    data = AgentData(
        messages=[],
        image_data=[],
        video_data=[],
        audio_data=None,
        mm_processor_kwargs=None,
        metrics={},
        request_id="test",
        tools_kwargs={},
    )
    for _ in outputs:
        await loop._handle_generating_state(data, {})
    return data


@pytest.mark.asyncio
@pytest.mark.parametrize(("counts", "expected"), [([None, 3, None, 1], 4), ([None, 0], 0), ([None, None], -1)])
async def test_preemptions_sum_only_reported_counts(counts, expected):
    data = await _generate_turns(*(TokenOutput(token_ids=[1], num_preempted=count) for count in counts))
    assert data.metrics["num_preempted"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("first", "second", "expected"), [(10, 4, 10), (None, 0, 0), (2, 5, 5)])
async def test_max_global_steps_across_turns(first, second, expected):
    data = await _generate_turns(
        TokenOutput(token_ids=[1], extra_fields={"max_global_steps": first}),
        TokenOutput(token_ids=[2], extra_fields={"max_global_steps": second}),
    )
    assert data.extra_fields["max_global_steps"] == expected


@pytest.mark.asyncio
async def test_global_step_range_includes_older_weights_on_later_turns():
    data = await _generate_turns(
        TokenOutput(token_ids=[1], extra_fields={"min_global_steps": 9, "max_global_steps": 10}),
        TokenOutput(token_ids=[2], extra_fields={"min_global_steps": 4, "max_global_steps": 5}),
    )
    assert data.extra_fields["min_global_steps"] == 4
    assert data.extra_fields["max_global_steps"] == 10


def _spec_counts(drafts, accepted, verifies):
    return {
        "spec_num_draft_tokens": drafts,
        "spec_num_accepted_tokens": accepted,
        "spec_num_verify_steps": verifies,
    }


@pytest.mark.asyncio
async def test_speculative_counters_can_first_appear_on_later_turns():
    data = await _generate_turns(
        TokenOutput(token_ids=[1], extra_fields={"session": "first"}),
        TokenOutput(token_ids=[2], extra_fields={"session": "later", **_spec_counts(3, 0, 1)}),
        TokenOutput(token_ids=[3], extra_fields=_spec_counts(2, 1, 1)),
        TokenOutput(token_ids=[4]),
    )
    assert data.extra_fields == {"session": "first", **_spec_counts(5, 1, 2)}


@pytest.mark.asyncio
async def test_speculative_counters_include_the_first_turn_once():
    data = await _generate_turns(
        TokenOutput(token_ids=[1], extra_fields=_spec_counts(2, 1, 1)),
        TokenOutput(token_ids=[2], extra_fields=_spec_counts(3, 2, 1)),
    )
    assert data.extra_fields == _spec_counts(5, 3, 2)


@pytest.mark.asyncio
async def test_incomplete_counters_do_not_skew_the_speculative_acceptance_rate():
    data = await _generate_turns(
        TokenOutput(token_ids=[1], extra_fields={"spec_num_draft_tokens": 2}),
        TokenOutput(token_ids=[2], extra_fields=_spec_counts(3, 1, 1)),
        TokenOutput(token_ids=[3], extra_fields=_spec_counts(4, None, 1)),
    )
    assert data.extra_fields == _spec_counts(3, 1, 1)
