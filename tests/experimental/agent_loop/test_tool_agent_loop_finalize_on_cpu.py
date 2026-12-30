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

from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.workers.rollout.replica import TokenOutput


class _StubServerManager:
    def __init__(self, outputs: list[TokenOutput]):
        self._outputs = list(outputs)
        self.calls = 0

    async def generate(self, **kwargs: Any) -> TokenOutput:
        output = self._outputs[self.calls]
        self.calls += 1
        return output


class _StubToolParser:
    stop_token_ids: list[int] = []

    async def extract_tool_calls(self, responses_ids: list[int], tools: Any = None):
        return "", []


def _make_stub_loop(outputs: list[TokenOutput], response_length: int = 16) -> ToolAgentLoop:
    loop = ToolAgentLoop.__new__(ToolAgentLoop)
    loop.rollout_config = SimpleNamespace(full_determinism=False)
    loop.max_user_turns = 4
    loop.max_assistant_turns = 4
    loop.max_parallel_calls = 4
    loop.max_tool_response_length = 128
    loop.tool_response_truncate_side = "right"
    loop.tools = {}
    loop.tool_schemas = []
    loop.tool_parser = _StubToolParser()
    loop.tool_parser_name = "hermes"
    loop.prompt_length = 16
    loop.response_length = response_length
    loop.server_manager = _StubServerManager(outputs)

    async def _process_mm(messages):
        return {}

    def _get_mm_kwargs(audios):
        return {}

    def _assert_mm_supported(has_mm):
        return None

    async def _ct_build_initial_tokens(messages, **kwargs):
        return [101, 102, 103]

    def _build_sglang_video_payload(videos, mm_inputs):
        return None

    async def _ct_merge_assistant_token(
        prompt_ids, response_ids, response_mask, response_logprobs, assistant_logprobs=None
    ):
        merged_ids = list(prompt_ids) + list(response_ids)
        merged_mask = list(response_mask) + [1] * len(response_ids)
        merged_lp = None
        if response_logprobs is not None or assistant_logprobs is not None:
            merged_lp = list(response_logprobs or []) + list(assistant_logprobs or [])
        return SimpleNamespace(token_ids=merged_ids), merged_mask, merged_lp

    loop.process_multi_modal_info = _process_mm
    loop._get_mm_processor_kwargs = _get_mm_kwargs
    loop._assert_mm_supported = _assert_mm_supported
    loop.ct_build_initial_tokens = _ct_build_initial_tokens
    loop.build_sglang_video_payload = _build_sglang_video_payload
    loop.ct_merge_assistant_token = _ct_merge_assistant_token
    return loop


class TestToolAgentLoopFinalizeOnCpu(unittest.IsolatedAsyncioTestCase):
    async def test_empty_generation_returns_empty_response_ids(self) -> None:
        loop = _make_stub_loop([TokenOutput(token_ids=[], log_probs=[])])

        output = await loop.run(
            sampling_params={},
            raw_prompt=[{"role": "user", "content": "hi"}],
        )

        assert output.prompt_ids == [101, 102, 103]
        assert output.response_ids == []
        assert output.response_mask == []

    async def test_multi_turn_max_global_steps_stays_monotonic(self) -> None:
        loop = _make_stub_loop(
            [
                TokenOutput(token_ids=[201], extra_fields={"max_global_steps": 10}),
                TokenOutput(token_ids=[202], extra_fields={"max_global_steps": 8}),
            ]
        )
        agent_data = AgentData(
            messages=[{"role": "user", "content": "hi"}],
            image_data=None,
            video_data=None,
            audio_data=None,
            mm_processor_kwargs={},
            metrics={},
            request_id="req-1",
            tools_kwargs={},
        )
        agent_data.prompt_ids = [101, 102, 103]

        state1 = await loop._handle_generating_state(agent_data, sampling_params={})
        assert state1 == AgentState.TERMINATED
        assert agent_data.extra_fields["max_global_steps"] == 10

        state2 = await loop._handle_generating_state(agent_data, sampling_params={})
        assert state2 == AgentState.TERMINATED
        assert agent_data.extra_fields["max_global_steps"] == 10

    async def test_multi_turn_spec_decode_extra_keys_accumulated_when_absent_on_turn_one(self) -> None:
        loop = _make_stub_loop(
            [
                TokenOutput(token_ids=[201], extra_fields={"max_global_steps": 0}),
                TokenOutput(
                    token_ids=[202],
                    extra_fields={
                        "max_global_steps": 3,
                        "spec_num_draft_tokens": 5,
                        "spec_num_accepted_tokens": 4,
                        "spec_num_verify_steps": 2,
                    },
                ),
                TokenOutput(
                    token_ids=[203],
                    extra_fields={
                        "spec_num_draft_tokens": None,
                        "spec_num_accepted_tokens": 1,
                        "spec_num_verify_steps": 1,
                    },
                ),
            ]
        )
        agent_data = AgentData(
            messages=[{"role": "user", "content": "hi"}],
            image_data=None,
            video_data=None,
            audio_data=None,
            mm_processor_kwargs={},
            metrics={},
            request_id="req-2",
            tools_kwargs={},
        )
        agent_data.prompt_ids = [101, 102, 103]

        await loop._handle_generating_state(agent_data, sampling_params={})
        assert agent_data.extra_fields["max_global_steps"] == 0

        await loop._handle_generating_state(agent_data, sampling_params={})
        assert agent_data.extra_fields["max_global_steps"] == 3
        assert agent_data.extra_fields["spec_num_draft_tokens"] == 5
        assert agent_data.extra_fields["spec_num_accepted_tokens"] == 4
        assert agent_data.extra_fields["spec_num_verify_steps"] == 2

        await loop._handle_generating_state(agent_data, sampling_params={})
        assert agent_data.extra_fields["spec_num_draft_tokens"] == 5
        assert agent_data.extra_fields["spec_num_accepted_tokens"] == 5
        assert agent_data.extra_fields["spec_num_verify_steps"] == 3
