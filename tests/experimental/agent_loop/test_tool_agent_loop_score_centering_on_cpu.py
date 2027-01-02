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
import math
import random
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import NonTensorData, TensorDict

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, ResponseTopKBuffer, align_response_topk
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall
from verl.experimental.agent_loop.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
from verl.trainer.ppo.score_centering import score_centering_ppo_loss
from verl.utils.tokenizer.continuous_token import ContinuousTokenBuilder, MergeResult
from verl.workers.config import ActorConfig, PolicyLossConfig
from verl.workers.rollout.replica import TokenOutput


def _make_merge(
    kind: str,
    token_ids: list[int],
    appended_token_count: int,
    *,
    removed_prefix_token_count: int = 0,
    inserted_token_ids: list[int] | None = None,
) -> MergeResult:
    return MergeResult(
        token_ids=token_ids,
        removed_prefix_token_count=removed_prefix_token_count,
        inserted_token_ids=inserted_token_ids or [],
        appended_token_count=appended_token_count,
        kind=kind,
    )


def test_align_response_topk_multi_turn_with_ct_edits():
    # Turn 1: assistant generates 2 tokens with 1 CT-inserted boundary token
    m1 = _make_merge("assistant", [100, 99, 10, 11], appended_token_count=2, inserted_token_ids=[99])
    ids, lps, complete = align_response_topk(
        m1,
        assistant_topk_ids=np.array([[10, 5], [11, 6]], dtype=np.int32),
        assistant_topk_log_probs=np.array([[-0.1, -2.3], [-0.2, -1.7]], dtype=np.float32),
        assistant_support_complete=np.array([True, False], dtype=np.bool_),
    )
    assert ids.tolist() == [[0, 1], [10, 5], [11, 6]]
    assert lps[0].tolist() == pytest.approx([-math.log(2), -math.log(2)])
    assert complete.tolist() == [True, True, False]

    # Tool turn: CT trims 1 trailing token, inserts 1 boundary token, appends 2 tool tokens
    m2 = _make_merge(
        "context",
        [100, 99, 10, 98, 20, 21],
        appended_token_count=2,
        removed_prefix_token_count=1,
        inserted_token_ids=[98],
    )
    ids, lps, complete = align_response_topk(m2, ids, lps, complete)
    assert ids.tolist() == [[0, 1], [10, 5], [0, 1], [0, 1], [0, 1]]
    assert complete.tolist() == [True, True, True, True, True]
    for row in (0, 2, 3, 4):
        assert lps[row].tolist() == pytest.approx([-math.log(2), -math.log(2)])

    # Turn 2: assistant generates 2 tokens without support_complete (legacy provider)
    m3 = _make_merge("assistant", [100, 99, 10, 98, 20, 21, 30, 31], appended_token_count=2)
    ids, lps, complete = align_response_topk(
        m3,
        ids,
        lps,
        complete,
        assistant_topk_ids=[[30, 7], [31, 8]],
        assistant_topk_log_probs=[[-0.3, -1.3], [-0.4, -1.1]],
    )
    assert ids.tolist() == [[0, 1], [10, 5], [0, 1], [0, 1], [0, 1], [30, 7], [31, 8]]
    assert complete.tolist() == [True, True, True, True, True, False, False]


def test_align_response_topk_validation_errors():
    m_asst = _make_merge("assistant", [1, 2, 3], appended_token_count=2)
    assert align_response_topk(m_asst) == (None, None, None)

    with pytest.raises(ValueError, match="provided together"):
        align_response_topk(m_asst, assistant_topk_ids=[[2, 3]])

    with pytest.raises(ValueError, match="appended assistant token count"):
        align_response_topk(
            m_asst,
            assistant_topk_ids=[[2, 3]],
            assistant_topk_log_probs=[[-0.1, -2.0]],
        )

    with pytest.raises(ValueError, match="one bool per response token"):
        align_response_topk(
            m_asst,
            assistant_topk_ids=[[2, 3], [4, 5]],
            assistant_topk_log_probs=[[-0.1, -2.0], [-0.2, -1.5]],
            assistant_support_complete=[True, 1],
        )

    ids, lps, complete = align_response_topk(
        m_asst,
        assistant_topk_ids=[[2, 3], [4, 5]],
        assistant_topk_log_probs=[[-0.1, -2.0], [-0.2, -1.5]],
        assistant_support_complete=[True, False],
    )

    m_asst2 = _make_merge("assistant", [1, 2, 3, 6], appended_token_count=1)
    with pytest.raises(ValueError, match="width changed across turns"):
        align_response_topk(
            m_asst2,
            ids,
            lps,
            complete,
            assistant_topk_ids=[[6, 7, 8]],
            assistant_topk_log_probs=[[-0.1, -1.0, -2.0]],
        )

    with pytest.raises(ValueError, match="assistant top-k heads are required"):
        align_response_topk(m_asst2, ids, lps, complete)

    # Zero-token assistant turn keeps accumulated arrays intact
    m_empty = _make_merge("assistant", [1, 2, 3], appended_token_count=0)
    ids2, lps2, complete2 = align_response_topk(m_empty, ids, lps, complete)
    assert ids2.tolist() == ids.tolist()
    assert lps2.tolist() == lps.tolist()
    assert complete2.tolist() == complete.tolist()


def test_response_topk_buffer_tracks_response_metadata_over_random_merges():
    """The top-k stream must stay row-locked to ``align_response_metadata`` for any merge sequence."""
    builder = object.__new__(ContinuousTokenBuilder)  # align_response_metadata does not use instance state
    rng = random.Random(1234)

    for _ in range(200):
        width = rng.choice([1, 3])
        mask: list[int] = []
        logprobs: list[float] = []
        buffer = ResponseTopKBuffer()
        for turn in range(rng.randint(1, 5)):
            # A rollout always generates an assistant turn before it can merge tool context.
            kind = "assistant" if turn == 0 else rng.choice(["assistant", "context"])
            merge = MergeResult(
                token_ids=[],
                appended_token_count=rng.randint(0, 3),
                kind=kind,
                inserted_token_ids=[7] * rng.randint(0, 2),
                removed_prefix_token_count=min(rng.randint(0, 2), len(mask)),
            )
            assistant_ids = assistant_logprobs = assistant_complete = None
            assistant_turn_logprobs = None
            if kind == "assistant":
                rows = merge.appended_token_count
                assistant_ids = np.zeros((rows, width), dtype=np.int32)
                assistant_logprobs = np.zeros((rows, width), dtype=np.float32)
                assistant_complete = np.ones(rows, dtype=np.bool_)
                assistant_turn_logprobs = [0.0] * rows

            buffer.apply(
                merge,
                assistant_topk_ids=assistant_ids,
                assistant_topk_log_probs=assistant_logprobs,
                assistant_support_complete=assistant_complete,
            )
            mask, logprobs = builder.align_response_metadata(
                merge, mask, logprobs, assistant_logprobs=assistant_turn_logprobs
            )

            ids, head_logprobs, complete = buffer.arrays()
            assert len(buffer) == len(mask) == len(ids) == len(head_logprobs) == len(complete)
            assert ids.dtype == np.int32
            assert head_logprobs.dtype == np.float32
            assert complete.dtype == np.bool_

        # Truncation must slice heads and receipts on the same rows the loop truncates.
        limit = len(mask) // 2
        assert [len(part) for part in buffer.arrays(limit=limit)] == [limit, limit, limit]


class _FakeTool:
    def __init__(self, name: str = "calc"):
        self.name = name
        self.tool_schema = OpenAIFunctionToolSchema.model_validate(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": "dummy calculator",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            }
        )


def _make_fake_tool_loop(
    turn_outputs: list[TokenOutput],
    *,
    response_length: int = 16,
    tool_tokens: list[int] | None = None,
    context_removed_prefix: int = 0,
    context_inserted: list[int] | None = None,
) -> ToolAgentLoop:
    loop = object.__new__(ToolAgentLoop)
    loop.prompt_length = 16
    loop.response_length = response_length
    loop.max_user_turns = 4
    loop.max_assistant_turns = 4
    loop.max_parallel_calls = 2
    loop.max_tool_response_length = 256
    loop.tool_response_truncate_side = "right"
    loop.rollout_config = SimpleNamespace(full_determinism=False)
    loop.processor = None

    tool = _FakeTool()
    loop.tools = {tool.name: tool}
    loop.tool_schemas = [tool.tool_schema.model_dump(exclude_unset=True, exclude_none=True)]

    calls = {"gen": 0}

    class _FakeServerManager:
        async def generate(self, **kwargs) -> TokenOutput:
            del kwargs
            out = turn_outputs[calls["gen"]]
            calls["gen"] += 1
            return out

    class _FakeToolParser:
        stop_token_ids: list[int] = []

        async def extract_tool_calls(self, response_ids: list[int], tools: Any):
            del tools
            # Trigger tool call on turn 1 only
            if calls["gen"] == 1:
                return "calling calc", [FunctionCall(name="calc", arguments="{}", tool_call_id="call-1")]
            return f"final:{response_ids}", []

    async def process_multi_modal_info(messages: Any):
        del messages
        return {}

    def _assert_mm_supported(has_mm: bool):
        assert not has_mm

    def _get_mm_processor_kwargs(audios: Any):
        del audios
        return {}

    def build_sglang_video_payload(videos: Any, mm_inputs: Any):
        del videos, mm_inputs
        return None

    async def ct_build_initial_tokens(messages: Any, **kwargs):
        del messages, kwargs
        return [1, 2, 3]

    async def ct_merge_assistant_token(
        runtime_token_ids: list[int],
        assistant_token_ids: list[int],
        response_mask: list[int],
        response_logprobs: list[float] | None = None,
        assistant_logprobs: list[float] | None = None,
    ):
        merged = list(runtime_token_ids) + list(assistant_token_ids)
        mr = _make_merge("assistant", merged, appended_token_count=len(assistant_token_ids))
        new_mask = list(response_mask) + [1] * len(assistant_token_ids)
        new_lps = None
        if response_logprobs is not None:
            new_lps = list(response_logprobs) + list(assistant_logprobs or [0.0] * len(assistant_token_ids))
        return mr, new_mask, new_lps

    async def ct_merge_context_msg(
        previous_messages: Any,
        updated_messages: Any,
        runtime_token_ids: list[int],
        response_mask: list[int],
        response_logprobs: list[float] | None = None,
        tools: Any = None,
    ):
        del previous_messages, updated_messages, tools
        ctx_tokens = list(tool_tokens if tool_tokens is not None else [50, 51])
        ins = list(context_inserted or [])
        base_tokens = runtime_token_ids[:-context_removed_prefix] if context_removed_prefix else list(runtime_token_ids)
        merged = base_tokens + ins + ctx_tokens
        mr = _make_merge(
            "context",
            merged,
            appended_token_count=len(ctx_tokens),
            removed_prefix_token_count=context_removed_prefix,
            inserted_token_ids=ins,
        )
        new_mask = (response_mask[:-context_removed_prefix] if context_removed_prefix else list(response_mask)) + [
            0
        ] * (len(ins) + len(ctx_tokens))
        new_lps = None
        if response_logprobs is not None:
            base_lps = (
                response_logprobs[:-context_removed_prefix] if context_removed_prefix else list(response_logprobs)
            )
            new_lps = base_lps + [0.0] * (len(ins) + len(ctx_tokens))
        return mr, new_mask, new_lps

    async def _call_tool(tool_call: FunctionCall, tools_kwargs: dict[str, Any], agent_data: Any):
        del tool_call, tools_kwargs, agent_data
        return ToolResponse(text="42"), 0.5, {}

    loop.server_manager = _FakeServerManager()
    loop.tool_parser = _FakeToolParser()
    loop.process_multi_modal_info = process_multi_modal_info
    loop._assert_mm_supported = _assert_mm_supported
    loop._get_mm_processor_kwargs = _get_mm_processor_kwargs
    loop.build_sglang_video_payload = build_sglang_video_payload
    loop.ct_build_initial_tokens = ct_build_initial_tokens
    loop.ct_merge_assistant_token = ct_merge_assistant_token
    loop.ct_merge_context_msg = ct_merge_context_msg
    loop._call_tool = _call_tool
    return loop


def test_tool_agent_loop_multi_turn_score_centering_alignment():
    turn1 = TokenOutput(
        token_ids=[10, 11],
        log_probs=[-0.1, -0.2],
        extra_fields={
            "response_topk_ids": np.array([[10, 4], [11, 5]], dtype=np.int32),
            "response_topk_log_probs": np.array([[-0.1, -2.3], [-0.2, -1.7]], dtype=np.float32),
            "response_support_complete": np.array([True, False], dtype=np.bool_),
            "max_global_steps": 1,
        },
    )
    turn2 = TokenOutput(
        token_ids=[20, 21],
        log_probs=[-0.3, -0.4],
        extra_fields={
            "response_topk_ids": np.array([[20, 6], [21, 7]], dtype=np.int32),
            "response_topk_log_probs": np.array([[-0.3, -1.4], [-0.4, -1.1]], dtype=np.float32),
            "response_support_complete": np.array([True, True], dtype=np.bool_),
            "max_global_steps": 2,
        },
    )
    loop = _make_fake_tool_loop([turn1, turn2], tool_tokens=[50, 51])

    output: AgentLoopOutput = asyncio.run(
        loop.run(
            sampling_params={"temperature": 1.0, "topk_log_probs": 2},
            raw_prompt=[{"role": "user", "content": "what is 6*7?"}],
        )
    )

    assert output.num_turns == 4
    assert output.prompt_ids == [1, 2, 3]
    assert output.response_ids == [10, 11, 50, 51, 20, 21]
    assert output.response_mask == [1, 1, 0, 0, 1, 1]
    assert output.extra_fields["max_global_steps"] == 2

    fields = output.as_dict()
    # Full sequence length = P(3) + R(6) = 9; response prediction rows live at indices [2..7]
    assert fields["rollout_topk_ids"].shape == (9, 2)
    assert fields["rollout_topk_ids"].dtype == torch.int32
    assert fields["rollout_topk_log_probs"].dtype == torch.float32
    assert fields["rollout_topk_ids"][0:2].tolist() == [[0, 1], [0, 1]]
    assert fields["rollout_topk_ids"][2:8].tolist() == [[10, 4], [11, 5], [0, 1], [0, 1], [20, 6], [21, 7]]
    assert fields["rollout_topk_ids"][8].tolist() == [0, 1]
    assert fields["rollout_support_complete"].tolist() == [True, True, True, False, True, True, True, True, True]
    assert "response_topk_ids" not in fields["extra_fields"]
    assert "response_topk_log_probs" not in fields["extra_fields"]
    assert "response_support_complete" not in fields["extra_fields"]


def test_tool_agent_loop_seeds_extra_fields_from_first_turn_even_with_only_topk_extras():
    # A provider that reports nothing but sampler heads on turn 1 must still seed the sample's
    # extra fields, so later turns cannot silently replace them.
    topk_extras = {
        "response_topk_ids": np.array([[10, 4]], dtype=np.int32),
        "response_topk_log_probs": np.array([[-0.1, -2.3]], dtype=np.float32),
        "response_support_complete": np.array([True], dtype=np.bool_),
    }
    turn1 = TokenOutput(token_ids=[10], log_probs=[-0.1], extra_fields={**topk_extras, "sample_marker": "first"})
    turn2 = TokenOutput(token_ids=[20], log_probs=[-0.2], extra_fields={**topk_extras, "sample_marker": "second"})
    loop = _make_fake_tool_loop([turn1, turn2], tool_tokens=[50])

    output = asyncio.run(
        loop.run(
            sampling_params={"temperature": 1.0, "topk_log_probs": 2},
            raw_prompt=[{"role": "user", "content": "hi"}],
        )
    )

    assert output.extra_fields["sample_marker"] == "first"


def test_tool_agent_loop_multi_turn_ct_prefix_trim_and_boundary_insert():
    turn1 = TokenOutput(
        token_ids=[10, 11, 12],
        log_probs=[-0.1, -0.2, -0.3],
        extra_fields={
            "response_topk_ids": np.array([[10, 4], [11, 5], [12, 6]], dtype=np.int32),
            "response_topk_log_probs": np.array([[-0.1, -2.3], [-0.2, -1.7], [-0.3, -1.5]], dtype=np.float32),
            "response_support_complete": np.array([True, False, True], dtype=np.bool_),
        },
    )
    turn2 = TokenOutput(
        token_ids=[20],
        log_probs=[-0.25],
        extra_fields={
            "response_topk_ids": np.array([[20, 7]], dtype=np.int32),
            "response_topk_log_probs": np.array([[-0.25, -1.5]], dtype=np.float32),
            "response_support_complete": np.array([False], dtype=np.bool_),
        },
    )
    loop = _make_fake_tool_loop(
        [turn1, turn2],
        tool_tokens=[50],
        context_removed_prefix=1,
        context_inserted=[99],
    )

    output = asyncio.run(
        loop.run(
            sampling_params={"temperature": 1.0, "topk_log_probs": 2},
            raw_prompt=[{"role": "user", "content": "hi"}],
        )
    )

    assert output.response_ids == [10, 11, 99, 50, 20]
    assert output.response_mask == [1, 1, 0, 0, 1]
    fields = output.as_dict()
    assert fields["rollout_topk_ids"][2:7].tolist() == [[10, 4], [11, 5], [0, 1], [0, 1], [20, 7]]
    assert fields["rollout_support_complete"].tolist() == [True, True, True, False, True, True, False, True]


def test_tool_agent_loop_multi_turn_truncation_and_early_tool_termination():
    # Case 1: tool response exceeds response_length -> terminates before committing context merge
    turn1 = TokenOutput(
        token_ids=[10, 11],
        log_probs=[-0.1, -0.2],
        extra_fields={
            "response_topk_ids": np.array([[10, 4], [11, 5]], dtype=np.int32),
            "response_topk_log_probs": np.array([[-0.1, -2.3], [-0.2, -1.7]], dtype=np.float32),
            "response_support_complete": np.array([True, False], dtype=np.bool_),
        },
    )
    loop_early = _make_fake_tool_loop([turn1], response_length=3, tool_tokens=[50, 51])
    out_early = asyncio.run(
        loop_early.run(
            sampling_params={"temperature": 1.0, "topk_log_probs": 2},
            raw_prompt=[{"role": "user", "content": "hi"}],
        )
    )
    assert out_early.response_ids == [10, 11]
    fields_early = out_early.as_dict()
    assert fields_early["rollout_topk_ids"].shape == (5, 2)
    assert fields_early["rollout_topk_ids"][2:4].tolist() == [[10, 4], [11, 5]]

    # Case 2: turn 2 overflows response_length -> sliced cleanly to response_length=5
    turn2 = TokenOutput(
        token_ids=[20, 21, 22],
        log_probs=[-0.3, -0.4, -0.5],
        extra_fields={
            "response_topk_ids": np.array([[20, 6], [21, 7], [22, 8]], dtype=np.int32),
            "response_topk_log_probs": np.array([[-0.3, -1.4], [-0.4, -1.1], [-0.5, -1.0]], dtype=np.float32),
            "response_support_complete": np.array([True, True, False], dtype=np.bool_),
        },
    )
    loop_trunc = _make_fake_tool_loop([turn1, turn2], response_length=5, tool_tokens=[50, 51])
    out_trunc = asyncio.run(
        loop_trunc.run(
            sampling_params={"temperature": 1.0, "topk_log_probs": 2},
            raw_prompt=[{"role": "user", "content": "hi"}],
        )
    )
    assert out_trunc.response_ids == [10, 11, 50, 51, 20]
    fields_trunc = out_trunc.as_dict()
    assert fields_trunc["rollout_topk_ids"].shape == (8, 2)
    assert fields_trunc["rollout_topk_ids"][2:7].tolist() == [[10, 4], [11, 5], [0, 1], [0, 1], [20, 6]]
    assert fields_trunc["rollout_support_complete"].tolist() == [True, True, True, False, True, True, True, True]


@pytest.mark.parametrize("requested_k", [2, 0])
def test_tool_agent_loop_rejects_missing_first_turn_heads_before_truncation(requested_k):
    # Turn 2 alone fills the budget, so comparing only truncated lengths would silently
    # attach its heads to turn 1 and the tool tokens. Also cover unsolicited late heads.
    first = TokenOutput(token_ids=[10, 11], log_probs=[-0.2, -0.2])
    second = TokenOutput(
        token_ids=[20, 21, 22, 23, 24],
        log_probs=[-0.2] * 5,
        extra_fields={
            "response_topk_ids": [[token, 1] for token in range(20, 25)],
            "response_topk_log_probs": [[-0.2, -1.8]] * 5,
        },
    )
    loop = _make_fake_tool_loop([first, second], response_length=5, tool_tokens=[28, 29])
    expected_error = "assistant top-k heads are required" if requested_k else "before truncation"
    with pytest.raises(ValueError, match=expected_error):
        asyncio.run(
            loop.run(
                sampling_params={"topk_log_probs": requested_k},
                raw_prompt=[{"role": "user", "content": "hi"}],
            )
        )


@pytest.mark.parametrize("requested_k", [2, 0])
def test_tool_agent_loop_empty_response_keeps_prompt_separate(requested_k):
    loop = _make_fake_tool_loop([TokenOutput(token_ids=[], log_probs=[])])
    loop.max_assistant_turns = 1
    output = asyncio.run(
        loop.run(
            sampling_params={"topk_log_probs": requested_k},
            raw_prompt=[{"role": "user", "content": "hi"}],
        )
    )
    assert output.prompt_ids == [1, 2, 3]
    assert output.response_ids == output.response_mask == []
    fields = output.as_dict()
    if requested_k:
        assert fields["rollout_topk_ids"].shape == (3, requested_k)
    else:
        assert "rollout_topk_ids" not in fields


def test_single_turn_agent_loop_aligns_and_truncates_topk():
    loop = object.__new__(SingleTurnAgentLoop)
    loop.prompt_length = 8
    loop.response_length = 2
    loop.rollout_config = SimpleNamespace(full_determinism=False)

    class _FakeServerManager:
        async def generate(self, **kwargs) -> TokenOutput:
            del kwargs
            return TokenOutput(
                token_ids=[10, 11],
                log_probs=[-0.1, -0.2],
                extra_fields={
                    "response_topk_ids": np.array([[10, 4], [11, 5]], dtype=np.int32),
                    "response_topk_log_probs": np.array([[-0.1, -2.3], [-0.2, -1.7]], dtype=np.float32),
                    "response_support_complete": np.array([True, False], dtype=np.bool_),
                },
            )

    async def process_multi_modal_info(messages: Any):
        del messages
        return {}

    async def ct_build_initial_tokens(messages: Any, **kwargs):
        del messages, kwargs
        return [1, 2]

    async def ct_merge_assistant_token(
        runtime_token_ids: list[int],
        assistant_token_ids: list[int],
        response_mask: list[int],
        response_logprobs: list[float] | None = None,
        assistant_logprobs: list[float] | None = None,
    ):
        del response_mask
        # CT inserts 1 boundary token, making response length 3 before truncation to 2
        merged = list(runtime_token_ids) + [99] + list(assistant_token_ids)
        mr = _make_merge("assistant", merged, appended_token_count=2, inserted_token_ids=[99])
        mask = [0, 1, 1]
        lps = [0.0] + list(assistant_logprobs) if response_logprobs is not None else None
        return mr, mask, lps

    loop.server_manager = _FakeServerManager()
    loop.process_multi_modal_info = process_multi_modal_info
    loop._assert_mm_supported = lambda has_mm: None
    loop._get_mm_processor_kwargs = lambda audios: {}
    loop.build_sglang_video_payload = lambda videos, mm_inputs: None
    loop.ct_build_initial_tokens = ct_build_initial_tokens
    loop.ct_merge_assistant_token = ct_merge_assistant_token

    output = asyncio.run(
        loop.run(
            sampling_params={"temperature": 1.0, "topk_log_probs": 2},
            raw_prompt=[{"role": "user", "content": "hi"}],
        )
    )
    assert output.response_ids == [99, 10]
    assert output.response_mask == [0, 1]
    fields = output.as_dict()
    assert fields["rollout_topk_ids"].shape == (4, 2)
    assert fields["rollout_topk_ids"][1:3].tolist() == [[0, 1], [10, 4]]
    assert fields["rollout_support_complete"].tolist() == [True, True, True, True]


@pytest.mark.parametrize("loss_type", ["reinforce", "ppo_clip"])
def test_score_centering_ppo_loss_masks_tool_response_tokens(loss_type: str):
    vocab_size = 32
    turn1 = TokenOutput(
        token_ids=[10, 11],
        log_probs=[-0.2, -0.3],
        extra_fields={
            "response_topk_ids": np.array([[10, 4], [11, 5]], dtype=np.int32),
            "response_topk_log_probs": np.array([[-0.2, -1.7], [-0.3, -1.4]], dtype=np.float32),
            "response_support_complete": np.array([True, False], dtype=np.bool_),
        },
    )
    turn2 = TokenOutput(
        token_ids=[20, 21],
        log_probs=[-0.25, -0.35],
        extra_fields={
            "response_topk_ids": np.array([[20, 6], [21, 7]], dtype=np.int32),
            "response_topk_log_probs": np.array([[-0.25, -1.5], [-0.35, -1.2]], dtype=np.float32),
            "response_support_complete": np.array([True, True], dtype=np.bool_),
        },
    )
    loop = _make_fake_tool_loop([turn1, turn2], tool_tokens=[28, 29])
    output = asyncio.run(
        loop.run(
            sampling_params={"temperature": 1.0, "topk_log_probs": 2},
            raw_prompt=[{"role": "user", "content": "hi"}],
        )
    )
    fields = output.as_dict()

    input_ids = torch.cat([fields["prompts"], fields["responses"]])
    seq_len = input_ids.size(0)
    resp_len = fields["responses"].size(0)
    prompt_len = fields["prompts"].size(0)

    def _run_loss(tool_logits_shift: float) -> tuple[torch.Tensor, dict[str, Any], torch.Tensor]:
        torch.manual_seed(0)
        logits = torch.randn(1, seq_len, vocab_size, dtype=torch.float32, requires_grad=True)
        shifted_logits = logits.clone()
        # Change one dummy-head logit per tool row. A shift over the whole vocabulary cancels in softmax.
        tool_row_start = prompt_len - 1 + 2
        with torch.no_grad():
            shifted_logits[0, tool_row_start : tool_row_start + 2, 0] += tool_logits_shift
        shifted_logits = shifted_logits.detach().requires_grad_(True)

        data = TensorDict(
            {
                "prompts": torch.nested.as_nested_tensor([fields["prompts"]], layout=torch.jagged),
                "responses": torch.nested.as_nested_tensor([fields["responses"]], layout=torch.jagged),
                "input_ids": torch.nested.as_nested_tensor([input_ids], layout=torch.jagged),
                "response_mask": torch.nested.as_nested_tensor([fields["response_mask"]], layout=torch.jagged),
                "old_log_probs": torch.nested.as_nested_tensor(
                    [fields["rollout_log_probs"].to(torch.float32)], layout=torch.jagged
                ),
                "advantages": torch.nested.as_nested_tensor(
                    [torch.tensor([1.0, -0.5, 99.0, -99.0, 0.75, -0.25], dtype=torch.float32)],
                    layout=torch.jagged,
                ),
                "rollout_topk_ids": torch.nested.as_nested_tensor([fields["rollout_topk_ids"]], layout=torch.jagged),
                "rollout_topk_log_probs": torch.nested.as_nested_tensor(
                    [fields["rollout_topk_log_probs"]], layout=torch.jagged
                ),
                "rollout_support_complete": torch.nested.as_nested_tensor(
                    [fields["rollout_support_complete"]], layout=torch.jagged
                ),
            },
            batch_size=[1],
        )
        data["dp_size"] = NonTensorData(1)
        data["batch_num_tokens"] = NonTensorData(int(fields["response_mask"].sum().item()))
        data["global_batch_size"] = NonTensorData(1)

        rc = OmegaConf.create(
            {
                "bypass_mode": True,
                "loss_type": loss_type,
                "rollout_is": "token" if loss_type == "reinforce" else None,
                "rollout_is_threshold": 2.0,
                "score_centering": True,
            }
        )
        actor_cfg = ActorConfig(
            strategy="fsdp2",
            rollout_n=1,
            policy_loss=PolicyLossConfig(loss_mode="bypass_mode", rollout_correction=rc),
            loss_agg_mode="token-mean",
            clip_ratio=0.2,
        )

        sc_out = score_centering_ppo_loss(actor_cfg, data=data, student_logits=shifted_logits, data_format="thd")
        # Gather sampled token log_probs matching the full sequence (jagged)
        log_probs_full = torch.log_softmax(shifted_logits.squeeze(0), dim=-1)
        next_tokens = torch.cat([input_ids[1:], input_ids[-1:]])
        sampled_lp = log_probs_full.gather(-1, next_tokens.unsqueeze(-1)).squeeze(-1)

        model_output = {
            "log_probs": torch.nested.as_nested_tensor([sampled_lp], layout=torch.jagged),
            **{k: torch.nested.as_nested_tensor([v.squeeze(0)], layout=torch.jagged) for k, v in sc_out.items()},
        }
        loss, metrics = score_centering_ppo_loss(actor_cfg, model_output=model_output, data=data)
        loss.backward()
        return loss.detach(), metrics, shifted_logits.grad.detach()

    loss_a, metrics_a, grad_a = _run_loss(0.0)
    loss_b, metrics_b, grad_b = _run_loss(10.0)

    assert torch.isfinite(loss_a)
    assert torch.isfinite(grad_a).all()
    assert loss_a.item() == pytest.approx(loss_b.item(), abs=1e-6)
    assert float(metrics_a["actor/sc_correction"].values[0]) == pytest.approx(
        float(metrics_b["actor/sc_correction"].values[0]), abs=1e-6
    )
    # 3 of 4 assistant tokens (turn1[0]=True, turn1[1]=False, turn2[0]=True, turn2[1]=True) are support-aligned
    assert float(metrics_a["actor/sc_support_aligned"].values[0]) == pytest.approx(0.75, abs=1e-6)
    # Gradient at tool-response prediction rows must be strictly zero
    tool_row_start = prompt_len - 1 + 2
    assert torch.all(grad_a[0, tool_row_start : tool_row_start + 2] == 0)
    torch.testing.assert_close(grad_a, grad_b, atol=1e-6, rtol=0)
    assert resp_len == 6
