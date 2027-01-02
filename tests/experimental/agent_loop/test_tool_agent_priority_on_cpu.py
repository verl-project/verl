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
"""CPU unit tests for priority forwarding and continuation priority boost in ToolAgentLoop."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import numpy as np
import pytest
from omegaconf import OmegaConf

from verl.experimental.agent_loop.agent_loop import DictConfigWrap, ToolListWrap
from verl.experimental.agent_loop.tool_agent_loop import AgentData, ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall
from verl.experimental.agent_loop.tools.base_tool import BaseTool
from verl.experimental.agent_loop.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.utils.tokenizer.continuous_token import ContinuousTokenBuilder
from verl.workers.config.rollout import MultiTurnConfig
from verl.workers.rollout.replica import TokenOutput


class _RecordingServerManager:
    """Fake server manager that records priority kwargs on every generate call."""

    def __init__(self, responses: list[TokenOutput]):
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def generate(
        self,
        request_id: str,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        **kwargs: Any,
    ) -> TokenOutput:
        self.calls.append(
            {
                "request_id": request_id,
                "prompt_ids": list(prompt_ids),
                "sampling_params": dict(sampling_params),
                "priority_present": "priority" in kwargs,
                "priority": kwargs.get("priority"),
            }
        )
        return self._responses.pop(0)


class _FakeTokenizer:
    """Minimal tokenizer sufficient for ContinuousTokenBuilder multi-turn CPU tests."""

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        tokenize: bool = True,
        **kwargs: Any,
    ) -> list[int]:
        del tools, kwargs
        # Produce deterministic, strictly prefix-extending token ids as messages grow.
        tokens = [100]
        for idx, msg in enumerate(messages):
            role = msg.get("role", "")
            content = str(msg.get("content", ""))
            tokens.append(200 + idx)
            if role == "tool":
                tokens.extend([300 + i for i in range(max(1, len(content) // 4))])
        if add_generation_prompt:
            tokens.append(101)
        return tokens

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return " ".join(str(t) for t in token_ids)


class _DummyTool(BaseTool):
    """Minimal stateless BaseTool subclass returning fixed text."""

    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs: Any
    ) -> tuple[ToolResponse, float, dict]:
        del instance_id, parameters, kwargs
        return ToolResponse(text="tool_ok"), 0.0, {}


def _make_dummy_tool() -> _DummyTool:
    schema = OpenAIFunctionToolSchema.model_validate(
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "dummy lookup tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    )
    return _DummyTool(config={}, tool_schema=schema)


def _make_tool_loop(
    server_manager: _RecordingServerManager,
    *,
    continuation_priority_boost: int = 0,
    full_determinism: bool = False,
    tool_call_turns: int = 0,
    max_assistant_turns: int | None = None,
) -> ToolAgentLoop:
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 64,
                    "response_length": 64,
                    "full_determinism": full_determinism,
                    "multi_turn": {
                        "max_user_turns": None,
                        "max_assistant_turns": max_assistant_turns,
                        "max_parallel_calls": 1,
                        "max_tool_response_length": 128,
                        "tool_response_truncate_side": "right",
                        "format": "hermes",
                        "continuation_priority_boost": continuation_priority_boost,
                    },
                }
            },
            "data": {"apply_chat_template_kwargs": {}},
        }
    )
    loop = ToolAgentLoop(
        trainer_config=DictConfigWrap(config),
        server_manager=server_manager,
        tokenizer=_FakeTokenizer(),
        processor=None,
        dataset_cls=RLHFDataset,
        data_config=DictConfigWrap(config.data),
        tools=ToolListWrap([_make_dummy_tool()]),
    )

    remaining_tool_turns = {"count": tool_call_turns}

    async def _fake_extract_tool_calls(response_ids: list[int], tools: list[Any]):
        del response_ids, tools
        if remaining_tool_turns["count"] > 0:
            remaining_tool_turns["count"] -= 1
            return "calling tool", [FunctionCall(name="lookup", arguments="{}")]
        return "final answer", []

    loop.tool_parser = SimpleNamespace(stop_token_ids=[], extract_tool_calls=_fake_extract_tool_calls)
    return loop


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_priority", [np.int64(7), 0, -5])
async def test_tool_agent_forwards_and_normalizes_priority(raw_priority):
    """ToolAgentLoop forwards normalized Python int priority to server_manager.generate."""
    server = _RecordingServerManager([TokenOutput(token_ids=[11, 12], stop_reason="completed")])
    loop = _make_tool_loop(server, continuation_priority_boost=0)

    await loop.run(
        sampling_params={},
        priority=raw_priority,
        raw_prompt=[{"role": "user", "content": "hi"}],
    )

    assert len(server.calls) == 1
    assert server.calls[0]["priority_present"] is True
    assert server.calls[0]["priority"] == int(raw_priority)
    assert type(server.calls[0]["priority"]) is int


@pytest.mark.asyncio
async def test_tool_agent_default_boost_zero_preserves_priority_across_turns():
    """With default continuation_priority_boost=0, every turn keeps the initial sample priority."""
    server = _RecordingServerManager(
        [
            TokenOutput(token_ids=[11, 12], stop_reason="completed"),
            TokenOutput(token_ids=[13, 14], stop_reason="completed"),
            TokenOutput(token_ids=[15, 16], stop_reason="completed"),
        ]
    )
    loop = _make_tool_loop(server, continuation_priority_boost=0, tool_call_turns=2)

    await loop.run(
        sampling_params={},
        priority=np.int64(12),
        raw_prompt=[{"role": "user", "content": "solve"}],
    )

    assert [call["priority"] for call in server.calls] == [12, 12, 12]
    assert all(type(call["priority"]) is int for call in server.calls)


@pytest.mark.asyncio
async def test_tool_agent_continuation_priority_boost_escalates_per_turn():
    """Post-tool continuation turns subtract assistant_turns * continuation_priority_boost."""
    server = _RecordingServerManager(
        [
            TokenOutput(token_ids=[11, 12], stop_reason="completed"),
            TokenOutput(token_ids=[13, 14], stop_reason="completed"),
            TokenOutput(token_ids=[15, 16], stop_reason="completed"),
        ]
    )
    loop = _make_tool_loop(server, continuation_priority_boost=1000, tool_call_turns=2)

    await loop.run(
        sampling_params={},
        priority=np.int64(500),
        raw_prompt=[{"role": "user", "content": "solve"}],
    )

    assert [call["priority"] for call in server.calls] == [500, -500, -1500]
    assert all(type(call["priority"]) is int for call in server.calls)


@pytest.mark.asyncio
async def test_tool_agent_continuation_boost_preserves_relative_order_within_turn():
    """Continuation turns outrank unstarted samples while preserving per-sample order within a turn."""
    server_a = _RecordingServerManager(
        [TokenOutput(token_ids=[11], stop_reason="completed"), TokenOutput(token_ids=[12], stop_reason="completed")]
    )
    server_b = _RecordingServerManager(
        [TokenOutput(token_ids=[21], stop_reason="completed"), TokenOutput(token_ids=[22], stop_reason="completed")]
    )
    loop_a = _make_tool_loop(server_a, continuation_priority_boost=100, tool_call_turns=1)
    loop_b = _make_tool_loop(server_b, continuation_priority_boost=100, tool_call_turns=1)

    await loop_a.run(sampling_params={}, priority=1, raw_prompt=[{"role": "user", "content": "a"}])
    await loop_b.run(sampling_params={}, priority=2, raw_prompt=[{"role": "user", "content": "b"}])

    a_t0, a_t1 = [c["priority"] for c in server_a.calls]
    b_t0, b_t1 = [c["priority"] for c in server_b.calls]
    assert a_t1 < b_t1 < 0 < a_t0 < b_t0


@pytest.mark.asyncio
async def test_tool_agent_full_determinism_request_id_and_priority():
    """full_determinism uses normalized priority for both det-<priority> request_id and generate()."""
    server = _RecordingServerManager([TokenOutput(token_ids=[11], stop_reason="completed")])
    loop = _make_tool_loop(server, full_determinism=True)

    await loop.run(sampling_params={}, priority=np.int64(9), raw_prompt=[{"role": "user", "content": "hi"}])

    assert server.calls[0]["request_id"] == "det-9"
    assert server.calls[0]["priority"] == 9
    assert type(server.calls[0]["priority"]) is int


def test_multi_turn_config_and_hydra_struct_mode_continuation_priority_boost():
    """rollout.yaml and MultiTurnConfig expose continuation_priority_boost cleanly under Hydra struct mode."""
    rollout_yaml = Path(__file__).resolve().parents[3] / "verl" / "trainer" / "config" / "rollout" / "rollout.yaml"
    cfg = OmegaConf.load(rollout_yaml)
    OmegaConf.set_struct(cfg, True)

    assert cfg.multi_turn.continuation_priority_boost == 0
    cfg.multi_turn.continuation_priority_boost = 2048
    mt_cfg = omega_conf_to_dataclass(cfg.multi_turn)
    assert isinstance(mt_cfg, MultiTurnConfig)
    assert mt_cfg.continuation_priority_boost == 2048

    with pytest.raises(ValueError, match="continuation_priority_boost"):
        MultiTurnConfig(continuation_priority_boost=-1)
    with pytest.raises(ValueError, match="continuation_priority_boost"):
        MultiTurnConfig(continuation_priority_boost=True)


def test_tool_agent_rejects_negative_continuation_priority_boost():
    """ToolAgentLoop rejects negative or boolean continuation_priority_boost even with raw DictConfig."""
    server = _RecordingServerManager([])
    with pytest.raises(ValueError, match="continuation_priority_boost"):
        _make_tool_loop(server, continuation_priority_boost=-10)
    with pytest.raises(ValueError, match="continuation_priority_boost"):
        _make_tool_loop(server, continuation_priority_boost=True)


@pytest.mark.asyncio
async def test_tool_agent_minimal_stub_remains_compatible():
    """Minimal test stubs using object.__new__(ToolAgentLoop) and positional AgentData remain compatible."""
    loop = object.__new__(ToolAgentLoop)
    loop.loop = asyncio.get_running_loop()
    loop.continuous_token_builder = ContinuousTokenBuilder(tokenizer=None)
    server = _RecordingServerManager([TokenOutput(token_ids=[1], stop_reason="completed")])
    loop.server_manager = server
    loop.response_length = 16
    loop.max_assistant_turns = 1
    loop.max_user_turns = None
    loop.max_parallel_calls = 1
    loop.tools = {}
    loop.tool_parser = SimpleNamespace(
        stop_token_ids=[],
        extract_tool_calls=AsyncMock(return_value=("done", [])),
    )

    data = AgentData(
        messages=[],
        image_data=[],
        video_data=[],
        audio_data=None,
        mm_processor_kwargs=None,
        metrics={},
        request_id="stub",
        tools_kwargs={},
    )
    await loop._handle_generating_state(data, {})

    assert server.calls[0]["priority_present"] is True
    assert server.calls[0]["priority"] == 0


@pytest.mark.asyncio
async def test_tool_agent_sibling_sessions_share_priority_with_distinct_routing_keys():
    """Sibling sessions from the same prompt can share a scheduling priority without sharing
    a routing key (request_id), and later turns of each session retain their own routing key."""
    num_siblings = 4
    turns_per_session = 3
    shared_server = _RecordingServerManager(
        [TokenOutput(token_ids=[10 + i], stop_reason="completed") for i in range(num_siblings * turns_per_session)]
    )
    loops = [
        _make_tool_loop(
            shared_server,
            continuation_priority_boost=100,
            full_determinism=False,
            tool_call_turns=turns_per_session - 1,
        )
        for _ in range(num_siblings)
    ]

    await asyncio.gather(
        *(
            loop.run(
                sampling_params={},
                priority=np.int64(7),
                raw_prompt=[{"role": "user", "content": "shared prompt"}],
            )
            for loop in loops
        )
    )

    assert len(shared_server.calls) == num_siblings * turns_per_session
    calls_by_routing_key: dict[str, list[dict[str, Any]]] = {}
    for call in shared_server.calls:
        calls_by_routing_key.setdefault(call["request_id"], []).append(call)

    # All n=4 sibling sessions have distinct routing keys despite sharing priority=7.
    assert len(calls_by_routing_key) == num_siblings
    for routing_key, session_calls in calls_by_routing_key.items():
        assert len(session_calls) == turns_per_session
        assert all(c["request_id"] == routing_key for c in session_calls)
        assert [c["priority"] for c in session_calls] == [7, -93, -193]
        assert all(type(c["priority"]) is int for c in session_calls)
