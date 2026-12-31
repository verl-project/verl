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

"""CPU unit tests for per-sample ``extra_info.tool_selection`` in ``ToolAgentLoop``."""

from __future__ import annotations

import json
from typing import Any, Optional

import numpy as np
import pytest
import torch  # noqa: F401 - ensure torch DLLs initialize before dataset/pyarrow imports on Windows
from omegaconf import OmegaConf

from verl.experimental.agent_loop.agent_loop import DictConfigWrap, ToolListWrap
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.experimental.agent_loop.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.workers.rollout.replica import TokenOutput


def _make_tool_schema(name: str) -> OpenAIFunctionToolSchema:
    return OpenAIFunctionToolSchema.model_validate(
        {
            "type": "function",
            "function": {
                "name": name,
                "description": f"Test tool {name}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "arg": {"type": "string"},
                    },
                    "required": [],
                },
            },
        }
    )


class _RecordingTool:
    """Minimal stateful tool with a real ``OpenAIFunctionToolSchema`` that records calls."""

    def __init__(self, name: str):
        self.name = name
        self.tool_schema = _make_tool_schema(name)
        self.executed_calls: list[dict[str, Any]] = []

    async def create(self, create_kwargs: Optional[dict[str, Any]] = None) -> tuple[str, ToolResponse]:
        del create_kwargs
        return f"{self.name}_instance", ToolResponse()

    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs: Any
    ) -> tuple[ToolResponse, float, dict[str, Any]]:
        del instance_id, kwargs
        self.executed_calls.append(parameters)
        return ToolResponse(text=f"{self.name}:{json.dumps(parameters, sort_keys=True)}"), 1.0, {}

    async def release(self, instance_id: str) -> None:
        del instance_id


class _RecordingTokenizer:
    """Minimal tokenizer that records ``apply_chat_template`` ``tools`` arguments across turns."""

    pad_token = "<pad>"
    padding_side = "right"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._decoded_by_tokens: dict[tuple[int, ...], str] = {}

    def register_generation(self, token_ids: list[int], text: str) -> None:
        self._decoded_by_tokens[tuple(token_ids)] = text

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        add_generation_prompt: bool = True,
        tokenize: bool = True,
        **kwargs: Any,
    ) -> list[int]:
        del tokenize, kwargs
        self.calls.append(
            {
                "messages": [dict(m) for m in messages],
                "tools": tools,
                "add_generation_prompt": add_generation_prompt,
            }
        )
        # Prefix-monotonic token IDs so ContinuousTokenBuilder suffix diffs succeed cleanly.
        tokens = [10 + idx for idx, _ in enumerate(messages)]
        if add_generation_prompt:
            tokens.append(99)
        return tokens

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return self._decoded_by_tokens.get(tuple(ids), "")


class _ScriptedServerManager:
    """Fake rollout server returning scripted assistant generations turn by turn."""

    def __init__(self, tokenizer: _RecordingTokenizer, generations: list[str]) -> None:
        self._turns: list[list[int]] = []
        for turn_idx, text in enumerate(generations):
            token_ids = [200 + turn_idx * 10 + 1, 200 + turn_idx * 10 + 2]
            tokenizer.register_generation(token_ids, text)
            self._turns.append(token_ids)
        self.call_count = 0

    async def generate(
        self,
        request_id: str,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> TokenOutput:
        del request_id, prompt_ids, sampling_params, image_data, video_data, audio_data, mm_processor_kwargs, kwargs
        idx = min(self.call_count, len(self._turns) - 1)
        self.call_count += 1
        token_ids = self._turns[idx]
        return TokenOutput(token_ids=token_ids, log_probs=[0.0] * len(token_ids))


def _build_tool_agent_loop(
    tools_wrap: Optional[ToolListWrap],
    generations: list[str],
) -> tuple[ToolAgentLoop, _RecordingTokenizer, _ScriptedServerManager]:
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 128,
                    "response_length": 128,
                    "full_determinism": False,
                    "multi_turn": {
                        "max_user_turns": 5,
                        "max_assistant_turns": 5,
                        "max_parallel_calls": 4,
                        "max_tool_response_length": 1000,
                        "tool_response_truncate_side": "left",
                        "format": "hermes",
                        "tool_config_path": None,
                    },
                },
                "model": {"path": "dummy-model", "tokenizer_path": "dummy-model"},
            },
            "data": {
                "tool_config_path": None,
                "apply_chat_template_kwargs": {},
            },
        }
    )
    tokenizer = _RecordingTokenizer()
    server_manager = _ScriptedServerManager(tokenizer, generations)
    loop = ToolAgentLoop(
        trainer_config=DictConfigWrap(config),
        server_manager=server_manager,
        tokenizer=tokenizer,
        processor=None,
        dataset_cls=RLHFDataset,
        data_config=DictConfigWrap(config.data),
        tools=tools_wrap,
    )
    return loop, tokenizer, server_manager


def _tool_names(tools_arg: Optional[list[dict[str, Any]]]) -> Optional[list[str]]:
    if tools_arg is None:
        return None
    return [schema["function"]["name"] for schema in tools_arg]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "run_kwargs",
    [
        {},
        {"extra_info": None},
        {"extra_info": {}},
        {"extra_info": {"tool_selection": None}},
    ],
    ids=["missing-extra-info", "none-extra-info", "empty-extra-info", "none-tool-selection"],
)
async def test_tool_selection_none_defaults_to_all_global_tools(run_kwargs: dict[str, Any]) -> None:
    calculator = _RecordingTool("calculator")
    search = _RecordingTool("search")
    weather = _RecordingTool("weather")
    loop, tokenizer, server_manager = _build_tool_agent_loop(
        ToolListWrap([calculator, search, weather]),
        generations=[
            '<tool_call>{"name": "calculator", "arguments": {"x": 3}}</tool_call>',
            "The answer is 3.",
        ],
    )

    out = await loop.run(
        sampling_params={},
        raw_prompt=[{"role": "user", "content": "compute 3"}],
        **run_kwargs,
    )

    assert server_manager.call_count == 2
    assert len(tokenizer.calls) >= 2
    assert _tool_names(tokenizer.calls[0]["tools"]) == ["calculator", "search", "weather"]
    assert _tool_names(tokenizer.calls[1]["tools"]) == ["calculator", "search", "weather"]
    assert all(_tool_names(call["tools"]) == ["calculator", "search", "weather"] for call in tokenizer.calls)
    assert calculator.executed_calls == [{"x": 3}]
    assert out.extra_fields["tool_rewards"] == [1.0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_selection",
    [
        [],
        (),
        np.array([], dtype=object),
        np.array([], dtype=str),
        ["nonexistent_tool"],
        np.array(["nonexistent_a", "nonexistent_b"], dtype=object),
    ],
    ids=[
        "empty-list",
        "empty-tuple",
        "empty-numpy-object",
        "empty-numpy-str",
        "unknown-only-list",
        "unknown-only-multi-numpy",
    ],
)
async def test_tool_selection_empty_disables_all_tools(tool_selection: Any) -> None:
    calculator = _RecordingTool("calculator")
    search = _RecordingTool("search")
    loop, tokenizer, server_manager = _build_tool_agent_loop(
        ToolListWrap([calculator, search]),
        generations=[
            '<tool_call>{"name": "calculator", "arguments": {"x": 7}}</tool_call>',
            "Answering without tools.",
        ],
    )

    out = await loop.run(
        sampling_params={},
        raw_prompt=[{"role": "user", "content": "solve mentally"}],
        extra_info={"tool_selection": tool_selection},
    )

    # Exercises both _handle_pending_state (calls[0]) and _handle_processing_tools_state (calls[1:]).
    assert server_manager.call_count == 2
    assert len(tokenizer.calls) >= 2
    assert tokenizer.calls[0]["tools"] is None
    assert tokenizer.calls[1]["tools"] is None
    assert all(call["tools"] is None for call in tokenizer.calls)
    assert calculator.executed_calls == []
    assert search.executed_calls == []
    assert out.extra_fields["tool_rewards"] == [0.0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_selection", "expected_tools"),
    [
        (["calculator", "search"], ["calculator", "search"]),
        (("search", "weather"), ["search", "weather"]),
        (np.array(["calculator", "search"], dtype=object), ["calculator", "search"]),
        (np.array(["calculator", "search"]), ["calculator", "search"]),
        (np.array(["search"], dtype=object), ["search"]),
        (np.array(["search", "unknown_tool"], dtype=object), ["search"]),
    ],
    ids=[
        "python-list",
        "python-tuple",
        "numpy-object-array",
        "numpy-str-array",
        "numpy-single-element",
        "numpy-mixed-known-unknown",
    ],
)
async def test_tool_selection_multi_element_sequences_and_numpy_arrays(
    tool_selection: Any, expected_tools: list[str]
) -> None:
    calculator = _RecordingTool("calculator")
    search = _RecordingTool("search")
    weather = _RecordingTool("weather")
    code_exec = _RecordingTool("code_exec")
    loop, tokenizer, server_manager = _build_tool_agent_loop(
        ToolListWrap([calculator, search, weather, code_exec]),
        generations=[
            (
                '<tool_call>{"name": "search", "arguments": {"q": "verl"}}</tool_call>'
                '<tool_call>{"name": "code_exec", "arguments": {"cmd": "ls"}}</tool_call>'
            ),
            "Done.",
        ],
    )

    out = await loop.run(
        sampling_params={},
        raw_prompt=[{"role": "user", "content": "find verl"}],
        extra_info={"tool_selection": tool_selection},
    )

    assert server_manager.call_count == 2
    assert len(tokenizer.calls) >= 2
    # Turn 1 (_handle_pending_state) and Turn 2 (_handle_processing_tools_state) must both pass only selected tools.
    assert _tool_names(tokenizer.calls[0]["tools"]) == expected_tools
    assert _tool_names(tokenizer.calls[1]["tools"]) == expected_tools
    assert all(_tool_names(call["tools"]) == expected_tools for call in tokenizer.calls)
    assert search.executed_calls == [{"q": "verl"}]
    assert code_exec.executed_calls == []
    assert out.extra_fields["tool_rewards"] == [1.0, 0.0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tools_mode", "tool_selection"),
    [
        ("none", None),
        ("empty_wrap", None),
        ("none", []),
        ("empty_wrap", np.array([], dtype=object)),
        ("none", ["calculator"]),
        ("empty_wrap", np.array(["calculator", "search"], dtype=object)),
    ],
    ids=[
        "tools-none-sel-none",
        "tools-empty-sel-none",
        "tools-none-sel-empty-list",
        "tools-empty-sel-empty-numpy",
        "tools-none-sel-list",
        "tools-empty-sel-multi-numpy",
    ],
)
async def test_tool_selection_with_no_global_tools_configured(tools_mode: str, tool_selection: Any) -> None:
    tools_wrap = None if tools_mode == "none" else ToolListWrap([])
    loop, tokenizer, server_manager = _build_tool_agent_loop(
        tools_wrap,
        generations=[
            '<tool_call>{"name": "calculator", "arguments": {"x": 1}}</tool_call>',
            "No tools configured.",
        ],
    )

    out = await loop.run(
        sampling_params={},
        raw_prompt=[{"role": "user", "content": "hello"}],
        extra_info={"tool_selection": tool_selection},
    )

    assert server_manager.call_count == 2
    assert len(tokenizer.calls) >= 2
    assert tokenizer.calls[0]["tools"] is None
    assert tokenizer.calls[1]["tools"] is None
    assert all(call["tools"] is None for call in tokenizer.calls)
    assert out.extra_fields["tool_rewards"] == [0.0]
