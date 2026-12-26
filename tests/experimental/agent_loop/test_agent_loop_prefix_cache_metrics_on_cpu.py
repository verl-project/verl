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

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.experimental.agent_loop.agent_loop import AgentLoopManager, AgentLoopMetrics, DictConfigWrap, record_prefill
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.experimental.agent_loop.tools.schemas import ToolResponse
from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.workers.rollout.replica import TokenOutput


def _trajectory_metrics(turns: list[tuple[int, int | None]]) -> dict:
    metrics: dict = {}
    for prompt_len, cached in turns:
        extra_fields = {} if cached is None else {"num_cached_tokens": cached}
        record_prefill(metrics, list(range(prompt_len)), extra_fields)
    return AgentLoopMetrics(**metrics).model_dump()


def test_record_prefill_sums_every_turn():
    # Turn 1 misses, later turns reuse the growing conversation prefix.
    metrics = _trajectory_metrics([(100, 0), (160, 96), (230, 160)])

    assert metrics["num_prefill_tokens"] == 490
    assert metrics["num_cached_tokens"] == 256


def test_record_prefill_keeps_unreported_marker_when_server_reports_nothing():
    metrics = _trajectory_metrics([(100, None), (160, None)])

    assert metrics["num_prefill_tokens"] == 260
    assert metrics["num_cached_tokens"] == -1


def _performance_metrics(per_trajectory: list[dict]) -> dict:
    output = DataProto.from_dict(tensors={"prompts": torch.zeros(len(per_trajectory), 4, dtype=torch.long)})
    return AgentLoopManager._performance_metrics(None, [per_trajectory], output)


def test_hit_rate_counts_only_trajectories_that_report_hits():
    reported = _trajectory_metrics([(100, 0), (200, 150)])
    unreported = _trajectory_metrics([(1000, None)])

    timing = _performance_metrics([reported, unreported])

    assert timing["agent_loop/prefix_cache_hit_rate"] == pytest.approx(150 / 300)
    assert timing["agent_loop/num_prefill_tokens/mean"] == pytest.approx(650)


def test_hit_rate_absent_when_no_trajectory_reports_hits():
    timing = _performance_metrics([_trajectory_metrics([(100, None)])])

    assert "agent_loop/prefix_cache_hit_rate" not in timing


class _TwoTurnServerManager:
    """Answers turn 1 with a tool call and turn 2 with plain text; each turn reports its own prefix-cache hits."""

    def __init__(self, cached_per_turn: list[int]):
        self.cached_per_turn = cached_per_turn
        self.prompt_lengths: list[int] = []

    async def generate(self, request_id: str, *, prompt_ids: list[int], **kwargs: Any) -> TokenOutput:
        del request_id, kwargs
        turn = len(self.prompt_lengths)
        self.prompt_lengths.append(len(prompt_ids))
        token_ids = [_TOOL_CALL_TOKEN] if turn == 0 else [_ANSWER_TOKEN]
        return TokenOutput(
            token_ids=token_ids,
            log_probs=[0.0],
            extra_fields={"num_cached_tokens": self.cached_per_turn[turn]},
        )


_TOOL_CALL_TOKEN = 7
_ANSWER_TOKEN = 8


class _Tokenizer:
    padding_side = "right"

    def apply_chat_template(self, messages: list[dict[str, Any]], **kwargs: Any) -> list[int]:
        del messages, kwargs
        return [101, 102]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        if list(ids) == [_TOOL_CALL_TOKEN]:
            return '<tool_call>{"name": "lookup", "arguments": {"q": "x"}}</tool_call>'
        return "done"


def _two_turn_tool_agent_loop(server_manager: _TwoTurnServerManager) -> ToolAgentLoop:
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 64,
                    "response_length": 64,
                    "full_determinism": False,
                    "multi_turn": {
                        "tool_config_path": None,
                        "format": "hermes",
                        "max_user_turns": None,
                        "max_assistant_turns": None,
                        "max_parallel_calls": 1,
                        "max_tool_response_length": 256,
                        "tool_response_truncate_side": "middle",
                    },
                },
                "model": {"path": "dummy-model", "tokenizer_path": "dummy-model"},
            },
            "data": {"tool_config_path": None, "apply_chat_template_kwargs": {}},
        }
    )
    loop = ToolAgentLoop(
        trainer_config=DictConfigWrap(config),
        server_manager=server_manager,
        tokenizer=_Tokenizer(),
        processor=None,
        dataset_cls=RLHFDataset,
        data_config=DictConfigWrap(config.data),
    )

    # Token bookkeeping is not under test: append generated tokens, and two tokens per tool message.
    async def merge_assistant(runtime_ids, assistant_ids, response_mask, response_logprobs=None, **kwargs):
        del response_logprobs, kwargs
        merged = SimpleNamespace(token_ids=list(runtime_ids) + list(assistant_ids))
        return merged, list(response_mask) + [1] * len(assistant_ids), None

    async def merge_context(previous, updated, runtime_ids, response_mask, response_logprobs=None, **kwargs):
        del previous, updated, response_logprobs, kwargs
        merged = SimpleNamespace(token_ids=list(runtime_ids) + [41, 42], removed_prefix_token_count=0)
        return merged, list(response_mask) + [0, 0], None

    async def call_tool(tool_call, tools_kwargs, agent_data):
        del tool_call, tools_kwargs, agent_data
        return ToolResponse(text="result"), None, {}

    loop.ct_merge_assistant_token = merge_assistant
    loop.ct_merge_context_msg = merge_context
    loop._call_tool = call_tool
    return loop


@pytest.mark.asyncio
async def test_tool_agent_loop_reports_prefix_cache_hits_of_every_turn():
    server_manager = _TwoTurnServerManager(cached_per_turn=[0, 3])
    loop = _two_turn_tool_agent_loop(server_manager)

    output = await loop.run(sampling_params={}, raw_prompt=[{"role": "user", "content": "hi"}])

    # Turn 1 prefills the 2-token prompt; turn 2 prefills prompt + answer + tool message (5 tokens).
    assert server_manager.prompt_lengths == [2, 5]
    assert output.metrics.num_prefill_tokens == 7
    assert output.metrics.num_cached_tokens == 3
