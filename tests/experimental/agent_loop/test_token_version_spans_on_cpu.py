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
"""CPU unit tests for per-token weight-version span tracking across rollout and agent loops."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopMetrics,
    AgentLoopOutput,
    AgentLoopWorker,
    DictConfigWrap,
    ToolListWrap,
    _InternalAgentLoopOutput,
)
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall
from verl.experimental.agent_loop.tools.base_tool import BaseTool
from verl.experimental.agent_loop.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
from verl.protocol import DataProto
from verl.trainer.ppo.rollout_corr_helper import build_token_weight_versions, compute_span_staleness_mask
from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict
from verl.utils.tokenizer.continuous_token import ContinuousTokenBuilder, MergeResult
from verl.workers.rollout import llm_server
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient, LLMServerClient
from verl.workers.rollout.replica import TokenOutput


class _FakeServer:
    """Minimal Ray-style server actor stub for LLMServerClient.generate tests."""

    def __init__(self, output: TokenOutput):
        self._output = output
        self.generate = SimpleNamespace(remote=self._remote)

    async def _remote(self, **kwargs: Any) -> TokenOutput:
        del kwargs
        return self._output


async def _run_base_client(output: TokenOutput) -> TokenOutput:
    config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"name": "vllm"}}})
    client = LLMServerClient(config=config, load_balancer_handle=None)
    server = _FakeServer(output)

    async def _acquire(request_id: str, **extra: Any):
        del request_id, extra
        return "server-0", server

    client._acquire_server = _acquire
    client._release_server = lambda server_id, request_id=None: None
    return await client.generate(request_id="req-0", prompt_ids=[1, 2], sampling_params={})


def _install_async_segments(monkeypatch: pytest.MonkeyPatch, segments: list[TokenOutput]) -> None:
    pending = iter(segments)

    async def fake_generate(self, request_id, *, prompt_ids, **kwargs):
        del self, request_id, prompt_ids, kwargs
        return next(pending)

    monkeypatch.setattr(llm_server.LLMServerClient, "generate", fake_generate)

    real_sleep = asyncio.sleep

    async def no_wait(_delay, *args, **kwargs):
        return await real_sleep(0, *args, **kwargs)

    monkeypatch.setattr(llm_server.asyncio, "sleep", no_wait)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("token_ids", "extra_fields", "expected_spans"),
    [
        ([10, 11, 12], {"global_steps": 0}, [(0, 3, 0)]),
        ([10, 11], {"global_steps": 5}, [(0, 2, 5)]),
        ([], {"global_steps": 5}, []),
        ([10, 11], {}, []),
        ([10, 11, 12], {"global_steps": 5, "token_version_spans": [(0, 1, 4), (1, 3, 5)]}, [(0, 1, 4), (1, 3, 5)]),
    ],
)
async def test_base_llm_client_records_token_version_spans(token_ids, extra_fields, expected_spans):
    """LLMServerClient records single-segment spans including step 0 and skips empty/unversioned outputs."""
    out = await _run_base_client(
        TokenOutput(token_ids=token_ids, stop_reason="completed", extra_fields=dict(extra_fields))
    )
    assert out.extra_fields["token_version_spans"] == expected_spans


@pytest.mark.asyncio
async def test_fully_async_client_tracks_and_coalesces_partial_rollout_spans(monkeypatch):
    """FullyAsyncLLMServerClient ignores 0-token aborts, coalesces identical adjacent versions, and tracks step 0."""
    segments = [
        TokenOutput(token_ids=[], stop_reason="aborted", extra_fields={"global_steps": 0}),
        TokenOutput(token_ids=[101, 102], stop_reason="aborted", extra_fields={"global_steps": 0}),
        TokenOutput(token_ids=[], stop_reason="abort", extra_fields={"global_steps": 1}),
        TokenOutput(token_ids=[103], stop_reason="aborted", extra_fields={"global_steps": 0}),
        TokenOutput(token_ids=[104, 105], stop_reason="completed", extra_fields={"global_steps": 2}),
    ]
    _install_async_segments(monkeypatch, segments)
    client = FullyAsyncLLMServerClient(config=SimpleNamespace(), load_balancer_handle=None)

    output = await client.generate(request_id="req-async", prompt_ids=[1, 2], sampling_params={})

    assert output.token_ids == [101, 102, 103, 104, 105]
    assert output.extra_fields["min_global_steps"] == 0
    assert output.extra_fields["max_global_steps"] == 2
    assert output.extra_fields["token_version_spans"] == [(0, 3, 0), (3, 5, 2)]


@pytest.mark.asyncio
async def test_fully_async_client_preserves_empty_completed_spans(monkeypatch):
    """All-empty completed output produces empty token_version_spans while keeping global_steps bounds."""
    _install_async_segments(
        monkeypatch,
        [TokenOutput(token_ids=[], stop_reason="completed", extra_fields={"global_steps": 0})],
    )
    client = FullyAsyncLLMServerClient(config=SimpleNamespace(), load_balancer_handle=None)

    output = await client.generate(request_id="req-empty", prompt_ids=[1], sampling_params={})

    assert output.extra_fields["token_version_spans"] == []
    assert output.extra_fields["min_global_steps"] == 0
    assert output.extra_fields["max_global_steps"] == 0


class _FakeTokenizer:
    """Minimal tokenizer for ContinuousTokenBuilder CPU tests."""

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
        tokens = [100]
        for idx, msg in enumerate(messages):
            tokens.append(200 + idx)
            if msg.get("role") == "tool":
                tokens.extend([301, 302])
        if add_generation_prompt:
            tokens.append(101)
        return tokens

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return " ".join(str(t) for t in token_ids)


class _DummyTool(BaseTool):
    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs: Any
    ) -> tuple[ToolResponse, float, dict]:
        del instance_id, parameters, kwargs
        return ToolResponse(text="ok"), 0.0, {}


def _make_tool() -> _DummyTool:
    schema = OpenAIFunctionToolSchema.model_validate(
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "dummy lookup",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    )
    return _DummyTool(config={}, tool_schema=schema)


class _SequenceServerManager:
    def __init__(self, outputs: list[TokenOutput]):
        self._outputs = list(outputs)

    async def generate(self, request_id: str, *, prompt_ids: list[int], sampling_params: dict[str, Any], **kwargs: Any):
        del request_id, prompt_ids, sampling_params, kwargs
        return self._outputs.pop(0)


def _agent_config(response_length: int = 32):
    return OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 32,
                    "response_length": response_length,
                    "full_determinism": False,
                    "multi_turn": {
                        "max_user_turns": None,
                        "max_assistant_turns": None,
                        "max_parallel_calls": 1,
                        "max_tool_response_length": 64,
                        "tool_response_truncate_side": "right",
                        "format": "hermes",
                    },
                }
            },
            "data": {"apply_chat_template_kwargs": {}},
        }
    )


@pytest.mark.asyncio
async def test_explicit_empty_spans_preserved_over_scalar_global_steps(monkeypatch):
    """Explicitly empty token_version_spans=[] must not fall back to scalar global_steps."""
    # Reproduce aborted unversioned tokens followed by a 0-token completion at step 5.
    _install_async_segments(
        monkeypatch,
        [
            TokenOutput(token_ids=[101, 102], stop_reason="aborted", extra_fields={}),
            TokenOutput(token_ids=[], stop_reason="completed", extra_fields={"global_steps": 5}),
        ],
    )
    client = FullyAsyncLLMServerClient(config=SimpleNamespace(), load_balancer_handle=None)
    token_out = await client.generate(request_id="req-unversioned-then-empty", prompt_ids=[1], sampling_params={})

    assert token_out.token_ids == [101, 102]
    assert token_out.extra_fields["global_steps"] == 5
    assert token_out.extra_fields["token_version_spans"] == []

    # SingleTurnAgentLoop must preserve [] (missing version -1) instead of tagging tokens as version 5.
    config = _agent_config(response_length=16)
    single_loop = SingleTurnAgentLoop(
        trainer_config=DictConfigWrap(config),
        server_manager=_SequenceServerManager([token_out]),
        tokenizer=_FakeTokenizer(),
        processor=None,
        dataset_cls=RLHFDataset,
        data_config=DictConfigWrap(config.data),
    )
    single_out = await single_loop.run(sampling_params={}, raw_prompt=[{"role": "user", "content": "hi"}])
    assert single_out.extra_fields["token_version_spans"] == []

    # Staleness masking with default mask_missing_versions=False must keep these unversioned tokens.
    versions = build_token_weight_versions([single_out.extra_fields["token_version_spans"]], response_length=2)
    assert versions.tolist() == [[-1, -1]]
    filtered, _ = compute_span_staleness_mask(
        response_mask=torch.tensor([[1, 1]], dtype=torch.int64),
        token_weight_versions=versions,
        current_step=7,
        max_token_staleness=1,
    )
    assert filtered.tolist() == [[1, 1]]

    # Legacy outputs that omit token_version_spans still fall back to scalar global_steps.
    legacy_out = TokenOutput(token_ids=[101, 102], stop_reason="completed", extra_fields={"global_steps": 5})
    legacy_loop = SingleTurnAgentLoop(
        trainer_config=DictConfigWrap(config),
        server_manager=_SequenceServerManager([legacy_out]),
        tokenizer=_FakeTokenizer(),
        processor=None,
        dataset_cls=RLHFDataset,
        data_config=DictConfigWrap(config.data),
    )
    legacy_res = await legacy_loop.run(sampling_params={}, raw_prompt=[{"role": "user", "content": "hi"}])
    assert legacy_res.extra_fields["token_version_spans"] == [(0, 2, 5)]


@pytest.mark.asyncio
async def test_explicit_empty_spans_with_generated_tokens_not_overwritten_by_scalar(monkeypatch):
    """An attempt with generated tokens and explicit token_version_spans=[] must keep [] and version -1."""
    _install_async_segments(
        monkeypatch,
        [
            TokenOutput(
                token_ids=[101],
                stop_reason="completed",
                extra_fields={"global_steps": 5, "token_version_spans": []},
            )
        ],
    )
    client = FullyAsyncLLMServerClient(config=SimpleNamespace(), load_balancer_handle=None)
    token_out = await client.generate(request_id="req-explicit-empty-with-token", prompt_ids=[1], sampling_params={})

    assert token_out.token_ids == [101]
    assert token_out.extra_fields["global_steps"] == 5
    # Must stay [] rather than falling back to [(0, 1, 5)] via truthiness check.
    assert token_out.extra_fields["token_version_spans"] == []

    versions = build_token_weight_versions([token_out.extra_fields["token_version_spans"]], response_length=1)
    assert versions.tolist() == [[-1]]


@pytest.mark.asyncio
async def test_single_turn_agent_loop_clips_and_shifts_token_version_spans():
    """SingleTurnAgentLoop shifts spans past CT boundary tokens, clips to response_length, and avoids mutating input."""
    raw_extra = {"global_steps": 4, "token_version_spans": [(0, 2, 2), (2, 6, 4)]}
    server = _SequenceServerManager([TokenOutput(token_ids=[11, 12, 13, 14, 15, 16], extra_fields=raw_extra)])
    config = _agent_config(response_length=5)
    loop = SingleTurnAgentLoop(
        trainer_config=DictConfigWrap(config),
        server_manager=server,
        tokenizer=_FakeTokenizer(),
        processor=None,
        dataset_cls=RLHFDataset,
        data_config=DictConfigWrap(config.data),
    )

    class _InsertingBuilder(ContinuousTokenBuilder):
        def merge_assistant_tokens(self, runtime_token_ids: list[int], assistant_token_ids: list[int]) -> MergeResult:
            return MergeResult(
                token_ids=list(runtime_token_ids) + [999] + list(assistant_token_ids),
                appended_token_count=len(assistant_token_ids),
                kind="assistant",
                inserted_token_ids=[999],
            )

    loop.continuous_token_builder = _InsertingBuilder(tokenizer=_FakeTokenizer())
    output = await loop.run(sampling_params={}, raw_prompt=[{"role": "user", "content": "hi"}])

    # Index 0 is the CT-inserted boundary token (response_mask=0); assistant tokens occupy [1, 5).
    assert output.response_mask == [0, 1, 1, 1, 1]
    assert output.extra_fields["token_version_spans"] == [(1, 3, 2), (3, 5, 4)]
    # Original TokenOutput.extra_fields must remain untouched.
    assert raw_extra["token_version_spans"] == [(0, 2, 2), (2, 6, 4)]


@pytest.mark.asyncio
async def test_tool_agent_loop_multi_turn_spans_exclude_tool_tokens_and_handle_ct_trimming():
    """ToolAgentLoop aligns multi-turn spans across tool deltas, CT prefix trimming, and response_length clipping."""
    server = _SequenceServerManager(
        [
            TokenOutput(
                token_ids=[11, 12, 13, 14],
                extra_fields={"global_steps": 1, "token_version_spans": [(0, 2, 0), (2, 4, 1)]},
            ),
            TokenOutput(
                token_ids=[21, 22, 23, 24],
                extra_fields={"global_steps": 3, "token_version_spans": [(0, 1, 2), (1, 4, 3)]},
            ),
        ]
    )
    config = _agent_config(response_length=8)
    loop = ToolAgentLoop(
        trainer_config=DictConfigWrap(config),
        server_manager=server,
        tokenizer=_FakeTokenizer(),
        processor=None,
        dataset_cls=RLHFDataset,
        data_config=DictConfigWrap(config.data),
        tools=ToolListWrap([_make_tool()]),
    )

    class _TrimmingContextBuilder(ContinuousTokenBuilder):
        def _merge_context_token_ids(
            self, runtime_token_ids: list[int], appended_token_ids: list[int], **kwargs: Any
        ) -> MergeResult:
            del kwargs
            # Simulate a chat template dropping 1 trailing assistant boundary token before appending tool delta.
            trimmed = list(runtime_token_ids[:-1]) + list(appended_token_ids)
            return MergeResult(
                token_ids=trimmed,
                appended_token_count=len(appended_token_ids),
                kind="context",
                removed_prefix_token_count=1,
            )

    loop.continuous_token_builder = _TrimmingContextBuilder(tokenizer=_FakeTokenizer())

    calls = {"n": 0}

    async def _extract(response_ids: list[int], tools: list[Any]):
        del response_ids, tools
        calls["n"] += 1
        if calls["n"] == 1:
            return "call", [FunctionCall(name="lookup", arguments="{}")]
        return "done", []

    loop.tool_parser = SimpleNamespace(stop_token_ids=[], extract_tool_calls=_extract)
    output = await loop.run(sampling_params={}, raw_prompt=[{"role": "user", "content": "hi"}])

    # Turn 0 generated 4 tokens at [0, 4): spans (0, 2, 0), (2, 4, 1).
    # Tool merge trimmed 1 trailing assistant token -> turn 0 spans clip to (0, 2, 0), (2, 3, 1),
    # then appended tool tokens with mask 0 before turn 1 assistant tokens.
    spans = output.extra_fields["token_version_spans"]
    assert spans[0] == (0, 2, 0)
    assert spans[1] == (2, 3, 1)
    # Every covered index must belong to an assistant token (response_mask == 1), never a tool token (0),
    # and never exceed response_length.
    covered = set()
    for start, end, _version in spans:
        assert 0 <= start < end <= len(output.response_mask)
        for pos in range(start, end):
            assert output.response_mask[pos] == 1
            covered.add(pos)
    expected_assistant_positions = {i for i, m in enumerate(output.response_mask) if m == 1}
    assert covered == expected_assistant_positions


def test_agent_loop_postprocess_concat_and_tq_serialization_preserve_token_version_spans():
    """AgentLoopWorker._postprocess, DataProto.concat, and AgentLoopOutput.as_dict preserve token_version_spans."""

    def _make_internal(spans: Any) -> _InternalAgentLoopOutput:
        extra = {"turn_scores": [], "tool_rewards": []}
        if spans is not None:
            extra["token_version_spans"] = spans
        return _InternalAgentLoopOutput(
            prompt_ids=torch.tensor([[1, 2]], dtype=torch.long),
            response_ids=torch.tensor([[11, 12, 13, 14]], dtype=torch.long),
            input_ids=torch.tensor([[1, 2, 11, 12, 13, 14]], dtype=torch.long),
            position_ids=torch.tensor([[0, 1, 2, 3, 4, 5]], dtype=torch.long),
            response_mask=torch.tensor([[1, 1, 1, 1]], dtype=torch.long),
            attention_mask=torch.tensor([[1, 1, 1, 1, 1, 1]], dtype=torch.long),
            metrics=AgentLoopMetrics(),
            num_turns=2,
            extra_fields=extra,
        )

    dummy_worker = SimpleNamespace(reward_loop_worker_handles=None, distillation_enabled=False)
    batch_a = AgentLoopWorker._postprocess(dummy_worker, inputs=[_make_internal([(0, 2, 1), (2, 4, 3)])])
    batch_b = AgentLoopWorker._postprocess(dummy_worker, inputs=[_make_internal(None)])

    assert "token_version_spans" in batch_a.non_tensor_batch
    assert "token_version_spans" in batch_b.non_tensor_batch
    merged = DataProto.concat([batch_a, batch_b])
    assert merged.non_tensor_batch["token_version_spans"].shape == (2,)
    assert merged.non_tensor_batch["token_version_spans"][0] == [(0, 2, 1), (2, 4, 3)]
    assert merged.non_tensor_batch["token_version_spans"][1] is None

    # Verify V1 TransferQueue TensorDict packing via AgentLoopOutput.as_dict() + list_of_dict_to_tensordict().
    out_a = AgentLoopOutput(
        prompt_ids=[1, 2],
        response_ids=[11, 12],
        response_mask=[1, 1],
        metrics=AgentLoopMetrics(),
        extra_fields={"token_version_spans": [(0, 2, 0)]},
    ).as_dict()
    out_b = AgentLoopOutput(
        prompt_ids=[1, 2],
        response_ids=[13, 14],
        response_mask=[1, 1],
        metrics=AgentLoopMetrics(),
        extra_fields={"token_version_spans": []},
    ).as_dict()
    td = list_of_dict_to_tensordict([out_a, out_b])
    assert td["extra_fields"][0]["token_version_spans"] == [(0, 2, 0)]
    assert td["extra_fields"][1]["token_version_spans"] == []

    # End-to-end pipeline: DataProto non_tensor_batch -> build_token_weight_versions -> compute_span_staleness_mask.
    versions = build_token_weight_versions(
        merged.non_tensor_batch["token_version_spans"],
        response_length=merged.batch["response_mask"].shape[1],
    )
    filtered, metrics = compute_span_staleness_mask(
        response_mask=merged.batch["response_mask"],
        token_weight_versions=versions,
        current_step=3,
        max_token_staleness=1,
    )
    # Row 0 has spans (0, 2, 1) [staleness 2 -> masked] and (2, 4, 3) [staleness 0 -> kept].
    # Row 1 has None spans (unversioned -> kept by default for backward compatibility).
    assert filtered.tolist() == [[0, 0, 1, 1], [1, 1, 1, 1]]
    assert metrics["rollout_corr/span_staleness_masked_token_fraction"] == pytest.approx(2.0 / 8.0)
