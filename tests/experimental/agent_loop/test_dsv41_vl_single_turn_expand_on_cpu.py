# Copyright 2026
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

"""SingleTurnAgentLoop builder-expansion hook (DeepSeek-V4.1 VL) CPU tests.

The generic loop must apply ``continuous_token_builder.expand_prompt_tokens``
when present and leave text-only builders untouched. These tests fake the
builder; the real builder math is covered in
``tests/utils/tokenizer/test_deepseek_v41_image_processor_on_cpu.py``.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from verl.experimental.agent_loop.agent_loop import DictConfigWrap
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
from verl.utils.tokenizer.continuous_token import MergeResult
from verl.workers.rollout.replica import TokenOutput


class _FakeServerManager:
    """Return one response token and no routed experts unless a test overrides."""

    routed_experts: Any = None

    async def generate(
        self,
        request_id: str,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        **kwargs: Any,
    ) -> TokenOutput:
        del request_id, sampling_params, kwargs
        return TokenOutput(
            token_ids=[11, 12],
            log_probs=[0.0, 0.0],
            routed_experts=self.routed_experts,
        )


class _FakeTokenizer:
    padding_side = "right"

    def apply_chat_template(self, messages, **kwargs):
        del messages, kwargs
        return [101, 102]

    def pad(self, encoded_inputs, *, padding, max_length, return_tensors, return_attention_mask):
        del padding, return_tensors
        input_ids = encoded_inputs["input_ids"][:max_length]
        pad_len = max_length - len(input_ids)
        output = {"input_ids": torch.tensor([input_ids + [0] * pad_len], dtype=torch.long)}
        if return_attention_mask:
            output["attention_mask"] = torch.tensor([[1] * len(input_ids) + [0] * pad_len], dtype=torch.long)
        return output

    def decode(self, ids, skip_special_tokens=True):
        del ids, skip_special_tokens
        return "<decoded>"


class _FakeBuilder:
    """Text builder: no expand_prompt_tokens -> generic path, multi_modal_inputs=None.

    ``SingleTurnAgentLoop.run`` always merges the assistant tokens through the
    builder, so the double must implement the runtime merge/align API surface.
    """

    def supports_multimodal(self):
        return False

    def build_initial_tokens(self, messages, **kwargs):
        del messages, kwargs
        return [101, 102]

    def merge_assistant_tokens(self, runtime_token_ids, assistant_token_ids):
        merged = list(runtime_token_ids) + list(assistant_token_ids)
        return MergeResult(token_ids=merged, appended_token_count=len(assistant_token_ids), kind="assistant")

    def align_response_metadata(self, merge_result, response_mask, response_logprobs=None, *, assistant_logprobs=None):
        del response_logprobs
        # Mirror ContinuousTokenBuilder.align_response_metadata for kind="assistant".
        aligned_mask = list(response_mask) + [1] * merge_result.appended_token_count
        aligned_logprobs = None
        if assistant_logprobs is not None:
            if len(assistant_logprobs) != merge_result.appended_token_count:
                raise ValueError("assistant_logprobs length mismatch in fake builder")
            aligned_logprobs = list(assistant_logprobs)
        return aligned_mask, aligned_logprobs


class _ExpandingBuilder(_FakeBuilder):
    """VL builder double: expands one placeholder (id 129) into three tokens."""

    def __init__(self, *, fail_length: bool = False):
        self.fail_length = fail_length

    def build_initial_tokens(self, messages, *, mm_inputs_out=None, **kwargs):
        del messages, kwargs
        mm_inputs_out["rendered_text"] = "<rendered>"
        return [7, 129, 8]

    def expand_prompt_tokens(self, rendered_text, images, compact_ids):
        assert rendered_text == "<rendered>"
        assert compact_ids == [7, 129, 8]
        if self.fail_length:
            return list(range(64)), [-1] * 64, []
        # One image of span 3 -> expanded length 5.
        return [7, 129, 129, 129, 8], [-1, 1, 1, 1, -1], ["image-record"]


class _RecordInputServerManager(_FakeServerManager):
    def __init__(self):
        self.seen_prompt_ids = None

    async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
        self.seen_prompt_ids = list(prompt_ids)
        return await super().generate(request_id, prompt_ids=prompt_ids, sampling_params=sampling_params, **kwargs)


def _make_loop(builder, server_manager=None) -> SingleTurnAgentLoop:
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {"prompt_length": 16, "response_length": 16, "multi_turn": {"tool_config_path": None}},
                "model": {"path": "dummy-model", "tokenizer_path": "dummy-model"},
            },
            "data": {"tool_config_path": None, "apply_chat_template_kwargs": {}},
        }
    )
    loop = SingleTurnAgentLoop(
        trainer_config=DictConfigWrap(config),
        server_manager=server_manager or _FakeServerManager(),
        tokenizer=_FakeTokenizer(),
        processor=None,
        dataset_cls=None,
        data_config=DictConfigWrap(config.data),
    )
    # AgentLoopBase.__init__ builds a real builder; replace it with the fake under test.
    loop.continuous_token_builder = builder
    return loop


def test_text_builder_keeps_generic_path_on_cpu():
    asyncio.run(_test_text_builder_keeps_generic_path_on_cpu_impl())


async def _test_text_builder_keeps_generic_path_on_cpu_impl():
    loop = _make_loop(_FakeBuilder())
    out = await loop.run(sampling_params={}, raw_prompt=[{"role": "user", "content": "hi"}])
    assert out.prompt_ids == [101, 102]
    assert out.multi_modal_inputs is None


def test_expanding_builder_rewrites_prompt_and_fills_features_on_cpu():
    asyncio.run(_test_expanding_builder_rewrites_prompt_and_fills_features_on_cpu_impl())


async def _test_expanding_builder_rewrites_prompt_and_fills_features_on_cpu_impl():
    server = _RecordInputServerManager()
    loop = _make_loop(_ExpandingBuilder(), server_manager=server)
    out = await loop.run(sampling_params={}, raw_prompt=[{"role": "user", "content": "hi"}])
    # The rollout engine saw the compact prompt; the trainer gets the expansion.
    assert server.seen_prompt_ids == [7, 129, 8]
    assert out.prompt_ids == [7, 129, 129, 129, 8]
    types = out.multi_modal_inputs["token_types"]
    assert types.shape == (1, 5)
    assert types[0].tolist() == [-1, 1, 1, 1, -1]
    assert out.multi_modal_inputs["images"] == ["image-record"]


def test_expanding_builder_overlong_prompt_raises_on_cpu():
    asyncio.run(_test_expanding_builder_overlong_prompt_raises_on_cpu_impl())


async def _test_expanding_builder_overlong_prompt_raises_on_cpu_impl():
    loop = _make_loop(_ExpandingBuilder(fail_length=True))
    with pytest.raises(ValueError, match="exceeding"):
        await loop.run(sampling_params={}, raw_prompt=[{"role": "user", "content": "hi"}])


def test_expanding_builder_routed_experts_rejected_on_cpu():
    asyncio.run(_test_expanding_builder_routed_experts_rejected_on_cpu_impl())


async def _test_expanding_builder_routed_experts_rejected_on_cpu_impl():
    server = _FakeServerManager()
    # shape [tokens, layers, topk]; non-None is enough to trigger the guard.
    server.routed_experts = np.zeros((3, 2, 2), dtype=np.int16)
    loop = _make_loop(_ExpandingBuilder(), server_manager=server)
    with pytest.raises(ValueError, match="routed-experts"):
        await loop.run(sampling_params={}, raw_prompt=[{"role": "user", "content": "hi"}])
