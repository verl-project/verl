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

import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from verl.workers.rollout.trtllm_rollout.trtllm_async_server import TRTLLMHttpServer


def _make_server():
    server_cls = getattr(TRTLLMHttpServer, "__ray_metadata__", None)
    cls = server_cls.modified_class if server_cls is not None else TRTLLMHttpServer
    server = object.__new__(cls)
    server.config = SimpleNamespace(
        response_length=128,
        prompt_length=256,
        max_model_len=512,
        external_kv_cache_invalidation="reset",
    )
    server.global_steps = 0
    server.is_vlm_model = False
    server._use_torch_sampler = False
    server.sampling_args = {
        "detokenize": False,
        "end_id": -1,
        "pad_id": 0,
        "stop_token_ids": [151645, 151643],
        "include_stop_str_in_output": True,
    }
    server._park_until_allowed = AsyncMock(return_value=None)
    fake_output = SimpleNamespace(
        outputs=[SimpleNamespace(token_ids=[10, 11], logprobs=None, finish_reason="stop")],
    )
    server.llm = SimpleNamespace(generate_async=AsyncMock(return_value=fake_output))
    return server


@pytest.mark.asyncio
async def test_generate_merges_caller_stop_token_ids_and_respects_max_tokens(monkeypatch):
    """Caller stop_token_ids (e.g. tool parser stop tokens) and max_tokens must not be clobbered."""
    captured: list[dict] = []

    class FakeSamplingParams:
        def __init__(self, **kwargs):
            captured.append(kwargs)

    fake_llmapi = types.ModuleType("tensorrt_llm.llmapi")
    fake_llmapi.SamplingParams = FakeSamplingParams
    fake_trtllm = types.ModuleType("tensorrt_llm")
    fake_trtllm.llmapi = fake_llmapi
    monkeypatch.setitem(sys.modules, "tensorrt_llm", fake_trtllm)
    monkeypatch.setitem(sys.modules, "tensorrt_llm.llmapi", fake_llmapi)

    server = _make_server()
    caller_params = {
        "top_k": -1,
        "logprobs": False,
        "stop_token_ids": [151668, 151645],
        "max_tokens": 32,
    }
    caller_snapshot = dict(caller_params)

    await server.generate(prompt_ids=[1, 2, 3, 4], sampling_params=caller_params, request_id="req-1")

    assert len(captured) == 1
    assert captured[0]["stop_token_ids"] == [151668, 151645, 151643]
    assert captured[0]["max_tokens"] == 32
    assert captured[0]["top_k"] == 0
    # Caller's dict must not be mutated across turns.
    assert caller_params == caller_snapshot


@pytest.mark.asyncio
async def test_generate_clamps_caller_max_new_tokens_and_uses_default_when_omitted(monkeypatch):
    """Caller max_new_tokens is clamped to available context; omitting max_tokens uses response_length budget."""
    captured: list[dict] = []

    class FakeSamplingParams:
        def __init__(self, **kwargs):
            captured.append(kwargs)

    fake_llmapi = types.ModuleType("tensorrt_llm.llmapi")
    fake_llmapi.SamplingParams = FakeSamplingParams
    fake_trtllm = types.ModuleType("tensorrt_llm")
    fake_trtllm.llmapi = fake_llmapi
    monkeypatch.setitem(sys.modules, "tensorrt_llm", fake_trtllm)
    monkeypatch.setitem(sys.modules, "tensorrt_llm.llmapi", fake_llmapi)

    server = _make_server()
    await server.generate(
        prompt_ids=[1] * 500,
        sampling_params={"max_new_tokens": 100},
        request_id="req-clamp",
    )
    assert captured[-1]["max_tokens"] == 12
    assert "max_new_tokens" not in captured[-1]
    assert captured[-1]["stop_token_ids"] == [151645, 151643]

    await server.generate(
        prompt_ids=[1] * 10,
        sampling_params={},
        request_id="req-default",
    )
    assert captured[-1]["max_tokens"] == 128
