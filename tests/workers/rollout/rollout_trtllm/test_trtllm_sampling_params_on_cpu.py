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
"""GPU-free tests for TRTLLMHttpServer.generate sampling_params handling."""

from __future__ import annotations

import asyncio
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from omegaconf import OmegaConf

pytest.importorskip("ray")

from verl.workers.config import RolloutConfig
from verl.workers.rollout import llm_server
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient
from verl.workers.rollout.trtllm import trtllm_async_server


class _StrictSamplingParams:
    """Mimics tensorrt_llm.llmapi.SamplingParams by rejecting unknown keys like max_new_tokens."""

    _ALLOWED_KEYS = frozenset(
        {
            "max_tokens",
            "temperature",
            "top_p",
            "top_k",
            "logprobs",
            "repetition_penalty",
            "detokenize",
            "end_id",
            "stop_token_ids",
            "pad_id",
            "include_stop_str_in_output",
        }
    )

    def __init__(self, **kwargs: Any):
        unknown = set(kwargs) - self._ALLOWED_KEYS
        if unknown:
            raise TypeError(f"SamplingParams got unexpected keyword argument(s): {sorted(unknown)}")
        self.kwargs = kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)


class _FakeTRTLLM:
    def __init__(self, *, abort_every: int | None = None):
        self.abort_every = abort_every
        self.calls: list[dict[str, Any]] = []

    async def generate_async(self, *, inputs, sampling_params, **kwargs):
        self.calls.append({"inputs": inputs, "sampling_params": sampling_params, **kwargs})
        granted = sampling_params.kwargs["max_tokens"]
        if self.abort_every is not None and granted > self.abort_every:
            generated = self.abort_every
            finish_reason = "cancelled"
        else:
            generated = granted
            finish_reason = "length"
        seq_out = SimpleNamespace(token_ids=[7] * generated, logprobs=None, finish_reason=finish_reason)
        return SimpleNamespace(outputs=[seq_out])


def _stub_tensorrt_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    root = ModuleType("tensorrt_llm")
    llmapi = ModuleType("tensorrt_llm.llmapi")
    llmapi.SamplingParams = _StrictSamplingParams
    root.llmapi = llmapi
    monkeypatch.setitem(sys.modules, "tensorrt_llm", root)
    monkeypatch.setitem(sys.modules, "tensorrt_llm.llmapi", llmapi)


def _make_server(
    monkeypatch: pytest.MonkeyPatch,
    *,
    prompt_length: int = 32,
    response_length: int = 16,
    max_model_len: int = 64,
    use_torch_sampler: bool = False,
    abort_every: int | None = None,
):
    _stub_tensorrt_llm(monkeypatch)
    actor_cls = trtllm_async_server.TRTLLMHttpServer.__ray_metadata__.modified_class
    server = object.__new__(actor_cls)
    server.config = RolloutConfig(
        name="trtllm",
        max_model_len=max_model_len,
        prompt_length=prompt_length,
        response_length=response_length,
    )
    server._use_torch_sampler = use_torch_sampler
    server.sampling_args = {}
    server.is_vlm_model = False
    server.global_steps = 1
    server._generation_allowed = asyncio.Event()
    server._generation_allowed.set()
    server._rejecting = False
    server.llm = _FakeTRTLLM(abort_every=abort_every)
    return server


def test_trtllm_respects_caller_max_tokens_and_clamps_to_context(monkeypatch):
    async def main():
        server = _make_server(monkeypatch, prompt_length=32, response_length=16, max_model_len=64)

        await server.generate([1, 2, 3, 4], {"max_tokens": 5, "top_k": -1}, "explicit-small")
        assert server.llm.calls[0]["sampling_params"].kwargs["max_tokens"] == 5

        await server.generate(list(range(60)), {"max_tokens": 10, "top_k": -1}, "explicit-clamped")
        assert server.llm.calls[1]["sampling_params"].kwargs["max_tokens"] == 4

        await server.generate([1, 2, 3, 4], {"max_tokens": 0, "top_k": -1}, "explicit-zero")
        assert server.llm.calls[2]["sampling_params"].kwargs["max_tokens"] == 0

    asyncio.run(main())


def test_trtllm_respects_max_new_tokens_and_strips_kwarg(monkeypatch):
    async def main():
        server = _make_server(monkeypatch, prompt_length=32, response_length=16, max_model_len=64)

        await server.generate([1, 2, 3], {"max_new_tokens": 6, "top_k": -1}, "sglang-style")
        sent = server.llm.calls[0]["sampling_params"].kwargs
        assert sent["max_tokens"] == 6
        assert "max_new_tokens" not in sent

        await server.generate([1, 2, 3], {"max_tokens": 4, "max_new_tokens": 9, "top_k": -1}, "both-set")
        sent_both = server.llm.calls[1]["sampling_params"].kwargs
        assert sent_both["max_tokens"] == 4
        assert "max_new_tokens" not in sent_both

    asyncio.run(main())


def test_trtllm_default_budget_when_max_tokens_omitted_or_none(monkeypatch):
    async def main():
        server = _make_server(monkeypatch, prompt_length=32, response_length=16, max_model_len=64)

        # Short prompt: capped by response_length (16).
        await server.generate(list(range(10)), {"top_k": -1}, "default-short")
        assert server.llm.calls[0]["sampling_params"].kwargs["max_tokens"] == 16

        # Prompt exceeding prompt_length: capped by prompt_length + response_length - len(prompt_ids) = 8.
        await server.generate(list(range(40)), {"max_tokens": None, "top_k": -1}, "default-long")
        assert server.llm.calls[1]["sampling_params"].kwargs["max_tokens"] == 8

    asyncio.run(main())


def test_trtllm_tolerates_omitted_top_k_and_preserves_caller_dict(monkeypatch):
    async def main():
        server = _make_server(monkeypatch, use_torch_sampler=True)

        caller_params = {"temperature": 0.7, "max_new_tokens": 5, "logprobs": True}
        snapshot = dict(caller_params)

        await server.generate([1, 2, 3], caller_params, "no-top-k")

        assert caller_params == snapshot
        sent = server.llm.calls[0]["sampling_params"].kwargs
        assert sent["max_tokens"] == 5
        assert sent["logprobs"] == 0
        assert "top_k" not in sent

        await server.generate([1, 2, 3], {"top_k": -1}, "top-k-minus-one")
        assert server.llm.calls[1]["sampling_params"].kwargs["top_k"] == 0

        await server.generate([1, 2, 3], {"top_k": 50}, "top-k-positive")
        assert server.llm.calls[2]["sampling_params"].kwargs["top_k"] == 50

    asyncio.run(main())


def test_trtllm_partial_rollout_resume_enforces_cumulative_response_length(monkeypatch):
    """End-to-end check with FullyAsyncLLMServerClient: TRT-LLM must honor the shrinking
    per-attempt max_tokens budget on abort-resume so total tokens never overshoot response_length."""
    prompt_length = 2048
    response_length = 8192
    max_model_len = 10241
    abort_every = 2000

    async def main():
        server = _make_server(
            monkeypatch,
            prompt_length=prompt_length,
            response_length=response_length,
            max_model_len=max_model_len,
            abort_every=abort_every,
        )

        async def _dispatch(_self, request_id, *, prompt_ids, sampling_params, **kwargs):
            return await server.generate(prompt_ids=prompt_ids, sampling_params=sampling_params, request_id=request_id)

        async def _no_wait(_delay, *args, **kwargs):
            return None

        monkeypatch.setattr(llm_server.LLMServerClient, "generate", _dispatch)
        monkeypatch.setattr(llm_server.asyncio, "sleep", _no_wait)

        cfg = OmegaConf.create(
            {"actor_rollout_ref": {"rollout": {"name": "trtllm", "response_length": response_length}}}
        )
        client = FullyAsyncLLMServerClient(config=cfg, load_balancer_handle=None)
        caller_params = {"temperature": 1.0, "top_k": -1}
        output = await client.generate(
            request_id="req-resume",
            prompt_ids=list(range(136)),
            sampling_params=caller_params,
        )

        grants = [call["sampling_params"].kwargs["max_tokens"] for call in server.llm.calls]
        assert grants == [8192, 6192, 4192, 2192, 192]
        assert len(output.token_ids) == response_length
        assert output.stop_reason == "length"
        assert caller_params == {"temperature": 1.0, "top_k": -1}

    asyncio.run(main())


def test_trtllm_partial_rollout_resume_with_explicit_max_new_tokens(monkeypatch):
    """Caller-specified max_new_tokens must be honored across partial-rollout resumes without
    leaking max_new_tokens into TRT-LLM SamplingParams."""

    async def main():
        server = _make_server(
            monkeypatch,
            prompt_length=256,
            response_length=1024,
            max_model_len=2048,
            abort_every=100,
        )

        async def _dispatch(_self, request_id, *, prompt_ids, sampling_params, **kwargs):
            return await server.generate(prompt_ids=prompt_ids, sampling_params=sampling_params, request_id=request_id)

        async def _no_wait(_delay, *args, **kwargs):
            return None

        monkeypatch.setattr(llm_server.LLMServerClient, "generate", _dispatch)
        monkeypatch.setattr(llm_server.asyncio, "sleep", _no_wait)

        cfg = OmegaConf.create({"actor_rollout_ref": {"rollout": {"name": "trtllm", "response_length": 1024}}})
        client = FullyAsyncLLMServerClient(config=cfg, load_balancer_handle=None)
        caller_params = {"temperature": 1.0, "max_new_tokens": 250}
        output = await client.generate(
            request_id="req-resume-new-tokens",
            prompt_ids=list(range(32)),
            sampling_params=caller_params,
        )

        grants = [call["sampling_params"].kwargs["max_tokens"] for call in server.llm.calls]
        assert grants == [250, 150, 50]
        assert len(output.token_ids) == 250
        assert output.stop_reason == "length"
        assert caller_params == {"temperature": 1.0, "max_new_tokens": 250}

    asyncio.run(main())
