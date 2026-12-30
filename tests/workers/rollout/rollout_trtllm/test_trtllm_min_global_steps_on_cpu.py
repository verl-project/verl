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
"""GPU-free tests for TRTLLMHttpServer admission weight-version tracking (min_global_steps)."""

from __future__ import annotations

import asyncio
import sys
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("ray")

from verl.workers.config import RolloutConfig
from verl.workers.rollout.trtllm import trtllm_async_server


class _FakeSamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _FakeTRTLLM:
    def __init__(self, *, finish_reason: str = "stop", token_ids=None, on_generate=None):
        self.finish_reason = finish_reason
        self.token_ids = [5, 9] if token_ids is None else token_ids
        self.on_generate = on_generate
        self.calls: list[dict] = []
        self.paused = 0
        self.resumed = 0
        self.rpc_calls: list[str] = []

    async def generate_async(self, *, inputs, sampling_params, **kwargs):
        self.calls.append({"inputs": inputs, "sampling_params": sampling_params, **kwargs})
        if self.on_generate is not None:
            await self.on_generate()
        seq_out = SimpleNamespace(token_ids=list(self.token_ids), logprobs=None, finish_reason=self.finish_reason)
        return SimpleNamespace(outputs=[seq_out])

    async def pause_generation(self):
        self.paused += 1

    async def resume_generation(self):
        self.resumed += 1

    async def collective_rpc(self, method: str):
        self.rpc_calls.append(method)


def _stub_tensorrt_llm(monkeypatch):
    root = ModuleType("tensorrt_llm")
    llmapi = ModuleType("tensorrt_llm.llmapi")
    llmapi.SamplingParams = _FakeSamplingParams
    root.llmapi = llmapi
    monkeypatch.setitem(sys.modules, "tensorrt_llm", root)
    monkeypatch.setitem(sys.modules, "tensorrt_llm.llmapi", llmapi)


def _make_server(monkeypatch, *, mode: str = "reset", finish_reason: str = "stop", token_ids=None, on_generate=None):
    _stub_tensorrt_llm(monkeypatch)
    actor_cls = trtllm_async_server.TRTLLMHttpServer.__ray_metadata__.modified_class
    server = object.__new__(actor_cls)
    server.config = RolloutConfig(
        name="trtllm",
        max_model_len=64,
        prompt_length=32,
        response_length=16,
        external_kv_cache_invalidation=mode,
        prefix_cache_namespace="run",
    )
    server._use_torch_sampler = False
    server.sampling_args = {}
    server.is_vlm_model = False
    server.global_steps = 7
    server._generation_allowed = asyncio.Event()
    server._generation_allowed.set()
    server._rejecting = False
    server.llm = _FakeTRTLLM(finish_reason=finish_reason, token_ids=token_ids, on_generate=on_generate)
    return server


@pytest.mark.parametrize("mode", ["reset", "salt"])
def test_trtllm_request_spanning_weight_update_reports_start_and_end_versions(monkeypatch, mode):
    async def main():
        async def advance_weights():
            await server.set_global_steps(8)

        server = _make_server(monkeypatch, mode=mode, on_generate=advance_weights)

        output = await server.generate([1, 2, 3], {"top_k": -1}, "spans")

        assert output.token_ids == [5, 9]
        assert output.extra_fields["min_global_steps"] == 7
        assert output.extra_fields["global_steps"] == 8
        (call,) = server.llm.calls
        if mode == "salt":
            assert call["cache_salt"] == "run:7"
        else:
            assert "cache_salt" not in call

    asyncio.run(main())


def test_trtllm_cancelled_partial_output_reports_start_and_end_versions(monkeypatch):
    """A cancelled (aborted) request returning partial tokens must also include min_global_steps."""

    async def main():
        async def advance_weights():
            await server.set_global_steps(8)

        server = _make_server(
            monkeypatch,
            mode="salt",
            finish_reason="cancelled",
            token_ids=[5, 9],
            on_generate=advance_weights,
        )

        output = await server.generate([1, 2, 3], {"top_k": -1}, "cancelled")

        assert output.stop_reason == "aborted"
        assert output.token_ids == [5, 9]
        assert output.extra_fields["min_global_steps"] == 7
        assert output.extra_fields["global_steps"] == 8
        assert server.llm.calls[0]["cache_salt"] == "run:7"

    asyncio.run(main())


@pytest.mark.parametrize("mode", ["reset", "salt"])
def test_trtllm_request_parked_across_weight_update_captures_post_sync_version(monkeypatch, mode):
    async def main():
        server = _make_server(monkeypatch, mode=mode)
        await server.abort_all_requests()

        task = asyncio.create_task(server.generate([1, 2, 3], {"top_k": -1}, "parked"))
        await asyncio.sleep(0.05)
        assert not task.done()
        assert server.llm.calls == []

        await server.set_global_steps(8)
        await server.resume_generation()

        output = await asyncio.wait_for(task, timeout=5)
        assert output.extra_fields["min_global_steps"] == 8
        assert output.extra_fields["global_steps"] == 8
        (call,) = server.llm.calls
        if mode == "salt":
            assert call["cache_salt"] == "run:8"
        else:
            assert "cache_salt" not in call

    asyncio.run(main())


def test_trtllm_request_admitted_before_first_weight_version_reports_end_version(monkeypatch):
    """Admitted while global_steps is None and finished after the first set_global_steps: min_global_steps
    falls back to the end version rather than reporting None."""

    async def main():
        async def first_version_mid_request():
            await server.set_global_steps(0)

        server = _make_server(monkeypatch, mode="reset", on_generate=first_version_mid_request)
        server.global_steps = None

        output = await server.generate([1, 2, 3], {"top_k": -1}, "early")

        assert output.extra_fields["min_global_steps"] == 0
        assert output.extra_fields["global_steps"] == 0

    asyncio.run(main())


def test_trtllm_rejected_request_at_closed_gate_returns_zero_token_aborted(monkeypatch):
    async def main():
        server = _make_server(monkeypatch, mode="salt")
        await server.abort_all_requests(reject_request=True)

        output = await server.generate([1, 2, 3], {"top_k": -1}, "rejected")

        assert output.token_ids == []
        assert output.stop_reason == "aborted"
        assert output.extra_fields == {"global_steps": 7}
        assert server.llm.calls == []

    asyncio.run(main())


def test_trtllm_local_prefix_cache_salt_decoupled_from_external_invalidation(monkeypatch):
    async def main():
        server = _make_server(monkeypatch, mode="reset")
        server.config = RolloutConfig(
            name="trtllm",
            max_model_len=64,
            prompt_length=32,
            response_length=16,
            external_kv_cache_invalidation="reset",
            prefix_cache_salt={"enable": True, "carried_max_age": 0},
            prefix_cache_namespace="run",
        )

        output = await server.generate([1, 2, 3], {"top_k": -1}, "local-salt")

        assert server.llm.calls[0]["cache_salt"] == "run:7"
        assert output.extra_fields["salt_global_steps"] == 7
        assert output.extra_fields["min_global_steps"] == 7

    asyncio.run(main())
