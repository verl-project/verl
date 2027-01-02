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
"""CPU tests for TRTLLMHttpServer gate recovery after an incomplete pause."""

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("ray")

from verl.workers.rollout.trtllm.trtllm_async_server import TRTLLMHttpServer  # noqa: E402

_SERVER_CLS = TRTLLMHttpServer.__ray_actor_class__


class _FakeLLM:
    def __init__(self, pause_exc=None, resume_exc=None):
        self.pause_calls = 0
        self.resume_calls = 0
        self.rpc_calls = []
        self.pause_exc = pause_exc
        self.resume_exc = resume_exc

    async def pause_generation(self):
        self.pause_calls += 1
        if self.pause_exc is not None:
            raise self.pause_exc

    async def resume_generation(self):
        self.resume_calls += 1
        if self.resume_exc is not None:
            raise self.resume_exc

    async def collective_rpc(self, name):
        self.rpc_calls.append(name)


def _make_server(pause_exc=None, resume_exc=None):
    server = object.__new__(_SERVER_CLS)
    server.global_steps = 1
    server.config = SimpleNamespace(enable_prefix_caching=False)
    server.llm = _FakeLLM(pause_exc=pause_exc, resume_exc=resume_exc)
    server._generation_allowed = asyncio.Event()
    server._generation_allowed.set()
    server._rejecting = False
    return server


def test_pause_failure_resumes_engine_and_restores_gate():
    async def main():
        server = _make_server(pause_exc=RuntimeError("pause failed"))

        with pytest.raises(RuntimeError, match="pause failed"):
            await server.abort_all_requests()

        assert server.llm.pause_calls == 1
        assert server.llm.resume_calls == 1
        assert server._generation_allowed.is_set()
        assert server._rejecting is False

    asyncio.run(main())


def test_pause_failure_keeps_gate_closed_when_resume_fails():
    async def main():
        server = _make_server(
            pause_exc=RuntimeError("pause failed"),
            resume_exc=RuntimeError("resume failed"),
        )

        with pytest.raises(RuntimeError, match="pause failed"):
            await server.abort_all_requests(reject_request=True)

        # The engine may still be paused, so new requests must not be admitted.
        assert not server._generation_allowed.is_set()
        # Restore the declared policy; keep the gate closed until resume_generation().
        assert server._rejecting is False

    asyncio.run(main())


def test_failed_second_abort_keeps_already_closed_gate():
    async def main():
        server = _make_server()
        await server.abort_all_requests()
        assert not server._generation_allowed.is_set()

        server.llm.pause_generation = _FakeLLM(pause_exc=RuntimeError("pause failed")).pause_generation
        server.llm.resume_generation = _FakeLLM(resume_exc=RuntimeError("resume failed")).resume_generation

        with pytest.raises(RuntimeError, match="pause failed"):
            await server.abort_all_requests(reject_request=True)

        assert not server._generation_allowed.is_set()
        assert server._rejecting is False

    asyncio.run(main())


def test_successful_abort_still_keeps_gate_closed_until_resume():
    async def main():
        server = _make_server()

        await server.abort_all_requests()

        assert server.llm.pause_calls == 1
        assert server.llm.rpc_calls == ["wait_for_engine_idle"]
        assert not server._generation_allowed.is_set()

        await server.resume_generation()
        assert server.llm.resume_calls == 1
        assert server._generation_allowed.is_set()

    asyncio.run(main())
