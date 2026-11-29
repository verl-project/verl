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
"""GPU-free tests for the TRTLLMHttpServer generation gate."""

import asyncio
from types import SimpleNamespace

import pytest

from verl.workers.rollout.trtllm_rollout.trtllm_async_server import TRTLLMHttpServer


class _FakeLLM:
    def __init__(
        self,
        *,
        pause_exc: BaseException | None = None,
        resume_exc: BaseException | None = None,
        block_pause: bool = False,
    ):
        self.pause_exc = pause_exc
        self.resume_exc = resume_exc
        self.block_pause = block_pause
        self.pause_started = asyncio.Event()
        self.paused = False
        self.pause_calls = 0
        self.resume_calls = 0
        self.rpc_calls: list[str] = []

    async def pause_generation(self):
        self.pause_calls += 1
        self.paused = True
        self.pause_started.set()
        if self.block_pause:
            await asyncio.sleep(30.0)
        if self.pause_exc is not None:
            raise self.pause_exc

    async def resume_generation(self):
        self.resume_calls += 1
        if self.resume_exc is not None:
            raise self.resume_exc
        self.paused = False

    async def collective_rpc(self, method: str, **kwargs):
        self.rpc_calls.append(method)


def _make_server(llm: _FakeLLM) -> TRTLLMHttpServer:
    server = object.__new__(TRTLLMHttpServer.__ray_metadata__.modified_class)
    server.config = SimpleNamespace(enable_prefix_caching=False)
    server.global_steps = 7
    server._generation_allowed = asyncio.Event()
    server._generation_allowed.set()
    server._rejecting = False
    server.llm = llm
    return server


def test_abort_restores_gate_on_pause_exception():
    async def main():
        llm = _FakeLLM(pause_exc=RuntimeError("pause failed"))
        server = _make_server(llm)

        with pytest.raises(RuntimeError, match="pause failed"):
            await server.abort_all_requests(reject_request=True)

        assert llm.resume_calls == 1
        assert llm.paused is False
        assert server._generation_allowed.is_set()
        assert server._rejecting is False
        assert await asyncio.wait_for(server._park_until_allowed("r1"), timeout=1.0) is None

    asyncio.run(main())


def test_abort_keeps_gate_closed_when_resume_rollback_fails():
    async def main():
        llm = _FakeLLM(
            pause_exc=RuntimeError("pause failed"),
            resume_exc=RuntimeError("resume failed"),
        )
        server = _make_server(llm)

        with pytest.raises(RuntimeError, match="pause failed"):
            await server.abort_all_requests(reject_request=True)

        assert llm.resume_calls == 1
        assert llm.paused is True
        assert not server._generation_allowed.is_set()
        assert server._rejecting is False

    asyncio.run(main())


def test_abort_restores_gate_on_cancellation():
    async def main():
        llm = _FakeLLM(block_pause=True)
        server = _make_server(llm)

        abort_task = asyncio.create_task(server.abort_all_requests())
        await llm.pause_started.wait()

        # A request arriving while pause_generation is in flight parks behind the gate.
        parked = asyncio.create_task(server._park_until_allowed("r1"))
        await asyncio.sleep(0.02)
        assert not parked.done()

        abort_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await abort_task

        assert llm.resume_calls == 1
        assert llm.paused is False
        assert server._generation_allowed.is_set()
        assert server._rejecting is False
        assert await asyncio.wait_for(parked, timeout=1.0) is None

    asyncio.run(main())


def test_rejecting_abort_wakes_already_parked_requests():
    async def main():
        server = _make_server(_FakeLLM())
        await server.abort_all_requests(reject_request=False)

        parked = asyncio.create_task(server._park_until_allowed("r1"))
        await asyncio.sleep(0.02)
        assert not parked.done()

        await server.abort_all_requests(reject_request=True)

        result = await asyncio.wait_for(parked, timeout=1.0)
        assert result is not None
        assert result.stop_reason == "aborted"
        assert result.token_ids == []
        assert result.extra_fields["global_steps"] == 7

    asyncio.run(main())


def test_abort_failure_after_pause_keeps_gate_closed():
    class _FailAfterPauseLLM(_FakeLLM):
        async def collective_rpc(self, method: str, **kwargs):
            await super().collective_rpc(method, **kwargs)
            raise RuntimeError("drain failed")

    async def main():
        server = _make_server(_FailAfterPauseLLM())

        with pytest.raises(RuntimeError, match="drain failed"):
            await server.abort_all_requests()

        assert not server._generation_allowed.is_set()

    asyncio.run(main())
