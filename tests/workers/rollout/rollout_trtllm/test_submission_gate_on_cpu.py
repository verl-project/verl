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
"""CPU unit tests for the TRTLLMHttpServer submission gate."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from verl.workers.rollout.trtllm.trtllm_async_server import TRTLLMHttpServer

_TRTLLM_SERVER_CLS = getattr(TRTLLMHttpServer, "__ray_metadata__", None).modified_class


def _make_server():
    server = object.__new__(_TRTLLM_SERVER_CLS)
    server.config = SimpleNamespace(enable_prefix_caching=False)
    server.global_steps = 7
    server._generation_allowed = asyncio.Event()
    server._generation_allowed.set()
    server._rejecting = False
    server.llm = SimpleNamespace(
        pause_generation=AsyncMock(),
        resume_generation=AsyncMock(),
        collective_rpc=AsyncMock(),
    )
    return server


def test_trtllm_submission_parks_while_gate_closed_and_wakes_on_resume():
    async def main():
        server = _make_server()
        await server.abort_all_requests()

        task = asyncio.create_task(server._park_until_allowed("r1"))
        await asyncio.sleep(0.05)
        assert not task.done(), "submission must park while generation is blocked"

        await server.resume_generation()
        assert await asyncio.wait_for(task, timeout=2) is None

    asyncio.run(main())


def test_trtllm_reject_request_fails_late_arrivals_instead_of_parking():
    async def main():
        server = _make_server()
        await server.abort_all_requests(reject_request=True)

        output = await asyncio.wait_for(server._park_until_allowed("late"), timeout=2)
        assert output is not None and output.stop_reason == "aborted"
        assert output.token_ids == []
        assert output.extra_fields["global_steps"] == 7
        assert not server._generation_allowed.is_set()

    asyncio.run(main())


def test_trtllm_reject_request_wakes_requests_already_parked_behind_plain_pause():
    async def main():
        server = _make_server()
        await server.abort_all_requests(reject_request=False)

        parked_1 = asyncio.create_task(server._park_until_allowed("parked-1"))
        parked_2 = asyncio.create_task(server._park_until_allowed("parked-2"))
        await asyncio.sleep(0.05)
        assert not parked_1.done() and not parked_2.done()

        await server.abort_all_requests(reject_request=True)

        out_1, out_2 = await asyncio.wait_for(asyncio.gather(parked_1, parked_2), timeout=2)
        for out in (out_1, out_2):
            assert out is not None and out.stop_reason == "aborted"
            assert out.token_ids == []
            assert out.extra_fields["global_steps"] == 7
        assert not server._generation_allowed.is_set()

    asyncio.run(main())


def test_trtllm_plain_abort_restores_parking_after_rejecting_abort():
    async def main():
        server = _make_server()
        await server.abort_all_requests(reject_request=False)
        parked = asyncio.create_task(server._park_until_allowed("parked"))
        await asyncio.sleep(0.05)

        await server.abort_all_requests(reject_request=True)
        out = await asyncio.wait_for(parked, timeout=2)
        assert out is not None and out.stop_reason == "aborted"

        await server.abort_all_requests(reject_request=False)
        assert server._rejecting is False
        next_req = asyncio.create_task(server._park_until_allowed("after-plain"))
        await asyncio.sleep(0.05)
        assert not next_req.done()

        await server.resume_generation()
        assert await asyncio.wait_for(next_req, timeout=2) is None

    asyncio.run(main())


def test_trtllm_resume_clears_rejection():
    async def main():
        server = _make_server()
        await server.abort_all_requests(reject_request=True)

        await server.resume_generation()
        assert server._rejecting is False
        assert server._generation_allowed.is_set()
        assert await server._park_until_allowed("r1") is None

    asyncio.run(main())
