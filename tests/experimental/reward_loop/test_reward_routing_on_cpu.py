# Copyright 2026 Individual Contributor: Zhifeng Li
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

import asyncio

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from verl.experimental.reward_loop.router.naive_router import NaiveRouter


@pytest.mark.asyncio
@pytest.mark.parametrize("deterministic", [False, True])
async def test_reward_routing_under_overlapping_requests(monkeypatch, deterministic):
    """The same prompt arrives while the worker that handled it is still busy."""
    monkeypatch.setenv("VERL_FULL_DETERMINISM", "1" if deterministic else "0")
    started = asyncio.Event()
    release = asyncio.Event()

    def make_worker(rank):
        async def score(request):
            if not started.is_set():
                started.set()
                await release.wait()
            return web.json_response({"rank": rank})

        app = web.Application()
        app.router.add_post("/score", score)
        return TestServer(app)

    async with make_worker(0) as first, make_worker(1) as second:
        urls = [str(worker.make_url("/")).rstrip("/") for worker in (first, second)]
        router = NaiveRouter(urls)
        await router._on_startup()
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=router.app), base_url="http://router"
            ) as client:
                payload = b'{"prompt":"same"}'
                pending = asyncio.create_task(client.post("/score", content=payload))
                try:
                    await asyncio.wait_for(started.wait(), timeout=5)
                    concurrent = await asyncio.wait_for(client.post("/score", content=payload), timeout=5)
                finally:
                    release.set()
                    original = await asyncio.wait_for(pending, timeout=5)
                assert original.status_code == concurrent.status_code == 200
                # This body's CRC32 selects worker 1. With load balancing the
                # first worker wins the initial tie, then the idle worker wins.
                assert [original.json()["rank"], concurrent.json()["rank"]] == ([1, 1] if deterministic else [0, 1])
                if deterministic:
                    empty = await client.post("/score", content=b"")
                    assert empty.json()["rank"] == 0
                assert router.request_counts == dict.fromkeys(urls, 0)
        finally:
            await router._on_shutdown()
