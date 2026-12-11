# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import socket
from contextlib import AsyncExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import aiohttp
import pytest
import pytest_asyncio
import uvicorn
from aiohttp import web
from aiohttp.test_utils import TestServer

from verl.experimental.reward_loop import reward_loop
from verl.experimental.reward_loop.reward_loop import RewardLoopWorker
from verl.experimental.reward_loop.router.naive_router import NaiveRouter


@pytest_asyncio.fixture
async def routed_reward_model():
    upstream = SimpleNamespace(
        status=200, body=b'{"data": [0.75]}', content_type="application/json", hits=0, truncate=False, hold_open=False
    )
    release = asyncio.Event()

    async def respond(request):
        upstream.hits += 1
        await request.read()
        if upstream.truncate:
            # Promise a longer body than is sent, then drop the connection.
            response = web.StreamResponse(status=upstream.status)
            response.content_length = len(upstream.body) + 100
            await response.prepare(request)
            await response.write(upstream.body)
            if upstream.hold_open:
                await release.wait()
            request.transport.close()
            return response
        return web.Response(status=upstream.status, body=upstream.body, content_type=upstream.content_type)

    app = web.Application()
    app.router.add_route("*", "/classify", respond)
    async with AsyncExitStack() as stack:
        rm = await stack.enter_async_context(TestServer(app))
        sock = stack.enter_context(socket.socket())
        sock.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{sock.getsockname()[1]}"
        upstream_url = str(rm.make_url("/")).rstrip("/")
        router = NaiveRouter([upstream_url])
        server = uvicorn.Server(uvicorn.Config(router.app, lifespan="on", log_level="critical"))
        task = asyncio.create_task(server.serve(sockets=[sock]))

        async def wait_for_startup():
            while not server.started and not task.done():
                await asyncio.sleep(0.01)
            assert server.started

        try:
            await asyncio.wait_for(wait_for_startup(), timeout=5)
            yield address, upstream
            release.set()
            assert router.request_counts == {upstream_url: 0}
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, timeout=5)


@pytest.fixture
def retry_sleep(monkeypatch):
    sleep = AsyncMock()
    # Skip only the worker's backoff, not the HTTP server or event loop sleeps.
    monkeypatch.setattr(reward_loop, "asyncio", SimpleNamespace(sleep=sleep, TimeoutError=asyncio.TimeoutError))
    return sleep


@pytest.fixture
def worker(routed_reward_model):
    address, _ = routed_reward_model
    # The HTTP client only needs the router address, not a model or tokenizer.
    worker = RewardLoopWorker.__new__(RewardLoopWorker)
    worker.reward_router_address = address
    return worker


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "status", "body", "content_type"),
    [
        ("POST", 400, b'{ "error": "input exceeds max_model_len" }\n', "application/json"),
        ("GET", 503, b"model warming up\n", "text/plain"),
    ],
)
async def test_router_preserves_upstream_error_status(routed_reward_model, method, status, body, content_type):
    address, upstream = routed_reward_model
    upstream.status, upstream.body, upstream.content_type = status, body, content_type
    async with aiohttp.ClientSession() as session, session.request(method, f"http://{address}/classify") as response:
        assert response.status == status
        assert f"returned HTTP {status}" in (await response.json())["error"]
    assert upstream.hits == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("hold_open", [False, True], ids=["dropped", "stalled"])
async def test_router_does_not_wait_for_an_incomplete_error_body(routed_reward_model, hold_open):
    address, upstream = routed_reward_model
    upstream.status, upstream.truncate, upstream.hold_open = 400, True, hold_open
    async with aiohttp.ClientSession() as session:
        response = await asyncio.wait_for(session.post(f"http://{address}/classify"), timeout=5)
        async with response:
            assert response.status == 400
    assert upstream.hits == 1


@pytest.mark.asyncio
async def test_reward_worker_does_not_retry_upstream_400(routed_reward_model, worker, retry_sleep):
    _, upstream = routed_reward_model
    upstream.status = 400
    upstream.body = b'{"error": "input exceeds max_model_len"}'
    with pytest.raises(aiohttp.ClientResponseError) as error:
        await worker._post_request({"input": "sample"}, "classify")
    assert (error.value.status, upstream.hits) == (400, 1)
    retry_sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_reward_worker_retries_upstream_429(routed_reward_model, worker, retry_sleep):
    _, upstream = routed_reward_model
    upstream.status = 429
    with pytest.raises(aiohttp.ClientResponseError) as error:
        await worker._post_request({"input": "sample"}, "classify", max_retries=3)
    assert (error.value.status, upstream.hits) == (429, 3)
    assert retry_sleep.await_args_list == [call(1), call(2)]


@pytest.mark.asyncio
async def test_reward_worker_retries_upstream_500_until_exhausted(routed_reward_model, worker, retry_sleep):
    _, upstream = routed_reward_model
    upstream.status = 500
    with pytest.raises(aiohttp.ClientResponseError) as error:
        await worker._post_request({"input": "sample"}, "classify", max_retries=3)
    assert (error.value.status, upstream.hits) == (500, 3)
    assert retry_sleep.await_args_list == [call(1), call(2)]


@pytest.mark.asyncio
async def test_reward_worker_returns_success_unchanged(routed_reward_model, worker, retry_sleep):
    _, upstream = routed_reward_model
    assert await worker._post_request({"input": "sample"}, "classify") == {"data": [0.75]}
    assert upstream.hits == 1
    retry_sleep.assert_not_awaited()
