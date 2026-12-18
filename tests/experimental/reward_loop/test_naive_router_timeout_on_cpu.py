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

import asyncio

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")


def test_startup_uses_configured_timeout(monkeypatch):
    # The module and function under test are imported after optional-dependency skips.
    from verl.experimental.reward_loop.router import naive_router

    router = naive_router.NaiveRouter(worker_urls=["http://127.0.0.1:1"], timeout=0.25)
    captured = {}

    class _FakeClientSession:
        closed = False

        def __init__(self, connector=None, timeout=None):
            captured["connector"] = connector
            captured["timeout"] = timeout

        async def close(self):
            self.closed = True

    monkeypatch.setattr(naive_router.aiohttp, "ClientSession", _FakeClientSession)
    asyncio.run(router._on_startup())

    assert captured["timeout"].total == 0.25


class _TimeoutResponse:
    status = 200
    content_length = 10
    headers = {}

    async def json(self, content_type=None):
        raise asyncio.TimeoutError

    async def text(self):
        raise asyncio.TimeoutError


def test_read_async_response_propagates_timeout():
    from verl.experimental.reward_loop.router import naive_router

    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(naive_router._read_async_response(_TimeoutResponse()))
