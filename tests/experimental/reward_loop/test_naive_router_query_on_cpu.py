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

import unittest
from unittest.mock import AsyncMock

from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi import Request

from verl.experimental.reward_loop.router.naive_router import NaiveRouter


class TestRouterQuery(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        async def echo(request):
            return web.json_response(
                {"method": request.method, "body": await request.text(), "query": list(request.query.items())}
            )

        app = web.Application()
        app.router.add_route("*", "/score", echo)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.router = NaiveRouter([str(server.make_url("/")).rstrip("/")])
        await self.router._on_startup()
        self.addAsyncCleanup(self.router._on_shutdown)

    async def forward(self, method, query, body=b""):
        scope = {"type": "http", "method": method, "query_string": query, "headers": []}
        receive = AsyncMock(return_value={"type": "http.request", "body": body})
        return await self.router._make_async_request(Request(scope, receive), "score")

    async def test_repeated_and_blank_parameters(self):
        result = await self.forward("GET", b"tag=a&empty=&tag=b")
        self.assertEqual(result["query"], [["tag", "a"], ["empty", ""], ["tag", "b"]])

    async def test_encoded_parameter_and_post_body(self):
        result = await self.forward("POST", b"q=a%2Bb%26c+z", b"sample")
        self.assertEqual(result, {"method": "POST", "body": "sample", "query": [["q", "a+b&c z"]]})

    async def test_no_query(self):
        result = await self.forward("POST", b"", b"plain")
        self.assertEqual(result, {"method": "POST", "body": "plain", "query": []})
