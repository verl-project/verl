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
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("ray")

from verl.workers.rollout.trtllm.trtllm_async_server import TRTLLMHttpServer

_TRTLLMHttpServer = TRTLLMHttpServer.__ray_metadata__.modified_class


def _make_server(*, free_cache_engine: bool = True):
    server = object.__new__(_TRTLLMHttpServer)
    server.config = SimpleNamespace(free_cache_engine=free_cache_engine)
    server.llm = AsyncMock()
    return server


def test_resume_kv_cache_skips_when_free_cache_engine_is_disabled():
    server = _make_server(free_cache_engine=False)

    asyncio.run(server.resume_kv_cache())

    server.llm.resume.assert_not_awaited()


def test_resume_kv_cache_restores_when_free_cache_engine_is_enabled():
    server = _make_server()

    asyncio.run(server.resume_kv_cache())

    server.llm.resume.assert_awaited_once_with(tags=["kv_cache"])


@pytest.mark.parametrize(
    ("worker_results", "expected"),
    [([True, True], True), ([True, False], False), ([], False)],
)
def test_supports_partial_loading_requires_every_worker(worker_results, expected):
    server = _make_server()
    server.llm.collective_rpc.return_value = worker_results

    assert asyncio.run(server.supports_partial_loading()) is expected
    server.llm.collective_rpc.assert_awaited_once_with("supports_partial_loading")
