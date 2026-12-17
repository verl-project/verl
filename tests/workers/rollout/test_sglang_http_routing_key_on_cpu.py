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

"""CPU unit tests for sticky ``X-SMG-Routing-Key`` forwarding in the SGLang HTTP adapters.

The production ``HttpServerAdapter.generate`` / ``AsyncHttpServerAdapter.generate`` methods are
exercised end to end down to the HTTP transport. SGLang itself is replaced by lightweight stubs so
the test runs without a GPU or an SGLang install.
"""

import asyncio
import importlib.util
import sys
import types
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("requests")

_ENGINE_PATH = Path(__file__).resolve().parents[3] / "verl/workers/rollout/sglang/http_server_engine.py"
_API_KEY = "test-token"
_AUTH = {"Authorization": f"Bearer {_API_KEY}"}


class _StubServerArgs:
    def __init__(self, host="localhost", port=8000, node_rank=0, api_key=None, admin_api_key=None, **kwargs):
        self.host = host
        self.port = port
        self.node_rank = node_rank
        self.api_key = api_key
        self.admin_api_key = admin_api_key
        for key, value in kwargs.items():
            setattr(self, key, value)


def _bearer_auth_headers(key):
    return {"Authorization": f"Bearer {key}"} if key else {}


def _sglang_stubs() -> dict[str, types.ModuleType]:
    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        return mod

    return {
        "sglang": module("sglang"),
        "sglang.srt": module("sglang.srt"),
        "sglang.srt.entrypoints": module("sglang.srt.entrypoints"),
        "sglang.srt.entrypoints.EngineBase": module("sglang.srt.entrypoints.EngineBase", EngineBase=object),
        "sglang.srt.entrypoints.http_server": module("sglang.srt.entrypoints.http_server", launch_server=Mock()),
        "sglang.srt.managers": module("sglang.srt.managers"),
        "sglang.srt.managers.io_struct": module(
            "sglang.srt.managers.io_struct", UpdateWeightsFromTensorReqInput=Mock()
        ),
        "sglang.srt.server_args": module("sglang.srt.server_args", ServerArgs=_StubServerArgs),
        "sglang.srt.utils": module("sglang.srt.utils", kill_process_tree=Mock()),
        "sglang.srt.utils.auth": module(
            "sglang.srt.utils.auth", admin_auth_headers=_bearer_auth_headers, bearer_auth_headers=_bearer_auth_headers
        ),
    }


@pytest.fixture
def engine(monkeypatch):
    """Load ``http_server_engine`` against stubbed SGLang modules, isolated from ``sys.modules``."""
    for name, mod in _sglang_stubs().items():
        monkeypatch.setitem(sys.modules, name, mod)
    spec = importlib.util.spec_from_file_location("_routing_key_http_server_engine", _ENGINE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ok_sync_response():
    response = Mock(status_code=200, content=b'{"text": "ok"}')
    response.json.return_value = {"text": "ok"}
    return response


def _call_sync_generate(engine, monkeypatch, **generate_kwargs):
    post = Mock(return_value=_ok_sync_response())
    monkeypatch.setattr(engine.requests, "post", post)
    adapter = engine.HttpServerAdapter(launch_server=False, api_key=_API_KEY)
    result = adapter.generate(input_ids=[1, 2, 3], sampling_params={"temperature": 0.0}, **generate_kwargs)
    assert result == {"text": "ok"}
    post.assert_called_once()
    return post.call_args


class _FakeAsyncResponse:
    status = 200
    content_length = 14
    headers: dict = {}

    async def json(self, content_type=None):
        return {"text": "ok"}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _call_async_generate(engine, method_name, **generate_kwargs):
    adapter = engine.AsyncHttpServerAdapter(launch_server=False, api_key=_API_KEY)
    session = Mock()
    session.post = Mock(return_value=_FakeAsyncResponse())

    @asynccontextmanager
    async def fake_get_session():
        yield session

    adapter._get_session = fake_get_session
    method = getattr(adapter, method_name)
    result = asyncio.run(method(input_ids=[1, 2, 3], sampling_params={"temperature": 0.0}, **generate_kwargs))
    assert result == {"text": "ok"}
    session.post.assert_called_once()
    return session.post.call_args


def test_sync_generate_forwards_routing_key_with_auth(engine, monkeypatch):
    call = _call_sync_generate(engine, monkeypatch, routing_key="traj-42")
    assert call.args[0] == "http://localhost:8000/generate"
    assert call.kwargs["headers"] == {**_AUTH, "X-SMG-Routing-Key": "traj-42"}


def test_sync_generate_without_routing_key_sends_only_auth(engine, monkeypatch):
    call = _call_sync_generate(engine, monkeypatch)
    assert call.kwargs["headers"] == _AUTH


@pytest.mark.parametrize("method_name", ["generate", "async_generate"])
def test_async_generate_forwards_routing_key_with_auth(engine, method_name):
    call = _call_async_generate(engine, method_name, routing_key="traj-99")
    assert call.args[0] == "http://localhost:8000/generate"
    assert call.kwargs["headers"] == {**_AUTH, "X-SMG-Routing-Key": "traj-99"}


@pytest.mark.parametrize("method_name", ["generate", "async_generate"])
def test_async_generate_without_routing_key_sends_only_auth(engine, method_name):
    call = _call_async_generate(engine, method_name)
    assert call.kwargs["headers"] == _AUTH


def test_routing_key_does_not_mutate_auth_headers(engine, monkeypatch):
    shared_auth = dict(_AUTH)
    monkeypatch.setattr(engine.HttpServerAdapter, "_auth_headers", lambda self, endpoint: shared_auth)
    call = _call_sync_generate(engine, monkeypatch, routing_key="traj-7")
    assert call.kwargs["headers"] == {**_AUTH, "X-SMG-Routing-Key": "traj-7"}
    assert shared_auth == _AUTH
