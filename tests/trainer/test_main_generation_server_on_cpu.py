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
import json
from unittest.mock import AsyncMock, Mock, patch

import pytest

from verl.trainer.main_generation_server import submit_request


def _mock_client_session(*, status: int, payload: dict, body: str | None = None):
    response = Mock(status=status)
    response.json = AsyncMock(return_value=payload)
    response.text = AsyncMock(return_value=body if body is not None else json.dumps(payload))

    response_context = AsyncMock()
    response_context.__aenter__.return_value = response

    session = Mock()
    session.post.return_value = response_context
    session.close = AsyncMock()
    return session


@pytest.mark.parametrize("status", [400, 500])
def test_submit_request_surfaces_http_error_response(status):
    payload = {
        "error": {
            "message": "the rollout engine rejected this request",
            "type": "invalid_request_error",
            "param": None,
            "code": "request_rejected",
        }
    }
    session = _mock_client_session(status=status, payload=payload)

    with patch("verl.trainer.main_generation_server.aiohttp.ClientSession", return_value=session):
        with pytest.raises(RuntimeError, match=rf"status {status}.*rollout engine rejected"):
            asyncio.run(submit_request("127.0.0.1:8000", model="test-model", messages=[]))

    session.close.assert_awaited_once()


def test_submit_request_surfaces_non_json_http_error_response():
    session = _mock_client_session(status=502, payload={}, body="<html>upstream unavailable</html>")

    with patch("verl.trainer.main_generation_server.aiohttp.ClientSession", return_value=session):
        with pytest.raises(RuntimeError, match=r"status 502.*upstream unavailable"):
            asyncio.run(submit_request("127.0.0.1:8000", model="test-model", messages=[]))

    response = session.post.return_value.__aenter__.return_value
    response.json.assert_not_awaited()
    session.close.assert_awaited_once()


def test_submit_request_surfaces_error_payload_with_success_status():
    payload = {"error": {"message": "protocol-level failure", "type": "server_error"}}
    session = _mock_client_session(status=200, payload=payload)

    with patch("verl.trainer.main_generation_server.aiohttp.ClientSession", return_value=session):
        with pytest.raises(RuntimeError, match=r"status 200.*protocol-level failure"):
            asyncio.run(submit_request("127.0.0.1:8000", model="test-model", messages=[]))

    session.close.assert_awaited_once()


def test_submit_request_preserves_success_response():
    payload = {
        "id": "chatcmpl-test",
        "choices": [
            {
                "finish_reason": "stop",
                "index": 0,
                "message": {"content": "ok", "role": "assistant"},
            }
        ],
        "created": 0,
        "model": "test-model",
        "object": "chat.completion",
    }
    session = _mock_client_session(status=200, payload=payload)

    with patch("verl.trainer.main_generation_server.aiohttp.ClientSession", return_value=session):
        result = asyncio.run(submit_request("127.0.0.1:8000", model="test-model", messages=[]))

    assert result.id == "chatcmpl-test"
    assert result.choices[0].message.content == "ok"
    session.close.assert_awaited_once()
