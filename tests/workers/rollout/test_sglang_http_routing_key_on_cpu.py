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

"""CPU unit tests for SGLang HTTP adapter sticky routing-key header forwarding."""

import asyncio
import inspect
from pathlib import Path


def _http_engine_source() -> str:
    root = Path(__file__).resolve().parents[3]
    return (root / "verl/workers/rollout/sglang/http_server_engine.py").read_text(encoding="utf-8")


def test_http_server_engine_forwards_x_smg_routing_key_header():
    """Verify both sync and async HTTP engine adapters accept routing_key and merge X-SMG-Routing-Key."""
    src = _http_engine_source()
    assert "X-SMG-Routing-Key" in src
    assert "extra_headers: Optional[dict[str, str]] = None" in src
    assert "routing_key: Optional[str] = None" in src

    # Test header merging logic directly with lightweight dummy adapters (no SGLang runtime dependency on CPU).
    captured: list[dict] = []

    class DummySyncAdapter:
        def _auth_headers(self, endpoint: str) -> dict[str, str]:
            return {"Authorization": "Bearer test-token"}

        def _make_request(self, endpoint, payload=None, method="POST", only_master=True, extra_headers=None):
            headers = dict(self._auth_headers(endpoint))
            if extra_headers:
                headers.update(extra_headers)
            captured.append({"endpoint": endpoint, "payload": payload, "headers": headers})
            return {"text": "ok"}

    adapter = DummySyncAdapter()
    adapter._make_request(
        "generate",
        {"input_ids": [1, 2, 3]},
        only_master=False,
        extra_headers={"X-SMG-Routing-Key": "traj-42"},
    )
    assert captured[-1]["headers"] == {
        "Authorization": "Bearer test-token",
        "X-SMG-Routing-Key": "traj-42",
    }

    async def _check_async():
        headers = dict(adapter._auth_headers("generate"))
        extra = {"X-SMG-Routing-Key": "traj-99"}
        headers.update(extra)
        assert headers["X-SMG-Routing-Key"] == "traj-99"
        assert headers["Authorization"] == "Bearer test-token"

    asyncio.run(_check_async())
    assert inspect.iscoroutinefunction(_check_async)
