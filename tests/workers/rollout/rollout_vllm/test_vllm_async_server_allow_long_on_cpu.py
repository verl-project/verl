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

from types import SimpleNamespace

import pytest

from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer


def _server(max_model_len: int):
    server = vLLMHttpServer.__new__(vLLMHttpServer)
    server.model_config = SimpleNamespace(hf_config=SimpleNamespace(max_position_embeddings=4096))
    server.config = SimpleNamespace(
        max_model_len=max_model_len,
        enable_chunked_prefill=True,
        max_num_batched_tokens=8192,
    )
    return server


def test_validate_configs_rejects_long_context_by_default(monkeypatch):
    monkeypatch.delenv("VERL_ALLOW_LONG", raising=False)

    with pytest.raises(ValueError, match="max_position_embeddings"):
        _server(8192)._validate_configs()


def test_validate_configs_allows_long_context_with_opt_in(monkeypatch):
    monkeypatch.setenv("VERL_ALLOW_LONG", "1")

    server = _server(8192)
    server._validate_configs()

    assert server.config.max_model_len == 8192