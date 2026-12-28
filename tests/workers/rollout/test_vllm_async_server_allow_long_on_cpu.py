from types import SimpleNamespace

import pytest

from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer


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
