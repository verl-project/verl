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

import numpy as np
import pytest

pytest.importorskip("ray")
pytest.importorskip("vllm")

from verl.trainer.ppo.trainer_utils import compute_spec_decode_metrics
from verl.workers.rollout.vllm_rollout import vllm_async_server


class _FakeMtpEngine:
    """Minimal model of the MTP failure mode seen in hybrid sleep."""

    def __init__(self):
        self.mtp_drafter_available = True
        self.sleep_levels_that_discard_mtp_drafter = {2}

    async def sleep(self, level: int):
        if level in self.sleep_levels_that_discard_mtp_drafter:
            self.mtp_drafter_available = False

    async def reset_encoder_cache(self):
        pass

    def sync_actor_weights(self):
        pass

    def generate_spec_decode_stats(self):
        num_draft_tokens = 3
        num_accepted_tokens = num_draft_tokens if self.mtp_drafter_available else 0
        num_verify_steps = 1
        return num_draft_tokens, num_accepted_tokens, num_verify_steps


def test_mtp_hybrid_sleep_keeps_drafter_available_for_nonzero_acceptance(monkeypatch):
    monkeypatch.setattr(vllm_async_server, "is_torch_npu_available", lambda check_device=False: False)

    server = object.__new__(vllm_async_server.vLLMHttpServer)
    server.config = SimpleNamespace(
        mtp=SimpleNamespace(enable=True, enable_rollout=True), external_kv_cache_invalidation="reset"
    )
    server.model_config = SimpleNamespace(lora_rank=0, lora={})
    server.engine = _FakeMtpEngine()

    asyncio.run(server._sleep_hybrid())
    server.engine.sync_actor_weights()
    drafts, accepts, verifies = server.engine.generate_spec_decode_stats()
    metrics = compute_spec_decode_metrics(
        spec_drafts=np.array([drafts]),
        spec_accepts=np.array([accepts]),
        spec_verifies=np.array([verifies]),
    )

    assert metrics["rollout/spec_accept_rate"] > 0.0
    assert metrics["rollout/spec_accept_length"] > 1.0


@pytest.mark.parametrize("lora,expected_level", [({"rank": 8}, 1), ({"rank": 8, "resync_base": True}, 2)])
def test_lora_adapter_sleep_level_follows_resync_base(monkeypatch, lora, expected_level):
    """Adapter mode keeps the base (level 1) unless lora.resync_base re-syncs it on every update."""
    monkeypatch.setattr(vllm_async_server, "is_torch_npu_available", lambda check_device=False: False)

    server = object.__new__(vllm_async_server.vLLMHttpServer)
    server.config = SimpleNamespace()
    server.model_config = SimpleNamespace(lora_rank=0, lora=lora)

    assert server._resolve_sleep_level() == expected_level


@pytest.mark.parametrize(("mode", "expected_level"), [("COLOCATED", 1), ("HYBRID", 2)])
def test_resync_base_sleep_depends_on_whether_the_trainer_reloads_weights(monkeypatch, mode, expected_level):
    monkeypatch.setattr(vllm_async_server, "is_torch_npu_available", lambda check_device=False: False)
    server = object.__new__(vllm_async_server.vLLMHttpServer)
    server.config = SimpleNamespace(free_cache_engine=True, external_kv_cache_invalidation="reset")
    server.model_config = SimpleNamespace(lora_rank=0, lora={"rank": 8, "resync_base": True})
    server.node_rank = 0
    server.rollout_mode = vllm_async_server.RolloutMode[mode]
    server.engine = AsyncMock()

    asyncio.run(server.sleep())
    server.engine.sleep.assert_awaited_once_with(level=expected_level)
    if mode == "COLOCATED":
        asyncio.run(server.wake_up())
        server.engine.wake_up.assert_awaited_once_with(tags=["kv_cache", "weights"])


def test_kv_cache_release_keeps_adapter_weights_with_resync_base(monkeypatch):
    """KV cache release preserves adapter weights and the salted external store."""
    monkeypatch.setattr(vllm_async_server, "is_torch_npu_available", lambda check_device=False: False)
    sleep_calls = []

    class Engine:
        async def sleep(self, level, reset_connector=True):
            sleep_calls.append((level, reset_connector))

        async def wake_up(self, tags):
            pass

    server = object.__new__(vllm_async_server.vLLMHttpServer)
    server.config = SimpleNamespace(free_cache_engine=True, external_kv_cache_invalidation="salt")
    server.model_config = SimpleNamespace(lora_rank=0, lora={"rank": 8, "resync_base": True})
    server.node_rank = 0
    server.rollout_mode = vllm_async_server.RolloutMode.HYBRID
    server.engine = Engine()

    asyncio.run(server.release_kv_cache())

    assert sleep_calls == [(1, False)]


@pytest.mark.parametrize("config_key", ["speculative_config", "speculative-config"])
@pytest.mark.parametrize(
    ("speculative_config", "expected_level"),
    [
        ({"model": "org/draft-model", "num_speculative_tokens": 4}, 1),
        ({"draft_model": "org/draft-model"}, 1),
        ({"method": "eagle3", "model": "org/eagle3-head"}, 1),
        ('{"method": "draft_model", "model": "org/draft-model"}', 1),
        ({"method": "mtp", "num_speculative_tokens": 3}, 1),
        ({"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4}, 2),
        ({"method": "[ngram]", "num_speculative_tokens": 5}, 2),
        ({"model": "ngram", "num_speculative_tokens": 5}, 2),
        ({"model": "[ngram]", "num_speculative_tokens": 5}, 2),
        ({"method": "ngram_gpu", "num_speculative_tokens": 5}, 2),
        ({"method": "suffix", "num_speculative_tokens": 5}, 2),
        ({}, 2),
        (None, 2),
    ],
)
def test_speculative_config_draft_model_sleep_level(monkeypatch, config_key, speculative_config, expected_level):
    """Separately configured draft models require sleep level 1; model-free methods keep level 2."""
    monkeypatch.setattr(vllm_async_server, "is_torch_npu_available", lambda check_device=False: False)

    server = object.__new__(vllm_async_server.vLLMHttpServer)
    server.config = SimpleNamespace(engine_kwargs={"vllm": {config_key: speculative_config}})
    server.model_config = SimpleNamespace(lora_rank=0, lora={})

    assert server._resolve_sleep_level() == expected_level


@pytest.mark.parametrize(
    ("vllm_kwargs", "expected_level"),
    [
        (
            {
                "speculative_config": {"method": "ngram", "num_speculative_tokens": 5},
                "speculative-config": {"model": "org/draft-model", "num_speculative_tokens": 4},
            },
            1,
        ),
        (
            {
                "speculative_config": {"model": "org/draft-model", "num_speculative_tokens": 4},
                "speculative-config": {"method": "ngram", "num_speculative_tokens": 5},
            },
            2,
        ),
        (
            {
                "speculative_config": {"model": "org/draft-model", "num_speculative_tokens": 4},
                "speculative-config": None,
            },
            1,
        ),
    ],
)
def test_speculative_config_alias_precedence_matches_vllm_cli(monkeypatch, vllm_kwargs, expected_level):
    """When both speculative_config and speculative-config are set, the later non-None key wins."""
    monkeypatch.setattr(vllm_async_server, "is_torch_npu_available", lambda check_device=False: False)

    server = object.__new__(vllm_async_server.vLLMHttpServer)
    server.config = SimpleNamespace(engine_kwargs={"vllm": vllm_kwargs})
    server.model_config = SimpleNamespace(lora_rank=0, lora={})

    assert server._resolve_sleep_level() == expected_level
