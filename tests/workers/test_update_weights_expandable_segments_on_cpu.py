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
"""Regression guard for verl#8913.

The naive weight-sync path in ``ActorRolloutRefWorker.update_weights`` disables
expandable segments up front and must re-enable them even when the sync fails,
mirroring the try/finally guard the non-naive branch already has. Otherwise a
single failed sync leaves expandable segments disabled for the rest of the
worker's lifetime, silently degrading every later CUDA allocation.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from omegaconf import OmegaConf

import verl.workers.engine_workers as engine_workers
from verl.workers.engine_workers import ActorRolloutRefWorker


def _naive_worker(rollout_update_side_effect=None):
    worker = object.__new__(ActorRolloutRefWorker)
    worker.config = SimpleNamespace(
        rollout=OmegaConf.create(
            {
                "name": "vllm",
                "free_cache_engine": True,
                "checkpoint_engine": OmegaConf.create({"backend": "naive"}),
            }
        )
    )
    worker.rollout = SimpleNamespace(
        resume=AsyncMock(),
        update_weights=AsyncMock(side_effect=rollout_update_side_effect),
    )
    worker.actor = SimpleNamespace(
        engine=SimpleNamespace(
            get_per_tensor_param=lambda **kwargs: (None, None),
            is_param_offload_enabled=False,
            to=AsyncMock(),
        )
    )
    worker.checkpoint_engine = SimpleNamespace(is_colocated=False)
    worker.layered_summon = None
    worker.peft_merge = False
    worker.lora_resync_base = False
    worker.base_sync_done = True
    return worker


@pytest.fixture
def segment_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(engine_workers, "set_expandable_segments", lambda value: calls.append(value))
    monkeypatch.setattr(
        engine_workers,
        "get_torch_device",
        lambda: SimpleNamespace(empty_cache=lambda: None, synchronize=lambda: None),
    )
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "barrier", lambda *args, **kwargs: None)
    return calls


def test_naive_sync_failure_reenables_expandable_segments(segment_calls):
    worker = _naive_worker(rollout_update_side_effect=RuntimeError("rollout rejected the sync"))

    with pytest.raises(RuntimeError, match="rollout rejected the sync"):
        asyncio.run(worker.update_weights(global_steps=1, mode="naive"))

    assert segment_calls == [False, True]


def test_naive_sync_success_reenables_expandable_segments(segment_calls):
    worker = _naive_worker()

    asyncio.run(worker.update_weights(global_steps=1, mode="naive"))

    assert segment_calls == [False, True]
    assert worker.base_sync_done is True


def test_engine_sync_failure_reenables_expandable_segments(segment_calls):
    """Regression guard for the non-naive branch's pre-existing try/finally."""
    worker = _naive_worker(rollout_update_side_effect=None)
    worker.config.rollout.checkpoint_engine = OmegaConf.create({"backend": "native"})
    worker.checkpoint_engine = SimpleNamespace(
        is_colocated=True,
        requires_engine=False,
        send_weights_takes_engine=False,
        send_weights=AsyncMock(side_effect=RuntimeError("engine sync failed")),
    )

    with pytest.raises(RuntimeError, match="engine sync failed"):
        asyncio.run(worker.update_weights(global_steps=1))

    assert segment_calls == [False, True]
