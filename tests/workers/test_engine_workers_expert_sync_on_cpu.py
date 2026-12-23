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

"""Run the actual worker method to check both ends of fragment negotiation."""

import asyncio
import inspect
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from omegaconf import OmegaConf

from verl.workers import engine_workers


@pytest.mark.parametrize(
    "backend,rollout_name,capability,quantization,enabled",
    [
        ("naive", "vllm", True, None, True),
        ("naive", "vllm", False, None, False),
        ("naive", "vllm", None, None, False),
        ("naive", "sglang", True, None, False),
        ("naive", "vllm", True, "fp8", False),
        ("nccl", "vllm", True, None, False),
    ],
)
def test_naive_worker_negotiates_fragments_on_both_endpoints(
    monkeypatch, backend, rollout_name, capability, quantization, enabled
):
    """Other engines/backends keep the default tensor stream and RPC arguments."""
    monkeypatch.setattr(engine_workers, "set_expandable_segments", lambda value: None)
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        engine_workers,
        "get_torch_device",
        lambda: SimpleNamespace(empty_cache=lambda: None, synchronize=lambda: None),
    )
    weights = object()
    engine = SimpleNamespace(
        get_per_tensor_param=Mock(return_value=(weights, None)),
        is_param_offload_enabled=False,
    )
    if capability is not None:
        engine.supports_expert_weight_fragments = lambda: capability
    rollout = SimpleNamespace(update_weights=AsyncMock())
    checkpoint = SimpleNamespace(send_weights=AsyncMock(return_value={}))
    worker = SimpleNamespace(
        config=OmegaConf.create(
            {
                "rollout": {
                    "name": rollout_name,
                    "quantization": quantization,
                    "free_cache_engine": False,
                    "checkpoint_engine": {"backend": backend},
                }
            }
        ),
        actor=SimpleNamespace(engine=engine),
        rollout=rollout,
        checkpoint_engine=checkpoint,
        layered_summon=False,
        peft_merge=False,
        base_sync_done=False,
    )
    method = inspect.unwrap(engine_workers.ActorRolloutRefWorker.update_weights)
    asyncio.run(method(worker, global_steps=3))
    if backend != "naive":
        engine.get_per_tensor_param.assert_called_once_with()
        checkpoint.send_weights.assert_awaited_once_with(weights, global_steps=3)
        rollout.update_weights.assert_not_awaited()
    else:
        kwargs = {"expert_fragments": True} if enabled else {}
        engine.get_per_tensor_param.assert_called_once_with(layered_summon=False, base_sync_done=True, **kwargs)
        rollout.update_weights.assert_awaited_once_with(
            weights, peft_config=None, base_sync_done=True, global_steps=3, **kwargs
        )
        assert worker.base_sync_done
