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

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

from verl.workers.rollout.vllm.utils.vllm_utils import vLLMColocateWorkerExtension
from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer
from verl.workers.rollout.vllm.vllm_rollout import ServerAdapter


def _server(backend):
    server = object.__new__(vLLMHttpServer)
    server.config = SimpleNamespace(
        mtp=None,
        checkpoint_engine=SimpleNamespace(backend=backend),
        engine_kwargs={},
    )
    server.model_config = SimpleNamespace(lora_rank=0, lora={})
    server._get_engine_kwargs_key = lambda: "vllm"
    return server


def test_sparse_backend_keeps_a_restorable_weight_baseline_during_sleep():
    assert _server("mooncake_sparse_reshard")._resolve_sleep_level() == 1


def test_naive_backend_preserves_default_deep_sleep():
    assert _server("naive")._resolve_sleep_level() == 2


def test_server_adapter_forwards_one_control_without_ipc_payload():
    adapter = object.__new__(ServerAdapter)
    adapter._has_server = False
    calls = []

    async def execute(method, **kwargs):
        calls.append((method, kwargs))

    adapter._execute_method = execute
    control = {
        "generation": 3,
        "writer_world_size": 4,
        "namespace": "test/job",
        "store_options": {"client_mode": "dummy"},
    }

    async def controls():
        yield control

    asyncio.run(adapter._update_mooncake_sparse_weights(controls(), global_steps=3))

    assert calls == [
        (
            "apply_verl_mooncake_sparse_weight",
            {"kwargs": control},
        )
    ]


def test_server_adapter_rejects_multiple_generation_controls():
    adapter = object.__new__(ServerAdapter)
    adapter._has_server = False

    async def controls():
        yield {"generation": 1}
        yield {"generation": 2}

    with pytest.raises(ValueError, match="more than one"):
        asyncio.run(adapter._update_mooncake_sparse_weights(controls(), global_steps=2))


def test_server_adapter_rejects_generation_step_mismatch():
    adapter = object.__new__(ServerAdapter)
    adapter._has_server = False

    async def controls():
        yield {"generation": 3}

    with pytest.raises(ValueError, match="requested global step"):
        asyncio.run(adapter._update_mooncake_sparse_weights(controls(), global_steps=2))


def test_vllm_extension_uses_one_concurrent_reader_batch(monkeypatch):
    pytest.importorskip("mooncake.reshard.weight")
    import verl.checkpoint_engine.mooncake_sparse_reshard as sparse_package
    import verl.checkpoint_engine.mooncake_sparse_reshard.store as store_module

    calls = []
    reader_options = []

    class _Reader:
        def __init__(self, *_args, **kwargs):
            reader_options.append(kwargs)

        def read_and_apply_many(self, model, **kwargs):
            calls.append((model, kwargs))
            result = SimpleNamespace(
                changed_elements=2,
                selected_elements=1,
                payload_bytes=8,
                manifest_seconds=0.01,
                planning_seconds=0.02,
                fetch_seconds=0.03,
            )
            return SimpleNamespace(
                results=(result, result),
                manifest_seconds=0.01,
                apply_seconds=0.04,
                synchronize_seconds=0.05,
                total_seconds=0.06,
            )

    monkeypatch.setattr(sparse_package, "StructuredSparseReader", _Reader)
    monkeypatch.setattr(store_module, "create_store_and_transfer", lambda _options: (object(), object()))
    extension = object.__new__(vLLMColocateWorkerExtension)
    model = torch.nn.Module()
    extension.model_runner = SimpleNamespace(get_model=lambda: model)
    extension.rank = 0

    metrics = extension.apply_verl_mooncake_sparse_weight(
        generation=3,
        writer_world_size=2,
        namespace="test/job",
        store_options={"client_mode": "dummy"},
        destination_staging="cpu",
    )

    assert calls == [(model, {"generation": 3, "writer_world_size": 2})]
    assert reader_options[0]["destination_staging"] == "cpu"
    assert metrics["writer_ranks"] == 2
    assert metrics["changed_elements"] == 4
    assert metrics["apply_seconds"] == 0.04
    assert metrics["total_seconds"] == 0.06
