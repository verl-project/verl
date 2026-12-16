# Copyright 2026 Individual Contributor: ZihaoW123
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
import sys
from importlib import import_module, metadata
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import ray

from verl.utils.distributed import device
from verl.workers import rollout
from verl.workers.config import RolloutConfig, RolloutRuntimeConfig


@pytest.fixture
def trainer_without_vllm(monkeypatch):
    """Exercise the NPU import path even on a CPU running tests with vLLM installed."""
    version = metadata.version

    def installed_version(name):
        if name == "vllm":
            raise metadata.PackageNotFoundError(name)
        return version(name)

    monkeypatch.setattr(metadata, "version", installed_version)
    monkeypatch.setattr(device, "is_torch_npu_available", lambda check_device=False: True)
    monkeypatch.setattr(rollout, "vllm", None, raising=False)
    with patch.dict(sys.modules, {"vllm": None, "vllm_ascend": None}):
        for name in list(sys.modules):
            if name == "verl.workers.rollout.vllm" or name.startswith("verl.workers.rollout.vllm."):
                del sys.modules[name]
        adapter_class = rollout.get_rollout_class("vllm")
        assert "verl.workers.rollout.vllm.patch.npu_patch" not in sys.modules
        yield adapter_class


@pytest.mark.parametrize("ipc_supported", [True, False])
def test_hybrid_adapter_without_local_vllm(monkeypatch, trainer_without_vllm, ipc_supported):
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("RAY_LOCAL_WORLD_SIZE", "4")
    monkeypatch.setattr(ray, "get_runtime_context", lambda: SimpleNamespace(get_job_id=lambda: "job"))
    monkeypatch.setattr(rollout.vllm.vllm_rollout, "is_support_ipc", lambda: ipc_supported)
    config = RolloutConfig(
        name="vllm",
        tensor_model_parallel_size=2,
        runtime=RolloutRuntimeConfig(py_executable="/opt/rollout/bin/python"),
    )
    adapter = trainer_without_vllm(config, model_config=None, device_mesh=None)
    assert adapter.zmq_handle == "ipc:///tmp/rl-colocate-zmq-job-replica-1-rank-1.sock"
    assert adapter.use_shm is not ipc_supported


def test_default_adapter_still_requires_local_vllm(trainer_without_vllm):
    with pytest.raises(metadata.PackageNotFoundError, match="To use vllm rollout"):
        trainer_without_vllm(RolloutConfig(name="vllm"), model_config=None, device_mesh=None)
    with pytest.raises(metadata.PackageNotFoundError, match="To use vllm rollout"):
        _ = rollout.vllm.vllm_package_version


def test_named_server_with_keyword_only_ray_metadata(trainer_without_vllm, monkeypatch):
    """Ray cannot recover the original actor signature when its module requires vLLM."""
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("RAY_LOCAL_WORLD_SIZE", "1")
    monkeypatch.setattr(ray, "get_runtime_context", lambda: SimpleNamespace(get_job_id=lambda: "job"))
    module = rollout.vllm.vllm_rollout
    monkeypatch.setattr(module, "is_support_ipc", lambda: True)
    config = RolloutConfig(name="vllm", runtime=RolloutRuntimeConfig(py_executable="/opt/rollout/bin/python"))
    adapter = trainer_without_vllm(config, model_config=None, device_mesh=None)
    calls = []

    async def remote(**kwargs):
        calls.append(kwargs)

    rpc = SimpleNamespace(remote=remote)
    server = SimpleNamespace(collective_rpc=rpc, clear_kv_cache=rpc, set_global_steps=rpc)
    monkeypatch.setattr(ray, "get_actor", lambda name: server)
    with patch.object(module, "BucketedWeightSender") as sender:
        sender.return_value.async_send_weights = AsyncMock()
        asyncio.run(adapter.update_weights(iter(()), global_steps=3))
    assert calls[0]["method"] == "update_weights_from_ipc"
    assert calls[1:] == [{}, {"global_steps": 3}]


@pytest.mark.usefixtures("trainer_without_vllm")
def test_worker_extension_import_applies_npu_patches_once():
    # Supply the worker's import-time backend dependencies in the isolated module cache.
    sys.modules["vllm.outputs"] = SimpleNamespace(RequestOutput=object)
    sys.modules["vllm.model_executor.layers.vocab_parallel_embedding"] = SimpleNamespace(VocabParallelEmbedding=object)
    sys.modules["verl.workers.rollout.vllm.patch.lora_patch"] = SimpleNamespace(
        TensorLoRARequest=object, VLLMHijack=object, resolve_weight_name=object
    )
    with patch("verl.workers.rollout.vllm.patch.npu_patch.apply_npu_vllm_patches") as install:
        module = "verl.workers.rollout.vllm.utils.vllm_utils"
        import_module(module)
        import_module(module)
        install.assert_called_once_with()
