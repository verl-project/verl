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
from unittest.mock import AsyncMock, Mock, patch

import pytest
import ray

from verl.utils.distributed import device
from verl.workers import rollout
from verl.workers.config import RolloutConfig, RolloutRuntimeConfig
from verl.workers.rollout.replica import RolloutMode, RolloutReplicaRegistry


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


@pytest.fixture
def replica(trainer_without_vllm):
    # The controller and the server signature must be importable in training Python.
    replica_cls = RolloutReplicaRegistry.get("vllm")
    config = RolloutConfig(
        name="vllm", tensor_model_parallel_size=1, runtime={"py_executable": "/opt/rollout/bin/python"}
    )
    return replica_cls(0, config, model_config=None)


def test_server_rejects_wrong_interpreter(replica, monkeypatch):
    from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer

    monkeypatch.setattr(sys, "executable", "/opt/train/bin/python")
    monkeypatch.setattr(ray, "get_runtime_context", lambda: SimpleNamespace(get_job_id=lambda: "job"))
    with patch.dict("os.environ"), pytest.raises(RuntimeError, match="Expected rollout interpreter") as exc:
        vLLMHttpServer(replica.config, None, RolloutMode.HYBRID, [], 0, 0, 1, 1, "0")
    assert replica.config.runtime.py_executable in str(exc.value)
    assert sys.executable in str(exc.value)


def test_startup_preserves_inner_timeout(replica):
    error = asyncio.TimeoutError("engine initialization timed out")
    replica._launch_servers = AsyncMock(side_effect=error)
    with pytest.raises(asyncio.TimeoutError) as exc:
        asyncio.run(replica.launch_servers())
    assert exc.value is error


def test_startup_deadline_cancels_launch(replica):
    replica.config = RolloutConfig(
        name="vllm", runtime={"py_executable": replica.config.runtime.py_executable, "startup_timeout_s": 0.01}
    )

    async def run():
        pending = asyncio.create_task(asyncio.sleep(5))

        async def launch():
            await pending

        replica._launch_servers = launch
        with pytest.raises(TimeoutError, match="Timed out launching vLLM replica 0"):
            await replica.launch_servers()
        assert pending.cancelled()

    asyncio.run(run())


def test_hybrid_keeps_workers_and_sets_server_python(replica, monkeypatch):
    monkeypatch.setattr(ray, "get_runtime_context", lambda: SimpleNamespace(runtime_env={}))
    replica._get_server_env_vars = lambda nodes: {"VERL_REPLICA_RANK": "0"}
    replica.server_class = Mock()
    server = replica.server_class.options.return_value.remote.return_value
    server.get_master_address.remote = AsyncMock(return_value=("localhost", 1234, 5678))
    server.launch_server.remote = AsyncMock()
    server.get_server_address.remote = AsyncMock(return_value=("localhost", 9000))
    info = SimpleNamespace(remote=AsyncMock(return_value=("ab" * 28, ["0"])))
    workers = [SimpleNamespace(__ray_call__=info)]
    asyncio.run(replica.init_hybrid(workers))
    assert replica.workers is workers
    env = replica.server_class.options.call_args.kwargs["runtime_env"]
    assert env == {"env_vars": {"VERL_REPLICA_RANK": "0"}, "py_executable": replica.config.runtime.py_executable}


def test_new_workers_keep_per_rank_options(replica, monkeypatch):
    monkeypatch.setattr(ray, "get_runtime_context", lambda: SimpleNamespace(runtime_env={}))
    worker = replica.get_ray_class_with_init_args()
    for rank in ("0", "1"):
        env = {"env_vars": {"RANK": rank}, "nsight": {"t": "osrt"}}
        worker.update_options({"runtime_env": env, "name": rank})
        worker.update_options({"lifetime": "detached"})
        assert worker._options["runtime_env"] == {**env, "py_executable": replica.config.runtime.py_executable}
        assert worker._options["lifetime"] == "detached"
        assert "py_executable" not in env


@pytest.mark.parametrize("key", ["pip", "conda", "uv"])
def test_reject_runtime_package_install(replica, monkeypatch, key):
    monkeypatch.setattr(ray, "get_runtime_context", lambda: SimpleNamespace(runtime_env={key: "conflict"}))
    with pytest.raises(ValueError, match=f"runtime_env.{key}"):
        replica.get_runtime_env({})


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
