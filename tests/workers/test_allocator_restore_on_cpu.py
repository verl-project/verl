# Copyright 2026 Individual Contributor: Seren-hao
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

"""Execute production allocator/worker functions with CPU-only service doubles."""

import ast
import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
ENV_NAMES = ("PYTORCH_NPU_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF")


def load_function(path, name, namespace):
    """Compile the actual function without importing optional training dependencies."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    function = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name == name
    )
    function.decorator_list = []
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


@pytest.fixture
def config_reader(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    platform = Mock(return_value="npu")
    reader = load_function(
        "verl/utils/distributed/device.py", "get_expandable_segments_config", {"os": os, "get_device_name": platform}
    )
    return reader, platform


@pytest.mark.parametrize("value, expected", [(None, True), ("", True), ("False", False), ("True", True)])
def test_configured_restore_value(config_reader, monkeypatch, value, expected):
    reader, _ = config_reader
    if value is not None:
        monkeypatch.setenv(
            "PYTORCH_NPU_ALLOC_CONF", f"max_split_size_mb:128, expandable_segments : {value}" if value else ""
        )
    assert reader() is expected


def test_backend_and_alias_precedence(config_reader, monkeypatch):
    reader, platform = config_reader
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:False")
    assert reader() is True  # NPU must not consume CUDA configuration.
    platform.return_value = "cuda"
    assert reader() is False
    monkeypatch.setenv("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
    assert reader() is True
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    assert reader() is False
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "")
    assert reader() is True  # Presence, not truthiness, chooses the variable.


def test_invalid_value(config_reader, monkeypatch):
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:invalid")
    with pytest.raises(ValueError, match="Invalid expandable_segments"):
        config_reader[0]()


@pytest.mark.parametrize("backend,colocated", [("naive", True), ("checkpoint", True), ("checkpoint", False)])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("failure", [None, "transfer", "empty_cache", "offload", "resume"])
def test_worker_restores_config(config_reader, monkeypatch, backend, colocated, enabled, failure):
    reader, _ = config_reader
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", f"expandable_segments:{enabled}")
    settings = Mock()
    device = SimpleNamespace(empty_cache=Mock(), synchronize=Mock())
    distributed = SimpleNamespace(is_initialized=lambda: False, get_world_size=lambda: 1, barrier=Mock())
    engine = SimpleNamespace(
        get_per_tensor_param=Mock(return_value=(iter(()), None)), is_param_offload_enabled=True, to=Mock()
    )
    rollout = SimpleNamespace(update_weights=AsyncMock(), resume=AsyncMock(), sleep_level=2)
    checkpoint = SimpleNamespace(is_colocated=colocated, send_weights=AsyncMock(return_value={"sent": 1}))
    worker = SimpleNamespace(
        config=SimpleNamespace(
            rollout=SimpleNamespace(
                checkpoint_engine=SimpleNamespace(backend=backend), free_cache_engine=True, get=lambda *args: "sglang"
            )
        ),
        checkpoint_engine=checkpoint,
        actor=SimpleNamespace(engine=engine),
        rollout=rollout,
        peft_merge=False,
        layered_summon=False,
        base_sync_done=True,
        lora_resync_base=False,
    )
    error = RuntimeError("injected failure")
    if failure == "transfer":
        (rollout.update_weights if backend == "naive" else checkpoint.send_weights).side_effect = error
    elif failure == "empty_cache" and colocated:
        device.empty_cache.side_effect = error
    elif failure == "offload":
        engine.to.side_effect = error
    elif failure == "resume" and backend == "naive":
        rollout.resume.side_effect = error
    update = load_function(
        "verl/workers/engine_workers.py",
        "update_weights",
        {
            "asyncio": asyncio,
            "torch": SimpleNamespace(distributed=distributed),
            "logger": None,
            "get_expandable_segments_config": reader,
            "set_expandable_segments": settings,
            "get_torch_device": lambda: device,
            "log_gpu_memory_usage": lambda *a, **kw: None,
        },
    )
    should_fail = (
        failure in ("transfer", "offload")
        or failure == "empty_cache"
        and colocated
        or failure == "resume"
        and backend == "naive"
    )
    if should_fail:
        with pytest.raises(RuntimeError, match="injected failure"):
            asyncio.run(update(worker))
    else:
        asyncio.run(update(worker))
    assert [c.args[0] for c in settings.call_args_list] == ([False, enabled] if colocated else [])
