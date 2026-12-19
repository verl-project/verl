# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Individual Contributor
"""Device checks, checkpoints and process settings for two-device transfers."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from tests.workers.rollout.rollout_vllm.weight_transfer.models import glm53_flash


@pytest.fixture(scope="session")
def transfer_platform():
    from verl.plugin.platform import get_platform

    platform = get_platform()
    device = platform.device_name
    if device not in ("cuda", "npu") or not platform.is_available() or platform.device_count() < 2:
        pytest.skip("Native weight transfer requires two visible CUDA GPUs or two Ascend NPUs")
    return platform


@pytest.fixture(scope="session", params=[pytest.param(glm53_flash, id="glm53_flash")])
def transfer_case(request, transfer_platform, tmp_path_factory):
    """Generate both payloads once, only after checking for two devices."""
    pytest.importorskip("transformers", minversion="5.19.0")
    from tests.workers.rollout.rollout_vllm.weight_transfer.checkpoint import write_checkpoint

    model = request.param
    config = model.model_config()
    shapes = model.checkpoint_shapes(config)
    with TemporaryDirectory(dir=tmp_path_factory.getbasetemp()) as directory:
        paths = (Path(directory) / "a", Path(directory) / "b")
        for path, seed in zip(paths, (42, 43), strict=True):
            config.save_pretrained(path)
            write_checkpoint(path, shapes, seed=seed)
        yield paths, model.rollout_kwargs(transfer_platform.device_name)


@pytest.fixture(params=[True, False], ids=["packed", "unpacked"])
def packed(request):
    return request.param


@pytest.fixture
def two_devices(transfer_platform, monkeypatch):
    platform = transfer_platform
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    if platform.device_name == "cuda":
        monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    else:
        # Ascend enables expandable segments during a cold load. That setting
        # would leak into the next engine and break its sleep-mode memory pool.
        monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:False")
    previous = platform.current_device()
    try:
        platform.set_device(0)
        yield platform
    finally:
        platform.set_device(previous)


@pytest.fixture
def ipc_device(two_devices, monkeypatch):
    if not two_devices.is_ipc_supported():
        pytest.skip(f"Device IPC is unavailable on this {two_devices.device_name} platform")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    return two_devices.device_name
