# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Individual Contributor
"""Device checks and process settings for two-device weight transfers."""

import pytest


@pytest.fixture
def two_devices(monkeypatch):
    from verl.plugin.platform import get_platform

    platform = get_platform()
    device = platform.device_name
    if device not in ("cuda", "npu") or not platform.is_available() or platform.device_count() < 2:
        pytest.skip("Native weight transfer requires two visible CUDA GPUs or two Ascend NPUs")

    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    if device == "cuda":
        monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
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
