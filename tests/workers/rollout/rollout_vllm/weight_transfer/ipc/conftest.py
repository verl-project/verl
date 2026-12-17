# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Individual Contributor
"""Device checks and process settings shared by two-rank IPC cases."""

import pytest


@pytest.fixture
def ipc_device(monkeypatch):
    from verl.plugin.platform import get_platform

    platform = get_platform()
    device = platform.device_name
    if device not in ("cuda", "npu") or not platform.is_available() or platform.device_count() < 2:
        pytest.skip("Native IPC requires two visible CUDA GPUs or two Ascend NPUs")
    if not platform.is_ipc_supported():
        pytest.skip(f"Device IPC is unavailable on this {device} platform")

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    if device == "cuda":
        monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    return device
