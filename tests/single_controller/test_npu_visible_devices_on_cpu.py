# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from verl.single_controller.base import worker as worker_module


@pytest.mark.parametrize(
    "visible,assigned,expected",
    [(None, "6", "6"), ("0,1,2,3,4,5,6,7", "6", "6"), ("4,5,6,7", "6", "2"), ("7,4", "4", "1"), ("6", "6", "0")],
)
def test_npu_noset_maps_ray_physical_ids_to_visible_logical_ids(monkeypatch, visible, assigned, expected):
    monkeypatch.setenv("LOCAL_RANK", "99")
    for name in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    if visible is not None:
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", visible)
    monkeypatch.setenv("RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(worker_module, "get_resource_name", lambda: "NPU")
    monkeypatch.setattr(
        worker_module.ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_accelerator_ids=lambda: {"NPU": [assigned]}),
    )
    device = Mock()
    monkeypatch.setattr(worker_module, "get_torch_device", lambda: device)
    worker_module.Worker.__new__(worker_module.Worker)._setup_env_cuda_visible_devices()
    device.set_device.assert_called_once_with(int(expected))
    assert worker_module.os.environ["LOCAL_RANK"] == expected


@pytest.mark.parametrize("visible", ["", "4,5,6,7"])
def test_npu_noset_rejects_an_assignment_outside_the_visible_devices(monkeypatch, visible):
    monkeypatch.setenv("LOCAL_RANK", "99")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", visible)
    monkeypatch.setenv("RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(worker_module, "get_resource_name", lambda: "NPU")
    monkeypatch.setattr(
        worker_module.ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_accelerator_ids=lambda: {"NPU": ["0"]}),
    )
    device = Mock()
    monkeypatch.setattr(worker_module, "get_torch_device", lambda: device)
    with pytest.raises(ValueError, match="outside ASCEND_RT_VISIBLE_DEVICES"):
        worker_module.Worker.__new__(worker_module.Worker)._setup_env_cuda_visible_devices()
    device.set_device.assert_not_called()


def test_non_npu_resource_keeps_its_existing_device_selection(monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "99")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5,6,7")
    monkeypatch.setenv("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(worker_module, "get_resource_name", lambda: "GPU")
    monkeypatch.setattr(
        worker_module.ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_accelerator_ids=lambda: {"GPU": ["6"]}),
    )
    device = Mock()
    monkeypatch.setattr(worker_module, "get_torch_device", lambda: device)
    worker_module.Worker.__new__(worker_module.Worker)._setup_env_cuda_visible_devices()
    device.set_device.assert_called_once_with(6)
