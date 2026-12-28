# Copyright 2026 Individual Contributor: wanhaozhang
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

"""Regression tests for the Ascend IPC hardware capability check."""

import subprocess
from unittest.mock import patch

import pytest

from verl.plugin.platform.platform_npu import PlatformNPU
from verl.utils.distributed import device

HW = device.AscendHardwareVersion


@pytest.mark.parametrize("name", ["Ascend950", "Ascend910_95"])
def test_a5_ipc_does_not_spawn_board_query(name, monkeypatch):
    import sys
    from types import SimpleNamespace

    npu = SimpleNamespace(get_device_name=lambda: name)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu))
    with patch.object(device, "_get_npu_board_info", side_effect=AssertionError("unexpected probe")):
        assert PlatformNPU.is_ipc_supported(None) is True


@pytest.mark.parametrize("hardware", [HW.A2, HW.A3, HW.MAX_VERSION, HW.NONE])
@pytest.mark.parametrize("allowed", [True, False])
def test_other_devices_still_require_version_check(hardware, allowed):
    with (
        patch.object(device, "get_npu_hardware_version", return_value=hardware),
        patch.object(device, "get_npu_versions", return_value=(hardware, "driver", "cann")),
        patch.object(device, "check_ipc_version_support", return_value=allowed) as check,
    ):
        assert PlatformNPU.is_ipc_supported(None) is allowed
        check.assert_called_once_with("driver", "cann")


def test_board_probe_failure_is_not_silenced():
    with (
        patch.object(device, "get_npu_hardware_version", return_value=HW.A3),
        patch.object(device, "get_npu_versions", side_effect=subprocess.CalledProcessError(1, "npu-smi")),
        pytest.raises(RuntimeError, match="Failed to execute npu-smi"),
    ):
        PlatformNPU.is_ipc_supported(None)
