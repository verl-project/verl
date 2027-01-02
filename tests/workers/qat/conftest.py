# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Hardware requirements for Ascend quantization tests."""

from importlib.util import find_spec

import pytest


@pytest.fixture(scope="module")
def a5_npu():
    """Check the visible device at setup before importing quantization kernels."""
    if find_spec("torch_npu") is None:
        pytest.skip("Requires Ascend A5 (950) and torch_npu")

    import torch_npu

    if not torch_npu.npu.is_available():
        pytest.skip("Requires a visible Ascend A5 (950) NPU")

    from verl.utils.distributed.device import AscendHardwareVersion, get_npu_hardware_version

    hardware = get_npu_hardware_version()
    if hardware != AscendHardwareVersion.A5:
        pytest.skip(f"Requires Ascend A5 (950), detected {hardware.name}")
    return torch_npu
