# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import os
from importlib.metadata import PackageNotFoundError, version

try:
    from .patch.npu_patch import apply_npu_vllm_patches

    # Apply NPU-specific vLLM patches when this package is imported.
    # Remove this when https://github.com/vllm-project/vllm-ascend/issues/5915 is fixed.
    apply_npu_vllm_patches()
except ImportError:
    pass

vllm_package_name = "vllm"


def get_version(pkg):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


def _resolve_vllm_package_version():
    ver = get_version(vllm_package_name)
    if ver is None:
        raise PackageNotFoundError(
            "To use vllm rollout, please ensure the 'vllm' package is properly installed. See "
            "https://verl.readthedocs.io/en/latest/start/install.html for more details"
        )
    if "ROCM_PATH" in os.environ:
        import re

        match = re.match(r"(\d+\.\d+\.?\d*)", ver)
        if match:
            ver = match.group(1)
        else:
            raise ValueError(f"Warning: Could not parse version format: {ver}")
    return ver


def __getattr__(name: str):
    if name == "ServerAdapter":
        _resolve_vllm_package_version()
        from .vllm_rollout import ServerAdapter

        return ServerAdapter
    if name == "vllm_package_version":
        return _resolve_vllm_package_version()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
