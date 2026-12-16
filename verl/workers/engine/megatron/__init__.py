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
import importlib
import os

from verl.utils.distributed.device import is_cuda_available

_LAZY_EXPORTS = ("MegatronEngine", "MegatronEngineWithLMHead", "MegatronEngineWithValueHead")

__all__ = list(_LAZY_EXPORTS)


def _load_engines():
    # HACK Avoid cpu worker trigger cuda jit error
    added_arch_list = not is_cuda_available and "TORCH_CUDA_ARCH_LIST" not in os.environ
    if added_arch_list:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"
    try:
        return importlib.import_module(".transformer_impl", __name__)
    finally:
        if added_arch_list:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        return getattr(_load_engines(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
