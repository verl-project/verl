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
import importlib.util

from .base import BaseEngine, EngineRegistry

# Backend engine modules are loaded lazily via `EngineRegistry`. On Ascend NPU
# environments where MindSpeed is installed, run its runtime/Megatron adaptor early
# (and initialize `veomni.utils.device` beforehand so `transfer_to_npu` does not
# cause VeOmni to misdetect NPU as GPU).
if importlib.util.find_spec("mindspeed") is not None:
    if importlib.util.find_spec("veomni") is not None:
        try:
            import veomni.utils.device  # noqa: F401
        except Exception:
            pass
    try:
        import mindspeed.megatron_adaptor  # noqa: F401
    except ImportError:
        pass

__all__ = [
    "BaseEngine",
    "EngineRegistry",
]
