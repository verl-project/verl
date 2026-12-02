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
import warnings

from .base import BaseEngine, EngineRegistry

_LAZY_ENGINE_EXPORTS: dict[str, tuple[str, ...]] = {
    "FSDPEngine": (".fsdp",),
    "FSDPEngineWithLMHead": (".fsdp",),
    "FSDPTurboEngineWithLMHead": (".fsdp",),
    "TorchTitanEngine": (".torchtitan",),
    "TorchTitanEngineWithLMHead": (".torchtitan",),
    "VeOmniEngine": (".veomni",),
    "VeOmniEngineWithLMHead": (".veomni",),
    "AutomodelEngine": (".automodel",),
    "AutomodelEngineWithLMHead": (".automodel",),
    # Mindspeed must be imported before Megatron to ensure the related monkey patches take effect as expected
    "MindspeedEngineWithLMHead": (".mindspeed",),
    "MindspeedEngineWithValueHead": (".mindspeed",),
    "MegatronEngine": (".mindspeed", ".megatron"),
    "MegatronEngineWithLMHead": (".mindspeed", ".megatron"),
    "MegatronEngineWithValueHead": (".mindspeed", ".megatron"),
}

__all__ = [
    "BaseEngine",
    "EngineRegistry",
    *_LAZY_ENGINE_EXPORTS.keys(),
]


def __getattr__(name: str):
    if name in _LAZY_ENGINE_EXPORTS:
        modules = _LAZY_ENGINE_EXPORTS[name]
        for mod_name in modules[:-1]:
            try:
                importlib.import_module(mod_name, __name__)
            except ImportError:
                pass
        target_mod = modules[-1]
        try:
            mod = importlib.import_module(target_mod, __name__)
            return getattr(mod, name)
        except ImportError as e:
            warnings.warn(f"{target_mod.lstrip('.')} engine is not available: {e!r}", stacklevel=2)
            return None
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
