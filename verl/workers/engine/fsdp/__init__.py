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

_LAZY_EXPORTS = {
    "FSDPEngine": ".transformer_impl",
    "FSDPEngineWithLMHead": ".transformer_impl",
    "FSDPTurboEngineWithLMHead": ".fsdp_turbo_impl",
    "FSDPTurboDSV41EngineWithLMHead": ".fsdp_turbo_dsv41_impl",
}

__all__ = [
    "FSDPEngine",
    "FSDPEngineWithLMHead",
    "FSDPTurboDSV41EngineWithLMHead",
    "FSDPTurboEngineWithLMHead",
]


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib

        mod = importlib.import_module(_LAZY_EXPORTS[name], __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
