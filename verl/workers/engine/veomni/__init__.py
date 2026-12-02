# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

from importlib import import_module
from importlib.util import find_spec
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .transformer_impl import (
        VeOmniEngine as VeOmniEngine,
    )
    from .transformer_impl import (
        VeOmniEngineWithLMHead as VeOmniEngineWithLMHead,
    )
    from .transformer_impl import (
        VeOmniEngineWithValueHead as VeOmniEngineWithValueHead,
    )

_LAZY_EXPORTS = ("VeOmniEngine", "VeOmniEngineWithLMHead", "VeOmniEngineWithValueHead")
__all__ = list(_LAZY_EXPORTS) if find_spec("veomni") is not None else []


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module = import_module(".transformer_impl", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
