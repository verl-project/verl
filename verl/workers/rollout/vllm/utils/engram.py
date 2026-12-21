# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""vLLM-specific Engram model discovery and sleep handling."""

from __future__ import annotations

import fnmatch
from collections.abc import Iterable

import torch

from verl.utils.tensor.engram import (
    extract_engram_layer_ids,
    find_model_engram_parameters,
    is_engram_safetensors_key,
    is_engram_table_param,
    iter_engram_safetensors_batches,
)

__all__ = [
    "extract_engram_layer_ids",
    "find_model_engram_parameters",
    "has_unpreserved_device_engram_params",
    "is_engram_safetensors_key",
    "is_engram_table_param",
    "iter_engram_safetensors_batches",
]


def has_unpreserved_device_engram_params(
    models_with_prefix: Iterable[tuple[torch.nn.Module, str]],
    sleep_preserve_parameter_names: Iterable[str] | None = None,
) -> bool:
    """Return True if any Engram/PLE table lives on an accelerator and is cleared by level-2 sleep."""
    preserve_patterns = tuple(sleep_preserve_parameter_names or ())
    for model, prefix in models_with_prefix:
        if model is None:
            continue
        for name, param in model.named_parameters():
            if not is_engram_table_param(name):
                continue
            if param.is_cpu:
                continue
            match_name = f"{prefix}{name}" if prefix else name
            if preserve_patterns and any(fnmatch.fnmatchcase(match_name, pat) for pat in preserve_patterns):
                continue
            return True
    return False
