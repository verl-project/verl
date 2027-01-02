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

"""Configuration of routed-expert W4A4 MXFP4 training (``override_transformer_config.fp4_recipe=mxfp4``)."""

from typing import Any, MutableMapping

from verl.workers.qat.low_precision import real_mxfp4_enabled

# verl implements the recipe itself, so these keys select it and never reach Megatron-Core, whose FP4 recipes are
# Transformer Engine's.
FP4_BACKWARD_KEY = "fp4_backward"
# dequantized: BF16 GEMMs on the dequantized forward operands; mxfp4: MXFP4 GEMMs
BACKWARD_MODES = ("dequantized", "mxfp4")
DEFAULT_BACKWARD = "dequantized"
_RECIPE_KEYS = ("fp4", "fp4_recipe", FP4_BACKWARD_KEY)
# Megatron-Core FP4 options that select layers or parameters for its own FP4 autocast.
_UNSUPPORTED_KEYS = ("fp4_param", "first_last_layers_bf16", "num_layers_at_start_in_bf16", "num_layers_at_end_in_bf16")


def real_mxfp4_backward(override_transformer_config: MutableMapping[str, Any]) -> str:
    backward = override_transformer_config.get(FP4_BACKWARD_KEY) or DEFAULT_BACKWARD
    if backward not in BACKWARD_MODES:
        raise ValueError(
            f"override_transformer_config.{FP4_BACKWARD_KEY} must be one of {BACKWARD_MODES}, got {backward!r}"
        )
    return backward


def pop_real_mxfp4_overrides(override_transformer_config: MutableMapping[str, Any]) -> str:
    """Validate and remove the MXFP4 recipe keys from a Megatron override dict; returns the backward mode."""
    if not real_mxfp4_enabled(override_transformer_config):
        raise ValueError("override_transformer_config does not select fp4=e2m1 with fp4_recipe=mxfp4")
    if override_transformer_config.get("fp8") not in (None, False):
        raise ValueError("override_transformer_config.fp4 cannot be combined with fp8")
    if override_transformer_config.get("quant_recipe") is not None:
        raise ValueError("MXFP4 training does not take a Megatron-Core quant_recipe")
    unsupported = [key for key in _UNSUPPORTED_KEYS if override_transformer_config.get(key)]
    if unsupported:
        raise ValueError(f"MXFP4 training covers every routed expert and keeps BF16 parameters; unset {unsupported}")
    backward = real_mxfp4_backward(override_transformer_config)
    for key in _RECIPE_KEYS:
        override_transformer_config.pop(key, None)
    return backward
