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

"""Prepare training configs and model-specific checkpoint loading for FSDP."""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any


def _as_quantization_config(config: Any) -> dict[str, Any] | None:
    if config is None:
        return None
    if hasattr(config, "to_dict"):
        config = config.to_dict()
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError(f"quantization_config must be a mapping, got {type(config).__name__}")


def prepare_hf_config_for_training(hf_config: Any) -> tuple[Any, dict[str, Any]]:
    """Prepare the model-loading config without modifying the rollout config.

    Enable dequantization for native static FP8 checkpoints using a config copy.
    Remove nested static FP8 metadata so high-precision exports stay unquantized.
    Register model-specific checkpoint conversions before loading weights.
    Return the training config and additional ``from_pretrained`` arguments;
    other configurations are returned unchanged with no additional arguments.
    """
    native = getattr(hf_config, "quantization_config", None)
    if native is None:
        native = getattr(getattr(hf_config, "text_config", None), "quantization_config", None)
    quantization = _as_quantization_config(native)
    if (
        quantization is None
        or quantization.get("quant_method") != "fp8"
        or quantization.get("activation_scheme") != "static"
    ):
        return hf_config, {}
    training_config = deepcopy(hf_config)
    training_config.quantization_config = {**quantization, "dequantize": True}
    # Transformers cleans up the top-level config after dequantizing, but not
    # text_config. Leaving that metadata would label BF16 HF exports as FP8.
    text_config = getattr(training_config, "text_config", None)
    nested_quantization = _as_quantization_config(getattr(text_config, "quantization_config", None))
    if (
        nested_quantization is not None
        and nested_quantization.get("quant_method") == "fp8"
        and nested_quantization.get("activation_scheme") == "static"
    ):
        del text_config.quantization_config
    load_kwargs = {}
    model_config = text_config if text_config is not None else training_config
    if getattr(model_config, "model_type", None) == "mistral4":
        from verl.workers.engine.fsdp.models.mistral4 import prepare_mistral4_model_loading

        load_kwargs = prepare_mistral4_model_loading(training_config)
    return training_config, load_kwargs
