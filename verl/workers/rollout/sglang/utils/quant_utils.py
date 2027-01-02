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
"""SGLang MX low-precision config translation, weight export, and refit registration."""

import os
from collections.abc import Mapping
from copy import deepcopy
from typing import Any, Literal

from verl.workers.qat.quant_config import (
    is_all_mxfp8_config,
    is_mxfp4_w4a16_config,
    qat_modes_for_config,
    translate_mxfp8_to_sglang_fp8_config,
)
from verl.workers.rollout.sglang.patch.quant_refit_patch import REFIT_LOADER_FQN

_SGLangRefitKind = Literal["mxfp8", "mxfp4"]


def resolve_sglang_quantization_config(config: Any, model_config: Any) -> dict[str, Any] | None:
    """Return the rollout override or the model's native quantization config."""
    quantization = getattr(config, "quantization", None)
    if quantization is not None and quantization.enabled:
        return quantization.build_quantization_config(model_config.local_path)

    hf_config = model_config.hf_config
    native = getattr(hf_config, "quantization_config", None)
    if native is None:
        native = getattr(getattr(hf_config, "text_config", None), "quantization_config", None)
    if native is None:
        return None
    if hasattr(native, "to_dict"):
        native = native.to_dict()
    if not isinstance(native, Mapping):
        raise TypeError(f"quantization_config must be a mapping, got {type(native).__name__}")
    return dict(native)


def _sglang_has_dense_linear_targets(ct_config: Mapping[str, Any]) -> bool:
    ignore = list(ct_config.get("ignore") or ())
    dense_ignored = any(pat == r"re:.*" or "self_attn" in pat for pat in ignore)
    if dense_ignored:
        return False
    for group in (ct_config.get("config_groups") or {}).values():
        for target in group.get("targets") or ():
            norm = str(target).replace(r"\.", ".")
            if target == "Linear" or (".experts" not in norm and not norm.startswith("experts")):
                return True
    return False


def _sglang_refit_kind(quantization_config: Mapping[str, Any]) -> _SGLangRefitKind | None:
    """Return the format that needs SGLang's bucket-aware refit loader."""
    if quantization_config.get("quant_method") != "compressed-tensors":
        return None
    if is_mxfp4_w4a16_config(quantization_config):
        raise ValueError(
            "Weight-only MXFP4 rollout (moe_activation='bf16' / moe='MXFP4A16') is supported only with the vLLM rollout"
        )
    if is_all_mxfp8_config(quantization_config):
        return "mxfp8"

    modes = qat_modes_for_config(quantization_config)
    if "mxfp4_mxfp8" in modes:
        raise ValueError("SGLang does not support MXFP8 dense linear layers with MXFP4 routed experts.")
    if any(mode is not None and "mxfp4" in mode for mode in modes):
        if len(modes) > 1 or _sglang_has_dense_linear_targets(quantization_config):
            raise ValueError(
                "SGLang supports MXFP4 only for MoE-only routed experts without quantized dense linear layers."
            )
        return "mxfp4"
    return None


def uses_sglang_refit_loader(quantization_config: Mapping[str, Any]) -> bool:
    """Whether this config needs verl's bucket-aware SGLang refit loader."""
    return _sglang_refit_kind(quantization_config) is not None


def _is_nvfp4_quantization(quantization_config: Mapping[str, Any]) -> bool:
    """Whether a quantization config contains the NVFP4 format."""
    values = []

    def collect(value: Any) -> None:
        if isinstance(value, Mapping):
            for nested in value.values():
                collect(nested)
        elif isinstance(value, list | tuple):
            for nested in value:
                collect(nested)
        elif isinstance(value, str):
            values.append(value.lower())

    collect(quantization_config)
    return any("nvfp4" in value for value in values)


def set_default_sglang_quantization_backends(
    quantization_config: Mapping[str, Any] | None,
    engine_kwargs: dict[str, Any],
) -> None:
    """Default supported FP8/MXFP8/MXFP4 backends to DeepGEMM."""
    if quantization_config is None or _is_nvfp4_quantization(quantization_config):
        return
    for option in ("fp8_gemm_runner_backend", "moe_runner_backend"):
        engine_kwargs.setdefault(option, "deep_gemm")


def _prepare_refit_config(
    quantization_config: Mapping[str, Any],
    refit_kind: _SGLangRefitKind,
) -> dict[str, Any]:
    if refit_kind == "mxfp8":
        native_config = translate_mxfp8_to_sglang_fp8_config(quantization_config)

        # Scheduler subprocesses reconstruct ModelConfig. Mirror ignored layers
        # through SGLang's supported environment channel so they survive.
        existing = [item.strip() for item in os.environ.get("SGLANG_FP8_IGNORED_LAYERS", "").split(",") if item.strip()]
        for ignored in native_config["ignored_layers"]:
            if ignored not in existing:
                existing.append(ignored)
        os.environ["SGLANG_FP8_IGNORED_LAYERS"] = ",".join(existing)
        return native_config

    # Compressed-tensors raises when ordinary Linear modules match no group.
    # MXFP4 selects FusedMoE before ignore checks, so this keeps dense layers in BF16.
    ignored = r"re:.*"
    native_config = deepcopy(quantization_config)
    native_config["ignore"] = list(native_config.get("ignore") or [])
    if ignored not in native_config["ignore"]:
        native_config["ignore"].append(ignored)
    return native_config


def prepare_sglang_quantization(
    quantization_config: dict[str, Any],
    custom_weight_loader: list[str],
    engine_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Prepare one effective rollout config for SGLang launch and online refit."""
    refit_kind = _sglang_refit_kind(quantization_config)
    set_default_sglang_quantization_backends(quantization_config, engine_kwargs)

    if refit_kind is None:
        return quantization_config

    native_config = _prepare_refit_config(quantization_config, refit_kind)
    if REFIT_LOADER_FQN not in custom_weight_loader:
        custom_weight_loader.append(REFIT_LOADER_FQN)
    return native_config
