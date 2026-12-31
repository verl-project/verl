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
from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import Any, Literal

from verl.workers.qat.quant_config import (
    _matches,
    is_all_mxfp8_config,
    qat_modes_for_config,
)
from verl.workers.rollout.sglang.patch.quant_refit_patch import REFIT_LOADER_FQN

_SGLangRefitKind = Literal["mxfp8", "mxfp4"]

_REGEX_IGNORE_TO_SGLANG = {
    r"re:.*lm_head$": "lm_head",
    r"re:.*embed_tokens$": "embed_tokens",
    r"re:.*visual\..*": "visual",
    r"re:^mtp\..*": "mtp",
    r"re:.*mlp\.gate$": "mlp.gate",
    r"re:.*block_sparse_moe\.gate$": "block_sparse_moe.gate",
    r"re:.*shared_expert_gate$": "shared_expert_gate",
    r"re:.*mlp\.experts\..*": "mlp.experts",
    # Qwen3.5 stores these separately in HF/Megatron but SGLang fuses them.
    r"re:.*linear_attn\.in_proj_[ab]$": ("in_proj_ba", "in_proj_b", "in_proj_a"),
}

# Attention module names in SGLang's MoE models. Nemotron-H's ``mixer`` is left out: it also holds the experts.
_ATTENTION_MODULES = frozenset({"self_attn", "attention", "attn"})
# One decoder layer in each layout the trainer exports: text-only models, then multimodal ones.
_DECODER_LAYERS = ("model.layers.0", "model.language_model.layers.0", "language_model.model.layers.0")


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


def _translate_ignored_layers(ignored_layers: Iterable[str]) -> list[str]:
    translated = []
    for ignored in ignored_layers:
        if ignored.startswith("re:"):
            native = _REGEX_IGNORE_TO_SGLANG.get(ignored)
            if native is None:
                raise ValueError(
                    f"SGLang native MXFP8 does not support regex ignored layer {ignored!r}; "
                    "use an exact module path or add an engine-name translation"
                )
            native_names = native if isinstance(native, tuple) else (native,)
        else:
            native_names = (ignored,)
        for native_name in native_names:
            if native_name not in translated:
                translated.append(native_name)
    return translated


def _check_dense_layers_ignored(ct_config: Mapping[str, Any], ignored_layers: Iterable[str]) -> None:
    """Reject a config, such as experts-only, whose dense layers SGLang would still build as MXFP8.

    SGLang's native config has no targets: it quantizes every layer that is not ignored. Dense layer
    names depend on the model, but every model has attention, so it must be targeted or ignored.
    """
    targets = [target for group in ct_config["config_groups"].values() for target in group["targets"]]
    attention = [f"{layer}.{module}.o_proj" for layer in _DECODER_LAYERS for module in _ATTENTION_MODULES]
    # The trainer falls back to a "Linear" target for every linear layer.
    if "Linear" in targets or any(_matches(name, targets) for name in attention):
        return
    if any(not _ATTENTION_MODULES.isdisjoint(ignored.split(".")) for ignored in ignored_layers):
        return
    raise ValueError(
        "SGLang cannot limit MXFP8 to the routed experts: it would build the dense layers as MXFP8 while the "
        "trainer sends them in BF16. Set rollout.quantization.linear=MXFP8, or keep it null and list every dense "
        "layer of the model in rollout.quantization.ignore, e.g. ['self_attn', 'shared_experts', 'mlp.gate_proj', "
        "'mlp.up_proj', 'mlp.down_proj']. With a config_file, set its targets to ['Linear'] or extend its ignore list."
    )


def translate_mxfp8_to_sglang_fp8_config(ct_config: Mapping[str, Any]) -> dict[str, Any]:
    """Translate an all-MXFP8 compressed-tensors override to native SGLang."""
    if not is_all_mxfp8_config(ct_config):
        raise ValueError("SGLang native MXFP8 translation requires every config group to use MXFP8")
    return {
        "quant_method": "mxfp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [1, 32],
        "ignored_layers": _translate_ignored_layers(ct_config.get("ignore") or []),
    }


def _sglang_refit_kind(quantization_config: Mapping[str, Any]) -> _SGLangRefitKind | None:
    """Return the format that needs SGLang's bucket-aware refit loader."""
    if is_all_mxfp8_config(quantization_config):
        return "mxfp8"
    if quantization_config.get("quant_method") != "compressed-tensors":
        return None

    modes = qat_modes_for_config(quantization_config)
    if "mxfp4_mxfp8" in modes:
        raise ValueError("SGLang does not support MXFP8 dense linear layers with MXFP4 routed experts.")
    if any("mxfp4" in mode for mode in modes):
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
        _check_dense_layers_ignored(quantization_config, existing)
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
