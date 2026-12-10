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
"""Compressed-tensors quantization config schema helpers shared by training and rollout workers."""

import json
import re
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

__all__ = [
    "DEFAULT_IGNORE",
    "MOE_ACTIVATIONS",
    "MOE_TARGET",
    "SUPPORTED_SCHEMES",
    "build_compressed_tensors_config",
    "is_all_mxfp8_config",
    "is_mxfp4_w4a16_config",
    "is_mxfp4_w4a16_scheme",
    "is_nvfp4_per_token_config",
    "is_nvfp4_per_token_scheme",
    "nvfp4_per_token_module_matcher",
    "qat_modes_for_config",
]

# Match routed-expert module names independently of the model's MoE container
# (for example ``mlp.experts.0.gate_proj`` or
# ``block_sparse_moe.experts.0.w1``). This synthetic per-expert form is also
# how compressed-tensors resolves fused 3D expert tensors.
MOE_TARGET = r"re:.*\.experts\..*"

# Rollout refit presets (weight reload + process_weights_after_loading), mapped
# to the ModelOpt QAT mode that fake-quantizes identically (None = rollout-only).
SUPPORTED_SCHEMES: dict[str, Optional[str]] = {
    "FP8_BLOCK": "fp8",
    "MXFP8": "mxfp8",
    # There is no compressed-tensors preset for this combination.  verl's
    # MXFP4 mode deliberately means MXFP4 expert weights with dynamically
    # quantized MXFP8 expert inputs, rather than the upstream MXFP4 W4A4
    # preset.  Set ``moe_activation="bf16"`` (or shorthand ``moe="MXFP4A16"``)
    # for weight-only MXFP4 routed experts with 16-bit activations (W4A16).
    "MXFP4": "mxfp4",
    "MXFP4A16": None,
    # NVFP4 is deliberately W4A4 and routed-expert-only, and always runs with
    # per-token activations (``moe_activation=nvfp4_per_token``, the default).
    "NVFP4": "nvfp4",
}

# ``moe_activation`` overrides, named as vLLM's ``quantization_config.moe.activation``,
# mapped to the ``moe`` preset each applies to. ``bf16`` selects weight-only MXFP4
# routed experts (16-bit activations, W4A16); ``nvfp4_per_token`` quantizes NVFP4
# expert inputs per token at runtime, as Transformer Engine's row-scaled NVFP4
# training and NVFP4 QAT do.
MOE_ACTIVATIONS: dict[str, str] = {
    "bf16": "MXFP4",
    "nvfp4_per_token": "NVFP4",
}

# Presets whose override is their only supported activation scheme and default
# (NVFP4 has no static activation scales, whereas MXFP4 defaults to MXFP8 inputs).
_REQUIRED_MOE_ACTIVATIONS: dict[str, str] = {
    "NVFP4": "nvfp4_per_token",
}

# Layers that stay in high precision regardless of model. Patterns must start
# with "re:": vLLM rewrites plain dotted names through the model's
# WeightsMapper, but leaves regexes alone, so these match on both sides.
DEFAULT_IGNORE = [
    r"re:.*lm_head$",
    r"re:.*embed_tokens$",
    r"re:.*visual\..*",
    r"re:^mtp\..*",
    r"re:.*mlp\.gate$",
    # Router of Mixtral-style MoE blocks (Mixtral, MiniMax, Kimi-Linear).
    r"re:.*block_sparse_moe\.gate$",
    r"re:.*shared_expert_gate$",
]

_NUMERIC_FIELDS = {
    "num_bits",
    "type",
    "symmetric",
    "group_size",
    "strategy",
    "block_structure",
    "dynamic",
    "scale_dtype",
}


def _check_scheme(kind: str, scheme: Optional[str]) -> Optional[str]:
    if scheme is None:
        return None
    scheme = scheme.upper()
    if scheme not in SUPPORTED_SCHEMES:
        raise ValueError(f"Unsupported rollout quantization {kind}={scheme!r}, choose from {sorted(SUPPORTED_SCHEMES)}")
    return scheme


def _numerics(args: Optional["QuantizationArgs"]) -> Optional[dict[str, Any]]:
    return None if args is None else args.model_dump(include=_NUMERIC_FIELDS)


def _matches(name: str, targets: Iterable[str]) -> bool:
    for target in targets:
        if target.startswith("re:"):
            if re.match(target[3:], name):
                return True
        elif name == target:
            return True
    return False


def _scheme_for_preset(preset: str, targets: list[str], moe_activation: Optional[str] = None) -> "QuantizationScheme":
    """Resolve verl presets, including MXFP4×MXFP8 (W4A8) and weight-only MXFP4 (W4A16)."""
    from compressed_tensors.quantization import preset_name_to_scheme

    if preset == "MXFP4A16" or (preset == "MXFP4" and moe_activation == "bf16"):
        return preset_name_to_scheme("MXFP4A16", targets)
    scheme = preset_name_to_scheme(preset, targets)
    if moe_activation == "nvfp4_per_token":
        # Fully dynamic inputs: no static global scale, the kernel derives one per token.
        inputs = scheme.input_activations.model_copy(update={"dynamic": True, "observer": None})
        return scheme.model_copy(update={"input_activations": inputs})
    if preset == "MXFP4":
        mxfp8 = preset_name_to_scheme("MXFP8", targets)
        scheme = scheme.model_copy(update={"input_activations": mxfp8.input_activations})
    return scheme


def _preset_of(scheme: "QuantizationScheme") -> Optional[tuple[str, Optional[str]]]:
    """The supported ``(preset, moe_activation)`` ``scheme`` quantizes like, ignoring observers and targets."""
    variants = [(preset, None) for preset in SUPPORTED_SCHEMES if preset != "MXFP4A16"] + [
        (preset, activation) for activation, preset in MOE_ACTIVATIONS.items()
    ]
    for preset, activation in variants:
        reference = _scheme_for_preset(preset, scheme.targets, activation)
        if all(
            _numerics(getattr(scheme, kind)) == _numerics(getattr(reference, kind))
            for kind in ("weights", "input_activations", "output_activations")
        ):
            return preset, activation
    return None


def _group_schemes(ct_config: Mapping[str, Any]) -> list["QuantizationScheme"]:
    from compressed_tensors.quantization import QuantizationScheme

    return [
        QuantizationScheme.model_validate({k: v for k, v in group.items() if k != "format"})
        for group in ct_config["config_groups"].values()
    ]


def qat_modes_for_config(ct_config: Mapping[str, Any]) -> set[Optional[str]]:
    """ModelOpt QAT modes whose fake quant matches the config groups of a rollout ``quantization_config``."""
    variants = {_preset_of(scheme) for scheme in _group_schemes(ct_config)}
    if variants == {("MXFP4", None), ("MXFP8", None)}:
        return {"mxfp4_mxfp8"}
    modes: set[Optional[str]] = set()
    for variant in variants:
        if variant is None:
            modes.add(None)
        else:
            preset, activation = variant
            modes.add(SUPPORTED_SCHEMES[preset] if activation == _REQUIRED_MOE_ACTIVATIONS.get(preset) else None)
    return modes


def _w4a16_selects_module(
    module: str,
    scheme: "QuantizationScheme",
    all_schemes: list["QuantizationScheme"],
    ignore: list[str],
) -> bool:
    """Whether ``module`` resolves to ``scheme`` (or another MXFP4 W4A16 group) under compressed-tensors rules."""
    if _matches(module, ignore):
        return False
    if _matches(module, scheme.targets):
        return True
    if "Linear" not in scheme.targets:
        return False
    for other in all_schemes:
        if other is not scheme and _matches(module, other.targets):
            return _preset_of(other) == ("MXFP4", "bf16")
    return True


def _validate_mxfp4_w4a16_targets(
    scheme: "QuantizationScheme",
    all_schemes: list["QuantizationScheme"],
    ignore: list[str],
    source: str,
) -> None:
    """Ensure a weight-only MXFP4 group quantizes routed experts and excludes non-routed dense Linears."""

    def selected(probe: str) -> bool:
        return _w4a16_selects_module(probe, scheme, all_schemes, ignore)

    non_routed_categories: list[tuple[str, tuple[str, ...]]] = [
        (
            "self_attn",
            (
                "model.layers.0.self_attn.q_proj",
                "language_model.model.layers.0.self_attn.q_proj",
                "language_model.layers.0.self_attn.q_proj",
            ),
        ),
        (
            "shared_experts",
            (
                # MoE-layer probes avoid false positives when layer 0 is ignored wholesale as a leading dense MLP,
                # while exact layer-0 probe strings in ignore are also honored below.
                "model.layers.1.mlp.shared_experts.down_proj",
                "model.layers.1.mlp.shared_expert.down_proj",
                "language_model.model.layers.1.mlp.shared_experts.down_proj",
                "language_model.layers.1.mlp.shared_experts.down_proj",
                "language_model.model.layers.1.mlp.shared_expert.down_proj",
                "language_model.layers.1.mlp.shared_expert.down_proj",
            ),
        ),
        (
            "dense mlp",
            (
                "model.layers.0.mlp.down_proj",
                "language_model.model.layers.0.mlp.down_proj",
                "language_model.layers.0.mlp.down_proj",
            ),
        ),
        (
            "lm_head",
            (
                "lm_head",
                "model.lm_head",
                "language_model.lm_head",
            ),
        ),
    ]
    exact_layer0_shared_expert_ignores = {
        "model.layers.0.mlp.shared_experts.down_proj",
        "model.layers.0.mlp.shared_expert.down_proj",
    }
    unignored = []
    for category, probes in non_routed_categories:
        if category == "shared_experts" and exact_layer0_shared_expert_ignores.intersection(ignore):
            continue
        if all(selected(probe) for probe in probes):
            unignored.append(category)
    if unignored:
        raise ValueError(
            f"{source}: MXFP4 W4A16 targets must select routed MoE experts only; "
            f"unignored non-routed Linear modules: {', '.join(unignored)}"
        )

    if any(".experts." not in target.replace(r"\.", ".") for target in scheme.targets):
        routed_probes = (
            "model.layers.1.mlp.experts.0.down_proj",
            "model.layers.64.mlp.experts.0.down_proj",
            "language_model.model.layers.1.mlp.experts.0.down_proj",
            "language_model.layers.1.mlp.experts.0.down_proj",
            "language_model.model.layers.64.mlp.experts.0.down_proj",
            "language_model.layers.64.mlp.experts.0.down_proj",
        )
        if not any(selected(probe) for probe in routed_probes):
            raise ValueError(
                f"{source}: MXFP4 W4A16 targets must select routed MoE experts, "
                "but routed expert probes are ignored or unmatched"
            )


def _check_required_activations(ct_config: Mapping[str, Any], source: str) -> None:
    ignore = list(ct_config.get("ignore") or [])
    schemes = _group_schemes(ct_config)
    for scheme in schemes:
        variant = _preset_of(scheme)
        if variant is None:
            continue
        preset, activation = variant
        required = _REQUIRED_MOE_ACTIVATIONS.get(preset)
        if required is not None and activation != required:
            raise ValueError(f"{source}: {preset} is supported only with moe_activation={required}")
        if (preset, activation) == ("MXFP4", "bf16"):
            _validate_mxfp4_w4a16_targets(scheme, schemes, ignore, source)


def is_all_mxfp8_config(ct_config: Mapping[str, Any]) -> bool:
    """Whether every compressed-tensors group uses the MXFP8 preset."""
    if ct_config.get("quant_method") != "compressed-tensors" or not ct_config.get("config_groups"):
        return False
    return all(_preset_of(scheme) == ("MXFP8", None) for scheme in _group_schemes(ct_config))


def _is_mxfp4_args(args: Any) -> bool:
    if args is None:
        return False
    get = args.get if isinstance(args, Mapping) else lambda key: getattr(args, key, None)
    strategy, kind, scale_dtype = get("strategy"), get("type"), get("scale_dtype")
    return (
        getattr(strategy, "value", strategy) == "group"
        and getattr(kind, "value", kind) == "float"
        and get("num_bits") == 4
        and get("group_size") == 32
        and bool(get("symmetric"))
        and not bool(get("dynamic"))
        and str(scale_dtype) == "torch.uint8"
    )


def is_mxfp4_w4a16_scheme(weights: Any, input_activations: Any, output_activations: Any = None) -> bool:
    """Whether a config group is weight-only MXFP4 (group-32 E8M0 weights, unquantized activations)."""
    return _is_mxfp4_args(weights) and input_activations is None and output_activations is None


def is_mxfp4_w4a16_config(quantization_config: Any) -> bool:
    """Whether a ``quantization_config`` (dict or HF config object) has a weight-only MXFP4 group."""
    if hasattr(quantization_config, "to_dict"):
        quantization_config = quantization_config.to_dict()
    if not isinstance(quantization_config, Mapping) or quantization_config.get("quant_method") != "compressed-tensors":
        return False
    groups = (quantization_config.get("config_groups") or {}).values()
    return any(
        is_mxfp4_w4a16_scheme(group.get("weights"), group.get("input_activations"), group.get("output_activations"))
        for group in groups
    )


def _is_nvfp4_args(args: Any) -> bool:
    if args is None:
        return False
    get = args.get if isinstance(args, Mapping) else lambda key: getattr(args, key, None)
    strategy, kind = get("strategy"), get("type")
    return (
        getattr(strategy, "value", strategy) == "tensor_group"
        and getattr(kind, "value", kind) == "float"
        and get("num_bits") == 4
        and get("group_size") == 16
        and bool(get("symmetric"))
    )


def is_nvfp4_per_token_scheme(weights: Any, input_activations: Any) -> bool:
    """Whether a config group is per-token NVFP4: NVFP4 weights and fully dynamic NVFP4 inputs."""
    if not (_is_nvfp4_args(weights) and _is_nvfp4_args(input_activations)):
        return False
    dynamic = (
        input_activations.get("dynamic")
        if isinstance(input_activations, Mapping)
        else getattr(input_activations, "dynamic", None)
    )
    return dynamic is True


def is_nvfp4_per_token_config(quantization_config: Any) -> bool:
    """Whether a ``quantization_config`` (dict or HF config object) has a per-token NVFP4 group."""
    if hasattr(quantization_config, "to_dict"):
        quantization_config = quantization_config.to_dict()
    if not isinstance(quantization_config, Mapping) or quantization_config.get("quant_method") != "compressed-tensors":
        return False
    groups = (quantization_config.get("config_groups") or {}).values()
    return any(is_nvfp4_per_token_scheme(group.get("weights"), group.get("input_activations")) for group in groups)


def nvfp4_per_token_module_matcher(ct_config: Mapping[str, Any]) -> Callable[[str], bool]:
    """Predicate on an unfused expert projection name (``...experts.0.gate_proj``):
    whether ``ct_config`` quantizes it in per-token NVFP4.

    Uses the exporter's own name matching, so it covers any model the export does.
    """
    ignore = list(ct_config.get("ignore") or [])
    schemes = _group_schemes(ct_config)
    linear_scheme = next((s for s in schemes if "Linear" in s.targets), None)

    def _module_scheme(module: str) -> Optional["QuantizationScheme"]:
        if _matches(module, ignore):
            return None
        for scheme in schemes:
            if _matches(module, scheme.targets):
                return scheme
        return linear_scheme

    def matches(module: str) -> bool:
        scheme = _module_scheme(module)
        return scheme is not None and is_nvfp4_per_token_scheme(scheme.weights, scheme.input_activations)

    return matches


def _config_group(targets: list[str], preset: str, moe_activation: Optional[str] = None) -> dict[str, Any]:
    import torch
    from compressed_tensors.compressors.format import infer_module_format

    scheme = _scheme_for_preset(preset, targets, moe_activation)
    group = scheme.model_dump(mode="json", exclude_none=True)
    group["format"] = infer_module_format(torch.nn.Linear, scheme).value
    return group


def _load_config_file(config_file: str) -> dict[str, Any]:
    """Read a ``quantization_config`` (compressed-tensors or dynamic blockwise FP8)."""
    with open(config_file) as f:
        config = json.load(f)
    config = config.get("quantization_config", config)
    quant_method = str(config.get("quant_method", "")).lower()
    if quant_method == "fp8":
        activation_scheme = config.get("activation_scheme")
        block_size = config.get("weight_block_size")
        if activation_scheme != "dynamic" or not isinstance(block_size, list | tuple) or len(block_size) != 2:
            raise ValueError(
                f"{config_file}: native fp8 quantization_config requires "
                "activation_scheme='dynamic' and a 2-element weight_block_size"
            )
        return config
    if quant_method != "compressed-tensors" or not config.get("config_groups"):
        raise ValueError(f"{config_file} is not a compressed-tensors quantization_config with config_groups")
    for name, scheme in zip(config["config_groups"], _group_schemes(config), strict=True):
        if _preset_of(scheme) is None:
            raise ValueError(
                f"{config_file}: config group {name!r} does not match any supported scheme {sorted(SUPPORTED_SCHEMES)}"
            )
    _check_required_activations(config, config_file)
    return config


def build_compressed_tensors_config(
    *,
    linear: Optional[str],
    moe: Optional[str],
    ignore: Iterable[str],
    config_file: Optional[str],
    model_path: Optional[str] = None,
    moe_activation: Optional[str] = None,
) -> dict[str, Any]:
    """Build the HF compressed-tensors ``quantization_config`` for the rollout engine.

    Prefer ``RolloutQuantizationConfig.build_quantization_config``; the arguments mirror its fields.
    """
    ignore = list(ignore or [])
    if config_file:
        if linear or moe or moe_activation or ignore:
            raise ValueError(
                "rollout.quantization.config_file is exclusive with linear / moe / moe_activation / ignore"
            )
        return _load_config_file(config_file)

    linear = _check_scheme("linear", linear)
    moe = _check_scheme("moe", moe)
    if linear in ("MXFP4", "MXFP4A16", "NVFP4"):
        raise ValueError(
            f"{linear} is supported only for routed MoE experts; use BF16, FP8_BLOCK, or MXFP8 dense linear layers"
        )
    if moe_activation is not None:
        moe_activation = moe_activation.lower()
    if moe == "MXFP4A16":
        if moe_activation not in (None, "bf16"):
            supported = {activation: f"moe={preset}" for activation, preset in MOE_ACTIVATIONS.items()}
            raise ValueError(
                f"Unsupported rollout.quantization.moe_activation={moe_activation!r} with moe='MXFP4A16': {supported}"
            )
        moe = "MXFP4"
        moe_activation = "bf16"
    if moe_activation is None:
        moe_activation = _REQUIRED_MOE_ACTIVATIONS.get(moe)
    if moe_activation is not None and MOE_ACTIVATIONS.get(moe_activation) != moe:
        supported = {activation: f"moe={preset}" for activation, preset in MOE_ACTIVATIONS.items()}
        raise ValueError(
            f"Unsupported rollout.quantization.moe_activation={moe_activation!r} with moe={moe!r}: {supported}"
        )
    if linear is None and moe is None:
        raise ValueError("rollout quantization needs at least one of `linear` / `moe`")

    ignore = DEFAULT_IGNORE + ignore

    config_groups: dict[str, Any] = {}
    if linear == moe and moe_activation is None:
        config_groups["group_0"] = _config_group(["Linear"], linear)
    else:
        # A regex target wins over the class name, so experts always get the MoE scheme.
        if moe is not None:
            config_groups["group_moe"] = _config_group([MOE_TARGET], moe, moe_activation)
        else:
            ignore.append(MOE_TARGET)
        if linear is not None:
            config_groups["group_linear"] = _config_group(["Linear"], linear)

    formats = {g["format"] for g in config_groups.values()}
    return {
        "quant_method": "compressed-tensors",
        "format": formats.pop() if len(formats) == 1 else "mixed-precision",
        "quantization_status": "compressed",
        "config_groups": config_groups,
        "ignore": ignore,
        "kv_cache_scheme": None,
        "sparsity_config": {},
        "global_compression_ratio": None,
    }
