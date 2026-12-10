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
    "has_mixed_mxfp4_w4a16_and_w4a8_groups",
    "has_non_w4a16_moe_groups",
    "is_all_mxfp8_config",
    "is_mxfp4_w4a16_config",
    "is_mxfp4_w4a16_scheme",
    "is_nvfp4_per_token_config",
    "is_nvfp4_per_token_scheme",
    "nvfp4_per_token_module_matcher",
    "qat_modes_for_config",
    "translate_mxfp8_to_sglang_fp8_config",
]

# Match routed-expert module names independently of the model's MoE container
# (for example ``mlp.experts.0.gate_proj`` or
# ``block_sparse_moe.experts.0.w1``). This synthetic per-expert form is also
# how compressed-tensors resolves fused 3D expert tensors.
MOE_TARGET = r"re:.*\.experts\..*"

# Presets whose rollout refit path (weight reload + process_weights_after_loading)
# has been validated, mapped to the ModelOpt QAT mode that fake-quantizes identically.
SUPPORTED_SCHEMES: dict[str, Optional[str]] = {
    "FP8_BLOCK": "fp8",
    "MXFP8": "mxfp8",
    # There is no compressed-tensors preset for this combination.  verl's
    # MXFP4 mode deliberately means MXFP4 expert weights with dynamically
    # quantized MXFP8 expert inputs, rather than the upstream MXFP4 W4A4
    # preset.
    "MXFP4": "mxfp4",
    # NVFP4 is deliberately W4A4 and routed-expert-only, and always runs with
    # per-token activations (``moe_activation=nvfp4_per_token``, the default).
    "NVFP4": "nvfp4",
}

# ``moe_activation`` overrides, named as vLLM's ``quantization_config.moe.activation``,
# mapped to the ``moe`` preset each applies to. ``nvfp4_per_token`` quantizes the
# NVFP4 expert inputs per token at runtime, as Transformer Engine's row-scaled NVFP4
# training and NVFP4 QAT do.
MOE_ACTIVATIONS: dict[str, str] = {
    "nvfp4_per_token": "NVFP4",
}

# Each override is the only activation scheme verl runs for its preset, and its default:
# NVFP4 has no static activation scales.
_REQUIRED_MOE_ACTIVATIONS: dict[str, str] = {preset: activation for activation, preset in MOE_ACTIVATIONS.items()}

# Layers that stay in high precision regardless of model. Patterns must start
# with "re:": vLLM rewrites plain dotted names through the model's
# WeightsMapper, but leaves regexes alone, so these match on both sides.
DEFAULT_IGNORE = [
    r"re:.*lm_head$",
    r"re:.*embed_tokens$",
    r"re:.*visual\..*",
    r"re:^mtp\..*",
    r"re:.*mlp\.gate$",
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
    """Resolve verl presets, including the MXFP4-weight/MXFP8-input combination."""
    from compressed_tensors.quantization import preset_name_to_scheme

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
    variants = [(preset, None) for preset in SUPPORTED_SCHEMES] + [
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


_NON_LINEAR_2D_MODULES = re.compile(
    r"(?:^|.*\.)(embed_tokens|tok_embeddings|word_embeddings|position_embeddings?|wte|wpe"
    r"|mlp\.gate|shared_expert_gate|block_sparse_moe\.gate)$"
)


def _check_required_activations(ct_config: Mapping[str, Any], source: str) -> None:
    for preset, activation in filter(None, (_preset_of(scheme) for scheme in _group_schemes(ct_config))):
        required = _REQUIRED_MOE_ACTIVATIONS.get(preset)
        if required is not None and activation != required:
            raise ValueError(f"{source}: {preset} is supported only with moe_activation={required}")


def is_all_mxfp8_config(ct_config: Mapping[str, Any]) -> bool:
    """Whether every compressed-tensors group uses the MXFP8 preset."""
    if ct_config.get("quant_method") != "compressed-tensors" or not ct_config.get("config_groups"):
        return False
    return all(_preset_of(scheme) == ("MXFP8", None) for scheme in _group_schemes(ct_config))


_REGEX_IGNORE_TO_SGLANG: dict[str, str | tuple[str, ...]] = {
    r"re:.*lm_head$": "lm_head",
    r"re:.*embed_tokens$": "embed_tokens",
    r"re:.*visual\..*": "visual",
    r"re:^mtp\..*": "mtp",
    r"re:.*mlp\.gate$": "mlp.gate",
    r"re:.*shared_expert_gate$": "shared_expert_gate",
    r"re:.*mlp\.experts\..*": "mlp.experts",
    MOE_TARGET: ("mlp.experts", "block_sparse_moe.experts"),
    # Qwen3.5 stores these separately in HF/Megatron but SGLang fuses them.
    r"re:.*linear_attn\.in_proj_[ab]$": ("in_proj_ba", "in_proj_b", "in_proj_a"),
}


def _translate_sglang_ignored_layers(ignored_layers: Iterable[str]) -> list[str]:
    translated: list[str] = []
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


def translate_mxfp8_to_sglang_fp8_config(ct_config: Mapping[str, Any]) -> dict[str, Any]:
    """Translate an all-MXFP8 compressed-tensors override to native SGLang ``quantization_config``."""
    if not is_all_mxfp8_config(ct_config):
        raise ValueError("SGLang native MXFP8 translation requires every config group to use MXFP8")
    return {
        "quant_method": "mxfp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [1, 32],
        "ignored_layers": _translate_sglang_ignored_layers(ct_config.get("ignore") or []),
    }


def _is_mxfp4_weight_args(args: Any) -> bool:
    if args is None:
        return False
    get = args.get if isinstance(args, Mapping) else lambda key: getattr(args, key, None)
    raw_strategy, kind, scale_dtype = get("strategy"), get("type"), get("scale_dtype")
    group_size = get("group_size")
    if raw_strategy is None and isinstance(group_size, int) and not isinstance(group_size, bool) and group_size > 0:
        strategy = "group"
    else:
        strategy = getattr(raw_strategy, "value", raw_strategy)
        if isinstance(strategy, str):
            strategy = strategy.lower()
    kind_val = getattr(kind, "value", kind)
    if isinstance(kind_val, str):
        kind_val = kind_val.lower()
    raw_symmetric = get("symmetric")
    symmetric = True if raw_symmetric is None else bool(raw_symmetric)
    raw_dynamic = get("dynamic")
    dynamic = False if raw_dynamic is None else bool(raw_dynamic)
    return (
        strategy == "group"
        and kind_val == "float"
        and get("num_bits") == 4
        and group_size == 32
        and symmetric
        and not dynamic
        and scale_dtype is not None
        and str(scale_dtype).removeprefix("torch.") == "uint8"
    )


def is_mxfp4_w4a16_scheme(
    weights: Any,
    input_activations: Any,
    output_activations: Any = None,
    *,
    group_format: Optional[str] = None,
) -> bool:
    """Whether a config group is weight-only MXFP4 (group-32 E8M0 weights, unquantized activations)."""
    if input_activations is not None or output_activations is not None:
        return False
    if group_format is not None and group_format not in ("mxfp4-pack-quantized", "mixed-precision"):
        return False
    return _is_mxfp4_weight_args(weights)


def is_mxfp4_w4a16_config(quantization_config: Any) -> bool:
    """Whether a ``quantization_config`` (dict or HF config object) has a weight-only MXFP4 (W4A16) group."""
    if hasattr(quantization_config, "to_dict"):
        quantization_config = quantization_config.to_dict()
    if not isinstance(quantization_config, Mapping) or quantization_config.get("quant_method") != "compressed-tensors":
        return False
    groups = (quantization_config.get("config_groups") or {}).values()
    return any(
        is_mxfp4_w4a16_scheme(
            group.get("weights"),
            group.get("input_activations"),
            group.get("output_activations"),
            group_format=group.get("format"),
        )
        for group in groups
    )


def has_mixed_mxfp4_w4a16_and_w4a8_groups(quantization_config: Any) -> bool:
    """Whether a ``quantization_config`` mixes weight-only MXFP4 (W4A16) and dynamic-activation MXFP4 groups."""
    if hasattr(quantization_config, "to_dict"):
        quantization_config = quantization_config.to_dict()
    if not isinstance(quantization_config, Mapping) or quantization_config.get("quant_method") != "compressed-tensors":
        return False
    groups = list((quantization_config.get("config_groups") or {}).values())
    has_w4a16 = any(
        is_mxfp4_w4a16_scheme(
            group.get("weights"),
            group.get("input_activations"),
            group.get("output_activations"),
            group_format=group.get("format"),
        )
        for group in groups
    )
    has_quantized_act_mxfp4 = any(
        _is_mxfp4_weight_args(group.get("weights"))
        and (group.get("input_activations") is not None or group.get("output_activations") is not None)
        for group in groups
    )
    return has_w4a16 and has_quantized_act_mxfp4


def has_non_w4a16_moe_groups(quantization_config: Any) -> bool:
    """Whether a W4A16 ``quantization_config`` also assigns another quantization scheme to routed experts."""
    if hasattr(quantization_config, "to_dict"):
        quantization_config = quantization_config.to_dict()
    if not isinstance(quantization_config, Mapping) or not is_mxfp4_w4a16_config(quantization_config):
        return False
    groups = list((quantization_config.get("config_groups") or {}).values())
    w4a16_targets: list[str] = []
    other_targets: list[str] = []
    for group in groups:
        targets = list(group.get("targets") or [])
        if is_mxfp4_w4a16_scheme(
            group.get("weights"),
            group.get("input_activations"),
            group.get("output_activations"),
            group_format=group.get("format"),
        ):
            w4a16_targets.extend(targets)
        else:
            other_targets.extend(targets)
    if not other_targets:
        return False
    w4a16_covers_all_experts = MOE_TARGET in w4a16_targets
    mentioned = sorted({int(tok) for pat in other_targets for tok in re.findall(r"\d+", pat) if int(tok) <= 2048})[:24]
    nums = sorted({0, 1, 2, *mentioned})
    expert_probes = [
        f"{prefix}.{layer}.{container}.0.{proj}"
        for prefix in ("model.layers", "language_model.model.layers", "language_model.layers")
        for layer in nums
        for container, proj in (("mlp.experts", "gate_proj"), ("block_sparse_moe.experts", "w1"))
    ]
    for target in other_targets:
        if target == "Linear":
            if not w4a16_covers_all_experts:
                return True
        elif "experts" in target or any(_matches(probe, [target]) for probe in expert_probes):
            return True
    return False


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
    """Read a compressed-tensors ``quantization_config`` (bare, or inside an HF ``config.json``)."""
    import torch
    from compressed_tensors.compressors.format import infer_module_format

    with open(config_file) as f:
        config = json.load(f)
    config = config.get("quantization_config", config)
    if config.get("quant_method") != "compressed-tensors" or not config.get("config_groups"):
        raise ValueError(f"{config_file} is not a compressed-tensors quantization_config with config_groups")
    inferred_formats: set[str] = set()
    for name, scheme in zip(config["config_groups"], _group_schemes(config), strict=True):
        group_raw = config["config_groups"][name]
        group_fmt = group_raw.get("format") if isinstance(group_raw, Mapping) else None
        expected_fmt = infer_module_format(torch.nn.Linear, scheme).value
        if group_fmt is not None and group_fmt != expected_fmt:
            raise ValueError(
                f"{config_file}: config group {name!r} declares format={group_fmt!r}, "
                f"which contradicts inferred format {expected_fmt!r}"
            )
        inferred_formats.add(expected_fmt)
        if _preset_of(scheme) is None and not is_mxfp4_w4a16_scheme(
            scheme.weights,
            scheme.input_activations,
            scheme.output_activations,
            group_format=group_fmt,
        ):
            raise ValueError(
                f"{config_file}: config group {name!r} does not match any supported scheme {sorted(SUPPORTED_SCHEMES)}"
            )
    top_fmt = config.get("format")
    if top_fmt is not None:
        valid_top_fmts = (
            {next(iter(inferred_formats)), "mixed-precision"} if len(inferred_formats) == 1 else {"mixed-precision"}
        )
        if top_fmt not in valid_top_fmts:
            raise ValueError(
                f"{config_file}: top-level format={top_fmt!r} contradicts config_groups inferred formats "
                f"{sorted(inferred_formats)}"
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
    if moe_activation is None:
        moe_activation = _REQUIRED_MOE_ACTIVATIONS.get(moe)
    if moe_activation is not None and MOE_ACTIVATIONS.get(moe_activation) != moe:
        supported = {activation: f"moe={preset}" for activation, preset in MOE_ACTIVATIONS.items()}
        raise ValueError(
            f"Unsupported rollout.quantization.moe_activation={moe_activation!r} with moe={moe!r}: {supported}"
        )
    if linear in ("MXFP4", "NVFP4"):
        raise ValueError(f"{linear} is supported only for routed MoE experts; use BF16 or MXFP8 dense linear layers")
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
