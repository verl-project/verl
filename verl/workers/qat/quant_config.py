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

import functools
import json
import os
import re
import struct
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


@functools.lru_cache(maxsize=1)
def _reference_preset_numerics() -> tuple[
    tuple[
        tuple[str, Optional[str]],
        tuple[Optional[dict[str, Any]], Optional[dict[str, Any]], Optional[dict[str, Any]]],
    ],
    ...,
]:
    variants = [(preset, None) for preset in SUPPORTED_SCHEMES if preset != "MXFP4A16"] + [
        (preset, activation) for activation, preset in MOE_ACTIVATIONS.items()
    ]
    table = []
    for preset, activation in variants:
        reference = _scheme_for_preset(preset, ["Linear"], activation)
        ref_numerics = tuple(
            _numerics(getattr(reference, kind)) for kind in ("weights", "input_activations", "output_activations")
        )
        table.append(((preset, activation), ref_numerics))
    return tuple(table)


def _preset_of(scheme: "QuantizationScheme") -> Optional[tuple[str, Optional[str]]]:
    """The supported ``(preset, moe_activation)`` ``scheme`` quantizes like, ignoring observers and targets."""
    scheme_numerics = tuple(
        _numerics(getattr(scheme, kind)) for kind in ("weights", "input_activations", "output_activations")
    )
    for variant, ref_numerics in _reference_preset_numerics():
        if scheme_numerics == ref_numerics:
            return variant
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
_CKPT_UNPACKED_EXPERT = re.compile(
    r"^(?P<container>.*\.experts)\.(?P<eid>\d+)\.(?P<proj>[^.]+)\.(?:weight|weight_packed)$"
)
_CKPT_PACKED_EXPERT = re.compile(
    r"^(?P<container>.*\.experts)\.(?P<proj>gate_up_proj|down_proj)(?:\.(?:weight|weight_packed))?$"
)
_MAX_SAFETENSORS_HEADER_SIZE = 100_000_000


def _effective_group_scheme(
    module: str,
    all_schemes: list["QuantizationScheme"],
    ignore: list[str],
    source: str,
    scheme_presets: Optional[Mapping[int, Optional[tuple[str, Optional[str]]]]] = None,
) -> Optional["QuantizationScheme"]:
    """Resolve the effective compressed-tensors group for ``module``, rejecting conflicting matches."""
    if _matches(module, ignore):
        return None

    def preset_for(scheme: "QuantizationScheme") -> Optional[tuple[str, Optional[str]]]:
        if scheme_presets is not None and id(scheme) in scheme_presets:
            return scheme_presets[id(scheme)]
        return _preset_of(scheme)

    matched = [s for s in all_schemes if any(t != "Linear" and _matches(module, [t]) for t in s.targets)]
    if len(matched) > 1 and len({preset_for(s) for s in matched}) > 1:
        raise ValueError(f"{source}: conflicting quantization config_groups match module {module!r}")
    if matched:
        return matched[0]
    linear_matches = [s for s in all_schemes if "Linear" in s.targets]
    if len(linear_matches) > 1 and len({preset_for(s) for s in linear_matches}) > 1:
        raise ValueError(f"{source}: conflicting 'Linear' quantization config_groups")
    return linear_matches[0] if linear_matches else None


def _read_safetensors_header(path: str) -> Optional[dict[str, Any]]:
    try:
        with open(path, "rb") as f:
            file_size = os.fstat(f.fileno()).st_size
            if file_size <= 8:
                return None
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return None
            (header_len,) = struct.unpack("<Q", raw_len)
            if header_len <= 0 or header_len > min(_MAX_SAFETENSORS_HEADER_SIZE, file_size - 8):
                return None
            raw = f.read(header_len)
            if len(raw) != header_len:
                return None
            header = json.loads(raw.decode("utf-8"))
            return header if isinstance(header, dict) else None
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _read_checkpoint_num_experts(model_path: str) -> Optional[int]:
    cfg_path = os.path.join(model_path, "config.json")
    if not os.path.isfile(cfg_path):
        return None
    try:
        with open(cfg_path) as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        return None
    for sub in (cfg, cfg.get("text_config") if isinstance(cfg.get("text_config"), Mapping) else {}):
        if not isinstance(sub, Mapping):
            continue
        for key in ("n_routed_experts", "num_local_experts", "num_experts"):
            val = sub.get(key)
            if isinstance(val, int) and val > 0:
                return val
    return None


def _validate_mxfp4_w4a16_against_checkpoint(
    scheme: "QuantizationScheme",
    all_schemes: list["QuantizationScheme"],
    ignore: list[str],
    source: str,
    model_path: Optional[str],
    *,
    scheme_presets: Optional[Mapping[int, Optional[tuple[str, Optional[str]]]]] = None,
) -> bool:
    """When ``model_path`` points to a local safetensors checkpoint, validate W4A16 against real modules."""
    if not model_path or not os.path.isdir(model_path):
        return False
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    single_path = os.path.join(model_path, "model.safetensors")
    weight_to_shard: dict[str, str] = {}
    shard_headers: dict[str, Optional[dict[str, Any]]] = {}
    if os.path.isfile(index_path):
        try:
            with open(index_path) as f:
                weight_map = json.load(f).get("weight_map") or {}
        except (OSError, ValueError):
            return False
        weight_to_shard = {str(k): os.path.join(model_path, str(v)) for k, v in weight_map.items()}
    elif os.path.isfile(single_path):
        header = _read_safetensors_header(single_path)
        if not header:
            return False
        shard_headers[single_path] = header
        weight_to_shard = {k: single_path for k in header if k != "__metadata__"}
    else:
        return False

    if not weight_to_shard:
        return False

    if scheme_presets is None:
        scheme_presets = {id(s): _preset_of(s) for s in all_schemes}

    num_experts = _read_checkpoint_num_experts(model_path) or 2
    expert_containers: dict[str, set[str]] = {}
    non_expert_weights: list[tuple[str, str]] = []
    for key, shard_path in weight_to_shard.items():
        m_unpacked = _CKPT_UNPACKED_EXPERT.match(key)
        if m_unpacked:
            mod = f"{m_unpacked['container']}.{m_unpacked['eid']}.{m_unpacked['proj']}"
            expert_containers.setdefault(m_unpacked["container"], set()).add(mod)
            continue
        m_packed = _CKPT_PACKED_EXPERT.match(key)
        if m_packed:
            projs = ("gate_proj", "up_proj") if m_packed["proj"] == "gate_up_proj" else ("down_proj",)
            bucket = expert_containers.setdefault(m_packed["container"], set())
            for eid in range(num_experts):
                for proj in projs:
                    bucket.add(f"{m_packed['container']}.{eid}.{proj}")
            continue
        if (key.endswith(".weight") or key.endswith(".weight_packed")) and ".experts." not in key:
            non_expert_weights.append((key, shard_path))

    ndim_by_pattern: dict[str, Optional[int]] = {}
    for key, shard_path in non_expert_weights:
        mod = key.removesuffix(".weight_packed").removesuffix(".weight")
        if _NON_LINEAR_2D_MODULES.match(mod):
            continue
        eff = _effective_group_scheme(mod, all_schemes, ignore, source, scheme_presets=scheme_presets)
        if eff is None or scheme_presets[id(eff)] != ("MXFP4", "bf16"):
            continue
        is_norm_key = "norm" in mod.lower()
        cache_key = re.sub(r"\.\d+\.", ".*.", key) if is_norm_key else key
        if cache_key not in ndim_by_pattern:
            if shard_path not in shard_headers:
                shard_headers[shard_path] = _read_safetensors_header(shard_path)
            header = shard_headers[shard_path]
            if not isinstance(header, Mapping):
                return False
            meta = header.get(key)
            shape = meta.get("shape") if isinstance(meta, Mapping) else None
            ndim_by_pattern[cache_key] = len(shape) if isinstance(shape, list) else None
        ndim = ndim_by_pattern[cache_key]
        if ndim == 2 or (ndim is None and "Linear" not in eff.targets):
            raise ValueError(
                f"{source}: MXFP4 W4A16 targets must select routed MoE experts only; "
                f"unignored non-routed Linear module {mod!r}"
            )

    matched_scheme = False
    for container, mods in sorted(expert_containers.items()):
        effs = [
            _effective_group_scheme(m, all_schemes, ignore, source, scheme_presets=scheme_presets) for m in sorted(mods)
        ]
        w4a16_flags = [e is not None and scheme_presets[id(e)] == ("MXFP4", "bf16") for e in effs]
        if any(w4a16_flags) and not all(w4a16_flags):
            raise ValueError(
                f"{source}: MXFP4 W4A16 must select every routed expert and projection uniformly within {container!r}"
            )
        if any(e is scheme for e in effs):
            matched_scheme = True
    if not matched_scheme:
        raise ValueError(
            f"{source}: MXFP4 W4A16 targets must select routed MoE experts, "
            "but routed expert probes are ignored or unmatched"
        )
    return True


def _validate_mxfp4_w4a16_targets(
    scheme: "QuantizationScheme",
    all_schemes: list["QuantizationScheme"],
    ignore: list[str],
    source: str,
    model_path: Optional[str] = None,
    *,
    scheme_presets: Optional[Mapping[int, Optional[tuple[str, Optional[str]]]]] = None,
) -> None:
    """Ensure a weight-only MXFP4 group quantizes routed experts uniformly and excludes non-routed dense Linears."""
    if scheme_presets is None:
        scheme_presets = {id(s): _preset_of(s) for s in all_schemes}

    for target in scheme.targets:
        if target != "Linear" and not target.startswith("re:") and ".experts." not in target:
            raise ValueError(
                f"{source}: MXFP4 W4A16 targets must select routed MoE experts only; "
                f"explicit non-routed target {target!r}"
            )

    if _validate_mxfp4_w4a16_against_checkpoint(
        scheme, all_schemes, ignore, source, model_path, scheme_presets=scheme_presets
    ):
        return

    def selected(probe: str) -> bool:
        eff = _effective_group_scheme(probe, all_schemes, ignore, source, scheme_presets=scheme_presets)
        return eff is not None and scheme_presets[id(eff)] == ("MXFP4", "bf16")

    all_patterns = [*(t for s in all_schemes for t in s.targets), *ignore]
    mentioned_nums = sorted({int(tok) for pat in all_patterns for tok in re.findall(r"\d+", pat) if int(tok) <= 2048})[
        :24
    ]
    moe_layers = tuple(sorted({1, 2, 3, 64, *(n for n in mentioned_nums if n >= 1), *(n + 1 for n in mentioned_nums)}))
    all_layers = (0, *moe_layers)
    expert_ids = tuple(
        sorted({0, 1, 2, *(n for n in mentioned_nums if n <= 256), *(n + 1 for n in mentioned_nums if n <= 256)})
    )

    prefixes = ("model.layers", "language_model.model.layers", "language_model.layers")
    non_routed_suffixes = (
        *(
            f"self_attn.{p}"
            for p in (
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "qkv_proj",
                "dense",
                "q_a_proj",
                "q_b_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
            )
        ),
        *(f"linear_attn.{p}" for p in ("in_proj_qkvz", "in_proj_ba", "in_proj_a", "in_proj_b", "out_proj")),
        *(
            f"mlp.{p}"
            for p in ("gate_proj", "up_proj", "down_proj", "gate_up_proj", "gate", "fc1", "fc2", "shared_expert_gate")
        ),
        *(f"mlp.shared_experts.{p}" for p in ("gate_proj", "up_proj", "down_proj", "gate_up_proj")),
        *(f"mlp.shared_expert.{p}" for p in ("gate_proj", "up_proj", "down_proj", "gate_up_proj")),
        "block_sparse_moe.gate",
    )
    non_routed_probes = (
        *(
            f"{prefix}.{layer}.{suffix}"
            for prefix in prefixes
            for layer in all_layers
            for suffix in non_routed_suffixes
        ),
        "lm_head",
        "model.lm_head",
        "language_model.lm_head",
        "embed_tokens",
        "model.embed_tokens",
        "language_model.embed_tokens",
    )
    for target in scheme.targets:
        if target.startswith("re:"):
            hit = next((p for p in non_routed_probes if _matches(p, [target]) and selected(p)), None)
            if hit is not None:
                raise ValueError(
                    f"{source}: MXFP4 W4A16 targets must select routed MoE experts only; "
                    f"target {target!r} selects non-routed module {hit!r}"
                )

    prefix_lm_heads = (
        ("model.layers", ("lm_head",)),
        ("language_model.model.layers", ("language_model.lm_head", "lm_head")),
        ("language_model.layers", ("language_model.lm_head", "lm_head")),
    )
    attn_projs = ("q_proj", "k_proj", "v_proj", "o_proj")
    mlp_projs = ("gate_proj", "up_proj", "down_proj")

    prefix_status: list[tuple[str, dict[str, bool]]] = []
    for prefix, lm_heads in prefix_lm_heads:
        status = {
            "self_attn": not any(
                selected(f"{prefix}.{layer}.self_attn.{proj}") for layer in all_layers for proj in attn_projs
            ),
            "shared_experts": (
                not any(
                    selected(f"{prefix}.{layer}.mlp.shared_experts.{proj}")
                    for layer in moe_layers
                    for proj in mlp_projs
                )
                or not any(
                    selected(f"{prefix}.{layer}.mlp.shared_expert.{proj}") for layer in moe_layers for proj in mlp_projs
                )
            ),
            "dense mlp": not any(selected(f"{prefix}.0.mlp.{proj}") for proj in mlp_projs),
            "lm_head": any(not selected(head) for head in lm_heads),
        }
        prefix_status.append((prefix, status))

    clean_prefixes = [prefix for prefix, status in prefix_status if all(status.values())]
    if not clean_prefixes:
        _, best_status = max(prefix_status, key=lambda item: sum(item[1].values()))
        unignored = [cat for cat, ok in best_status.items() if not ok]
        raise ValueError(
            f"{source}: MXFP4 W4A16 targets must select routed MoE experts only; "
            f"unignored non-routed Linear modules: {', '.join(unignored)}"
        )

    expert_layouts = (
        ("mlp.experts", ("gate_proj", "up_proj", "down_proj")),
        ("block_sparse_moe.experts", ("w1", "w2", "w3")),
    )
    scheme_matched_any_layer = False
    for prefix in clean_prefixes:
        for container, projs in expert_layouts:
            for layer in all_layers:
                probes = [f"{prefix}.{layer}.{container}.{eid}.{proj}" for eid in expert_ids for proj in projs]
                effs = [
                    _effective_group_scheme(p, all_schemes, ignore, source, scheme_presets=scheme_presets)
                    for p in probes
                ]
                w4a16_flags = [e is not None and scheme_presets[id(e)] == ("MXFP4", "bf16") for e in effs]
                if any(w4a16_flags) and not all(w4a16_flags):
                    raise ValueError(
                        f"{source}: MXFP4 W4A16 must select every routed expert and projection uniformly "
                        f"within {prefix}.{layer}.{container}"
                    )
                if any(e is scheme for e in effs):
                    scheme_matched_any_layer = True

    if not scheme_matched_any_layer:
        raise ValueError(
            f"{source}: MXFP4 W4A16 targets must select routed MoE experts, "
            "but routed expert probes are ignored or unmatched"
        )


def _check_required_activations(
    ct_config: Mapping[str, Any],
    source: str,
    model_path: Optional[str] = None,
) -> None:
    ignore = list(ct_config.get("ignore") or [])
    schemes = _group_schemes(ct_config)
    scheme_presets = {id(scheme): _preset_of(scheme) for scheme in schemes}
    seen_targets: dict[str, Optional[tuple[str, Optional[str]]]] = {}
    variants: set[Optional[tuple[str, Optional[str]]]] = set()
    for scheme in schemes:
        variant = scheme_presets[id(scheme)]
        variants.add(variant)
        for target in scheme.targets:
            if target in seen_targets and seen_targets[target] != variant:
                raise ValueError(f"{source}: target {target!r} is assigned to conflicting schemes across config_groups")
            seen_targets[target] = variant
    if ("MXFP4", "bf16") in variants and ("MXFP4", None) in variants:
        raise ValueError(
            f"{source}: mixing weight-only MXFP4 (W4A16) and dynamic-FP8 MXFP4 (W4A8) groups in one "
            "quantization_config is not supported"
        )
    for scheme in schemes:
        variant = scheme_presets[id(scheme)]
        if variant is None:
            continue
        preset, activation = variant
        required = _REQUIRED_MOE_ACTIVATIONS.get(preset)
        if required is not None and activation != required:
            raise ValueError(f"{source}: {preset} is supported only with moe_activation={required}")
        if (preset, activation) == ("MXFP4", "bf16"):
            _validate_mxfp4_w4a16_targets(
                scheme, schemes, ignore, source, model_path=model_path, scheme_presets=scheme_presets
            )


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
    r"re:.*block_sparse_moe\.gate$": "block_sparse_moe.gate",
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
    ignore = list(quantization_config.get("ignore") or [])
    w4a16_explicit = [t for t in w4a16_targets if t != "Linear"]
    mentioned = sorted(
        {
            int(tok)
            for pat in (*w4a16_targets, *other_targets, *ignore)
            for tok in re.findall(r"\d+", pat)
            if int(tok) <= 2048
        }
    )[:24]
    nums = sorted({0, 1, 2, 3, 64, *mentioned, *(m + 1 for m in mentioned if m < 2048)})
    family_probes = [
        [f"{prefix}.{layer}.{container}.{eid}.{proj}" for layer in nums for eid in (0, 1) for proj in projs]
        for prefix in ("model.layers", "language_model.model.layers", "language_model.layers")
        for container, projs in (
            ("mlp.experts", ("gate_proj", "up_proj", "down_proj")),
            ("block_sparse_moe.experts", ("w1", "w2", "w3")),
        )
    ]
    expert_probes = [probe for probes in family_probes for probe in probes]
    active_families = [
        probes
        for probes in family_probes
        if any(not _matches(probe, ignore) and _matches(probe, w4a16_explicit) for probe in probes)
    ]
    w4a16_covers_all_experts = MOE_TARGET in w4a16_targets or (
        bool(active_families)
        and all(
            _matches(probe, w4a16_explicit)
            for probes in active_families
            for probe in probes
            if not _matches(probe, ignore)
        )
    )
    for target in other_targets:
        if target == "Linear":
            if not w4a16_covers_all_experts:
                return True
        else:
            matched_probes = [probe for probe in expert_probes if _matches(probe, [target])]
            if matched_probes:
                if any(not _matches(probe, ignore) for probe in matched_probes):
                    return True
            elif ".experts." in target.replace(r"\.", ".").replace("[.]", "."):
                return True
    return False


def _is_nvfp4_args(args: Any) -> bool:
    if args is None:
        return False
    get = args.get if isinstance(args, Mapping) else lambda key: getattr(args, key, None)
    raw_strategy, kind = get("strategy"), get("type")
    strategy = getattr(raw_strategy, "value", raw_strategy)
    if isinstance(strategy, str):
        strategy = strategy.lower()
    kind_val = getattr(kind, "value", kind)
    if isinstance(kind_val, str):
        kind_val = kind_val.lower()
    raw_symmetric = get("symmetric")
    symmetric = True if raw_symmetric is None else bool(raw_symmetric)
    return (
        strategy == "tensor_group"
        and kind_val == "float"
        and get("num_bits") == 4
        and get("group_size") == 16
        and symmetric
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


def _load_config_file(config_file: str, model_path: Optional[str] = None) -> dict[str, Any]:
    """Read a ``quantization_config`` (compressed-tensors or dynamic blockwise FP8)."""
    import torch
    from compressed_tensors.compressors.format import infer_module_format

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
    _check_required_activations(config, config_file, model_path=model_path)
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
        return _load_config_file(config_file, model_path=model_path)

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
