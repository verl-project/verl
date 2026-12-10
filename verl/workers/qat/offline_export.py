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
"""Backend-agnostic direct FP32-to-quantized HuggingFace checkpoint exporter for offline evaluation.

During RL training with ``rollout.quantization``, ``verl`` streams FP32 master weights from the
trainer directly into :class:`~verl.workers.qat.compressed_tensors.CompressedTensorsWeightQuantizer`
(or its NVFP4 / SGLang MXFP8 counterparts) without narrowing through BF16 first.  Saving a separate
FP32 ``hf_model`` during training is redundant because training checkpoints already persist FP32
master weights (``model_world_size_*_rank_*.pt`` in FSDP/VeOmni; ``optimizer/dist_ckpt`` in Megatron).

This module reuses the exact same trainer-side quantizers and TileLang CUDA/NPU kernels offline to
produce a self-contained pre-quantized HuggingFace checkpoint (plus ``verl_serve_config.json`` with
rollout-aligned ``vllm`` / ``sglang`` launch settings) in a single streaming pass.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from collections.abc import Iterable, Iterator, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForTokenClassification,
    GenerationConfig,
)

from verl.model_merger.base_model_merger import (
    SafetensorsShardWriter,
    _set_hf_config_dtype,
    collect_dtype_preserved_names,
    resolve_export_dtype,
)
from verl.model_merger.output_validation import _safe_shard_path, validate_hf_model_output
from verl.utils.distributed.device import get_device_id, get_device_name, is_device_available
from verl.utils.tensor.model import copy_generation_config
from verl.utils.tokenizer import hf_processor, hf_tokenizer
from verl.workers.qat.compressed_tensors import (
    _PACKED_EXPERTS,
    CompressedTensorsWeightQuantizer,
    NVFP4PerTokenWeightQuantizer,
    SGLangMxfp4WeightQuantizer,
    SGLangMxfp8WeightQuantizer,
    _unpack_experts,
)
from verl.workers.qat.quant_config import (
    MOE_ACTIVATIONS,
    MOE_TARGET,
    SUPPORTED_SCHEMES,
    _check_required_activations,
    _group_schemes,
    _preset_of,
    build_compressed_tensors_config,
    has_non_w4a16_moe_groups,
    is_all_mxfp8_config,
    is_mxfp4_w4a16_config,
    is_nvfp4_per_token_config,
    qat_modes_for_config,
    translate_mxfp8_to_sglang_fp8_config,
)

__all__ = [
    "VLLM_WORKER_EXTENSION_FQN",
    "build_offline_serve_metadata",
    "export_quantized_hf_checkpoint",
    "inspect_hf_checkpoint_keys",
    "iter_hf_safetensors",
    "select_offline_weight_quantizer",
    "validate_offline_quant_export_config",
]

VLLM_WORKER_EXTENSION_FQN = "verl.workers.rollout.vllm.utils.vllm_utils.vLLMColocateWorkerExtension"

_QUANT_AUX_SUFFIXES = (
    ".weight_scale",
    ".weight_scale_inv",
    ".weight_global_scale",
    ".input_global_scale",
    ".weight_zero_point",
)

_DTYPE_TO_HF_STR: dict[torch.dtype, str] = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
}

_DEEPGEMM_AUTO_DISABLED_MODEL_TYPES = frozenset(
    {
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
    }
)

_TRANSPOSED_PACKED_MOE_MODEL_TYPES = frozenset(
    {
        "qwen3_vl_moe",
        "qwen3_vl_moe_text",
        "llama4",
        "llama4_text",
    }
)


def _resolve_validated_shard(root: Path, shard_name: Any, index_path: Path) -> Path:
    if not isinstance(shard_name, str) or "\\" in shard_name:
        raise ValueError(f"Unsafe shard path {shard_name!r} referenced by {index_path}")
    shard_path = _safe_shard_path(root, shard_name)
    if shard_path is None:
        raise ValueError(f"Unsafe shard path {shard_name!r} referenced by {index_path}")
    return shard_path


def inspect_hf_checkpoint_keys(hf_dir: str | Path) -> set[str]:
    """Return tensor keys declared in a HuggingFace checkpoint directory without loading safetensors payloads."""
    root = Path(hf_dir)
    if not root.is_dir():
        return set()

    st_index = root / "model.safetensors.index.json"
    st_single = root / "model.safetensors"
    bin_index = root / "pytorch_model.bin.index.json"
    bin_single = root / "pytorch_model.bin"

    if st_index.is_file():
        weight_map = json.loads(st_index.read_text(encoding="utf-8")).get("weight_map") or {}
        for shard_name in set(weight_map.values()):
            _resolve_validated_shard(root, shard_name, st_index)
        return {str(k) for k in weight_map}

    if st_single.is_file():
        with safe_open(str(st_single), framework="pt", device="cpu") as handle:
            return set(handle.keys())

    if bin_index.is_file():
        weight_map = json.loads(bin_index.read_text(encoding="utf-8")).get("weight_map") or {}
        for shard_name in set(weight_map.values()):
            _resolve_validated_shard(root, shard_name, bin_index)
        return {str(k) for k in weight_map}

    if bin_single.is_file():
        try:
            shard_sd = torch.load(bin_single, map_location="meta", weights_only=True)
        except Exception:
            shard_sd = torch.load(bin_single, map_location="cpu", weights_only=True)
        return {str(k) for k in shard_sd} if isinstance(shard_sd, Mapping) else set()

    return set()


def iter_hf_safetensors(hf_dir: str | Path) -> Iterator[tuple[str, torch.Tensor]]:
    """Stream ``(name, tensor)`` pairs lazily on CPU from a single or sharded HuggingFace checkpoint."""
    root = Path(hf_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"HuggingFace checkpoint directory does not exist: {root}")

    st_index = root / "model.safetensors.index.json"
    st_single = root / "model.safetensors"
    bin_index = root / "pytorch_model.bin.index.json"
    bin_single = root / "pytorch_model.bin"

    if st_index.is_file():
        weight_map = json.loads(st_index.read_text(encoding="utf-8")).get("weight_map") or {}
        shards_to_keys: dict[str, list[str]] = {}
        for key, shard_name in weight_map.items():
            _resolve_validated_shard(root, shard_name, st_index)
            shards_to_keys.setdefault(shard_name, []).append(key)
        for shard_name, keys in shards_to_keys.items():
            shard_path = _resolve_validated_shard(root, shard_name, st_index)
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing safetensors shard {shard_path} referenced by {st_index}")
            with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                for key in keys:
                    yield key, handle.get_tensor(key)
        return

    if st_single.is_file():
        with safe_open(str(st_single), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                yield key, handle.get_tensor(key)
        return

    if bin_index.is_file():
        weight_map = json.loads(bin_index.read_text(encoding="utf-8")).get("weight_map") or {}
        shards_to_keys = {}
        for key, shard_name in weight_map.items():
            _resolve_validated_shard(root, shard_name, bin_index)
            shards_to_keys.setdefault(shard_name, []).append(key)
        for shard_name, keys in shards_to_keys.items():
            shard_path = _resolve_validated_shard(root, shard_name, bin_index)
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing PyTorch shard {shard_path} referenced by {bin_index}")
            shard_sd = torch.load(shard_path, map_location="cpu", weights_only=True)
            for key in keys:
                yield key, shard_sd[key]
            del shard_sd
        return

    if bin_single.is_file():
        shard_sd = torch.load(bin_single, map_location="cpu", weights_only=True)
        for key, tensor in shard_sd.items():
            yield key, tensor
        return

    raise FileNotFoundError(
        f"No HuggingFace model weights found in {root} "
        "(expected model.safetensors[.index.json] or pytorch_model.bin[.index.json])."
    )


def _cfg_get(cfg: Any, attr: str) -> Any:
    if cfg is None:
        return None
    if isinstance(cfg, Mapping):
        return cfg.get(attr)
    return getattr(cfg, attr, None)


def _extract_model_types(hf_config: Any) -> set[str]:
    text_cfg = _cfg_get(hf_config, "text_config")
    return {
        str(mt)
        for mt in (_cfg_get(hf_config, "model_type"), _cfg_get(text_cfg, "model_type"))
        if isinstance(mt, str) and mt
    }


def _is_deep_gemm_auto_disabled_model(hf_config: Any) -> bool:
    return bool(_extract_model_types(hf_config) & _DEEPGEMM_AUTO_DISABLED_MODEL_TYPES)


def _uses_fp32_block_scales(quantization_config: Mapping[str, Any]) -> bool:
    for group in (quantization_config.get("config_groups") or {}).values():
        weights = group.get("weights") or {}
        if weights.get("strategy") == "block" and weights.get("scale_dtype") in {None, "torch.float32"}:
            return True
    block_size = quantization_config.get("weight_block_size")
    return block_size == [128, 128] and quantization_config.get("scale_fmt") not in {"ue8m0", "e8m0"}


def _uses_mx_e8m0_quantization(ct_config: Mapping[str, Any]) -> bool:
    if is_mxfp4_w4a16_config(ct_config):
        return True
    for scheme in _group_schemes(ct_config):
        variant = _preset_of(scheme)
        if variant is not None and variant[0] in ("MXFP8", "MXFP4"):
            return True
    return False


def _is_expert_target(target: str) -> bool:
    normalized = target.replace(r"\.", ".")
    return ".experts" in normalized or normalized.startswith("experts")


def _ignores_all_experts(ignore: Iterable[str]) -> bool:
    for pat in ignore:
        norm = pat.replace(r"\.", ".")
        if pat in (MOE_TARGET, r"re:.*mlp\.experts\..*", "mlp.experts") or norm in (
            "re:.*.experts..*",
            "re:.*mlp.experts..*",
        ):
            return True
    return False


def _ignores_dense_linear(ignore: Iterable[str]) -> bool:
    return any(pat == r"re:.*" or "self_attn" in pat for pat in ignore)


def _active_quant_layer_kinds(ct_config: Mapping[str, Any]) -> tuple[bool, bool]:
    """Return ``(has_linear_quant, has_moe_quant)`` for ``ct_config``."""
    ignore = list(ct_config.get("ignore") or ())
    experts_ignored = _ignores_all_experts(ignore)
    dense_ignored = _ignores_dense_linear(ignore)

    has_linear = False
    has_moe = False
    for group in (ct_config.get("config_groups") or {}).values():
        targets = list(group.get("targets") or ())
        if not dense_ignored and any(t == "Linear" or not _is_expert_target(t) for t in targets):
            has_linear = True
        if not experts_ignored and ("Linear" in targets or any(_is_expert_target(t) for t in targets)):
            has_moe = True
    return has_linear, has_moe


def _maybe_transpose_packed_expert(name: str, tensor: torch.Tensor, hf_config: Any) -> torch.Tensor:
    """Transpose ``[E, in, out]`` 3D packed MoE checkpoints (e.g. Qwen3-VL-MoE, Llama4) to ``[E, out, in]``."""
    if tensor.ndim != 3 or hf_config is None:
        return tensor
    match = _PACKED_EXPERTS.match(name)
    if match is None:
        return tensor

    text_cfg = _cfg_get(hf_config, "text_config") or hf_config
    hidden_size = _cfg_get(text_cfg, "hidden_size")
    moe_intermediate = _cfg_get(text_cfg, "moe_intermediate_size")
    if moe_intermediate is None:
        moe_intermediate = _cfg_get(text_cfg, "intermediate_size")
    if not (
        isinstance(hidden_size, int) and isinstance(moe_intermediate, int) and hidden_size > 0 and moe_intermediate > 0
    ):
        return tensor

    is_transposed_family = bool(_extract_model_types(hf_config) & _TRANSPOSED_PACKED_MOE_MODEL_TYPES)
    proj = match["proj"]
    if proj == "gate_up_proj":
        expected_transposed = (hidden_size, 2 * moe_intermediate)
        if tensor.shape[-2:] == expected_transposed and (hidden_size != 2 * moe_intermediate or is_transposed_family):
            return tensor.transpose(-1, -2).contiguous()
    elif proj == "down_proj":
        expected_transposed = (moe_intermediate, hidden_size)
        if tensor.shape[-2:] == expected_transposed and (hidden_size != moe_intermediate or is_transposed_family):
            return tensor.transpose(-1, -2).contiguous()
    return tensor


def _resolve_auto_model_classes_for_config(hf_config: Any) -> tuple[Any, ...]:
    architectures = _cfg_get(hf_config, "architectures") or ()
    arch = architectures[0] if architectures else ""
    auto_map = _cfg_get(hf_config, "auto_map") or {}
    if isinstance(auto_map, Mapping) and arch:
        for auto_class, target in auto_map.items():
            if auto_class is not None and target is not None and arch in target:
                if auto_class == "AutoModelForCausalLM":
                    return (AutoModelForCausalLM,)
                if auto_class == "AutoModelForTokenClassification":
                    return (AutoModelForTokenClassification,)
                if auto_class in ("AutoModelForVision2Seq", "AutoModelForImageTextToText"):
                    return (AutoModelForImageTextToText,)
    if "ForTokenClassification" in arch:
        return (AutoModelForTokenClassification,)
    if "ForCausalLM" in arch:
        return (AutoModelForCausalLM,)
    if "ForConditionalGeneration" in arch:
        return (AutoModelForImageTextToText,)
    return (AutoModelForCausalLM, AutoModelForImageTextToText, AutoModel)


def _build_hf_meta_model(hf_config: Any, *, trust_remote_code: bool = False) -> torch.nn.Module | None:
    if hf_config is None:
        return None
    meta_cfg = deepcopy(hf_config)
    if hasattr(meta_cfg, "quantization_config"):
        delattr(meta_cfg, "quantization_config")

    for auto_cls in _resolve_auto_model_classes_for_config(meta_cfg):
        try:
            with init_empty_weights():
                return auto_cls.from_config(
                    meta_cfg,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=trust_remote_code,
                )
        except Exception:
            continue
    return None


def _inspect_hf_meta_model(
    hf_config: Any,
    *,
    trust_remote_code: bool = False,
    meta_model: torch.nn.Module | None = None,
) -> tuple[set[str], list[str], list[str], list[str]]:
    """Inspect a weightless meta model to derive preserved names and non-``nn.Linear`` module paths.

    ``lm_head_modules`` are included in ``non_linear_2d`` because vLLM instantiates ``lm_head`` as
    ``ParallelLMHead`` (which does not match class-level ``"Linear"`` targets); explicit ``"lm_head"`` /
    ``re:.*lm_head$`` targets still match before ``non_linear_modules`` in ``_module_scheme``.
    """
    fallback_non_linear = [r"re:.*embed_tokens$", r"re:.*lm_head$"]
    if hf_config is None:
        return set(), fallback_non_linear, ["lm_head"], ["model.embed_tokens"]

    if meta_model is None:
        meta_model = _build_hf_meta_model(hf_config, trust_remote_code=trust_remote_code)
    if meta_model is None:
        return set(), fallback_non_linear, ["lm_head"], ["model.embed_tokens"]

    preserved = collect_dtype_preserved_names(
        meta_model,
        export_dtype=torch.bfloat16,
        canonical_hf_keys=True,
    )
    non_linear_2d: list[str] = []
    lm_head_modules: list[str] = []
    embed_modules: list[str] = []

    for module_name, module in meta_model.named_modules():
        if not module_name:
            continue
        if module_name == "lm_head" or module_name.endswith(".lm_head"):
            lm_head_modules.append(module_name)
            if module_name not in non_linear_2d:
                non_linear_2d.append(module_name)
        if module_name == "embed_tokens" or module_name.endswith(".embed_tokens"):
            embed_modules.append(module_name)
        weight_param = module._parameters.get("weight")
        if weight_param is not None and weight_param.ndim == 2 and not isinstance(module, torch.nn.Linear):
            if module_name not in non_linear_2d:
                non_linear_2d.append(module_name)

    for pat in fallback_non_linear:
        if pat not in non_linear_2d:
            non_linear_2d.append(pat)

    return (
        preserved,
        non_linear_2d,
        lm_head_modules or ["lm_head"],
        embed_modules or ["model.embed_tokens"],
    )


_META_UNPACKED_EXPERT_MOD = re.compile(r"^(?P<container>.*\.experts)\.(?P<eid>\d+)\.(?P<proj>[^.]+)$")
_SGLANG_FUSED_PROJECTION_GROUPS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("q_proj", "k_proj", "v_proj"), "qkv_proj"),
    (("gate_proj", "up_proj"), "gate_up_proj"),
    (("in_proj_a", "in_proj_b"), "in_proj_ba"),
    (("in_proj_qkv", "in_proj_z"), "in_proj_qkvz"),
    (("q_a_proj", "kv_a_proj_with_mqa"), "fused_qkv_a_proj_with_mqa"),
)


def _is_covered_by_sglang_ignored_layers(module_name: str, ignored_layers: Iterable[str]) -> bool:
    for ign in ignored_layers:
        if module_name == ign or module_name.endswith(f".{ign}") or module_name.startswith(f"{ign}."):
            return True
    return False


def _collect_sglang_mxfp8_unquantized_layers(
    meta_model: torch.nn.Module,
    quantizer: SGLangMxfp8WeightQuantizer,
    *,
    existing_ignored: Iterable[str],
) -> list[str]:
    """Enumerate unquantized Linear / MoE modules (and SGLang fused aliases) from ``meta_model``."""
    base_ct = quantizer.compressed_tensors
    ignored_so_far = list(existing_ignored)
    extra: list[str] = []

    def _add(mod_path: str) -> None:
        if not _is_covered_by_sglang_ignored_layers(mod_path, ignored_so_far) and mod_path not in extra:
            extra.append(mod_path)

    expert_container_flags: dict[str, list[bool]] = {}
    dense_linear_status: dict[tuple[str, str], tuple[str, bool]] = {}

    for module_name, module in meta_model.named_modules():
        if not module_name:
            continue
        m_unpacked = _META_UNPACKED_EXPERT_MOD.match(module_name)
        if m_unpacked is not None:
            weight_param = module._parameters.get("weight")
            if isinstance(module, torch.nn.Linear) or (weight_param is not None and weight_param.ndim == 2):
                is_q = base_ct._module_scheme(module_name) is not None
                expert_container_flags.setdefault(m_unpacked["container"], []).append(is_q)
            continue

        if module_name == "experts" or module_name.endswith(".experts"):
            packed_param = module._parameters.get("gate_up_proj")
            if packed_param is None:
                packed_param = module._parameters.get("down_proj")
            if packed_param is not None and packed_param.ndim == 3:
                num_experts = int(packed_param.shape[0])
                flags = [
                    base_ct._module_scheme(f"{module_name}.{eid}.{proj}") is not None
                    for eid in range(num_experts)
                    for proj in ("gate_proj", "up_proj", "down_proj")
                ]
                expert_container_flags.setdefault(module_name, []).extend(flags)
            continue

        weight_param = module._parameters.get("weight")
        if isinstance(module, torch.nn.Linear) and weight_param is not None and weight_param.ndim == 2:
            parent, _, leaf = module_name.rpartition(".")
            dense_linear_status[(parent, leaf)] = (module_name, base_ct._module_scheme(module_name) is not None)

    for container, flags in expert_container_flags.items():
        if not flags:
            continue
        if any(flags) and not all(flags):
            raise ValueError(
                f"SGLang native MXFP8 requires uniform quantization across all experts and projections within "
                f"{container!r}."
            )
        if not any(flags):
            _add(container)

    parents = list(dict.fromkeys(parent for parent, _ in dense_linear_status))
    for parent in parents:
        for members, fused_leaf in _SGLANG_FUSED_PROJECTION_GROUPS:
            present = [m for m in members if (parent, m) in dense_linear_status]
            if len(present) < 2:
                continue
            statuses = [dense_linear_status[(parent, m)][1] for m in present]
            if any(statuses) and not all(statuses):
                full_names = [dense_linear_status[(parent, m)][0] for m in present]
                fused_name = f"{parent}.{fused_leaf}" if parent else fused_leaf
                raise ValueError(
                    f"SGLang native MXFP8 fuses {full_names} into {fused_name!r} and cannot quantize only a subset."
                )
            if not any(statuses):
                fused_name = f"{parent}.{fused_leaf}" if parent else fused_leaf
                _add(fused_name)

    for full_name, is_quantized in dense_linear_status.values():
        if not is_quantized:
            _add(full_name)

    return extra


def select_offline_weight_quantizer(
    ct_config: Mapping[str, Any],
    *,
    target_engine: str = "vllm",
    non_linear_modules: Iterable[str] = (),
    meta_model: torch.nn.Module | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Select the offline weight quantizer and serialized HF ``quantization_config`` for ``target_engine``."""
    engine = target_engine.lower()
    if engine not in ("vllm", "sglang"):
        raise ValueError(f"Unsupported target_engine={target_engine!r}; choose from ('vllm', 'sglang').")
    if ct_config.get("quant_method") != "compressed-tensors":
        raise ValueError(f"Expected compressed-tensors quantization_config, got {ct_config.get('quant_method')!r}")

    per_token_nvfp4 = is_nvfp4_per_token_config(ct_config)
    if per_token_nvfp4 and engine != "vllm":
        raise ValueError("Per-token NVFP4 routed experts (moe=NVFP4) are supported only with target_engine='vllm'.")
    if is_mxfp4_w4a16_config(ct_config) and engine != "vllm":
        raise ValueError("Weight-only MXFP4 (W4A16) routed experts are supported only with target_engine='vllm'.")

    _check_required_activations(ct_config, "offline quantization_config")

    if engine == "sglang":
        modes = qat_modes_for_config(ct_config)
        if "mxfp4_mxfp8" in modes:
            raise ValueError("SGLang does not support MXFP8 dense linear layers with MXFP4 routed experts.")
        if is_all_mxfp8_config(ct_config):
            has_linear_target = any(
                "Linear" in (group.get("targets") or ()) for group in (ct_config.get("config_groups") or {}).values()
            )
            if not has_linear_target and meta_model is None:
                raise ValueError(
                    "Selective SGLang MXFP8 quantization without a 'Linear' class target requires a HuggingFace "
                    "meta_model to populate ignored_layers for unquantized modules."
                )
            quantizer = SGLangMxfp8WeightQuantizer(ct_config, non_linear_modules=non_linear_modules)
            hf_quant_cfg = translate_mxfp8_to_sglang_fp8_config(ct_config)
            if meta_model is not None:
                extra_ignored = _collect_sglang_mxfp8_unquantized_layers(
                    meta_model,
                    quantizer,
                    existing_ignored=hf_quant_cfg["ignored_layers"],
                )
                hf_quant_cfg["ignored_layers"] = [*hf_quant_cfg["ignored_layers"], *extra_ignored]
            return quantizer, hf_quant_cfg

        hf_quant_cfg = deepcopy(dict(ct_config))
        if any(mode is not None and "mxfp4" in mode for mode in modes):
            has_linear_quant, has_moe_quant = _active_quant_layer_kinds(ct_config)
            all_groups_mxfp4 = all(_preset_of(s) == ("MXFP4", None) for s in _group_schemes(ct_config))
            if has_linear_quant or not has_moe_quant or not all_groups_mxfp4:
                raise ValueError(
                    "SGLang supports MXFP4 only for MoE-only routed experts without quantized dense linear layers."
                )
            ignore_list = list(hf_quant_cfg.get("ignore") or [])
            if r"re:.*" not in ignore_list:
                ignore_list.append(r"re:.*")
            hf_quant_cfg["ignore"] = ignore_list
            return SGLangMxfp4WeightQuantizer(ct_config, non_linear_modules=non_linear_modules), hf_quant_cfg
        return CompressedTensorsWeightQuantizer(ct_config, non_linear_modules=non_linear_modules), hf_quant_cfg

    if per_token_nvfp4:
        return (
            NVFP4PerTokenWeightQuantizer(ct_config, non_linear_modules=non_linear_modules),
            deepcopy(dict(ct_config)),
        )
    return (
        CompressedTensorsWeightQuantizer(ct_config, non_linear_modules=non_linear_modules),
        deepcopy(dict(ct_config)),
    )


def build_offline_serve_metadata(
    *,
    quantization_config: Mapping[str, Any],
    effective_hf_quantization_config: Mapping[str, Any],
    target_engine: str,
    target_dir: str | Path,
    non_quant_dtype: torch.dtype,
    source_dtypes: Iterable[str],
    export_device: str,
    hf_config: Any = None,
) -> dict[str, Any]:
    """Build ``verl_serve_config.json`` describing rollout-aligned offline serving parameters."""
    engine = target_engine.lower()
    dtype_str = _DTYPE_TO_HF_STR.get(non_quant_dtype, str(non_quant_dtype).replace("torch.", ""))
    per_token_nvfp4 = is_nvfp4_per_token_config(quantization_config)
    out_path = str(target_dir)

    is_non_nvidia_export = getattr(torch.version, "hip", None) is not None or str(export_device).lower().startswith(
        "npu"
    )

    if engine == "vllm":
        if per_token_nvfp4:
            engine_kwargs: dict[str, Any] = {
                "moe_backend": "flashinfer_trtllm",
                "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
            }
            recommended_env: dict[str, str] = {}
            recommended_env_by_arch: dict[str, dict[str, str]] = {}
            notes = [
                "Per-token NVFP4 routed experts require vLLM with FlashInfer TRT-LLM MoE backend on Blackwell, "
                "data_parallel_size=1 (dp=1), and compilation_config['cudagraph_mode']='FULL_DECODE_ONLY'."
            ]
            cli_example = (
                f"vllm serve {out_path} --dtype {dtype_str} "
                f"--worker-extension-cls {VLLM_WORKER_EXTENSION_FQN} "
                "--moe-backend flashinfer_trtllm "
                '--compilation-config \'{"cudagraph_mode":"FULL_DECODE_ONLY"}\''
            )
        else:
            w4a16 = is_mxfp4_w4a16_config(quantization_config)
            has_other_moe = w4a16 and has_non_w4a16_moe_groups(quantization_config)
            auto_disable_deep_gemm = _is_deep_gemm_auto_disabled_model(hf_config)
            has_linear_quant, has_moe_quant = _active_quant_layer_kinds(quantization_config)

            engine_kwargs = {}
            if has_linear_quant and not auto_disable_deep_gemm and not is_non_nvidia_export:
                engine_kwargs["linear_backend"] = "deep_gemm"
            if has_moe_quant:
                if w4a16:
                    if not is_non_nvidia_export and not has_other_moe:
                        engine_kwargs["moe_backend"] = "marlin"
                    engine_kwargs["worker_extension_cls"] = VLLM_WORKER_EXTENSION_FQN
                elif not auto_disable_deep_gemm and not is_non_nvidia_export:
                    engine_kwargs["moe_backend"] = "deep_gemm"

            recommended_env = {}
            recommended_env_by_arch = {}
            notes = []
            if w4a16:
                notes.append(
                    f"Weight-only MXFP4 (W4A16) routed experts require vLLM with moe_backend='marlin' and "
                    f"worker_extension_cls={VLLM_WORKER_EXTENSION_FQN!r} so Blackwell dispatches W4A16 to Marlin "
                    "rather than W4A4 CUTLASS."
                )
            if auto_disable_deep_gemm:
                notes.append(
                    "DeepGEMM backends are omitted for Qwen3.5 models because vLLM auto-disables DeepGEMM on Blackwell."
                )
            if is_non_nvidia_export:
                notes.append(
                    "DeepGEMM backend defaults are omitted for ROCm/NPU exports because DeepGEMM applies only to "
                    "NVIDIA CUDA serving hardware."
                )
            elif "deep_gemm" in (engine_kwargs.get("linear_backend"), engine_kwargs.get("moe_backend")):
                notes.append(
                    "DeepGEMM backend defaults apply to NVIDIA CUDA serving hardware; omit deep_gemm flags on "
                    "non-CUDA serving platforms (e.g. ROCm)."
                )

            cli_parts = [
                f"vllm serve {out_path}",
                f"--dtype {dtype_str}",
                f"--worker-extension-cls {VLLM_WORKER_EXTENSION_FQN}",
            ]
            if "linear_backend" in engine_kwargs:
                cli_parts.append(f"--linear-backend {engine_kwargs['linear_backend']}")
            if "moe_backend" in engine_kwargs:
                cli_parts.append(f"--moe-backend {engine_kwargs['moe_backend']}")
            cli_example = " ".join(cli_parts)

            if _uses_fp32_block_scales(quantization_config) and not is_non_nvidia_export:
                recommended_env_by_arch["sm90"] = {"VLLM_USE_DEEP_GEMM_E8M0": "0"}
                notes.append(
                    "Set VLLM_USE_DEEP_GEMM_E8M0=0 on Hopper (SM90) GPUs so DeepGEMM preserves FP32 block scales "
                    "(leave unset on Blackwell)."
                )
                cli_example = f"{cli_example}  # prefix VLLM_USE_DEEP_GEMM_E8M0=0 on Hopper (SM90)"
        return {
            "schema_version": 1,
            "target_engine": "vllm",
            "source_dtypes": sorted(set(source_dtypes)),
            "non_quant_dtype": dtype_str,
            "export_device": export_device,
            "worker_extension_cls": VLLM_WORKER_EXTENSION_FQN,
            "engine_kwargs": engine_kwargs,
            "recommended_env": recommended_env,
            "recommended_env_by_arch": recommended_env_by_arch,
            "notes": notes,
            "cli_example": cli_example,
        }

    recommended_env = {}
    recommended_env_by_arch = {}
    notes = []
    ignored_layers = effective_hf_quantization_config.get("ignored_layers")
    env_prefix = ""
    if isinstance(ignored_layers, list) and ignored_layers:
        joined = ",".join(str(x) for x in ignored_layers)
        recommended_env["SGLANG_FP8_IGNORED_LAYERS"] = joined
        env_prefix = f"SGLANG_FP8_IGNORED_LAYERS={joined} "
    if is_non_nvidia_export:
        engine_kwargs = {}
        notes.append(
            "DeepGEMM runner backend defaults are omitted for ROCm/NPU exports because DeepGEMM applies only to "
            "NVIDIA CUDA serving hardware."
        )
        cli_example = f"{env_prefix}python -m sglang.launch_server --model-path {out_path} --dtype {dtype_str}"
    else:
        engine_kwargs = {
            "fp8_gemm_runner_backend": "deep_gemm",
            "moe_runner_backend": "deep_gemm",
        }
        notes.append("DeepGEMM runner backend defaults apply to NVIDIA CUDA serving hardware.")
        cli_example = (
            f"{env_prefix}python -m sglang.launch_server --model-path {out_path} --dtype {dtype_str} "
            "--fp8-gemm-runner-backend deep_gemm --moe-runner-backend deep_gemm"
        )
    return {
        "schema_version": 1,
        "target_engine": "sglang",
        "source_dtypes": sorted(set(source_dtypes)),
        "non_quant_dtype": dtype_str,
        "export_device": export_device,
        "worker_extension_cls": None,
        "engine_kwargs": engine_kwargs,
        "recommended_env": recommended_env,
        "recommended_env_by_arch": recommended_env_by_arch,
        "notes": notes,
        "cli_example": cli_example,
    }


def _resolve_export_device(device: torch.device | str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    dev_name = get_device_name()
    if dev_name in ("cuda", "npu") and is_device_available():
        return torch.device(f"{dev_name}:{get_device_id()}")
    return torch.device("cpu")


def _validate_export_device(ct_config: Mapping[str, Any], exec_device: torch.device) -> None:
    if is_nvfp4_per_token_config(ct_config):
        if exec_device.type != "cuda":
            raise RuntimeError(
                f"Offline NVFP4 export requires a CUDA GPU device for quantize_nvfp4, got device={str(exec_device)!r}."
            )
        major, minor = torch.cuda.get_device_capability(exec_device)
        if major < 9:
            raise RuntimeError(
                f"Offline NVFP4 export requires an SM90+ CUDA GPU for quantize_nvfp4, "
                f"got SM{major}{minor} on {exec_device}."
            )
        return

    if _uses_mx_e8m0_quantization(ct_config):
        if exec_device.type not in ("cuda", "npu"):
            raise RuntimeError(
                "Offline MXFP8/MXFP4 export requires an SM90+ CUDA GPU or Ascend NPU for rollout-aligned "
                f"TileLang E8M0 scale rounding, got device={str(exec_device)!r}."
            )
        if exec_device.type == "cuda":
            major, minor = torch.cuda.get_device_capability(exec_device)
            if major < 9:
                raise RuntimeError(
                    "Offline MXFP8/MXFP4 export requires an SM90+ CUDA GPU for rollout-aligned "
                    f"TileLang E8M0 scale rounding, got SM{major}{minor} on {exec_device}."
                )
        elif exec_device.type == "npu":
            from verl.workers.config.model import resolve_fused_kernel_backend

            if resolve_fused_kernel_backend("auto") != "tilelang":
                raise RuntimeError("Offline MXFP8/MXFP4 export on NPU requires TileLang kernel support.")


def validate_offline_quant_export_config(
    *,
    hf_config_path: str | Path,
    target_dir: str | Path,
    linear: str | None = None,
    moe: str | None = None,
    moe_activation: str | None = None,
    ignore: Iterable[str] = (),
    config_file: str | None = None,
    target_engine: str = "vllm",
    trust_remote_code: bool = False,
    device: torch.device | str | None = None,
    check_device: bool = True,
) -> tuple[dict[str, Any], Any, dict[str, Any], Any, set[str], torch.device]:
    """Validate offline quantization options, target engine, tied embeddings, and execution device up front."""
    src_cfg_dir = Path(hf_config_path)
    out_dir = Path(target_dir)
    if src_cfg_dir.resolve() == out_dir.resolve():
        raise ValueError(
            f"target_dir ({out_dir}) must differ from source directory ({src_cfg_dir}) to avoid in-place overwrite."
        )

    ct_config = build_compressed_tensors_config(
        linear=linear,
        moe=moe,
        ignore=list(ignore or ()),
        config_file=config_file,
        model_path=str(src_cfg_dir),
        moe_activation=moe_activation,
    )
    hf_config = AutoConfig.from_pretrained(str(src_cfg_dir), trust_remote_code=trust_remote_code)
    meta_model = _build_hf_meta_model(hf_config, trust_remote_code=trust_remote_code)
    meta_preserved, non_linear_2d, lm_head_modules, embed_modules = _inspect_hf_meta_model(
        hf_config,
        trust_remote_code=trust_remote_code,
        meta_model=meta_model,
    )
    has_linear_target = any(
        "Linear" in (group.get("targets") or ()) for group in (ct_config.get("config_groups") or {}).values()
    )
    effective_non_linear = non_linear_2d if has_linear_target else []

    quantizer, hf_quant_cfg = select_offline_weight_quantizer(
        ct_config,
        target_engine=target_engine,
        non_linear_modules=effective_non_linear,
        meta_model=meta_model,
    )

    tied_embeddings = bool(
        _cfg_get(hf_config, "tie_word_embeddings")
        or _cfg_get(_cfg_get(hf_config, "text_config"), "tie_word_embeddings")
    )
    if tied_embeddings:
        base_ct = getattr(quantizer, "compressed_tensors", quantizer)
        lm_head_quantized = any(base_ct._module_scheme(mod) is not None for mod in lm_head_modules)
        embed_quantized = all(base_ct._module_scheme(mod) is not None for mod in embed_modules)
        if lm_head_quantized and not embed_quantized:
            raise ValueError(
                "Cannot quantize lm_head while keeping embed_tokens unquantized when tie_word_embeddings=True; "
                "add 're:.*lm_head$' (or 'lm_head') to quantization_config['ignore']."
            )

    exec_device = _resolve_export_device(device)
    if check_device:
        _validate_export_device(ct_config, exec_device)

    return ct_config, quantizer, hf_quant_cfg, hf_config, meta_preserved, exec_device


def _save_offline_config_and_assets(
    *,
    hf_config: Any,
    hf_config_path: Path,
    target_dir: Path,
    hf_quantization_config: Mapping[str, Any],
    non_quant_dtype: torch.dtype,
    trust_remote_code: bool,
) -> None:
    cfg = _set_hf_config_dtype(hf_config, non_quant_dtype)
    if getattr(cfg, "auto_map", None):
        cfg.auto_map = {k: v for k, v in cfg.auto_map.items() if k is not None and v is not None}
    cfg.save_pretrained(str(target_dir))

    cfg_json_path = target_dir / "config.json"
    raw_cfg = json.loads(cfg_json_path.read_text(encoding="utf-8"))
    raw_cfg.pop("torch_dtype", None)
    for sub_key in getattr(cfg, "sub_configs", None) or ("text_config", "vision_config"):
        if isinstance(raw_cfg.get(sub_key), dict):
            raw_cfg[sub_key].pop("torch_dtype", None)
    raw_cfg["quantization_config"] = dict(hf_quantization_config)
    cfg_json_path.write_text(json.dumps(raw_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    gen_cfg_src = hf_config_path / "generation_config.json"
    if gen_cfg_src.is_file():
        try:
            gen_cfg = GenerationConfig.from_pretrained(str(hf_config_path))
            gen_cfg.save_pretrained(str(target_dir))
        except ValueError:
            copy_generation_config(str(hf_config_path), str(target_dir))
    else:
        (target_dir / "generation_config.json").unlink(missing_ok=True)

    if trust_remote_code and hf_config_path.resolve() != target_dir.resolve():
        for entry in hf_config_path.iterdir():
            if entry.is_file() and entry.suffix == ".py":
                shutil.copy2(entry, target_dir / entry.name)

    processor = hf_processor(str(hf_config_path), trust_remote_code=trust_remote_code)
    tokenizer = hf_tokenizer(str(hf_config_path), trust_remote_code=trust_remote_code)
    if processor is not None:
        processor.save_pretrained(str(target_dir))
    if tokenizer is not None:
        tokenizer.save_pretrained(str(target_dir))


def export_quantized_hf_checkpoint(
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    hf_config_path: str | Path,
    target_dir: str | Path,
    linear: str | None = None,
    moe: str | None = None,
    moe_activation: str | None = None,
    ignore: Iterable[str] = (),
    config_file: str | None = None,
    non_quant_dtype: torch.dtype = torch.bfloat16,
    target_engine: str = "vllm",
    trust_remote_code: bool = False,
    preserved_names: Iterable[str] = (),
    device: torch.device | str | None = None,
    max_shard_bytes: int = 5 * 1024**3,
) -> dict[str, Any]:
    """Stream high-precision (FP32) HF weights directly into a pre-quantized HuggingFace checkpoint.

    Returns the generated ``verl_serve_config.json`` dictionary.
    """
    src_cfg_dir = Path(hf_config_path)
    out_dir = Path(target_dir)

    ct_config, quantizer, hf_quant_cfg, hf_config, meta_preserved, exec_device = validate_offline_quant_export_config(
        hf_config_path=src_cfg_dir,
        target_dir=out_dir,
        linear=linear,
        moe=moe,
        moe_activation=moe_activation,
        ignore=ignore,
        config_file=config_file,
        target_engine=target_engine,
        trust_remote_code=trust_remote_code,
        device=device,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    keep_names = set(meta_preserved) | set(preserved_names or ())
    base_ct_quantizer = getattr(quantizer, "compressed_tensors", quantizer)
    seen_source_dtypes: set[str] = set()

    def _device_stream() -> Iterator[tuple[str, torch.Tensor]]:
        for name, tensor in weights:
            seen_source_dtypes.add(str(tensor.dtype).replace("torch.", ""))
            staged = tensor.detach()
            packed = _PACKED_EXPERTS.match(name) if staged.ndim == 3 else None
            expert_targeted = (
                packed is not None and base_ct_quantizer._packed_expert_scheme(name, staged.shape[0]) is not None
            )
            if expert_targeted:
                staged = _maybe_transpose_packed_expert(name, staged, hf_config)
                if exec_device.type == "cpu":
                    for unpacked_name, unpacked_weight in _unpack_experts(name, staged):
                        if unpacked_weight.device != exec_device:
                            unpacked_weight = unpacked_weight.to(device=exec_device)
                        yield unpacked_name, unpacked_weight.contiguous()
                    continue
            if staged.device != exec_device:
                staged = staged.to(device=exec_device)
            yield name, staged

    exported = 0
    with SafetensorsShardWriter(str(out_dir), max_shard_bytes=max_shard_bytes) as writer:
        for out_name, out_tensor in quantizer(_device_stream()):
            cpu_tensor = out_tensor.detach()
            if (
                cpu_tensor.is_floating_point()
                and cpu_tensor.dtype in (torch.float32, torch.float16, torch.bfloat16)
                and not out_name.endswith(_QUANT_AUX_SUFFIXES)
                and out_name not in keep_names
                and cpu_tensor.dtype != non_quant_dtype
            ):
                cpu_tensor = cpu_tensor.to(dtype=non_quant_dtype)
            if cpu_tensor.device.type != "cpu":
                cpu_tensor = cpu_tensor.to(device="cpu")
            writer.add(out_name, cpu_tensor)
            exported += 1
        writer.close()
    if exported == 0:
        raise ValueError("No tensors were yielded to export_quantized_hf_checkpoint().")

    _save_offline_config_and_assets(
        hf_config=hf_config,
        hf_config_path=src_cfg_dir,
        target_dir=out_dir,
        hf_quantization_config=hf_quant_cfg,
        non_quant_dtype=non_quant_dtype,
        trust_remote_code=trust_remote_code,
    )

    serve_meta = build_offline_serve_metadata(
        quantization_config=ct_config,
        effective_hf_quantization_config=hf_quant_cfg,
        target_engine=target_engine,
        target_dir=out_dir,
        non_quant_dtype=non_quant_dtype,
        source_dtypes=seen_source_dtypes,
        export_device=str(exec_device),
        hf_config=hf_config,
    )
    (out_dir / "verl_serve_config.json").write_text(
        json.dumps(serve_meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    validate_hf_model_output(str(out_dir))
    return serve_meta


def parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for standalone ``python -m verl.workers.qat.offline_export``."""
    parser = argparse.ArgumentParser(
        description="Directly quantize an FP32/high-precision HuggingFace checkpoint using verl rollout quantizers."
    )
    parser.add_argument("--model-path", type=str, required=True, help="Source HuggingFace checkpoint directory.")
    parser.add_argument("--target-dir", type=str, required=True, help="Output pre-quantized HuggingFace directory.")
    parser.add_argument(
        "--quant-linear",
        type=str,
        default=None,
        help=f"Preset for dense linear layers ({sorted(SUPPORTED_SCHEMES)}).",
    )
    parser.add_argument(
        "--quant-moe",
        type=str,
        default=None,
        help=f"Preset for routed MoE experts ({sorted(SUPPORTED_SCHEMES)}).",
    )
    parser.add_argument(
        "--quant-moe-activation",
        type=str,
        default=None,
        choices=sorted(MOE_ACTIVATIONS),
        help="Optional routed-expert activation override.",
    )
    parser.add_argument(
        "--quant-ignore",
        type=str,
        nargs="*",
        action="extend",
        default=[],
        help="Extra module names or 're:<pattern>' entries kept in non-quantized dtype.",
    )
    parser.add_argument(
        "--quant-config-file",
        type=str,
        default=None,
        help="Path to a compressed-tensors quantization_config JSON (exclusive with --quant-linear/--quant-moe).",
    )
    parser.add_argument(
        "--target-engine",
        type=str,
        default="vllm",
        choices=["vllm", "sglang"],
        help="Target inference engine wire format (default: vllm).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        help="Floating-point precision for unquantized pass-through layers (default: bf16).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for quantization kernels (defaults to cuda/npu if available, else cpu).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom HuggingFace remote code when loading config/tokenizer.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for ``python -m verl.workers.qat.offline_export``."""
    args = parse_cli_args(argv)
    non_quant_dtype = resolve_export_dtype(args.dtype)
    if Path(args.model_path).resolve() == Path(args.target_dir).resolve():
        raise ValueError(f"--target-dir ({args.target_dir!r}) must differ from --model-path ({args.model_path!r}).")
    serve_meta = export_quantized_hf_checkpoint(
        iter_hf_safetensors(args.model_path),
        hf_config_path=args.model_path,
        target_dir=args.target_dir,
        linear=args.quant_linear,
        moe=args.quant_moe,
        moe_activation=args.quant_moe_activation,
        ignore=args.quant_ignore,
        config_file=args.quant_config_file,
        non_quant_dtype=non_quant_dtype,
        target_engine=args.target_engine,
        trust_remote_code=args.trust_remote_code,
        device=args.device,
    )
    print(f"Exported quantized HF checkpoint to {os.path.abspath(args.target_dir)}")
    print(f"Recommended launch command:\n  {serve_meta['cli_example']}")


if __name__ == "__main__":
    main()
