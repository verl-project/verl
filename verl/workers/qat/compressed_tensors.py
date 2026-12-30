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
"""Low-precision rollout expressed as a compressed-tensors ``quantization_config``.

The rollout config either selects a compressed-tensors preset scheme per layer kind::

    quantization:
      linear: FP8_BLOCK  # dense linear layers (attention, dense MLP, shared experts)
      moe: FP8_BLOCK     # routed experts
      ignore: []         # extra "re:" patterns kept in high precision

or provides a complete ``quantization_config`` JSON via ``quantization.config_file``.

``RolloutQuantizationConfig.build_quantization_config`` (via
``build_compressed_tensors_config``) turns that into the HF ``quantization_config``
the inference engine is started with (``load_format=dummy``), and
``CompressedTensorsWeightQuantizer`` quantizes the trainer's exported HF weights
with exactly the same targets and ignore list, using the compressed-tensors
compressors, so every refit ships tensors in the layout the engine loads.
"""

import json
import re
from collections.abc import Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Optional

import torch

# compressed-tensors ships with the inference engines rather than verl, so it is
# imported lazily to keep this module importable without them.
if TYPE_CHECKING:
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

from verl.workers.qat.quant_config import (
    _NON_LINEAR_2D_MODULES,
    DEFAULT_IGNORE,
    MOE_ACTIVATIONS,
    MOE_TARGET,
    SUPPORTED_SCHEMES,
    _check_required_activations,
    _group_schemes,
    _matches,
    _preset_of,
    _scheme_for_preset,
    build_compressed_tensors_config,
    is_all_mxfp8_config,
    is_mxfp4_w4a16_config,
    is_mxfp4_w4a16_scheme,
    is_nvfp4_per_token_config,
    is_nvfp4_per_token_scheme,
    nvfp4_per_token_module_matcher,
    qat_modes_for_config,
)

__all__ = [
    "MOE_TARGET",
    "MOE_ACTIVATIONS",
    "SUPPORTED_SCHEMES",
    "CompressedTensorsWeightQuantizer",
    "Fp8ConfigWeightQuantizer",
    "NVFP4PerTokenWeightQuantizer",
    "SGLangMxfp4WeightQuantizer",
    "SGLangMxfp8WeightQuantizer",
    "is_mxfp4_w4a16_config",
    "is_mxfp4_w4a16_scheme",
    "is_nvfp4_per_token_config",
    "is_nvfp4_per_token_scheme",
    "nvfp4_per_token_module_matcher",
    "dispatch_rollout_weight_quantizer",
    "build_compressed_tensors_config",
    "is_all_mxfp8_config",
    "qat_modes_for_config",
]

_MXFP4_VARIANTS = frozenset({("MXFP4", None), ("MXFP4", "bf16")})
_UNSET = object()

_HIGH_PRECISION_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Trainers export these checkpoints under their own names, in their mixed FP8/FP4 layout.
_DEEPSEEK_V4_MODEL_TYPES = frozenset({"deepseek_v4", "deepseek_v41"})
_DEEPSEEK_V4_FP8_DENSE_SUFFIXES: tuple[str, ...] = (
    ".attn.wq_a.weight",
    ".attn.wq_b.weight",
    ".attn.wkv.weight",
    ".attn.wo_a.weight",
    ".attn.wo_b.weight",
    ".attn.indexer.wq_b.weight",
    ".engram.wkv.weight",
    ".ffn.shared_experts.w1.weight",
    ".ffn.shared_experts.w2.weight",
    ".ffn.shared_experts.w3.weight",
    ".main_proj.weight",
    # DeepSeek-V4 non-MLA / MLA linear projection release names
    ".attn.wkv_a.weight",
    ".attn.wkv_b.weight",
    ".attn.wo.weight",
    ".ffn.w1.weight",
    ".ffn.w2.weight",
    ".ffn.w3.weight",
)
# DeepSeek-V4 / V4.1 vision tower / aligner prefixes stay unquantized BF16
# (matches VeOmni ``hf_layout.VISION_PREFIXES`` plus ``model.``/``visual.`` forms).
_DEEPSEEK_V4_VISION_PREFIXES: tuple[str, ...] = (
    "vision.",
    "model.vision.",
    "visual.",
    "model.visual.",
    "aligner.",
    "model.aligner.",
    "image_",
    "model.image_",
)


def _recipe_for_ct_scheme(scheme: "QuantizationScheme", *, scale_key: str = "weight_scale"):
    """Convert a compressed-tensors ``QuantizationScheme`` to a Stage-1 :class:`BlockQuantRecipe`."""
    from verl.workers.qat.sharded_quant import BlockQuantRecipe

    preset = _preset_of(scheme)
    if preset == ("MXFP8", None):
        return BlockQuantRecipe(
            block_rows=1,
            block_cols=int(scheme.weights.group_size),
            pack_factor=1,
            weight_dtype=torch.float8_e4m3fn,
            scale_dtype=torch.uint8,
            scale_fmt="e8m0",
            weight_key="weight",
            scale_key=scale_key,
            is_fp4=False,
        )
    if preset in _MXFP4_VARIANTS:
        return BlockQuantRecipe(
            block_rows=1,
            block_cols=int(scheme.weights.group_size),
            pack_factor=2,
            weight_dtype=torch.uint8,
            scale_dtype=torch.uint8,
            scale_fmt="e8m0",
            weight_key="weight_packed",
            scale_key=scale_key,
            is_fp4=True,
        )
    if preset == ("FP8_BLOCK", None):
        rows, cols = scheme.weights.block_structure
        return BlockQuantRecipe(
            block_rows=int(rows),
            block_cols=int(cols),
            pack_factor=1,
            weight_dtype=torch.float8_e4m3fn,
            scale_dtype=torch.float32,
            scale_fmt=None,
            weight_key="weight",
            scale_key=scale_key,
            is_fp4=False,
        )
    # Generic 2D FP8 block scheme (e.g. 32x32 or custom block_structure)
    from compressed_tensors.quantization import QuantizationStrategy, QuantizationType

    args = scheme.weights
    if (
        args is not None
        and args.strategy == QuantizationStrategy.BLOCK
        and args.type == QuantizationType.FLOAT
        and args.num_bits == 8
        and args.symmetric
        and args.block_structure
    ):
        rows, cols = args.block_structure
        is_e8m0 = str(getattr(args, "scale_dtype", "")).endswith("e8m0fnu")
        return BlockQuantRecipe(
            block_rows=int(rows),
            block_cols=int(cols),
            pack_factor=1,
            weight_dtype=torch.float8_e4m3fn,
            scale_dtype=torch.uint8 if is_e8m0 else torch.float32,
            scale_fmt="e8m0" if is_e8m0 else None,
            weight_key="weight",
            scale_key=scale_key,
            is_fp4=False,
        )
    return None


def _weight_min_max(weight: torch.Tensor, args: "QuantizationArgs") -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tile min/max of a 2D weight, shaped like the scale the strategy expects."""
    from compressed_tensors.quantization import QuantizationStrategy
    from compressed_tensors.quantization.utils import maybe_pad_tensor_for_block_quant

    if args.strategy == QuantizationStrategy.BLOCK:
        rows, cols = args.block_structure
        padded = maybe_pad_tensor_for_block_quant(weight, (rows, cols))
        tiles = padded.unflatten(1, (-1, cols)).unflatten(0, (-1, rows))
        return tiles.amin(dim=(1, 3)), tiles.amax(dim=(1, 3))
    if args.strategy in (QuantizationStrategy.GROUP, QuantizationStrategy.TENSOR_GROUP):
        groups = weight.unflatten(-1, (-1, args.group_size))
        return groups.amin(dim=-1), groups.amax(dim=-1)
    if args.strategy == QuantizationStrategy.CHANNEL:
        return weight.amin(dim=-1, keepdim=True), weight.amax(dim=-1, keepdim=True)
    if args.strategy == QuantizationStrategy.TENSOR:
        return weight.amin(), weight.amax()
    raise NotImplementedError(f"Trainer-side quantization not implemented for strategy {args.strategy}")


def _compress_weight_with_compressed_tensors(
    weight: torch.Tensor,
    scheme: "QuantizationScheme",
    *,
    global_scale: Optional[torch.Tensor] = None,
) -> dict[str, torch.Tensor]:
    """Quantize one module's weight into its compressed-tensors state dict."""
    from compressed_tensors.compressors import BaseCompressor
    from compressed_tensors.compressors.format import infer_module_format
    from compressed_tensors.quantization import QuantizationStrategy
    from compressed_tensors.quantization.utils import calculate_qparams, generate_gparam

    args = scheme.weights
    min_vals, max_vals = (t.float() for t in _weight_min_max(weight, args))
    state_dict = {"weight": weight}
    if args.strategy == QuantizationStrategy.TENSOR_GROUP:
        if global_scale is None:
            global_scale = generate_gparam(min_vals.amin(), max_vals.amax())
        state_dict["weight_global_scale"] = global_scale
    scale, zero_point = calculate_qparams(min_vals, max_vals, args, global_scale=global_scale)
    state_dict["weight_scale"] = scale
    if not args.symmetric:
        state_dict["weight_zero_point"] = zero_point
    compressor = BaseCompressor.get_value_from_registry(infer_module_format(torch.nn.Linear, scheme).value)
    return compressor.compress(state_dict, scheme)


def _compress_weight(
    weight: torch.Tensor,
    scheme: "QuantizationScheme",
    *,
    global_scale: Optional[torch.Tensor] = None,
    preset: Any = _UNSET,
) -> dict[str, torch.Tensor]:
    """Quantize one module's weight into its compressed-tensors wire format.

    FP8_BLOCK, MXFP8, and MXFP4 CUDA/NPU weights use the shared TileLang
    export/QAT kernels. NVFP4, unsupported schemes, and CPU tensors retain the
    compressed-tensors implementation.
    """
    if preset is _UNSET:
        preset = _preset_of(scheme)
    is_supported_device = weight.device.type in ("cuda", "npu")
    if is_supported_device and preset == ("FP8_BLOCK", None):
        from verl.workers.qat.kernel.fp8 import fp8_quant

        rows, cols = scheme.weights.block_structure
        quantized, scale = fp8_quant(weight, (rows, cols))
        return {"weight_scale": scale, "weight": quantized}

    if is_supported_device and preset == ("MXFP8", None):
        from verl.workers.qat.kernel.fp8 import fp8_quant
        from verl.workers.qat.sharded_quant import resolve_fp8_scale_divisor

        quantized, scale = fp8_quant(
            weight,
            (1, scheme.weights.group_size),
            scale_dtype=torch.float8_e8m0fnu,
            scale_fmt="e8m0",
            scale_divisor=resolve_fp8_scale_divisor(weight.dtype, "e8m0"),
        )
        return {"weight_scale": scale.view(torch.uint8), "weight": quantized}

    if is_supported_device and preset in _MXFP4_VARIANTS:
        from verl.workers.qat.kernel.fp4 import fp4_quant
        from verl.workers.qat.sharded_quant import resolve_fp4_scale_divisor

        quantized, scale = fp4_quant(weight, scale_divisor=resolve_fp4_scale_divisor(weight.dtype))
        return {
            "weight_packed": quantized.view(torch.uint8),
            "weight_scale": scale.view(torch.uint8),
        }

    return _compress_weight_with_compressed_tensors(weight, scheme, global_scale=global_scale)


# HF checkpoints that pack all routed experts into one 3D tensor (e.g. Qwen3.5 MoE).
_PACKED_EXPERTS = re.compile(r"(?P<prefix>.*\.experts)\.(?P<proj>gate_up_proj|down_proj)(?:\.weight)?$")


def _unpack_experts(name: str, tensor: torch.Tensor) -> Iterator[tuple[str, torch.Tensor]]:
    """``experts.gate_up_proj`` [E, 2I, H] / ``experts.down_proj`` [E, H, I] -> per-expert 2D ``*.weight``.

    The engines load per-expert names with their scales, while their packed
    3D loaders only map the weight itself.
    """
    match = _PACKED_EXPERTS.match(name)
    prefix, proj = match["prefix"], match["proj"]
    for expert_id, weight in enumerate(tensor):
        if proj == "gate_up_proj":
            gate, up = weight.chunk(2, dim=0)
            yield f"{prefix}.{expert_id}.gate_proj.weight", gate
            yield f"{prefix}.{expert_id}.up_proj.weight", up
        else:
            yield f"{prefix}.{expert_id}.down_proj.weight", weight


def _unpack_compressed_experts(
    name: str,
    compressed: Mapping[str, torch.Tensor],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Split grouped quantization outputs into vLLM's per-expert parameter names."""
    match = _PACKED_EXPERTS.match(name)
    prefix, proj = match["prefix"], match["proj"]
    for expert_id in range(next(iter(compressed.values())).shape[0]):
        if proj == "gate_up_proj":
            for projection_id, projection in enumerate(("gate_proj", "up_proj")):
                for key, value in compressed.items():
                    part = value[expert_id].chunk(2, dim=0)[projection_id]
                    yield f"{prefix}.{expert_id}.{projection}.{key}", part
        else:
            for key, value in compressed.items():
                yield f"{prefix}.{expert_id}.down_proj.{key}", value[expert_id]


class CompressedTensorsWeightQuantizer:
    """Quantize exported HF weights to match a compressed-tensors rollout config.

    A weight is quantized iff it is a 2D ``*.weight`` whose module is not
    ignored and is targeted by a config group, resolved like compressed-tensors
    does: a name / "re:" target wins over the ``Linear`` class target. Supported
    packed 3D experts are quantized together before being split into per-expert
    outputs. Everything else passes through unchanged.
    """

    _has_mxfp4_w4a16: bool = False
    _scheme_presets: Mapping[int, Optional[tuple[str, Optional[str]]]] = {}

    def __init__(self, ct_config: Mapping[str, Any], *, non_linear_modules: Iterable[str] = ()):
        self.ignore = list(ct_config.get("ignore") or [])
        self.non_linear_modules = list(non_linear_modules or ())
        self.schemes = _group_schemes(ct_config)
        self._scheme_presets = {id(s): _preset_of(s) for s in self.schemes}
        self.linear_scheme = next((s for s in self.schemes if "Linear" in s.targets), None)
        self._has_mxfp4_w4a16 = any(preset == ("MXFP4", "bf16") for preset in self._scheme_presets.values())

    def _scheme_preset(self, scheme: "QuantizationScheme") -> Optional[tuple[str, Optional[str]]]:
        if id(scheme) in self._scheme_presets:
            return self._scheme_presets[id(scheme)]
        return _preset_of(scheme)

    def _compress_packed_experts(
        self,
        name: str,
        tensor: torch.Tensor,
        scheme: "QuantizationScheme",
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Quantize a fused expert tensor once, then emit per-expert parameters."""
        preset = self._scheme_preset(scheme)
        if preset not in {("FP8_BLOCK", None), ("MXFP8", None), *_MXFP4_VARIANTS}:
            raise NotImplementedError(f"Packed expert export does not support scheme {preset}")
        if tensor.device.type not in ("cuda", "npu") or tensor.dtype not in _HIGH_PRECISION_DTYPES:
            raise ValueError("Packed expert export requires a high-precision CUDA or NPU tensor")

        match = _PACKED_EXPERTS.match(name)
        assert match is not None
        if preset == ("FP8_BLOCK", None) and match["proj"] == "gate_up_proj":
            rows = tensor.shape[-2]
            block_rows = scheme.weights.block_structure[0]
            if rows % 2 or (rows // 2) % block_rows:
                raise ValueError(f"gate/up rows ({rows // 2}) must be divisible by FP8 block rows ({block_rows})")

        for output_name, value in _unpack_compressed_experts(name, _compress_weight(tensor, scheme, preset=preset)):
            prefix, key = output_name.rsplit(".", 1)
            yield f"{prefix}.{self._compressed_key(key)}", value

    def _compressed_key(self, key: str) -> str:
        """Map an internal compressed-tensors key to the rollout wire format."""
        return key

    def _module_scheme(self, module: str) -> Optional["QuantizationScheme"]:
        if _matches(module, self.ignore):
            return None
        matched = [
            scheme for scheme in self.schemes if any(t != "Linear" and _matches(module, [t]) for t in scheme.targets)
        ]
        if len(matched) > 1 and len({self._scheme_preset(s) for s in matched}) > 1:
            raise ValueError(f"Conflicting quantization config_groups match module {module!r}")
        if matched:
            return matched[0]
        if self.non_linear_modules and _matches(module, self.non_linear_modules):
            return None
        if (
            self.linear_scheme is not None
            and self._scheme_preset(self.linear_scheme) == ("MXFP4", "bf16")
            and _NON_LINEAR_2D_MODULES.match(module)
        ):
            return None
        return self.linear_scheme

    @staticmethod
    def _scheme_numerics_key(scheme: Optional["QuantizationScheme"]) -> Any:
        if scheme is None:
            return None
        from verl.workers.qat.quant_config import _numerics

        return (
            json.dumps(_numerics(scheme.weights), sort_keys=True, default=str),
            json.dumps(_numerics(scheme.input_activations), sort_keys=True, default=str),
            json.dumps(_numerics(scheme.output_activations), sort_keys=True, default=str),
        )

    def _packed_expert_scheme(self, name: str, num_experts: int) -> Optional["QuantizationScheme"]:
        """Resolve and validate a uniform quantization scheme across projections and experts of a packed 3D tensor."""
        match = _PACKED_EXPERTS.match(name)
        if match is None or num_experts <= 0:
            return None
        prefix, packed_proj = match["prefix"], match["proj"]
        tensor_projs = ("gate_proj", "up_proj") if packed_proj == "gate_up_proj" else ("down_proj",)
        layer_projs = ("gate_proj", "up_proj", "down_proj")
        resolved = {
            (eid, proj): self._module_scheme(f"{prefix}.{eid}.{proj}")
            for eid in range(num_experts)
            for proj in layer_projs
        }
        keys = {self._scheme_numerics_key(s) for s in resolved.values()}
        if len(keys) > 1:
            raise ValueError(
                f"Non-uniform quantization scheme across experts or projections in fused MoE layer {prefix!r} "
                f"(while resolving {name!r}); target or ignore the entire MoE layer uniformly."
            )
        return resolved[(0, tensor_projs[0])]

    def _scheme_for(self, name: str, tensor: torch.Tensor) -> Optional["QuantizationScheme"]:
        if not name.endswith(".weight") or tensor.ndim != 2 or tensor.dtype not in _HIGH_PRECISION_DTYPES:
            return None
        return self._module_scheme(name[: -len(".weight")])

    @property
    def supports_sharded_quant(self) -> bool:
        return bool(self.schemes) and all(
            _recipe_for_ct_scheme(s, scale_key=self._compressed_key("weight_scale")) is not None for s in self.schemes
        )

    def recipe_for_shard(self, name: str, full_shape: tuple[int, ...], dtype: torch.dtype):
        """Return the :class:`BlockQuantRecipe` for an HF-named shard, or ``None`` for passthrough."""
        if not name.endswith(".weight") or len(full_shape) != 2 or dtype not in _HIGH_PRECISION_DTYPES:
            return None
        scheme = self._module_scheme(name[: -len(".weight")])
        if scheme is None:
            return None
        if self._scheme_preset(scheme) == ("MXFP4", "bf16") and ".experts." not in name:
            raise ValueError(f"MXFP4 W4A16 supports routed MoE experts only, got non-expert weight {name!r}")
        recipe = _recipe_for_ct_scheme(scheme, scale_key=self._compressed_key("weight_scale"))
        if recipe is None:
            raise NotImplementedError(f"Sharded quantization does not support scheme {_preset_of(scheme) or scheme}")
        return recipe

    def quantize_shards(self, shards, *, meta_only: bool = False):
        """Quantize an HF-mapped ``(name, local_shard, ShardSpec)`` stream."""
        from verl.workers.qat.sharded_quant import quantize_shard_stream

        return quantize_shard_stream(shards, self.recipe_for_shard, meta_only=meta_only)

    def _record_w4a16_expert_layer(
        self,
        decisions: dict[str, bool],
        container: str,
        scheme: Optional["QuantizationScheme"],
    ) -> None:
        if not self._has_mxfp4_w4a16:
            return
        is_w4a16 = scheme is not None and self._scheme_preset(scheme) == ("MXFP4", "bf16")
        previous = decisions.setdefault(container, is_w4a16)
        if previous != is_w4a16:
            raise ValueError(f"Inconsistent MXFP4 W4A16 selection across experts or projections within {container!r}")

    def __call__(self, weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
        w4a16_layer_decisions: dict[str, bool] = {}
        for name, tensor in weights:
            packed = _PACKED_EXPERTS.match(name) if tensor.ndim == 3 else None
            scheme = self._packed_expert_scheme(name, tensor.shape[0]) if packed else None
            if packed:
                self._record_w4a16_expert_layer(w4a16_layer_decisions, packed["prefix"], scheme)
                if scheme is not None:
                    yield from self._compress_packed_experts(name, tensor, scheme)
                    continue
            scheme = self._scheme_for(name, tensor)
            if self._has_mxfp4_w4a16 and tensor.ndim == 2 and name.endswith(".weight"):
                unpacked = _UNPACKED_EXPERT.match(name)
                if unpacked:
                    container = unpacked["prefix"].rsplit(".", 1)[0]
                    self._record_w4a16_expert_layer(w4a16_layer_decisions, container, scheme)
                elif (
                    scheme is not None and self._scheme_preset(scheme) == ("MXFP4", "bf16") and ".experts." not in name
                ):
                    raise ValueError(f"MXFP4 W4A16 supports routed MoE experts only, got non-expert weight {name!r}")
            if scheme is None:
                yield name, tensor
                continue
            prefix = name[: -len("weight")]
            preset = self._scheme_preset(scheme)
            for key, value in _compress_weight(tensor, scheme, preset=preset).items():
                yield prefix + self._compressed_key(key), value


_UNPACKED_EXPERT = re.compile(r"(?P<prefix>.*\.experts\.\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.weight$")
_EXPERT_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.")


class NVFP4PerTokenWeightQuantizer(CompressedTensorsWeightQuantizer):
    """Export per-token NVFP4 routed experts (``moe=NVFP4``, ``moe_activation=nvfp4_per_token``).

    Each expert's ``gate_proj`` and ``up_proj`` share one global scale computed
    over both, since the rollout runs them as one fused GEMM. Weights are
    quantized with :func:`verl.workers.qat.kernel.nvfp4.quantize_nvfp4`, which matches
    the kernel vLLM's online ``nvfp4_per_token`` method uses bitwise, so the
    exported values match what that method produces from the same BF16 weights. Activations need no scale: the
    static input scale is exported as 1 and the kernel scales each token.

    With ``bf16_expert_layers`` (NVFP4 training), every exported routed-expert
    weight is checked against the training carve-out under its exported name.
    """

    @property
    def supports_sharded_quant(self) -> bool:
        return False

    def __init__(
        self,
        ct_config: Mapping[str, Any],
        *,
        bf16_expert_layers: Optional[Iterable[int]] = None,
        non_linear_modules: Iterable[str] = (),
    ):
        super().__init__(ct_config, non_linear_modules=non_linear_modules)
        self.bf16_expert_layers = None if bf16_expert_layers is None else sorted(set(bf16_expert_layers))

    def _check_carveout(self, name: str, per_token: bool) -> None:
        if self.bf16_expert_layers is None or name.startswith("mtp."):
            return
        layer = _EXPERT_LAYER.search(name)
        if layer is None or not (_UNPACKED_EXPERT.match(name) or _PACKED_EXPERTS.match(name)):
            return
        if per_token == (int(layer.group(1)) not in self.bf16_expert_layers):
            return
        layers = "|".join(str(index) for index in self.bf16_expert_layers)
        hint = f'["re:.*layers\\.({layers})\\.mlp\\.experts\\..*"]' if layers else "[]"
        raise ValueError(
            f"rollout.quantization exports {name} in {'NVFP4' if per_token else 'BF16'}, but NVFP4 training keeps "
            f"the routed experts of layers {self.bf16_expert_layers} in BF16; set rollout.quantization.ignore={hint}"
        )

    @staticmethod
    def _quantize(weight: torch.Tensor, global_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        from verl.workers.qat.kernel.nvfp4 import quantize_nvfp4

        return quantize_nvfp4(weight, global_scale)

    def _emit(self, prefix: str, weights: dict[str, torch.Tensor]) -> Iterator[tuple[str, torch.Tensor]]:
        from verl.workers.qat.kernel.nvfp4 import nvfp4_global_scale

        global_scale = nvfp4_global_scale(*weights.values())
        names = list(weights)
        packed, scale = self._quantize(torch.cat([weights[name] for name in names]), global_scale)
        rows = [weights[name].shape[0] for name in names]
        input_scale = torch.ones(1, dtype=torch.float32, device=global_scale.device)
        for name, packed_part, scale_part in zip(names, packed.split(rows), scale.split(rows), strict=True):
            module = f"{prefix}.{name}"
            yield f"{module}.weight_packed", packed_part
            yield f"{module}.weight_scale", scale_part
            yield f"{module}.weight_global_scale", global_scale
            yield f"{module}.input_global_scale", input_scale

    def _is_per_token_expert(self, name: str, tensor: torch.Tensor) -> bool:
        packed = _PACKED_EXPERTS.match(name) if tensor.ndim == 3 else None
        if packed is None and (tensor.ndim != 2 or not _UNPACKED_EXPERT.match(name)):
            return False
        if tensor.dtype not in _HIGH_PRECISION_DTYPES:
            return False
        scheme = (
            self._packed_expert_scheme(name, tensor.shape[0])
            if packed
            else self._module_scheme(name[: -len(".weight")])
        )
        return scheme is not None and is_nvfp4_per_token_scheme(scheme.weights, scheme.input_activations)

    def __call__(self, weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
        # gate_proj waits here for its up_proj, which shares its global scale.
        pending: dict[str, dict[str, torch.Tensor]] = {}
        for name, tensor in weights:
            per_token = self._is_per_token_expert(name, tensor)
            self._check_carveout(name, per_token)
            if not per_token:
                yield from super().__call__([(name, tensor)])
                continue
            experts = _unpack_experts(name, tensor) if tensor.ndim == 3 else [(name, tensor)]
            for weight_name, weight in experts:
                match = _UNPACKED_EXPERT.match(weight_name)
                prefix, proj = match["prefix"], match["proj"]
                if proj == "down_proj":
                    yield from self._emit(prefix, {proj: weight})
                    continue
                halves = pending.setdefault(prefix, {})
                halves[proj] = weight
                if len(halves) == 2:
                    del pending[prefix]
                    yield from self._emit(prefix, {"gate_proj": halves["gate_proj"], "up_proj": halves["up_proj"]})
        if pending:
            unpaired = sorted(pending)
            raise RuntimeError(f"Per-token NVFP4 export is missing gate_proj/up_proj halves for {unpaired[:4]}")


class Fp8ConfigWeightQuantizer(CompressedTensorsWeightQuantizer):
    """Export trainer weights in vLLM's native blockwise ``Fp8Config`` layout.

    Unlike :class:`CompressedTensorsWeightQuantizer`, this keeps the rollout's
    native ``Fp8Config`` and therefore emits ``weight_scale_inv`` rather than
    compressed-tensors' ``weight_scale``.  The quantization calculation is
    shared with the compressed-tensors FP8_BLOCK exporter.

    DeepSeek-V4 / V4.1 also use this dispatcher entry: full-tensor export
    (``__call__``) passes through the already-quantized layout from the
    backend's converter, while sharded export (``quantize_shards``) quantizes
    BF16 release-named shards locally using the config's ``weight_block_size``,
    ``scale_fmt``, and ``expert_dtype`` (e.g. ``32x32`` UE8M0 FP8 dense +
    ``1x32`` E8M0 FP4 routed experts).
    """

    def __init__(self, fp8_config: Mapping[str, Any], *, model_types: Iterable[Optional[str]] = ()):
        from verl.workers.qat.sharded_quant import BlockQuantRecipe

        self._has_mxfp4_w4a16 = False
        self._scheme_presets = {}
        self.non_linear_modules = []
        quant_method = str(fp8_config.get("quant_method", "")).lower()
        self.model_types = set(model_types)
        self.is_deepseek_v4 = bool(_DEEPSEEK_V4_MODEL_TYPES & self.model_types)
        self.passthrough = self.is_deepseek_v4
        if self.is_deepseek_v4:
            default_wbs = [32, 32] if "deepseek_v41" in self.model_types else [128, 128]
            wbs = fp8_config.get("weight_block_size") or default_wbs
            if isinstance(wbs, list | tuple) and len(wbs) == 2:
                br, bc = int(wbs[0]), int(wbs[1])
            else:
                br = bc = int(wbs)
            scale_fmt = str(fp8_config.get("scale_fmt") or "ue8m0")
            expert_dtype = fp8_config.get("expert_dtype")
            use_e8m0_scale_dtype = "deepseek_v41" in self.model_types or str(expert_dtype or "").lower() == "fp4"
            self._dsv4_dense_recipe = BlockQuantRecipe(
                block_rows=br,
                block_cols=bc,
                pack_factor=1,
                weight_dtype=torch.float8_e4m3fn,
                scale_dtype=torch.float8_e8m0fnu if use_e8m0_scale_dtype else torch.float32,
                scale_fmt=scale_fmt if scale_fmt in ("e8m0", "ue8m0") else None,
                weight_key="weight",
                scale_key="scale",
                is_fp4=False,
            )
            if str(expert_dtype or "").lower() == "fp4":
                self._dsv4_expert_recipe = BlockQuantRecipe(
                    block_rows=1,
                    block_cols=32,
                    pack_factor=2,
                    weight_dtype=torch.uint8,
                    scale_dtype=torch.uint8,
                    scale_fmt="e8m0",
                    weight_key="weight",
                    scale_key="scale",
                    is_fp4=True,
                )
            else:
                self._dsv4_expert_recipe = self._dsv4_dense_recipe
            self.ignore = []
            self.schemes = []
            self.linear_scheme = None
            return

        activation_scheme = fp8_config.get("activation_scheme")
        block_size = fp8_config.get("weight_block_size")
        store_dtype = fp8_config.get("store_dtype")
        scale_fmt = fp8_config.get("scale_fmt")
        if "fp8" not in quant_method or "mxfp8" in quant_method:
            raise ValueError(f"Expected an FP8 quantization config, got quant_method={quant_method!r}")
        if (
            activation_scheme != "dynamic"
            or not isinstance(block_size, list | tuple)
            or len(block_size) != 2
            or store_dtype is not None
        ):
            raise NotImplementedError(
                "Trainer-side native Fp8Config export currently supports dynamic blockwise FP8 "
                "(no mixed expert store_dtype); "
                f"got activation_scheme={activation_scheme!r}, weight_block_size={block_size!r}, "
                f"store_dtype={store_dtype!r}"
            )
        br, bc = int(block_size[0]), int(block_size[1])
        self.ignore = list(fp8_config.get("ignored_layers") or fp8_config.get("modules_to_not_convert") or [])
        self.ignore_match_mode = fp8_config.get("ignored_layers_match_mode", "exact")
        if self.ignore_match_mode not in ("exact", "substring", "suffix"):
            raise ValueError(f"Unsupported ignored_layers_match_mode={self.ignore_match_mode!r}")
        self.scheme = _scheme_for_preset("FP8_BLOCK", ["Linear"])
        if [br, bc] != [128, 128]:
            self.scheme = self.scheme.model_copy(
                update={"weights": self.scheme.weights.model_copy(update={"block_structure": [br, bc]})}
            )
        self.schemes = [self.scheme]
        self.linear_scheme = self.scheme
        use_e8m0 = scale_fmt in ("e8m0", "ue8m0")
        self._scheme_presets = {
            id(self.scheme): ("FP8_BLOCK", None) if [br, bc] == [128, 128] and not use_e8m0 else None
        }
        self._native_fp8_recipe = BlockQuantRecipe(
            block_rows=br,
            block_cols=bc,
            pack_factor=1,
            weight_dtype=torch.float8_e4m3fn,
            scale_dtype=torch.float8_e8m0fnu if use_e8m0 else torch.float32,
            scale_fmt=scale_fmt if use_e8m0 else None,
            weight_key="weight",
            scale_key="weight_scale_inv",
            is_fp4=False,
        )

    @property
    def compatible_qat_modes(self) -> set[str]:
        if self.is_deepseek_v4:
            return {"fp8"}
        r = self._native_fp8_recipe
        # ModelOpt FP8 QAT uses fixed 128x128 blocks with unrounded FP32 scales.
        if (r.block_rows, r.block_cols) == (128, 128) and r.scale_fmt is None:
            return {"fp8"}
        return set()

    @property
    def supports_sharded_quant(self) -> bool:
        return True

    def recipe_for_shard(self, name: str, full_shape: tuple[int, ...], dtype: torch.dtype):
        if not name.endswith(".weight") or len(full_shape) != 2 or dtype not in _HIGH_PRECISION_DTYPES:
            return None
        if self.is_deepseek_v4:
            if name.startswith(_DEEPSEEK_V4_VISION_PREFIXES):
                return None
            if ".experts." in name:
                recipe = self._dsv4_expert_recipe
            elif name.endswith(_DEEPSEEK_V4_FP8_DENSE_SUFFIXES):
                recipe = self._dsv4_dense_recipe
            else:
                return None
            if full_shape[0] % recipe.block_rows != 0 or full_shape[1] % recipe.block_cols != 0:
                return None
            return recipe
        if self._is_ignored(name[: -len(".weight")]):
            return None
        return self._native_fp8_recipe

    def _is_ignored(self, module: str) -> bool:
        if _matches(module, DEFAULT_IGNORE):
            return True
        if self.ignore_match_mode == "exact":
            return module in self.ignore
        if self.ignore_match_mode == "substring":
            return any(ignored in module for ignored in self.ignore)
        return any(module == ignored or module.endswith(f".{ignored}") for ignored in self.ignore)

    def _module_scheme(self, module: str) -> Optional["QuantizationScheme"]:
        return None if self._is_ignored(module) else self.scheme

    def _compressed_key(self, key: str) -> str:
        return "weight_scale_inv" if key == "weight_scale" else key

    def __call__(self, weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
        if self.passthrough:
            # Megatron-Bridge / VeOmni export_weights already exported DeepSeek-V4's
            # private FP8/FP4 layout. vLLM allocated the expert bytes as uint8, so
            # only reinterpret the packed values and E8M0 scales before transfer.
            for name, tensor in weights:
                if ".experts." in name and tensor.dtype in (torch.int8, torch.float8_e8m0fnu):
                    tensor = tensor.view(torch.uint8)
                yield name, tensor
            return
        recipe = self._native_fp8_recipe
        if (recipe.block_rows, recipe.block_cols) == (128, 128) and recipe.scale_fmt is None:
            yield from super().__call__(weights)
            return
        from verl.workers.qat.sharded_quant import quantize_2d_tensor

        for name, tensor in weights:
            packed = _PACKED_EXPERTS.match(name) if tensor.ndim == 3 else None
            if packed and not self._is_ignored(f"{packed['prefix']}.0.gate_proj"):
                for exp_name, exp_weight in _unpack_experts(name, tensor):
                    q, s = quantize_2d_tensor(exp_weight.contiguous(), recipe)
                    prefix = exp_name[: -len("weight")]
                    yield prefix + recipe.weight_key, q
                    yield prefix + recipe.scale_key, s
                continue
            if (
                not name.endswith(".weight")
                or tensor.ndim != 2
                or tensor.dtype not in _HIGH_PRECISION_DTYPES
                or self._is_ignored(name[: -len(".weight")])
            ):
                yield name, tensor
                continue
            q, s = quantize_2d_tensor(tensor.contiguous(), recipe)
            prefix = name[: -len("weight")]
            yield prefix + recipe.weight_key, q
            yield prefix + recipe.scale_key, s


_SGLANG_EXPERT_WEIGHT_PACKED = re.compile(r"^(?P<prefix>.*\.experts\.\d+\.[^.]+)\.weight_packed$")


class SGLangMxfp4WeightQuantizer:
    """Emit SGLang cold-loader MXFP4 expert parameter names (``*.weight`` instead of ``*.weight_packed``)."""

    def __init__(self, ct_config: Mapping[str, Any], *, non_linear_modules: Iterable[str] = ()):
        self.compressed_tensors = CompressedTensorsWeightQuantizer(ct_config, non_linear_modules=non_linear_modules)

    def __call__(self, weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
        for name, tensor in self.compressed_tensors(weights):
            match = _SGLANG_EXPERT_WEIGHT_PACKED.match(name)
            if match is not None:
                name = f"{match['prefix']}.weight"
            yield name, tensor


class SGLangMxfp8WeightQuantizer:
    """Preserve CT MXFP8 numerics while emitting SGLang's native scale name."""

    def __init__(self, ct_config: Mapping[str, Any], *, non_linear_modules: Iterable[str] = ()):
        if not is_all_mxfp8_config(ct_config):
            raise ValueError("SGLang native MXFP8 weight export requires every config group to use MXFP8")
        self.compressed_tensors = CompressedTensorsWeightQuantizer(ct_config, non_linear_modules=non_linear_modules)

    @property
    def supports_sharded_quant(self) -> bool:
        return self.compressed_tensors.supports_sharded_quant

    def recipe_for_shard(self, name: str, full_shape: tuple[int, ...], dtype: torch.dtype):
        from dataclasses import replace

        recipe = self.compressed_tensors.recipe_for_shard(name, full_shape, dtype)
        return None if recipe is None else replace(recipe, scale_key="weight_scale_inv")

    def quantize_shards(self, shards, *, meta_only: bool = False):
        from verl.workers.qat.sharded_quant import quantize_shard_stream

        return quantize_shard_stream(shards, self.recipe_for_shard, meta_only=meta_only)

    def __call__(self, weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
        for name, tensor in self.compressed_tensors(weights):
            if name.endswith(".weight_scale"):
                name = name[: -len("weight_scale")] + "weight_scale_inv"
            yield name, tensor


def _as_quantization_config(config: Any) -> Optional[dict[str, Any]]:
    if config is None:
        return None
    if hasattr(config, "to_dict"):
        config = config.to_dict()
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError(f"quantization_config must be a mapping, got {type(config).__name__}")


def dispatch_rollout_weight_quantizer(
    *,
    model_config: Any,
    rollout_config: Any,
    qat_config: Any = None,
    real_nvfp4_bf16_layers: Optional[tuple[int, int]] = None,
) -> Optional[Any]:
    """Select the trainer-side exporter for native or overridden rollout quantization.

    The rollout engine keeps its native ``quantization_config`` unless
    ``rollout.quantization`` explicitly overrides it. Both native and override
    compressed-tensors configs use :class:`CompressedTensorsWeightQuantizer`;
    native ``Fp8Config`` uses :class:`Fp8ConfigWeightQuantizer`. DeepSeek-V4
    still gets an FP8 quantizer object, but it passes through the private mixed
    FP8/FP4 layout already produced by Megatron-Bridge.
    Per-token NVFP4 routed experts use :class:`NVFP4PerTokenWeightQuantizer`. NVFP4 training
    (``real_nvfp4_bf16_layers`` set) and NVFP4 QAT require them; NVFP4 training also requires the
    same BF16 layers.
    """
    rollout_quantization = getattr(rollout_config, "quantization", None)
    linear = getattr(rollout_quantization, "linear", None)
    moe = getattr(rollout_quantization, "moe", None)
    moe_activation = getattr(rollout_quantization, "moe_activation", None)
    ignore = getattr(rollout_quantization, "ignore", None) or []
    config_file = getattr(rollout_quantization, "config_file", None)
    has_override = bool(linear or moe or config_file)

    hf_config = model_config.hf_config
    native = getattr(hf_config, "quantization_config", None)
    if native is None:
        native = getattr(getattr(hf_config, "text_config", None), "quantization_config", None)
    model_types = {
        getattr(hf_config, "model_type", None),
        getattr(getattr(hf_config, "text_config", None), "model_type", None),
    }
    if has_override:
        if model_types & _DEEPSEEK_V4_MODEL_TYPES:
            raise NotImplementedError(
                "rollout.quantization overrides are not supported for DeepSeek-V4: the trainer exports its "
                "checkpoint names (e.g. ffn.experts) and its own FP8/FP4 layout, which the override's "
                "compressed-tensors targets do not match. Drop the override to sync the native quantization."
            )
        quantization_config = build_compressed_tensors_config(
            linear=linear,
            moe=moe,
            ignore=ignore,
            config_file=config_file,
            model_path=model_config.local_path,
            moe_activation=moe_activation,
        )
    else:
        quantization_config = _as_quantization_config(native)

    qat_mode = qat_config.mode if qat_config is not None and qat_config.enable else None
    real_nvfp4 = real_nvfp4_bf16_layers is not None
    if quantization_config is None:
        if real_nvfp4:
            raise ValueError("override_transformer_config.fp4 needs rollout.quantization.moe=NVFP4")
        if qat_mode is not None:
            raise ValueError(
                "QAT needs a quantized rollout to sync to: use a model with a native "
                "quantization_config or set rollout.quantization.linear / moe / config_file"
            )
        return None
    ce_backend = getattr(getattr(rollout_config, "checkpoint_engine", None), "backend", None)
    if ce_backend in {"delta_sharded", "vllm_sparse_nccl"}:
        raise NotImplementedError(
            f"checkpoint_engine.backend={ce_backend!r} does not support quantized rollouts: its steady-state "
            "deltas bypass the trainer-side rollout weight quantizer"
        )

    quant_method = str(quantization_config.get("quant_method", "")).lower()
    per_token = quant_method == "compressed-tensors" and any(
        is_nvfp4_per_token_scheme(scheme.weights, scheme.input_activations)
        for scheme in _group_schemes(quantization_config)
    )
    if per_token and getattr(rollout_config, "name", None) != "vllm":
        raise ValueError("rollout.quantization.moe=NVFP4 is supported only with the vLLM rollout")
    if (
        quant_method == "compressed-tensors"
        and is_mxfp4_w4a16_config(quantization_config)
        and getattr(rollout_config, "name", None) != "vllm"
    ):
        raise ValueError(
            "Weight-only MXFP4 rollout (moe_activation='bf16' / moe='MXFP4A16') is supported only with the vLLM rollout"
        )
    if real_nvfp4 and not per_token:
        raise ValueError(
            "override_transformer_config.fp4 trains routed experts in per-token NVFP4; "
            "set rollout.quantization.moe=NVFP4"
        )
    if quant_method == "compressed-tensors":
        _check_required_activations(
            quantization_config,
            "rollout quantization_config",
            model_path=getattr(model_config, "local_path", None),
        )
        qat_modes = qat_modes_for_config(quantization_config) if qat_mode is not None else set()
        if per_token:
            bf16_expert_layers = None
            if real_nvfp4:
                from verl.workers.qat.low_precision import bf16_layer_indices, num_decoder_layers

                bf16_expert_layers = bf16_layer_indices(num_decoder_layers(hf_config), *real_nvfp4_bf16_layers)
            quantizer = NVFP4PerTokenWeightQuantizer(quantization_config, bf16_expert_layers=bf16_expert_layers)
        elif getattr(rollout_config, "name", None) == "sglang" and is_all_mxfp8_config(quantization_config):
            quantizer = SGLangMxfp8WeightQuantizer(quantization_config)
        else:
            quantizer = CompressedTensorsWeightQuantizer(quantization_config)
    elif "fp8" in quant_method and "mxfp8" not in quant_method:
        fp8_cfg = dict(quantization_config)
        if "deepseek_v4" in model_types and "deepseek_v41" not in model_types:
            top_level_expert_dtype = getattr(hf_config, "expert_dtype", None)
            if top_level_expert_dtype is None:
                top_level_expert_dtype = getattr(getattr(hf_config, "text_config", None), "expert_dtype", None)
            if top_level_expert_dtype is not None:
                fp8_cfg["expert_dtype"] = top_level_expert_dtype
        quantizer = Fp8ConfigWeightQuantizer(fp8_cfg, model_types=model_types)
        qat_modes = quantizer.compatible_qat_modes
    else:
        raise NotImplementedError(
            f"Trainer-side rollout weight export does not support native quant_method={quant_method!r}"
        )

    if ce_backend == "sharded_p2p" and not getattr(quantizer, "supports_sharded_quant", False):
        raise NotImplementedError(
            f"checkpoint_engine.backend='sharded_p2p' does not support {type(quantizer).__name__} "
            f"(quantization_config={quantization_config!r}); Stage-1 sharded quantization supports "
            "MXFP8, MXFP4, FP8_BLOCK, and DeepSeek-V4/V4.1 block FP8/FP4 schemes."
        )

    if qat_mode is not None and qat_modes != {qat_mode}:
        raise ValueError(f"QAT mode {qat_mode!r} does not match rollout quantization (QAT modes {qat_modes})")
    return quantizer
