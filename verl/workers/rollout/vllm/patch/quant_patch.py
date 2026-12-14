# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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
"""Quantized vLLM rollout support: startup patches, backend defaults and refit helpers."""

import logging
import os
from collections.abc import Mapping
from copy import copy
from functools import wraps
from typing import Any
from unittest.mock import patch

import torch

from verl.workers.qat.quant_config import (
    _NON_LINEAR_2D_MODULES,
    has_mixed_mxfp4_w4a16_and_w4a8_groups,
    has_non_w4a16_moe_groups,
    is_mxfp4_w4a16_config,
)

logger = logging.getLogger(__name__)

_MXFP4_SF_BLOCK = 32
_vllm_patches: list = []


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


def _uses_fp32_block_scales(quantization_config: Mapping[str, Any]) -> bool:
    """Whether FP8 block weights use checkpoint-layout FP32 scales."""
    for group in quantization_config.get("config_groups", {}).values():
        weights = group.get("weights", {})
        if weights.get("strategy") == "block" and weights.get("scale_dtype") in {None, "torch.float32"}:
            return True
    block_size = quantization_config.get("weight_block_size")
    return block_size == [128, 128] and quantization_config.get("scale_fmt") not in {"ue8m0", "e8m0"}


def _is_cuda_platform() -> bool:
    """Whether the active vLLM runtime targets NVIDIA GPUs rather than ROCm, XPU, NPU, TPU, or vLLM-CPU."""
    if getattr(torch.version, "hip", None) is not None or getattr(torch.version, "xpu", None) is not None:
        return False
    try:
        from vllm.platforms import current_platform
    except ImportError:
        current_platform = None
    if current_platform is not None and not current_platform.is_unspecified():
        return bool(current_platform.is_cuda())
    from verl.utils.distributed.device import is_torch_npu_available

    return not is_torch_npu_available(check_device=False)


def _is_hopper() -> bool:
    from vllm.platforms import current_platform

    return current_platform.is_device_capability(90)


def _should_auto_disable_deep_gemm(hf_config: Any) -> bool:
    if hf_config is None:
        return False
    text_config = getattr(hf_config, "text_config", None)
    model_type = getattr(text_config, "model_type", None) or getattr(hf_config, "model_type", None)
    if model_type is None:
        return False
    try:
        from vllm.utils.deep_gemm import should_auto_disable_deep_gemm
    except ImportError:
        return False
    return bool(should_auto_disable_deep_gemm(model_type))


def set_default_vllm_quantization_backends(
    quantization_config: Mapping[str, Any] | None,
    engine_kwargs: dict[str, Any],
    hf_config: Any = None,
) -> None:
    """Default weight-only MXFP4 experts to Marlin and other non-NVFP4 backends to DeepGEMM."""
    if hasattr(quantization_config, "to_dict"):
        quantization_config = quantization_config.to_dict()
    if not isinstance(quantization_config, Mapping) or _is_nvfp4_quantization(quantization_config):
        return
    # DeepGEMM and Marlin are NVIDIA-only; on ROCm, XPU, NPU, etc., vLLM's automatic selection picks native kernels.
    if not _is_cuda_platform():
        return
    is_w4a16 = is_mxfp4_w4a16_config(quantization_config)
    has_other_moe = False
    if is_w4a16:
        if has_mixed_mxfp4_w4a16_and_w4a8_groups(quantization_config):
            raise ValueError(
                "Mixing weight-only MXFP4 (W4A16) and dynamic-FP8 MXFP4 (W4A8) groups in one quantization_config "
                "is not supported"
            )
        has_other_moe = has_non_w4a16_moe_groups(quantization_config)
        requested_moe_backend = engine_kwargs.get("moe_backend", "auto")
        if has_other_moe:
            if requested_moe_backend != "auto":
                raise ValueError(
                    "Mixing weight-only MXFP4 (W4A16) routed experts with other MoE quantization groups requires "
                    f"moe_backend='auto' so each MoE layer keeps its native kernel, got {requested_moe_backend!r}"
                )
        else:
            if requested_moe_backend not in ("auto", "marlin"):
                raise ValueError("Weight-only MXFP4 (W4A16) requires moe_backend='marlin'")
            engine_kwargs["moe_backend"] = "marlin"
    # vLLM auto-disables DeepGEMM on certain Blackwell model types (e.g. qwen3_5_moe_text);
    # pinning deep_gemm there leaves ScaledMM / FusedMoE with no eligible kernel.
    if _should_auto_disable_deep_gemm(hf_config):
        return
    engine_kwargs.setdefault("linear_backend", "deep_gemm")
    if not is_w4a16:
        engine_kwargs.setdefault("moe_backend", "deep_gemm")
    uses_deep_gemm = "deep_gemm" in (
        engine_kwargs.get("linear_backend"),
        engine_kwargs.get("moe_backend"),
    ) or (has_other_moe and engine_kwargs.get("moe_backend", "auto") == "auto")
    if uses_deep_gemm and _is_hopper() and _uses_fp32_block_scales(quantization_config):
        os.environ["VLLM_USE_DEEP_GEMM_E8M0"] = "0"


def is_quantized_model(vllm_config):
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    if hasattr(vllm_config, "quant_config"):
        if isinstance(vllm_config.quant_config, Fp8Config):
            return True
        elif is_compressed_tensors_model(vllm_config):
            return True

    return False


def is_compressed_tensors_model(vllm_config) -> bool:
    """Compressed-tensors rollout, whose refit weights the trainer already quantized."""
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    return isinstance(getattr(vllm_config, "quant_config", None), CompressedTensorsConfig)


def configure_fp8_ignored_layers_match_mode(vllm_config) -> None:
    """Apply verl's optional native-FP8 ignore matching extension."""
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    quant_config = getattr(vllm_config, "quant_config", None)
    if not isinstance(quant_config, Fp8Config):
        return
    hf_config = getattr(getattr(vllm_config, "model_config", None), "hf_config", None)
    serialized = getattr(hf_config, "quantization_config", None)
    if hasattr(serialized, "to_dict"):
        serialized = serialized.to_dict()
    if not isinstance(serialized, dict):
        return
    match_mode = serialized.get("ignored_layers_match_mode", "exact")
    if match_mode not in ("exact", "substring", "suffix"):
        raise ValueError(f"Unsupported ignored_layers_match_mode={match_mode!r}")
    quant_config.ignored_layers_match_mode = match_mode


def install_mxfp4_mxfp8_compressed_tensors_patch():
    """Route verl's compressed-tensors MXFP4 experts to DeepGEMM (W4A8) or Marlin (W4A16).

    vLLM's compressed-tensors MXFP4 path ignores the input-activation scheme and
    unconditionally constructs its W4A4 CUTLASS method on Blackwell (falling back
    to Marlin without dimension round-up on Hopper). Reuse vLLM's canonical
    ``Mxfp4MoEMethod`` with DeepGEMM's dynamic FP8 group-128 activations for
    W4A8 and Marlin's 16-bit activations for W4A16 on NVIDIA GPUs, while
    retaining the compressed-tensors packed parameter names expected by direct
    weight reload.
    """
    from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend, select_mxfp4_moe_backend
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        CompressedTensorsMoEMethod,
        compressed_tensors_moe_w4a4_mxfp4,
    )
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
    from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8Dynamic128Sym
    from vllm.model_executor.utils import move_parameter

    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
            CompressedTensorsConfig,
        )
    except ImportError:
        CompressedTensorsConfig = None

    if CompressedTensorsConfig is not None and not getattr(
        CompressedTensorsConfig, "_verl_w4a16_non_linear_patch", False
    ):
        orig_get_scheme_dict = CompressedTensorsConfig.get_scheme_dict

        @wraps(orig_get_scheme_dict)
        def get_scheme_dict(self, layer, layer_name=None):
            scheme_dict = orig_get_scheme_dict(self, layer, layer_name)
            if scheme_dict is None:
                return None
            linear_scheme = getattr(self, "target_scheme_map", {}).get("Linear")
            if (
                linear_scheme is not None
                and scheme_dict is linear_scheme
                and self._is_mxfp4(scheme_dict.get("weights"))
                and scheme_dict.get("input_activations") is None
                and scheme_dict.get("output_activations") is None
                and (
                    (layer_name is not None and _NON_LINEAR_2D_MODULES.match(layer_name))
                    or type(layer).__name__ == "GateLinear"
                )
            ):
                return None
            return scheme_dict

        CompressedTensorsConfig.get_scheme_dict = get_scheme_dict
        CompressedTensorsConfig._verl_w4a16_non_linear_patch = True

    CompressedTensorsW4A4Mxfp4MoEMethod = compressed_tensors_moe_w4a4_mxfp4.CompressedTensorsW4A4Mxfp4MoEMethod
    if getattr(CompressedTensorsMoEMethod, "_verl_mxfp4_mxfp8_patch", False):
        return

    class CompressedTensorsW4A8Mxfp4MoEMethod(Mxfp4MoEMethod):
        """Compressed-tensors MXFP4 weights with DeepGEMM dynamic FP8 activations."""

        def __init__(self, moe):
            FusedMoEMethodBase.__init__(self, moe)
            self.weight_dtype = "mxfp4"
            self.activation_key = kFp8Dynamic128Sym
            self.is_k3_situ_aiter = False
            self.is_k3_situ_int4_gfx942 = False
            self.group_size = _MXFP4_SF_BLOCK
            self.mxfp4_backend, self.experts_cls = select_mxfp4_moe_backend(moe, activation_key=kFp8Dynamic128Sym)
            self.max_capture_size = moe.max_capture_size
            self._cache_permute_indices = {}
            self.moe_kernel = None
            self.w13_precision_config = None
            self.w2_precision_config = None

        def create_weights(
            self,
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        ):
            CompressedTensorsW4A4Mxfp4MoEMethod.create_weights(
                self,
                layer,
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                params_dtype,
                **extra_weight_attrs,
            )
            self.num_experts = num_experts
            self.intermediate_size = intermediate_size_per_partition
            self.hidden_size = hidden_size

        def process_weights_after_loading(self, layer):
            # the kernel reads wN_weight; the loaded wN_weight_packed stay registered for reloads
            move_parameter(layer, "w13_weight_packed", "w13_weight")
            move_parameter(layer, "w2_weight_packed", "w2_weight")
            return super().process_weights_after_loading(layer)

    class CompressedTensorsW4A16Mxfp4MoEMethod(CompressedTensorsW4A8Mxfp4MoEMethod):
        """Compressed-tensors weight-only MXFP4 experts with Marlin conversion and direct reload."""

        supports_pre_processed_weights = False

        def __init__(self, moe):
            if moe.moe_backend not in ("auto", "marlin"):
                raise ValueError(f"Weight-only MXFP4 (W4A16) requires moe_backend='marlin', got {moe.moe_backend!r}")
            # FusedMoEConfig can be shared with other layers; do not mutate it in place.
            moe = copy(moe)
            moe.moe_backend = "marlin"
            FusedMoEMethodBase.__init__(self, moe)
            self.weight_dtype = "mxfp4"
            self.activation_key = None
            self.is_k3_situ_aiter = False
            self.is_k3_situ_int4_gfx942 = False
            self.group_size = _MXFP4_SF_BLOCK
            self.mxfp4_backend, self.experts_cls = select_mxfp4_moe_backend(moe, activation_key=None)
            if self.mxfp4_backend not in (Mxfp4MoeBackend.MARLIN, Mxfp4MoeBackend.BATCHED_MARLIN):
                raise ValueError(
                    f"Weight-only MXFP4 (W4A16) requires the Marlin MXFP4 backend, got {self.mxfp4_backend}"
                )
            self.max_capture_size = moe.max_capture_size
            self._cache_permute_indices = {}
            self.moe_kernel = None
            self.w13_precision_config = None
            self.w2_precision_config = None

        @staticmethod
        def _check_mxfp4_group_alignment(hidden_size: int, intermediate_size_per_partition: int) -> None:
            if hidden_size % _MXFP4_SF_BLOCK != 0 or intermediate_size_per_partition % _MXFP4_SF_BLOCK != 0:
                raise ValueError(
                    "Weight-only MXFP4 (W4A16) requires unpadded hidden_size and "
                    f"intermediate_size_per_partition to be divisible by {_MXFP4_SF_BLOCK} so tensor-parallel "
                    f"shards align with MXFP4 scale groups, got hidden_size={hidden_size}, "
                    f"intermediate_size_per_partition={intermediate_size_per_partition}"
                )

        def maybe_roundup_sizes(
            self,
            hidden_size,
            intermediate_size_per_partition,
            act_dtype,
            moe_parallel_config,
        ):
            self._check_mxfp4_group_alignment(hidden_size, intermediate_size_per_partition)
            hidden_size, intermediate_size_per_partition = super().maybe_roundup_sizes(
                hidden_size,
                intermediate_size_per_partition,
                act_dtype,
                moe_parallel_config,
            )
            self.moe.hidden_dim = hidden_size
            self.moe.intermediate_size_per_partition = intermediate_size_per_partition
            return hidden_size, intermediate_size_per_partition

        def create_weights(
            self,
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        ):
            self._check_mxfp4_group_alignment(
                extra_weight_attrs.get("unpadded_hidden_size", hidden_size),
                extra_weight_attrs.get("unpadded_intermediate_size_per_partition", intermediate_size_per_partition),
            )
            # RoutedExperts mutates layer.moe_config after maybe_roundup_sizes(); keep the copied
            # self.moe dimensions aligned so EP prepare/finalize receives the padded sizes.
            self.moe.hidden_dim = hidden_size
            self.moe.intermediate_size_per_partition = intermediate_size_per_partition
            Mxfp4MoEMethod.create_weights(
                self,
                layer,
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                params_dtype,
                **extra_weight_attrs,
            )
            for name in ("w13_weight", "w2_weight"):
                param = getattr(layer, name)
                delattr(layer, name)
                layer.register_parameter(f"{name}_packed", param)

    original = CompressedTensorsMoEMethod.get_moe_method

    def get_moe_method(quant_config, layer, layer_name):
        quant_config._add_fused_moe_to_target_scheme_map()
        projections = tuple(
            proj
            for proj in (
                getattr(layer, "ckpt_gate_proj_name", "gate_proj"),
                getattr(layer, "ckpt_up_proj_name", "up_proj"),
                getattr(layer, "ckpt_down_proj_name", "down_proj"),
            )
            if proj is not None
        )
        if not projections:
            return original(quant_config, layer, layer_name)
        schemes = [quant_config.get_scheme_dict(layer, f"{layer_name}.0.{projection}") for projection in projections]
        scheme = schemes[-1]
        if not all(candidate == scheme for candidate in schemes):
            return original(quant_config, layer, layer_name)
        weight_quant = None if scheme is None else scheme.get("weights")
        input_quant = None if scheme is None else scheme.get("input_activations")
        if quant_config._is_mxfp4(weight_quant) and quant_config._is_mxfp8(input_quant):
            logger.info("Using MXFP4 weights with dynamic MXFP8 activations for compressed-tensors MoE")
            return CompressedTensorsW4A8Mxfp4MoEMethod(layer.moe_config)
        if (
            quant_config._is_mxfp4(weight_quant)
            and input_quant is None
            and _is_cuda_platform()
            and getattr(layer.moe_config, "is_act_and_mul", True)
            and getattr(layer, "ckpt_up_proj_name", "up_proj") is not None
        ):
            logger.info("Using MXFP4 weights with 16-bit activations and Marlin for compressed-tensors MoE")
            return CompressedTensorsW4A16Mxfp4MoEMethod(layer.moe_config)
        return original(quant_config, layer, layer_name)

    CompressedTensorsMoEMethod.get_moe_method = staticmethod(get_moe_method)
    CompressedTensorsMoEMethod._verl_mxfp4_mxfp8_patch = True
    CompressedTensorsMoEMethod._verl_mxfp4_w4a16_method = CompressedTensorsW4A16Mxfp4MoEMethod


def reset_uncalibrated_kv_cache_scales(model):
    """Reset the q/k/v/prob attention scales to 1.0 when the quant config has no KV cache scheme.

    With a compressed-tensors config, vLLM attaches a ``CompressedTensorsKVCacheMethod`` to every
    attention layer even when ``kv_cache_scheme`` is None. ``load_format="dummy"`` fills its
    q/k/v_scale placeholders with random values, and its ``process_weights_after_loading`` adopts
    them as the live scales: unlike ``BaseKVCacheMethod``, it has no fallback to 1.0 for scales
    the checkpoint did not provide. A refit sends no attention scales and re-processes only the
    linear/MoE layers, so with ``kv_cache_dtype="fp8"`` the rollout keeps quantizing Q/K/V with
    those random scales and produces garbage.

    Configs that do carry a ``kv_cache_scheme`` are left untouched.
    """
    try:
        from vllm.model_executor.layers.attention.attention import set_default_quant_scales
        from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
    except ImportError:
        return
    for module in model.modules():
        quant_method = getattr(module, "quant_method", None)
        if not isinstance(quant_method, BaseKVCacheMethod):
            continue
        if getattr(quant_method.quant_config, "kv_cache_scheme", None) is not None:
            continue
        # Older vLLM keeps the scales as the placeholder Parameters, which require grad.
        with torch.no_grad():
            set_default_quant_scales(module, register_buffer=False)


def _reset_uncalibrated_kv_cache_scales_after_loading(process_weights_after_loading):
    """Reset dummy-loaded compressed-tensors KV scales before engine warmup.

    Blackwell's FlashInfer TRT-LLM backend copies q/k/v scales into host-side
    ``bmm1_scale`` / ``bmm2_scale`` values during warmup. Resetting only after
    the first live refit is too late because CUDA graphs have already captured
    those values. Patch the initial compressed-tensors post-load hook so an
    absent KV cache scheme means 1.0 from the start.
    """

    @wraps(process_weights_after_loading)
    def wrapped(quant_method, layer, *args, **kwargs):
        result = process_weights_after_loading(quant_method, layer, *args, **kwargs)
        if getattr(quant_method.quant_config, "kv_cache_scheme", None) is not None:
            return result

        from vllm.model_executor.layers.attention.attention import set_default_quant_scales

        with torch.no_grad():
            set_default_quant_scales(layer, register_buffer=False)
        return result

    return wrapped


def _build_compressed_tensors_kv_cache_scale_patcher():
    """Patch compressed-tensors KV scale initialization when vLLM provides it."""
    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
            CompressedTensorsKVCacheMethod,
        )
    except ImportError:
        logger.info("compressed-tensors KV cache method not found; skipping its startup scale patch")
        return None

    method_path = (
        "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors."
        "CompressedTensorsKVCacheMethod.process_weights_after_loading"
    )
    return patch(
        method_path,
        _reset_uncalibrated_kv_cache_scales_after_loading(CompressedTensorsKVCacheMethod.process_weights_after_loading),
    )


def apply_vllm_quant_patches():
    """Install verl's quantization patches. Must run before the engine builds."""
    from verl.workers.rollout.vllm.patch.nvfp4_per_token_patch import (
        install_nvfp4_per_token_compressed_tensors_patch,
    )

    install_mxfp4_mxfp8_compressed_tensors_patch()
    install_nvfp4_per_token_compressed_tensors_patch()
    if _vllm_patches:
        logger.debug("vLLM quantization patches already applied")
        return
    kv_cache_scale_patcher = _build_compressed_tensors_kv_cache_scale_patcher()
    if kv_cache_scale_patcher is not None:
        kv_cache_scale_patcher.start()
        _vllm_patches.append(kv_cache_scale_patcher)
