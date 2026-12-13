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
"""vLLM rollout for per-token NVFP4 routed experts (``moe=NVFP4``, ``moe_activation=nvfp4_per_token``).

The trainer exports compressed-tensors NVFP4 expert weights; vLLM loads them and
quantizes activations per token in FlashInfer's TRT-LLM kernel, matching
Transformer Engine's row-scaled NVFP4 training. vLLM supports per-token
activations for its online method and ModelOpt checkpoints; this module adds
the compressed-tensors equivalent.

Refits go through vLLM's reload; this module adds the per-token checks around it.
"""

import re
from dataclasses import replace
from typing import Any

import torch

from verl.workers.qat.quant_config import (
    is_nvfp4_per_token_config,
    is_nvfp4_per_token_scheme,
    nvfp4_per_token_module_matcher,
)

_MOE_MODULE_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts(?:\.routed_experts)?$")


def install_nvfp4_per_token_compressed_tensors_patch():
    """Route per-token NVFP4 compressed-tensors experts to the per-token TRT-LLM kernel."""
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend, make_nvfp4_moe_kernel
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        CompressedTensorsMoEMethod,
        compressed_tensors_moe_w4a4_nvfp4,
    )
    from vllm.model_executor.utils import move_parameter

    if getattr(CompressedTensorsMoEMethod, "_verl_nvfp4_per_token_method", None) is not None:
        return
    base = compressed_tensors_moe_w4a4_nvfp4.CompressedTensorsW4A4Nvfp4MoEMethod

    class CompressedTensorsW4A4Nvfp4PerTokenMoEMethod(base):
        """Compressed-tensors NVFP4 weights with per-token dynamic NVFP4 activations."""

        def __init__(self, moe, layer_name=None):
            # verl runs per-token activations on FlashInfer TRT-LLM.
            selection_moe = replace(moe, moe_backend="flashinfer_trtllm") if moe.moe_backend == "auto" else moe
            super().__init__(selection_moe, layer_name=layer_name, use_a16=False)
            if self.nvfp4_backend != NvFp4MoeBackend.FLASHINFER_TRTLLM:
                raise NotImplementedError(
                    f"Per-token NVFP4 requires the FlashInfer TRT-LLM MoE backend, got {self.nvfp4_backend}"
                )

        def process_weights_after_loading(self, layer):
            # The base method with per-token activations; the loaded wN_weight_packed stay registered.
            move_parameter(layer, "w13_weight_packed", "w13_weight")
            move_parameter(layer, "w2_weight_packed", "w2_weight")

            # The export gives gate_proj and up_proj one global scale. Activations are scaled
            # per token by the kernel, so the static input scales stay 1.
            ones = torch.ones(layer.num_experts, device=layer.w13_weight.device, dtype=torch.float32)
            (w13, w13_scale, w13_scale_2, a13_scale, w2, w2_scale, w2_scale_2, a2_scale) = (
                compressed_tensors_moe_w4a4_nvfp4.convert_to_nvfp4_moe_kernel_format(
                    nvfp4_backend=self.nvfp4_backend,
                    layer=layer,
                    w13=layer.w13_weight,
                    w13_scale=layer.w13_weight_scale,
                    w13_scale_2=(1.0 / layer.w13_weight_global_scale[:, 0]).contiguous(),
                    a13_scale=ones,
                    w2=layer.w2_weight,
                    w2_scale=layer.w2_weight_scale,
                    w2_scale_2=1.0 / layer.w2_weight_global_scale,
                    a2_scale=ones.clone(),
                    is_act_and_mul=self.moe.is_act_and_mul,
                )
            )
            replace_parameter = compressed_tensors_moe_w4a4_nvfp4.replace_parameter
            replace_parameter(layer, "w13_weight", w13)
            replace_parameter(layer, "w13_weight_scale", w13_scale)
            replace_parameter(layer, "w2_weight", w2)
            replace_parameter(layer, "w2_weight_scale", w2_scale)
            replace_parameter(layer, "w13_weight_scale_2", w13_scale_2)
            replace_parameter(layer, "w2_weight_scale_2", w2_scale_2)
            layer.w13_input_scale = a13_scale
            layer.w2_input_scale = a2_scale

            self.moe_quant_config = self.get_fused_moe_quant_config(layer)
            self.moe_kernel = make_nvfp4_moe_kernel(
                moe_quant_config=self.moe_quant_config,
                moe_config=self.moe,
                experts_cls=self.experts_cls,
                backend=self.nvfp4_backend,
                routing_tables=layer._expert_routing_tables(),
                per_token_activation=True,
            )
            self.moe_kernel.fused_experts.process_weights_after_loading(layer)
            layer._already_called_process_weights_after_loading = True

    original = CompressedTensorsMoEMethod.get_moe_method

    def get_moe_method(quant_config, layer, layer_name):
        quant_config._add_fused_moe_to_target_scheme_map()
        schemes = [
            quant_config.get_scheme_dict(layer, f"{layer_name}.0.{projection}")
            for projection in (layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name)
        ]
        if schemes[0] is not None and all(scheme == schemes[0] for scheme in schemes):
            weights, inputs = schemes[0].get("weights"), schemes[0].get("input_activations")
            if is_nvfp4_per_token_scheme(weights, inputs):
                return CompressedTensorsW4A4Nvfp4PerTokenMoEMethod(layer.moe_config, layer_name)
        return original(quant_config, layer, layer_name)

    CompressedTensorsMoEMethod.get_moe_method = staticmethod(get_moe_method)
    # The installed class doubles as the patch marker and the type that is_nvfp4_per_token_method checks.
    CompressedTensorsMoEMethod._verl_nvfp4_per_token_method = CompressedTensorsW4A4Nvfp4PerTokenMoEMethod


def nvfp4_per_token_quantization_config(vllm_config) -> dict | None:
    """The rollout ``quantization_config`` when any of its config groups is per-token NVFP4.

    Reads the config vLLM built its quantization methods from (checkpoint or ``hf_overrides``),
    falling back to the HF config before vLLM has built one.
    """
    config = getattr(getattr(vllm_config, "quant_config", None), "config", None)
    if config is None:
        hf_config = getattr(getattr(vllm_config, "model_config", None), "hf_config", None)
        config = getattr(hf_config, "quantization_config", None)
    if not is_nvfp4_per_token_config(config):
        return None
    return config.to_dict() if hasattr(config, "to_dict") else config


def is_nvfp4_per_token_method(quant_method) -> bool:
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        CompressedTensorsMoEMethod,
    )

    method_cls = getattr(CompressedTensorsMoEMethod, "_verl_nvfp4_per_token_method", None)
    return method_cls is not None and isinstance(quant_method, method_cls)


def routed_expert_layers(model: torch.nn.Module, quantization_config: dict) -> dict[int, tuple[torch.nn.Module, bool]]:
    """vLLM's routed-expert modules by layer index, each with whether the config quantizes it per token.

    The layers come from the built model and the precision from the export's name matching,
    so no per-architecture layer rule is needed.
    """
    per_token = nvfp4_per_token_module_matcher(quantization_config)
    layers = {}
    for module_name, module in model.named_modules():
        match = _MOE_MODULE_RE.search(module_name)
        if match is None or getattr(module, "quant_method", None) is None:
            continue
        layer = int(match.group(1))
        if layer in layers:
            raise RuntimeError(f"Routed experts of layer {layer} were found twice")
        # vLLM resolves the scheme of a fused MoE from its first expert's projections.
        layers[layer] = (module, per_token(f"{module_name.removesuffix('.routed_experts')}.0.gate_proj"))
    if not any(quantized for _, quantized in layers.values()):
        raise RuntimeError("Per-token NVFP4 rollout found no routed-expert layer to quantize")
    return layers


def _attest_nvfp4_kernel_scale_references(module):
    """Verify that the retained CUDA-graph kernel sees the current refit scales."""
    method = module.quant_method
    kernel = method.moe_kernel
    config = method.moe_quant_config
    experts = getattr(kernel, "fused_experts", None)
    if experts is None or experts.quant_config is not config:
        raise RuntimeError("nvfp4 retained kernel no longer references its retained quant config")

    for config_name, parameter_name in (
        ("g1_alphas", "w13_weight_scale_2"),
        ("g2_alphas", "w2_weight_scale_2"),
        ("w1_scale", "w13_weight_scale"),
        ("w2_scale", "w2_weight_scale"),
    ):
        actual = getattr(config, config_name, None)
        registered = getattr(module, parameter_name, None)
        if not isinstance(actual, torch.Tensor) or not isinstance(registered, torch.Tensor):
            raise RuntimeError(f"nvfp4 kernel scale reference missing: {config_name}/{parameter_name}")
        if actual.device != registered.device or actual.data_ptr() != registered.data_ptr():
            raise RuntimeError(f"nvfp4 kernel has stale scale reference: {config_name}/{parameter_name}")

    for config_name, input_name in (("a1_gscale", "w13_input_scale"), ("a2_gscale", "w2_input_scale")):
        actual = getattr(config, config_name, None)
        input_scale = getattr(module, input_name, None)
        if not isinstance(actual, torch.Tensor) or not isinstance(input_scale, torch.Tensor):
            raise RuntimeError(f"nvfp4 activation scale reference missing: {config_name}/{input_name}")
        if not torch.equal(actual, 1.0 / input_scale):
            raise RuntimeError(f"nvfp4 {config_name} does not match the current activation scale")

    # FlashInfer TRT-LLM derives g1_scale_c from the scales above and keeps its own reference.
    derived = getattr(experts, "g1_scale_c", None)
    if isinstance(derived, torch.Tensor):
        registered = getattr(module, "g1_scale_c", None)
        if not isinstance(registered, torch.Tensor) or derived.data_ptr() != registered.data_ptr():
            raise RuntimeError("nvfp4 kernel has a stale g1_scale_c reference")
        expected = config.a2_gscale
        if experts.moe_config.is_act_and_mul:
            expected = config.g1_alphas * config.a2_gscale
        if not torch.equal(registered, expected):
            raise RuntimeError("nvfp4 g1_scale_c does not match the current scales")


@torch.no_grad()
def _attest_scale_references(module) -> None:
    """The kernel must quantize per token and read the current scales."""
    experts = getattr(getattr(module.quant_method, "moe_kernel", None), "fused_experts", None)
    if not getattr(experts, "per_token_activation", False):
        raise RuntimeError("Per-token NVFP4 MoE kernel does not quantize activations per token")
    if not isinstance(getattr(experts, "g1_scale_c", None), torch.Tensor):
        raise RuntimeError("Per-token NVFP4 derived scale g1_scale_c is missing")
    _attest_nvfp4_kernel_scale_references(module)


def clear_kv_cache(model: torch.nn.Module) -> None:
    """Zero the KV cache that vLLM's start-up forwards wrote with the dummy weights.

    Dummy loading leaves the FP8 block scales at zero, so the MoE intermediate rows are
    all zero and the per-token activation quantization turns them into NaN. Attention
    reads unwritten slots of a partly filled block, so a stale NaN there poisons later
    requests unless a sleep discards the cache first.
    """
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

    caches = {}
    for module in model.modules():
        # The common base of every cache-holding layer (Attention, MLAAttention, ...).
        if isinstance(module, AttentionLayerBase):
            kv = getattr(module, "kv_cache", None)
            for tensor in kv if isinstance(kv, list | tuple) else [kv]:
                if isinstance(tensor, torch.Tensor):
                    caches[tensor.data_ptr()] = tensor
    with torch.no_grad():
        for tensor in caches.values():
            tensor.zero_()


def attest_nvfp4_per_token_runtime(model: torch.nn.Module, quantization_config: dict) -> None:
    """Check the routed-expert precision of every layer and the scale state of the NVFP4 ones."""
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod

    wrong = []
    for layer, (module, quantized) in sorted(routed_expert_layers(model, quantization_config).items()):
        method = module.quant_method
        if quantized and is_nvfp4_per_token_method(method):
            if not getattr(module, "_already_called_process_weights_after_loading", False):
                raise RuntimeError(f"Per-token NVFP4 MoE layer {layer} was not post-processed")
            _attest_scale_references(module)
        elif quantized or not isinstance(method, UnquantizedFusedMoEMethod):
            wrong.append((layer, type(method).__name__, "nvfp4_per_token" if quantized else "bf16"))
    if wrong:
        raise RuntimeError(
            f"Per-token NVFP4 rollout has the wrong routed-expert precision (layer, method, expected): {wrong}"
        )


def check_nvfp4_per_token_rollout(
    rollout_config: Any, quantization_config: Any, compilation_config: dict, engine_kwargs: dict
) -> None:
    """Keep a per-token NVFP4 rollout to the validated layout: no all2all expert
    parallelism, colocated IPC refit and full CUDA graphs for decode only.

    A no-op for other quantization configs, from ``rollout.quantization`` or the checkpoint.
    """
    if not is_nvfp4_per_token_config(quantization_config):
        return
    dp = rollout_config.data_parallel_size
    # verl runs per-token NVFP4 on the monolithic FlashInfer TRT-LLM MoE kernel,
    # which has no all2all expert dispatch.
    if dp != 1 or engine_kwargs.get("enable_eplb", False):
        raise ValueError(f"Per-token NVFP4 rollout requires data_parallel_size=1 and no EPLB, got dp={dp}")
    # DCP cannot run FULL CUDA graphs, and PCP turns expert parallelism into all2all.
    context_parallel = {
        key: engine_kwargs.get(key, 1) or 1 for key in ("decode_context_parallel_size", "prefill_context_parallel_size")
    }
    if any(size > 1 for size in context_parallel.values()):
        raise ValueError(f"Per-token NVFP4 rollout does not support context parallelism, got {context_parallel}")
    mtp = rollout_config.mtp
    if mtp is not None and mtp.enable and mtp.enable_rollout:
        raise ValueError("Per-token NVFP4 rollout does not support speculative decoding/MTP")
    checkpoint_backend = getattr(rollout_config.checkpoint_engine, "backend", None)
    if checkpoint_backend != "naive":
        raise ValueError(
            f"Per-token NVFP4 refits through the colocated naive IPC checkpoint backend, got {checkpoint_backend!r}"
        )
    compilation_config.setdefault("cudagraph_mode", "FULL_DECODE_ONLY")
    if compilation_config["cudagraph_mode"] != "FULL_DECODE_ONLY":
        raise ValueError("Per-token NVFP4 rollout requires compilation_config['cudagraph_mode']=FULL_DECODE_ONLY")
