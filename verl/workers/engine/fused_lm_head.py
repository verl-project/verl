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
"""Shared engine-level integration for fused LM-head linear cross-entropy.

Provides a unified abstraction across FSDP (HF), VeOmni, and Megatron so that:
1. ``verl.workers.kernel.linear_cross_entropy`` stays strictly model-agnostic.
2. All training engines share backend resolution, LM-head postprocess specs,
   effective ``(temperature, softcap)`` folding, top-k label handling, and
   FSDP2 head lifecycle hooks.
"""

import math
from dataclasses import dataclass
from types import MethodType
from typing import Optional

import torch
import torch.distributed as dist

try:
    from torch.distributed.fsdp import FSDPModule, register_fsdp_forward_method
except ImportError:
    from torch.distributed._composable.fsdp import FSDPModule, register_fsdp_forward_method

SUPPORTED_FUSED_BACKENDS = ("triton", "liger", "tilelang")

# HF models where ``logits_scaling`` is a divisor: ``logits = logits / logits_scaling``
# (or equivalently ``hidden_states = hidden_states / logits_scaling`` before ``lm_head``).
_HF_DIVIDE_LOGITS_SCALING_MODEL_TYPES = frozenset(
    {
        "granite",
        "granitemoe",
        "granitemoeshared",
        "granitemoehybrid",
        "granite_swa",
        "granitemoe_swa",
        "granite4_vision",
        "granite_docling",
        "minicpm",
        "minicpm3",
    }
)

# HF models where ``logits_scaling`` is a multiplier: ``logits = lm_head(hidden_states) * logits_scaling``.
_HF_MULTIPLY_LOGITS_SCALING_MODEL_TYPES = frozenset(
    {
        "hyperclovax",
        "hyperclovax_vision_v2",
    }
)

_UNSUPPORTED_MEGATRON_OUTPUT_LAYER_NAMES = frozenset(
    {
        "_Ernie55MultimaxOutputLayer",
    }
)


def resolve_and_validate_fused_backend(
    fused_kernels_backend: Optional[str],
    *,
    use_liger: bool = False,
) -> str:
    """Resolve and validate the fused LM-head kernel backend across engines."""
    if use_liger:
        return "liger"
    if fused_kernels_backend in (None, "auto"):
        from verl.workers.config.model import resolve_fused_kernel_backend

        fused_kernels_backend = resolve_fused_kernel_backend("auto")
    if isinstance(fused_kernels_backend, str):
        fused_kernels_backend = fused_kernels_backend.lower()
    if fused_kernels_backend not in SUPPORTED_FUSED_BACKENDS:
        raise ValueError(
            f"Unsupported fused_kernels_backend: {fused_kernels_backend}. Choose 'triton', 'liger', or 'tilelang'."
        )
    return fused_kernels_backend


def _validate_positive_float(value, name: str) -> float:
    if isinstance(value, torch.Tensor):
        raise NotImplementedError(
            f"Fused LM-head kernels do not support tensor/learnable {name}; set `use_fused_kernels=False`."
        )
    if isinstance(value, bool) or not isinstance(value, (int | float)):
        raise ValueError(f"{name} must be a positive finite float, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite float, got {value}")
    return value


@dataclass(frozen=True)
class LMHeadPostprocessSpec:
    """Post-projection transforms applied around ``hidden @ weight.T + bias`` before temperature division.

    Exact semantics:
        1. ``logits = (hidden @ weight.T + bias) * pre_logit_scale``
        2. If ``softcap is not None``: ``logits = softcap * tanh(logits / softcap)``
        3. ``logits = logits * post_logit_scale``
        4. ``scaled_logits = logits / temperature``
    """

    pre_logit_scale: float = 1.0
    softcap: Optional[float] = None
    post_logit_scale: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "pre_logit_scale", _validate_positive_float(self.pre_logit_scale, "pre_logit_scale"))
        if self.softcap is not None:
            object.__setattr__(self, "softcap", _validate_positive_float(self.softcap, "softcap"))
        object.__setattr__(
            self, "post_logit_scale", _validate_positive_float(self.post_logit_scale, "post_logit_scale")
        )


def _get_hf_text_config(config):
    if config is None:
        return None
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        return get_text_config()
    return getattr(config, "text_config", config)


def _collect_model_types(config, text_config) -> set[str]:
    model_types = set()
    for cfg in (config, text_config):
        model_type = getattr(cfg, "model_type", None)
        if isinstance(model_type, str) and model_type:
            model_types.add(model_type.lower())
    return model_types


def validate_hf_lm_head_module(lm_head) -> None:
    """Fail closed when ``lm_head`` has wrappers incompatible with raw weight/bias projection."""
    if lm_head is None:
        return
    if hasattr(lm_head, "lora_A") or hasattr(lm_head, "lora_embedding_A"):
        raise NotImplementedError(
            "Fused LM-head kernels do not support LoRA-wrapped `lm_head` modules; set `use_fused_kernels=False`."
        )


def resolve_hf_lm_head_postprocess(model) -> LMHeadPostprocessSpec:
    """Resolve multiplicative logit scaling and soft-capping for an HF / VeOmni CausalLM or VLM."""
    if getattr(model, "final_logits_bias", None) is not None:
        raise NotImplementedError(
            f"Fused LM-head kernels do not support {model.__class__.__name__} with `final_logits_bias`; "
            "set `use_fused_kernels=False`."
        )

    lm_head = getattr(model, "lm_head", None)
    validate_hf_lm_head_module(lm_head)

    config = getattr(model, "config", None)
    text_config = _get_hf_text_config(config)
    model_types = _collect_model_types(config, text_config)

    pre_logit_scale = 1.0

    # 1. Cohere / Cohere2 / CohereCompass: logits = logits * logit_scale
    raw_logit_scale = getattr(model, "logit_scale", None)
    if raw_logit_scale is None:
        raw_logit_scale = getattr(text_config, "logit_scale", None)
    if raw_logit_scale is not None:
        pre_logit_scale *= _validate_positive_float(raw_logit_scale, "logit_scale")

    # 2. Falcon-H1: logits = lm_head(hidden_states) * lm_head_multiplier
    backbone = getattr(model, "model", None)
    raw_lm_head_mult = getattr(backbone, "lm_head_multiplier", None)
    if raw_lm_head_mult is None:
        raw_lm_head_mult = getattr(text_config, "lm_head_multiplier", None)
    if raw_lm_head_mult is not None:
        pre_logit_scale *= _validate_positive_float(raw_lm_head_mult, "lm_head_multiplier")

    # 3. MuseSpark / MuseGlimmer: logits = logits * output_multiplier (applied before final_logit_softcapping)
    raw_output_mult = getattr(text_config, "output_multiplier", None)
    if raw_output_mult is None:
        raw_output_mult = getattr(config, "output_multiplier", None)
    if raw_output_mult is not None:
        pre_logit_scale *= _validate_positive_float(raw_output_mult, "output_multiplier")

    # 4. Granite / MiniCPM3 (divide) vs HyperCLOVA X (multiply): logits_scaling
    raw_logits_scaling = getattr(text_config, "logits_scaling", None)
    if raw_logits_scaling is None:
        raw_logits_scaling = getattr(config, "logits_scaling", None)
    if raw_logits_scaling is not None:
        scaling_val = _validate_positive_float(raw_logits_scaling, "logits_scaling")
        if scaling_val != 1.0:
            if model_types & _HF_DIVIDE_LOGITS_SCALING_MODEL_TYPES:
                pre_logit_scale /= scaling_val
            elif model_types & _HF_MULTIPLY_LOGITS_SCALING_MODEL_TYPES:
                pre_logit_scale *= scaling_val
            else:
                raise NotImplementedError(
                    f"Ambiguous `logits_scaling={scaling_val}` for model_type={sorted(model_types) or 'unknown'}: "
                    "some HF architectures divide while others multiply by `logits_scaling`. "
                    "Set `use_fused_kernels=False` or register the model family in `fused_lm_head.py`."
                )

    # 5. Gemma2/3/3n/4, PaliGemma, VaultGemma, Beam, NanoChat, MistralLarge4, MuseSpark/Glimmer, Inkling2
    raw_softcap = getattr(text_config, "final_logit_softcapping", None)
    if raw_softcap is None:
        raw_softcap = getattr(config, "final_logit_softcapping", None)
    if raw_softcap is None:
        raw_softcap = getattr(model, "final_logit_softcapping", None)
    softcap = _validate_positive_float(raw_softcap, "final_logit_softcapping") if raw_softcap is not None else None

    return LMHeadPostprocessSpec(pre_logit_scale=pre_logit_scale, softcap=softcap)


def resolve_megatron_output_bias(output_layer) -> Optional[torch.Tensor]:
    """Return the active vocabulary-sharded bias on a Megatron ``output_layer``, or ``None``."""
    if output_layer is None or getattr(output_layer, "skip_bias_add", False):
        return None
    bias = getattr(output_layer, "bias", None)
    if bias is not None and not isinstance(bias, torch.Tensor):
        raise TypeError(f"Expected output_layer.bias to be a Tensor or None, got {type(bias).__name__}")
    return bias


def resolve_megatron_lm_head_postprocess(
    output_layer=None,
    config=None,
) -> LMHeadPostprocessSpec:
    """Resolve post-projection scaling and soft-capping for Megatron-Core / Megatron-Bridge models."""
    if output_layer is not None:
        if hasattr(output_layer, "lora_A"):
            raise NotImplementedError(
                "Fused LM-head kernels do not support LoRA-wrapped Megatron `output_layer`; "
                "set `use_fused_kernels=False`."
            )
        layer_cls_name = type(output_layer).__name__
        if layer_cls_name in _UNSUPPORTED_MEGATRON_OUTPUT_LAYER_NAMES:
            raise NotImplementedError(
                f"Fused LM-head kernels do not support custom Megatron output layer `{layer_cls_name}`; "
                "set `use_fused_kernels=False`."
            )

    if config is None and output_layer is not None:
        config = getattr(output_layer, "config", None)

    if getattr(config, "inkling2_unpadded_vocab_size", None) is not None:
        raise NotImplementedError(
            "Fused LM-head kernels do not support Inkling2 unpadded-vocab logit masking "
            "(`inkling2_unpadded_vocab_size`); set `use_fused_kernels=False`."
        )

    pre_logit_scale = 1.0
    post_logit_scale = 1.0

    # 1. Megatron-Core native MuP output scaling (LanguageModule._scale_logits runs after output_layer softcap)
    if getattr(config, "use_mup", False):
        raw_mup_mult = getattr(config, "mup_output_mult", 1.0)
        if raw_mup_mult is not None:
            post_logit_scale *= _validate_positive_float(raw_mup_mult, "mup_output_mult")

    # 2. Megatron-Bridge Falcon-H1
    raw_lm_head_mult = getattr(config, "lm_head_multiplier", None)
    if raw_lm_head_mult is not None:
        pre_logit_scale *= _validate_positive_float(raw_lm_head_mult, "lm_head_multiplier")

    # 3. Megatron-Bridge MuseSpark / MuseGlimmer (applied before final_logit_softcapping inside output_layer)
    raw_output_mult = getattr(config, "output_multiplier", None)
    if raw_output_mult is not None:
        pre_logit_scale *= _validate_positive_float(raw_output_mult, "output_multiplier")

    # 4. Megatron-Bridge Gemma4 / Beam / MuseGlimmer / MuseSpark / Inkling2 softcap
    # Megatron-Bridge mixins treat both ``None`` and ``0`` / ``0.0`` as disabled.
    raw_softcap = getattr(config, "final_logit_softcapping", None)
    if raw_softcap is None:
        raw_softcap = getattr(config, "inkling2_final_logit_softcap", None)
    if raw_softcap is None or (not isinstance(raw_softcap, bool) and raw_softcap == 0):
        softcap = None
    else:
        softcap = _validate_positive_float(raw_softcap, "final_logit_softcapping")

    return LMHeadPostprocessSpec(
        pre_logit_scale=pre_logit_scale,
        softcap=softcap,
        post_logit_scale=post_logit_scale,
    )


def validate_fused_backend_for_head(
    backend: str,
    *,
    has_bias: bool,
    spec: Optional[LMHeadPostprocessSpec],
) -> None:
    """Fail fast when the selected fused backend cannot execute the head's bias or softcap."""
    backend_name = backend.lower()
    if backend_name == "liger":
        if has_bias:
            raise NotImplementedError(
                "The 'liger' fused kernel backend does not support LM-head bias. "
                "Use `fused_kernel_options.impl_backend='triton'` or `'tilelang'`, "
                "or set `use_fused_kernels=False`."
            )
        if spec is not None and spec.softcap is not None:
            raise NotImplementedError(
                "The 'liger' fused kernel backend does not support `final_logit_softcapping`. "
                "Use `fused_kernel_options.impl_backend='triton'` or `'tilelang'`, "
                "or set `use_fused_kernels=False`."
            )


def resolve_effective_lce_params(
    temperature: float,
    spec: Optional[LMHeadPostprocessSpec],
) -> tuple[float, Optional[float]]:
    """Fold ``LMHeadPostprocessSpec`` purely into scalar ``(temperature, softcap)`` for ``linear_cross_entropy``.

    For ``z = hidden @ weight.T + bias``:
        ``post * c * tanh((pre * z) / c) / T = c' * tanh(z / c') / T'``
    with ``c' = c / pre`` and ``T' = T / (pre * post)``. Both forward logits and
    ``d(scaled_logits)/dz = (pre * post / T) * (1 - tanh^2(pre * z / c))`` match
    eager execution exactly with zero extra tensor allocations.
    """
    if spec is None:
        return temperature, None

    total_scale = spec.pre_logit_scale * spec.post_logit_scale
    effective_temperature = temperature / total_scale if total_scale != 1.0 else temperature
    if spec.softcap is None:
        return effective_temperature, None
    effective_softcap = spec.softcap / spec.pre_logit_scale if spec.pre_logit_scale != 1.0 else spec.softcap
    return effective_temperature, effective_softcap


def _scatter_indexed_output(
    selected: torch.Tensor, index: torch.Tensor, seq_len: int, seq_dim: int = -1
) -> torch.Tensor:
    dim = seq_dim if seq_dim >= 0 else selected.ndim + seq_dim
    full_shape = (*selected.shape[:dim], seq_len, *selected.shape[dim + 1 :])
    return selected.new_zeros(full_shape).index_copy(dim, index, selected)


def _empty_indexed_outputs(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    target_labels: torch.LongTensor,
    *,
    bias: Optional[torch.Tensor] = None,
    topk_labels: Optional[torch.LongTensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    zero_anchor = hidden_states[..., :0, :].sum() + weight[:0, :].sum()
    if bias is not None:
        zero_anchor = zero_anchor + bias[:0].sum()
    zero_anchor = (zero_anchor * 0.0).to(torch.float32)
    log_probs = zero_anchor.expand(target_labels.shape).clone()
    topk_log_probs = zero_anchor.expand(topk_labels.shape).clone() if topk_labels is not None else None
    entropy = zero_anchor.expand(hidden_states.shape[:-1]).clone()
    return log_probs, topk_log_probs, entropy


def fused_linear_cross_entropy_forward(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    target_labels: torch.LongTensor,
    temperature: float,
    backend: str,
    *,
    bias: Optional[torch.Tensor] = None,
    topk_labels: Optional[torch.LongTensor] = None,
    head_spec: Optional[LMHeadPostprocessSpec] = None,
    dist_process_group: Optional[dist.ProcessGroup] = None,
    kernel_fn=None,
    logprob_index: Optional[torch.LongTensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Unified engine entry point for model-agnostic ``linear_cross_entropy`` execution."""
    if kernel_fn is None:
        from verl.workers.kernel.linear_cross_entropy import linear_cross_entropy

        kernel_fn = linear_cross_entropy

    validate_fused_backend_for_head(backend, has_bias=bias is not None, spec=head_spec)
    effective_temperature, effective_softcap = resolve_effective_lce_params(temperature, head_spec)

    kernel_labels = target_labels
    if topk_labels is not None:
        if topk_labels.shape[:-1] != target_labels.shape:
            raise ValueError("topk_labels must have target_labels.shape as its leading dimensions")
        kernel_labels = torch.cat((target_labels.unsqueeze(-1), topk_labels), dim=-1)

    kernel_kwargs = {"impl_backend": backend}
    if bias is not None:
        kernel_kwargs["bias"] = bias
    if effective_softcap is not None:
        kernel_kwargs["softcap"] = effective_softcap

    if logprob_index is not None:
        index = logprob_index.to(device=hidden_states.device, dtype=torch.long)
        if index.ndim != 1:
            raise ValueError(f"logprob_index must be 1D, got shape {tuple(index.shape)}")
        if index.numel() == 0:
            return _empty_indexed_outputs(
                hidden_states,
                weight,
                target_labels,
                bias=bias,
                topk_labels=topk_labels,
            )
        token_shape = hidden_states.shape[:-1]
        seq_len = hidden_states.shape[-2]
        leading_shape = hidden_states.shape[:-2]
        index = torch.where((index >= -seq_len) & (index < 0), index + seq_len, index)
        index = torch.unique(index)
        num_tokens = hidden_states.numel() // hidden_states.shape[-1] if hidden_states.shape[-1] > 0 else 0
        has_label_axis = topk_labels is not None or (
            kernel_labels.ndim == hidden_states.ndim and kernel_labels.shape[:-1] == token_shape
        )
        flattened_labels = (
            not has_label_axis
            and kernel_labels.ndim == 1
            and hidden_states.ndim > 2
            and kernel_labels.numel() == num_tokens
        )
        selectable_labels = kernel_labels.reshape(token_shape) if flattened_labels else kernel_labels
        selected_hidden = hidden_states.index_select(-2, index)
        selected_labels = selectable_labels.index_select(-2 if has_label_axis else -1, index)
        sel_all_log_probs, sel_entropy = kernel_fn(
            selected_hidden,
            weight,
            selected_labels,
            effective_temperature,
            "none",
            dist_process_group,
            **kernel_kwargs,
        )
        if topk_labels is not None:
            sel_log_probs = sel_all_log_probs[..., 0]
            sel_topk_log_probs = sel_all_log_probs[..., 1:]
            log_probs = _scatter_indexed_output(sel_log_probs, index, seq_len, seq_dim=-1)
            topk_log_probs = _scatter_indexed_output(sel_topk_log_probs, index, seq_len, seq_dim=-2)
        else:
            if has_label_axis:
                if sel_all_log_probs.ndim == 1 and leading_shape:
                    log_probs = _scatter_indexed_output(
                        sel_all_log_probs.reshape(*leading_shape, index.numel(), kernel_labels.shape[-1]),
                        index,
                        seq_len,
                        seq_dim=-2,
                    )
                elif sel_all_log_probs.ndim == kernel_labels.ndim:
                    log_probs = _scatter_indexed_output(sel_all_log_probs, index, seq_len, seq_dim=-2)
                else:
                    log_probs = _scatter_indexed_output(sel_all_log_probs, index, seq_len, seq_dim=-1).reshape(
                        target_labels.shape
                    )
            elif sel_all_log_probs.ndim == 1 and leading_shape:
                log_probs = _scatter_indexed_output(
                    sel_all_log_probs.reshape(*leading_shape, index.numel()), index, seq_len, seq_dim=-1
                ).reshape(-1)
            else:
                log_probs = _scatter_indexed_output(sel_all_log_probs, index, seq_len, seq_dim=-1)
                if flattened_labels:
                    log_probs = log_probs.reshape(target_labels.shape)
            topk_log_probs = None
        if sel_entropy.ndim == 1 and leading_shape:
            entropy = _scatter_indexed_output(
                sel_entropy.reshape(*leading_shape, index.numel()), index, seq_len, seq_dim=-1
            ).reshape(-1)
        else:
            entropy = _scatter_indexed_output(sel_entropy, index, seq_len, seq_dim=-1)
        return log_probs, topk_log_probs, entropy

    all_log_probs, entropy = kernel_fn(
        hidden_states,
        weight,
        kernel_labels,
        effective_temperature,
        "none",
        dist_process_group,
        **kernel_kwargs,
    )
    log_probs = all_log_probs[..., 0] if topk_labels is not None else all_log_probs
    topk_log_probs = all_log_probs[..., 1:] if topk_labels is not None else None
    return log_probs, topk_log_probs, entropy


def _fsdp_lm_head_fused_forward(
    self,
    hidden_states: torch.Tensor,
    target_labels: torch.LongTensor,
    temperature: float,
    backend: str,
    topk_labels: Optional[torch.LongTensor] = None,
    head_spec: Optional[LMHeadPostprocessSpec] = None,
    logprob_index: Optional[torch.LongTensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    validate_hf_lm_head_module(self)
    weight = self.weight
    bias = getattr(self, "bias", None)

    device_type = hidden_states.device.type
    try:
        autocast_enabled = torch.is_autocast_enabled(device_type)
    except RuntimeError:
        autocast_enabled = False
    target_dtype = torch.get_autocast_dtype(device_type) if autocast_enabled else weight.dtype
    hidden_states = hidden_states.to(target_dtype)
    weight = weight.to(target_dtype)

    return fused_linear_cross_entropy_forward(
        hidden_states,
        weight,
        target_labels,
        temperature,
        backend,
        bias=bias,
        topk_labels=topk_labels,
        head_spec=head_spec,
        logprob_index=logprob_index,
    )


def fused_lm_head_forward(
    lm_head,
    hidden_states: torch.Tensor,
    target_labels: torch.LongTensor,
    temperature: float,
    backend: str,
    *,
    topk_labels: Optional[torch.LongTensor] = None,
    head_spec: Optional[LMHeadPostprocessSpec] = None,
    logprob_index: Optional[torch.LongTensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Run fused LM-head projection inside an FSDP2 module's forward/backward lifecycle.

    Reading a separately sharded head's weight from its parent bypasses
    unsharding, mixed precision, offload and backward bookkeeping. Register a
    separate entry point so ordinary ``lm_head(hidden_states)`` still returns
    logits and the head keeps its own FSDP communication group.
    """
    if isinstance(lm_head, FSDPModule) and lm_head.training:
        commit = getattr(lm_head, "_verl_activation_offload_commit", None)
        if commit is not None:
            # The final head group is not offloaded, but its skipped forward
            # wrapper must still complete the shared schedule. Bind its input
            # so every fused output reloads decoder activations before use.
            hidden_states = commit(hidden_states)
    args = (hidden_states, target_labels, temperature, backend, topk_labels, head_spec, logprob_index)
    if isinstance(lm_head, FSDPModule):
        if not hasattr(lm_head, "_verl_fused_forward"):
            lm_head._verl_fused_forward = MethodType(_fsdp_lm_head_fused_forward, lm_head)
            register_fsdp_forward_method(lm_head, "_verl_fused_forward")
        return lm_head._verl_fused_forward(*args)
    return _fsdp_lm_head_fused_forward(lm_head, *args)


__all__ = [
    "LMHeadPostprocessSpec",
    "SUPPORTED_FUSED_BACKENDS",
    "fused_linear_cross_entropy_forward",
    "fused_lm_head_forward",
    "resolve_and_validate_fused_backend",
    "resolve_effective_lce_params",
    "resolve_hf_lm_head_postprocess",
    "resolve_megatron_lm_head_postprocess",
    "resolve_megatron_output_bias",
    "validate_fused_backend_for_head",
    "validate_hf_lm_head_module",
]
