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
"""Shared LM-head post-projection specification for fused linear cross-entropy.

Captures model-specific post-``lm_head`` transforms across FSDP (HF), VeOmni,
and Megatron so fused kernels match eager ``model.forward`` semantics instead of
silently dropping biases, multiplicative logit scaling, or tanh soft-capping.
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch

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
    """Post-projection transforms applied after ``hidden @ weight.T + bias`` and before temperature division.

    Exact semantics:
        1. ``logits = (hidden @ weight.T + bias) * logit_scale``
        2. If ``softcap is not None``: ``logits = softcap * tanh(logits / softcap)``
        3. ``scaled_logits = logits / temperature``
    """

    logit_scale: float = 1.0
    softcap: Optional[float] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "logit_scale", _validate_positive_float(self.logit_scale, "logit_scale"))
        if self.softcap is not None:
            object.__setattr__(self, "softcap", _validate_positive_float(self.softcap, "softcap"))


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

    logit_scale = 1.0

    # 1. Cohere / Cohere2 / CohereCompass: logits = logits * logit_scale
    raw_logit_scale = getattr(model, "logit_scale", None)
    if raw_logit_scale is None:
        raw_logit_scale = getattr(text_config, "logit_scale", None)
    if raw_logit_scale is not None:
        logit_scale *= _validate_positive_float(raw_logit_scale, "logit_scale")

    # 2. Falcon-H1: logits = lm_head(hidden_states) * lm_head_multiplier
    backbone = getattr(model, "model", None)
    raw_lm_head_mult = getattr(backbone, "lm_head_multiplier", None)
    if raw_lm_head_mult is None:
        raw_lm_head_mult = getattr(text_config, "lm_head_multiplier", None)
    if raw_lm_head_mult is not None:
        logit_scale *= _validate_positive_float(raw_lm_head_mult, "lm_head_multiplier")

    # 3. MuseSpark / MuseGlimmer: logits = logits * output_multiplier (applied before final_logit_softcapping)
    raw_output_mult = getattr(text_config, "output_multiplier", None)
    if raw_output_mult is None:
        raw_output_mult = getattr(config, "output_multiplier", None)
    if raw_output_mult is not None:
        logit_scale *= _validate_positive_float(raw_output_mult, "output_multiplier")

    # 4. Granite / MiniCPM3 (divide) vs HyperCLOVA X (multiply): logits_scaling
    raw_logits_scaling = getattr(text_config, "logits_scaling", None)
    if raw_logits_scaling is None:
        raw_logits_scaling = getattr(config, "logits_scaling", None)
    if raw_logits_scaling is not None:
        scaling_val = _validate_positive_float(raw_logits_scaling, "logits_scaling")
        if scaling_val != 1.0:
            if model_types & _HF_DIVIDE_LOGITS_SCALING_MODEL_TYPES:
                logit_scale /= scaling_val
            elif model_types & _HF_MULTIPLY_LOGITS_SCALING_MODEL_TYPES:
                logit_scale *= scaling_val
            else:
                raise NotImplementedError(
                    f"Ambiguous `logits_scaling={scaling_val}` for model_type={sorted(model_types) or 'unknown'}: "
                    "some HF architectures divide while others multiply by `logits_scaling`. "
                    "Set `use_fused_kernels=False` or register the model family in `head_spec.py`."
                )

    # 5. Gemma2/3/3n/4, PaliGemma, VaultGemma, Beam, NanoChat, MistralLarge4, MuseSpark/Glimmer, Inkling2
    raw_softcap = getattr(text_config, "final_logit_softcapping", None)
    if raw_softcap is None:
        raw_softcap = getattr(config, "final_logit_softcapping", None)
    if raw_softcap is None:
        raw_softcap = getattr(model, "final_logit_softcapping", None)
    softcap = _validate_positive_float(raw_softcap, "final_logit_softcapping") if raw_softcap is not None else None

    return LMHeadPostprocessSpec(logit_scale=logit_scale, softcap=softcap)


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

    logit_scale = 1.0

    # 1. Megatron-Core native MuP output scaling (LanguageModule._scale_logits)
    if getattr(config, "use_mup", False):
        raw_mup_mult = getattr(config, "mup_output_mult", 1.0)
        if raw_mup_mult is not None:
            logit_scale *= _validate_positive_float(raw_mup_mult, "mup_output_mult")

    # 2. Megatron-Bridge Falcon-H1
    raw_lm_head_mult = getattr(config, "lm_head_multiplier", None)
    if raw_lm_head_mult is not None:
        logit_scale *= _validate_positive_float(raw_lm_head_mult, "lm_head_multiplier")

    # 3. Megatron-Bridge MuseSpark / MuseGlimmer (applied before final_logit_softcapping)
    raw_output_mult = getattr(config, "output_multiplier", None)
    if raw_output_mult is not None:
        logit_scale *= _validate_positive_float(raw_output_mult, "output_multiplier")

    # 4. Megatron-Bridge Gemma4 / Beam / MuseGlimmer / MuseSpark / Inkling2 softcap
    # Megatron-Bridge mixins treat both ``None`` and ``0`` / ``0.0`` as disabled.
    raw_softcap = getattr(config, "final_logit_softcapping", None)
    if raw_softcap is None:
        raw_softcap = getattr(config, "inkling2_final_logit_softcap", None)
    if raw_softcap is None or (not isinstance(raw_softcap, bool) and raw_softcap == 0):
        softcap = None
    else:
        softcap = _validate_positive_float(raw_softcap, "final_logit_softcapping")

    return LMHeadPostprocessSpec(logit_scale=logit_scale, softcap=softcap)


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


def prepare_lce_inputs(
    hidden_states: torch.Tensor,
    bias: Optional[torch.Tensor],
    temperature: float,
    spec: Optional[LMHeadPostprocessSpec],
) -> tuple[torch.Tensor, Optional[torch.Tensor], float, Optional[float]]:
    """Map ``LMHeadPostprocessSpec`` onto ``linear_cross_entropy`` inputs.

    - Without softcap: fold ``logit_scale`` into ``temperature / logit_scale`` (zero extra memory).
    - With softcap and ``logit_scale != 1.0``: scale ``hidden_states`` (and ``bias``) before the
      projection so ``softcap * tanh((h @ W^T + b) * logit_scale / softcap) / temperature`` is exact.
    """
    if spec is None:
        return hidden_states, bias, temperature, None

    scale = spec.logit_scale
    softcap = spec.softcap
    if softcap is None:
        effective_temperature = temperature / scale if scale != 1.0 else temperature
        return hidden_states, bias, effective_temperature, None

    if scale != 1.0:
        hidden_states = hidden_states * scale
        if bias is not None:
            bias = bias * scale
    return hidden_states, bias, temperature, softcap


__all__ = [
    "LMHeadPostprocessSpec",
    "prepare_lce_inputs",
    "resolve_hf_lm_head_postprocess",
    "resolve_megatron_lm_head_postprocess",
    "resolve_megatron_output_bias",
    "validate_fused_backend_for_head",
    "validate_hf_lm_head_module",
]
