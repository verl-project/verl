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


_QWEN4_RL_ALIGNMENT = __import__("os").environ.get("QWEN4_RL_ALIGNMENT") == "1"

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


if _QWEN4_RL_ALIGNMENT:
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
        calculate_entropy: bool = True,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Unified engine entry point for model-agnostic ``linear_cross_entropy`` execution."""
        validate_fused_backend_for_head(backend, has_bias=bias is not None, spec=head_spec)
        effective_temperature, effective_softcap = resolve_effective_lce_params(temperature, head_spec)
        if topk_labels is not None or bias is not None or effective_temperature != 1.0 or effective_softcap is not None:
            raise ValueError("Qwen4 aligned scoring requires unit temperature and no top-k labels, bias or softcap")
        log_probs, entropy = Qwen4TokenScore.apply(hidden_states, weight, target_labels, calculate_entropy)
        return log_probs, None, entropy
else:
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


if _QWEN4_RL_ALIGNMENT:
    def _fsdp_lm_head_fused_forward(
        self,
        hidden_states: torch.Tensor,
        target_labels: torch.LongTensor,
        temperature: float,
        backend: str,
        topk_labels: Optional[torch.LongTensor] = None,
        head_spec: Optional[LMHeadPostprocessSpec] = None,
        calculate_entropy: bool = True,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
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
            calculate_entropy=calculate_entropy,
        )
else:
    def _fsdp_lm_head_fused_forward(
        self,
        hidden_states: torch.Tensor,
        target_labels: torch.LongTensor,
        temperature: float,
        backend: str,
        topk_labels: Optional[torch.LongTensor] = None,
        head_spec: Optional[LMHeadPostprocessSpec] = None,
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
        )


if _QWEN4_RL_ALIGNMENT:
    def fused_lm_head_forward(
        lm_head,
        hidden_states: torch.Tensor,
        target_labels: torch.LongTensor,
        temperature: float,
        backend: str,
        *,
        topk_labels: Optional[torch.LongTensor] = None,
        head_spec: Optional[LMHeadPostprocessSpec] = None,
        calculate_entropy: bool = True,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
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
        args = (hidden_states, target_labels, temperature, backend, topk_labels, head_spec, calculate_entropy)
        if isinstance(lm_head, FSDPModule):
            if not hasattr(lm_head, "_verl_fused_forward"):
                lm_head._verl_fused_forward = MethodType(_fsdp_lm_head_fused_forward, lm_head)
                register_fsdp_forward_method(lm_head, "_verl_fused_forward")
            return lm_head._verl_fused_forward(*args)
        return _fsdp_lm_head_fused_forward(lm_head, *args)
else:
    def fused_lm_head_forward(
        lm_head,
        hidden_states: torch.Tensor,
        target_labels: torch.LongTensor,
        temperature: float,
        backend: str,
        *,
        topk_labels: Optional[torch.LongTensor] = None,
        head_spec: Optional[LMHeadPostprocessSpec] = None,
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
        args = (hidden_states, target_labels, temperature, backend, topk_labels, head_spec)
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


if _QWEN4_RL_ALIGNMENT:
    import torch.nn.functional as F

    # Derived from the same Qwen4 config.json as the matching rollout.
    QWEN4_EXCLUDED = (248056, 248057)

    def _mask_qwen4_logits(logits):
        for token_id in QWEN4_EXCLUDED:
            logits[:, token_id] = -float("inf")
        return logits

    class Qwen4TokenScore(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, labels, calculate_entropy=True):
            from vllm_ascend.worker.v2.sample.logprob import compute_token_logprobs

            assert w.dtype == x.dtype == torch.bfloat16
            h = x.reshape(-1, x.size(-1))
            ids = labels.reshape(-1, 1).long()
            assert len(h) == len(ids)
            ctx.save_for_backward(x, w, ids)
            ctx.set_materialize_grads(False)
            vals = []
            entropy = []
            with torch.autocast("npu", enabled=False):
                for a, b in zip(h.split(256), ids.split(256), strict=True):
                    logits = _mask_qwen4_logits(F.linear(a, w))
                    valid = (b >= 0) & (b < w.size(0))
                    lp = compute_token_logprobs(logits, b.masked_fill(~valid, 0)).masked_fill(~valid, 0)
                    vals.append(lp.flatten())
                    if calculate_entropy:
                        lf = logits.float()
                        p = lf.softmax(-1)
                        entropy.append(
                            torch.logsumexp(lf, -1) - (p * lf.masked_fill(lf.isneginf(), 0)).sum(-1)
                        )
            ent = torch.cat(entropy).view_as(labels) if calculate_entropy else None
            return torch.cat(vals).view_as(labels), ent

        @staticmethod
        def backward(ctx, dlog, dent):
            x, w, ids = ctx.saved_tensors
            h = x.reshape(-1, x.size(-1))
            dx = torch.empty_like(h)
            dw = torch.zeros_like(w, dtype=torch.float32)
            with torch.autocast("npu", enabled=False):
                for i in range(0, len(h), 128):
                    sl = slice(i, i + 128)
                    z = _mask_qwen4_logits(F.linear(h[sl], w)).float()
                    p = z.softmax(-1)
                    b = ids[sl]
                    dz = torch.zeros_like(p)
                    if dlog is not None:
                        valid = (b >= 0) & (b < w.size(0))
                        s = dlog.reshape(-1, 1)[sl].float().masked_fill(~valid, 0)
                        dz.scatter_(1, b.masked_fill(~valid, 0), s)
                        dz.sub_(s * p)
                    if dent is not None:
                        z = z.masked_fill(z.isneginf(), 0)
                        dz.add_(dent.reshape(-1, 1)[sl].float() * p * ((p * z).sum(-1, keepdim=True) - z))

                    for token_id in QWEN4_EXCLUDED:
                        dz[:, token_id] = 0
                    grad_logits = dz.bfloat16()
                    dx[sl] = grad_logits @ w
                    dw.add_(torch.mm(grad_logits.t(), h[sl], out_dtype=torch.float32))
            gradients = (dx.view_as(x), dw.to(w.dtype), None, None)
            return gradients[: len(ctx.needs_input_grad)]
