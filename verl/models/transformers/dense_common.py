# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

from dataclasses import dataclass
from typing import Optional, Union

import torch
from torch.distributed.tensor import DTensor, Partial
from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast


@dataclass
class CausalLMOutputForPPO(CausalLMOutputWithPast):
    log_probs: Optional[torch.FloatTensor] = None
    topk_log_probs: Optional[torch.FloatTensor] = None
    entropy: Optional[torch.FloatTensor] = None


def prepare_fused_lm_head_inputs(
    hidden_states: torch.Tensor,
    vocab_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unwrap FSDP2 DTensor lm_head weights and align device/dtype with hidden_states."""
    if isinstance(vocab_weights, DTensor):
        if vocab_weights.device != hidden_states.device:
            vocab_weights = vocab_weights.to(device=hidden_states.device)
        vocab_weights = vocab_weights.full_tensor(grad_placements=[Partial("avg")] * vocab_weights.device_mesh.ndim)
    elif vocab_weights.device != hidden_states.device:
        vocab_weights = vocab_weights.to(device=hidden_states.device)

    device_type = hidden_states.device.type
    try:
        autocast_enabled = torch.is_autocast_enabled(device_type)
    except RuntimeError:
        autocast_enabled = False

    if autocast_enabled:
        target_dtype = torch.get_autocast_dtype(device_type)
        if hidden_states.dtype != target_dtype:
            hidden_states = hidden_states.to(dtype=target_dtype)
        if vocab_weights.dtype != target_dtype:
            vocab_weights = vocab_weights.to(dtype=target_dtype)
    elif hidden_states.dtype != vocab_weights.dtype:
        low_prec_dtypes = (torch.float16, torch.bfloat16)
        if hidden_states.dtype == torch.float32 and vocab_weights.dtype in low_prec_dtypes:
            target_dtype = vocab_weights.dtype
        elif vocab_weights.dtype == torch.float32 and hidden_states.dtype in low_prec_dtypes:
            target_dtype = hidden_states.dtype
        else:
            target_dtype = hidden_states.dtype
        if hidden_states.dtype != target_dtype:
            hidden_states = hidden_states.to(dtype=target_dtype)
        if vocab_weights.dtype != target_dtype:
            vocab_weights = vocab_weights.to(dtype=target_dtype)

    return hidden_states, vocab_weights


def get_final_logit_softcapping(config) -> Optional[float]:
    """Return positive ``final_logit_softcapping`` from a model or nested text config."""
    if config is None:
        return None
    text_config = (
        config.get_text_config() if hasattr(config, "get_text_config") else getattr(config, "text_config", config)
    )
    softcap = getattr(text_config, "final_logit_softcapping", None)
    if softcap is None and text_config is not config:
        softcap = getattr(config, "final_logit_softcapping", None)
    if softcap is None:
        return None
    softcap = float(softcap)
    if softcap <= 0.0:
        raise ValueError(f"final_logit_softcapping must be positive when set, got {softcap}")
    return softcap


def forward_base_model(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs,
) -> CausalLMOutputWithPast:
    r"""
    Generic base-model forward for standard HF v5 architectures (`self.model` + `self.lm_head`),
    forwarding multimodal and custom keyword arguments (e.g., `pixel_values`, `image_grid_thw`,
    `cu_seqlens`) through to `self.model`.
    """

    output_attentions = (
        output_attentions if output_attentions is not None else getattr(self.config, "output_attentions", False)
    )
    output_hidden_states = (
        output_hidden_states
        if output_hidden_states is not None
        else getattr(self.config, "output_hidden_states", False)
    )

    # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=return_dict,
        cache_position=cache_position,
        **kwargs,
    )

    return outputs


def _resolve_return_dict(config, return_dict: Optional[bool]) -> bool:
    if return_dict is not None:
        return return_dict
    if hasattr(config, "return_dict"):
        return config.return_dict
    return getattr(config, "use_return_dict", True)


def forward_with_torch_backend(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Union["Cache", list[torch.FloatTensor]]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
    logits_to_keep: int | torch.Tensor = 0,
    temperature: float = 1.0,
    shift_labels: Optional[torch.LongTensor] = None,
    topk_labels: Optional[torch.LongTensor] = None,
    **loss_kwargs,
) -> tuple | CausalLMOutputForPPO:
    from verl.utils.experimental.torch_functional import FusedLinearForPPO

    return_dict = _resolve_return_dict(self.config, return_dict)
    if not return_dict:
        raise NotImplementedError("forward_with_torch_backend has to return_dict")

    outputs = forward_base_model(
        self,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=return_dict,
        cache_position=cache_position,
        **loss_kwargs,
    )

    hidden_states = outputs[0]

    # Loss calculations.
    # When the engine has already prepared globally-rolled labels (e.g. the FSDP
    # path under Ulysses SP, see issue #6068), it passes them as `shift_labels`
    # so we don't redo `torch.roll` on a sequence-parallel-sliced shard.
    if shift_labels is not None:
        rolled_labels = shift_labels
    elif labels is not None:
        rolled_labels = torch.roll(labels, shifts=-1, dims=-1)
    elif input_ids is not None:
        rolled_labels = torch.roll(input_ids, shifts=-1, dims=-1)
    else:
        raise RuntimeError("To use forward_with_torch_backend, either labels or input_ids must be provided.")

    softcap = get_final_logit_softcapping(getattr(self, "config", None))
    if softcap is not None and topk_labels is not None:
        raise NotImplementedError(
            "final_logit_softcapping is not supported with topk_labels in fused linear cross-entropy."
        )

    hidden_states, vocab_weights = prepare_fused_lm_head_inputs(hidden_states, self.lm_head.weight)

    if topk_labels is not None:
        from verl.utils.kernel.linear_cross_entropy import linear_cross_entropy

        if topk_labels.shape[:-1] != rolled_labels.shape:
            raise ValueError("topk_labels must have rolled_labels.shape as its leading dimensions")
        kernel_labels = torch.cat((rolled_labels.unsqueeze(-1), topk_labels), dim=-1)
        all_log_probs, entropy = linear_cross_entropy(
            hidden_states,
            vocab_weights,
            kernel_labels,
            temperature,
            "none",
            impl_backend=getattr(self, "_verl_fused_kernels_backend", "torch"),
        )
        return CausalLMOutputForPPO(
            log_probs=all_log_probs[..., 0],
            topk_log_probs=all_log_probs[..., 1:],
            entropy=entropy,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    fused_linear_for_ppo = FusedLinearForPPO(impl_backend=getattr(self, "_verl_fused_kernels_backend", "torch"))
    fused_kwargs = {"softcap": softcap} if softcap is not None else {}
    log_probs, entropy = fused_linear_for_ppo.forward(
        hidden_states=hidden_states,
        vocab_weights=vocab_weights,
        input_ids=rolled_labels,
        temperature=temperature,
        **fused_kwargs,
    )

    return CausalLMOutputForPPO(
        log_probs=log_probs,
        entropy=entropy,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
    )


def forward_with_triton_backend(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Union["Cache", list[torch.FloatTensor]]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
    logits_to_keep: int | torch.Tensor = 0,
    temperature: float = 1.0,
    shift_labels: Optional[torch.LongTensor] = None,
    topk_labels: Optional[torch.LongTensor] = None,
    **loss_kwargs,
) -> tuple | CausalLMOutputForPPO:
    from verl.utils.kernel.linear_cross_entropy import linear_cross_entropy

    return_dict = _resolve_return_dict(self.config, return_dict)
    if not return_dict:
        raise NotImplementedError("forward_with_triton_backend has to return_dict")

    outputs = forward_base_model(
        self,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=return_dict,
        cache_position=cache_position,
        **loss_kwargs,
    )

    hidden_states = outputs[0]

    # Loss calculations. See `forward_with_torch_backend` for why `shift_labels`
    # takes precedence over local `torch.roll` (issue #6068).
    if shift_labels is not None:
        rolled_labels = shift_labels
    elif labels is not None:
        rolled_labels = torch.roll(labels, shifts=-1, dims=-1)
    elif input_ids is not None:
        rolled_labels = torch.roll(input_ids, shifts=-1, dims=-1)
    else:
        raise RuntimeError("To use forward_with_triton_backend, either labels or input_ids must be provided.")

    softcap = get_final_logit_softcapping(getattr(self, "config", None))
    if softcap is not None and topk_labels is not None:
        raise NotImplementedError(
            "final_logit_softcapping is not supported with topk_labels in fused linear cross-entropy."
        )

    hidden_states, vocab_weights = prepare_fused_lm_head_inputs(hidden_states, self.lm_head.weight)
    if softcap is not None:
        from verl.utils.experimental.torch_functional import FusedLinearForPPO

        fused_linear_for_ppo = FusedLinearForPPO(impl_backend="torch")
        log_probs, entropy = fused_linear_for_ppo.forward(
            hidden_states=hidden_states,
            vocab_weights=vocab_weights,
            input_ids=rolled_labels,
            temperature=temperature,
            softcap=softcap,
        )
        return CausalLMOutputForPPO(
            log_probs=log_probs,
            topk_log_probs=None,
            entropy=entropy,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
    kernel_labels = rolled_labels
    if topk_labels is not None:
        if topk_labels.shape[:-1] != rolled_labels.shape:
            raise ValueError("topk_labels must have rolled_labels.shape as its leading dimensions")
        kernel_labels = torch.cat((rolled_labels.unsqueeze(-1), topk_labels), dim=-1)
    all_log_probs, entropy = linear_cross_entropy(
        hidden_states,
        vocab_weights,
        kernel_labels,
        temperature,
        "none",
        impl_backend=getattr(self, "_verl_fused_kernels_backend", "triton"),
    )
    log_probs = all_log_probs[..., 0] if topk_labels is not None else all_log_probs
    topk_log_probs = all_log_probs[..., 1:] if topk_labels is not None else None

    return CausalLMOutputForPPO(
        log_probs=log_probs,
        topk_log_probs=topk_log_probs,
        entropy=entropy,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
    )
