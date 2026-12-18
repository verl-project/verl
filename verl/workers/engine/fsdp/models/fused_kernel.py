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
"""Fused LM-head forward patching for HF/FSDP models.

Delegates FSDP2 head lifecycle hooks, LM-head postprocess specs, and backend
validation to :mod:`verl.workers.engine.fused_lm_head` and patches standard HF
``self.model`` + ``self.lm_head`` instances via ``patch_forward_with_backends``.
"""

from types import MethodType
from typing import Optional, Union

import torch
from transformers.cache_utils import Cache
from transformers.modeling_utils import PreTrainedModel

from verl.utils.tensor.model import CausalLMOutputForPPO
from verl.workers.engine.fused_lm_head import (
    SUPPORTED_FUSED_BACKENDS,
    fused_lm_head_forward,
    resolve_and_validate_fused_backend,
    resolve_hf_lm_head_postprocess,
    validate_fused_backend_for_head,
)



_QWEN4_RL_ALIGNMENT = __import__("os").environ.get("QWEN4_RL_ALIGNMENT") == "1"

if _QWEN4_RL_ALIGNMENT:
    def fused_causal_lm_forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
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
        calculate_entropy: bool = True,
        **kwargs,
    ) -> tuple | CausalLMOutputForPPO:
        """Run causal LM forward with fused LM-head log-prob and entropy computation.

    Executes the backbone ``self.model`` to obtain hidden states, prepares shifted
    labels (respecting pre-rolled ``shift_labels`` and Ulysses sequence-parallel
    slicing), and delegates fused linear cross-entropy to ``fused_lm_head_forward``
    without materializing full vocabulary logits.

    Args:
        self: Standard HuggingFace ``PreTrainedModel`` with ``model`` and ``lm_head``.
        input_ids: Input token IDs.
        attention_mask: Attention mask forwarded to ``self.model``.
        position_ids: Position IDs forwarded to ``self.model``.
        past_key_values: Optional KV cache forwarded to ``self.model``.
        inputs_embeds: Optional input embeddings forwarded to ``self.model``.
        labels: Unshifted target token IDs (rolled by ``-1`` when ``shift_labels`` is None).
        use_cache: Whether to return KV cache from ``self.model``.
        output_attentions: Whether to return attention weights.
        output_hidden_states: Whether to return intermediate hidden states.
        return_dict: Must evaluate to ``True``; tuple return is not supported.
        cache_position: Optional cache positions forwarded to ``self.model``.
        logits_to_keep: Kept for HuggingFace forward signature compatibility.
        temperature: Softmax temperature applied inside the fused LM-head kernel.
        shift_labels: Optional pre-shifted target labels (e.g. globally rolled under Ulysses SP).
        topk_labels: Optional top-k token IDs for computing top-k log probabilities.
        **kwargs: Additional keyword arguments forwarded to ``self.model``.

    Returns:
        CausalLMOutputForPPO containing ``log_probs``, ``topk_log_probs``, ``entropy``,
        and optional backbone outputs (``past_key_values``, ``hidden_states``, ``attentions``).
    """
        return_dict = (
            return_dict
            if return_dict is not None
            else getattr(self.config, "return_dict", getattr(self.config, "use_return_dict", True))
        )
        if not return_dict:
            raise NotImplementedError("fused_causal_lm_forward has to return_dict")

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=(
                output_attentions if output_attentions is not None else getattr(self.config, "output_attentions", False)
            ),
            output_hidden_states=(
                output_hidden_states
                if output_hidden_states is not None
                else getattr(self.config, "output_hidden_states", False)
            ),
            return_dict=return_dict,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs[0]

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
            raise RuntimeError("To use fused_causal_lm_forward, either labels or input_ids must be provided.")

        from verl.workers.engine.fsdp.utils.ulysses import (
            get_ulysses_sequence_parallel_world_size,
            ulysses_pad_and_slice_inputs,
        )

        ulysses_sequence_parallel_size = get_ulysses_sequence_parallel_world_size()
        if (
            shift_labels is None
            and ulysses_sequence_parallel_size > 1
            and rolled_labels.shape[-1] != hidden_states.shape[-2]
        ):
            rolled_labels, _, _ = ulysses_pad_and_slice_inputs(
                rolled_labels, position_ids_rmpad=None, sp_size=ulysses_sequence_parallel_size
            )

        log_probs, topk_log_probs, entropy = fused_lm_head_forward(
            self.lm_head,
            hidden_states,
            rolled_labels,
            temperature,
            getattr(self, "_verl_fused_kernels_backend", "triton"),
            topk_labels=topk_labels,
            head_spec=getattr(self, "_verl_lm_head_spec", None),
            calculate_entropy=calculate_entropy,
        )

        return CausalLMOutputForPPO(
            log_probs=log_probs,
            topk_log_probs=topk_log_probs,
            entropy=entropy,
            past_key_values=getattr(outputs, "past_key_values", None),
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
        )
else:
    def fused_causal_lm_forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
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
        **kwargs,
    ) -> tuple | CausalLMOutputForPPO:
        """Run causal LM forward with fused LM-head log-prob and entropy computation.

    Executes the backbone ``self.model`` to obtain hidden states, prepares shifted
    labels (respecting pre-rolled ``shift_labels`` and Ulysses sequence-parallel
    slicing), and delegates fused linear cross-entropy to ``fused_lm_head_forward``
    without materializing full vocabulary logits.

    Args:
        self: Standard HuggingFace ``PreTrainedModel`` with ``model`` and ``lm_head``.
        input_ids: Input token IDs.
        attention_mask: Attention mask forwarded to ``self.model``.
        position_ids: Position IDs forwarded to ``self.model``.
        past_key_values: Optional KV cache forwarded to ``self.model``.
        inputs_embeds: Optional input embeddings forwarded to ``self.model``.
        labels: Unshifted target token IDs (rolled by ``-1`` when ``shift_labels`` is None).
        use_cache: Whether to return KV cache from ``self.model``.
        output_attentions: Whether to return attention weights.
        output_hidden_states: Whether to return intermediate hidden states.
        return_dict: Must evaluate to ``True``; tuple return is not supported.
        cache_position: Optional cache positions forwarded to ``self.model``.
        logits_to_keep: Kept for HuggingFace forward signature compatibility.
        temperature: Softmax temperature applied inside the fused LM-head kernel.
        shift_labels: Optional pre-shifted target labels (e.g. globally rolled under Ulysses SP).
        topk_labels: Optional top-k token IDs for computing top-k log probabilities.
        **kwargs: Additional keyword arguments forwarded to ``self.model``.

    Returns:
        CausalLMOutputForPPO containing ``log_probs``, ``topk_log_probs``, ``entropy``,
        and optional backbone outputs (``past_key_values``, ``hidden_states``, ``attentions``).
    """
        return_dict = (
            return_dict
            if return_dict is not None
            else getattr(self.config, "return_dict", getattr(self.config, "use_return_dict", True))
        )
        if not return_dict:
            raise NotImplementedError("fused_causal_lm_forward has to return_dict")

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=(
                output_attentions if output_attentions is not None else getattr(self.config, "output_attentions", False)
            ),
            output_hidden_states=(
                output_hidden_states
                if output_hidden_states is not None
                else getattr(self.config, "output_hidden_states", False)
            ),
            return_dict=return_dict,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs[0]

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
            raise RuntimeError("To use fused_causal_lm_forward, either labels or input_ids must be provided.")

        from verl.workers.engine.fsdp.utils.ulysses import (
            get_ulysses_sequence_parallel_world_size,
            ulysses_pad_and_slice_inputs,
        )

        ulysses_sequence_parallel_size = get_ulysses_sequence_parallel_world_size()
        if (
            shift_labels is None
            and ulysses_sequence_parallel_size > 1
            and rolled_labels.shape[-1] != hidden_states.shape[-2]
        ):
            rolled_labels, _, _ = ulysses_pad_and_slice_inputs(
                rolled_labels, position_ids_rmpad=None, sp_size=ulysses_sequence_parallel_size
            )

        log_probs, topk_log_probs, entropy = fused_lm_head_forward(
            self.lm_head,
            hidden_states,
            rolled_labels,
            temperature,
            getattr(self, "_verl_fused_kernels_backend", "triton"),
            topk_labels=topk_labels,
            head_spec=getattr(self, "_verl_lm_head_spec", None),
        )

        return CausalLMOutputForPPO(
            log_probs=log_probs,
            topk_log_probs=topk_log_probs,
            entropy=entropy,
            past_key_values=getattr(outputs, "past_key_values", None),
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
        )


def patch_forward_with_backends(
    model: PreTrainedModel,
    use_fused_kernels: bool = False,
    fused_kernels_backend: Optional[str] = None,
):
    """Replace standard HF model ``forward`` with fused LM-head execution."""
    if not use_fused_kernels:
        print(f"Skipping monkey patch for {model.__class__.__name__} as use_fused_kernels is {use_fused_kernels}")
        return

    fused_kernels_backend = resolve_and_validate_fused_backend(fused_kernels_backend)

    if not (hasattr(model, "model") and hasattr(model, "lm_head")):
        raise NotImplementedError(
            f"Fused kernels are not supported for {model.__class__.__name__}: "
            "expected standard HF (`self.model` + `self.lm_head`) architecture. "
            "Set `use_fused_kernels=False`."
        )

    head_spec = resolve_hf_lm_head_postprocess(model)
    validate_fused_backend_for_head(
        fused_kernels_backend,
        has_bias=getattr(model.lm_head, "bias", None) is not None,
        spec=head_spec,
    )

    model._verl_lm_head_spec = head_spec
    model._verl_fused_kernels_backend = fused_kernels_backend
    model.forward = MethodType(fused_causal_lm_forward, model)
    print(f"Using {fused_kernels_backend.capitalize()} backend for fused kernels in {model.__class__.__name__}")


__all__ = [
    "SUPPORTED_FUSED_BACKENDS",
    "fused_causal_lm_forward",
    "fused_lm_head_forward",
    "patch_forward_with_backends",
    "resolve_and_validate_fused_backend",
]
