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
"""Fused LM-head forward and backend patching for HF and VeOmni models.

Computes token log-probs (plus optional top-k log-probs) and entropy directly
from ``hidden_states`` and ``lm_head.weight`` via ``linear_cross_entropy``
(``triton``, ``liger``, or ``tilelang``) without materializing full
``[batch, seq, vocab]`` logits.

Patches provided in this module:
- FSDP2 head lifecycle (``fused_lm_head_forward``): registers a dedicated
  ``_verl_fused_forward`` entry point on FSDP2-wrapped ``lm_head`` modules via
  ``register_fsdp_forward_method`` so untied heads still unshard, apply mixed
  precision/offload, and run backward hooks normally while plain
  ``lm_head(hidden_states)`` continues to return logits.
- HF CausalLM/VLM patch (``patch_forward_with_backends``): replaces
  ``model.forward`` on the instance with ``fused_causal_lm_forward`` for
  standard HF ``self.model`` + ``self.lm_head`` models. Handles pre-rolled
  ``shift_labels`` (e.g. FSDP + Ulysses SP), VLM fallback label slicing, and
  returns ``CausalLMOutputForPPO``.
- VeOmni patch (``patch_veomni_forward_with_backends``): preserves VeOmni's
  native ``forward`` and model-specific outputs, overriding ``model.loss_function``
  to route ``hidden_states`` through ``compute_fused_log_probs_and_entropy`` and
  adding a thin ``forward`` wrapper that promotes ``fused_linear_aux.topk_log_probs``
  to ``output.topk_log_probs``.
"""

from functools import wraps
from types import MethodType, SimpleNamespace
from typing import Optional, Union

import torch
import torch.nn as nn
from transformers.cache_utils import Cache
from transformers.modeling_utils import PreTrainedModel

from verl.utils.model import CausalLMOutputForPPO

try:
    from torch.distributed.fsdp import FSDPModule, register_fsdp_forward_method
except ImportError:
    from torch.distributed._composable.fsdp import FSDPModule, register_fsdp_forward_method

SUPPORTED_FUSED_BACKENDS = ("triton", "liger", "tilelang")


def resolve_and_validate_fused_backend(fused_kernels_backend: Optional[str]) -> str:
    if fused_kernels_backend in (None, "auto"):
        from verl.workers.config.model import resolve_fused_kernel_backend

        fused_kernels_backend = resolve_fused_kernel_backend(fused_kernels_backend)
    if fused_kernels_backend not in SUPPORTED_FUSED_BACKENDS:
        raise ValueError(
            f"Unsupported fused_kernels_backend: {fused_kernels_backend}. Choose 'triton', 'liger', or 'tilelang'."
        )
    return fused_kernels_backend


def _fused_forward(
    self,
    hidden_states,
    labels,
    temperature,
    backend,
):
    from verl.utils.kernel.linear_cross_entropy import linear_cross_entropy

    weight = self.weight
    device_type = hidden_states.device.type
    try:
        autocast_enabled = torch.is_autocast_enabled(device_type)
    except RuntimeError:
        autocast_enabled = False
    target_dtype = torch.get_autocast_dtype(device_type) if autocast_enabled else weight.dtype
    hidden_states = hidden_states.to(target_dtype)
    weight = weight.to(target_dtype)
    return linear_cross_entropy(hidden_states, weight, labels, temperature, "none", impl_backend=backend)


def fused_lm_head_forward(
    lm_head,
    hidden_states,
    labels,
    temperature,
    backend,
):
    """Run fused projection inside the head's FSDP2 forward/backward lifecycle.

    Reading a separately sharded head's weight from its parent bypasses
    unsharding, mixed precision, offload and backward bookkeeping. Register a
    separate entry point so ordinary ``lm_head(hidden_states)`` still returns
    logits and the head keeps its own FSDP communication group.
    """
    args = (hidden_states, labels, temperature, backend)
    if isinstance(lm_head, FSDPModule):
        if not hasattr(lm_head, "_verl_fused_forward"):
            lm_head._verl_fused_forward = MethodType(_fused_forward, lm_head)
            register_fsdp_forward_method(lm_head, "_verl_fused_forward")
        return lm_head._verl_fused_forward(*args)
    return _fused_forward(lm_head, *args)


def compute_fused_log_probs_and_entropy(
    lm_head,
    hidden_states: torch.Tensor,
    target_labels: torch.LongTensor,
    temperature: float,
    backend: str,
    topk_labels: Optional[torch.LongTensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    kernel_labels = target_labels
    if topk_labels is not None:
        if topk_labels.shape[:-1] != target_labels.shape:
            raise ValueError("topk_labels must have target_labels.shape as its leading dimensions")
        kernel_labels = torch.cat((target_labels.unsqueeze(-1), topk_labels), dim=-1)

    all_log_probs, entropy = fused_lm_head_forward(
        lm_head,
        hidden_states,
        kernel_labels,
        temperature,
        backend,
    )
    log_probs = all_log_probs[..., 0] if topk_labels is not None else all_log_probs
    topk_log_probs = all_log_probs[..., 1:] if topk_labels is not None else None
    return log_probs, topk_log_probs, entropy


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

    from verl.utils.ulysses import get_ulysses_sequence_parallel_world_size, ulysses_pad_and_slice_inputs

    ulysses_sequence_parallel_size = get_ulysses_sequence_parallel_world_size()
    if (
        shift_labels is None
        and ulysses_sequence_parallel_size > 1
        and rolled_labels.shape[-1] != hidden_states.shape[-2]
    ):
        rolled_labels, _, _ = ulysses_pad_and_slice_inputs(
            rolled_labels, position_ids_rmpad=None, sp_size=ulysses_sequence_parallel_size
        )

    log_probs, topk_log_probs, entropy = compute_fused_log_probs_and_entropy(
        self.lm_head,
        hidden_states,
        rolled_labels,
        temperature,
        getattr(self, "_verl_fused_kernels_backend", "triton"),
        topk_labels=topk_labels,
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

    model._verl_fused_kernels_backend = fused_kernels_backend
    model.forward = MethodType(fused_causal_lm_forward, model)
    print(f"Using {fused_kernels_backend.capitalize()} backend for fused kernels in {model.__class__.__name__}")


def _resolve_veomni_lm_head(model: nn.Module) -> Optional[nn.Module]:
    get_output_embeddings = getattr(model, "get_output_embeddings", None)
    lm_head = get_output_embeddings() if callable(get_output_embeddings) else None
    if lm_head is None:
        lm_head = getattr(model, "lm_head", None)
    return lm_head if isinstance(lm_head, nn.Module) else None


def patch_veomni_forward_with_backends(
    model: PreTrainedModel,
    use_fused_kernels: bool = False,
    fused_kernels_backend: Optional[str] = None,
):
    """Route VeOmni's fused output head through verl's fused-linear backends.

    VeOmni model forwards already expose a loss-function hook and preserve
    model-specific outputs, so replacing that hook is safer than replacing the
    full forward with an HF adapter. The small forward wrapper only promotes
    the auxiliary top-k result to the common ``output.topk_log_probs`` field.
    """
    if not use_fused_kernels:
        return
    fused_kernels_backend = resolve_and_validate_fused_backend(fused_kernels_backend)
    if getattr(model, "_verl_veomni_fused_linear_patched", False):
        return

    def fused_loss_function(
        logits=None,
        labels=None,
        vocab_size=None,
        num_items_in_batch=None,
        ignore_index=-100,
        shift_labels=None,
        **kwargs,
    ):
        assert kwargs.pop("return_log_probs", False), "return_log_probs must be True"

        hidden_states = kwargs.pop("hidden_states", None)
        kwargs.pop("weights", None)
        topk_labels = kwargs.pop("topk_labels", None)
        temperature = kwargs.pop("temperature", 1.0)
        lm_head = _resolve_veomni_lm_head(model)
        if hidden_states is None or lm_head is None:
            raise ValueError("VeOmni fused log-prob computation requires hidden_states and an output head module")

        if shift_labels is not None:
            target_labels = shift_labels
        elif labels is not None:
            target_labels = torch.roll(labels, shifts=-1, dims=-1)
        else:
            raise ValueError("VeOmni fused log-prob computation requires labels or shift_labels")

        log_probs, topk_log_probs, entropy = compute_fused_log_probs_and_entropy(
            lm_head,
            hidden_states,
            target_labels,
            temperature,
            fused_kernels_backend,
            topk_labels=topk_labels,
        )

        auxiliary_output = SimpleNamespace(
            log_probs=log_probs,
            topk_log_probs=topk_log_probs,
            entropy=entropy,
        )
        return None, None, auxiliary_output

    original_forward = model.forward

    @wraps(original_forward)
    def forward_with_fused_linear(*args, **kwargs):
        output = original_forward(*args, **kwargs)
        auxiliary_output = getattr(output, "fused_linear_aux", None)
        if auxiliary_output is not None and auxiliary_output.topk_log_probs is not None:
            output.topk_log_probs = auxiliary_output.topk_log_probs
        return output

    model.loss_function = fused_loss_function
    model.forward = forward_with_fused_linear
    model._verl_veomni_fused_linear_patched = True
