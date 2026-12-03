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
"""Fused LM-head forward patching for VeOmni models."""

from functools import wraps
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn as nn
from transformers.modeling_utils import PreTrainedModel

from verl.workers.engine.fsdp.models.fused_kernel import (
    compute_fused_log_probs_and_entropy,
    resolve_and_validate_fused_backend,
)
from verl.workers.kernel.linear_cross_entropy.head_spec import (
    resolve_hf_lm_head_postprocess,
    validate_fused_backend_for_head,
)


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

    head_spec = resolve_hf_lm_head_postprocess(model)
    initial_lm_head = _resolve_veomni_lm_head(model)
    has_bias = initial_lm_head is not None and getattr(initial_lm_head, "bias", None) is not None
    validate_fused_backend_for_head(fused_kernels_backend, has_bias=has_bias, spec=head_spec)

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
        assert hidden_states is not None, "hidden_states must be provided"
        kwargs.pop("weights", None)
        topk_labels = kwargs.pop("topk_labels", None)
        temperature = kwargs.pop("temperature", 1.0)
        lm_head = _resolve_veomni_lm_head(model)
        if lm_head is None:
            raise ValueError("VeOmni fused log-prob computation requires an output head module")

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
            head_spec=head_spec,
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
