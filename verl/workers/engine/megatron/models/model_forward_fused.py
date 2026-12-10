# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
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

import inspect
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

import megatron.core as mcore
import torch
from megatron.core import parallel_state
from megatron.core.config_logger import has_config_logger_enabled, log_config_to_disk
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.models.gpt.gpt_model import GPTModel

try:
    # HybridModel does not inherit GPTModel. Only builds whose forward takes
    # output_processor can run fused forward: it has no _preprocess for the legacy patch.
    from megatron.core.models.hybrid.hybrid_model import HybridModel
except ImportError:
    HybridModel = None  # older Megatron builds without the hybrid model
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
)
from megatron.core.utils import deprecate_inference_params
from packaging import version
from torch import Tensor

from verl.utils.tensor.model import CausalLMOutputForPPO
from verl.workers.engine.fused_lm_head import (
    LMHeadPostprocessSpec,
    fused_linear_cross_entropy_forward,
    resolve_and_validate_fused_backend,
    resolve_megatron_lm_head_postprocess,
    resolve_megatron_output_bias,
    validate_fused_backend_for_head,
)
from verl.workers.engine.megatron.models.util import (
    get_thd_min_local_rows,
    get_thd_quant_align_size,
    language_model_forward_kwargs,
    prepare_deepseek_v41_thd_images,
    preprocess_thd_engine,
    preprocess_thd_full_stream,
    preprocess_vlm_thd_engine,
    takes_full_packed_thd_vlm_inputs,
)
from verl.workers.engine.megatron.utils.megatron_utils import unwrap_model
from verl.workers.kernel.linear_cross_entropy import linear_cross_entropy

from .util import postprocess_thd_engine

_FUSED_FORWARD_MODE_ATTR = "_verl_fused_forward_mode"
_FUSED_IMPL_BACKEND_ATTR = "_verl_fused_impl_backend"
_FUSED_LM_HEAD_SPEC_ATTR = "_verl_fused_lm_head_spec"
_HOOK_MODE = "hook"
# The wrapper forwards only Megatron-Core's own arguments; its inner language model takes the hook.
_LANGUAGE_MODEL_HOOK_MODE = "language_model_hook"
_LEGACY_MODE = "legacy"
_FUSED_FORWARD_MODES = (_HOOK_MODE, _LANGUAGE_MODEL_HOOK_MODE, _LEGACY_MODE)


def _supports_output_processor_hook(patching_model: torch.nn.Module) -> bool:
    """Check whether the model supports Megatron's native output-processor hook.

    The ``output_processor`` / ``output_processor_context`` contract was
    introduced in Megatron Core 0.18.0. Models without this contract fall back
    to the legacy ``forward`` monkey patch.

    TODO: Remove this check and the legacy patch once all supported Megatron
    stacks require Megatron Core 0.18.0 or newer.
    """
    parameters = inspect.signature(patching_model.forward).parameters
    return {"output_processor", "output_processor_context"}.issubset(parameters)


def _resolve_fused_forward_mode(patching_model: torch.nn.Module) -> str:
    if _supports_output_processor_hook(patching_model):
        return _HOOK_MODE
    language_model = getattr(patching_model, "language_model", None)
    if language_model is not None and _supports_output_processor_hook(language_model):
        return _LANGUAGE_MODEL_HOOK_MODE
    return _LEGACY_MODE


def _get_or_resolve_fused_forward_mode(patching_model: torch.nn.Module) -> str:
    """Resolve the fused forward mode once and cache it on the patching model."""
    mode = getattr(patching_model, _FUSED_FORWARD_MODE_ATTR, None)
    if mode is None:
        mode = _resolve_fused_forward_mode(patching_model)
        setattr(patching_model, _FUSED_FORWARD_MODE_ATTR, mode)
    return mode


def _get_fused_forward_mode(model: torch.nn.Module) -> str:
    model = unwrap_model(model)
    mode = getattr(model, _FUSED_FORWARD_MODE_ATTR, None)
    if mode is None and hasattr(model, "language_model"):
        mode = getattr(model.language_model, _FUSED_FORWARD_MODE_ATTR, None)
    return mode if mode in _FUSED_FORWARD_MODES else _LEGACY_MODE


def get_fused_impl_backend(model: torch.nn.Module) -> str:
    model = unwrap_model(model)
    backend = getattr(model, _FUSED_IMPL_BACKEND_ATTR, None)
    if backend is None and hasattr(model, "language_model"):
        backend = getattr(model.language_model, _FUSED_IMPL_BACKEND_ATTR, None)
    return backend if backend is not None else "triton"


def get_fused_lm_head_spec(model: torch.nn.Module) -> LMHeadPostprocessSpec | None:
    model = unwrap_model(model)
    if hasattr(model, "language_model"):
        model = model.language_model
    return getattr(model, _FUSED_LM_HEAD_SPEC_ATTR, None)


def _gather_fused_hidden_states(hidden_states: Tensor, sequence_parallel: bool, impl_backend: str) -> Tensor:
    if not sequence_parallel:
        # Triton and TileLang return the contribution from the local vocabulary
        # shard. Match ColumnParallelLinear's replicated-input contract by
        # reducing dHidden across TP ranks in backward.
        if impl_backend.lower() != "liger":
            return copy_to_tensor_model_parallel_region(hidden_states)
        return hidden_states

    # Liger TP-FLSCE already reduces dHidden across vocabulary shards. Its
    # sequence-parallel gather must only split that gradient in backward.
    tensor_parallel_output_grad = impl_backend.lower() != "liger"
    return gather_from_sequence_parallel_region(
        hidden_states,
        tensor_parallel_output_grad=tensor_parallel_output_grad,
    )


@dataclass
class FusedOutputProcessorContext:
    """Context passed through Megatron's native output-processor hook."""

    temperature: float
    impl_backend: str = "triton"
    topk_labels: Tensor | None = None
    head_spec: LMHeadPostprocessSpec | None = None


def _compute_megatron_fused_lce(
    *,
    hidden_states: Tensor,
    weight: Tensor,
    output_layer,
    labels: Tensor,
    topk_labels: Tensor | None,
    temperature: float,
    impl_backend: str,
    config,
    head_spec: LMHeadPostprocessSpec | None = None,
) -> tuple[Tensor, Tensor | None, Tensor]:
    bias = resolve_megatron_output_bias(output_layer)
    if head_spec is None:
        head_spec = resolve_megatron_lm_head_postprocess(output_layer=output_layer, config=config)
    validate_fused_backend_for_head(impl_backend, has_bias=bias is not None, spec=head_spec)

    hidden_states = _gather_fused_hidden_states(hidden_states, config.sequence_parallel, impl_backend)

    transpose_output = (
        hidden_states.ndim == 3 and labels.ndim == 2 and hidden_states.shape[:2] == tuple(reversed(labels.shape))
    )
    kernel_policy_labels = labels.transpose(0, 1) if transpose_output else labels
    kernel_topk_labels = topk_labels.transpose(0, 1) if transpose_output and topk_labels is not None else topk_labels

    logprobs, topk_logprobs, entropy = fused_linear_cross_entropy_forward(
        hidden_states,
        weight,
        kernel_policy_labels,
        temperature,
        impl_backend,
        bias=bias,
        topk_labels=kernel_topk_labels,
        head_spec=head_spec,
        dist_process_group=parallel_state.get_tensor_model_parallel_group(),
        kernel_fn=linear_cross_entropy,
    )
    if transpose_output:
        if logprobs.ndim >= 2:
            logprobs = logprobs.transpose(0, 1)
        if topk_logprobs is not None and topk_logprobs.ndim >= 2:
            topk_logprobs = topk_logprobs.transpose(0, 1)
        if entropy.ndim >= 2:
            entropy = entropy.transpose(0, 1)
    return logprobs, topk_logprobs, entropy


def fused_output_processor(
    *,
    hidden_states,
    output_layer,
    output_weight,
    labels,
    context,
    config,
    **_ignored,
):
    """Compute fused log probabilities and entropy at Megatron's postprocess boundary."""
    output = CausalLMOutputForPPO(
        loss=None,
        logits=None,
        past_key_values=None,
        hidden_states=hidden_states,
        attentions=None,
    )

    # Megatron passes the shared embedding as output_weight for tied models. For
    # untied models the weight lives on output_layer.
    weight = output_weight if output_weight is not None else output_layer.weight
    logprobs, topk_logprobs, entropy = _compute_megatron_fused_lce(
        hidden_states=hidden_states,
        weight=weight,
        output_layer=output_layer,
        labels=labels,
        topk_labels=context.topk_labels,
        temperature=context.temperature,
        impl_backend=context.impl_backend,
        config=config,
        head_spec=context.head_spec,
    )

    if has_config_logger_enabled(config):
        payload = OrderedDict(
            {
                "input_ids": _ignored.get("input_ids"),
                "position_ids": _ignored.get("position_ids"),
                "attention_mask": _ignored.get("attention_mask"),
                "decoder_input": _ignored.get("decoder_input"),
                "logprobs": logprobs,
                "entropy": entropy,
            }
        )
        log_config_to_disk(config, payload, prefix="input_and_logits")

    output.entropy = entropy
    output.log_probs = logprobs
    output.topk_log_probs = topk_logprobs
    return output


def _get_patching_model(model: torch.nn.Module):
    model = unwrap_model(model)
    if isinstance(model, GPTModel):
        return model

    inner = getattr(model, "language_model", model)
    if HybridModel is not None and isinstance(inner, HybridModel):
        # The hook is on the wrapper itself or on its inner HybridModel. HybridModel
        # has no _preprocess, so the legacy forward patch cannot drive it.
        if _get_or_resolve_fused_forward_mode(model) == _LEGACY_MODE:
            print(f"Model {model.__class__.__name__} needs Megatron's output_processor hook for fused forward")
            return None
        return model
    if isinstance(inner, GPTModel):
        return inner

    print(f"Model {model.__class__.__name__} is not a supported for fused forward")
    return None


def _validate_liger_moe_runtime(model: torch.nn.Module) -> None:
    config = model.config
    if not getattr(config, "num_moe_experts", None):
        return
    legacy_deepep = getattr(config, "moe_enable_deepep", False) or (
        getattr(config, "moe_token_dispatcher_type", None) == "flex"
        and getattr(config, "moe_flex_dispatcher_backend", None) == "deepep"
    )
    if not legacy_deepep:
        return

    from deep_ep import Buffer

    group = parallel_state.get_expert_tensor_and_model_parallel_group()
    size = torch.distributed.get_world_size(group)
    # Match the legacy dispatcher's public buffer-size hints without creating
    # its lazy NVSHMEM-owning buffer after Liger has initialized the runtime.
    hidden_bytes = config.hidden_size * 2
    for options in (Buffer.get_dispatch_config(size), Buffer.get_combine_config(size)):
        if options.get_rdma_buffer_size_hint(hidden_bytes, size) > 0:
            raise RuntimeError(
                "Native Liger and DeepEP V1 RDMA cannot share NVSHMEM in one process. "
                "Use the alltoall dispatcher, a supported DeepEP V2 dispatcher, "
                "or disable the Liger fused output head."
            )


def _configure_liger_runtime(model: torch.nn.Module, engine_config) -> bool:
    from verl.workers.kernel.linear_cross_entropy import configure_liger_flsce

    token_limits = [
        value
        for value in (engine_config.max_token_len_per_gpu, engine_config.infer_max_token_len_per_gpu)
        if value is not None
    ]
    reservation = getattr(engine_config, "_liger_flsce_capacity", None)
    if not token_limits and reservation is None:
        raise RuntimeError("Liger TP-FLSCE requires an existing max-token limit in the Megatron engine config")

    process_group = parallel_state.get_tensor_model_parallel_group()
    tp_size = torch.distributed.get_world_size(process_group)
    # The language model keeps the padded vocabulary and hidden dimensions on every PP
    # stage, including virtual chunks without an embedding or output weight.
    if model.vocab_size % tp_size:
        raise ValueError("Liger TP-FLSCE requires the model vocabulary to be divisible by TP size")
    max_tokens = max(token_limits, default=0) * engine_config.context_parallel_size
    min_tp_size = tp_size
    if reservation is not None:
        max_tokens = max(max_tokens, reservation[0])
        min_tp_size = min(min_tp_size, reservation[1])
    configured = configure_liger_flsce(
        max_tokens=max_tokens,
        hidden_size=model.config.hidden_size,
        local_vocab_size=(model.vocab_size + min_tp_size - 1) // min_tp_size,
        process_group=process_group,
        device=next(model.parameters()).device,
    )
    if configured:
        _validate_liger_moe_runtime(model)
    return configured


def patch_fused_forward(
    model: torch.nn.Module,
    model_config=None,
    *,
    engine_config=None,
    impl_backend: str = "triton",
) -> bool:
    """Enable fused forward on ``model``. Return False when the model cannot run it."""
    model = _get_patching_model(model)
    if model is None:
        return False
    if model_config is not None:
        configured_backend = (model_config.fused_kernel_options or {}).get("impl_backend") or "triton"
        impl_backend = resolve_and_validate_fused_backend(configured_backend, use_liger=model_config.use_liger)
    else:
        impl_backend = resolve_and_validate_fused_backend(impl_backend)

    # GLM-5.3-Flash runs forward through its wrapper. The inner model owns the vocabulary and output head.
    language_model = getattr(model, "language_model", model)
    config = getattr(language_model, "config", None)
    output_layer = (
        getattr(language_model, "output_layer", None) if getattr(language_model, "post_process", False) else None
    )
    head_spec = None
    if config is not None or output_layer is not None:
        head_spec = resolve_megatron_lm_head_postprocess(output_layer=output_layer, config=config)
        validate_fused_backend_for_head(
            impl_backend,
            has_bias=resolve_megatron_output_bias(output_layer) is not None,
            spec=head_spec,
        )

    if impl_backend == "liger" and engine_config is not None and config.params_dtype == torch.bfloat16:
        _configure_liger_runtime(language_model, engine_config)
    setattr(model, _FUSED_IMPL_BACKEND_ATTR, impl_backend)
    setattr(language_model, _FUSED_LM_HEAD_SPEC_ATTR, head_spec)

    if _get_or_resolve_fused_forward_mode(model) in (_HOOK_MODE, _LANGUAGE_MODEL_HOOK_MODE):
        return True

    assert version.parse(mcore.__version__) >= version.parse("0.13.0"), (
        "Fused forward patching requires mecore >= 0.13.0"
    )
    if not hasattr(model, "forward_backup"):
        model.forward_backup = model.forward
        model.forward = _fused_GPTModel_forward.__get__(model, model.__class__)
    return True


def unpatch_fused_forward(model: torch.nn.Module):
    model = _get_patching_model(model)
    if model is None or _get_fused_forward_mode(model) in (_HOOK_MODE, _LANGUAGE_MODEL_HOOK_MODE):
        return
    if hasattr(model, "forward_backup"):
        model.forward = model.forward_backup
        delattr(model, "forward_backup")


def fused_forward_model_engine(vision_model: bool = False):
    def fused_forward_model_engine_inner(
        model,
        input_ids: Tensor,
        labels: Tensor,
        multi_modal_inputs: dict,
        temperature: float,
        calculate_entropy: bool,
        pad_token_id: int,
        cp_layout: str = "zigzag",
        local_cp_size: int | None = None,
        router_padding_mask: Tensor | None = None,
        pad_to_length_bucket: int | None = None,
        position_ids: Tensor | None = None,
        topk_labels: Tensor | None = None,
        auxiliary_logits_processor=None,
        distillation_only: bool = False,
    ):
        unwrapped_model = unwrap_model(model)
        post_process = unwrapped_model.post_process
        config = unwrapped_model.config
        deepseek_v41 = getattr(config, "dsv4_version", None) == "v4.1"
        quant_align_size = get_thd_quant_align_size(config)
        min_local_rows = get_thd_min_local_rows(config, local_cp_size, use_fused_kernels=True)

        thd_kwargs = dict(
            quant_align_size=quant_align_size,
            min_local_rows=min_local_rows,
            pad_to_length_bucket=pad_to_length_bucket,
            cp_layout=cp_layout,
            local_cp_size=local_cp_size,
        )
        input_ids_rmpad, packed_seq_params, packed_position_ids = preprocess_thd_engine(
            input_ids, pre_process=unwrapped_model.pre_process or vision_model or deepseek_v41, **thd_kwargs
        )
        attention_mask = None
        position_ids_rmpad = packed_position_ids if deepseek_v41 else None
        if vision_model and not deepseek_v41:
            input_ids_rmpad, attention_mask, position_ids_rmpad = preprocess_vlm_thd_engine(
                model, input_ids, input_ids_rmpad, packed_seq_params, position_ids, pad_token_id, **thd_kwargs
            )
        input_ids_rmpad = input_ids_rmpad.contiguous()

        model_kwargs = {}
        if router_padding_mask is not None:
            model_kwargs["padding_mask"] = router_padding_mask
        if deepseek_v41:
            images = prepare_deepseek_v41_thd_images(multi_modal_inputs, input_ids, packed_seq_params)
            if images is not None:
                model_kwargs["images"] = images
        else:
            for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
                if key in multi_modal_inputs:
                    model_kwargs[key] = multi_modal_inputs[key].to(input_ids.device)

        full_stream_model = vision_model and not deepseek_v41 and takes_full_packed_thd_vlm_inputs(model)
        if full_stream_model:
            # The model selects its CP shard of the labels together with the token stream.
            labels_rmpad = preprocess_thd_full_stream(labels, packed_seq_params, need_roll=True)
        else:
            labels_rmpad, _, _ = preprocess_thd_engine(
                labels,
                pre_process=True,
                need_roll=True,
                quant_align_size=quant_align_size,
                min_local_rows=min_local_rows,
                pad_to_length_bucket=pad_to_length_bucket,
                cp_layout=cp_layout,
                local_cp_size=local_cp_size,
            )
        labels_rmpad = labels_rmpad.contiguous()
        topk_labels_rmpad = None
        if topk_labels is not None:
            topk_labels_rmpad, _, _ = preprocess_thd_engine(
                topk_labels,
                pre_process=True,
                need_roll=False,
                quant_align_size=quant_align_size,
                min_local_rows=min_local_rows,
                pad_to_length_bucket=pad_to_length_bucket,
                cp_layout=cp_layout,
                local_cp_size=local_cp_size,
            )
            topk_labels_rmpad = topk_labels_rmpad.contiguous()
        forward_kwargs = dict(
            input_ids=input_ids_rmpad,
            attention_mask=attention_mask,
            position_ids=position_ids_rmpad,
            packed_seq_params=packed_seq_params,
            labels=labels_rmpad,
            **model_kwargs,
        )
        fused_forward_mode = _get_fused_forward_mode(model)
        if fused_forward_mode in (_HOOK_MODE, _LANGUAGE_MODEL_HOOK_MODE):
            impl_backend = get_fused_impl_backend(model)
            hook_kwargs = dict(
                output_processor=fused_output_processor,
                output_processor_context=FusedOutputProcessorContext(
                    temperature=temperature,
                    impl_backend=impl_backend,
                    topk_labels=topk_labels_rmpad,
                    head_spec=get_fused_lm_head_spec(model),
                ),
            )
            if fused_forward_mode == _HOOK_MODE:
                output_orig: CausalLMOutputForPPO = model(**forward_kwargs, **hook_kwargs)
            else:
                # The output processor needs the main head's hidden states; skip the MTP loss.
                with language_model_forward_kwargs(model, **hook_kwargs, compute_mtp_loss=False):
                    output_orig = model(**forward_kwargs)
        else:
            impl_backend = get_fused_impl_backend(model)
            output_orig: CausalLMOutputForPPO = model(
                temperature=temperature,
                impl_backend=impl_backend,
                topk_labels=topk_labels_rmpad,
                **forward_kwargs,
            )
        if full_stream_model and isinstance(output_orig, tuple):
            # The model returns its CP-sliced loss mask alongside the output, as in the unfused forward.
            output_orig = output_orig[0]

        if not post_process:
            return output_orig

        local_output = {}
        if not distillation_only:
            local_output["log_probs"] = output_orig.log_probs
        if calculate_entropy:
            local_output["entropy"] = output_orig.entropy
        if topk_labels_rmpad is not None:
            if output_orig.topk_log_probs is None:
                raise RuntimeError("Fused forward did not return topk_log_probs")
            if auxiliary_logits_processor is None:
                raise RuntimeError("An auxiliary logits processor is required with fused top-k labels")
            local_output.update(auxiliary_logits_processor(student_topk_log_probs=output_orig.topk_log_probs))

        return {
            key: postprocess_thd_engine(
                value.unsqueeze(0) if value.dim() == 1 else value,
                packed_seq_params,
                input_ids,
                input_ids.shape[0],
                post_process=post_process,
                cp_layout=cp_layout,
                local_cp_size=local_cp_size,
            )
            for key, value in local_output.items()
        }

    return fused_forward_model_engine_inner


def _fused_GPTModel_forward(
    model,
    input_ids: Tensor,
    position_ids: Tensor,
    attention_mask: Tensor,
    decoder_input: Tensor = None,
    labels: Tensor = None,
    inference_context: BaseInferenceContext = None,
    packed_seq_params: PackedSeqParams = None,
    extra_block_kwargs: dict = None,
    runtime_gather_output: Optional[bool] = None,
    *,
    inference_params: Optional[BaseInferenceContext] = None,
    loss_mask: Optional[Tensor] = None,
    temperature: float = 1.0,
    impl_backend: str = "triton",
    topk_labels: Tensor | None = None,
    padding_mask: Tensor | None = None,
    **kwargs,
) -> CausalLMOutputForPPO:
    """
    Patch self._postprocess in forward for GPT models to enable fused kernel support.
    https://github.com/NVIDIA/Megatron-LM/blob/core_v0.13.0/megatron/core/models/gpt/gpt_model.py

    TODO: Currently we still need to patch `forward` because we need to pass `temperature`
    explicitly to `self._postprocess` when calling, maybe there can be a better way to handle this?
    """

    inference_context = deprecate_inference_params(inference_context, inference_params)

    preprocess_kwargs = {}
    if padding_mask is not None:
        # Only forward the kwarg when set: older Megatron-Core _preprocess
        # signatures (without MoE router padding support) stay compatible.
        preprocess_kwargs["padding_mask"] = padding_mask
    preproc_output = model._preprocess(
        input_ids=input_ids,
        position_ids=position_ids,
        decoder_input=decoder_input,
        inference_context=inference_context,
        packed_seq_params=packed_seq_params,
        **preprocess_kwargs,
    )

    (decoder_input, rotary_pos_emb, rotary_pos_cos, rotary_pos_sin, sequence_len_offset) = preproc_output[:5]

    decoder_extra_block_kwargs = extra_block_kwargs or {}
    if padding_mask is not None:
        # _preprocess scatters the mask across sequence-parallel ranks.
        decoder_extra_block_kwargs["padding_mask"] = preproc_output[5]
    if getattr(model.config, "moe_n_hash_layers", 0) > 0 and input_ids is not None:
        decoder_extra_block_kwargs["input_ids"] = input_ids

    # Run decoder.
    decoder_output = model.decoder(
        hidden_states=decoder_input,
        attention_mask=attention_mask,
        inference_context=inference_context,
        rotary_pos_emb=rotary_pos_emb,
        rotary_pos_cos=rotary_pos_cos,
        rotary_pos_sin=rotary_pos_sin,
        packed_seq_params=packed_seq_params,
        sequence_len_offset=sequence_len_offset,
        **decoder_extra_block_kwargs,
        **kwargs,
    )
    hidden_states = decoder_output[0] if isinstance(decoder_output, tuple) else decoder_output

    if not model.post_process:
        return hidden_states

    output = CausalLMOutputForPPO(
        loss=None,
        logits=None,
        past_key_values=None,
        hidden_states=hidden_states,
        attentions=None,
    )

    # Get the output weight - use embedding weight if output_layer is None or weight is shared
    output_layer = getattr(model, "output_layer", None)
    if output_layer is not None and output_layer.weight is not None:
        output_weight = output_layer.weight
    else:
        # When embeddings are tied, use the embedding weight
        output_weight = model.embedding.word_embeddings.weight

    logprobs, topk_logprobs, entropy = _compute_megatron_fused_lce(
        hidden_states=hidden_states,
        weight=output_weight,
        output_layer=output_layer,
        labels=labels,
        topk_labels=topk_labels,
        temperature=temperature,
        impl_backend=impl_backend,
        config=model.config,
        head_spec=getattr(model, _FUSED_LM_HEAD_SPEC_ATTR, None),
    )

    if has_config_logger_enabled(model.config):
        payload = OrderedDict(
            {
                "input_ids": input_ids,
                "position_ids": position_ids,
                "attention_mask": attention_mask,
                "decoder_input": decoder_input,
                "logprobs": logprobs,
                "entropy": entropy,
            }
        )
        log_config_to_disk(model.config, payload, prefix="input_and_logits")

    output.entropy = entropy
    output.log_probs = logprobs
    output.topk_log_probs = topk_logprobs

    return output
