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
"""DeepSeek-V4 provider and attention compatibility for Megatron-Bridge."""

import logging
from functools import partial

logger = logging.getLogger(__name__)


def configure_provider(provider, provider_overrides, model_config, engine_config) -> None:
    if engine_config.context_parallel_size > 1 or engine_config.dynamic_context_parallel:
        provider_overrides.update(cp_partition_mode="contiguous", sequence_packing_scheduler="default_dynamic_cp")
    if not model_config.mtp.enable and getattr(provider, "mtp_num_layers", 0):
        provider_overrides["mtp_num_layers"] = 0
        csa_compress_ratios = getattr(provider, "csa_compress_ratios", None)
        if csa_compress_ratios is not None:
            provider_overrides["csa_compress_ratios"] = csa_compress_ratios[: provider.num_layers]
    _set_hybrid_pipeline_layout(provider, provider_overrides)


def dsv4_logical_layers_per_stage(num_logical_layers: int, num_stages: int, num_hash_layers: int) -> list[int] | None:
    """Logical (attention + MoE) blocks per pipeline stage, in VPP-major / PP-minor order.

    Megatron-Core requires every hash-routed MoE layer to live on the stage that owns the embedding, because
    only that stage has ``input_ids``. An even split satisfies this whenever the first stage already holds
    ``num_hash_layers`` blocks; then ``None`` is returned and the caller keeps the default even split. Otherwise
    the first stage is grown to ``num_hash_layers`` blocks, taking one block at a time from the fullest later
    stage (the last such stage on ties).
    """
    if num_stages <= 1 or num_logical_layers <= 0:
        return None
    base, extra = divmod(num_logical_layers, num_stages)
    counts = [base + int(stage < extra) for stage in range(num_stages)]
    need = min(max(num_hash_layers, 0), num_logical_layers)
    if counts[0] >= need:
        return None
    if num_logical_layers - need < num_stages - 1:
        raise ValueError(
            f"Cannot place {need} hash MoE layers on the first of {num_stages} pipeline stages and still give every "
            f"other stage a layer with only {num_logical_layers} DeepSeek-V4 layers; lower PP/VPP or add layers."
        )
    while counts[0] < need:
        donor = max(range(num_stages - 1, 0, -1), key=lambda stage: counts[stage])
        counts[donor] -= 1
        counts[0] += 1
    return counts


def _set_hybrid_pipeline_layout(provider, provider_overrides) -> None:
    """Derive the PP layout of a DeepSeek-V4 hybrid model when none is given.

    Megatron-Bridge >= 0.7 builds DeepSeek-V4 as attention + MoE hybrid sublayers, so a PP layout has to
    split ``hybrid_layer_pattern`` at stage boundaries too; a plain ``pipeline_model_parallel_layout`` string
    written in logical layers no longer matches. Bridge's own recipes call this helper for that.
    """

    def effective(key):
        return provider_overrides.get(key, getattr(provider, key, None))

    pattern = effective("hybrid_layer_pattern")
    if not pattern or effective("pipeline_model_parallel_layout") is not None:
        return
    if (effective("pipeline_model_parallel_size") or 1) <= 1:
        return

    main_pattern = pattern.split("/")[0]
    if "hybrid_layer_pattern" in provider_overrides:
        provider_overrides.setdefault("num_layers", len(main_pattern.replace("|", "")))
    # MCore owns marker-free allocation for explicit first/last-stage sizes.
    # Adding pipe markers here makes it reject these otherwise valid settings.
    if any(
        effective(key) is not None
        for key in ("num_layers_in_first_pipeline_stage", "num_layers_in_last_pipeline_stage")
    ):
        return
    try:
        from megatron.bridge.models.deepseek.deepseek_v4_bridge import (
            set_deepseek_v4_pipeline_model_parallel_layout,
        )
    except ImportError:
        return

    for key in (
        "pipeline_model_parallel_size",
        "virtual_pipeline_model_parallel_size",
        "mtp_num_layers",
        "hybrid_layer_pattern",
        "num_layers",
        "moe_num_hash_layers",
    ):
        if key in provider_overrides:
            setattr(provider, key, provider_overrides[key])
    num_stages = provider.pipeline_model_parallel_size * (provider.virtual_pipeline_model_parallel_size or 1)
    num_hash_layers = getattr(provider, "moe_num_hash_layers", 0) or 0
    if "|" in main_pattern:
        segments = main_pattern.split("|")
        if len(segments) != num_stages or any(len(segment) % 2 for segment in segments):
            raise ValueError("DeepSeek-V4 pipeline segments must match PP × VPP and contain whole attention/MoE pairs.")
        counts = [len(segment) // 2 for segment in segments]
        if counts[0] < min(num_hash_layers, sum(counts)):
            raise ValueError("Explicit DeepSeek-V4 pipeline segments must keep all hash MoE layers on the first stage.")
    else:
        counts = dsv4_logical_layers_per_stage(len(main_pattern) // 2, num_stages, num_hash_layers)
    set_deepseek_v4_pipeline_model_parallel_layout(provider, logical_layers_per_stage=counts)
    provider_overrides["pipeline_model_parallel_layout"] = provider.pipeline_model_parallel_layout
    provider_overrides["hybrid_layer_pattern"] = provider.hybrid_layer_pattern
    logger.warning(
        "DeepSeek-V4 hybrid PP layout: %s; hybrid_layer_pattern=%s",
        provider.pipeline_model_parallel_layout,
        provider.hybrid_layer_pattern,
    )


def patch_fp8_o_group_proj(hf_config, model_chunks) -> None:
    """Match the FP8 rollout weights when TE does not provide BatchedLinear for wo_a."""
    quant = getattr(hf_config, "quantization_config", None) or {}
    if hasattr(quant, "to_dict"):
        quant = quant.to_dict()
    if (
        quant.get("quant_method") != "fp8"
        or quant.get("scale_fmt") not in ("ue8m0", "e8m0")
        or tuple(quant.get("weight_block_size") or ()) != (128, 128)
    ):
        return

    import torch

    def apply(module, input_):
        from verl.workers.qat.modelopt import _GroupedFp8FakeQuant

        weight = _GroupedFp8FakeQuant.apply(128, 128, "e8m0", module.linear_o_group_proj)[0]
        weight = weight.reshape(module.o_local_groups, module.config.o_lora_rank, -1)
        return torch.einsum("...gd,grd->...gr", input_, weight)

    patched = 0
    for chunk in model_chunks:
        for module in chunk.modules():
            if getattr(module, "_uses_te_batched_linear", True):
                continue
            if isinstance(getattr(module, "linear_o_group_proj", None), torch.nn.Parameter):
                module._apply_linear_o_group_proj = partial(apply, module)
                patched += 1
    if patched:
        logger.warning("DeepSeek-V4: fp8 fake-quant on %d einsum-fallback linear_o_group_proj weights", patched)
