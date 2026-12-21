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

"""Read batching constraints without extending or modifying an engine."""

import copy
import math

from verl.utils.tensor.batch_plan import BatchPlanSpec


def get_batch_plan_spec(engine, config, *, forward_only=False) -> tuple[BatchPlanSpec | None, str | None]:
    """Publish supported legacy splitter settings; unsupported schedulers stay unchanged."""
    if forward_only:
        config = copy.copy(config)
        config.max_token_len_per_gpu = config.infer_max_token_len_per_gpu
        config.micro_batch_size_per_gpu = config.infer_micro_batch_size_per_gpu
    strategy = config.strategy
    sequence_alignment, batch_alignment, divisor = 1, 1, None
    sp_size = 1
    if strategy in ("fsdp", "fsdp2", "fsdp_turbo"):
        sp_size = config.ulysses_sequence_parallel_size
    elif strategy == "veomni":
        sp_size = config.ulysses_parallel_size
    elif strategy == "torchtitan":
        sp_size = config.tensor_parallel_size
    elif strategy == "megatron":
        if config.dynamic_context_parallel:
            return None, "Megatron DCP uses its own scheduler"
        tf_config = engine.tf_config
        # Static splits count rows; only dynamic token packing needs recipe-specific alignment.
        if config.use_dynamic_bsz and (getattr(tf_config, "fp8", None) or getattr(tf_config, "fp4", None)):
            return None, "Megatron low-precision THD packing needs recipe-specific alignment"
        sp_size = config.context_parallel_size
        if (config.virtual_pipeline_model_parallel_size or 1) > 1:
            divisor = tf_config.microbatch_group_size_per_vp_stage
        # Handle THD packing alignment and minimum-row constraints.
        if config.use_remove_padding and config.use_dynamic_bsz:
            from verl.workers.engine.megatron.models.util import get_thd_padding_alignment

            contiguous = getattr(tf_config, "experimental_attention_variant", None) == "dsv4_hybrid"
            sequence_alignment, batch_alignment = get_thd_padding_alignment(
                tp_size=config.tensor_model_parallel_size,
                cp_size=sp_size,
                pad_to_length_bucket=config.pad_to_length_bucket if config.pad_to_length else None,
                cp_layout="contiguous" if contiguous else "zigzag",
            )
            if contiguous and config.use_fused_kernels:
                min_rows = tf_config.csa_window_size * sp_size
                min_rows = math.ceil(min_rows / batch_alignment) * batch_alignment
                if min_rows > config.max_token_len_per_gpu * sp_size:
                    raise ValueError("max_token_len_per_gpu cannot accommodate the minimum THD rows")
    elif strategy != "automodel":
        return None, f"{strategy} has not published driver planning constraints"
    return BatchPlanSpec(
        use_dynamic_bsz=config.use_dynamic_bsz,
        max_token_len=config.max_token_len_per_gpu * sp_size if config.use_dynamic_bsz else None,
        micro_batch_size=config.micro_batch_size_per_gpu if not config.use_dynamic_bsz else None,
        num_batches_divided_by=divisor,
        sequence_length_alignment=sequence_alignment,
        batch_length_alignment=batch_alignment,
    ), None
