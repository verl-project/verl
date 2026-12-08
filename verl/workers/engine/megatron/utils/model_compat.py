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
"""Model-specific configuration and module adjustments used by the Megatron engine."""

from . import dsv4


def apply_model_provider_overrides(provider, overrides, model_config, engine_config) -> None:
    """Adjust the merged provider settings before Bridge finalizes them."""
    if getattr(model_config.hf_config, "model_type", None) == "deepseek_v4":
        dsv4.configure_provider(provider, overrides, model_config, engine_config)


def apply_model_precision_patches(model_chunks, hf_config, transformer_overrides) -> None:
    """Align training weights with the precision used to export the model."""
    if getattr(hf_config, "model_type", None) == "deepseek_v4" and transformer_overrides.get("fp8"):
        dsv4.patch_fp8_o_group_proj(hf_config, model_chunks)


def _uses_hybrid_csa(tf_config) -> bool:
    return getattr(tf_config, "experimental_attention_variant", None) == "dsv4_hybrid"


def get_context_parallel_layout(tf_config) -> str:
    """THD token row layout shared by model forward and router replay."""
    return "contiguous" if _uses_hybrid_csa(tf_config) else "zigzag"


def get_context_parallel_min_local_rows(tf_config) -> int | None:
    """Minimum local token rows required by the attention implementation."""
    return tf_config.csa_window_size if _uses_hybrid_csa(tf_config) else None
