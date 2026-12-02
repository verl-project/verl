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
"""Orchestrator for Hugging Face transformer monkey-patches.

``apply_monkey_patch`` coordinates four orthogonal patch categories:
- Ulysses sequence parallelism (``ulysses.py``): validates attention/KV head
  divisibility, replaces HF's global ``_flash_attention_forward`` with
  seq<->head All-to-All for remove-padding / Ulysses SP, and wraps VLM text
  decoders to slice multimodal inputs per SP rank.
- VLM mixed-batch synchronization (``vlm.py``): wraps registered HF v5 VLM
  ``Model.forward`` implementations so real multimodal batches isolate
  text-only kwargs (e.g. ``cu_seqlens``) from the vision encoder, and pure-text
  microbatches execute a zero-weighted dummy visual pass to prevent FSDP hangs.
- Model-specific patches (``qwen3_5.py``): patches Qwen3.5 / Qwen3.5-MoE
  ``DecoderLayer`` and ``GatedDeltaNet`` for packed ``cu_seqlens`` and
  context-parallel linear attention.
- Fused LM-head kernels (``fused_kernel.py``): routes standard HF models
  through ``fused_causal_lm_forward`` (``triton`` / ``liger`` / ``tilelang``)
  inside FSDP2's forward/backward lifecycle, and re-exports the VeOmni fused
  head patcher.
"""

from typing import Optional

from transformers.modeling_utils import PreTrainedModel

from verl.models.transformers.fused_kernel import (
    patch_forward_with_backends,
    patch_veomni_forward_with_backends,
)
from verl.models.transformers.ulysses import (
    patch_flash_attention_for_ulysses,
    patch_vlm_for_ulysses_input_slicing,
    validate_ulysses_heads,
)
from verl.models.transformers.vlm import patch_vlm_model


def apply_monkey_patch_before_from_pretrained(model_config):
    model_type = getattr(model_config, "model_type", None)
    if model_type == "qwen3_next":
        import transformers.models.qwen3_next.modeling_qwen3_next as qwen3_next_model

        from verl.models.transformers.qwen3_next import PatchQwen3NextGatedDeltaNet

        qwen3_next_model.Qwen3NextGatedDeltaNet = PatchQwen3NextGatedDeltaNet
        print(f"Monkey patch Qwen3NextGatedDeltaNet in {qwen3_next_model.__name__}")


def apply_monkey_patch(
    model: PreTrainedModel,
    ulysses_sp_size: int = 1,
    use_remove_padding: bool = True,
    use_fused_kernels: bool = False,
    fused_kernels_backend: Optional[str] = None,
):
    """Apply monkey patches for Ulysses SP, VLM mixed batches, model-specific ops, and fused kernels.

    Args:
        model: The model to apply the monkey patch to.
        ulysses_sp_size: The size of Ulysses sequence parallel.
        use_remove_padding: Whether to use remove padding.
        use_fused_kernels: Whether to use fused LM-head kernels.
        fused_kernels_backend: The backend to use for fused kernels (``triton``, ``liger``, or ``tilelang``).
    """
    validate_ulysses_heads(model.config, ulysses_sp_size)

    model_type = model.config.model_type
    patch_vlm_model(model_type, ulysses_sp_size=ulysses_sp_size)

    if model_type in ("qwen3_5", "qwen3_5_moe"):
        from verl.models.transformers.qwen3_5 import patch_qwen3_5_linear_attention

        patch_qwen3_5_linear_attention(model_type)

    elif model.config.model_type == "qwen3_next":
        from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextDecoderLayer

        from verl.models.transformers.qwen3_next import patch_qwen3_next_decoder_layer_forward

        Qwen3NextDecoderLayer.forward = patch_qwen3_next_decoder_layer_forward
        print(f"Monkey patch Qwen3NextDecoderLayer.forward in {model.__module__}")

    if use_remove_padding or ulysses_sp_size > 1:
        patch_flash_attention_for_ulysses()

    patch_forward_with_backends(model, use_fused_kernels=use_fused_kernels, fused_kernels_backend=fused_kernels_backend)


__all__ = [
    "apply_monkey_patch",
    "patch_forward_with_backends",
    "patch_veomni_forward_with_backends",
    "patch_vlm_for_ulysses_input_slicing",
]
