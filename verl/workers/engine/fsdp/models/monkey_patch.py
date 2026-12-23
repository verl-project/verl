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

``apply_monkey_patch`` coordinates five orthogonal patch categories:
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
- Recurrent layers (``recurrent.py``): calls the Mamba, gated delta net and
  short-convolution layers of hybrid models with one packed sequence per row.
- Fused LM-head kernels (``fused_kernel.py``): routes standard HF models
  through ``fused_causal_lm_forward`` (``triton`` / ``liger`` / ``tilelang``)
  inside FSDP2's forward/backward lifecycle, and re-exports the VeOmni fused
  head patcher.
"""

from inspect import signature
from typing import Optional

from transformers.modeling_utils import PreTrainedModel

from verl.workers.engine.fsdp.models.fused_kernel import (
    patch_forward_with_backends,
)
from verl.workers.engine.fsdp.models.recurrent import patch_layers_without_sequence_boundaries
from verl.workers.engine.fsdp.models.ulysses import (
    patch_flash_attention_for_ulysses,
    patch_vlm_for_ulysses_input_slicing,
    validate_ulysses_heads,
)
from verl.workers.engine.fsdp.models.vlm import patch_vlm_model

_PACKED_CU_SEQLENS_ATTR = "_verl_accepts_packed_cu_seqlens"


def supports_packed_cu_seqlens(module) -> bool:
    """Return True when ``module.forward`` should receive packed ``cu_seqlens`` kwargs.

    Patched models whose forward accepts ``**kwargs`` (including HF Qwen3.5 / Qwen3.5-MoE
    and models wrapped by ``fused_causal_lm_forward`` or PEFT/FSDPTurbo) opt in via
    ``_verl_accepts_packed_cu_seqlens``. Other models fall back to checking whether
    ``cu_seqlens`` is an explicit parameter of ``module.forward``.
    """
    seen: set[int] = set()
    cur = module
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if getattr(cur, _PACKED_CU_SEQLENS_ATTR, False):
            return True
        next_mod = getattr(cur, "base_model", None)
        if next_mod is None or next_mod is cur:
            next_mod = getattr(cur, "model", None)
        cur = next_mod
    try:
        return "cu_seqlens" in signature(module.forward).parameters
    except (TypeError, ValueError):
        return False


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
    if not use_remove_padding:
        raise ValueError("apply_monkey_patch only supports `use_remove_padding=True`.")

    model_type = model.config.model_type
    patch_vlm_model(model_type, ulysses_sp_size=ulysses_sp_size)

    if model_type in ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"):
        from verl.workers.engine.fsdp.models.qwen3_5 import patch_qwen3_5_linear_attention

        if patch_qwen3_5_linear_attention(model_type):
            setattr(model, _PACKED_CU_SEQLENS_ATTR, True)

    patch_flash_attention_for_ulysses()

    patch_forward_with_backends(model, use_fused_kernels=use_fused_kernels, fused_kernels_backend=fused_kernels_backend)

    # Last, since it wraps the forward that the fused kernels replace.
    if not hasattr(model, _PACKED_CU_SEQLENS_ATTR) and patch_layers_without_sequence_boundaries(model):
        setattr(model, _PACKED_CU_SEQLENS_ATTR, True)


__all__ = [
    "apply_monkey_patch",
    "patch_forward_with_backends",
    "patch_vlm_for_ulysses_input_slicing",
    "supports_packed_cu_seqlens",
]
