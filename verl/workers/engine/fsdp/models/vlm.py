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
"""Generic VLM patches for mixed text+image FSDP training and text-kwarg isolation."""

from dataclasses import dataclass
from functools import wraps
from importlib import import_module
from typing import Callable, Optional

import torch

DummyVisualFn = Callable[[torch.nn.Module, torch.Tensor], torch.Tensor]

# Text-decoder / packed-attention kwargs that must never leak from Model.forward
# into get_image_features / get_video_features -> self.visual.
_TEXT_ONLY_VISION_EXCLUDED_KWARGS = frozenset(
    {
        "cu_seqlens",
        "cu_seqlens_cpu",
        "max_seqlen",
        "cu_seq_lens_q",
        "cu_seq_lens_k",
        "max_length_q",
        "max_length_k",
        "seq_idx",
        "is_causal",
        "use_cache",
        "cache_position",
        "logits_to_keep",
        "output_router_logits",
        "num_items_in_batch",
    }
)


def _run_dummy_visual_grid_thw(model: torch.nn.Module, inputs_embeds: torch.Tensor) -> torch.Tensor:
    """Run a zero-weighted dummy pass through a Qwen/GLM-style ``(N, patch_dim)`` + ``grid_thw`` vision encoder."""
    vision_config = model.config.vision_config
    patch_dim = vision_config.in_channels * vision_config.temporal_patch_size * vision_config.patch_size**2
    dummy_pixels = torch.zeros((16, patch_dim), dtype=inputs_embeds.dtype, device=inputs_embeds.device)
    dummy_grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long, device=inputs_embeds.device)
    visual_output = model.visual(dummy_pixels, grid_thw=dummy_grid_thw, return_dict=True)
    inputs_embeds = inputs_embeds + 0.0 * visual_output.pooler_output.mean()
    for emb in getattr(visual_output, "deepstack_features", None) or []:
        inputs_embeds = inputs_embeds + 0.0 * emb.mean()
    return inputs_embeds


@dataclass(frozen=True)
class VLMModelSpec:
    """Registration entry for a HF v5 VLM family requiring mixed-batch FSDP / SP patches."""

    module_path: str
    base_model_cls: str
    text_model_cls: str
    dummy_visual_fn: DummyVisualFn = _run_dummy_visual_grid_thw


# HF v5 VLM families sharing the Model.forward(embed_tokens -> get_{image,video}_features -> language_model) contract.
# To onboard another VLM family with a different vision input layout (e.g. (B, C, H, W)),
# register a VLMModelSpec with a custom `dummy_visual_fn`.
VLM_MODEL_SPECS: dict[str, VLMModelSpec] = {
    "qwen2_vl": VLMModelSpec("transformers.models.qwen2_vl.modeling_qwen2_vl", "Qwen2VLModel", "Qwen2VLTextModel"),
    "qwen2_5_vl": VLMModelSpec(
        "transformers.models.qwen2_5_vl.modeling_qwen2_5_vl", "Qwen2_5_VLModel", "Qwen2_5_VLTextModel"
    ),
    "qwen3_vl": VLMModelSpec("transformers.models.qwen3_vl.modeling_qwen3_vl", "Qwen3VLModel", "Qwen3VLTextModel"),
    "qwen3_vl_moe": VLMModelSpec(
        "transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe", "Qwen3VLMoeModel", "Qwen3VLMoeTextModel"
    ),
    "qwen3_5": VLMModelSpec("transformers.models.qwen3_5.modeling_qwen3_5", "Qwen3_5Model", "Qwen3_5TextModel"),
    "qwen3_5_moe": VLMModelSpec(
        "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe", "Qwen3_5MoeModel", "Qwen3_5MoeTextModel"
    ),
    "glm4v": VLMModelSpec("transformers.models.glm4v.modeling_glm4v", "Glm4vModel", "Glm4vTextModel"),
    "glm4v_moe": VLMModelSpec("transformers.models.glm4v_moe.modeling_glm4v_moe", "Glm4vMoeModel", "Glm4vMoeTextModel"),
}


def _patch_vision_feature_kwarg_isolation(model_class: type, method_name: str) -> None:
    """Strip text-only kwargs leaked by ``Model.forward(..., **kwargs)`` into vision feature getters."""
    original_fn = getattr(model_class, method_name, None)
    if original_fn is None or getattr(original_fn, "_verl_vision_kwarg_isolated", False):
        return

    @wraps(original_fn)
    def wrapped_getter(self, *args, **kwargs):
        excluded = getattr(self, "_verl_excluded_vision_kwargs", None)
        if not excluded:
            return original_fn(self, *args, **kwargs)
        filtered_kwargs = {k: v for k, v in kwargs.items() if k not in excluded}
        # Clear during the inner call so modality-prefixed kwargs translated by
        # @accepts_precomputed_kwargs (e.g. video_cu_seqlens -> cu_seqlens) are
        # preserved if get_video_features delegates to get_image_features.
        self._verl_excluded_vision_kwargs = None
        try:
            return original_fn(self, *args, **filtered_kwargs)
        finally:
            self._verl_excluded_vision_kwargs = excluded

    wrapped_getter._verl_vision_kwarg_isolated = True
    setattr(model_class, method_name, wrapped_getter)


def patch_vlm_mixed_batch_forward(model_class: type, dummy_visual_fn: DummyVisualFn = _run_dummy_visual_grid_thw):
    """Wrap a VLM ``Model.forward`` for mixed text+image FSDP and text-kwarg isolation.

    1. When ``pixel_values`` / ``pixel_values_videos`` are passed, delegate
       directly to HF's native ``forward`` (so it works across all Transformers
       v5 releases regardless of ``mm_encoder_outputs`` support and keeps
       ``embed_tokens -> visual -> language_model`` execution order aligned
       across ranks), while stripping text-only kwargs (e.g. ``cu_seqlens``)
       before they reach ``get_image_features`` / ``get_video_features``.
    2. When neither image nor video is present on a rank (pure-text microbatch
       in mixed multimodal FSDP training), run ``embed_tokens`` followed by
       ``dummy_visual_fn`` so every rank executes the text embedding and vision
       encoder in the exact same forward/backward order and avoids FSDP hangs.
    """
    if getattr(model_class.forward, "_verl_vlm_mixed_batch_patched", False):
        return

    _patch_vision_feature_kwarg_isolation(model_class, "get_image_features")
    _patch_vision_feature_kwarg_isolation(model_class, "get_video_features")

    original_forward = model_class.forward

    @wraps(original_forward)
    def wrapped_forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        has_image = pixel_values is not None
        has_video = pixel_values_videos is not None
        has_precomputed_mm = bool(
            mm_encoder_outputs
            and (mm_encoder_outputs.get("image") is not None or mm_encoder_outputs.get("video") is not None)
        )

        if not (has_image or has_video or has_precomputed_mm) and inputs_embeds is None and input_ids is not None:
            if getattr(self, "visual", None) is not None and not getattr(
                self, "_verl_skip_dummy_visual_forward", False
            ):
                inputs_embeds = self.get_input_embeddings()(input_ids)
                inputs_embeds = dummy_visual_fn(self, inputs_embeds)
                input_ids = None
                if position_ids is None and past_key_values is None:
                    self.rope_deltas = None

        forward_kwargs = dict(kwargs)
        if mm_encoder_outputs is not None:
            forward_kwargs["mm_encoder_outputs"] = mm_encoder_outputs

        excluded = _TEXT_ONLY_VISION_EXCLUDED_KWARGS.intersection(kwargs)
        prev_excluded = getattr(self, "_verl_excluded_vision_kwargs", None)
        if excluded:
            self._verl_excluded_vision_kwargs = excluded
        try:
            return original_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                **forward_kwargs,
            )
        finally:
            if excluded:
                self._verl_excluded_vision_kwargs = prev_excluded

    wrapped_forward._verl_vlm_mixed_batch_patched = True
    model_class.forward = wrapped_forward
    print(f"Monkey patch {model_class.__name__}.forward for mixed multimodal batches.")


def patch_vlm_model(model_type: str, ulysses_sp_size: int = 1) -> None:
    """Apply mixed-batch and optional Ulysses input-slicing patches for registered VLMs."""
    spec = VLM_MODEL_SPECS.get(model_type)
    if spec is None:
        return

    hf_mod = import_module(spec.module_path)
    patch_vlm_mixed_batch_forward(getattr(hf_mod, spec.base_model_cls), dummy_visual_fn=spec.dummy_visual_fn)
    if ulysses_sp_size > 1:
        from verl.workers.engine.fsdp.models.ulysses import patch_vlm_for_ulysses_input_slicing

        patch_vlm_for_ulysses_input_slicing(getattr(hf_mod, spec.text_model_cls))
