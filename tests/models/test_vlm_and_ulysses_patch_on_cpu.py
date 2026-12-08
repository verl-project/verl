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
"""CPU unit tests for VLM mixed-batch and Ulysses input-slicing monkey patches."""

from importlib import import_module
from unittest.mock import patch

import pytest
import torch
from transformers import (
    Glm4vConfig,
    Glm4vForConditionalGeneration,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2VLConfig,
    Qwen2VLForConditionalGeneration,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
)

from verl.workers.engine.fsdp.models.ulysses import patch_vlm_for_ulysses_input_slicing
from verl.workers.engine.fsdp.models.vlm import VLM_MODEL_SPECS, patch_vlm_model


def _build_tiny_vlm(model_type: str) -> torch.nn.Module:
    torch.manual_seed(0)
    if model_type == "qwen2_vl":
        cfg = Qwen2VLConfig(
            image_token_id=99,
            video_token_id=98,
            vision_start_token_id=97,
            vision_end_token_id=96,
            text_config={
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "vocab_size": 200,
                "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]},
            },
            vision_config={
                "depth": 1,
                "embed_dim": 64,
                "hidden_size": 64,
                "num_heads": 4,
                "patch_size": 14,
                "temporal_patch_size": 2,
                "in_channels": 3,
                "spatial_merge_size": 2,
            },
        )
        return Qwen2VLForConditionalGeneration(cfg)
    if model_type == "qwen2_5_vl":
        cfg = Qwen2_5_VLConfig(
            image_token_id=99,
            video_token_id=98,
            vision_start_token_id=97,
            vision_end_token_id=96,
            text_config={
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "vocab_size": 200,
                "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]},
            },
            vision_config={
                "depth": 1,
                "hidden_size": 64,
                "intermediate_size": 128,
                "out_hidden_size": 64,
                "num_heads": 4,
                "patch_size": 14,
                "temporal_patch_size": 2,
                "in_channels": 3,
                "spatial_merge_size": 2,
                "window_size": 56,
                "fullatt_block_indexes": [0],
            },
        )
        return Qwen2_5_VLForConditionalGeneration(cfg)
    if model_type == "qwen3_vl":
        cfg = Qwen3VLConfig(
            image_token_id=99,
            video_token_id=98,
            vision_start_token_id=97,
            vision_end_token_id=96,
            text_config={
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 16,
                "vocab_size": 200,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "mrope_section": [2, 3, 3],
                    "mrope_interleaved": True,
                },
            },
            vision_config={
                "depth": 2,
                "hidden_size": 64,
                "intermediate_size": 128,
                "out_hidden_size": 64,
                "num_heads": 4,
                "patch_size": 16,
                "temporal_patch_size": 2,
                "in_channels": 3,
                "spatial_merge_size": 2,
                "num_position_embeddings": 16,
                "deepstack_visual_indexes": [0],
            },
        )
        return Qwen3VLForConditionalGeneration(cfg)
    if model_type == "qwen3_5":
        cfg = Qwen3_5Config(
            image_token_id=99,
            video_token_id=98,
            vision_start_token_id=97,
            vision_end_token_id=96,
            text_config={
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 16,
                "vocab_size": 200,
                "layer_types": ["full_attention", "full_attention"],
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "mrope_section": [2, 3, 3],
                    "mrope_interleaved": True,
                    "partial_rotary_factor": 1.0,
                },
            },
            vision_config={
                "depth": 1,
                "hidden_size": 64,
                "intermediate_size": 128,
                "out_hidden_size": 64,
                "num_heads": 4,
                "patch_size": 16,
                "temporal_patch_size": 2,
                "in_channels": 3,
                "spatial_merge_size": 2,
                "num_position_embeddings": 16,
            },
        )
        return Qwen3_5ForConditionalGeneration(cfg)
    if model_type == "glm4v":
        cfg = Glm4vConfig(
            image_token_id=99,
            video_token_id=98,
            image_start_token_id=97,
            image_end_token_id=96,
            video_start_token_id=95,
            video_end_token_id=94,
            text_config={
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "vocab_size": 200,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "mrope_section": [2, 3, 3],
                    "partial_rotary_factor": 1.0,
                },
            },
            vision_config={
                "depth": 1,
                "hidden_size": 64,
                "intermediate_size": 128,
                "out_hidden_size": 64,
                "num_heads": 4,
                "patch_size": 14,
                "temporal_patch_size": 2,
                "in_channels": 3,
                "spatial_merge_size": 2,
                "image_size": 56,
            },
        )
        return Glm4vForConditionalGeneration(cfg)
    raise ValueError(f"Unsupported model_type: {model_type}")


@pytest.mark.parametrize("model_type", ["qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_5", "glm4v"])
def test_vlm_mixed_batch_forward_parity_order_and_kwarg_isolation(model_type: str):
    """Patched VLM forward must preserve image features, isolate text kwargs, and align FSDP module order."""
    spec = VLM_MODEL_SPECS[model_type]
    hf_mod = import_module(spec.module_path)
    base_cls = getattr(hf_mod, spec.base_model_cls)

    orig_forward = base_cls.forward
    orig_get_img = getattr(base_cls, "get_image_features", None)
    orig_get_vid = getattr(base_cls, "get_video_features", None)

    try:
        model = _build_tiny_vlm(model_type).eval()
        vc = model.config.vision_config
        patch_dim = vc.in_channels * vc.temporal_patch_size * vc.patch_size**2
        input_ids = torch.tensor([[1, 2, 99, 99, 99, 99, 3, 4]], dtype=torch.long)
        pos_ids = torch.arange(8).view(1, 1, 8).expand(3, 1, 8).clone()
        pixel_values = torch.randn(16, patch_dim)
        image_grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long)

        with torch.no_grad():
            ref_img = model(
                input_ids=input_ids,
                position_ids=pos_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            ).logits
            ref_txt = model(input_ids=input_ids, position_ids=pos_ids).logits
        assert not torch.allclose(ref_img, ref_txt, atol=1e-4)

        patch_vlm_model(model_type, ulysses_sp_size=1)

        order_img: list[str] = []
        vision_seen_kwargs: list[set[str]] = []

        def _rec_embed_img(_mod, _inp):
            order_img.append("embed")

        def _rec_vis_img(_mod, _inp, kw):
            order_img.append("visual")
            vision_seen_kwargs.append(set(kw.keys()))

        h1 = model.model.get_input_embeddings().register_forward_pre_hook(_rec_embed_img)
        h2 = model.model.visual.register_forward_pre_hook(_rec_vis_img, with_kwargs=True)
        try:
            with torch.no_grad():
                cu_seqlens = torch.tensor([0, 8], dtype=torch.long)
                patched_img = model(
                    input_ids=input_ids,
                    position_ids=pos_ids,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    cu_seqlens=cu_seqlens,
                    cu_seqlens_cpu=cu_seqlens,
                ).logits
        finally:
            h1.remove()
            h2.remove()

        torch.testing.assert_close(patched_img, ref_img, atol=0.0, rtol=0.0)
        assert "cu_seqlens" not in vision_seen_kwargs[0]
        assert "cu_seqlens_cpu" not in vision_seen_kwargs[0]

        order_txt: list[str] = []

        def _rec_embed_txt(_mod, _inp):
            order_txt.append("embed")

        def _rec_vis_txt(_mod, _inp):
            order_txt.append("visual")

        h1 = model.model.get_input_embeddings().register_forward_pre_hook(_rec_embed_txt)
        h2 = model.model.visual.register_forward_pre_hook(_rec_vis_txt)
        try:
            model.train()
            model.zero_grad()
            patched_txt = model(input_ids=input_ids, position_ids=pos_ids).logits
        finally:
            h1.remove()
            h2.remove()

        torch.testing.assert_close(patched_txt.detach(), ref_txt, atol=0.0, rtol=0.0)
        assert order_img == order_txt == ["embed", "visual"]

        patched_txt.sum().backward()
        assert any(p.grad is not None for p in model.model.visual.parameters())
    finally:
        base_cls.forward = orig_forward
        if orig_get_img is not None:
            base_cls.get_image_features = orig_get_img
        if orig_get_vid is not None:
            base_cls.get_video_features = orig_get_vid


def test_glm4v_registered_and_ulysses_patched():
    """glm4v and glm4v_moe must be registered in VLM_MODEL_SPECS and support Ulysses input slicing."""
    assert "glm4v" in VLM_MODEL_SPECS
    assert "glm4v_moe" in VLM_MODEL_SPECS

    spec = VLM_MODEL_SPECS["glm4v"]
    hf_mod = import_module(spec.module_path)
    base_cls = getattr(hf_mod, spec.base_model_cls)
    text_cls = getattr(hf_mod, spec.text_model_cls)

    orig_base_fwd = base_cls.forward
    orig_get_img = base_cls.get_image_features
    orig_get_vid = base_cls.get_video_features
    orig_text_fwd = text_cls.forward
    try:
        patch_vlm_model("glm4v", ulysses_sp_size=2)
        assert getattr(base_cls.forward, "_verl_vlm_mixed_batch_patched", False)
        assert getattr(text_cls.forward, "_verl_ulysses_sliced", False)
    finally:
        base_cls.forward = orig_base_fwd
        base_cls.get_image_features = orig_get_img
        base_cls.get_video_features = orig_get_vid
        text_cls.forward = orig_text_fwd


def test_ulysses_vlm_input_slicing_handles_none_position_ids():
    """Ulysses input slicing must synthesize default full-sequence position_ids when position_ids is None."""

    class _DummyTextDecoder(torch.nn.Module):
        def forward(self, inputs_embeds=None, position_ids=None, **kwargs):
            return inputs_embeds, position_ids

    class _FakeCache:
        def __init__(self, seen: int):
            self._seen = seen

        def get_seq_length(self) -> int:
            return self._seen

    patch_vlm_for_ulysses_input_slicing(_DummyTextDecoder)
    decoder = _DummyTextDecoder()
    x = torch.randn(2, 8, 4)

    def _fake_slice_for_rank(rank: int):
        def _slice(tensor, dim, padding=True):
            assert not padding
            chunks = tensor.chunk(2, dim=dim)
            return chunks[rank]

        return _slice

    with (
        patch("verl.workers.engine.fsdp.models.ulysses.get_ulysses_sequence_parallel_world_size", return_value=2),
        patch("verl.workers.engine.fsdp.models.ulysses.slice_input_tensor", side_effect=_fake_slice_for_rank(0)),
    ):
        emb0, pos0 = decoder(inputs_embeds=x, position_ids=None)
        _, pos0_cached = decoder(inputs_embeds=x, position_ids=None, past_key_values=_FakeCache(10))

    with (
        patch("verl.workers.engine.fsdp.models.ulysses.get_ulysses_sequence_parallel_world_size", return_value=2),
        patch("verl.workers.engine.fsdp.models.ulysses.slice_input_tensor", side_effect=_fake_slice_for_rank(1)),
    ):
        emb1, pos1 = decoder(inputs_embeds=x, position_ids=None)
        _, pos1_cached = decoder(inputs_embeds=x, position_ids=None, past_key_values=_FakeCache(10))

    assert emb0.shape == (2, 4, 4)
    assert emb1.shape == (2, 4, 4)
    assert torch.equal(pos0, torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]]))
    assert torch.equal(pos1, torch.tensor([[4, 5, 6, 7], [4, 5, 6, 7]]))
    assert torch.equal(pos0_cached, torch.tensor([[10, 11, 12, 13], [10, 11, 12, 13]]))
    assert torch.equal(pos1_cached, torch.tensor([[14, 15, 16, 17], [14, 15, 16, 17]]))


def test_supports_packed_cu_seqlens_and_monkey_patch_flag(monkeypatch):
    from types import SimpleNamespace

    from verl.workers.engine.fsdp.models import monkey_patch as monkey_patch_mod
    from verl.workers.engine.fsdp.models import qwen3_5 as qwen3_5_mod
    from verl.workers.engine.fsdp.transformer_impl import _supports_packed_cu_seqlens

    class _KwargsOnlyModel(torch.nn.Module):
        def __init__(self, model_type: str):
            super().__init__()
            self.config = SimpleNamespace(
                model_type=model_type,
                num_attention_heads=4,
                num_key_value_heads=4,
            )

        def forward(self, input_ids=None, **kwargs):
            return input_ids

    class _ExplicitCuSeqlensModel(torch.nn.Module):
        def forward(self, input_ids=None, cu_seqlens=None):
            return input_ids

    assert _supports_packed_cu_seqlens(_KwargsOnlyModel("qwen3")) is False
    assert _supports_packed_cu_seqlens(_ExplicitCuSeqlensModel()) is True

    flagged = _KwargsOnlyModel("qwen3_5_moe")
    flagged._verl_accepts_packed_cu_seqlens = True
    assert _supports_packed_cu_seqlens(flagged) is True

    patched_types = []
    monkeypatch.setattr(monkey_patch_mod, "validate_ulysses_heads", lambda *args, **kwargs: None)
    monkeypatch.setattr(monkey_patch_mod, "patch_vlm_model", lambda *args, **kwargs: None)
    monkeypatch.setattr(monkey_patch_mod, "patch_flash_attention_for_ulysses", lambda: None)
    monkeypatch.setattr(monkey_patch_mod, "patch_forward_with_backends", lambda *args, **kwargs: None)
    monkeypatch.setattr(qwen3_5_mod, "patch_qwen3_5_linear_attention", lambda mt: patched_types.append(mt))

    qwen35_model = _KwargsOnlyModel("qwen3_5_moe")
    monkey_patch_mod.apply_monkey_patch(qwen35_model, ulysses_sp_size=1, use_remove_padding=True)
    assert patched_types == ["qwen3_5_moe"]
    assert getattr(qwen35_model, "_verl_accepts_packed_cu_seqlens", False) is True
    assert _supports_packed_cu_seqlens(qwen35_model) is True

    dense_model = _KwargsOnlyModel("qwen3")
    monkey_patch_mod.apply_monkey_patch(dense_model, ulysses_sp_size=1, use_remove_padding=True)
    assert getattr(dense_model, "_verl_accepts_packed_cu_seqlens", False) is False
    assert _supports_packed_cu_seqlens(dense_model) is False
