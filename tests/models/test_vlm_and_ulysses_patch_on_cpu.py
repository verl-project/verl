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

from verl.workers.engine.fsdp.models.ulysses import (
    _ulysses_flash_attention_forward,
    patch_vlm_for_ulysses_input_slicing,
    prepare_flash_attention_kwargs_from_position_ids,
)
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


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"])
@pytest.mark.parametrize("use_fused_kernels", [False, True])
def test_qwen3_5_apply_monkey_patch_enables_packed_cu_seqlens_and_isolates_sequences(
    model_type: str, use_fused_kernels: bool
):
    """Text-only and VLM Qwen3.5 / Qwen3.5-MoE models must be patched and receive packed cu_seqlens."""
    from types import SimpleNamespace

    from tensordict import TensorDict
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5ForCausalLM,
        Qwen3_5ForConditionalGeneration,
        Qwen3_5GatedDeltaNet,
    )
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig, Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeDecoderLayer,
        Qwen3_5MoeForCausalLM,
        Qwen3_5MoeForConditionalGeneration,
        Qwen3_5MoeGatedDeltaNet,
    )

    from verl.utils.tensor import tensordict_utils as tu
    from verl.workers.engine.fsdp.models.monkey_patch import apply_monkey_patch, supports_packed_cu_seqlens
    from verl.workers.engine.fsdp.models.qwen3_5 import (
        qwen3_5_decoder_layer_forward,
        qwen3_5_gated_delta_net_forward,
    )
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    torch.manual_seed(0)
    common_text = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "linear_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        attn_implementation="sdpa",
    )
    common_vision = dict(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        out_hidden_size=32,
        num_heads=4,
        patch_size=16,
        temporal_patch_size=2,
        in_channels=3,
        spatial_merge_size=2,
        num_position_embeddings=16,
    )
    if model_type == "qwen3_5_text":
        model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**common_text)).eval()
        layer_cls, attn_cls = Qwen3_5DecoderLayer, Qwen3_5GatedDeltaNet
    elif model_type == "qwen3_5":
        model = Qwen3_5ForConditionalGeneration(
            Qwen3_5Config(
                image_token_id=61,
                video_token_id=60,
                vision_start_token_id=59,
                vision_end_token_id=58,
                text_config=common_text,
                vision_config=common_vision,
            )
        ).eval()
        layer_cls, attn_cls = Qwen3_5DecoderLayer, Qwen3_5GatedDeltaNet
    elif model_type == "qwen3_5_moe_text":
        model = Qwen3_5MoeForCausalLM(
            Qwen3_5MoeTextConfig(
                **common_text,
                num_experts=4,
                num_experts_per_tok=2,
                moe_intermediate_size=32,
                shared_expert_intermediate_size=32,
            )
        ).eval()
        layer_cls, attn_cls = Qwen3_5MoeDecoderLayer, Qwen3_5MoeGatedDeltaNet
    else:
        model = Qwen3_5MoeForConditionalGeneration(
            Qwen3_5MoeConfig(
                image_token_id=61,
                video_token_id=60,
                vision_start_token_id=59,
                vision_end_token_id=58,
                text_config={
                    **common_text,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 32,
                    "shared_expert_intermediate_size": 32,
                },
                vision_config=common_vision,
            )
        ).eval()
        layer_cls, attn_cls = Qwen3_5MoeDecoderLayer, Qwen3_5MoeGatedDeltaNet

    orig_layer_fwd = layer_cls.forward
    orig_attn_fwd = attn_cls.forward
    try:
        with (
            patch(
                "verl.workers.engine.fsdp.models.fused_kernel.resolve_and_validate_fused_backend",
                return_value="triton",
            ),
            patch("verl.workers.engine.fsdp.models.fused_kernel.validate_fused_backend_for_head"),
        ):
            apply_monkey_patch(
                model=model,
                ulysses_sp_size=1,
                use_remove_padding=True,
                use_fused_kernels=use_fused_kernels,
                fused_kernels_backend="triton" if use_fused_kernels else None,
            )

        assert layer_cls.forward is qwen3_5_decoder_layer_forward
        assert attn_cls.forward is qwen3_5_gated_delta_net_forward
        assert supports_packed_cu_seqlens(model) is True
        # Wrapper shells (e.g. PEFT or FSDPTurbo) around the patched model must still resolve True.
        assert supports_packed_cu_seqlens(SimpleNamespace(base_model=SimpleNamespace(model=model))) is True

        if use_fused_kernels:
            return

        # Verify FSDPEngineWithLMHead.prepare_model_inputs supplies cu_seqlens when enabled via
        # supports_packed_cu_seqlens, preventing cross-sequence conv1d/DeltaNet leakage on CPU.
        engine = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
        engine.use_remove_padding = True
        engine.use_fused_kernels = False
        engine.use_ulysses_sp = False
        engine.ulysses_sequence_parallel_size = 1
        engine.pad_to_length = False
        engine.pad_to_length_bucket = 1
        engine.pass_packed_cu_seqlens = supports_packed_cu_seqlens(model)
        engine.model_config = SimpleNamespace(use_fused_kernels=False)

        seq_a1 = torch.randint(1, 50, (8,), dtype=torch.long)
        seq_a2 = torch.randint(1, 50, (8,), dtype=torch.long)
        seq_b = torch.randint(1, 50, (8,), dtype=torch.long)
        pos_row = torch.arange(8, dtype=torch.long)

        def _pack(seq_a: torch.Tensor) -> dict:
            td = TensorDict(
                {
                    "input_ids": torch.nested.as_nested_tensor([seq_a, seq_b], layout=torch.jagged),
                    "position_ids": torch.nested.as_nested_tensor([pos_row, pos_row], layout=torch.jagged),
                },
                batch_size=[2],
            )
            tu.assign_non_tensor(td, use_remove_padding=True, temperature=1.0)
            model_inputs, _ = engine.prepare_model_inputs(td)
            return model_inputs

        inputs_1 = _pack(seq_a1)
        inputs_2 = _pack(seq_a2)
        assert "cu_seqlens" in inputs_1 and "cu_seqlens_cpu" in inputs_1
        assert torch.equal(inputs_1["cu_seqlens"], torch.tensor([0, 8, 16], dtype=torch.int32))

        with torch.no_grad():
            logits_b1 = model(**inputs_1, use_cache=False).logits[:, 8:, :]
            logits_b2 = model(**inputs_2, use_cache=False).logits[:, 8:, :]
        torch.testing.assert_close(logits_b1, logits_b2, atol=1e-5, rtol=1e-5)
    finally:
        layer_cls.forward = orig_layer_fwd
        attn_cls.forward = orig_attn_fwd


def test_supports_packed_cu_seqlens_fallback_and_fsdp_turbo_preservation():
    """Unpatched models fall back to forward signature; FSDPTurbo preserves prior opt-in."""
    from types import SimpleNamespace

    from verl.workers.engine.fsdp.models.monkey_patch import supports_packed_cu_seqlens

    class _NoCuSeqlens(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            return input_ids

    class _ExplicitCuSeqlens(torch.nn.Module):
        def forward(self, input_ids, cu_seqlens=None):
            return input_ids

    assert supports_packed_cu_seqlens(_NoCuSeqlens()) is False
    assert supports_packed_cu_seqlens(_ExplicitCuSeqlens()) is True

    patched = _NoCuSeqlens()
    patched._verl_accepts_packed_cu_seqlens = True
    assert supports_packed_cu_seqlens(patched) is True
    assert supports_packed_cu_seqlens(SimpleNamespace(model=patched)) is True


def test_qwen3_5_hub_kernel_fallback_detection_through_callable_module_wrapper():
    """Callable-module wrappers (e.g. kernels Func nn.Module) must still expose hub fallback vs native state."""
    from verl.workers.engine.fsdp.models.qwen3_5 import _call_accepts_kwarg, _is_hub_kernel_fallback

    def _make_hub_wrapper(is_new_implementation: bool):
        def _wrapped(*args, **kwargs):
            return is_new_implementation

        return _wrapped

    def _wrap_as_func_module(func):
        class Func(torch.nn.Module):
            def forward(self, *args, **kwargs):
                return func(*args, **kwargs)

        return Func()

    fallback_fn = _make_hub_wrapper(is_new_implementation=False)
    native_fn = _make_hub_wrapper(is_new_implementation=True)
    fallback_mod = _wrap_as_func_module(fallback_fn)
    native_mod = _wrap_as_func_module(native_fn)

    assert _is_hub_kernel_fallback(fallback_fn) is True
    assert _is_hub_kernel_fallback(fallback_mod) is True
    assert _call_accepts_kwarg(fallback_mod, "cu_seqlens") is False
    assert _call_accepts_kwarg(fallback_mod, "seq_idx") is False

    assert _is_hub_kernel_fallback(native_fn) is False
    assert _is_hub_kernel_fallback(native_mod) is False
    assert _call_accepts_kwarg(native_mod, "cu_seqlens") is True
    assert _call_accepts_kwarg(native_mod, "seq_idx") is True

    # If kernels.kernelize replaces Func.forward with a native kernel method, stay on the fast path.
    class _KernelizedNative(torch.nn.Module):
        def forward(self, query, key, value, cu_seqlens=None):
            return query

    kernelized = _KernelizedNative()
    assert _is_hub_kernel_fallback(kernelized) is False
    assert _call_accepts_kwarg(kernelized, "cu_seqlens") is True
    assert _call_accepts_kwarg(kernelized, "cp_context") is False


def test_prepare_flash_attention_kwargs_from_position_ids():
    packed_2d = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4]], dtype=torch.long)
    kwargs_2d = prepare_flash_attention_kwargs_from_position_ids(packed_2d)
    assert set(kwargs_2d.keys()) == {"cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"}
    torch.testing.assert_close(kwargs_2d["cu_seq_lens_q"], torch.tensor([0, 3, 8], dtype=torch.int32))
    torch.testing.assert_close(kwargs_2d["cu_seq_lens_k"], torch.tensor([0, 3, 8], dtype=torch.int32))
    assert kwargs_2d["max_length_q"] == 5 and type(kwargs_2d["max_length_q"]) is int
    assert kwargs_2d["max_length_k"] == 5 and type(kwargs_2d["max_length_k"]) is int

    # 4-row mRoPE layout: row 0 holds 1D text position IDs; rows 1:4 may repeat 0s for image tokens.
    mrope_4d = torch.stack(
        [
            packed_2d,
            torch.zeros_like(packed_2d),
            torch.zeros_like(packed_2d),
            torch.zeros_like(packed_2d),
        ],
        dim=0,
    )
    kwargs_4d = prepare_flash_attention_kwargs_from_position_ids(mrope_4d)
    torch.testing.assert_close(kwargs_4d["cu_seq_lens_q"], torch.tensor([0, 3, 8], dtype=torch.int32))
    assert kwargs_4d["max_length_q"] == 5

    # Unsupported / non-packed shapes must return empty dict without invoking prepare_fa_kwargs_from_position_ids.
    assert prepare_flash_attention_kwargs_from_position_ids(None) == {}
    assert prepare_flash_attention_kwargs_from_position_ids(torch.empty((1, 0), dtype=torch.long)) == {}
    assert prepare_flash_attention_kwargs_from_position_ids(torch.zeros((2, 8), dtype=torch.long)) == {}
    assert prepare_flash_attention_kwargs_from_position_ids(torch.zeros((3, 1, 8), dtype=torch.long)) == {}

    contiguous_zero = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    offset_single = torch.tensor([[8, 9, 10, 11]], dtype=torch.long)
    offset_mrope_4d = torch.stack([offset_single] + [torch.zeros_like(offset_single)] * 3, dim=0)
    with patch(
        "verl.workers.engine.fsdp.models.ulysses.prepare_fa_kwargs_from_position_ids",
        side_effect=AssertionError("should not be called for non-packed sequences"),
    ):
        assert prepare_flash_attention_kwargs_from_position_ids(contiguous_zero) == {}
        assert prepare_flash_attention_kwargs_from_position_ids(offset_single) == {}
        assert prepare_flash_attention_kwargs_from_position_ids(offset_mrope_4d) == {}


def test_ulysses_flash_attention_skips_all_gather_with_precomputed_varlen_kwargs():
    query = torch.randn(1, 4, 4, 8)
    key = torch.randn(1, 4, 4, 8)
    value = torch.randn(1, 4, 4, 8)
    sliced_pos = torch.tensor([[0, 1, 2, 0]], dtype=torch.long)
    cu_seq_lens = torch.tensor([0, 3, 8], dtype=torch.int32)
    captured: dict = {}

    def _fake_gather_seq(tensor, seq_dim, head_dim):
        return tensor.repeat(1, 2, 1, 1)[:, :, : tensor.size(2) // 2, :]

    def _fake_gather_heads(tensor, seq_dim, head_dim):
        return tensor[:, : tensor.size(1) // 2, :, :].repeat(1, 1, 2, 1)

    def _fake_fa(q_in, k_in, v_in, attention_mask, query_length, *args, position_ids=None, **kwargs):
        captured["query_length"] = query_length
        captured["position_ids"] = position_ids
        captured["kwargs"] = kwargs
        return q_in

    with (
        patch("verl.workers.engine.fsdp.models.ulysses.get_ulysses_sequence_parallel_world_size", return_value=2),
        patch(
            "verl.workers.engine.fsdp.models.ulysses.gather_seq_scatter_heads", side_effect=_fake_gather_seq
        ) as mock_pre_a2a,
        patch(
            "verl.workers.engine.fsdp.models.ulysses.gather_heads_scatter_seq", side_effect=_fake_gather_heads
        ) as mock_post_a2a,
        patch("verl.workers.engine.fsdp.models.ulysses._flash_attention_forward", side_effect=_fake_fa),
        patch("torch.distributed.all_gather") as mock_all_gather,
    ):
        output = _ulysses_flash_attention_forward(
            query,
            key,
            value,
            None,
            4,
            position_ids=sliced_pos,
            cu_seq_lens_q=cu_seq_lens,
            cu_seq_lens_k=cu_seq_lens,
            max_length_q=5,
            max_length_k=5,
        )

    assert output.shape == query.shape
    assert mock_pre_a2a.call_count == 3
    assert mock_post_a2a.call_count == 1
    mock_all_gather.assert_not_called()
    assert captured["query_length"] == 8
    assert captured["position_ids"] is None
    assert captured["kwargs"]["max_length_q"] == 5
    torch.testing.assert_close(captured["kwargs"]["cu_seq_lens_q"], cu_seq_lens)


def test_ulysses_flash_attention_falls_back_to_all_gather_without_varlen_kwargs():
    query = torch.randn(1, 4, 4, 8)
    key = torch.randn(1, 4, 4, 8)
    value = torch.randn(1, 4, 4, 8)
    sliced_pos = torch.tensor([[0, 1, 2, 0]], dtype=torch.long)
    captured: dict = {}

    def _fake_gather_seq(tensor, seq_dim, head_dim):
        return tensor.repeat(1, 2, 1, 1)[:, :, : tensor.size(2) // 2, :]

    def _fake_gather_heads(tensor, seq_dim, head_dim):
        return tensor[:, : tensor.size(1) // 2, :, :].repeat(1, 1, 2, 1)

    def _fake_all_gather(tensor_list, tensor, group=None):
        tensor_list[0].copy_(tensor)
        tensor_list[1].copy_(torch.tensor([[1, 2, 3, 4]], dtype=torch.long))

    def _fake_fa(q_in, k_in, v_in, attention_mask, query_length, *args, position_ids=None, **kwargs):
        captured["position_ids"] = position_ids
        return q_in

    with (
        patch("verl.workers.engine.fsdp.models.ulysses.get_ulysses_sequence_parallel_world_size", return_value=2),
        patch("verl.workers.engine.fsdp.models.ulysses.get_ulysses_sequence_parallel_group", return_value="fake_group"),
        patch("verl.workers.engine.fsdp.models.ulysses.gather_seq_scatter_heads", side_effect=_fake_gather_seq),
        patch("verl.workers.engine.fsdp.models.ulysses.gather_heads_scatter_seq", side_effect=_fake_gather_heads),
        patch("verl.workers.engine.fsdp.models.ulysses._flash_attention_forward", side_effect=_fake_fa),
        patch("torch.distributed.all_gather", side_effect=_fake_all_gather) as mock_all_gather,
    ):
        output = _ulysses_flash_attention_forward(query, key, value, None, 4, position_ids=sliced_pos)

    assert output.shape == query.shape
    mock_all_gather.assert_called_once()
    torch.testing.assert_close(captured["position_ids"], torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4]], dtype=torch.long))


def test_ulysses_flash_attention_vit_skips_sp_when_position_ids_none():
    query = torch.randn(1, 6, 4, 8)
    key = torch.randn(1, 6, 4, 8)
    value = torch.randn(1, 6, 4, 8)
    vit_cu_seq_lens = torch.tensor([0, 6], dtype=torch.int32)

    with (
        patch("verl.workers.engine.fsdp.models.ulysses.get_ulysses_sequence_parallel_world_size", return_value=2),
        patch("verl.workers.engine.fsdp.models.ulysses.gather_seq_scatter_heads") as mock_pre_a2a,
        patch("verl.workers.engine.fsdp.models.ulysses.gather_heads_scatter_seq") as mock_post_a2a,
        patch(
            "verl.workers.engine.fsdp.models.ulysses._flash_attention_forward",
            side_effect=lambda query_in, *args, **kwargs: query_in,
        ),
        patch("torch.distributed.all_gather") as mock_all_gather,
    ):
        output = _ulysses_flash_attention_forward(
            query,
            key,
            value,
            None,
            6,
            position_ids=None,
            cu_seq_lens_q=vit_cu_seq_lens,
            cu_seq_lens_k=vit_cu_seq_lens,
            max_length_q=6,
            max_length_k=6,
        )

    assert output.shape == query.shape
    mock_pre_a2a.assert_not_called()
    mock_post_a2a.assert_not_called()
    mock_all_gather.assert_not_called()


def test_ulysses_vlm_input_slicing_precomputes_varlen_kwargs_for_packed_inputs():
    class _DummyTextDecoder(torch.nn.Module):
        def forward(self, inputs_embeds=None, position_ids=None, **kwargs):
            return inputs_embeds, position_ids, kwargs

    patch_vlm_for_ulysses_input_slicing(_DummyTextDecoder)
    decoder = _DummyTextDecoder()
    packed_embeds = torch.randn(1, 8, 4)
    packed_pos = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4]], dtype=torch.long)

    def _slice_rank0(tensor, dim, padding=True):
        assert not padding
        return tensor.chunk(2, dim=dim)[0]

    with (
        patch("verl.workers.engine.fsdp.models.ulysses.get_ulysses_sequence_parallel_world_size", return_value=2),
        patch("verl.workers.engine.fsdp.models.ulysses.slice_input_tensor", side_effect=_slice_rank0),
    ):
        sliced_emb, sliced_pos, seen_kwargs = decoder(inputs_embeds=packed_embeds, position_ids=packed_pos)

    assert sliced_emb.shape == (1, 4, 4)
    torch.testing.assert_close(sliced_pos, torch.tensor([[0, 1, 2, 0]], dtype=torch.long))
    torch.testing.assert_close(seen_kwargs["cu_seq_lens_q"], torch.tensor([0, 3, 8], dtype=torch.int32))
    assert seen_kwargs["max_length_q"] == 5

    # Single contiguous sequence with offset positions must keep the non-packed fallback.
    offset_embeds = torch.randn(1, 4, 4)
    offset_pos = torch.tensor([[8, 9, 10, 11]], dtype=torch.long)
    with (
        patch("verl.workers.engine.fsdp.models.ulysses.get_ulysses_sequence_parallel_world_size", return_value=2),
        patch("verl.workers.engine.fsdp.models.ulysses.slice_input_tensor", side_effect=_slice_rank0),
        patch(
            "verl.workers.engine.fsdp.models.ulysses.prepare_fa_kwargs_from_position_ids",
            side_effect=AssertionError("should not be called for non-packed sequences"),
        ),
    ):
        sliced_offset_emb, sliced_offset_pos, offset_kwargs = decoder(
            inputs_embeds=offset_embeds, position_ids=offset_pos
        )

    assert sliced_offset_emb.shape == (1, 2, 4)
    torch.testing.assert_close(sliced_offset_pos, torch.tensor([[8, 9]], dtype=torch.long))
    assert "cu_seq_lens_q" not in offset_kwargs


def test_fsdp_prepare_model_inputs_precomputes_varlen_kwargs():
    from types import SimpleNamespace

    from tensordict import TensorDict

    from verl.utils.dataset.dataset_utils import DatasetPadMode
    from verl.utils.tensor import tensordict_utils as tu
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    def _make_mb(rows: list[list[int]], pos_rows=None):
        input_ids = torch.nested.as_nested_tensor(
            [torch.tensor(row, dtype=torch.long) for row in rows], layout=torch.jagged
        )
        if pos_rows is None:
            position_ids = torch.nested.as_nested_tensor(
                [torch.arange(len(row), dtype=torch.long) for row in rows], layout=torch.jagged
            )
        else:
            position_ids = pos_rows
        micro_batch = TensorDict(
            {
                "input_ids": input_ids,
                "position_ids": position_ids,
                "temperature": torch.ones(len(rows)),
            },
            batch_size=[len(rows)],
        )
        tu.assign_non_tensor(
            micro_batch,
            use_remove_padding=True,
            use_fused_kernels=False,
            pad_mode=DatasetPadMode.NO_PADDING,
        )
        return micro_batch

    class _DummyTextModel(torch.nn.Module):
        def __init__(self, model_type="qwen2", has_vision=False):
            super().__init__()
            attrs = {"model_type": model_type}
            if has_vision:
                attrs["vision_config"] = SimpleNamespace()
            self.config = SimpleNamespace(**attrs)

        def forward(self, input_ids=None, **kwargs):
            return input_ids

    # 1) SP=4 with sp_pad_size > 0: total_nnz=5 (lengths 3, 2) -> padded to 8 with trailing pad segment [0, 1, 2].
    engine_sp = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
    engine_sp.module = _DummyTextModel()
    engine_sp.pad_to_length = False
    engine_sp.use_ulysses_sp = True
    engine_sp.ulysses_sequence_parallel_size = 4

    def _fake_slice_rank1(tensor, dim, padding=False):
        return tensor.chunk(4, dim=dim)[1]

    with (
        patch("verl.workers.engine.fsdp.transformer_impl.slice_input_tensor", side_effect=_fake_slice_rank1),
        patch("verl.workers.engine.fsdp.utils.ulysses.slice_input_tensor", side_effect=_fake_slice_rank1),
    ):
        inputs_sp, output_args_sp = engine_sp.prepare_model_inputs(_make_mb([[10, 11, 12], [20, 21]]))

    assert output_args_sp["pad_size"] == 3
    assert inputs_sp["position_ids"].shape == (1, 2)
    torch.testing.assert_close(inputs_sp["cu_seq_lens_q"], torch.tensor([0, 3, 5, 8], dtype=torch.int32))
    torch.testing.assert_close(inputs_sp["cu_seq_lens_k"], torch.tensor([0, 3, 5, 8], dtype=torch.int32))
    assert inputs_sp["max_length_q"] == 3
    assert inputs_sp["max_length_k"] == 3

    # 2) Registered VLM (qwen3_vl) with 4-row mRoPE -> precomputes varlen kwargs from row 0.
    engine_vlm = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
    engine_vlm.module = _DummyTextModel(model_type="qwen3_vl", has_vision=True)
    engine_vlm.pad_to_length = False
    engine_vlm.use_ulysses_sp = False
    # Prepare 3D nested position_ids matching engine contract: values().unsqueeze(1) -> (4, 1, total_nnz)
    mrope_values = torch.stack(
        [
            torch.tensor([0, 1, 2, 0, 1], dtype=torch.long),
            torch.zeros(5, dtype=torch.long),
            torch.zeros(5, dtype=torch.long),
            torch.zeros(5, dtype=torch.long),
        ],
        dim=0,
    )

    class _FakeNestedPos:
        def dim(self):
            return 3

        def values(self):
            return mrope_values

    mb_vlm = _make_mb([[10, 11, 12], [20, 21]])
    mb_vlm_dict = {
        "input_ids": mb_vlm["input_ids"],
        "position_ids": _FakeNestedPos(),
        "temperature": mb_vlm["temperature"],
        "use_remove_padding": True,
        "use_fused_kernels": False,
        "pad_mode": DatasetPadMode.NO_PADDING,
    }
    inputs_vlm, _ = engine_vlm.prepare_model_inputs(mb_vlm_dict)
    torch.testing.assert_close(inputs_vlm["cu_seq_lens_q"], torch.tensor([0, 3, 5], dtype=torch.int32))
    assert inputs_vlm["max_length_q"] == 3

    # 3) Unregistered VLM -> skips varlen kwargs to avoid leaking into an unpatched vision encoder.
    engine_unreg_vlm = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
    engine_unreg_vlm.module = _DummyTextModel(model_type="custom_unregistered_vlm", has_vision=True)
    engine_unreg_vlm.pad_to_length = False
    engine_unreg_vlm.use_ulysses_sp = False
    inputs_unreg, _ = engine_unreg_vlm.prepare_model_inputs(_make_mb([[10, 11, 12], [20, 21]]))
    assert "cu_seq_lens_q" not in inputs_unreg

    # 4) VeOmni subclass (_veomni_handles_position_ids=True) -> defers varlen kwargs to VeOmni.
    engine_veomni = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
    engine_veomni.module = _DummyTextModel()
    engine_veomni.pad_to_length = False
    engine_veomni.use_ulysses_sp = False
    engine_veomni._veomni_handles_position_ids = True
    inputs_veomni, _ = engine_veomni.prepare_model_inputs(_make_mb([[10, 11, 12], [20, 21]]))
    assert "cu_seq_lens_q" not in inputs_veomni
