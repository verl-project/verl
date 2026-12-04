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
"""CPU unit tests for Qwen3.5 / Qwen3.5-MoE packed linear-attention monkey patches."""

from functools import wraps
from importlib import import_module

import pytest
import torch
from accelerate.hooks import ModelHook, add_hook_to_module
from transformers import Qwen2Config, Qwen2ForCausalLM

from verl.workers.engine.fsdp.models.monkey_patch import apply_monkey_patch, module_accepts_packed_cu_seqlens
from verl.workers.engine.fsdp.models.qwen3_5 import (
    QWEN3_5_MODEL_TYPES,
    _call_accepts_kwarg,
    patch_qwen3_5_linear_attention,
)

qwen35_cfg_mod = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")
qwen35_mod = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
qwen35_moe_cfg_mod = pytest.importorskip("transformers.models.qwen3_5_moe.configuration_qwen3_5_moe")
qwen35_moe_mod = pytest.importorskip("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")


def _text_cfg_dict(moe: bool = False) -> dict:
    cfg = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_conv_kernel_dim": 4,
        "layer_types": ["linear_attention", "full_attention"],
        "attn_implementation": "eager",
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [2, 3, 3],
            "mrope_interleaved": True,
            "partial_rotary_factor": 1.0,
        },
    }
    if moe:
        cfg.update(
            {
                "moe_intermediate_size": 64,
                "shared_expert_intermediate_size": 64,
                "num_experts": 4,
                "num_experts_per_tok": 2,
            }
        )
    return cfg


def _vision_cfg_dict() -> dict:
    return {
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
    }


def _build_qwen35_model(model_type: str) -> torch.nn.Module:
    torch.manual_seed(42)
    if model_type == "qwen3_5_text":
        cfg = qwen35_cfg_mod.Qwen3_5TextConfig(**_text_cfg_dict(moe=False))
        cfg._attn_implementation = "eager"
        return qwen35_mod.Qwen3_5ForCausalLM(cfg)
    if model_type == "qwen3_5":
        cfg = qwen35_cfg_mod.Qwen3_5Config(
            image_token_id=99,
            video_token_id=98,
            vision_start_token_id=97,
            vision_end_token_id=96,
            text_config=_text_cfg_dict(moe=False),
            vision_config=_vision_cfg_dict(),
            attn_implementation="eager",
        )
        return qwen35_mod.Qwen3_5ForConditionalGeneration(cfg)
    if model_type == "qwen3_5_moe_text":
        cfg = qwen35_moe_cfg_mod.Qwen3_5MoeTextConfig(**_text_cfg_dict(moe=True))
        cfg._attn_implementation = "eager"
        return qwen35_moe_mod.Qwen3_5MoeForCausalLM(cfg)
    if model_type == "qwen3_5_moe":
        cfg = qwen35_moe_cfg_mod.Qwen3_5MoeConfig(
            image_token_id=99,
            video_token_id=98,
            vision_start_token_id=97,
            vision_end_token_id=96,
            text_config=_text_cfg_dict(moe=True),
            vision_config=_vision_cfg_dict(),
            attn_implementation="eager",
        )
        return qwen35_moe_mod.Qwen3_5MoeForConditionalGeneration(cfg)
    raise ValueError(f"Unsupported model_type: {model_type}")


@pytest.fixture()
def restore_qwen35_classes():
    targets = []
    for mod_name, prefix in (
        ("transformers.models.qwen3_5.modeling_qwen3_5", "Qwen3_5"),
        ("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe", "Qwen3_5Moe"),
    ):
        mod = import_module(mod_name)
        dec_cls = getattr(mod, f"{prefix}DecoderLayer")
        gdn_cls = getattr(mod, f"{prefix}GatedDeltaNet")
        base_cls = getattr(mod, f"{prefix}Model")
        targets.append(
            (
                dec_cls,
                dec_cls.forward,
                gdn_cls,
                gdn_cls.forward,
                getattr(gdn_cls, "_verl_orig_gdn_forward", None),
                base_cls,
                base_cls.forward,
                getattr(base_cls, "get_image_features", None),
                getattr(base_cls, "get_video_features", None),
            )
        )
    yield
    for dec_cls, dec_fwd, gdn_cls, gdn_fwd, orig_gdn_fwd, base_cls, base_fwd, get_img, get_vid in targets:
        dec_cls.forward = dec_fwd
        gdn_cls.forward = gdn_fwd
        if orig_gdn_fwd is None and hasattr(gdn_cls, "_verl_orig_gdn_forward"):
            delattr(gdn_cls, "_verl_orig_gdn_forward")
        elif orig_gdn_fwd is not None:
            gdn_cls._verl_orig_gdn_forward = orig_gdn_fwd
        base_cls.forward = base_fwd
        if get_img is not None:
            base_cls.get_image_features = get_img
        if get_vid is not None:
            base_cls.get_video_features = get_vid


def test_call_accepts_kwarg_rejects_hf_pytorch_fallback_wrappers():
    """HF @use_kernel_func_from_hub_with_fallback wraps torch_function(**kwargs); fallback must return False."""

    def _make_fake_hf_fallback(is_new_implementation: bool, applicable_params: tuple[str, ...]):
        def torch_function(x, **kwargs):
            return x

        def implementation(x, seq_idx=None, cu_seqlens=None):
            return x

        @wraps(torch_function)
        def wrapped(*args, **kwargs):
            if not is_new_implementation:
                return torch_function(*args, **kwargs)
            filtered = {k: v for k, v in kwargs.items() if k in applicable_params}
            return implementation(*args, **filtered)

        return wrapped

    fallback_conv = _make_fake_hf_fallback(False, ("x", "kwargs"))
    fast_conv = _make_fake_hf_fallback(True, ("x", "seq_idx"))
    assert not _call_accepts_kwarg(fallback_conv, "seq_idx")
    assert _call_accepts_kwarg(fast_conv, "seq_idx")
    assert not _call_accepts_kwarg(fast_conv, "cp_context")
    assert not _call_accepts_kwarg(None, "seq_idx")
    for fn, kwarg in (
        (qwen35_mod.causal_conv1d_fn, "seq_idx"),
        (qwen35_mod.torch_chunk_gated_delta_rule, "cu_seqlens"),
    ):
        if getattr(fn, "__closure__", None):
            closure_map = dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__), strict=False))
            if not closure_map.get("is_new_implementation", False):
                assert not _call_accepts_kwarg(fn, kwarg)


@pytest.mark.parametrize("model_type", QWEN3_5_MODEL_TYPES)
def test_apply_monkey_patch_enables_packed_cu_seqlens_for_all_qwen35_variants(model_type: str, restore_qwen35_classes):
    model = _build_qwen35_model(model_type)
    apply_monkey_patch(model, ulysses_sp_size=1, use_remove_padding=False, use_fused_kernels=False)

    assert module_accepts_packed_cu_seqlens(model)

    class _OuterWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids=None, **kwargs):
            return self.inner(input_ids=input_ids, **kwargs)

    assert module_accepts_packed_cu_seqlens(_OuterWrapper(model))

    qwen2 = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    )
    apply_monkey_patch(qwen2, ulysses_sp_size=1, use_remove_padding=False, use_fused_kernels=False)
    assert not module_accepts_packed_cu_seqlens(qwen2)


@pytest.mark.parametrize("model_type", ["qwen3_5_text", "qwen3_5_moe_text"])
def test_packed_linear_attention_isolates_sequences_in_forward_and_backward(model_type: str, restore_qwen35_classes):
    """Perturbing sample A in a packed [sample_A, sample_B] batch must not leak into sample B's linear-attn state."""
    model = _build_qwen35_model(model_type).eval()
    # Isolate linear-attention behavior deterministically across packed samples.
    for layer in model.model.layers:
        if getattr(layer, "block_type", None) == "full_attention":
            for param in layer.self_attn.parameters():
                torch.nn.init.zeros_(param)

    apply_monkey_patch(model, ulysses_sp_size=1, use_remove_padding=False, use_fused_kernels=False)
    assert module_accepts_packed_cu_seqlens(model)

    seq_a1 = torch.tensor([[5, 11, 23, 37, 41]], dtype=torch.long)
    seq_a2 = torch.tensor([[91, 82, 73, 64, 55]], dtype=torch.long)
    seq_b = torch.tensor([[7, 19, 31, 43, 59, 61]], dtype=torch.long)
    len_a, len_b = seq_a1.shape[1], seq_b.shape[1]

    cu_seqlens = torch.tensor([0, len_a, len_a + len_b], dtype=torch.long)
    pos_packed = torch.cat([torch.arange(len_a), torch.arange(len_b)], dim=0).unsqueeze(0)
    pos_b = torch.arange(len_b).unsqueeze(0)

    # Verify that omitting cu_seqlens DOES leak linear-attention state from seq_a into seq_b.
    with torch.no_grad():
        leaked_1 = model(
            input_ids=torch.cat([seq_a1, seq_b], dim=1),
            position_ids=pos_packed,
            use_cache=False,
        ).logits[:, len_a:]
        leaked_2 = model(
            input_ids=torch.cat([seq_a2, seq_b], dim=1),
            position_ids=pos_packed,
            use_cache=False,
        ).logits[:, len_a:]
    assert (leaked_1 - leaked_2).abs().max().item() > 1e-2

    # With cu_seqlens propagated, sample B's logits match standalone execution and stay invariant to sample A.
    emb_layer = model.get_input_embeddings()
    with torch.no_grad():
        ref_b = model(input_ids=seq_b, position_ids=pos_b, use_cache=False).logits

    emb_1 = emb_layer(torch.cat([seq_a1, seq_b], dim=1)).detach().clone().requires_grad_(True)
    out_1 = model(
        inputs_embeds=emb_1,
        position_ids=pos_packed,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens,
        use_cache=False,
    ).logits
    out_1[:, len_a:].sum().backward()

    emb_2 = emb_layer(torch.cat([seq_a2, seq_b], dim=1)).detach().clone().requires_grad_(True)
    out_2 = model(
        inputs_embeds=emb_2,
        position_ids=pos_packed,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens,
        use_cache=False,
    ).logits
    out_2[:, len_a:].sum().backward()

    tol = 0.0 if model_type == "qwen3_5_text" else 1e-5
    torch.testing.assert_close(out_1[:, len_a:].detach(), ref_b, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_1[:, len_a:].detach(), out_2[:, len_a:].detach(), atol=tol, rtol=tol)
    torch.testing.assert_close(emb_1.grad[:, :len_a], torch.zeros_like(emb_1.grad[:, :len_a]), atol=0.0, rtol=0.0)
    torch.testing.assert_close(emb_1.grad[:, len_a:], emb_2.grad[:, len_a:], atol=tol, rtol=tol)


def test_patched_qwen35_preserves_cached_forward_and_conv1d_hooks(restore_qwen35_classes):
    """Patched Qwen3.5 must keep Transformers v5 DynamicCache forward and @force_accelerate_hooks('conv1d')."""
    ref_model = _build_qwen35_model("qwen3_5_text").eval()
    input_ids = torch.tensor([[3, 9, 15, 27]], dtype=torch.long)
    next_ids = torch.tensor([[33]], dtype=torch.long)
    with torch.no_grad():
        ref_prefill = ref_model(input_ids=input_ids, use_cache=True)
        ref_decode = ref_model(input_ids=next_ids, past_key_values=ref_prefill.past_key_values, use_cache=True).logits

    # Calling patch_qwen3_5_linear_attention repeatedly must remain idempotent.
    patch_qwen3_5_linear_attention("qwen3_5_text")
    patch_qwen3_5_linear_attention("qwen3_5_text")
    patched_model = _build_qwen35_model("qwen3_5_text").eval()
    conv_hook_calls: list[str] = []

    class _RecordingHook(ModelHook):
        def pre_forward(self, module, *args, **kwargs):
            conv_hook_calls.append("pre")
            return args, kwargs

        def post_forward(self, module, output):
            conv_hook_calls.append("post")
            return output

    gdn = patched_model.model.layers[0].linear_attn
    add_hook_to_module(gdn.conv1d, _RecordingHook())

    with torch.no_grad():
        patched_prefill = patched_model(input_ids=input_ids, use_cache=True)
        assert conv_hook_calls == ["pre", "post"]

        conv_hook_calls.clear()
        patched_decode = patched_model(
            input_ids=next_ids, past_key_values=patched_prefill.past_key_values, use_cache=True
        ).logits
        assert conv_hook_calls == ["pre", "post"]

        conv_hook_calls.clear()
        _ = patched_model(input_ids=input_ids, use_cache=False)
        assert conv_hook_calls == ["pre", "post"]

        conv_hook_calls.clear()
        packed_cu = torch.tensor([0, 2, 4], dtype=torch.long)
        _ = patched_model(
            input_ids=input_ids,
            cu_seqlens=packed_cu,
            cu_seqlens_cpu=packed_cu,
            use_cache=False,
        )
        assert conv_hook_calls == ["pre", "post"]

    torch.testing.assert_close(patched_prefill.logits, ref_prefill.logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(patched_decode, ref_decode, atol=1e-5, rtol=1e-5)
