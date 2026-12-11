# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Native FSDPTurbo DSA semantics and the thin RL loading boundary."""

import importlib
import importlib.util
from pathlib import Path

import pytest
import torch
from fsdp_turbo.models.kimi.kimi_k31.configuration_kimi_k31 import KimiK31Config, KimiLinearConfig
from fsdp_turbo.models.kimi.kimi_k31.dsa import KimiDSAAttention, KimiK31ForConditionalGeneration
from fsdp_turbo.models.kimi.kimi_k31.modeling_kimi_linear import KimiMLAAttention


def configuration(topk=4):
    config = KimiLinearConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_experts=None,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        mla_use_nope=True,
        mla_use_output_gate=True,
        use_cache=False,
        linear_attn_config={"kda_layers": [], "full_attn_layers": [1, 2]},
        dsa_config={"dsa_layers": [1, 2], "index_num_heads": 2, "index_head_dim": 8, "index_topk": topk},
    )
    config._attn_implementation = "eager"
    return config


def test_native_dense_parity_and_backward():
    torch.manual_seed(42)
    config = configuration(topk=32)
    native = KimiDSAAttention(config, 0)
    dense = KimiMLAAttention(config, 0)
    dense.load_state_dict(native.state_dict(), strict=False)
    hidden = torch.randn(1, 9, 32, requires_grad=True)
    other = hidden.detach().clone().requires_grad_()
    mask = torch.zeros(1, 1, 9, 9).masked_fill(torch.ones(9, 9, dtype=torch.bool).triu(1), -torch.inf)
    output = native(hidden, attention_mask=mask)
    expected = dense(other, attention_mask=mask)
    torch.testing.assert_close(output, expected)
    output.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(hidden.grad, other.grad)


@pytest.mark.parametrize("left_padding", [False, True])
def test_native_sparse_future_and_padding_isolation(left_padding):
    torch.manual_seed(43)
    native = KimiDSAAttention(configuration(), 0).eval()
    hidden = torch.randn(1, 13, 32)
    mask = torch.ones(1, 13, dtype=torch.long)
    padding = slice(0, 2) if left_padding else slice(11, 13)
    mask[:, padding] = 0
    baseline = native(hidden, attention_mask=mask)
    changed = hidden.clone()
    changed[:, 9:] *= 1000
    actual = native(changed, attention_mask=mask)
    torch.testing.assert_close(actual[:, 2:9], baseline[:, 2:9], rtol=0, atol=0)
    changed = hidden.clone()
    changed[:, padding] *= 1000
    actual = native(changed, attention_mask=mask)
    torch.testing.assert_close(actual[:, 2:11], baseline[:, 2:11], rtol=0, atol=0)
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("incoming_causal", [False, True])
def test_native_fused_call_preserves_topk_and_causal_mask(monkeypatch, incoming_causal):
    native_module = importlib.import_module(KimiDSAAttention.__module__)
    seen = {}

    def capturing_flash(module, query, key, value, attention_mask, **kwargs):
        seen.update(mask=attention_mask, **kwargs)
        return torch.zeros_like(query).transpose(1, 2), None

    monkeypatch.setattr(native_module, "flash_attention_forward", capturing_flash)
    config = configuration()
    config._attn_implementation = "flash_attention_2"
    native = KimiDSAAttention(config, 0).eval()
    padding = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1]])
    native(torch.randn(1, 9, 32), attention_mask=padding, is_causal=incoming_causal)
    selected = seen["mask"][:, 0] == 0
    assert seen["is_causal"] is False
    # The native backend gives padding-only queries a finite diagonal entry.
    valid = selected[:, 2:]
    assert not valid[:, :, :2].any()
    assert not selected.triu(1).any()
    assert valid.sum(-1).max() == 4


def test_checkpoint_refresh_loads_native_dsa_with_r3_and_preserves_keys(tmp_path):
    root = Path(__file__).parents[2]
    source = root / "examples/ascend_extras/grpo_trainer/kimi_k31/prepare_random_model.py"
    spec = importlib.util.spec_from_file_location("kimi_native_view_prepare", source)
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)
    import fsdp_turbo

    turbo = Path(fsdp_turbo.__file__).parents[1]
    (tmp_path / "kimi_k31_dsa.py").write_text("obsolete generated file")
    weights = tmp_path / "model-test.safetensors"
    weights.write_bytes(b"unchanged test weight sentinel")
    prepare.refresh_model_code(tmp_path, turbo, root)
    assert not (tmp_path / "kimi_k31_dsa.py").exists()
    assert weights.read_bytes() == b"unchanged test weight sentinel"
    from transformers import AutoConfig, AutoModel

    text = configuration().to_dict()
    text.update(
        vocab_size=64, num_experts=4, num_experts_per_token=2, moe_intermediate_size=16, num_shared_experts=None
    )
    config = KimiK31Config(
        text_config=text,
        vision_config={
            "vt_num_hidden_layers": 1,
            "vt_hidden_size": 32,
            "vt_intermediate_size": 64,
            "vt_num_attention_heads": 2,
            "qkv_hidden_size": 32,
            "text_hidden_size": 32,
            "init_pos_emb_height": 2,
            "init_pos_emb_width": 2,
            "init_pos_emb_time": 1,
            "_attn_implementation": "eager",
        },
    )
    config.auto_map = {
        "AutoConfig": "configuration_kimi_k3.KimiK31Config",
        "AutoModel": "modeling_kimi_k31.KimiK31ForConditionalGeneration",
    }
    config.save_pretrained(tmp_path)
    loaded = AutoConfig.from_pretrained(tmp_path, trust_remote_code=True)
    assert type(loaded) is KimiK31Config
    loaded._attn_implementation = "eager"
    loaded.text_config._attn_implementation = "eager"
    loaded.vision_config._attn_implementation = "eager"
    with torch.device("meta"):
        native = KimiK31ForConditionalGeneration(loaded)
        adapter = AutoModel.from_config(loaded, trust_remote_code=True)
    native_shapes = {k: tuple(p.shape) for k, p in native.named_parameters()}
    assert {k: tuple(p.shape) for k, p in adapter.named_parameters()} == native_shapes
    assert set(adapter.state_dict()) == set(native.state_dict())
    assert isinstance(adapter, KimiK31ForConditionalGeneration)
    for layer in adapter.language_model.model.layers:
        assert type(layer.self_attn) is KimiDSAAttention
        assert all(not p.requires_grad for p in layer.self_attn.indexer.parameters())
    assert adapter.language_model.__class__.__name__ == "KimiK31ReplayForCausalLM"


def test_native_vision_images_do_not_attend_to_other_images():
    """A second packed image must not change the first image's features."""
    from unittest.mock import patch

    from fsdp_turbo.models.kimi.kimi_k31 import modeling_kimi_k31 as vision

    torch.manual_seed(44)
    encoder = vision.MoonViT3dEncoder(
        32,
        2,
        {
            "num_heads": 2,
            "hidden_dim": 32,
            "mlp_dim": 64,
            "attn_implementation": "eager",
        },
    ).eval()
    grid = torch.tensor([[1, 2, 4], [1, 2, 2]])
    hidden = torch.randn(12, 32)
    changed = hidden.clone()
    changed[8:] *= 20
    with patch.object(vision, "get_accelerator_name", return_value="npu"):
        expected = encoder(hidden, grid)
        actual = encoder(changed, grid)
    torch.testing.assert_close(actual[:8], expected[:8])
