# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Individual Contributor
"""Check the GLM-5.3-Flash fixture without allocating the full checkpoint."""

import pytest

from tests.workers.rollout.rollout_vllm.weight_transfer.models.glm53_flash import checkpoint_shapes, model_config


def test_glm53_flash_checkpoint_layout(tmp_path):
    transformers = pytest.importorskip("transformers", minversion="5.19.0")
    config = model_config()
    config.save_pretrained(tmp_path)
    config = transformers.AutoConfig.from_pretrained(tmp_path)
    assert config.architectures == ["Glm5NextForCausalLM"]
    assert config.text_config.num_nextn_predict_layers == 0
    shapes = checkpoint_shapes(config)
    assert len(shapes) == 132
    assert shapes["lm_head.weight"] == shapes["model.embed_tokens.weight"] == (154880, 4096)
    for layer in range(4):
        prefix = f"model.layers.{layer}."
        for sublayer in ("attn", "ffn"):
            assert shapes[f"{prefix}hc_{sublayer}_fn"] == (24, 16384)
        if layer < 3:
            for proj in "qkv":
                assert shapes[f"{prefix}self_attn.{proj}_conv1d.weight"] == (8192, 1, 4)
            assert shapes[f"{prefix}self_attn.dt_bias"] == (8192,)
    assert shapes["model.layers.3.self_attn.indexer.index_kpool_compress_ape"] == (4, 128)
    assert shapes["model.layers.3.mlp.gate.e_score_correction_bias"] == (8,)
    for expert in range(8):
        prefix = f"model.layers.3.mlp.experts.{expert}."
        assert shapes[prefix + "gate_proj.weight"] == shapes[prefix + "up_proj.weight"] == (2048, 4096)
        assert shapes[prefix + "down_proj.weight"] == (4096, 2048)
