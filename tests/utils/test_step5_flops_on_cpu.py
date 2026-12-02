# Copyright 2026 Huawei Technologies Co., Ltd.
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

from types import SimpleNamespace

import pytest

from verl.utils.flops_counter import FlopsCounter
from verl.utils.step5_flops import estimate_step5_flops


def _make_step5_vl_config(**overrides):
    text = SimpleNamespace(
        hidden_size=128,
        intermediate_size=256,
        vocab_size=1024,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_attention_groups=2,
        head_dim=32,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=16,
        use_head_wise_attn_gate=True,
        use_moe=True,
        moe_layer_list=[1],
        moe_num_experts=8,
        moe_top_k=2,
        moe_intermediate_size=64,
        share_expert_dim=64,
        enable_dsa_aux_loss=overrides.get("enable_dsa_aux_loss", True),
        use_gbsa_full_sequence=overrides.get("use_gbsa_full_sequence", False),
        use_dsa_hybrid_prefix_fast_path=overrides.get("use_dsa_hybrid_prefix_fast_path", False),
        use_dsa_all_select_fast_path=overrides.get("use_dsa_all_select_fast_path", False),
        sparse_config={
            "enabled": True,
            "apply_to_layer_types": ["full_attention"],
            "proxy_dim": 16,
            "sparse_indexer_num_heads": 2,
            "region_block_size": 8,
            "topk": 4,
        },
    )
    vision = SimpleNamespace(
        width=64,
        patch_size=14,
        mlp_ratio=4.0,
        layers=2,
        num_channels=3,
        use_cls_token=False,
    )
    return SimpleNamespace(
        model_type="step5_vl",
        text_config=text,
        vision_config=vision,
        freeze_vision_encoder=overrides.get("freeze_vision_encoder", False),
        freeze_vision_projector=overrides.get("freeze_vision_projector", False),
    )


def test_flops_counter_dispatches_step5():
    cfg = _make_step5_vl_config()
    counter = FlopsCounter(cfg)
    est_text, promised = counter.estimate_flops([32, 48], delta_time=2.0)
    est_vl, _ = counter.estimate_flops([32, 48], delta_time=2.0, images_seqlens=[52 * 52, 36 * 36])
    assert est_vl > est_text > 0.0
    assert promised > 0.0


def test_step5_flops_honors_aux_loss_gbsa_and_vision_freezing():
    seqlens = [36 * 36, 36 * 36]
    full = estimate_step5_flops(
        _make_step5_vl_config(enable_dsa_aux_loss=True, freeze_vision_encoder=False, freeze_vision_projector=False),
        80,
        [32, 48],
        1.0,
        images_seqlens=seqlens,
    )
    no_aux = estimate_step5_flops(
        _make_step5_vl_config(enable_dsa_aux_loss=False, use_gbsa_full_sequence=True),
        80,
        [32, 48],
        1.0,
        images_seqlens=seqlens,
    )
    frozen_vision = estimate_step5_flops(
        _make_step5_vl_config(
            enable_dsa_aux_loss=False,
            use_gbsa_full_sequence=True,
            freeze_vision_encoder=True,
            freeze_vision_projector=True,
        ),
        80,
        [32, 48],
        1.0,
        images_seqlens=seqlens,
    )
    assert full > no_aux > frozen_vision > 0.0


def test_step5_flops_rejects_non_square_image_seqlens():
    with pytest.raises(ValueError, match="square patch counts"):
        estimate_step5_flops(_make_step5_vl_config(), 80, [32, 48], 1.0, images_seqlens=[10])


def test_step5_flops_honors_dsa_prefix_fast_paths():
    base_no_aux = estimate_step5_flops(
        _make_step5_vl_config(enable_dsa_aux_loss=False),
        80,
        [32, 48],
        1.0,
    )
    legacy_gbsa = estimate_step5_flops(
        _make_step5_vl_config(enable_dsa_aux_loss=False, use_gbsa_full_sequence=True),
        80,
        [32, 48],
        1.0,
    )
    hybrid_prefix = estimate_step5_flops(
        _make_step5_vl_config(enable_dsa_aux_loss=False, use_dsa_hybrid_prefix_fast_path=True),
        80,
        [32, 48],
        1.0,
    )
    all_select = estimate_step5_flops(
        _make_step5_vl_config(enable_dsa_aux_loss=False, use_dsa_all_select_fast_path=True),
        80,
        [32, 48],
        1.0,
    )
    assert base_no_aux > legacy_gbsa == hybrid_prefix == all_select > 0.0
