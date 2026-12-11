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

import copy

import pytest

from verl.utils.profiler import flops_counter
from verl.utils.profiler.flops_counter import FlopsCounter, get_device_flops

qwen4_exp_config = pytest.importorskip("transformers.models.qwen4_exp.configuration_qwen4_exp")

_TOY_TEXT = {
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "layer_types": ["linear_attention", "full_attention"],
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 64,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_value_head_dim": 64,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 16,
    "shared_expert_intermediate_size": 16,
    "hc_count": 2,
    "hc_lowrank": 8,
    "ple_layer_ids": [1],
    "ple_embed_dim": 32,
    "ple_conv_kernel_size": 2,
    "ngram_size": 3,
    "ngram_vocab_size_base": 101,
    "heads_per_ngram": 2,
    "split_ngram_parts": 4,
    "make_ngram_vocab_size_divisible_by": 16,
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 8,
    "indexer_budget": 4,
    "indexer_compress_ratio": 2,
    "vocab_size": 128,
    "max_position_embeddings": 128,
    "mtp_num_hidden_layers": 0,
    "tie_word_embeddings": False,
    "eos_token_id": 2,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000,
        "partial_rotary_factor": 0.5,
        "mrope_section": [2, 1, 1],
        "mrope_interleaved": True,
    },
}


def _toy_config():
    return qwen4_exp_config.Qwen4ExpConfig(text_config=dict(_TOY_TEXT))


def _hand_count(text, seqlens):
    """Independent restatement of the counted modules for the toy config."""
    tokens = sum(seqlens)
    h, hc = text.hidden_size, text.hc_count * text.hidden_size
    q, kv = text.num_attention_heads * text.head_dim, text.num_key_value_heads * text.head_dim
    lk = text.linear_num_key_heads * text.linear_key_head_dim
    lv = text.linear_num_value_heads * text.linear_value_head_dim
    nv = text.linear_num_value_heads
    params = {
        "qsa": h * 2 * q + h * kv + h * kv + q * h,
        "gdn": h * (2 * lk + lv) + h * lv + 2 * h * nv + lv * h + text.linear_conv_kernel_dim * (2 * lk + lv),
        "moe_per_layer": h * text.num_experts
        + 3 * h * text.moe_intermediate_size * text.num_experts_per_tok
        + 3 * h * text.shared_expert_intermediate_size
        + h,
        "hc_per_layer": 2 * (2 * hc * text.hc_lowrank + hc * text.hc_count),
        "hc_final": 2 * hc * text.hc_lowrank,
        "ple": text.ple_embed_dim * (hc + h) + hc * text.ple_conv_kernel_size,
        "emb_lm_head": 2 * text.vocab_size * h,
    }
    n = (
        params["qsa"]
        + params["gdn"]
        + 2 * params["moe_per_layer"]
        + 2 * params["hc_per_layer"]
        + params["hc_final"]
        + params["ple"]
        + params["emb_lm_head"]
    )
    dense = 6 * n * tokens
    indexer = 2 * h * (text.indexer_n_heads + text.indexer_kv_heads) * text.indexer_head_dim * tokens
    # Pairs (query, complete compressed block of its causal prefix) for compress_ratio=2.
    indexer_pairs = sum(sum((pos + 1) // 2 for pos in range(s)) for s in seqlens)
    indexer += 2 * indexer_pairs * text.indexer_head_dim * text.indexer_n_heads
    # Brute force the QSA key count: a query sees at most budget//ratio of the complete blocks of its causal prefix
    # (its own block counts once it is complete) plus the incomplete tail, as the indexer's visibility mask does.
    qsa_pairs = 0
    ratio, topk = text.indexer_compress_ratio, text.indexer_budget // text.indexer_compress_ratio
    for s in seqlens:
        for pos in range(s):
            complete = (pos + 1) // ratio
            tail = pos + 1 - complete * ratio
            qsa_pairs += ratio * min(complete, topk) + tail
    qsa = 12 * qsa_pairs * text.head_dim * text.num_attention_heads
    gdn_rec = 15 * text.linear_key_head_dim * text.linear_value_head_dim * nv * tokens
    return (dense + indexer + qsa + gdn_rec) / 1e12


def test_qwen4_exp_is_registered():
    assert "qwen4_exp" in flops_counter.ESTIMATE_FUNC
    assert "qwen4_exp_text" in flops_counter.ESTIMATE_FUNC


def test_toy_config_matches_hand_count():
    config = _toy_config()
    # transformers rewrites the checkpoint's "full_attention" to "indexed_attention".
    assert config.text_config.layer_types == ["linear_attention", "indexed_attention"]
    seqlens = [12, 5]
    flops, _ = FlopsCounter(config).estimate_flops(seqlens, delta_time=1.0)
    assert flops == pytest.approx(_hand_count(config.text_config, seqlens), rel=1e-12)


def test_text_only_config_counts_the_same_text_flops():
    config = _toy_config()
    text_flops = flops_counter._estimate_qwen4_exp_flops(config.text_config, 17, [12, 5], 1.0)
    full_flops = flops_counter._estimate_qwen4_exp_flops(config, 17, [12, 5], 1.0)
    assert text_flops == full_flops


def test_qsa_attention_is_linear_past_the_token_budget():
    # budget 4, ratio 2: queries past position 4 see a constant 2 blocks plus their tail.
    assert flops_counter._qsa_attention_score_sum([5], compress_ratio=2, token_budget=4) == 15
    assert flops_counter._qsa_attention_score_sum([8], compress_ratio=2, token_budget=4) == 28
    long = [flops_counter._qsa_attention_score_sum([n], 64, 512 * 64) for n in (2**16, 2**17, 2**18)]
    assert long[2] - long[1] == pytest.approx(2 * (long[1] - long[0]), rel=1e-3)


def test_ple_table_size_is_not_counted():
    config = _toy_config()
    baseline, _ = FlopsCounter(config).estimate_flops([12, 5], delta_time=1.0)
    bigger = copy.deepcopy(config)
    bigger.text_config.ngram_vocab_size_base *= 1_000_000
    assert FlopsCounter(bigger).estimate_flops([12, 5], delta_time=1.0)[0] == baseline


def test_vision_tokens_add_vit_flops():
    config = _toy_config()
    text_only, _ = FlopsCounter(config).estimate_flops([12, 5], delta_time=1.0)
    with_images, _ = FlopsCounter(config).estimate_flops([12, 5], delta_time=1.0, images_seqlens=[64])
    assert with_images > text_only


def test_35b_a3b_shape_counts_about_3b_active_params():
    # Shape from the Qwen4-35B-A3B architecture RFC diagram (40 layers, 30 GDN + 10 QSA, 256 experts top-8,
    # HC rank 256). The checkpoint's config.json was not available offline, so the indexer fields are placeholders;
    # they do not enter a 1-token count. The dense term is 6 * N_active * tokens.
    text = dict(
        hidden_size=2048,
        num_hidden_layers=40,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        hc_count=4,
        hc_lowrank=256,
        vocab_size=248320,
    )
    config = qwen4_exp_config.Qwen4ExpConfig(text_config=text)
    flops = flops_counter._estimate_qwen4_exp_flops(config, 1, [1], 1.0) * 1e12
    active_without_embeddings = flops / 6 - 2 * 248320 * 2048
    assert 2.5e9 < active_without_embeddings < 3.5e9


def test_device_peak_flops_override(monkeypatch):
    monkeypatch.setenv("VERL_DEVICE_PEAK_TFLOPS", "500")
    assert get_device_flops(device_name="NVIDIA RTX PRO 6000D") == pytest.approx(500)
    monkeypatch.delenv("VERL_DEVICE_PEAK_TFLOPS")
    assert get_device_flops(device_name="NVIDIA RTX PRO 6000D") == float("inf")
    assert get_device_flops(device_name="NVIDIA B300 SXM6 AC") == pytest.approx(2250)


@pytest.mark.parametrize("value", ["0", "-5", "nan", "inf", "-inf", "fast"])
def test_device_peak_flops_override_rejects_unusable_values(monkeypatch, value):
    # A zero peak would make the MFU division raise; a negative or non-finite one would give a meaningless MFU.
    monkeypatch.setenv("VERL_DEVICE_PEAK_TFLOPS", value)
    with pytest.raises(ValueError, match="VERL_DEVICE_PEAK_TFLOPS"):
        get_device_flops(device_name="NVIDIA RTX PRO 6000D")


def test_device_peak_flops_override_empty_string_is_unset(monkeypatch):
    monkeypatch.setenv("VERL_DEVICE_PEAK_TFLOPS", "")
    assert get_device_flops(device_name="NVIDIA B300 SXM6 AC") == pytest.approx(2250)
