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
"""CPU unit tests for Automodel RL configs, LoRA weight sync, DeepSeek-V4 refit, and Engram streaming."""

from types import SimpleNamespace

import pytest
import torch

from verl.workers.config import AutomodelActorConfig, AutomodelCriticConfig, AutomodelEngineConfig
from verl.workers.engine.automodel.utils import (
    _MoELoRASpec,
    _PackedExpertSpec,
    disable_automodel_lora_adapters,
    merged_dense_lora_weight,
    merged_packed_expert_base,
    split_moe_lora_adapter,
    split_packed_expert,
    to_vllm_peft_dict,
)
from verl.workers.qat.compressed_tensors import Fp8ConfigWeightQuantizer
from verl.workers.qat.deepseek_v4 import (
    _quantize_mxfp4_e2m1_like_scale,
    dsv4_fp8_linear_leaf,
    quantize_fp8_per_row_tiles,
)
from verl.workers.rollout.vllm.utils.engram import is_engram_table_param, load_dsv41_engram_rows


def test_automodel_actor_and_critic_configs():
    actor_cfg = AutomodelActorConfig(rollout_n=1, ppo_mini_batch_size=32, ppo_micro_batch_size_per_gpu=1)
    assert actor_cfg.strategy == "automodel"
    assert actor_cfg.use_remove_padding is True
    assert isinstance(actor_cfg.automodel_config, AutomodelEngineConfig)
    assert actor_cfg.engine is actor_cfg.automodel_config

    critic_cfg = AutomodelCriticConfig(ppo_mini_batch_size=32, ppo_micro_batch_size_per_gpu=1)
    assert critic_cfg.engine is critic_cfg.automodel_config
    with pytest.raises(NotImplementedError, match="value_model"):
        critic_cfg.validate(n_gpus=8, train_batch_size=32)


def test_split_packed_expert_and_moe_lora_adapter():
    # Base expert split: gated (gate_proj + up_proj) and non-gated (up_proj only).
    gate_up = torch.arange(2 * 4 * 6, dtype=torch.float32).reshape(2, 4, 6)
    spec_gated = _PackedExpertSpec("model.layers.0.mlp.experts", "gate_and_up_projs", (("gate_proj", "up_proj"),))
    e1 = dict(split_packed_expert(spec_gated, gate_up, expert_id=1))
    torch.testing.assert_close(e1["gate_proj.weight"], gate_up[1, :, :3].t().contiguous())
    torch.testing.assert_close(e1["up_proj.weight"], gate_up[1, :, 3:].t().contiguous())

    spec_ungated = _PackedExpertSpec("model.layers.0.mlp.experts", "gate_and_up_projs", (("up_proj",),))
    u0 = dict(split_packed_expert(spec_ungated, gate_up, expert_id=0))
    assert list(u0) == ["up_proj.weight"]
    torch.testing.assert_close(u0["up_proj.weight"], gate_up[0].t().contiguous())

    # MoE LoRA split transposes Automodel [in, rank] / [rank, out] to PEFT [rank, in] / [out, rank].
    lora_gated = _MoELoRASpec(prefix="model.layers.0.mlp.experts", moe_inter_dim=3, is_gated=True)
    a_gu = torch.randn(2, 4, 2)
    b_gu = torch.randn(2, 2, 6)
    a_out = dict(split_moe_lora_adapter(lora_gated, "lora_gate_and_up_A", a_gu))
    b_out = dict(split_moe_lora_adapter(lora_gated, "lora_gate_and_up_B", b_gu))
    torch.testing.assert_close(a_out["model.layers.0.mlp.experts.0.gate_proj.lora_A.weight"], a_gu[0].t())
    torch.testing.assert_close(b_out["model.layers.0.mlp.experts.1.up_proj.lora_B.weight"], b_gu[1, :, 3:].t())

    lora_ungated = _MoELoRASpec(prefix="model.layers.0.mlp.experts", moe_inter_dim=3, is_gated=False)
    a_ng = dict(split_moe_lora_adapter(lora_ungated, "lora_gate_and_up_A", a_gu))
    b_ng = dict(split_moe_lora_adapter(lora_ungated, "lora_gate_and_up_B", torch.randn(2, 2, 3)))
    assert set(a_ng) == {
        "model.layers.0.mlp.experts.0.up_proj.lora_A.weight",
        "model.layers.0.mlp.experts.1.up_proj.lora_A.weight",
    }
    assert set(b_ng) == {
        "model.layers.0.mlp.experts.0.up_proj.lora_B.weight",
        "model.layers.0.mlp.experts.1.up_proj.lora_B.weight",
    }

    peft_all = SimpleNamespace(to_dict=lambda: {"dim": 32, "alpha": 64, "target_modules": [], "match_all_linear": True})
    assert to_vllm_peft_dict(peft_all)["target_modules"] is None


def test_merged_lora_helpers_and_disable_adapter():
    w, a, b = torch.randn(4, 3), torch.randn(2, 3), torch.randn(4, 2)
    dense_mod = SimpleNamespace(weight=w, lora_A=SimpleNamespace(weight=a), lora_B=SimpleNamespace(weight=b), scale=2.0)
    torch.testing.assert_close(merged_dense_lora_weight(dense_mod), w + 2.0 * (b @ a))

    base, moe_a, moe_b = torch.randn(2, 4, 6), torch.randn(2, 4, 2), torch.randn(2, 2, 6)
    moe_mod = SimpleNamespace(gate_and_up_projs=base, lora_gate_and_up_A=moe_a, lora_gate_and_up_B=moe_b, scale=0.5)
    torch.testing.assert_close(
        merged_packed_expert_base(moe_mod, "gate_and_up_projs"), base + 0.5 * torch.bmm(moe_a, moe_b)
    )

    class ToyLoRAModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = torch.nn.Module()
            self.dense.lora_A = torch.nn.Linear(4, 2, bias=False)
            self.dense.scale = 2.0

    model = ToyLoRAModel()
    with pytest.raises(RuntimeError):
        with disable_automodel_lora_adapters(model):
            assert model.dense.scale == 0.0
            raise RuntimeError("boom")
    assert model.dense.scale == 2.0


def test_dsv4_quantizer_and_mxfp4_midpoints():
    assert dsv4_fp8_linear_leaf("layers.0.attn.wq_a.base_layer.weight") == "wq_a"
    assert dsv4_fp8_linear_leaf("layers.1.engram.wkv.weight") == "wkv"
    assert dsv4_fp8_linear_leaf("layers.0.ffn.experts.0.w1.weight") is None

    expert_bf16 = torch.randn(32, 64, dtype=torch.bfloat16)
    linear_fp32 = torch.randn(32, 64, dtype=torch.float32)
    already_quant = torch.randint(0, 127, (16, 32), dtype=torch.int8)

    # FP4 experts (V4.1 32x32): quantizes BF16/FP32, honors exact ignored_layers (linear & experts container),
    # and passes through already-quantized Megatron-Bridge tensors.
    q_fp4 = Fp8ConfigWeightQuantizer(
        {
            "quant_method": "fp8",
            "weight_block_size": [32, 32],
            "ignored_layers": ["model.layers.0.attn.wq_a", "model.layers.0.ffn.experts"],
        },
        model_types=("deepseek_v41",),
    )
    out = dict(
        q_fp4(
            [
                ("layers.0.attn.wq_a.weight", linear_fp32),
                ("layers.1.attn.wq_a.weight", linear_fp32),
                ("layers.0.ffn.experts.0.w1.weight", expert_bf16),
                ("layers.1.ffn.experts.0.w1.weight", expert_bf16),
                ("layers.1.ffn.experts.1.w1.weight", already_quant),
            ]
        )
    )
    assert out["layers.0.attn.wq_a.weight"].dtype == torch.float32 and "layers.0.attn.wq_a.scale" not in out
    assert out["layers.1.attn.wq_a.weight"].dtype == torch.float8_e4m3fn
    assert out["layers.1.attn.wq_a.scale"].dtype == torch.float8_e8m0fnu
    assert out["layers.0.ffn.experts.0.w1.weight"].dtype == torch.bfloat16
    assert out["layers.1.ffn.experts.0.w1.weight"].dtype == torch.uint8
    assert out["layers.1.ffn.experts.0.w1.scale"].shape == (32, 2)
    assert out["layers.1.ffn.experts.1.w1.weight"].dtype == torch.uint8
    assert "layers.1.ffn.experts.1.w1.scale" not in out

    # FP8 experts (V4 Flash-Base) emit FP8 experts + FP32 scales.
    q_fp8 = Fp8ConfigWeightQuantizer(
        {"quant_method": "fp8", "weight_block_size": [32, 32]},
        model_types=("deepseek_v4",),
        expert_dtype="fp8",
    )
    out_fp8 = dict(q_fp8([("layers.0.ffn.experts.0.w1.weight", expert_bf16)]))
    assert out_fp8["layers.0.ffn.experts.0.w1.weight"].dtype == torch.float8_e4m3fn
    assert out_fp8["layers.0.ffn.experts.0.w1.scale"].dtype == torch.float32

    # Round-to-nearest-even at FP4 E2M1 midpoints (scale=1.0 when block max=6.0).
    row = torch.zeros(1, 32, dtype=torch.float32)
    test_vals = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.75, -1.75, -3.5]
    expected_codes = [0, 2, 2, 4, 4, 6, 6, 7, 8 | 2, 8 | 4, 8 | 6]
    row[0, : len(test_vals)] = torch.tensor(test_vals)
    packed, _ = _quantize_mxfp4_e2m1_like_scale(row, torch.empty((1, 1), dtype=torch.uint8))
    unpacked = [code for byte in packed.view(torch.uint8)[0].tolist() for code in (byte & 0xF, (byte >> 4) & 0xF)]
    assert unpacked[: len(expected_codes)] == expected_codes


def test_engram_row_chunk_loading():
    assert is_engram_table_param("layers.1.engram.embed.weight.__rows_0")

    class DummyEngram(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(4, 64, dtype=torch.float8_e4m3fn), requires_grad=False)
            self.weight.engram_vocab_start = 2
            self.weight_scale_inv = torch.nn.Parameter(torch.zeros(4, 2, dtype=torch.uint8), requires_grad=False)

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.engram = DummyEngram()
            self.hf_to_vllm_mapper = SimpleNamespace(
                apply_list=lambda names: [n.replace("layers.1.engram.embed", "engram") for n in names]
            )

    model = DummyModel()
    chunk = torch.linspace(-2.0, 2.0, steps=4 * 64, dtype=torch.bfloat16).reshape(4, 64)
    remaining, loaded = load_dsv41_engram_rows(
        [("layers.1.engram.embed.weight.__rows_0", chunk), ("layers.0.norm.weight", torch.ones(2))],
        model,
    )
    assert [k for k, _ in remaining] == ["layers.0.norm.weight"]
    assert loaded == {"engram.weight", "engram.weight_scale_inv"}

    exp_fp8, exp_scales = quantize_fp8_per_row_tiles(chunk[2:4], torch.empty((2, 2), dtype=torch.float8_e8m0fnu))
    torch.testing.assert_close(model.engram.weight.data[:2].to(torch.float32), exp_fp8.to(torch.float32))
    torch.testing.assert_close(model.engram.weight_scale_inv.data[:2], exp_scales.view(torch.uint8))
    assert model.engram.weight.data[2:].to(torch.float32).abs().sum().item() == 0
