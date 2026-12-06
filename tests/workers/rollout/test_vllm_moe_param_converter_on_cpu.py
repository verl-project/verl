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


from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, GptOssConfig, Qwen3MoeConfig, Qwen3MoeForCausalLM
from transformers.core_model_loading import revert_weight_conversion

import verl.workers.engine.fsdp.transformer_impl as fsdp_impl
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
from verl.workers.engine.fsdp.utils.fsdp_utils import unfuse_moe_params


def _collect(weights, model_type):
    return [item for item in unfuse_moe_params(weights, model_type)]


def test_qwen_moe_packed_weights_are_expanded_per_expert():
    gate_up = torch.randn(2, 6, 8)
    down = torch.randn(2, 8, 3)

    converted = _collect(
        [
            ("model.layers.0.mlp.experts.gate_up_proj", gate_up),
            ("model.layers.0.mlp.experts.down_proj", down),
        ],
        "qwen3_moe",
    )

    assert [name for name, _ in converted] == [
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.1.gate_proj.weight",
        "model.layers.0.mlp.experts.1.up_proj.weight",
        "model.layers.0.mlp.experts.0.down_proj.weight",
        "model.layers.0.mlp.experts.1.down_proj.weight",
    ]
    assert [tensor.shape for _, tensor in converted] == [
        (3, 8),
        (3, 8),
        (3, 8),
        (3, 8),
        (8, 3),
        (8, 3),
    ]


def test_gpt_oss_packed_weights_are_not_expanded():
    gate_up = torch.randn(2, 8, 6)
    down = torch.randn(2, 3, 8)
    weights = [
        ("model.layers.0.mlp.experts.gate_up_proj", gate_up),
        ("model.layers.0.mlp.experts.down_proj", down),
    ]

    converted = _collect(weights, "gpt_oss")

    assert [name for name, _ in converted] == [name for name, _ in weights]
    assert converted[0][1] is gate_up
    assert converted[1][1] is down
    assert converted[0][1].shape == (2, 8, 6)
    assert converted[1][1].shape == (2, 3, 8)


@contextmanager
def _cpu_merged_lora_context(module, backup_adapters=True):
    """CPU test stand-in for ``merged_lora_context`` (which requires an FSDP1/FSDP2 wrapper)."""
    module.merge_adapter()
    try:
        yield
    finally:
        module.unmerge_adapter()


def _patch_cpu_fsdp_hooks(monkeypatch):
    monkeypatch.setattr(fsdp_impl, "merged_lora_context", _cpu_merged_lora_context)
    monkeypatch.setattr(fsdp_impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(fsdp_impl, "fsdp_version", lambda _m: 2)
    monkeypatch.setattr(fsdp_impl, "log_gpu_memory_usage", lambda *_a, **_kw: None)
    monkeypatch.setattr(fsdp_impl, "load_fsdp_model_to_gpu", lambda *_a, **_kw: None)


def _wrap_peft_engine(base_model, cfg, *, merge_lora: bool):
    peft_model = get_peft_model(
        base_model,
        LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], bias="none"),
    )
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_(mean=0.0, std=0.2)

    engine = FSDPEngine.__new__(FSDPEngine)
    engine.module = peft_model
    engine._is_lora = True
    engine._is_offload_param = False
    engine._uses_fsdp2_cpu_offload_policy = False
    engine._rollout_weight_quantizer = None
    engine.model_config = SimpleNamespace(lora={"merge": merge_lora}, hf_config=cfg)
    return peft_model, engine


@pytest.mark.parametrize("export_mode", ["rollout_merge", "hf_checkpoint_export"])
def test_fsdp_merged_lora_qwen_moe_packed_weights_are_expanded(monkeypatch, export_mode):
    """FSDPEngine merged LoRA export expands Qwen3-MoE 3D experts to 2D HF keys on both export paths."""
    _patch_cpu_fsdp_hooks(monkeypatch)
    torch.manual_seed(0)

    cfg = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=3,
        num_experts_per_tok=2,
        tie_word_embeddings=False,
    )
    peft_model, engine = _wrap_peft_engine(
        Qwen3MoeForCausalLM(cfg).eval(), cfg, merge_lora=export_mode == "rollout_merge"
    )

    q_layer = peft_model.base_model.model.model.layers[0].self_attn.q_proj
    unmerged_q = q_layer.base_layer.weight.detach().clone()
    expected_merged_q = (
        unmerged_q + (q_layer.lora_B["default"].weight @ q_layer.lora_A["default"].weight) * q_layer.scaling["default"]
    )
    raw_gate_up = peft_model.base_model.model.model.layers[0].mlp.experts.gate_up_proj.detach().clone()
    raw_down = peft_model.base_model.model.model.layers[0].mlp.experts.down_proj.detach().clone()

    stream, peft_cfg = (
        engine.get_per_tensor_param() if export_mode == "rollout_merge" else engine._get_hf_export_per_tensor_param()
    )
    assert peft_cfg is None
    exported = dict(stream)

    assert not q_layer.merged
    torch.testing.assert_close(q_layer.base_layer.weight, unmerged_q)

    ref_model = Qwen3MoeForCausalLM(cfg)
    expected_sd = revert_weight_conversion(ref_model, ref_model.state_dict())
    assert set(exported.keys()) == set(expected_sd.keys())
    for key, ref_tensor in expected_sd.items():
        assert exported[key].shape == ref_tensor.shape

    torch.testing.assert_close(exported["model.layers.0.self_attn.q_proj.weight"], expected_merged_q)
    gate_3d, up_3d = raw_gate_up.chunk(2, dim=1)
    for expert_id in range(cfg.num_experts):
        prefix = f"model.layers.0.mlp.experts.{expert_id}"
        torch.testing.assert_close(exported[f"{prefix}.gate_proj.weight"], gate_3d[expert_id])
        torch.testing.assert_close(exported[f"{prefix}.up_proj.weight"], up_3d[expert_id])
        torch.testing.assert_close(exported[f"{prefix}.down_proj.weight"], raw_down[expert_id])


@pytest.mark.parametrize("export_mode", ["rollout_merge", "hf_checkpoint_export"])
def test_fsdp_merged_lora_gpt_oss_packed_weights_are_not_expanded(monkeypatch, export_mode):
    """FSDPEngine merged LoRA export preserves packed 3D expert tensors for gpt_oss."""
    _patch_cpu_fsdp_hooks(monkeypatch)
    torch.manual_seed(1)

    cfg = GptOssConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_local_experts=2,
        num_experts_per_tok=2,
        tie_word_embeddings=False,
    )
    base_model = AutoModelForCausalLM.from_config(cfg).eval()
    peft_model, engine = _wrap_peft_engine(base_model, cfg, merge_lora=export_mode == "rollout_merge")

    q_layer = peft_model.base_model.model.model.layers[0].self_attn.q_proj
    unmerged_q = q_layer.base_layer.weight.detach().clone()
    expected_merged_q = (
        unmerged_q + (q_layer.lora_B["default"].weight @ q_layer.lora_A["default"].weight) * q_layer.scaling["default"]
    )
    raw_gate_up = peft_model.base_model.model.model.layers[0].mlp.experts.gate_up_proj.detach().clone()
    raw_down = peft_model.base_model.model.model.layers[0].mlp.experts.down_proj.detach().clone()

    stream, peft_cfg = (
        engine.get_per_tensor_param() if export_mode == "rollout_merge" else engine._get_hf_export_per_tensor_param()
    )
    assert peft_cfg is None
    exported = dict(stream)

    assert not q_layer.merged
    torch.testing.assert_close(exported["model.layers.0.self_attn.q_proj.weight"], expected_merged_q)
    assert "model.layers.0.mlp.experts.gate_up_proj" in exported
    assert "model.layers.0.mlp.experts.down_proj" in exported
    torch.testing.assert_close(exported["model.layers.0.mlp.experts.gate_up_proj"], raw_gate_up)
    torch.testing.assert_close(exported["model.layers.0.mlp.experts.down_proj"], raw_down)
