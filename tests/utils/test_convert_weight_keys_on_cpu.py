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
"""Weight sync sends checkpoint names, which SGLang's VLM loaders match literally.

transformers 5 dropped ``_checkpoint_conversion_mapping``; Qwen2-VL and Qwen2.5-VL keep
``model.language_model.*`` / ``model.visual.*`` in memory but ``model.*`` / ``visual.*`` on disk.
"""

import pytest
import torch
import transformers

from verl.utils.tensor.model import convert_weight_keys

TEXT = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=1,
    num_attention_heads=2,
    num_key_value_heads=1,
    vocab_size=128,
    head_dim=32,
)


def _meta_model(config_cls, model_cls, **kwargs):
    with torch.device("meta"):
        return model_cls(config_cls(**kwargs))


def _sent_names(model):
    return set(convert_weight_keys({name: None for name in model.state_dict()}, model))


@pytest.mark.parametrize(
    ("config_cls", "model_cls", "vision"),
    [
        (
            transformers.Qwen2_5_VLConfig,
            transformers.Qwen2_5_VLForConditionalGeneration,
            dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64),
        ),
        (
            transformers.Qwen2VLConfig,
            transformers.Qwen2VLForConditionalGeneration,
            dict(depth=1, embed_dim=32, hidden_size=64, num_heads=2),
        ),
    ],
)
def test_qwen2_vl_families_send_checkpoint_names(config_cls, model_cls, vision):
    names = _sent_names(_meta_model(config_cls, model_cls, text_config=TEXT, vision_config=vision))

    assert "visual.blocks.0.mlp.gate_proj.weight" in names or "visual.blocks.0.mlp.fc1.weight" in names
    assert "model.layers.0.self_attn.q_proj.weight" in names
    assert "model.embed_tokens.weight" in names
    assert not any(name.startswith(("model.visual.", "model.language_model.")) for name in names)


@pytest.mark.parametrize(
    ("config_cls", "model_cls", "kwargs"),
    [
        (transformers.Qwen3Config, transformers.Qwen3ForCausalLM, TEXT),
        (
            transformers.Qwen3MoeConfig,
            transformers.Qwen3MoeForCausalLM,
            dict(TEXT, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32),
        ),
        (
            transformers.Qwen3VLConfig,
            transformers.Qwen3VLForConditionalGeneration,
            dict(
                text_config=TEXT,
                vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64),
            ),
        ),
    ],
)
def test_models_whose_checkpoints_use_memory_names_are_unchanged(config_cls, model_cls, kwargs):
    model = _meta_model(config_cls, model_cls, **kwargs)
    assert _sent_names(model) == set(model.state_dict())


def test_lora_wrapped_qwen2_5_vl_sends_checkpoint_names():
    # FSDP LoRA exports pass the PeftModel; their keys are already the base model's names.
    peft = pytest.importorskip("peft")
    vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)
    base = transformers.Qwen2_5_VLForConditionalGeneration(
        transformers.Qwen2_5_VLConfig(text_config=TEXT, vision_config=vision)
    )
    model = peft.get_peft_model(base, peft.LoraConfig(r=2, target_modules=["q_proj"]))
    names = set(convert_weight_keys({name: None for name in model.base_model.model.state_dict()}, model))

    assert "model.layers.0.self_attn.q_proj.base_layer.weight" in names
    assert "model.layers.0.self_attn.q_proj.lora_A.default.weight" in names
    assert not any(name.startswith(("model.visual.", "model.language_model.")) for name in names)
