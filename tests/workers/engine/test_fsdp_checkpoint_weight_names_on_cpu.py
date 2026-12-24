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
"""The FSDP engine exports weights under the names and shapes of the checkpoint they were loaded from."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM

from verl.utils.tensor.model import convert_weight_keys, convert_weight_layout, record_checkpoint_sources
from verl.workers.engine.fsdp import transformer_impl

TINY = dict(
    vocab_size=32,
    hidden_size=16,
    intermediate_size=24,
    moe_intermediate_size=24,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=2,
    head_dim=8,
    num_local_experts=3,
    num_experts=3,
    num_experts_per_tok=2,
    num_dense_layers=1,
    layer_types=["full_attention", "full_attention"],
    tie_word_embeddings=False,
    pad_token_id=0,
)


@pytest.fixture(
    params=["qwen3", "qwen3_moe", "mixtral", "minimax_m2", "lfm2_moe", "mixtral without prefix", "olmo_hybrid"]
)
def checkpoint(request, tmp_path):
    """A tiny checkpoint and the model loaded from it."""
    model_type, *without_prefix = request.param.split(maxsplit=1)
    layers = {"layer_types": ["linear_attention", "full_attention"]} if model_type == "olmo_hybrid" else {}
    model = AutoModelForCausalLM.from_config(AutoConfig.for_model(model_type, **TINY | layers))
    model.save_pretrained(tmp_path)
    weights = load_file(tmp_path / "model.safetensors")
    if without_prefix:  # as in DeepSeek-V4, transformers adds "model." without recording it
        weights = {name.removeprefix("model."): tensor for name, tensor in weights.items()}
    if model_type == "olmo_hybrid":  # save_pretrained splits into equal parts, but the values are twice as wide
        names = [f"model.layers.0.linear_attn.{part}_conv1d.weight" for part in "qkv"]
        width = weights["model.layers.0.linear_attn.q_proj.weight"].shape[0]
        parts = torch.cat([weights[name] for name in names]).split([width, width, 2 * width])
        weights.update({name: part.clone() for name, part in zip(names, parts, strict=True)})
    save_file(weights, tmp_path / "model.safetensors", metadata={"format": "pt"})
    model = AutoModelForCausalLM.from_pretrained(tmp_path, dtype="float32")
    record_checkpoint_sources(model, tmp_path)
    return weights, model


def _engine(monkeypatch, module, merge_lora=False):
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(transformer_impl, "log_gpu_memory_usage", lambda *args, **kwargs: None)
    monkeypatch.setattr(transformer_impl, "merged_lora_context", lambda *args, **kwargs: nullcontext())  # needs FSDP
    engine = transformer_impl.FSDPEngine.__new__(transformer_impl.FSDPEngine)
    engine.module = module
    engine.model_config = SimpleNamespace(lora={"merge": merge_lora}, hf_config=module.config)
    engine._rollout_weight_quantizer = None
    engine._uses_fsdp2_cpu_offload_policy = True  # nothing to stage on CPU
    engine._is_offload_param = False
    return engine


@pytest.mark.parametrize("merge_lora", [False, True])
def test_exported_weights_equal_the_checkpoint(checkpoint, monkeypatch, merge_lora):
    expected, model = checkpoint
    if merge_lora:  # a new adapter adds zero
        model = get_peft_model(model, LoraConfig(r=2, target_modules=["q_proj", "v_proj"]))

    weights, _ = _engine(monkeypatch, model, merge_lora).get_per_tensor_param()
    weights = dict(weights)

    assert weights.keys() == expected.keys()
    for name, tensor in weights.items():
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)


def test_lora_base_weights_get_the_checkpoint_names(checkpoint):
    expected, model = checkpoint
    params = {name.replace("q_proj.", "q_proj.base_layer."): tensor for name, tensor in model.state_dict().items()}

    names = {name for name in convert_weight_keys(params, model) if "q_proj" in name}

    assert names == {name.replace("q_proj.", "q_proj.base_layer.") for name in expected if "q_proj" in name}


def test_layout_conversion_streams_layer_by_layer(checkpoint):
    _, model = checkpoint
    params = model.state_dict()
    read = []
    stream = ((read.append(name) or name, tensor) for name, tensor in params.items())

    for name, _ in convert_weight_layout(stream, model, params):
        if "layers.0." in name:
            assert not any("layers.1." in source for source in read)
