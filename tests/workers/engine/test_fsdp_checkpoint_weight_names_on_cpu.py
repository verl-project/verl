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

import json
import shutil
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import CONFIG_MAPPING, AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

from verl.utils.tensor.model import convert_weight_keys, convert_weight_layout, record_checkpoint_sources
from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.utils.fsdp_utils import (
    normalize_peft_param_name,
    replace_lora_wrapper,
    unfuse_moe_params,
)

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
OVERRIDES = {
    "olmo_hybrid": {"layer_types": ["linear_attention", "full_attention"]},
    "hrm_text": {"layer_types": None, "num_hidden_layers": 8, "num_layers_per_stack": 1},
}


@pytest.fixture(
    params=[
        "qwen3",
        "qwen3_moe",
        "mixtral",
        "minimax_m2",
        "lfm2_moe",
        "mixtral without prefix",
        "olmo_hybrid",
        "hrm_text",
    ]
)
def checkpoint(request, tmp_path):
    """A tiny checkpoint and the model loaded from it."""
    model_type, *without_prefix = request.param.split(maxsplit=1)
    if model_type not in CONFIG_MAPPING:
        pytest.skip(f"{model_type} needs a newer transformers")
    config = TINY | OVERRIDES.get(model_type, {})
    model = AutoModelForCausalLM.from_config(AutoConfig.for_model(model_type, **config))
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
    engine._is_lora = False
    engine.rank = 0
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


def test_records_a_checkpoint_given_as_model_id(checkpoint, tmp_path, monkeypatch):
    """The index beside the single file is what an earlier ``save_pretrained`` with more files leaves."""
    _, model = checkpoint
    expected = model.__dict__.pop("_checkpoint_sources", None)
    cache = tmp_path / "models--org--name"
    shutil.copytree(tmp_path, cache / "snapshots" / "0")
    index = {"weight_map": {"lm_head.weight": "model-00001-of-00002.safetensors"}}
    (cache / "snapshots" / "0" / "model.safetensors.index.json").write_text(json.dumps(index))
    (cache / "refs").mkdir()
    (cache / "refs" / "main").write_text("0")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))

    record_checkpoint_sources(model, "org/name")

    assert getattr(model, "_checkpoint_sources", None) == expected


def test_lora_base_weights_equal_the_checkpoint(checkpoint):
    expected, model = checkpoint
    peft_config = LoraConfig(target_modules=["q_proj", "v_proj"])
    params = {replace_lora_wrapper(name, peft_config): tensor for name, tensor in model.state_dict().items()}
    assert any(".base_layer." in name for name in params)

    params = convert_weight_keys(params, model)
    weights = dict(convert_weight_layout(params.items(), model, params))

    assert {name.replace(".base_layer.", ".") for name in weights} == expected.keys()
    for name, tensor in weights.items():
        torch.testing.assert_close(tensor, expected[name.replace(".base_layer.", ".")], rtol=0, atol=0)


def test_qwen3_vl_moe_with_lora_equals_the_checkpoint(tmp_path):
    """Its conversion looks parameters up in the model, where PEFT and FSDP1 hide them."""
    vision = dict(depth=1, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=16)
    vision |= dict(num_position_embeddings=16, deepstack_visual_indexes=[0])
    config = AutoConfig.for_model("qwen3_vl_moe", text_config=TINY, vision_config=vision, tie_word_embeddings=False)
    AutoModelForImageTextToText.from_config(config).save_pretrained(tmp_path)
    expected = load_file(tmp_path / "model.safetensors")
    model = AutoModelForImageTextToText.from_pretrained(tmp_path, dtype="float32")
    record_checkpoint_sources(model, tmp_path)
    model = get_peft_model(model, LoraConfig(target_modules=["q_proj", "v_proj"]))

    params = convert_weight_keys(normalize_peft_param_name(model.state_dict()), model)
    weights = dict(convert_weight_layout(params.items(), model, params))

    assert weights.keys() == expected.keys()
    for name, tensor in weights.items():
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)


def test_layout_conversion_streams_layer_by_layer(checkpoint):
    _, model = checkpoint
    params = model.state_dict()
    read = []
    stream = ((read.append(name) or name, tensor) for name, tensor in params.items())

    for name, _ in convert_weight_layout(stream, model, params):
        if "layers.0." in name:
            assert not any("layers.1." in source for source in read)


def test_sharded_export_warns_once_about_other_names(checkpoint, monkeypatch, caplog):
    expected, model = checkpoint
    engine = _engine(monkeypatch, model)

    params, _ = engine.get_per_tensor_param_shard()
    engine.get_per_tensor_param_shard()

    params = [(name, shard.view(spec.full_shape)) for name, shard, spec in params]
    sent = {name for name, _ in unfuse_moe_params(params, model.config.model_type)}
    assert len(caplog.records) == (0 if sent == expected.keys() else 1)
