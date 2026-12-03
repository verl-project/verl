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

"""Static FP8 export and packed Mistral checkpoint conversion on small CPU tensors."""

import json
import re
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from verl.workers.engine.fsdp.models.loading import prepare_hf_config_for_training
from verl.workers.qat.compressed_tensors import (
    StaticFp8ConfigWeightQuantizer,
    dispatch_rollout_weight_quantizer,
)

_FP8_CONFIG = {"quant_method": "fp8", "activation_scheme": "static"}
_CHECKPOINT_LINEAR = "language_model.model.layers.0.self_attn.q_a_proj"
_LINEAR = "model.language_model.layers.0.self_attn.q_a_proj"
_EXPERTS = "model.language_model.layers.0.mlp.experts"


def _checkpoint(tmp_path, tensors):
    save_file(tensors, tmp_path / "model.safetensors")
    return str(tmp_path)


def test_linear_refits_recompute_weight_scale_without_changing_calibration_or_inputs(tmp_path):
    path = _checkpoint(
        tmp_path,
        {
            _CHECKPOINT_LINEAR + ".weight_scale_inv": torch.tensor([0.25]),
            _CHECKPOINT_LINEAR + ".activation_scale": torch.tensor([0.125]),
        },
    )
    quantizer = dispatch_rollout_weight_quantizer(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(quantization_config=_FP8_CONFIG), local_path=path),
        rollout_config=SimpleNamespace(name="vllm"),
    )
    norm = torch.ones(2, dtype=torch.bfloat16)
    base = torch.tensor([[-1.0, -0.5], [0.0, 1.0]], dtype=torch.bfloat16)
    # Known representable FP8 values give an independent numerical oracle.
    expected = torch.tensor([[-448.0, -224.0], [0.0, 448.0]])
    for magnitude in (1.0, 2.0, 0.0):
        weight = base * magnitude
        before = weight.clone()
        result = dict(quantizer([(_LINEAR + ".weight", weight), ("model.norm.weight", norm)]))
        assert set(result) == {
            _LINEAR + ".weight",
            _LINEAR + ".weight_scale_inv",
            _LINEAR + ".activation_scale",
            "model.norm.weight",
        }
        quantized = result[_LINEAR + ".weight"]
        scale = result[_LINEAR + ".weight_scale_inv"]
        assert quantized.dtype == torch.float8_e4m3fn
        assert torch.isfinite(scale).all() and (scale > 0).all()
        torch.testing.assert_close(quantized.float(), expected if magnitude else torch.zeros_like(expected))
        if magnitude:
            torch.testing.assert_close(scale, torch.tensor([magnitude / 448]))
        else:
            assert scale.item() == torch.finfo(torch.float32).tiny
        torch.testing.assert_close(quantized.float() * scale, weight.float())
        torch.testing.assert_close(result[_LINEAR + ".activation_scale"], torch.tensor([0.125]))
        torch.testing.assert_close(weight, before)
        assert result["model.norm.weight"] is norm


@pytest.mark.parametrize("gate_scale_count", [1, 2], ids=["shared-gate-up-scale", "separate-gate-up-scales"])
def test_packed_experts_keep_projection_and_calibration_mapping(tmp_path, gate_scale_count):
    checkpoint_prefix = "language_model.model.layers.0.mlp.experts"
    scales = {
        checkpoint_prefix + ".gate_up_proj_scale_inv": torch.ones(2, gate_scale_count, 1),
        checkpoint_prefix + ".down_proj_scale_inv": torch.ones(2, 1, 1),
        checkpoint_prefix + ".gate_up_proj_activation_scale": torch.tensor([0.125, 0.25]),
        checkpoint_prefix + ".down_proj_activation_scale": torch.tensor([0.5, 1.0]),
    }
    # Put weight and activation scales in separate shards to exercise the index path.
    weight_scales = {name: value for name, value in scales.items() if name.endswith("_scale_inv")}
    activation_scales = {name: value for name, value in scales.items() if name.endswith("_activation_scale")}
    save_file(weight_scales, tmp_path / "weights.safetensors")
    save_file(activation_scales, tmp_path / "activations.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    name: "weights.safetensors" if name in weight_scales else "activations.safetensors"
                    for name in scales
                }
            }
        )
    )
    quantizer = StaticFp8ConfigWeightQuantizer(_FP8_CONFIG, str(tmp_path))
    base = torch.tensor([[-1.0, -0.5], [0.0, 1.0]], dtype=torch.bfloat16)
    gate_up = torch.stack([torch.cat([base, 2 * base]), torch.cat([3 * base, 4 * base])])
    down = torch.stack([5 * base, 6 * base])
    result = dict(quantizer([(_EXPERTS + ".gate_up_proj", gate_up), (_EXPERTS + ".down_proj", down)]))
    assert len(result) == 18  # two experts, three projections, weight + two scales
    for expert, magnitudes in enumerate(((1, 2, 5), (3, 4, 6))):
        for projection, magnitude in zip(("gate_proj", "up_proj", "down_proj"), magnitudes, strict=True):
            name = f"{_EXPERTS}.{expert}.{projection}"
            scale = result[name + ".weight_scale_inv"]
            torch.testing.assert_close(scale, torch.tensor([magnitude / 448]))
            torch.testing.assert_close(result[name + ".weight"].float() * scale, base.float() * magnitude)
            calibration = (0.5 if projection == "down_proj" else 0.125) * (expert + 1)
            torch.testing.assert_close(result[name + ".activation_scale"], torch.tensor([calibration]))


def test_packed_checkpoint_rejects_invalid_scale_shape(tmp_path):
    path = _checkpoint(
        tmp_path,
        {
            _EXPERTS + ".gate_up_proj_scale_inv": torch.ones(2, 3, 1),
            _EXPERTS + ".gate_up_proj_activation_scale": torch.ones(2),
        },
    )
    with pytest.raises(ValueError, match="Expected per-expert/per-projection scalar FP8 scales"):
        StaticFp8ConfigWeightQuantizer(_FP8_CONFIG, path)


@pytest.mark.parametrize(
    "activation_scale,error",
    [
        (None, "Missing calibrated static FP8 input scales"),
        (torch.tensor([0.0]), "finite positive scalar scale"),
        (torch.tensor([float("nan")]), "finite positive scalar scale"),
        (torch.ones(2), "finite positive scalar scale"),
    ],
    ids=["missing", "nonpositive", "nonfinite", "nonscalar"],
)
def test_static_checkpoint_rejects_invalid_calibration(tmp_path, activation_scale, error):
    tensors = {_LINEAR + ".weight_scale_inv": torch.tensor([1.0])}
    if activation_scale is not None:
        tensors[_LINEAR + ".activation_scale"] = activation_scale
    with pytest.raises(ValueError, match=error):
        StaticFp8ConfigWeightQuantizer(_FP8_CONFIG, _checkpoint(tmp_path, tensors))


@pytest.mark.parametrize("engine,qat_enabled", [("sglang", False), ("vllm", True)])
def test_static_export_rejects_incompatible_rollout_or_qat(engine, qat_enabled):
    with pytest.raises(ValueError, match="only with the vLLM rollout|does not support QAT"):
        dispatch_rollout_weight_quantizer(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(quantization_config=_FP8_CONFIG)),
            rollout_config=SimpleNamespace(name=engine),
            qat_config=SimpleNamespace(enable=qat_enabled, mode="fp8"),
        )


@pytest.mark.parametrize("nested", [False, True], ids=["top-level-config", "text-config"])
@pytest.mark.parametrize("model_type", ["mistral4", "qwen3"])
def test_training_dequantization_does_not_mutate_rollout_config(nested, model_type):
    native = dict(_FP8_CONFIG)
    hf_config = SimpleNamespace(text_config=SimpleNamespace(model_type=model_type))
    owner = hf_config.text_config if nested else hf_config
    owner.quantization_config = native
    training_config, kwargs = prepare_hf_config_for_training(hf_config)
    if model_type != "mistral4":
        assert kwargs == {}
    assert training_config is not hf_config
    assert training_config.quantization_config == {**_FP8_CONFIG, "dequantize": True}
    training_config.quantization_config["activation_scheme"] = "dynamic"
    assert owner.quantization_config == _FP8_CONFIG
    native["activation_scheme"] = "dynamic"
    assert prepare_hf_config_for_training(hf_config) == (hf_config, {})


@pytest.mark.parametrize("projection", ["gate_up_proj", "down_proj"])
@pytest.mark.parametrize("nested", [False, True], ids=["top-level-config", "text-config"])
def test_mistral_packed_checkpoint_uses_real_transformers_conversion(tmp_path, monkeypatch, projection, nested):
    from transformers import conversion_mapping

    # Isolate registration so another model-loading test cannot inherit this mapping.
    monkeypatch.setattr(conversion_mapping, "_checkpoint_conversion_mapping_cache", {})
    monkeypatch.setattr(conversion_mapping, "USER_REGISTERED_MAPPINGS", set())
    hf_config = SimpleNamespace(text_config=SimpleNamespace(model_type="mistral4"))
    owner = hf_config.text_config if nested else hf_config
    owner.quantization_config = dict(_FP8_CONFIG)
    training_config, kwargs = prepare_hf_config_for_training(hf_config)
    assert training_config.quantization_config == {**_FP8_CONFIG, "dequantize": True}
    assert owner.quantization_config == _FP8_CONFIG
    assert prepare_hf_config_for_training(hf_config)[1] == kwargs  # repeated setup must not re-register
    converter = next(
        c
        for c in conversion_mapping.get_checkpoint_conversion_mapping("mistral4")
        if c.target_patterns == [f"mlp.experts.{projection}"]
    )
    source = f"language_model.model.layers.0.mlp.experts.{projection}"
    weight = torch.arange(-8, 8, dtype=torch.float32).reshape(2, 4, 2).to(torch.float8_e4m3fn)
    scales = torch.tensor([0.5, 2.0]).reshape(2, 1, 1)
    _checkpoint(tmp_path, {source: weight, source + "_scale_inv": scales, source + "_activation_scale": torch.ones(2)})
    target = None
    with safe_open(tmp_path / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        for key in checkpoint.keys():
            mapped = key
            for pattern, replacement in kwargs["key_mapping"].items():
                mapped = re.sub(pattern, replacement, mapped)
            target, pattern = converter.rename_source_key(mapped)
            assert pattern is not None
            converter.add_tensor(target, mapped, pattern, checkpoint.get_tensor(key))
    converted = converter.convert(target)
    name = f"model.language_model.layers.0.mlp.experts.{projection}"
    assert set(converted) == {name}
    torch.testing.assert_close(converted[name][0], weight.float() * scales)


@pytest.mark.parametrize("top_level", [False, True], ids=["nested-only", "top-level-and-nested"])
def test_dequantized_hf_export_does_not_reenable_fp8(tmp_path, top_level):
    from transformers import AutoConfig, Mistral3Config, Mistral4Config
    from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer
    from transformers.utils.quantization_config import FineGrainedFP8Config

    native = Mistral3Config(text_config=Mistral4Config(quantization_config=dict(_FP8_CONFIG)))
    if top_level:
        native.quantization_config = dict(_FP8_CONFIG)
    training_config, _ = prepare_hf_config_for_training(native)
    model = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    model.config = training_config
    quantizer = FineGrainedFP8HfQuantizer(
        FineGrainedFP8Config(**training_config.quantization_config), pre_quantized=True
    )
    # Use Transformers' real post-load cleanup and the config save path used by FSDP.
    quantizer.postprocess_model(model)
    model.config.save_pretrained(tmp_path)
    save_file({_LINEAR + ".weight": model.weight.detach()}, tmp_path / "model.safetensors")
    reloaded = AutoConfig.from_pretrained(tmp_path)

    assert (
        dispatch_rollout_weight_quantizer(
            model_config=SimpleNamespace(hf_config=reloaded, local_path=str(tmp_path)),
            rollout_config=SimpleNamespace(name="vllm"),
        )
        is None
    )
    assert not hasattr(reloaded, "quantization_config")
    assert not hasattr(reloaded.text_config, "quantization_config")
    assert native.text_config.quantization_config == _FP8_CONFIG
    if top_level:
        assert native.quantization_config == _FP8_CONFIG
