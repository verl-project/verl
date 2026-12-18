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

import re
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from verl.workers.engine.fsdp.models.loading import prepare_hf_config_for_training
from verl.workers.qat.compressed_tensors import (
    StaticFp8ConfigWeightQuantizer,
    dispatch_rollout_weight_quantizer,
)

_FP8_CONFIG = {"quant_method": "fp8", "activation_scheme": "static"}
_CHECKPOINT_LINEAR = "language_model.model.layers.0.self_attn.q_a_proj"
_LINEAR = "model.language_model.layers.0.self_attn.q_a_proj"
_EXPERTS = "model.language_model.layers.0.mlp.experts"


@pytest.fixture
def checkpoint_tensors(monkeypatch):
    """Provide checkpoint scales in memory at the safetensors read boundary."""
    tensors = {}
    shard = SimpleNamespace(keys=tensors.keys, get_tensor=tensors.__getitem__)
    monkeypatch.setattr("safetensors.safe_open", lambda *args, **kwargs: nullcontext(shard))
    return tensors


def test_linear_refits_recompute_weight_scale_without_changing_calibration_or_inputs(checkpoint_tensors):
    checkpoint_tensors.update(
        {
            _CHECKPOINT_LINEAR + ".weight_scale_inv": torch.tensor([0.25]),
            _CHECKPOINT_LINEAR + ".activation_scale": torch.tensor([0.125]),
        }
    )
    quantizer = dispatch_rollout_weight_quantizer(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(quantization_config=_FP8_CONFIG), local_path="checkpoint"
        ),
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
def test_packed_experts_keep_projection_and_calibration_mapping(checkpoint_tensors, gate_scale_count):
    checkpoint_prefix = "language_model.model.layers.0.mlp.experts"
    scales = {
        checkpoint_prefix + ".gate_up_proj_scale_inv": torch.ones(2, gate_scale_count, 1),
        checkpoint_prefix + ".down_proj_scale_inv": torch.ones(2, 1, 1),
        checkpoint_prefix + ".gate_up_proj_activation_scale": torch.tensor([0.125, 0.25]),
        checkpoint_prefix + ".down_proj_activation_scale": torch.tensor([0.5, 1.0]),
    }
    checkpoint_tensors.update(scales)
    quantizer = StaticFp8ConfigWeightQuantizer(_FP8_CONFIG, "checkpoint")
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


def test_packed_checkpoint_rejects_invalid_scale_shape(checkpoint_tensors):
    checkpoint_tensors.update(
        {
            _EXPERTS + ".gate_up_proj_scale_inv": torch.ones(2, 3, 1),
            _EXPERTS + ".gate_up_proj_activation_scale": torch.ones(2),
        }
    )
    with pytest.raises(ValueError, match="Expected per-expert/per-projection scalar FP8 scales"):
        StaticFp8ConfigWeightQuantizer(_FP8_CONFIG, "checkpoint")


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
def test_static_checkpoint_rejects_invalid_calibration(checkpoint_tensors, activation_scale, error):
    tensors = {_LINEAR + ".weight_scale_inv": torch.tensor([1.0])}
    if activation_scale is not None:
        tensors[_LINEAR + ".activation_scale"] = activation_scale
    checkpoint_tensors.update(tensors)
    with pytest.raises(ValueError, match=error):
        StaticFp8ConfigWeightQuantizer(_FP8_CONFIG, "checkpoint")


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


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "wrapped"])
def test_mistral_packed_experts_are_dequantized(monkeypatch, wrapped):
    from transformers import Mistral3Config, Mistral4Config, conversion_mapping
    from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer
    from transformers.utils.quantization_config import FineGrainedFP8Config

    monkeypatch.setattr(conversion_mapping, "_checkpoint_conversion_mapping_cache", None)
    monkeypatch.setattr(conversion_mapping, "USER_REGISTERED_MAPPINGS", set())
    config = Mistral4Config(quantization_config=dict(_FP8_CONFIG))
    if wrapped:
        config = Mistral3Config(text_config=config)
    original_config = config.to_dict()
    training_config, kwargs = prepare_hf_config_for_training(config)
    assert config.to_dict() == original_config
    assert training_config.quantization_config == {**_FP8_CONFIG, "dequantize": True}
    assert prepare_hf_config_for_training(config)[1] == kwargs
    converters = conversion_mapping.get_checkpoint_conversion_mapping("mistral4")
    for projection in ("gate_up_proj", "down_proj"):
        converter = next(c for c in converters if c.target_patterns == [f"mlp.experts.{projection}"])
        weight = torch.arange(-8, 8).reshape(2, 4, 2).float().to(torch.float8_e4m3fn)
        scales = torch.tensor([0.5, 2.0]).reshape(2, 1, 1)
        if wrapped and projection == "gate_up_proj":
            scales = torch.cat([scales, scales * 2], dim=1)
        source_prefix = "language_model.model" if wrapped else "model"
        source = f"{source_prefix}.layers.0.mlp.experts.{projection}"
        for suffix, tensor in (("", weight), ("_scale_inv", scales), ("_activation_scale", torch.ones(2))):
            name = source + suffix
            for pattern, replacement in kwargs["key_mapping"].items():
                name = re.sub(pattern, replacement, name)
            target, pattern = converter.rename_source_key(name)
            assert pattern is not None
            converter.add_tensor(target, name, pattern, tensor)
        converted = converter.convert(target)
        prefix = "model.language_model" if wrapped else "model"
        name = f"{prefix}.layers.0.mlp.experts.{projection}"
        assert set(converted) == {name}
        expanded_scales = scales.repeat_interleave(weight.shape[1] // scales.shape[1], dim=1)
        torch.testing.assert_close(converted[name][0], weight.float() * expanded_scales)

    # Exercise HF's post-load config cleanup and serialization without writing a checkpoint.
    model = torch.nn.Linear(2, 2)
    model.config = training_config
    quantizer = FineGrainedFP8HfQuantizer(
        FineGrainedFP8Config(**training_config.quantization_config), pre_quantized=True
    )
    quantizer.postprocess_model(model)
    reloaded_config = type(config).from_dict(model.config.to_dict())
    assert not hasattr(reloaded_config, "quantization_config")
    if wrapped:
        assert not hasattr(reloaded_config.text_config, "quantization_config")
    assert (
        dispatch_rollout_weight_quantizer(
            model_config=SimpleNamespace(hf_config=reloaded_config), rollout_config=SimpleNamespace(name="vllm")
        )
        is None
    )
