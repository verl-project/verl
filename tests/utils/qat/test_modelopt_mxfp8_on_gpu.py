# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
from types import SimpleNamespace

import pytest
import torch

from verl.utils.distributed.device import get_device_name, is_device_available
from verl.workers.config.model import resolve_fused_kernel_backend

pytest.importorskip("compressed_tensors")
pytest.importorskip("modelopt")

# Hide an unusable optional FlashAttention-4 package before ModelOpt imports Megatron.
# isort: off
import verl.workers.engine.megatron.models  # noqa: F401
import modelopt.torch.quantization as mtq
from verl.workers.qat.modelopt import (
    _Fp8FakeQuant,
    _Mxfp4FakeQuant,
    _assert_grouped_scale_boundaries,
    _group_fake_quant_weights,
    _patch_te_grouped_weight_fake_quant,
    _nvfp4_input_backend,
    _nvfp4_weight_backend,
    build_quantize_config,
)
from verl.workers.qat.compressed_tensors import (
    CompressedTensorsWeightQuantizer,
    Fp8ConfigWeightQuantizer,
    _compress_weight,
    _scheme_for_preset,
    build_compressed_tensors_config,
    dispatch_rollout_weight_quantizer,
    qat_modes_for_config,
)
# isort: on

DEVICE_NAME = get_device_name()
if DEVICE_NAME == "npu":
    import megatron_adaptor  # noqa: F401


def _is_qat_tilelang_supported() -> bool:
    if DEVICE_NAME not in ("cuda", "npu") or not is_device_available():
        return False
    if DEVICE_NAME == "cuda":
        return torch.cuda.get_device_capability()[0] >= 9
    return resolve_fused_kernel_backend("auto") == "tilelang"


_skip_without_qat_tilelang = pytest.mark.skipif(
    not _is_qat_tilelang_supported(),
    reason="TileLang QAT kernels need an SM90+ CUDA GPU or Ascend 950 NPU with TileLang",
)


@pytest.fixture(autouse=True)
def _allow_test_models_without_enabled_weight_quantizers(monkeypatch):
    # Several unit tests intentionally ignore every weight-bearing module.
    monkeypatch.setenv("MODELOPT_SKIP_WEIGHT_QUANT_CHECK", "1")


def _entry(config: dict, name: str):
    return next(entry for entry in config["quant_cfg"] if entry["quantizer_name"] == name)


def test_mxfp8_qat_uses_tilelang_backend_with_modelopt_numerics():
    config = build_quantize_config("mxfp8")

    assert config["algorithm"] is None
    weight_cfg = _entry(config, "*weight_quantizer")["cfg"]
    input_cfg = _entry(config, "*input_quantizer")["cfg"]
    assert weight_cfg["num_bits"] == (4, 3)
    assert weight_cfg["block_sizes"] == {-1: 32, "type": "dynamic", "scale_bits": (8, 0)}
    assert weight_cfg["backend"] == "verl_mxfp8"
    assert input_cfg["backend"] == "verl_mxfp8"


def test_mxfp8_qat_appends_user_ignores_without_mutating_modelopt_preset():
    original = mtq.normalize_quant_cfg_list(mtq.MXFP8_DEFAULT_CFG["quant_cfg"])

    config = build_quantize_config("mxfp8", ["*linear_attn.in_proj_a"])

    model = torch.nn.Module()
    model.linear_attn = torch.nn.Module()
    model.linear_attn.in_proj_a = torch.nn.Linear(128, 32, bias=False)
    model.linear_attn.in_proj_c = torch.nn.Linear(128, 128, bias=False)
    mtq.quantize(model, config)

    assert not model.linear_attn.in_proj_a.input_quantizer.is_enabled
    assert not model.linear_attn.in_proj_a.weight_quantizer.is_enabled
    assert model.linear_attn.in_proj_c.input_quantizer.is_enabled
    assert model.linear_attn.in_proj_c.weight_quantizer.is_enabled
    assert mtq.normalize_quant_cfg_list(mtq.MXFP8_DEFAULT_CFG["quant_cfg"]) == original


@pytest.mark.parametrize("mode", ["fp8", "mxfp8"])
@pytest.mark.parametrize(
    "pattern, input_enabled, weight_enabled",
    [
        ("projection", False, False),
        ("projectio?", False, False),
        ("projection.*", False, False),
        ("projection.weight_quantizer", True, False),
        ("*input_quantizer", False, True),
    ],
)
def test_qat_ignore_module_and_quantizer_patterns(mode, pattern, input_enabled, weight_enabled):
    model = torch.nn.Module()
    model.projection = torch.nn.Linear(128, 128, bias=False)
    mtq.quantize(model, build_quantize_config(mode, [pattern]))

    assert model.projection.input_quantizer.is_enabled == input_enabled
    assert model.projection.weight_quantizer.is_enabled == weight_enabled


@pytest.mark.parametrize(
    "pattern, module_name", [("lm_head", "output_layer"), ("*mlp.gate", "router"), ("*self_attn*", "self_attention")]
)
def test_qat_ignore_keeps_megatron_aliases(pattern, module_name):
    model = torch.nn.Module()
    model.add_module(module_name, torch.nn.Linear(128, 128, bias=False))
    mtq.quantize(model, build_quantize_config("fp8", [pattern]))

    layer = model.get_submodule(module_name)
    assert not layer.input_quantizer.is_enabled
    assert not layer.weight_quantizer.is_enabled


def test_fp8_ignored_module_preserves_forward_and_backward():
    torch.manual_seed(7)
    model = torch.nn.Module()
    model.projection = torch.nn.Linear(128, 32, bias=False).to(torch.bfloat16)
    reference = copy.deepcopy(model.projection)
    mtq.quantize(model, build_quantize_config("fp8", ["projection"]))
    inputs = torch.randn(16, 128, dtype=torch.bfloat16, requires_grad=True)
    reference_inputs = inputs.detach().clone().requires_grad_(True)

    actual = model.projection(inputs)
    expected = reference(reference_inputs)
    actual.float().square().mean().backward()
    expected.float().square().mean().backward()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(model.projection.weight.grad, reference.weight.grad, rtol=0, atol=0)
    torch.testing.assert_close(inputs.grad, reference_inputs.grad, rtol=0, atol=0)


@_skip_without_qat_tilelang
@pytest.mark.parametrize("mode", ["fp8", "mxfp8"])
def test_tilelang_qat_backend_runs_linear_forward_and_backward(mode):
    model = torch.nn.Module()
    model.projection = torch.nn.Linear(256, 256, bias=False, device=DEVICE_NAME, dtype=torch.bfloat16)
    mtq.quantize(model, build_quantize_config(mode))
    inputs = torch.randn(8, 256, device=DEVICE_NAME, dtype=torch.bfloat16, requires_grad=True)

    model.projection(inputs).float().square().mean().backward()

    assert inputs.grad is not None
    assert model.projection.weight.grad is not None


@_skip_without_qat_tilelang
@pytest.mark.parametrize("mode", ["fp8", "mxfp8", "mxfp4", "mxfp4_w4a16"])
def test_modelopt_qat_uses_grouped_kernel_for_te_expert_weight_fake_quant(mode):
    import transformer_engine.pytorch as te

    _patch_te_grouped_weight_fake_quant()
    model = torch.nn.Module()
    model.mlp = torch.nn.Module()
    model.mlp.experts = torch.nn.Module()
    model.mlp.experts.projection = te.GroupedLinear(
        2,
        256,
        256,
        bias=False,
        params_dtype=torch.bfloat16,
        device=DEVICE_NAME,
    )
    mtq.quantize(model, build_quantize_config(mode))
    projection = model.mlp.experts.projection
    weight_calls = [[], []]
    hooks = [
        quantizer.register_forward_hook(
            lambda module, inputs, output, expert=expert: weight_calls[expert].append(inputs[0].shape)
        )
        for expert, quantizer in enumerate(projection.weight_quantizer)
    ]
    inputs = torch.randn(16, 256, device=DEVICE_NAME, dtype=torch.bfloat16, requires_grad=True)

    output = projection(inputs, torch.tensor([7, 9], dtype=torch.int64))
    output.float().square().mean().backward()
    for hook in hooks:
        hook.remove()

    # The pointer-table kernel bypasses the per-expert quantizer modules.
    assert weight_calls == [[], []]
    assert inputs.grad is not None
    assert projection.weight0.grad is not None
    assert projection.weight1.grad is not None


@_skip_without_qat_tilelang
@pytest.mark.parametrize("mode", ["fp8", "mxfp8", "mxfp4", "mxfp4_w4a16"])
def test_grouped_expert_weight_fake_quant_matches_per_expert(mode):
    import transformer_engine.pytorch as te

    model = torch.nn.Module()
    model.mlp = torch.nn.Module()
    model.mlp.experts = torch.nn.Module()
    model.mlp.experts.projection = te.GroupedLinear(
        3,
        256,
        256,
        bias=False,
        params_dtype=torch.bfloat16,
        device=DEVICE_NAME,
    )
    mtq.quantize(model, build_quantize_config(mode))
    projection = model.mlp.experts.projection
    quantizers = projection.weight_quantizer
    weights = tuple(getattr(projection, f"weight{i}") for i in range(3))

    expected = tuple(quantizer(weight) for quantizer, weight in zip(quantizers, weights, strict=True))
    actual = _group_fake_quant_weights(weights, quantizers)

    for grouped, per_expert in zip(actual, expected, strict=True):
        torch.testing.assert_close(grouped, per_expert, rtol=0, atol=0)


def test_grouped_fp8_weight_fake_quant_rejects_cross_expert_scale_blocks():
    quantizer = SimpleNamespace(
        backend="verl_fp8_block",
        backend_extra_args={"block_sizes": [128, 128]},
    )
    weights = (torch.empty(192, 256), torch.empty(192, 256))

    with pytest.raises(AssertionError, match="cross an expert boundary"):
        _assert_grouped_scale_boundaries(weights, quantizer)


def test_mxfp8_rollout_requires_explicit_shape_ignore():
    pattern = r"re:.*linear_attn\.in_proj_[ab]$"

    config = build_compressed_tensors_config(
        linear="MXFP8",
        moe="MXFP8",
        ignore=[pattern],
        config_file=None,
        # Config construction must not inspect the checkpoint.
        model_path="/path/does/not/exist",
    )

    assert pattern in config["ignore"]


def test_mxfp4_rollout_is_moe_only_w4a8_mx():
    config = build_compressed_tensors_config(
        linear=None,
        moe="MXFP4",
        ignore=[],
        config_file=None,
    )

    scheme = config["config_groups"]["group_moe"]
    assert scheme["format"] == "mxfp4-pack-quantized"
    assert scheme["weights"]["num_bits"] == 4
    assert scheme["weights"]["group_size"] == 32
    assert scheme["weights"]["scale_dtype"] == "torch.uint8"
    assert scheme["input_activations"]["num_bits"] == 8
    assert scheme["input_activations"]["group_size"] == 32
    assert scheme["input_activations"]["dynamic"] is True
    assert qat_modes_for_config(config) == {"mxfp4"}

    with pytest.raises(ValueError, match="only for routed MoE experts"):
        build_compressed_tensors_config(
            linear="MXFP4",
            moe=None,
            ignore=[],
            config_file=None,
        )


def test_mxfp4_bf16_activation_rollout_is_w4a16():
    config = build_compressed_tensors_config(
        linear=None, moe="MXFP4", moe_activation="bf16", ignore=[], config_file=None
    )
    w4a8 = build_compressed_tensors_config(linear=None, moe="MXFP4", ignore=[], config_file=None)

    scheme = config["config_groups"]["group_moe"]
    assert scheme["format"] == "mxfp4-pack-quantized"
    assert scheme["weights"] == w4a8["config_groups"]["group_moe"]["weights"]
    assert scheme.get("input_activations") is None
    assert qat_modes_for_config(config) == {"mxfp4_w4a16"}

    with pytest.raises(ValueError, match="moe_activation='bf16'"):
        build_compressed_tensors_config(linear=None, moe="NVFP4", moe_activation="bf16", ignore=[], config_file=None)


@_skip_without_qat_tilelang
def test_mxfp4_rollout_quantizes_packed_experts():
    config = build_compressed_tensors_config(
        linear=None,
        moe="MXFP4",
        ignore=[],
        config_file=None,
    )
    quantizer = CompressedTensorsWeightQuantizer(config)
    weights = torch.linspace(-1, 1, 2 * 64 * 32, device=DEVICE_NAME, dtype=torch.bfloat16).reshape(2, 64, 32)

    result = dict(quantizer([("model.layers.0.mlp.experts.gate_up_proj", weights)]))

    assert set(result) == {
        "model.layers.0.mlp.experts.0.gate_proj.weight_packed",
        "model.layers.0.mlp.experts.0.gate_proj.weight_scale",
        "model.layers.0.mlp.experts.0.up_proj.weight_packed",
        "model.layers.0.mlp.experts.0.up_proj.weight_scale",
        "model.layers.0.mlp.experts.1.gate_proj.weight_packed",
        "model.layers.0.mlp.experts.1.gate_proj.weight_scale",
        "model.layers.0.mlp.experts.1.up_proj.weight_packed",
        "model.layers.0.mlp.experts.1.up_proj.weight_scale",
    }
    assert result["model.layers.0.mlp.experts.0.gate_proj.weight_packed"].dtype == torch.uint8
    assert result["model.layers.0.mlp.experts.0.gate_proj.weight_packed"].shape == (32, 16)
    assert result["model.layers.0.mlp.experts.0.gate_proj.weight_scale"].dtype == torch.uint8
    assert result["model.layers.0.mlp.experts.0.gate_proj.weight_scale"].shape == (32, 1)


@_skip_without_qat_tilelang
def test_native_fp8_config_export_uses_vllm_scale_names():
    quantizer = Fp8ConfigWeightQuantizer(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["model.layers.0.mlp.gate"],
        }
    )
    weight = torch.linspace(-1, 1, 256 * 256, device=DEVICE_NAME, dtype=torch.bfloat16).reshape(256, 256)
    expert = torch.randn(256, 256, device=DEVICE_NAME, dtype=torch.bfloat16)
    gate = torch.randn(16, 256, dtype=torch.bfloat16)

    result = dict(
        quantizer(
            [
                ("model.layers.0.self_attn.q_proj.weight", weight),
                ("model.layers.0.block_sparse_moe.experts.0.w1.weight", expert),
                ("model.layers.0.mlp.gate.weight", gate),
            ]
        )
    )

    assert set(result) == {
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_proj.weight_scale_inv",
        "model.layers.0.block_sparse_moe.experts.0.w1.weight",
        "model.layers.0.block_sparse_moe.experts.0.w1.weight_scale_inv",
        "model.layers.0.mlp.gate.weight",
    }
    assert result["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float8_e4m3fn
    assert result["model.layers.0.self_attn.q_proj.weight_scale_inv"].shape == (2, 2)
    assert result["model.layers.0.block_sparse_moe.experts.0.w1.weight"].dtype == torch.float8_e4m3fn
    assert result["model.layers.0.mlp.gate.weight"] is gate


def test_native_fp8_config_export_keeps_default_ignored_layers_in_high_precision():
    quantizer = Fp8ConfigWeightQuantizer(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        }
    )
    embedding = torch.randn(256, 256, dtype=torch.bfloat16)
    lm_head = torch.randn(256, 256, dtype=torch.bfloat16)
    router = torch.randn(16, 256, dtype=torch.bfloat16)

    result = dict(
        quantizer(
            [
                ("model.embed_tokens.weight", embedding),
                ("lm_head.weight", lm_head),
                ("model.layers.0.mlp.gate.weight", router),
            ]
        )
    )

    expected = {
        "model.embed_tokens.weight": embedding,
        "lm_head.weight": lm_head,
        "model.layers.0.mlp.gate.weight": router,
    }
    assert result.keys() == expected.keys()
    assert all(result[name] is tensor for name, tensor in expected.items())


@_skip_without_qat_tilelang
def test_native_fp8_config_export_unpacks_fused_experts():
    quantizer = Fp8ConfigWeightQuantizer(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        }
    )
    down = torch.randn(2, 256, 128, device=DEVICE_NAME, dtype=torch.bfloat16)
    gate_up = torch.randn(2, 256, 128, device=DEVICE_NAME, dtype=torch.bfloat16)

    result = dict(
        quantizer(
            [
                ("model.layers.0.mlp.experts.down_proj", down),
                ("model.layers.0.mlp.experts.gate_up_proj", gate_up),
            ]
        )
    )

    assert set(result) == {
        "model.layers.0.mlp.experts.0.down_proj.weight",
        "model.layers.0.mlp.experts.0.down_proj.weight_scale_inv",
        "model.layers.0.mlp.experts.1.down_proj.weight",
        "model.layers.0.mlp.experts.1.down_proj.weight_scale_inv",
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight_scale_inv",
        "model.layers.0.mlp.experts.1.gate_proj.weight",
        "model.layers.0.mlp.experts.1.gate_proj.weight_scale_inv",
        "model.layers.0.mlp.experts.1.up_proj.weight",
        "model.layers.0.mlp.experts.1.up_proj.weight_scale_inv",
    }
    assert result["model.layers.0.mlp.experts.0.down_proj.weight"].dtype == torch.float8_e4m3fn


def _rollout_config(**quantization):
    return SimpleNamespace(
        quantization=SimpleNamespace(
            linear=quantization.get("linear"),
            moe=quantization.get("moe"),
            moe_activation=quantization.get("moe_activation"),
            ignore=quantization.get("ignore", []),
            config_file=quantization.get("config_file"),
        )
    )


def test_weight_quantizer_dispatches_native_fp8_and_deepseek_passthrough():
    fp8_config = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
    }
    standard_model = SimpleNamespace(
        local_path="/model",
        hf_config=SimpleNamespace(model_type="glm_moe_dsa", text_config=None, quantization_config=fp8_config),
    )
    deepseek_model = SimpleNamespace(
        local_path="/model",
        hf_config=SimpleNamespace(
            model_type="deepseek_v4", text_config=None, quantization_config={"quant_method": "fp8"}
        ),
    )

    standard = dispatch_rollout_weight_quantizer(model_config=standard_model, rollout_config=_rollout_config())
    deepseek = dispatch_rollout_weight_quantizer(model_config=deepseek_model, rollout_config=_rollout_config())

    assert isinstance(standard, Fp8ConfigWeightQuantizer)
    assert standard.passthrough is False
    assert isinstance(deepseek, Fp8ConfigWeightQuantizer)
    assert deepseek.passthrough is True
    weight = torch.tensor([-1, 2], dtype=torch.int8)
    scale = torch.tensor([127, -1], dtype=torch.float8_e8m0fnu)
    dense = torch.ones(2, dtype=torch.bfloat16)
    result = dict(
        deepseek(
            [
                ("model.layers.0.mlp.experts.0.weight", weight),
                ("model.layers.0.mlp.experts.0.scale", scale),
                ("model.layers.0.self_attn.q_proj.weight", dense),
            ]
        )
    )
    assert result["model.layers.0.mlp.experts.0.weight"].dtype == torch.uint8
    assert result["model.layers.0.mlp.experts.0.weight"].data_ptr() == weight.data_ptr()
    assert result["model.layers.0.mlp.experts.0.scale"].dtype == torch.uint8
    assert result["model.layers.0.mlp.experts.0.scale"].data_ptr() == scale.data_ptr()
    assert result["model.layers.0.self_attn.q_proj.weight"] is dense


def test_weight_quantizer_dispatches_native_and_override_compressed_tensors():
    native_config = build_compressed_tensors_config(linear="FP8_BLOCK", moe="FP8_BLOCK", ignore=[], config_file=None)
    native_model = SimpleNamespace(
        local_path="/model",
        hf_config=SimpleNamespace(model_type="qwen3_5_moe", text_config=None, quantization_config=native_config),
    )
    bf16_model = SimpleNamespace(
        local_path="/model",
        hf_config=SimpleNamespace(model_type="qwen3_5_moe", text_config=None, quantization_config=None),
    )

    native = dispatch_rollout_weight_quantizer(model_config=native_model, rollout_config=_rollout_config())
    override = dispatch_rollout_weight_quantizer(
        model_config=bf16_model,
        rollout_config=_rollout_config(linear="FP8_BLOCK", moe="FP8_BLOCK"),
    )

    assert isinstance(native, CompressedTensorsWeightQuantizer)
    assert isinstance(override, CompressedTensorsWeightQuantizer)


def test_mixed_mxfp8_linear_mxfp4_moe_uses_composite_qat_mode():
    config = build_compressed_tensors_config(
        linear="MXFP8",
        moe="MXFP4",
        ignore=[],
        config_file=None,
    )

    assert config["format"] == "mixed-precision"
    assert qat_modes_for_config(config) == {"mxfp4_mxfp8"}


@pytest.mark.parametrize(
    ("qat_mode", "dense_mxfp8"),
    [("mxfp4", False), ("mxfp4_mxfp8", True)],
)
def test_mxfp4_qat_combines_mxfp4_weights_with_mxfp8_inputs(qat_mode, dense_mxfp8):
    config = build_quantize_config(qat_mode)
    weight_cfg = _entry(config, "*mlp.experts*weight_quantizer")["cfg"]
    input_cfg = _entry(config, "*mlp.experts*input_quantizer")["cfg"]

    assert weight_cfg["num_bits"] == (2, 1)
    assert weight_cfg["block_sizes"] == {-1: 32, "type": "dynamic", "scale_bits": (8, 0)}
    assert weight_cfg["backend"] == "verl_mxfp4"
    assert input_cfg["num_bits"] == (4, 3)
    assert input_cfg["block_sizes"] == {-1: 32, "type": "dynamic", "scale_bits": (8, 0)}
    assert input_cfg["backend"] == "verl_mxfp8"
    assert config["algorithm"] is None

    generic_weight_entries = [entry for entry in config["quant_cfg"] if entry["quantizer_name"] == "*weight_quantizer"]
    assert bool(generic_weight_entries) is dense_mxfp8


def test_mxfp4_w4a16_qat_quantizes_expert_weights_only():
    config = build_quantize_config("mxfp4_w4a16")
    weight_cfg = _entry(config, "*mlp.experts*weight_quantizer")["cfg"]

    assert weight_cfg["num_bits"] == (2, 1)
    assert weight_cfg["block_sizes"] == {-1: 32, "type": "dynamic", "scale_bits": (8, 0)}
    assert weight_cfg["backend"] == "verl_mxfp4"
    names = {entry["quantizer_name"] for entry in config["quant_cfg"]}
    assert "*mlp.experts*input_quantizer" not in names
    assert "*weight_quantizer" not in names
    assert config["algorithm"] is None


@pytest.mark.parametrize(
    ("moe_activation", "qat_mode", "matches"),
    [("bf16", "mxfp4_w4a16", True), ("bf16", "mxfp4", False), (None, "mxfp4_w4a16", False)],
)
def test_mxfp4_w4a16_qat_pairs_only_with_bf16_activation_rollout(moe_activation, qat_mode, matches):
    model = SimpleNamespace(
        local_path="/model",
        hf_config=SimpleNamespace(model_type="qwen3_moe", text_config=None, quantization_config=None),
    )
    rollout = _rollout_config(moe="MXFP4", moe_activation=moe_activation)
    qat = SimpleNamespace(enable=True, mode=qat_mode)

    if matches:
        quantizer = dispatch_rollout_weight_quantizer(model_config=model, rollout_config=rollout, qat_config=qat)
        assert isinstance(quantizer, CompressedTensorsWeightQuantizer)
    else:
        with pytest.raises(ValueError, match="does not match rollout quantization"):
            dispatch_rollout_weight_quantizer(model_config=model, rollout_config=rollout, qat_config=qat)


def test_mxfp4_w4a16_checkpoint_rolls_out_but_needs_an_override_for_qat():
    def dispatch(moe_activation, qat_mode):
        native = build_compressed_tensors_config(
            linear=None, moe="MXFP4", moe_activation=moe_activation, ignore=[], config_file=None
        )
        hf_config = SimpleNamespace(model_type="qwen3_moe", text_config=None, quantization_config=native)
        return dispatch_rollout_weight_quantizer(
            model_config=SimpleNamespace(local_path="/model", hf_config=hf_config),
            rollout_config=_rollout_config(),
            qat_config=SimpleNamespace(enable=qat_mode is not None, mode=qat_mode),
        )

    assert isinstance(dispatch("bf16", None), CompressedTensorsWeightQuantizer)
    assert isinstance(dispatch(None, "mxfp4"), CompressedTensorsWeightQuantizer)
    with pytest.raises(ValueError, match="needs rollout.quantization.moe=MXFP4 with moe_activation=bf16"):
        dispatch("bf16", "mxfp4_w4a16")


@pytest.mark.parametrize("linear", [None, "MXFP8"])
@pytest.mark.parametrize("moe_activation", ["bf16", "mxfp4"])
def test_sglang_refuses_mxfp4_w4a16_and_w4a4(linear, moe_activation):
    from verl.workers.rollout.sglang.utils.quant_utils import prepare_sglang_quantization, uses_sglang_refit_loader

    config = build_compressed_tensors_config(
        linear=linear, moe="MXFP4", moe_activation=moe_activation, ignore=[], config_file=None
    )
    with pytest.raises(ValueError, match="supported only with the vLLM rollout"):
        prepare_sglang_quantization(config, [], {})
    w4a8 = build_compressed_tensors_config(linear=None, moe="MXFP4", ignore=[], config_file=None)
    assert uses_sglang_refit_loader(w4a8)


@_skip_without_qat_tilelang
def test_mxfp4_qat_weight_qdq_exactly_matches_export():
    from compressed_tensors.compressors import BaseCompressor
    from compressed_tensors.compressors.format import infer_module_format

    weight = torch.randn(64, 64, device=DEVICE_NAME, dtype=torch.bfloat16)
    fake_quantized = _Mxfp4FakeQuant.apply(weight)
    scheme = _scheme_for_preset("MXFP4", ["Linear"])
    compressed = _compress_weight(weight, scheme)
    compressor = BaseCompressor.get_value_from_registry(infer_module_format(torch.nn.Linear, scheme).value)
    exported_qdq = compressor.decompress(compressed, scheme)["weight"]

    torch.testing.assert_close(fake_quantized, exported_qdq.to(weight.dtype), rtol=0, atol=0)


@_skip_without_qat_tilelang
@pytest.mark.parametrize(
    ("preset", "block_shape", "scale_fmt"),
    [
        ("FP8_BLOCK", (128, 128), None),
        ("MXFP8", (1, 32), "e8m0"),
    ],
)
def test_fp8_qat_qdq_exactly_matches_export(preset, block_shape, scale_fmt):
    from compressed_tensors.compressors import BaseCompressor
    from compressed_tensors.compressors.format import infer_module_format

    weight = torch.randn(256, 256, device=DEVICE_NAME, dtype=torch.bfloat16)
    fake_quantized = _Fp8FakeQuant.apply(weight, *block_shape, scale_fmt)
    scheme = _scheme_for_preset(preset, ["Linear"])
    compressed = _compress_weight(weight, scheme)
    compressor = BaseCompressor.get_value_from_registry(infer_module_format(torch.nn.Linear, scheme).value)
    exported_qdq = compressor.decompress(compressed, scheme)["weight"]

    torch.testing.assert_close(fake_quantized, exported_qdq.to(weight.dtype), rtol=0, atol=0)


def test_nvfp4_rollout_is_moe_only_w4a4_per_token():
    config = build_compressed_tensors_config(
        linear=None,
        moe="NVFP4",
        moe_activation="nvfp4_per_token",
        ignore=[],
        config_file=None,
    )

    scheme = config["config_groups"]["group_moe"]
    assert config["format"] == "nvfp4-pack-quantized"
    assert scheme["weights"]["strategy"] == "tensor_group"
    assert scheme["weights"]["group_size"] == 16
    assert scheme["weights"]["scale_dtype"] == "torch.float8_e4m3fn"
    assert scheme["input_activations"]["strategy"] == "tensor_group"
    assert scheme["input_activations"]["dynamic"] is True
    assert qat_modes_for_config(config) == {"nvfp4"}

    with pytest.raises(ValueError, match="only for routed MoE experts"):
        build_compressed_tensors_config(
            linear="NVFP4",
            moe=None,
            ignore=[],
            config_file=None,
        )


def test_nvfp4_qat_uses_experts_only_export_compatible_backends():
    config = build_quantize_config("nvfp4")
    # ModelOpt's experts-only preset names the routed experts differently across versions.
    enabled = [entry for entry in config["quant_cfg"] if entry.get("enable", True) and entry.get("cfg")]
    assert enabled and all(
        "experts" in entry["quantizer_name"] or "moe" in entry["quantizer_name"] for entry in enabled
    )
    for entry in enabled:
        kind = "weight" if entry["quantizer_name"].endswith("weight_quantizer") else "input"
        assert entry["cfg"]["backend"] == f"verl_nvfp4_{kind}"
        assert entry["cfg"]["block_sizes"][-1] == 16
    assert config["algorithm"] is None
    assert not any(
        entry["quantizer_name"] == "*weight_quantizer" and entry.get("enable", True) for entry in config["quant_cfg"]
    )


@pytest.mark.skipif(
    DEVICE_NAME != "cuda" or not is_device_available(),
    reason="NVFP4 fake quantization runs a CUDA Triton kernel",
)
def test_nvfp4_qat_backends_quantize_like_the_rollout():
    from verl.workers.qat.kernel.nvfp4 import fake_quantize_nvfp4, fake_quantize_nvfp4_per_token, nvfp4_global_scale

    # TEGroupedLinear weights: one global scale per expert, as the export computes it.
    weight = torch.randn(3, 64, 32, device="cuda", dtype=torch.bfloat16)
    expected = torch.stack([fake_quantize_nvfp4(expert, nvfp4_global_scale(expert)) for expert in weight])
    assert torch.equal(_nvfp4_weight_backend(weight, None), expected)

    # Inputs: one global scale per token, with no state on the quantizer.
    quantizer = SimpleNamespace()
    inputs = torch.randn(2, 5, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out = _nvfp4_input_backend(inputs, quantizer)
    assert torch.equal(out, fake_quantize_nvfp4_per_token(inputs.detach().reshape(-1, 64)).reshape(2, 5, 64))
    assert vars(quantizer) == {}

    # Straight-through gradient.
    out.backward(torch.ones_like(out))
    assert torch.equal(inputs.grad, torch.ones_like(inputs))
