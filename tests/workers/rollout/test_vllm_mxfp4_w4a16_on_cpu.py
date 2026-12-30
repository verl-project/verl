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
"""Weight-only MXFP4 (W4A16) schema, Marlin backend defaults, and direct-reload adapter tests."""

import json
import struct
import sys
from enum import Enum
from types import ModuleType, SimpleNamespace

import pytest
import torch

from verl.workers.qat.compressed_tensors import (
    CompressedTensorsWeightQuantizer,
    Fp8ConfigWeightQuantizer,
    build_compressed_tensors_config,
    dispatch_rollout_weight_quantizer,
    is_mxfp4_w4a16_config,
    is_mxfp4_w4a16_scheme,
    is_nvfp4_per_token_config,
    is_nvfp4_per_token_scheme,
    qat_modes_for_config,
)
from verl.workers.qat.quant_config import _read_safetensors_header, has_non_w4a16_moe_groups
from verl.workers.rollout.sglang.utils.quant_utils import uses_sglang_refit_loader
from verl.workers.rollout.vllm.patch import quant_patch


def _raw_mxfp4_group(*, input_activations=None):
    group = {
        "targets": [r"re:.*\.experts\..*"],
        "weights": {
            "num_bits": 4,
            "type": "float",
            "symmetric": True,
            "strategy": "group",
            "group_size": 32,
            "dynamic": False,
            "scale_dtype": "torch.uint8",
        },
        "format": "mxfp4-pack-quantized",
    }
    if input_activations is not None:
        group["input_activations"] = input_activations
    return group


def _raw_ct_config(*, moe_group=None, linear_group=None):
    groups = {}
    if moe_group is not None:
        groups["group_moe"] = moe_group
    if linear_group is not None:
        groups["group_linear"] = linear_group
    return {
        "quant_method": "compressed-tensors",
        "format": "mxfp4-pack-quantized" if len(groups) == 1 else "mixed-precision",
        "config_groups": groups,
    }


def test_raw_w4a16_recognizer_distinguishes_w4a16_from_w4a8_and_nvfp4():
    w4a16_group = _raw_mxfp4_group()
    w4a8_group = _raw_mxfp4_group(
        input_activations={
            "num_bits": 8,
            "type": "float",
            "symmetric": True,
            "strategy": "group",
            "group_size": 32,
            "dynamic": True,
            "scale_dtype": "torch.uint8",
        }
    )
    nvfp4_group = {
        "targets": [r"re:.*\.experts\..*"],
        "weights": {
            "num_bits": 4,
            "type": "float",
            "symmetric": True,
            "strategy": "tensor_group",
            "group_size": 16,
            "dynamic": False,
            "scale_dtype": "torch.float8_e4m3fn",
        },
    }

    assert is_mxfp4_w4a16_scheme(w4a16_group["weights"], w4a16_group.get("input_activations"))
    assert not is_mxfp4_w4a16_scheme(w4a8_group["weights"], w4a8_group.get("input_activations"))
    assert not is_mxfp4_w4a16_scheme(nvfp4_group["weights"], None)
    assert is_mxfp4_w4a16_config(_raw_ct_config(moe_group=w4a16_group))
    assert not is_mxfp4_w4a16_config(_raw_ct_config(moe_group=w4a8_group))
    assert not is_mxfp4_w4a16_config({"quant_method": "fp8"})

    # Compressed-tensors QuantizationArgs schema defaults: omitted symmetric (True), omitted dynamic (False),
    # omitted strategy inferred as "group" when group_size > 0, and bare "uint8" scale_dtype.
    minimal_mxfp4_weights = {
        "num_bits": 4,
        "type": "float",
        "group_size": 32,
        "scale_dtype": "uint8",
    }
    assert is_mxfp4_w4a16_scheme(minimal_mxfp4_weights, None)
    assert is_mxfp4_w4a16_config(
        _raw_ct_config(moe_group={"targets": [r"re:.*\.experts\..*"], "weights": minimal_mxfp4_weights})
    )
    assert not is_mxfp4_w4a16_scheme({**minimal_mxfp4_weights, "symmetric": False}, None)
    assert not is_mxfp4_w4a16_scheme({**minimal_mxfp4_weights, "dynamic": True}, None)
    assert not is_mxfp4_w4a16_scheme({**minimal_mxfp4_weights, "group_size": -1}, None)
    assert not is_mxfp4_w4a16_scheme({"num_bits": 4, "type": "float", "group_size": 32}, None)

    minimal_nvfp4_weights = {
        "num_bits": 4,
        "type": "float",
        "strategy": "tensor_group",
        "group_size": 16,
    }
    minimal_nvfp4_inputs = {**minimal_nvfp4_weights, "dynamic": True}
    assert is_nvfp4_per_token_scheme(minimal_nvfp4_weights, minimal_nvfp4_inputs)
    assert is_nvfp4_per_token_config(
        _raw_ct_config(
            moe_group={
                "targets": [r"re:.*\.experts\..*"],
                "weights": minimal_nvfp4_weights,
                "input_activations": minimal_nvfp4_inputs,
            }
        )
    )
    assert not is_nvfp4_per_token_scheme({**minimal_nvfp4_weights, "symmetric": False}, minimal_nvfp4_inputs)
    # Omitted strategy with group_size=16 infers "group", NOT "tensor_group".
    assert not is_nvfp4_per_token_scheme({"num_bits": 4, "type": "float", "group_size": 16}, minimal_nvfp4_inputs)


def test_marlin_backend_defaults_are_separate_from_w4a8_and_rocm(monkeypatch):
    w4a16 = _raw_ct_config(moe_group=_raw_mxfp4_group())
    w4a8 = _raw_ct_config(moe_group=_raw_mxfp4_group(input_activations={"num_bits": 8, "dynamic": True}))
    fp8_linear_group = {
        "targets": ["Linear"],
        "weights": {"strategy": "block", "scale_dtype": "torch.float32"},
        "input_activations": {"strategy": "group", "group_size": 128, "dynamic": True},
    }
    mixed = _raw_ct_config(moe_group=_raw_mxfp4_group(), linear_group=fp8_linear_group)

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(quant_patch, "_is_hopper", lambda: False)
    monkeypatch.setattr(quant_patch, "_should_auto_disable_deep_gemm", lambda hf_config: False)

    options = {}
    quant_patch.set_default_vllm_quantization_backends(w4a16, options)
    assert options == {"moe_backend": "marlin", "linear_backend": "deep_gemm"}

    options = {"moe_backend": "auto", "linear_backend": "auto"}
    quant_patch.set_default_vllm_quantization_backends(w4a16, options)
    assert options == {"moe_backend": "marlin", "linear_backend": "auto"}

    # Even on model types where DeepGEMM is auto-disabled, W4A16 still pins Marlin MoE (avoiding CUTLASS W4A4).
    monkeypatch.setattr(quant_patch, "_should_auto_disable_deep_gemm", lambda hf_config: True)
    options = {}
    quant_patch.set_default_vllm_quantization_backends(w4a16, options, hf_config=SimpleNamespace(model_type="qwen3_5"))
    assert options == {"moe_backend": "marlin"}

    monkeypatch.setattr(quant_patch, "_should_auto_disable_deep_gemm", lambda hf_config: False)
    monkeypatch.setattr(quant_patch, "_is_hopper", lambda: True)
    monkeypatch.delenv("VLLM_USE_DEEP_GEMM_E8M0", raising=False)
    options = {}
    quant_patch.set_default_vllm_quantization_backends(mixed, options)
    assert options == {"moe_backend": "marlin", "linear_backend": "deep_gemm"}
    assert quant_patch.os.environ.get("VLLM_USE_DEEP_GEMM_E8M0") == "0"

    # Minimal W4A16 dict relying on QuantizationArgs defaults also pins Marlin instead of DeepGEMM.
    minimal_w4a16 = _raw_ct_config(
        moe_group={
            "targets": [r"re:.*\.experts\..*"],
            "weights": {"num_bits": 4, "type": "float", "group_size": 32, "scale_dtype": "uint8"},
        }
    )
    options = {}
    quant_patch.set_default_vllm_quantization_backends(minimal_w4a16, options)
    assert options == {"moe_backend": "marlin", "linear_backend": "deep_gemm"}

    # Layer-split W4A16 + FP8_BLOCK experts must NOT force engine-wide moe_backend="marlin" (which turns
    # FP8 W8A8 MoE layers into W8A16 Marlin) nor "deep_gemm" (which breaks W4A16 Marlin).
    layer_split_moe = {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "config_groups": {
            "layer1_w4a16": {**_raw_mxfp4_group(), "targets": [r"re:^model\.layers\.1\.mlp\.experts\..*"]},
            "layer2_fp8": {
                **fp8_linear_group,
                "targets": [r"re:^model\.layers\.2\.mlp\.experts\..*"],
            },
        },
    }
    partial_w4a16_plus_linear_fp8 = {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "config_groups": {
            "layer1_w4a16": {**_raw_mxfp4_group(), "targets": [r"re:^model\.layers\.1\.mlp\.experts\..*"]},
            "rest_fp8": fp8_linear_group,
        },
    }
    assert not has_non_w4a16_moe_groups(w4a16)
    assert not has_non_w4a16_moe_groups(mixed)
    assert has_non_w4a16_moe_groups(layer_split_moe)
    assert has_non_w4a16_moe_groups(partial_w4a16_plus_linear_fp8)

    for heterogenous_moe_cfg in (layer_split_moe, partial_w4a16_plus_linear_fp8):
        monkeypatch.delenv("VLLM_USE_DEEP_GEMM_E8M0", raising=False)
        options = {}
        quant_patch.set_default_vllm_quantization_backends(heterogenous_moe_cfg, options)
        assert options == {"linear_backend": "deep_gemm"}
        assert quant_patch.os.environ.get("VLLM_USE_DEEP_GEMM_E8M0") == "0"
        with pytest.raises(ValueError, match="requires moe_backend='auto'"):
            quant_patch.set_default_vllm_quantization_backends(heterogenous_moe_cfg, {"moe_backend": "marlin"})
        with pytest.raises(ValueError, match="requires moe_backend='auto'"):
            quant_patch.set_default_vllm_quantization_backends(heterogenous_moe_cfg, {"moe_backend": "deep_gemm"})

    options = {}
    quant_patch.set_default_vllm_quantization_backends(w4a8, options)
    assert options == {"linear_backend": "deep_gemm", "moe_backend": "deep_gemm"}

    with pytest.raises(ValueError, match="requires moe_backend='marlin'"):
        quant_patch.set_default_vllm_quantization_backends(w4a16, {"moe_backend": "deep_gemm"})

    # On non-CUDA vLLM platforms (e.g. Intel XPU, ROCm, CPU), NVIDIA-only Marlin / DeepGEMM defaults are untouched.
    fake_platforms = ModuleType("vllm.platforms")
    fake_platforms.current_platform = SimpleNamespace(is_unspecified=lambda: False, is_cuda=lambda: False)
    monkeypatch.setitem(sys.modules, "vllm.platforms", fake_platforms)
    assert not quant_patch._is_cuda_platform()
    options = {}
    quant_patch.set_default_vllm_quantization_backends(w4a16, options)
    assert options == {}

    fake_platforms.current_platform = SimpleNamespace(is_unspecified=lambda: False, is_cuda=lambda: True)
    assert quant_patch._is_cuda_platform()

    # On ROCm, NVIDIA-only Marlin / DeepGEMM defaults are untouched even if current_platform is CUDA/unspecified.
    monkeypatch.setattr(torch.version, "hip", "6.3")
    assert not quant_patch._is_cuda_platform()
    options = {}
    quant_patch.set_default_vllm_quantization_backends(w4a16, options)
    assert options == {}


@pytest.fixture
def marlin_adapter(monkeypatch):
    """Exercise CompressedTensorsW4A16Mxfp4MoEMethod with a CPU canonical-method test double."""
    monkeypatch.setattr(torch.version, "hip", None)

    class Backend(Enum):
        MARLIN = "marlin"
        BATCHED_MARLIN = "batched_marlin"
        DEEPGEMM_MXFP4 = "deep_gemm"

    state = SimpleNamespace(backend=Backend.MARLIN, selections=[], fallback=object())

    class Base:
        def __init__(self, moe):
            self.moe = moe

    def move_parameter(layer, src_name, dst_name):
        param = getattr(layer, src_name)
        existing = layer._parameters.get(dst_name)
        if existing is not None and existing is not param:
            raise ValueError(f"{dst_name!r} is already registered as another parameter")
        layer.register_parameter(dst_name, param)
        param.runtime_name = dst_name

    def replace_parameter(layer, name, value):
        old = getattr(layer, name)
        old.data = value

    class Native(Base):
        def maybe_roundup_sizes(self, hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config):
            return ((hidden_size + 255) // 256) * 256, ((intermediate_size_per_partition + 127) // 128) * 128

        def create_weights(
            self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **attrs
        ):
            self.num_experts = num_experts
            self.hidden_size = hidden_size
            self.intermediate_size = intermediate_size_per_partition
            shapes = {
                "w13_weight": ((num_experts, 2 * intermediate_size_per_partition, hidden_size // 2), torch.uint8),
                "w2_weight": ((num_experts, hidden_size, intermediate_size_per_partition // 2), torch.uint8),
                "w13_weight_scale": (
                    (num_experts, 2 * intermediate_size_per_partition, hidden_size // 32),
                    torch.uint8,
                ),
                "w2_weight_scale": (
                    (num_experts, hidden_size, intermediate_size_per_partition // 32),
                    torch.uint8,
                ),
            }
            for name, (shape, dtype) in shapes.items():
                param = torch.nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)
                param.weight_loader = attrs["weight_loader"]
                if name.endswith("_scale"):
                    param.quant_method = "block"
                layer.register_parameter(name, param)

        def process_weights_after_loading(self, layer):
            for name in ("w13_weight", "w2_weight"):
                param = getattr(layer, name)
                repacked = param.data.view(torch.int32).clone()
                param.data.view(torch.int32).copy_(repacked)
                replace_parameter(layer, name, param.data.view(torch.int32))

    canonical = ModuleType("mxfp4")
    canonical.Mxfp4MoEMethod = Native
    ct = ModuleType("ct_moe")

    class Compressed:
        get_moe_method = staticmethod(lambda *args: state.fallback)

    ct.CompressedTensorsMoEMethod = Compressed
    ct.compressed_tensors_moe_w4a4_mxfp4 = SimpleNamespace(CompressedTensorsW4A4Mxfp4MoEMethod=Native)

    def select(moe, activation_key=None):
        state.selections.append((moe.moe_backend, activation_key))
        return state.backend, object

    modules = {
        "vllm.model_executor.layers.fused_moe": SimpleNamespace(FusedMoEMethodBase=Base),
        "vllm.model_executor.layers.fused_moe.oracle.mxfp4": SimpleNamespace(
            Mxfp4MoeBackend=Backend, select_mxfp4_moe_backend=select
        ),
        "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe": ct,
        "vllm.model_executor.layers.quantization.mxfp4": canonical,
        "vllm.model_executor.layers.quantization.utils.quant_utils": SimpleNamespace(
            kFp8Dynamic128Sym="fp8_dynamic128"
        ),
        "vllm.model_executor.utils": SimpleNamespace(move_parameter=move_parameter),
    }
    for name, value in modules.items():
        monkeypatch.setitem(sys.modules, name, value)

    quant_patch.install_mxfp4_mxfp8_compressed_tensors_patch()
    group = _raw_mxfp4_group()
    quant = SimpleNamespace(
        _add_fused_moe_to_target_scheme_map=lambda: None,
        get_scheme_dict=lambda *args: group,
        _is_mxfp4=lambda w: w is group["weights"],
        _is_mxfp8=lambda a: a is not None and a.get("num_bits") == 8,
    )
    layer = torch.nn.Module()
    layer.moe_config = SimpleNamespace(moe_backend="auto", max_capture_size=16)
    state.build = lambda: Compressed.get_moe_method(quant, layer, "model.layers.0.mlp.experts")
    state.quant = quant
    state.layer = layer
    state.group = group
    state.native_type = Native
    return state


def test_marlin_adapter_pins_marlin_without_mutating_shared_config(marlin_adapter, monkeypatch):
    state = marlin_adapter
    method = state.build()
    assert isinstance(method, state.native_type)
    assert method.activation_key is None
    assert state.selections == [("marlin", None)]
    assert state.layer.moe_config.moe_backend == "auto"
    assert method.moe.moe_backend == "marlin"

    # Non- gate_proj/up_proj/down_proj checkpoint projection names (e.g. Mixtral w1/w3/w2) are respected,
    # and None projection names (e.g. non-gated MoE ckpt_up_proj_name=None) are filtered out.
    seen_names = []
    orig_get_scheme_dict = state.quant.get_scheme_dict

    def _track_scheme(layer_arg, name):
        seen_names.append(name)
        return orig_get_scheme_dict(layer_arg, name)

    state.quant.get_scheme_dict = _track_scheme
    state.layer.ckpt_gate_proj_name = "w1"
    state.layer.ckpt_up_proj_name = "w3"
    state.layer.ckpt_down_proj_name = "w2"
    assert isinstance(state.build(), state.native_type)
    assert seen_names == [
        "model.layers.0.mlp.experts.0.w1",
        "model.layers.0.mlp.experts.0.w3",
        "model.layers.0.mlp.experts.0.w2",
    ]

    seen_names.clear()
    state.layer.ckpt_up_proj_name = None
    # Non-gated single-projection MoE (no up_proj) must fall back to vLLM's native dispatch rather than
    # entering prepare_moe_mxfp4_layer_for_marlin (which assumes fused gate+up w13.shape[1] // 2).
    assert state.build() is state.fallback
    assert seen_names == [
        "model.layers.0.mlp.experts.0.w1",
        "model.layers.0.mlp.experts.0.w2",
    ]
    state.layer.ckpt_up_proj_name = "w3"
    state.layer.moe_config.is_act_and_mul = False
    assert state.build() is state.fallback
    state.layer.moe_config.is_act_and_mul = True
    assert isinstance(state.build(), state.native_type)
    state.quant.get_scheme_dict = orig_get_scheme_dict

    # W4A8 still routes to dynamic FP8 activations.
    state.group["input_activations"] = {"num_bits": 8}
    assert state.build().activation_key == "fp8_dynamic128"
    state.group.pop("input_activations")

    # Intel XPU / non-CUDA vLLM platforms fall through to vLLM's native compressed-tensors dispatch.
    fake_platforms = ModuleType("vllm.platforms")
    fake_platforms.current_platform = SimpleNamespace(is_unspecified=lambda: False, is_cuda=lambda: False)
    monkeypatch.setitem(sys.modules, "vllm.platforms", fake_platforms)
    assert state.build() is state.fallback

    fake_platforms.current_platform = SimpleNamespace(is_unspecified=lambda: False, is_cuda=lambda: True)
    assert isinstance(state.build(), state.native_type)

    # ROCm falls through to vLLM's native AITER / Triton compressed-tensors dispatch.
    monkeypatch.setattr(torch.version, "hip", "6.3")
    assert state.build() is state.fallback


def test_marlin_adapter_propagates_padded_roundup_dimensions_to_copied_moe_config(marlin_adapter):
    state = marlin_adapter
    state.layer.moe_config = SimpleNamespace(
        moe_backend="auto",
        max_capture_size=16,
        hidden_dim=384,
        intermediate_size_per_partition=192,
        in_dtype=torch.bfloat16,
        moe_parallel_config=SimpleNamespace(),
    )

    # 1. RoutedExperts flow: build quant_method (copies moe_config), call maybe_roundup_sizes, update layer.moe_config.
    method = state.build()
    assert method.moe is not state.layer.moe_config
    assert (method.moe.hidden_dim, method.moe.intermediate_size_per_partition) == (384, 192)

    hidden_size, inter_size = method.maybe_roundup_sizes(
        state.layer.moe_config.hidden_dim,
        state.layer.moe_config.intermediate_size_per_partition,
        state.layer.moe_config.in_dtype,
        state.layer.moe_config.moe_parallel_config,
    )
    assert (hidden_size, inter_size) == (512, 256)
    state.layer.moe_config.hidden_dim = hidden_size
    state.layer.moe_config.intermediate_size_per_partition = inter_size
    assert method.moe.hidden_dim == 512 == state.layer.moe_config.hidden_dim
    assert method.moe.intermediate_size_per_partition == 256 == state.layer.moe_config.intermediate_size_per_partition

    # 2. Direct create_weights call also aligns copied self.moe dimensions with the padded sizes.
    state.layer.moe_config.hidden_dim = 384
    state.layer.moe_config.intermediate_size_per_partition = 192
    method_direct = state.build()
    state.layer.moe_config.hidden_dim = 512
    state.layer.moe_config.intermediate_size_per_partition = 256
    method_direct.create_weights(
        state.layer,
        num_experts=2,
        hidden_size=512,
        intermediate_size_per_partition=256,
        params_dtype=torch.bfloat16,
        weight_loader=lambda *args: None,
    )
    assert method_direct.moe.hidden_dim == 512 == state.layer.moe_config.hidden_dim
    assert (
        method_direct.moe.intermediate_size_per_partition
        == 256
        == state.layer.moe_config.intermediate_size_per_partition
    )

    # 3. Unpadded per-TP-shard sizes that split a 32-element MXFP4 scale block (e.g. 192 // 4 == 48)
    # must be rejected before Marlin storage round-up hides the misalignment.
    with pytest.raises(ValueError, match="divisible by 32"):
        method.maybe_roundup_sizes(384, 48, torch.bfloat16, SimpleNamespace())
    with pytest.raises(ValueError, match="divisible by 32"):
        method.maybe_roundup_sizes(48, 192, torch.bfloat16, SimpleNamespace())
    with pytest.raises(ValueError, match="divisible by 32"):
        method_direct.create_weights(
            state.layer,
            num_experts=2,
            hidden_size=512,
            intermediate_size_per_partition=256,
            unpadded_hidden_size=384,
            unpadded_intermediate_size_per_partition=48,
            params_dtype=torch.bfloat16,
            weight_loader=lambda *args: None,
        )


def test_w4a16_linear_target_keeps_routers_unquantized_in_vllm_patch(monkeypatch):
    """Patching CompressedTensorsConfig keeps GateLinear / router modules unquantized under W4A16 'Linear' fallback."""
    w4a16_scheme = {"weights": {"format": "mxfp4"}, "input_activations": None, "output_activations": None}
    fp8_scheme = {"weights": {"format": "fp8"}, "input_activations": {"num_bits": 8}, "output_activations": None}

    class FakeCTConfig:
        def __init__(self, linear_scheme):
            self.target_scheme_map = {"Linear": linear_scheme}

        def _is_mxfp4(self, weights):
            return isinstance(weights, dict) and weights.get("format") == "mxfp4"

        def get_scheme_dict(self, layer, layer_name=None):
            return self.target_scheme_map.get("Linear")

    class GateLinear(torch.nn.Module):
        pass

    class Linear(torch.nn.Module):
        pass

    fake_ct_mod = ModuleType("compressed_tensors_cfg")
    fake_ct_mod.CompressedTensorsConfig = FakeCTConfig
    fake_ct_moe = ModuleType("ct_moe_noop")
    fake_ct_moe.CompressedTensorsMoEMethod = SimpleNamespace(_verl_mxfp4_mxfp8_patch=True)
    fake_ct_moe.compressed_tensors_moe_w4a4_mxfp4 = SimpleNamespace(CompressedTensorsW4A4Mxfp4MoEMethod=object)

    modules = {
        "vllm.model_executor.layers.fused_moe": SimpleNamespace(FusedMoEMethodBase=object),
        "vllm.model_executor.layers.fused_moe.oracle.mxfp4": SimpleNamespace(
            Mxfp4MoeBackend=object, select_mxfp4_moe_backend=lambda *a, **k: None
        ),
        "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors": fake_ct_mod,
        "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe": fake_ct_moe,
        "vllm.model_executor.layers.quantization.mxfp4": SimpleNamespace(Mxfp4MoEMethod=object),
        "vllm.model_executor.layers.quantization.utils.quant_utils": SimpleNamespace(kFp8Dynamic128Sym="fp8"),
        "vllm.model_executor.utils": SimpleNamespace(move_parameter=lambda *a: None),
    }
    for name, value in modules.items():
        monkeypatch.setitem(sys.modules, name, value)

    quant_patch.install_mxfp4_mxfp8_compressed_tensors_patch()

    cfg_w4a16 = FakeCTConfig(w4a16_scheme)
    assert cfg_w4a16.get_scheme_dict(GateLinear(), "model.layers.1.mlp.gate") is None
    assert cfg_w4a16.get_scheme_dict(Linear(), "model.layers.1.mlp.gate") is None
    assert cfg_w4a16.get_scheme_dict(Linear(), "model.layers.1.block_sparse_moe.gate") is None
    assert cfg_w4a16.get_scheme_dict(Linear(), "model.layers.1.mlp.shared_expert_gate") is None
    assert cfg_w4a16.get_scheme_dict(Linear(), "model.layers.1.mlp.experts.0.gate_proj") is w4a16_scheme

    # Non-W4A16 "Linear" groups (such as FP8_BLOCK) keep their normal CompressedTensorsConfig resolution.
    cfg_fp8 = FakeCTConfig(fp8_scheme)
    assert cfg_fp8.get_scheme_dict(GateLinear(), "model.layers.1.mlp.gate") is fp8_scheme


def test_read_safetensors_header_bounds_corrupt_lengths(tmp_path):
    valid_body = json.dumps({"w.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode("utf-8")
    valid_path = tmp_path / "valid.safetensors"
    valid_path.write_bytes(struct.pack("<Q", len(valid_body)) + valid_body + b"\x00" * 8)
    parsed = _read_safetensors_header(str(valid_path))
    assert parsed is not None and parsed["w.weight"]["shape"] == [2, 2]

    zero_len = tmp_path / "zero.safetensors"
    zero_len.write_bytes(struct.pack("<Q", 0) + b"{}")
    assert _read_safetensors_header(str(zero_len)) is None

    huge_len = tmp_path / "huge.safetensors"
    huge_len.write_bytes(struct.pack("<Q", (1 << 62)) + b"{}")
    assert _read_safetensors_header(str(huge_len)) is None

    truncated = tmp_path / "truncated.safetensors"
    truncated.write_bytes(struct.pack("<Q", 64) + b"{}")
    assert _read_safetensors_header(str(truncated)) is None

    bad_utf8 = tmp_path / "bad_utf8.safetensors"
    bad_utf8.write_bytes(struct.pack("<Q", 4) + b"\xff\xfe\xfd\xfc")
    assert _read_safetensors_header(str(bad_utf8)) is None

    non_dict = tmp_path / "list.safetensors"
    body = b"[1, 2, 3]"
    non_dict.write_bytes(struct.pack("<Q", len(body)) + body)
    assert _read_safetensors_header(str(non_dict)) is None


def test_marlin_adapter_rejects_wrong_backend_and_preserves_parameter_identity_across_reloads(marlin_adapter):
    state = marlin_adapter
    state.layer.moe_config.moe_backend = "deep_gemm"
    with pytest.raises(ValueError, match="requires moe_backend='marlin'"):
        state.build()

    state.layer.moe_config.moe_backend = "auto"
    state.backend = type(state.backend).DEEPGEMM_MXFP4
    with pytest.raises(ValueError, match="requires the Marlin"):
        state.build()

    state.backend = type(state.backend).MARLIN
    layer = state.layer
    layer.quant_method = state.build()
    layer.weight_loader = lambda *args: None
    layer.quant_method.create_weights(layer, 2, 32, 32, torch.bfloat16, weight_loader=layer.weight_loader)
    assert hasattr(layer, "w13_weight_packed") and not hasattr(layer, "w13_weight")
    ckpt_shapes = {name: tuple(param.shape) for name, param in layer._parameters.items()}
    ckpt_ptrs = {name: param.untyped_storage().data_ptr() for name, param in layer._parameters.items()}
    ckpt_objs = dict(layer._parameters)

    layer.quant_method.process_weights_after_loading(layer)
    assert layer.w13_weight is layer.w13_weight_packed
    assert layer.w2_weight is layer.w2_weight_packed

    for fill_byte in (0x11, 0x31):
        # Simulate vLLM direct reload: view storage back to checkpoint uint8 layout, write bytes, rerun PWAL.
        for ckpt_name, shape in ckpt_shapes.items():
            param = getattr(layer, ckpt_name)
            assert param is ckpt_objs[ckpt_name]
            param.data = param.data.view(torch.uint8).reshape(shape)
            param.data.fill_(fill_byte)
        layer.quant_method.process_weights_after_loading(layer)
        for ckpt_name, ptr in ckpt_ptrs.items():
            assert getattr(layer, ckpt_name).untyped_storage().data_ptr() == ptr
        expected_word = fill_byte * 0x01010101
        assert torch.all(layer.w13_weight == expected_word)
        assert torch.all(layer.w2_weight == expected_word)


def test_veomni_set_rollout_weight_quantizer_preserves_hf_export_dtype():
    import ast
    from pathlib import Path

    source_path = Path(__file__).resolve().parents[3] / "verl/workers/engine/veomni/transformer_impl.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    veomni_cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "VeOmniEngine")
    method_node = next(
        node
        for node in veomni_cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "set_rollout_weight_quantizer"
    )
    namespace = {}
    exec(compile(ast.Module(body=[method_node], type_ignores=[]), str(source_path), "exec"), namespace)
    set_rollout_weight_quantizer = namespace["set_rollout_weight_quantizer"]

    dummy = SimpleNamespace(
        _rollout_weight_quantizer=None,
        engine_config=SimpleNamespace(qat_implementation="none"),
        checkpoint_manager=SimpleNamespace(hf_export_dtype=torch.bfloat16),
    )
    set_rollout_weight_quantizer(dummy, None)
    assert dummy._rollout_weight_quantizer is None
    assert dummy.checkpoint_manager.hf_export_dtype == torch.bfloat16

    quantizer = object()
    dummy.engine_config.qat_implementation = "modelopt"
    set_rollout_weight_quantizer(dummy, quantizer)
    assert dummy._rollout_weight_quantizer is quantizer
    assert dummy.checkpoint_manager.hf_export_dtype == torch.bfloat16

    quantizer_no_qat = object()
    dummy.engine_config.qat_implementation = "none"
    set_rollout_weight_quantizer(dummy, quantizer_no_qat)
    assert dummy._rollout_weight_quantizer is quantizer_no_qat
    assert dummy.checkpoint_manager.hf_export_dtype == torch.bfloat16


def test_sglang_refit_loader_rejects_mxfp4_w4a16_with_value_error(monkeypatch):
    w4a16 = _raw_ct_config(moe_group=_raw_mxfp4_group())
    with pytest.raises(ValueError, match="only with the vLLM rollout"):
        uses_sglang_refit_loader(w4a16)

    # Also verify rejection works in --extra cpu environments without compressed_tensors installed.
    for key in [k for k in list(sys.modules) if k == "compressed_tensors" or k.startswith("compressed_tensors.")]:
        monkeypatch.setitem(sys.modules, key, None)
    monkeypatch.setitem(sys.modules, "compressed_tensors", None)
    with pytest.raises(ValueError, match="only with the vLLM rollout"):
        uses_sglang_refit_loader(w4a16)
    assert uses_sglang_refit_loader({"quant_method": "fp8"}) is False

    mixed_raw = {
        "quant_method": "compressed-tensors",
        "config_groups": {
            "w4a16": _raw_mxfp4_group(input_activations=None),
            "w4a8": _raw_mxfp4_group(
                input_activations={
                    "num_bits": 8,
                    "type": "float",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": 32,
                    "dynamic": "local",
                    "scale_dtype": "torch.uint8",
                }
            ),
        },
    }
    monkeypatch.setattr(quant_patch.torch.version, "hip", None)
    with pytest.raises(ValueError, match="Mixing weight-only MXFP4"):
        quant_patch.set_default_vllm_quantization_backends(mixed_raw, {})


def test_compressed_tensors_w4a16_schema_aliases_and_export(tmp_path):
    pytest.importorskip("compressed_tensors")
    from compressed_tensors.compressors.mxfp4 import MXFP4PackedCompressor
    from compressed_tensors.quantization import preset_name_to_scheme
    from compressed_tensors.quantization.utils import calculate_qparams

    by_activation = build_compressed_tensors_config(
        linear=None, moe="MXFP4", moe_activation="bf16", ignore=[], config_file=None
    )
    by_preset = build_compressed_tensors_config(linear=None, moe="MXFP4A16", ignore=[], config_file=None)
    by_both = build_compressed_tensors_config(
        linear=None, moe="MXFP4A16", moe_activation="bf16", ignore=[], config_file=None
    )
    assert by_activation == by_preset == by_both

    group = by_activation["config_groups"]["group_moe"]
    assert group["weights"]["num_bits"] == 4
    assert group["weights"]["group_size"] == 32
    assert group["weights"]["scale_dtype"] == "torch.uint8"
    assert group.get("input_activations") is None and group.get("output_activations") is None
    assert group["format"] == "mxfp4-pack-quantized"
    assert is_mxfp4_w4a16_config(by_activation)
    assert qat_modes_for_config(by_activation) == {None}
    with pytest.raises(ValueError, match="only with the vLLM rollout"):
        uses_sglang_refit_loader(by_preset)

    unknown_int4 = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": 128,
                    "dynamic": False,
                },
            }
        },
    }
    assert qat_modes_for_config(unknown_int4) == {None}
    assert not uses_sglang_refit_loader(unknown_int4)

    w4a8 = build_compressed_tensors_config(linear=None, moe="MXFP4", ignore=[], config_file=None)
    assert w4a8["config_groups"]["group_moe"]["weights"] == group["weights"]
    assert w4a8["config_groups"]["group_moe"]["input_activations"]["num_bits"] == 8
    assert not is_mxfp4_w4a16_config(w4a8)

    with pytest.raises(ValueError, match="only for routed MoE experts"):
        build_compressed_tensors_config(linear="MXFP4A16", moe=None, ignore=[], config_file=None)
    with pytest.raises(ValueError, match="Unsupported rollout.quantization.moe_activation"):
        build_compressed_tensors_config(
            linear=None, moe="MXFP4A16", moe_activation="nvfp4_per_token", ignore=[], config_file=None
        )
    with pytest.raises(ValueError, match="Unsupported rollout.quantization.moe_activation"):
        build_compressed_tensors_config(linear=None, moe="NVFP4", moe_activation="bf16", ignore=[], config_file=None)

    # config_file: accepts routed-expert targets or Kimi-K3-style configs that ignore all non-routed Linears,
    # and rejects configs that leave self_attn, shared_experts, dense mlp, or lm_head unignored.
    path = tmp_path / "quantization.json"
    path.write_text(json.dumps({"quantization_config": by_activation}))
    assert build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path)) == by_activation

    kimi_style = json.loads(json.dumps(by_activation))
    kimi_style["config_groups"]["group_moe"]["targets"] = ["Linear"]
    kimi_style["ignore"] = [
        r"re:.*self_attn.*",
        r"re:.*shared_experts.*",
        r"re:.*layers\.0\.mlp\..*",
        r"re:.*lm_head$",
    ]
    path.write_text(json.dumps(kimi_style))
    assert build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path)) == kimi_style

    qwen_style = json.loads(json.dumps(by_activation))
    qwen_style["config_groups"]["group_moe"]["targets"] = ["Linear"]
    qwen_style["ignore"] = [
        r"re:.*self_attn.*",
        r"re:.*shared_expert\..*",
        r"re:.*mlp\.(gate|up|down)_proj$",
        "lm_head",
    ]
    path.write_text(json.dumps(qwen_style))
    assert build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path)) == qwen_style

    # Leaving shared_experts + dense mlp unignored (even when self_attn is ignored) is rejected.
    missing_shared_and_dense = json.loads(json.dumps(kimi_style))
    missing_shared_and_dense["ignore"] = [r"re:.*self_attn.*", r"re:.*lm_head$"]
    path.write_text(json.dumps(missing_shared_and_dense))
    with pytest.raises(ValueError, match=r"shared_experts.*dense mlp"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path))

    # Ignoring layer 0's dense mlp without ignoring MoE-layer shared_experts is rejected.
    missing_shared = json.loads(json.dumps(kimi_style))
    missing_shared["ignore"] = [r"re:.*self_attn.*", r"re:.*layers\.0\.mlp\..*", r"re:.*lm_head$"]
    path.write_text(json.dumps(missing_shared))
    with pytest.raises(ValueError, match=r"unignored non-routed Linear modules: shared_experts$"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path))

    # Ignoring shared_experts without ignoring dense mlp is rejected.
    missing_dense_mlp = json.loads(json.dumps(kimi_style))
    missing_dense_mlp["ignore"] = [r"re:.*self_attn.*", r"re:.*shared_experts.*", r"re:.*lm_head$"]
    path.write_text(json.dumps(missing_dense_mlp))
    with pytest.raises(ValueError, match=r"unignored non-routed Linear modules: dense mlp$"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path))

    # A bogus "self_attn" substring that does not match attention projections is rejected.
    bogus_self_attn = json.loads(json.dumps(kimi_style))
    bogus_self_attn["ignore"] = [
        "bogus_self_attn_substring",
        r"re:.*shared_experts.*",
        r"re:.*layers\.0\.mlp\..*",
        r"re:.*lm_head$",
    ]
    path.write_text(json.dumps(bogus_self_attn))
    with pytest.raises(ValueError, match=r"unignored non-routed Linear modules: self_attn$"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path))

    # An overly broad ignore that also excludes routed experts is rejected.
    overbroad_ignore = json.loads(json.dumps(kimi_style))
    overbroad_ignore["ignore"] = [r"re:.*"]
    path.write_text(json.dumps(overbroad_ignore))
    with pytest.raises(ValueError, match="routed expert probes are ignored"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path))

    bad_dense = json.loads(json.dumps(by_activation))
    bad_dense["config_groups"]["group_moe"]["targets"] = ["Linear"]
    path.write_text(json.dumps(bad_dense))
    with pytest.raises(ValueError, match="targets must select routed MoE"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path))

    # Explicit non-routed dense target alongside routed experts is rejected (even if not in down_proj probes).
    explicit_dense_up = json.loads(json.dumps(by_activation))
    explicit_dense_up["config_groups"]["group_moe"]["targets"] = [
        r"re:.*\.experts\..*",
        "model.layers.0.mlp.up_proj",
    ]
    path.write_text(json.dumps(explicit_dense_up))
    with pytest.raises(ValueError, match="explicit non-routed target"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path))

    regex_dense_up = json.loads(json.dumps(by_activation))
    regex_dense_up["config_groups"]["group_moe"]["targets"] = [r"re:.*\.experts\..*", r"re:.*mlp\.up_proj$"]
    path.write_text(json.dumps(regex_dense_up))
    with pytest.raises(ValueError, match="selects non-routed module"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path))

    # Exact layer-0 shared_experts ignore must not exempt later MoE layers' shared_experts.
    exact_layer0_shared_only = json.loads(json.dumps(kimi_style))
    exact_layer0_shared_only["ignore"] = [
        r"re:.*self_attn.*",
        "model.layers.0.mlp.shared_experts.down_proj",
        r"re:.*layers\.0\.mlp\..*",
        r"re:.*lm_head$",
    ]
    path.write_text(json.dumps(exact_layer0_shared_only))
    with pytest.raises(ValueError, match=r"unignored non-routed Linear modules: shared_experts$"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path))

    # Ignoring a single attention projection (q_proj) must not clear the self_attn category (k/v/o_proj remain).
    partial_attn_ignore = json.loads(json.dumps(kimi_style))
    partial_attn_ignore["ignore"] = [
        "model.layers.0.self_attn.q_proj",
        r"re:.*shared_experts.*",
        r"re:.*layers\.0\.mlp\..*",
        r"re:.*lm_head$",
    ]
    path.write_text(json.dumps(partial_attn_ignore))
    with pytest.raises(ValueError, match=r"unignored non-routed Linear modules: self_attn$"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path))

    # Expert-targeted W4A16 group whose routed targets are wiped out by ignore=["re:.*"] is rejected.
    expert_target_wiped = json.loads(json.dumps(by_activation))
    expert_target_wiped["ignore"] = [r"re:.*"]
    path.write_text(json.dumps(expert_target_wiped))
    with pytest.raises(ValueError, match="routed expert probes are ignored"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path))

    # Expert-level ignore splitting one expert within a fused MoE layer is rejected.
    split_expert_ignore = json.loads(json.dumps(by_activation))
    split_expert_ignore["ignore"] = ["model.layers.1.mlp.experts.1.down_proj"]
    path.write_text(json.dumps(split_expert_ignore))
    with pytest.raises(ValueError, match="must select every routed expert and projection uniformly"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path))

    # Layer-specific routed expert regexes outside {1, 64} (with either [.] or \.) are accepted consistently.
    for dot_pat in (
        r"re:^model[.]layers[.]2[.]mlp[.]experts[.][0-9]+[.](gate|up|down)_proj$",
        r"re:^model\.layers\.2\.mlp\.experts\.[0-9]+\.(gate|up|down)_proj$",
    ):
        layer2_only = json.loads(json.dumps(by_activation))
        layer2_only["config_groups"]["group_moe"]["targets"] = [dot_pat]
        path.write_text(json.dumps(layer2_only))
        assert build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path)) == layer2_only

    # Partial projection selection (gate_proj only) within a fused MoE layer is rejected.
    gate_only = json.loads(json.dumps(by_activation))
    gate_only["config_groups"]["group_moe"]["targets"] = [r"re:.*\.experts\.[0-9]+\.gate_proj$"]
    path.write_text(json.dumps(gate_only))
    with pytest.raises(ValueError, match="must select every routed expert and projection uniformly"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path))

    # Conflicting schemes assigned to the same target across config_groups are rejected.
    fp8_moe = build_compressed_tensors_config(linear=None, moe="FP8_BLOCK", ignore=[], config_file=None)
    conflicting_groups = json.loads(json.dumps(by_activation))
    conflicting_groups["config_groups"] = {
        "group_fp8": fp8_moe["config_groups"]["group_moe"],
        "group_w4a16": by_activation["config_groups"]["group_moe"],
    }
    path.write_text(json.dumps(conflicting_groups))
    with pytest.raises(ValueError, match="conflicting"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path))

    # Mixing W4A16 on layer 1 and W4A8 on layer 2 in one config_file is rejected.
    mixed_w4a16_w4a8 = json.loads(json.dumps(by_activation))
    g_w4a16 = json.loads(json.dumps(by_activation["config_groups"]["group_moe"]))
    g_w4a16["targets"] = [r"re:^model\.layers\.1\.mlp\.experts\..*"]
    g_w4a8 = json.loads(json.dumps(w4a8["config_groups"]["group_moe"]))
    g_w4a8["targets"] = [r"re:^model\.layers\.2\.mlp\.experts\..*"]
    mixed_w4a16_w4a8["config_groups"] = {"layer1_w4a16": g_w4a16, "layer2_w4a8": g_w4a8}
    path.write_text(json.dumps(mixed_w4a16_w4a8))
    with pytest.raises(ValueError, match="mixing weight-only MXFP4"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path))

    # Real local safetensors checkpoint validation catches an unignored layer-1 dense MLP
    # (for example first_k_dense_replace=2).
    from safetensors.torch import save_file

    ckpt_dir = tmp_path / "ds_like_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps({"n_routed_experts": 2}))
    save_file(
        {
            "model.embed_tokens.weight": torch.zeros((8, 16), dtype=torch.bfloat16),
            "model.layers.0.input_layernorm.weight": torch.ones((16,), dtype=torch.bfloat16),
            "model.layers.0.self_attn.q_proj.weight": torch.zeros((16, 16), dtype=torch.bfloat16),
            "model.layers.0.mlp.down_proj.weight": torch.zeros((16, 16), dtype=torch.bfloat16),
            "model.layers.1.mlp.down_proj.weight": torch.zeros((16, 16), dtype=torch.bfloat16),
            "model.layers.2.mlp.gate.weight": torch.zeros((2, 16), dtype=torch.bfloat16),
            "model.layers.2.mlp.shared_experts.down_proj.weight": torch.zeros((16, 16), dtype=torch.bfloat16),
            "model.layers.2.mlp.experts.0.gate_proj.weight": torch.zeros((16, 32), dtype=torch.bfloat16),
            "model.layers.2.mlp.experts.0.up_proj.weight": torch.zeros((16, 32), dtype=torch.bfloat16),
            "model.layers.2.mlp.experts.0.down_proj.weight": torch.zeros((32, 32), dtype=torch.bfloat16),
            "model.layers.2.mlp.experts.1.gate_proj.weight": torch.zeros((16, 32), dtype=torch.bfloat16),
            "model.layers.2.mlp.experts.1.up_proj.weight": torch.zeros((16, 32), dtype=torch.bfloat16),
            "model.layers.2.mlp.experts.1.down_proj.weight": torch.zeros((32, 32), dtype=torch.bfloat16),
            "lm_head.weight": torch.zeros((8, 16), dtype=torch.bfloat16),
        },
        str(ckpt_dir / "model.safetensors"),
    )
    path.write_text(json.dumps(kimi_style))
    with pytest.raises(ValueError, match=r"model\.layers\.1\.mlp\.down_proj"):
        build_compressed_tensors_config(
            linear=None, moe=None, ignore=[], config_file=str(path), model_path=str(ckpt_dir)
        )
    kimi_two_dense = json.loads(json.dumps(kimi_style))
    kimi_two_dense["ignore"] = [
        r"re:.*self_attn.*",
        r"re:.*shared_experts.*",
        r"re:.*layers\.[01]\.mlp\..*",
        r"re:.*lm_head$",
    ]
    path.write_text(json.dumps(kimi_two_dense))
    assert (
        build_compressed_tensors_config(
            linear=None, moe=None, ignore=[], config_file=str(path), model_path=str(ckpt_dir)
        )
        == kimi_two_dense
    )

    # Rollout dispatch: vLLM-only and rejects unverified QAT modes.
    def _dispatch(engine="vllm", qat_mode=None, moe="MXFP4", moe_activation="bf16"):
        return dispatch_rollout_weight_quantizer(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(text_config=None), local_path=None),
            rollout_config=SimpleNamespace(
                name=engine,
                quantization=SimpleNamespace(
                    linear=None, moe=moe, moe_activation=moe_activation, ignore=[], config_file=None
                ),
            ),
            qat_config=SimpleNamespace(enable=qat_mode is not None, mode=qat_mode),
        )

    assert isinstance(_dispatch(), CompressedTensorsWeightQuantizer)
    assert isinstance(_dispatch(moe="MXFP4A16", moe_activation=None), CompressedTensorsWeightQuantizer)
    with pytest.raises(ValueError, match="only with the vLLM rollout"):
        _dispatch(engine="sglang")
    for qat_mode in ("mxfp4", "mxfp4_mxfp8", "fp8"):
        with pytest.raises(ValueError, match="does not match rollout quantization"):
            _dispatch(qat_mode=qat_mode)

    # CPU export matches upstream MXFP4A16 compressor bitwise and leaves non-expert weights untouched.
    # Force eager so compressed_tensors' @torch.compile helper runs even on GPU-less CI runners.
    weight = torch.linspace(-7, 7, 128).reshape(2, 64)
    name = "model.layers.0.mlp.experts.0.gate_proj.weight"
    dense = torch.ones(2, 64)
    with torch.compiler.set_stance("force_eager"):
        actual = dict(CompressedTensorsWeightQuantizer(by_activation)([(name, weight), ("lm_head.weight", dense)]))
        scheme = preset_name_to_scheme("MXFP4A16", ["Linear"])
        groups = weight.reshape(2, 2, 32)
        scales, _ = calculate_qparams(groups.amin(-1), groups.amax(-1), scheme.weights)
        expected = MXFP4PackedCompressor.compress({"weight": weight, "weight_scale": scales}, scheme)
    for key in ("weight_packed", "weight_scale"):
        assert actual[name.removesuffix("weight") + key].dtype == torch.uint8
        torch.testing.assert_close(actual[name.removesuffix("weight") + key], expected[key], atol=0, rtol=0)
    assert actual["lm_head.weight"] is dense

    # Kimi-style Linear target leaves embed_tokens & mlp.gate untouched while rejecting unignored dense Linears.
    router = torch.ones(2, 64)
    embed = torch.ones(8, 64)
    with torch.compiler.set_stance("force_eager"):
        kimi_exported = dict(
            CompressedTensorsWeightQuantizer(kimi_style)(
                [
                    ("model.embed_tokens.weight", embed),
                    ("model.layers.1.mlp.gate.weight", router),
                    ("model.layers.1.mlp.experts.0.gate_proj.weight", weight),
                ]
            )
        )
    assert kimi_exported["model.embed_tokens.weight"] is embed
    assert kimi_exported["model.layers.1.mlp.gate.weight"] is router
    assert "model.layers.1.mlp.experts.0.gate_proj.weight_packed" in kimi_exported

    with pytest.raises(ValueError, match="non-expert weight"):
        list(CompressedTensorsWeightQuantizer(kimi_style)([("model.layers.1.mlp.down_proj.weight", dense)]))

    # Precomputed _scheme_presets avoids rebuilding Pydantic preset models inside the per-tensor export loop.
    import verl.workers.qat.compressed_tensors as ct_mod

    cached_quantizer = CompressedTensorsWeightQuantizer(by_activation)
    assert list(cached_quantizer._scheme_presets.values()) == [("MXFP4", "bf16")]
    orig_preset_of = ct_mod._preset_of
    ct_mod._preset_of = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("per-tensor export loop must use cached _scheme_presets")
    )
    try:
        with torch.compiler.set_stance("force_eager"):
            loop_out = dict(cached_quantizer([(name, weight), ("lm_head.weight", dense)]))
        assert name.removesuffix("weight") + "weight_packed" in loop_out
    finally:
        ct_mod._preset_of = orig_preset_of

    # 2-layer local MoE checkpoint with exact layer-0/1 ignores passes because real checkpoint inventory is checked
    # before synthetic layers.{0,1,2,3,64} probes.
    two_layer_ckpt = tmp_path / "two_layer_moe_ckpt"
    two_layer_ckpt.mkdir()
    (two_layer_ckpt / "config.json").write_text(json.dumps({"num_experts": 2}))
    two_layer_tensors = {
        "model.embed_tokens.weight": torch.zeros((8, 32), dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros((8, 32), dtype=torch.bfloat16),
    }
    for layer_idx in (0, 1):
        two_layer_tensors[f"model.layers.{layer_idx}.input_layernorm.weight"] = torch.ones((32,), dtype=torch.bfloat16)
        two_layer_tensors[f"model.layers.{layer_idx}.self_attn.q_proj.weight"] = torch.zeros(
            (32, 32), dtype=torch.bfloat16
        )
        two_layer_tensors[f"model.layers.{layer_idx}.mlp.gate.weight"] = torch.zeros((2, 32), dtype=torch.bfloat16)
        for eid in (0, 1):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                two_layer_tensors[f"model.layers.{layer_idx}.mlp.experts.{eid}.{proj}.weight"] = torch.zeros(
                    (32, 32), dtype=torch.bfloat16
                )
    save_file(two_layer_tensors, str(two_layer_ckpt / "model.safetensors"))

    exact_two_layer_cfg = json.loads(json.dumps(by_activation))
    exact_two_layer_cfg["config_groups"]["group_moe"]["targets"] = ["Linear"]
    exact_two_layer_cfg["ignore"] = [
        r"re:^model\.layers\.[01]\.self_attn\..*$",
        "lm_head",
    ]
    path.write_text(json.dumps(exact_two_layer_cfg))
    # Without a local checkpoint, synthetic probes reject layer-0/1-only ignores;
    # with the real 2-layer checkpoint, the local weight inventory is authoritative.
    with pytest.raises(ValueError, match="self_attn"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(path), model_path=None)
    assert (
        build_compressed_tensors_config(
            linear=None, moe=None, ignore=[], config_file=str(path), model_path=str(two_layer_ckpt)
        )
        == exact_two_layer_cfg
    )

    # Native pre-quantized W4A16 checkpoint storing *.weight_packed + *.weight_scale passes checkpoint validation
    # and trainer rollout quantizer dispatch.
    native_w4a16_dir = tmp_path / "native_w4a16_ckpt"
    native_w4a16_dir.mkdir()
    with torch.compiler.set_stance("force_eager"):
        packed_tensors = dict(CompressedTensorsWeightQuantizer(by_activation)(two_layer_tensors.items()))
    assert "model.layers.0.mlp.experts.0.gate_proj.weight_packed" in packed_tensors
    assert "model.layers.0.mlp.experts.0.gate_proj.weight" not in packed_tensors
    save_file(packed_tensors, str(native_w4a16_dir / "model.safetensors"))
    (native_w4a16_dir / "config.json").write_text(
        json.dumps({"num_experts": 2, "quantization_config": exact_two_layer_cfg})
    )
    assert (
        build_compressed_tensors_config(
            linear=None,
            moe=None,
            ignore=[],
            config_file=str(native_w4a16_dir / "config.json"),
            model_path=str(native_w4a16_dir),
        )
        == exact_two_layer_cfg
    )
    dispatched_native = dispatch_rollout_weight_quantizer(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="qwen3_moe", text_config=None, quantization_config=exact_two_layer_cfg
            ),
            local_path=str(native_w4a16_dir),
        ),
        rollout_config=SimpleNamespace(name="vllm", quantization=None),
    )
    assert isinstance(dispatched_native, CompressedTensorsWeightQuantizer)


def test_native_fp8_config_weight_quantizer_cpu_export():
    pytest.importorskip("compressed_tensors")
    quantizer = Fp8ConfigWeightQuantizer(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        }
    )
    assert quantizer.passthrough is False
    assert quantizer._has_mxfp4_w4a16 is False

    embedding = torch.randn(64, 128, dtype=torch.bfloat16)
    lm_head = torch.randn(64, 128, dtype=torch.bfloat16)
    router = torch.randn(8, 128, dtype=torch.bfloat16)
    q_proj = torch.linspace(-1.0, 1.0, 128 * 128, dtype=torch.bfloat16).reshape(128, 128)

    with torch.compiler.set_stance("force_eager"):
        result = dict(
            quantizer(
                [
                    ("model.embed_tokens.weight", embedding),
                    ("lm_head.weight", lm_head),
                    ("model.layers.0.mlp.gate.weight", router),
                    ("model.layers.0.self_attn.q_proj.weight", q_proj),
                ]
            )
        )

    assert result["model.embed_tokens.weight"] is embedding
    assert result["lm_head.weight"] is lm_head
    assert result["model.layers.0.mlp.gate.weight"] is router
    assert result["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float8_e4m3fn
    assert result["model.layers.0.self_attn.q_proj.weight_scale_inv"].shape == (1, 1)


def test_real_vllm_compressed_tensors_config_keeps_qwen3_moe_router_unquantized():
    pytest.importorskip("compressed_tensors")
    pytest.importorskip("vllm")
    from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig

    quant_patch.install_mxfp4_mxfp8_compressed_tensors_patch()

    qwen_style = build_compressed_tensors_config(linear=None, moe="MXFP4A16", ignore=[], config_file=None)
    qwen_style["config_groups"]["group_moe"]["targets"] = ["Linear"]
    qwen_style["ignore"] = [
        r"re:.*self_attn.*",
        r"re:.*shared_expert\..*",
        r"re:.*mlp\.(gate|up|down)_proj$",
        "lm_head",
    ]
    ct_cfg = CompressedTensorsConfig.from_config(json.loads(json.dumps(qwen_style)))

    class GateLinear(ReplicatedLinear):
        pass

    dummy_gate = object.__new__(GateLinear)
    assert ct_cfg.get_scheme_dict(dummy_gate, "model.layers.0.mlp.gate") is None
    assert isinstance(ct_cfg.get_quant_method(dummy_gate, "model.layers.0.mlp.gate"), UnquantizedLinearMethod)


def test_shared_experts_fp8_group_is_not_classified_as_routed_moe(monkeypatch):
    from verl.workers.qat.quant_config import has_non_w4a16_moe_groups

    fp8_weights = {"num_bits": 8, "type": "float", "strategy": "block", "block_structure": [128, 128]}
    cfg = _raw_ct_config(
        linear_group={
            "targets": [r"re:.*\.shared_experts\..*"],
            "weights": fp8_weights,
        },
        moe_group=_raw_mxfp4_group(),
    )
    assert has_non_w4a16_moe_groups(cfg) is False
    monkeypatch.setattr(quant_patch, "_is_cuda_platform", lambda: True)
    monkeypatch.setattr(quant_patch, "_is_hopper", lambda: False)
    monkeypatch.setattr(quant_patch, "_should_auto_disable_deep_gemm", lambda hf_config: False)
    kwargs = {"moe_backend": "marlin"}
    quant_patch.set_default_vllm_quantization_backends(cfg, kwargs)
    assert kwargs["moe_backend"] == "marlin"

    # Equivalent routed-expert regexes (e.g. [.] dot classes or container-scoped mlp.experts) take precedence
    # over a fallback "Linear" FP8 group, whereas single-expert W4A16 leaves remaining experts on "Linear".
    for equivalent_moe_regex in (r"re:.*[.]experts[.].*", r"re:.*\.mlp\.experts\..*"):
        equiv_cfg = _raw_ct_config(
            linear_group={"targets": ["Linear"], "weights": fp8_weights},
            moe_group={**_raw_mxfp4_group(), "targets": [equivalent_moe_regex]},
        )
        assert has_non_w4a16_moe_groups(equiv_cfg) is False
        options = {}
        quant_patch.set_default_vllm_quantization_backends(equiv_cfg, options)
        assert options == {"moe_backend": "marlin", "linear_backend": "deep_gemm"}

    single_expert_cfg = _raw_ct_config(
        linear_group={"targets": ["Linear"], "weights": fp8_weights},
        moe_group={**_raw_mxfp4_group(), "targets": [r"re:.*\.experts\.0\..*"]},
    )
    assert has_non_w4a16_moe_groups(single_expert_cfg) is True

    # Without vllm installed (CPU-only CI), _is_hopper() degrades gracefully instead of raising ModuleNotFoundError.
    monkeypatch.undo()
    monkeypatch.setattr(quant_patch, "_is_cuda_platform", lambda: True)
    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setitem(sys.modules, "vllm.platforms", None)
    monkeypatch.setitem(sys.modules, "vllm.utils.deep_gemm", None)
    assert quant_patch._is_hopper() is False
    options = {}
    quant_patch.set_default_vllm_quantization_backends(cfg, options)
    assert options == {"moe_backend": "marlin", "linear_backend": "deep_gemm"}
