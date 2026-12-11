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

"""Check direct FP32 NVFP4 export against independent discrete-code references."""

import pytest
import torch
import triton
import triton.language as tl

from verl.workers.qat.compressed_tensors import NVFP4PerTokenWeightQuantizer, build_compressed_tensors_config
from verl.workers.qat.kernel.nvfp4 import (
    fake_quantize_nvfp4,
    fake_quantize_nvfp4_per_token,
    nvfp4_global_scale,
    quantize_nvfp4,
)


def _groups(weight):
    return weight.reshape(weight.shape[0], weight.shape[1] // 16, 16)


def _e4m3_levels(device):
    # Decode the 127 nonnegative finite codes, including subnormals.
    codes = torch.arange(127, device=device)
    fraction = (codes % 8).float() / 8
    significand = torch.where(codes < 8, fraction, 1 + fraction)
    return torch.ldexp(significand, (codes // 8 - 7).clamp_min(-6))


def _midpoints(levels):
    return (levels[:-1] + levels[1:]) / 2


def _round_codes(values, levels):
    midpoints = _midpoints(levels)
    lower = torch.searchsorted(midpoints, values)
    tie = values == midpoints[lower.clamp_max(midpoints.numel() - 1)]
    return (lower + (tie & (lower % 2 == 1))).to(torch.uint8)


def _e2m1_levels(values):
    return values.new_tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _e2m1_codes(values):
    magnitude = _round_codes(values.abs(), _e2m1_levels(values))
    return magnitude | (torch.signbit(values).to(torch.uint8) << 3)


def _pack(codes):
    return (codes[..., ::2] | (codes[..., 1::2] << 4)).flatten(1)


def _mathematical_reference(weight, global_scale):
    groups = _groups(weight).double()
    e4m3 = _e4m3_levels(weight.device).double()
    raw_scale = groups.abs().amax(dim=-1) * global_scale.double() / 6
    scale_codes = _round_codes(raw_scale, e4m3)
    scales = e4m3[scale_codes.long()]
    normalized = groups * torch.where(scales > 0, global_scale.double() / scales, 0.0).unsqueeze(-1)
    return _e2m1_codes(normalized), scale_codes, normalized, raw_scale


@triton.jit
def _reciprocal_kernel(src, dst, size, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(src + idx, idx < size, other=1.0)
    reciprocal = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=f,f", [values], dtype=tl.float32, is_pure=True, pack=1
    )
    tl.store(dst + idx, reciprocal, idx < size)


def _gpu_reciprocal(values):
    result = torch.empty_like(values)
    _reciprocal_kernel[(triton.cdiv(values.numel(), 128),)](values, result, values.numel(), BLOCK=128)
    return result


def _execution_reference(weight, global_scale):
    # PyTorch computes each FP32 multiply separately. Only reciprocal/FTZ uses PTX.
    groups = _groups(weight)
    amax = groups.abs().amax(dim=-1)
    if weight.numel() == 0:
        return _pack(groups.to(torch.uint8)), amax.to(torch.uint8)
    e4m3 = _e4m3_levels(weight.device)
    reciprocal_6, reciprocal_global = _gpu_reciprocal(torch.cat((weight.new_tensor([6]), global_scale)))
    scale_codes = _round_codes((amax * reciprocal_6) * global_scale, e4m3)
    scales = e4m3[scale_codes.long()]
    multiplier = torch.where(scales > 0, _gpu_reciprocal(scales * reciprocal_global), 0.0)
    codes = _e2m1_codes(groups * multiplier.unsqueeze(-1))
    return _pack(codes), scale_codes


def _check_export(weight, global_scale):
    packed, scales = quantize_nvfp4(weight, global_scale, allow_fp32=True)
    expected_packed, expected_scales = _execution_reference(weight, global_scale)
    assert packed.shape == (weight.shape[0], weight.shape[1] // 2)
    assert scales.shape == (weight.shape[0], weight.shape[1] // 16)
    assert packed.dtype == torch.uint8 and scales.dtype == torch.float8_e4m3fn
    assert packed.device == scales.device == weight.device
    scale_bytes = scales.view(torch.uint8)
    assert torch.equal(packed, expected_packed)
    assert torch.equal(scale_bytes, expected_scales)
    return packed, scale_bytes


def _near_midpoint(values, levels):
    midpoints = _midpoints(levels)
    return torch.isclose(values.unsqueeze(-1), midpoints, rtol=8 * torch.finfo(torch.float32).eps, atol=0).any(-1)


def _check_mathematical_disagreements(weight, global_scale, packed, scale_codes):
    math_codes, math_scales, normalized, raw_scale = _mathematical_reference(weight, global_scale)
    actual_codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape_as(math_codes)
    different_codes = actual_codes != math_codes
    different_scales = scale_codes != math_scales
    near_scale_midpoint = _near_midpoint(raw_scale, _e4m3_levels(weight.device).double())
    near_value_midpoint = _near_midpoint(normalized.abs(), _e2m1_levels(normalized))
    assert not torch.any(different_scales & ~near_scale_midpoint)
    # A scale flip can also change codes well away from an E2M1 midpoint.
    assert not torch.any(different_codes & ~(near_value_midpoint | different_scales.unsqueeze(-1)))
    return different_codes.float().mean().item(), different_scales.float().mean().item()


def _normal(shape, seed):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32).cuda()


def test_fp32_requires_opt_in_and_is_export_only():
    weight = torch.ones(2, 16, device="cuda", dtype=torch.float32)
    global_scale = nvfp4_global_scale(weight)
    with pytest.raises(ValueError, match="2D BF16/FP16 CUDA tensor"):
        quantize_nvfp4(weight, global_scale)
    with pytest.raises(ValueError, match="2D BF16/FP16 CUDA tensor"):
        fake_quantize_nvfp4(weight, global_scale)
    with pytest.raises(ValueError, match="2D BF16/FP16 CUDA tensor"):
        fake_quantize_nvfp4_per_token(weight)
    for invalid in (weight[0], weight.unsqueeze(0), weight.cpu(), weight.double()):
        with pytest.raises(ValueError, match="2D .*CUDA tensor"):
            quantize_nvfp4(invalid, global_scale, allow_fp32=True)
    with pytest.raises(ValueError, match="multiple of 16 columns"):
        quantize_nvfp4(weight[:, 1:], global_scale, allow_fp32=True)


@pytest.mark.parametrize("shape", [(0, 64), (3, 0), (1, 16), (3, 48), (130, 272), (256, 512)])
def test_export_matches_gpu_execution_on_random_weights(shape, record_property):
    weight = _normal(shape, seed=sum(shape))
    if weight.numel() == 0:
        _check_export(weight, weight.new_ones(1))
        return
    global_scale = nvfp4_global_scale(weight)
    packed, scales = _check_export(weight, global_scale)
    code_rate, scale_rate = _check_mathematical_disagreements(weight, global_scale, packed, scales)
    record_property("e2m1_mismatch_rate", code_rate)
    record_property("e4m3_mismatch_rate", scale_rate)
    assert code_rate < 0.001 and scale_rate < 0.001, (code_rate, scale_rate)


def test_export_matches_gpu_execution_on_strided_input():
    weight = _normal((7, 96), seed=274)[:, 1::2]
    assert not weight.is_contiguous()
    _check_export(weight, nvfp4_global_scale(weight))


def test_signed_zeros_tiny_values_and_saturation():
    smallest_normal = torch.finfo(torch.float32).tiny
    largest = torch.finfo(torch.float32).max
    weight = torch.tensor(
        [
            [0.0, -0.0],
            [-0.0, -0.0],
            [smallest_normal / 2, -smallest_normal / 2],
            [1e-30, -1e-30],
            [6 * 2**-13, -6 * 2**-13],  # Nonzero E4M3 subnormal block scale.
            [largest, -largest],
        ],
        device="cuda",
        dtype=torch.float32,
    ).repeat(1, 8)
    global_scale = weight.new_tensor([16.0])  # The last unrounded E4M3 scale overflows FP32.
    packed, scale_codes = _check_export(weight, global_scale)
    expected = torch.tensor([0x80, 0x88, 0x80, 0x80, 0xF7, 0xF7], device="cuda", dtype=torch.uint8)
    assert torch.equal(packed, expected[:, None].expand_as(packed))
    assert scale_codes.flatten().tolist() == [0, 0, 0, 0, 1, 0x7E]
    _check_mathematical_disagreements(weight, global_scale, packed, scale_codes)


def test_export_reciprocal_flushes_subnormal_results(monkeypatch):
    monkeypatch.setenv("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH", "1")
    monkeypatch.setenv("TRTLLM_DISABLE_FP4_QUANT_FAST_MATH", "1")
    weight = torch.tensor([[1e-37, -1e-37] * 7 + [1.0, -1.0]], device="cuda", dtype=torch.float32)
    global_scale = weight.new_tensor([torch.finfo(torch.float32).max])
    packed, scales = _check_export(weight, global_scale)
    # rcp(global_scale) flushes to zero, so each nonzero weight saturates after scaling.
    assert torch.equal(packed, torch.full_like(packed, 0xF7))
    assert scales.item() == 0x7E
    math_codes, math_scales, _, _ = _mathematical_reference(weight, global_scale)
    assert _pack(math_codes)[0, 0].item() == 0x80
    assert torch.equal(scales, math_scales)


def test_rounding_midpoints():
    weight = torch.zeros((3, 32), device="cuda", dtype=torch.float32)
    values = weight.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0])
    weight[:, :16] = torch.cat((values, -values))  # The first block decodes with an exact multiplier of 1.
    e4m3_ties = weight.new_tensor([6.375, 7.125])  # /6 gives the ties 1.0625 and 1.1875.
    weight[0, 16] = e4m3_ties[0]
    weight[1, 16] = torch.nextafter(e4m3_ties[0], weight.new_tensor(torch.inf))
    weight[2, 16] = e4m3_ties[1]
    global_scale = weight.new_ones(1)
    packed, scales = _check_export(weight, global_scale)
    expected = torch.tensor([0x20, 0x42, 0x64, 0x76, 0xA8, 0xCA, 0xEC, 0xFE], device="cuda", dtype=torch.uint8)
    assert torch.equal(packed[:, :8], expected.expand(3, -1))
    _, math_scales, _, _ = _mathematical_reference(weight, global_scale)
    assert math_scales[:, 1].tolist() == [0x38, 0x39, 0x3A]
    _check_mathematical_disagreements(weight, global_scale, packed, scales)


def _sub_bf16_ulp_weights():
    weight = torch.zeros((1, 64), device="cuda", dtype=torch.float32)
    delta = weight.new_tensor([-1e-6, 1e-6])
    weight[0, :2] = 1.25 / 3.5 + delta  # E2M1 midpoint with block scale 1.
    weight[0, 2] = 1.75  # Fixes the E2M1 block scale across the update.
    weight[0, 16:48:16] = 1.0625 * 6 / 3.5 + delta  # E4M3 midpoint between 1 and 1.125.
    weight[0, 48] = 768.0  # Fixes the full-matrix global scale at 3.5.
    return weight


def test_fp32_keeps_sub_bf16_ulp_flips_in_e2m1_and_e4m3():
    weight = _sub_bf16_ulp_weights()
    narrowed = weight.bfloat16()
    for indices, ulp in (([0, 1], 2**-9), ([16, 32], 2**-7)):
        selected = narrowed[0, indices].float()
        assert selected[0].item() == selected[1].item()
        assert torch.all((weight[0, indices] - selected).abs() < 0.5 * ulp)
    global_scale = nvfp4_global_scale(weight)
    assert global_scale.item() == 3.5
    assert torch.equal(global_scale, nvfp4_global_scale(narrowed))
    packed, scales = _check_export(weight, global_scale)
    bf16_packed, bf16_scales = quantize_nvfp4(narrowed, global_scale)
    assert packed[0, 0].item() == 0x32
    assert bf16_packed[0, 0].item() == 0x33
    assert scales[0, 1:3].tolist() == [0x38, 0x39]
    assert bf16_scales.view(torch.uint8)[0, 1:3].tolist() == [0x38, 0x38]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_opt_in_preserves_lower_precision_export(dtype):
    weight = _normal((130, 272), seed=558).to(dtype)
    global_scale = nvfp4_global_scale(weight)
    packed, scales = quantize_nvfp4(weight, global_scale)
    opt_in_packed, opt_in_scales = quantize_nvfp4(weight, global_scale, allow_fp32=True)
    assert torch.equal(packed, opt_in_packed)
    assert torch.equal(scales.view(torch.uint8), opt_in_scales.view(torch.uint8))


def _expert_config(ignore):
    return build_compressed_tensors_config(
        linear=None, moe="NVFP4", moe_activation="nvfp4_per_token", ignore=ignore, config_file=None
    )


@pytest.mark.parametrize("packed_experts", [False, True], ids=["separate", "packed"])
def test_per_token_quantizer_exports_fp32_experts(packed_experts):
    gates = _sub_bf16_ulp_weights().unsqueeze(0).repeat(2, 1, 1)
    gates[:, :, 48] = 0
    ups = torch.zeros_like(gates)
    ups[:, :, 48] = ups.new_tensor([[768.0], [256.0]])
    downs = _normal((2, 3, 48), seed=192)
    prefix = "model.layers.2.mlp.experts"
    if packed_experts:
        stream = [(f"{prefix}.gate_up_proj", torch.cat((gates, ups), dim=1)), (f"{prefix}.down_proj", downs)]
    else:
        stream = [
            (f"{prefix}.{i}.{proj}.weight", weights[i])
            for proj, weights in (("up_proj", ups), ("down_proj", downs), ("gate_proj", gates))
            for i in range(2)
        ]
    quantizer = NVFP4PerTokenWeightQuantizer(_expert_config([]), bf16_expert_layers=[])
    exported = list(quantizer(iter(stream)))
    actual = dict(exported)
    expected = {}
    for i in range(2):
        joint_scale = (2688.0 / torch.cat((gates[i], ups[i])).abs().amax()).reshape(1)
        down_scale = (2688.0 / downs[i].abs().amax()).reshape(1)
        assert joint_scale.item() == (3.5, 10.5)[i]
        for proj, weight, global_scale in (
            ("gate_proj", gates[i], joint_scale),
            ("up_proj", ups[i], joint_scale),
            ("down_proj", downs[i], down_scale),
        ):
            module = f"{prefix}.{i}.{proj}"
            codes, scales = _execution_reference(weight, global_scale)
            expected[f"{module}.weight_packed"] = codes
            expected[f"{module}.weight_scale"] = scales.view(torch.float8_e4m3fn)
            expected[f"{module}.weight_global_scale"] = global_scale
            expected[f"{module}.input_global_scale"] = weight.new_ones(1)
    assert len(exported) == len(expected)
    assert actual.keys() == expected.keys()
    for name, want in expected.items():
        got = actual[name]
        assert got.dtype == want.dtype and got.device == want.device, name
        if want.dtype == torch.float8_e4m3fn:
            got, want = got.view(torch.uint8), want.view(torch.uint8)
        assert torch.equal(got, want), name

    with pytest.raises(ValueError, match=r"exports .* in NVFP4.*layers \[2\] in BF16"):
        list(NVFP4PerTokenWeightQuantizer(_expert_config([]), bf16_expert_layers=[2])(iter(stream)))
    ignored = _expert_config([r"re:.*layers\.2\.mlp\.experts\..*"])
    with pytest.raises(ValueError, match=r"exports .* in BF16.*layers \[\] in BF16"):
        list(NVFP4PerTokenWeightQuantizer(ignored, bf16_expert_layers=[])(iter(stream)))
    carved_out = dict(NVFP4PerTokenWeightQuantizer(ignored, bf16_expert_layers=[2])(iter(stream)))
    assert carved_out.keys() == dict(stream).keys()
    assert all(carved_out[name] is weight for name, weight in stream)
