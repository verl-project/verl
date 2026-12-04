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

import pytest
import torch
import torch.nn.functional as F

from verl.workers.qat.fp8 import fp8_quant

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="FP8 quantization needs an SM90 or later GPU",
)


def _reference(
    x: torch.Tensor,
    block_shape: tuple[int, int],
    *,
    round_scale: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    block_rows, block_cols = block_shape
    rows, cols = x.shape[-2:]
    pad_rows, pad_cols = -rows % block_rows, -cols % block_cols
    padded = F.pad(x.float(), (0, pad_cols, 0, pad_rows))
    blocks = padded.reshape(
        *x.shape[:-2],
        (rows + pad_rows) // block_rows,
        block_rows,
        (cols + pad_cols) // block_cols,
        block_cols,
    )
    amax = blocks.abs().amax(dim=(-3, -1))
    scales = amax.clamp_min(1e-4) / 448.0
    if round_scale:
        scales = torch.pow(2.0, torch.ceil(torch.log2(scales)))
    quantized = (
        (blocks / scales.unsqueeze(-1).unsqueeze(-3))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(*x.shape[:-2], rows + pad_rows, cols + pad_cols)[..., :rows, :cols]
        .contiguous()
    )
    return quantized, scales


@pytest.mark.parametrize("block_shape", [(128, 128), (32, 32), (1, 128), (1, 32)])
def test_fp8_quant_matches_reference(block_shape):
    generator = torch.Generator(device="cuda").manual_seed(1234)
    x = torch.randn((2, 256, 256), device="cuda", dtype=torch.bfloat16, generator=generator)

    quantized, scales = fp8_quant(x, block_shape)
    expected_quantized, expected_scales = _reference(x, block_shape, round_scale=False)

    assert quantized.shape == x.shape
    assert quantized.dtype == torch.float8_e4m3fn
    assert scales.shape == expected_scales.shape
    assert scales.dtype == torch.float32
    assert torch.equal(quantized.view(torch.uint8), expected_quantized.view(torch.uint8))
    assert torch.equal(scales, expected_scales)


def test_fp8_quant_e8m0_scale_and_fused_dequant_match_reference():
    generator = torch.Generator(device="cuda").manual_seed(5678)
    x = torch.randn((3, 65, 96), device="cuda", dtype=torch.bfloat16, generator=generator)
    block_shape = (1, 32)

    quantized, scales = fp8_quant(
        x,
        block_shape,
        scale_dtype=torch.float8_e8m0fnu,
        scale_fmt="e8m0",
    )
    dequantized = fp8_quant(x, block_shape, scale_fmt="e8m0", dequant=True)
    expected_quantized, expected_scales = _reference(x, block_shape, round_scale=True)
    expected_dequantized = (
        (expected_quantized.float().unflatten(-1, (-1, block_shape[1])) * expected_scales.unsqueeze(-1))
        .flatten(-2)
        .to(x.dtype)
    )

    assert scales.dtype == torch.float8_e8m0fnu
    assert torch.equal(scales.float(), expected_scales)
    assert torch.equal(quantized.view(torch.uint8), expected_quantized.view(torch.uint8))
    assert torch.equal(dequantized, expected_dequantized)


@pytest.mark.parametrize("scale_fmt", ["e8m0", "ue8m0"])
def test_fp8_quant_e8m0_uses_deepseek_rounding(scale_fmt):
    x = torch.tensor((400.0, 448.0, 500.0, 1000.0), device="cuda").unsqueeze(-1).expand(-1, 32).contiguous()

    _, scales = fp8_quant(
        x,
        (1, 32),
        scale_dtype=torch.float8_e8m0fnu,
        scale_fmt=scale_fmt,
    )

    assert torch.equal(scales.float(), torch.tensor(((1.0,), (1.0,), (2.0,), (4.0,)), device="cuda"))


def test_fp8_quant_ue8m0_matches_deepseek_scale_recipe():
    x = torch.stack(
        [
            torch.zeros(128),
            torch.full((128,), 1e-8),
            torch.linspace(-3.0, 3.0, 128),
        ]
    ).to(device="cuda", dtype=torch.bfloat16)

    quantized, scales = fp8_quant(
        x,
        (1, 128),
        scale_dtype=torch.float8_e8m0fnu,
        scale_fmt="ue8m0",
    )
    amax = x.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    expected_scales = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
    expected_quantized = (x.float() / expected_scales).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    assert torch.equal(scales.float(), expected_scales)
    assert torch.equal(quantized.view(torch.uint8), expected_quantized.view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_fmt", [None, "e8m0"])
def test_fp8_quant_fp32_striped_matches_reference_under_64k_lds_cap(monkeypatch, dtype, scale_fmt):
    """Verify FP32 128x128 master-weight export fits <=64 KiB LDS (ROCm MI300) and matches bitwise."""
    import verl.workers.qat.fp8 as fp8_mod

    generator = torch.Generator(device="cuda").manual_seed(90210)
    x = torch.randn((2, 256, 384), device="cuda", dtype=dtype, generator=generator) * 13.0
    scale_dtype = torch.float8_e8m0fnu if scale_fmt is not None else torch.float32

    full_q, full_s = fp8_quant(x, (128, 128), scale_dtype=scale_dtype, scale_fmt=scale_fmt)
    full_dq = fp8_quant(x, (128, 128), scale_fmt=scale_fmt, dequant=True)
    ref_q, ref_s = _reference(x, (128, 128), round_scale=scale_fmt is not None)

    monkeypatch.setattr(fp8_mod, "_max_block_shared_memory", lambda _device: 65536)
    strip_q, strip_s = fp8_quant(x, (128, 128), scale_dtype=scale_dtype, scale_fmt=scale_fmt)
    strip_dq = fp8_quant(x, (128, 128), scale_fmt=scale_fmt, dequant=True)

    assert torch.equal(strip_q.view(torch.uint8), full_q.view(torch.uint8))
    assert torch.equal(strip_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(strip_s.float(), full_s.float())
    assert torch.equal(strip_s.float(), ref_s)
    assert torch.equal(strip_dq, full_dq)
