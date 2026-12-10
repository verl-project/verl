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

from verl.utils.distributed.device import get_device_name, is_device_available
from verl.workers.config.model import resolve_fused_kernel_backend
from verl.workers.qat.kernel.fp8 import fp8_grouped_fake_quant, fp8_quant

DEVICE_NAME = get_device_name()


def _is_qat_tilelang_supported() -> bool:
    if DEVICE_NAME not in ("cuda", "npu") or not is_device_available():
        return False
    if DEVICE_NAME == "cuda":
        return torch.cuda.get_device_capability()[0] >= 9
    return resolve_fused_kernel_backend("auto") == "tilelang"


def _e8m0_to_float(scales: torch.Tensor) -> torch.Tensor:
    if scales.device.type == "npu":
        return scales.cpu().float().to(scales.device)
    return scales.float()


pytestmark = pytest.mark.skipif(
    not _is_qat_tilelang_supported(),
    reason="FP8 quantization needs an SM90+ CUDA GPU or Ascend 950 NPU with TileLang",
)


def _reference(
    x: torch.Tensor,
    block_shape: tuple[int, int],
    *,
    round_scale: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    scales = amax.clamp_min(1e-4) * (1.0 / 448.0)
    if round_scale:
        scales = torch.pow(2.0, torch.ceil(torch.log2(scales)))
    quantized_blocks = (blocks / scales.unsqueeze(-1).unsqueeze(-3)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    quantized = quantized_blocks.reshape(*x.shape[:-2], rows + pad_rows, cols + pad_cols)[
        ..., :rows, :cols
    ].contiguous()
    dequantized = (
        (quantized_blocks.float() * scales.unsqueeze(-1).unsqueeze(-3))
        .reshape(*x.shape[:-2], rows + pad_rows, cols + pad_cols)[..., :rows, :cols]
        .to(x.dtype)
        .contiguous()
    )
    return quantized, scales, dequantized


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("block_shape", "shape"),
    [
        ((128, 128), (2, 256, 256)),
        ((32, 32), (2, 256, 256)),
        ((1, 128), (2, 256, 256)),
        ((1, 32), (3, 65, 96)),
        ((16, 16), (2, 32, 32)),
        ((1, 16), (3, 32)),
    ],
)
def test_fp8_quant_matches_reference(dtype, block_shape, shape):
    generator = torch.Generator(device=DEVICE_NAME).manual_seed(1234)
    x = torch.randn(shape, device=DEVICE_NAME, dtype=dtype, generator=generator)

    quantized, scales = fp8_quant(x, block_shape)
    dequantized = fp8_quant(x, block_shape, dequant=True)
    expected_quantized, expected_scales, expected_dequantized = _reference(x, block_shape, round_scale=False)

    assert quantized.shape == x.shape
    assert quantized.dtype == torch.float8_e4m3fn
    assert scales.shape == expected_scales.shape
    assert scales.dtype == torch.float32
    assert torch.equal(quantized.view(torch.uint8), expected_quantized.view(torch.uint8))
    assert torch.equal(scales, expected_scales)
    assert torch.equal(dequantized, expected_dequantized)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("block_shape", "shape"),
    [
        ((128, 128), (2, 256, 256)),
        ((32, 32), (2, 256, 256)),
        ((1, 32), (3, 65, 96)),
        ((16, 16), (2, 32, 32)),
        ((1, 16), (3, 32)),
    ],
)
def test_fp8_quant_e8m0_scale_and_fused_dequant_match_reference(dtype, block_shape, shape):
    generator = torch.Generator(device=DEVICE_NAME).manual_seed(5678)
    x = torch.randn(shape, device=DEVICE_NAME, dtype=dtype, generator=generator)

    quantized, scales = fp8_quant(
        x,
        block_shape,
        scale_dtype=torch.float8_e8m0fnu,
        scale_fmt="e8m0",
    )
    dequantized = fp8_quant(x, block_shape, scale_fmt="e8m0", dequant=True)
    expected_quantized, expected_scales, expected_dequantized = _reference(x, block_shape, round_scale=True)

    assert scales.dtype == torch.float8_e8m0fnu
    assert torch.equal(_e8m0_to_float(scales), expected_scales)
    assert torch.equal(quantized.view(torch.uint8), expected_quantized.view(torch.uint8))
    assert torch.equal(dequantized, expected_dequantized)


@pytest.mark.skipif(
    DEVICE_NAME != "npu",
    reason="256x256 FP32 block exceeds CUDA shared memory; tests Ascend UB-overflow fallback",
)
def test_fp8_quant_large_block_fallback_on_npu():
    generator = torch.Generator(device=DEVICE_NAME).manual_seed(2468)
    x = torch.randn((256, 256), device=DEVICE_NAME, dtype=torch.float32, generator=generator)
    block_shape = (256, 256)

    quantized, scales = fp8_quant(x, block_shape)
    dequantized = fp8_quant(x, block_shape, dequant=True)
    expected_quantized, expected_scales, expected_dequantized = _reference(x, block_shape, round_scale=False)

    assert torch.equal(quantized.view(torch.uint8), expected_quantized.view(torch.uint8))
    assert torch.equal(scales, expected_scales)
    assert torch.equal(dequantized, expected_dequantized)


@pytest.mark.parametrize("scale_fmt", ["e8m0", "ue8m0"])
def test_fp8_quant_e8m0_uses_deepseek_rounding(scale_fmt):
    x = torch.tensor((400.0, 448.0, 500.0, 1000.0), device=DEVICE_NAME).unsqueeze(-1).expand(-1, 32).contiguous()

    _, scales = fp8_quant(
        x,
        (1, 32),
        scale_dtype=torch.float8_e8m0fnu,
        scale_fmt=scale_fmt,
    )

    assert torch.equal(_e8m0_to_float(scales), torch.tensor(((1.0,), (1.0,), (2.0,), (4.0,)), device=DEVICE_NAME))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fp8_quant_ue8m0_matches_deepseek_scale_recipe(dtype):
    x = torch.stack(
        [
            torch.zeros(128),
            torch.full((128,), 1e-8),
            torch.linspace(-3.0, 3.0, 128),
        ]
    ).to(device=DEVICE_NAME, dtype=dtype)

    quantized, scales = fp8_quant(
        x,
        (1, 128),
        scale_dtype=torch.float8_e8m0fnu,
        scale_fmt="ue8m0",
    )
    amax = x.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    expected_scales = torch.pow(2.0, torch.ceil(torch.log2(amax * (1.0 / 448.0))))
    expected_quantized = (x.float() / expected_scales).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    assert torch.equal(_e8m0_to_float(scales), expected_scales)
    assert torch.equal(quantized.view(torch.uint8), expected_quantized.view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("block_shape", "shape", "scale_fmt"),
    [
        ((128, 128), (256, 256), None),
        ((32, 32), (64, 64), "e8m0"),
        ((1, 128), (65, 256), None),
        ((1, 32), (65, 96), "e8m0"),
        ((1, 32), (3, 96), "ue8m0"),
        ((16, 16), (32, 32), None),
    ],
)
def test_fp8_grouped_fake_quant_matches_fp8_quant(dtype, block_shape, shape, scale_fmt):
    generator = torch.Generator(device=DEVICE_NAME).manual_seed(9876)
    tensors = tuple(torch.randn(shape, device=DEVICE_NAME, dtype=dtype, generator=generator) for _ in range(3))

    actual = fp8_grouped_fake_quant(tensors, block_shape, scale_fmt=scale_fmt)
    expected = torch.stack(
        [fp8_quant(tensor, block_shape, scale_fmt=scale_fmt, dequant=True) for tensor in tensors],
        dim=0,
    )

    assert torch.equal(actual, expected)


@pytest.mark.skipif(
    DEVICE_NAME != "cuda",
    reason="Tests CUDA/HIP <=64 KiB shared-memory striped block kernel",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(("scale_fmt", "scale_divisor"), [(None, None), ("e8m0", None), ("e8m0", 464.0)])
def test_fp8_quant_fp32_striped_matches_reference_under_64k_lds_cap(monkeypatch, dtype, scale_fmt, scale_divisor):
    """Verify FP32 128x128 master-weight export fits <=64 KiB LDS (ROCm MI300) and matches bitwise."""
    import verl.workers.qat.kernel.fp8_cuda as fp8_cuda_mod

    generator = torch.Generator(device=DEVICE_NAME).manual_seed(90210)
    x = torch.randn((2, 256, 384), device=DEVICE_NAME, dtype=dtype, generator=generator) * 13.0
    scale_dtype = torch.float8_e8m0fnu if scale_fmt is not None else torch.float32

    full_q, full_s = fp8_quant(x, (128, 128), scale_dtype=scale_dtype, scale_fmt=scale_fmt, scale_divisor=scale_divisor)
    full_dq = fp8_quant(x, (128, 128), scale_fmt=scale_fmt, dequant=True, scale_divisor=scale_divisor)

    monkeypatch.setattr(fp8_cuda_mod, "_max_block_shared_memory", lambda _device: 65536)
    strip_q, strip_s = fp8_quant(
        x, (128, 128), scale_dtype=scale_dtype, scale_fmt=scale_fmt, scale_divisor=scale_divisor
    )
    strip_dq = fp8_quant(x, (128, 128), scale_fmt=scale_fmt, dequant=True, scale_divisor=scale_divisor)

    assert torch.equal(strip_q.view(torch.uint8), full_q.view(torch.uint8))
    assert torch.equal(strip_s.float(), full_s.float())
    assert torch.equal(strip_dq, full_dq)
    if scale_divisor is None:
        ref_q, ref_s, ref_dq = _reference(x, (128, 128), round_scale=scale_fmt is not None)
        assert torch.equal(strip_q.view(torch.uint8), ref_q.view(torch.uint8))
        assert torch.equal(strip_s.float(), ref_s)
        assert torch.equal(strip_dq, ref_dq)
