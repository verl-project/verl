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

from verl.utils.distributed.device import get_device_name, is_device_available
from verl.workers.config.model import resolve_fused_kernel_backend
from verl.workers.qat.kernel.fp4 import fp4_grouped_fake_quant, fp4_quant

DEVICE_NAME = get_device_name()


def _is_qat_tilelang_supported() -> bool:
    if DEVICE_NAME not in ("cuda", "npu") or not is_device_available():
        return False
    if DEVICE_NAME == "cuda":
        return torch.cuda.get_device_capability()[0] >= 9
    return resolve_fused_kernel_backend("auto") == "tilelang"


pytestmark = pytest.mark.skipif(
    not _is_qat_tilelang_supported(),
    reason="MXFP4 quantization needs an SM90+ CUDA GPU or Ascend 950 NPU with TileLang",
)

_FP4_LEVELS = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), dtype=torch.float32)


def _encode_e2m1(values: torch.Tensor) -> torch.Tensor:
    magnitudes = values.abs().unsqueeze(-1)
    levels = _FP4_LEVELS.to(values.device)
    distances = (magnitudes - levels).abs()
    minimum = distances.amin(dim=-1, keepdim=True)
    candidates = distances == minimum
    even_codes = (torch.arange(8, device=values.device) % 2 == 0).view(*((1,) * values.ndim), 8)
    codes = torch.where(candidates & even_codes, 1, 0).argmax(dim=-1)
    no_even_tie = ~(candidates & even_codes).any(dim=-1)
    codes = torch.where(no_even_tie, distances.argmin(dim=-1), codes).to(torch.uint8)
    return codes | (torch.signbit(values).to(torch.uint8) << 3)


def _reference(x: torch.Tensor, dequant: bool):
    # Ascend's aclnnPow flushes 2^-126 to 0 and aclnnInplaceCopy lacks fp32->e8m0 casts,
    # so compute the IEEE-754 reference on CPU for NPU inputs.
    ref_x = x.cpu() if x.device.type == "npu" else x
    cols = ref_x.shape[-1]
    blocks = ref_x.float().reshape(-1, cols // 32, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scales = amax.clamp_min(6.0 * (2.0**-126)) / 6.0
    scales = torch.pow(2.0, torch.ceil(torch.log2(scales)))
    codes = _encode_e2m1((blocks / scales).clamp(-6.0, 6.0))
    logical = _FP4_LEVELS.to(ref_x.device)[(codes & 0x7).long()]
    logical = torch.where((codes & 0x8) != 0, -logical, logical)
    if dequant:
        return (logical * scales).reshape_as(ref_x).to(ref_x.dtype).to(x.device)

    flat_codes = codes.reshape(*ref_x.shape[:-1], cols)
    packed = flat_codes[..., 0::2] | (flat_codes[..., 1::2] << 4)
    quantized = packed.contiguous().view(torch.float4_e2m1fn_x2).to(x.device)
    scale_shape = (*ref_x.shape[:-1], cols // 32)
    expected_scales = scales.squeeze(-1).reshape(scale_shape).to(torch.float8_e8m0fnu).to(x.device)
    return quantized, expected_scales


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(1, 32), (2, 3, 64), (128, 32), (3, 65, 96), (256, 256)])
def test_fp4_quant_matches_reference_and_fused_dequant(dtype, shape):
    generator = torch.Generator(device=DEVICE_NAME).manual_seed(1234)
    x = torch.randn(shape, device=DEVICE_NAME, dtype=dtype, generator=generator)
    if shape == (2, 3, 64):
        x[0].zero_()
        x[1, 0, 7] = 500.0
        ties = torch.tensor((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0), device=DEVICE_NAME)
        x[1, 1] = ties.repeat(8).to(dtype)

    quantized, scales = fp4_quant(x)
    dequantized = fp4_quant(x, dequant=True)
    expected_quantized, expected_scales = _reference(x, dequant=False)
    expected_dequantized = _reference(x, dequant=True)

    assert quantized.shape == (*shape[:-1], shape[-1] // 2)
    assert quantized.dtype == torch.float4_e2m1fn_x2
    assert scales.shape == (*shape[:-1], shape[-1] // 32)
    assert scales.dtype == torch.float8_e8m0fnu
    assert torch.equal(quantized.view(torch.uint8), expected_quantized.view(torch.uint8))
    assert torch.equal(scales.view(torch.uint8), expected_scales.view(torch.uint8))
    assert torch.equal(dequantized, expected_dequantized)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(3, 32), (65, 96), (128, 256)])
def test_fp4_grouped_fake_quant_matches_fp4_quant(dtype, shape):
    generator = torch.Generator(device=DEVICE_NAME).manual_seed(4321)
    tensors = tuple(torch.randn(shape, device=DEVICE_NAME, dtype=dtype, generator=generator) for _ in range(3))

    actual = fp4_grouped_fake_quant(tensors)
    expected = torch.stack([fp4_quant(tensor, dequant=True) for tensor in tensors], dim=0)

    assert torch.equal(actual, expected)
