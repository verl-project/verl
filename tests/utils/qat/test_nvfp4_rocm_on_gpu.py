# Copyright 2026 Individual Contributor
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

"""Trainer-side NVFP4 checks on gfx942, without a CUDA rollout dependency."""

import pytest
import torch

from verl.workers.qat.kernel import nvfp4

pytestmark = pytest.mark.skipif(
    not torch.version.hip
    or not torch.cuda.is_available()
    or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx942",
    reason="requires a gfx942 GPU",
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_weight_qdq_preserves_packed_signed_zero(dtype):
    # Exact E2M1 values, including an all-zero block and a partial tile.
    x = torch.tensor([6.0, -6.0, 0.0, -0.0], dtype=dtype).repeat(5, 12)
    x[1, :16] = torch.tensor([0.0, -0.0], dtype=dtype).repeat(8)
    x = x.cuda()
    scale = nvfp4.nvfp4_global_scale(x)
    packed, _ = nvfp4.quantize_nvfp4(x, scale)
    assert torch.all(packed[1, :8] == 0x80)
    actual = nvfp4.fake_quantize_nvfp4(x, scale)
    # Floating-point equality cannot distinguish -0 from +0.
    assert torch.equal(actual.view(torch.uint8), x.view(torch.uint8))


@pytest.mark.parametrize("fast_math", [True, False])
def test_activation_scale_is_per_token(monkeypatch, fast_math):
    for key in ("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH", "TRTLLM_DISABLE_FP4_QUANT_FAST_MATH"):
        monkeypatch.setenv(key, "0" if fast_math else "1")
    x = torch.arange(48, device="cuda", dtype=torch.bfloat16).reshape(1, 48)
    inputs = torch.cat((x, x * 0.125, torch.zeros_like(x)))
    quantize = nvfp4.fake_quantize_nvfp4_per_token
    out = quantize(inputs)
    assert torch.isfinite(out).all() and out[0].any() and not out[-1].any()
    assert torch.equal(out, torch.cat([quantize(row) for row in inputs.split(1)]))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_grouped_scales_match_separate_matrices(dtype):
    from verl.workers.qat.kernel import nvfp4_scale

    # Multiple reduction tiles, a partial final tile, distinct maxima and an all-zero expert.
    weights = tuple(torch.zeros(33, 144, device="cuda", dtype=dtype) for _ in range(3))
    weights[0][0, 0] = 0.5
    weights[1][-1, -1] = -4
    assert nvfp4_scale.supported(weights)
    assert not nvfp4_scale.supported((weights[0], weights[1].t()))
    scales = nvfp4_scale.grouped_global_scales(weights)
    expected = torch.cat([nvfp4.nvfp4_global_scale(w) for w in weights])
    assert torch.equal(scales.view(torch.uint8), expected.view(torch.uint8))
