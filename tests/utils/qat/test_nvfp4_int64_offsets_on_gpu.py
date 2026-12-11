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

import pytest
import torch

from verl.workers.qat.kernel.nvfp4 import (
    fake_quantize_nvfp4,
    fake_quantize_nvfp4_per_token,
    nvfp4_global_scale,
    quantize_nvfp4,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="NVFP4 quantization requires CUDA")


def _count_nonzero_rows(tensor: torch.Tensor, chunk_rows: int = 4096) -> int:
    """Count nonzeros in bounded row chunks to avoid multi-GiB int64 temporaries."""
    return sum(
        int(tensor[start : start + chunk_rows].count_nonzero().item())
        for start in range(0, tensor.shape[0], chunk_rows)
    )


def test_nvfp4_offsets_beyond_int32():
    if torch.cuda.mem_get_info()[0] < 10 * 1024**3:
        pytest.skip("Large NVFP4 input requires at least 10 GiB of free CUDA memory")

    m, n = 131088, 16384
    boundary = 2**31 // n
    x = torch.zeros((m, n), dtype=torch.bfloat16, device="cuda")
    sentinel_rows = torch.tensor([0, boundary - 1, boundary, boundary + 1, m - 1], device=x.device)
    row_factors = torch.arange(1, sentinel_rows.numel() + 1, device=x.device, dtype=x.dtype)
    column_values = (torch.arange(n, device=x.device) % 31 + 1).to(x.dtype)
    x[sentinel_rows] = row_factors[:, None] * column_values
    reference = x[sentinel_rows].contiguous()
    # All other rows are zero, so the reference has the same global amax as x.
    global_scale = nvfp4_global_scale(reference)

    expected = fake_quantize_nvfp4_per_token(reference)
    actual = fake_quantize_nvfp4_per_token(x)
    assert torch.equal(actual[sentinel_rows].view(torch.int16), expected.view(torch.int16))
    assert _count_nonzero_rows(actual) == _count_nonzero_rows(expected)
    del actual, expected
    torch.cuda.empty_cache()

    expected = fake_quantize_nvfp4(reference, global_scale)
    actual = fake_quantize_nvfp4(x, global_scale)
    assert torch.equal(actual[sentinel_rows].view(torch.int16), expected.view(torch.int16))
    assert _count_nonzero_rows(actual) == _count_nonzero_rows(expected)
    del actual, expected
    torch.cuda.empty_cache()

    expected_packed, expected_scales = quantize_nvfp4(reference, global_scale)
    packed, scales = quantize_nvfp4(x, global_scale)
    assert torch.equal(packed[sentinel_rows], expected_packed)
    assert torch.equal(scales.view(torch.uint8)[sentinel_rows], expected_scales.view(torch.uint8))
    assert _count_nonzero_rows(packed) == _count_nonzero_rows(expected_packed)
    assert _count_nonzero_rows(scales.view(torch.uint8)) == _count_nonzero_rows(expected_scales.view(torch.uint8))
