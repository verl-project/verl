# Copyright 2026 Amazon.com Inc and/or its affiliates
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
"""Accumulate residual logit-gradient products with CUDA's BF16 GEMMs."""

import torch


def compensated_mm(parts: torch.Tensor, b: torch.Tensor, out: torch.Tensor, *, add: bool = False) -> None:
    """Write ``sum(parts) @ b`` without rounding the running gradient to BF16.

    The fused derivative kernel supplies high, middle and low BF16 components
    of its FP32 result. CUDA selects the GEMM implementation; callers have no
    tile-size or precision setting to tune.
    """
    assert parts.is_cuda and parts.device == b.device == out.device
    assert parts.dtype == b.dtype == torch.bfloat16
    assert parts.ndim == 3 and parts.shape[0] == 3 and b.ndim == out.ndim == 2
    assert parts.shape[2] == b.shape[0] and out.shape == (parts.shape[1], b.shape[1])
    assert out.dtype in (torch.float32, torch.bfloat16)
    accumulation = out if out.dtype == torch.float32 else torch.empty_like(out, dtype=torch.float32)
    if add and accumulation is not out:
        accumulation.copy_(out)
    with torch.autocast("cuda", enabled=False):
        for index in (2, 1, 0):
            if index == 2 and not add:
                torch.mm(parts[index], b, out_dtype=torch.float32, out=accumulation)
            else:
                torch.addmm(accumulation, parts[index], b, out_dtype=torch.float32, out=accumulation)
    if accumulation is not out:
        out.copy_(accumulation)
