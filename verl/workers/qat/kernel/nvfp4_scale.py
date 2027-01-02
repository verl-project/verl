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

"""Reduce separate NVFP4 expert weights without stacking them or sharing a scale."""

import torch
import triton
import triton.language as tl

from verl.utils.distributed.device import get_torch_device

from .nvfp4 import _BLOCK, _FP4_MAX, _FP8_MAX


@triton.jit
def _partial_max(ptrs, partial, size, BF16: tl.constexpr, TILE: tl.constexpr):
    expert = tl.program_id(1)
    tile = tl.program_id(0)
    addr = tl.load(ptrs + expert)
    if BF16:
        x = addr.to(tl.pointer_type(tl.bfloat16))
    else:
        x = addr.to(tl.pointer_type(tl.float16))
    offsets = tile * TILE + tl.arange(0, TILE)
    values = tl.load(x + offsets, mask=offsets < size, other=0.0).to(tl.float32)
    # Unsigned magnitude ordering preserves NaNs (unlike a maxnum reduction).
    bits = values.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
    peak = tl.max(bits, axis=0).to(tl.float32, bitcast=True)
    tl.store(partial + expert * tl.num_programs(0) + tile, peak)


_TILE_SIZE = 4096


def supported(weights: tuple[torch.Tensor, ...]) -> bool:
    """Only use the pointer-table reduction on the validated ROCm target."""
    if not weights or len(weights) > 65535 or not torch.version.hip:
        return False
    first = weights[0]
    if (
        first.ndim != 2
        or first.dtype not in (torch.bfloat16, torch.float16)
        or not first.is_cuda
        or not 0 < first.numel() < 2**31
        or first.shape[1] % _BLOCK
        # The per-matrix QDQ grid has 16 blocks per program along its second axis.
        or triton.cdiv(first.shape[1], 16 * _BLOCK) > 65535
        or len(weights) * triton.cdiv(first.numel(), _TILE_SIZE) >= 2**31
    ):
        return False
    device = get_torch_device()
    if first.device.index != device.current_device() or device.is_current_stream_capturing():
        return False
    if device.get_device_properties(first.device).gcnArchName.split(":")[0] != "gfx942":
        return False
    return all(
        type(w) in (torch.Tensor, torch.nn.Parameter)
        and w.shape == first.shape
        and w.dtype == first.dtype
        and w.device == first.device
        and w.is_contiguous()
        and not w.is_neg()
        and not w.is_inference()
        for w in weights
    )


def grouped_global_scales(weights: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Compute nvfp4_global_scale independently for each supported live matrix."""
    first = weights[0]
    size = first.numel()
    tiles = triton.cdiv(size, _TILE_SIZE)
    # Keep addresses local to this launch. The caller retains the parameter storage.
    host = torch.tensor([w.data_ptr() for w in weights], dtype=torch.int64, device="cpu", pin_memory=True)
    ptrs = host.to(first.device, non_blocking=True)
    partial = torch.empty((len(weights), tiles), dtype=torch.float32, device=first.device)
    _partial_max[(tiles, len(weights))](ptrs, partial, size, BF16=first.dtype == torch.bfloat16, TILE=_TILE_SIZE)
    return _FP4_MAX * _FP8_MAX / partial.amax(dim=1).clamp_min(1e-8)
