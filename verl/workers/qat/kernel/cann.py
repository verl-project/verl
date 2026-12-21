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

"""CANN weight quantization kernels for rollout weight updates."""

import torch


def mxfp8_quant(weight: torch.Tensor, group_size: int, *, scale_alg: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return E4M3 weights and one E8M0 scale byte per 32 columns of each row."""
    import torch_npu

    k = weight.size(-1)
    if group_size != 32 or k == 0 or k % group_size:
        raise ValueError(f"CANN MXFP8 requires group_size=32 and K divisible by 32, got {group_size=} and K={k}")

    data, scale = torch_npu.npu_dynamic_mx_quant(
        weight.contiguous(), axis=-1, dst_type=torch.float8_e4m3fn, block_size=group_size, scale_alg=scale_alg
    )
    # CANN returns [..., ceil(groups / 2), 2]. Drop the padding from each row
    # independently when there is an odd number of groups, e.g. K=96.
    scale_bytes = scale.view(torch.uint8).flatten(-2)
    return data, scale_bytes[..., : k // group_size].contiguous()
