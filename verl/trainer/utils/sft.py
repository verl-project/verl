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

import torch
import torch.distributed as dist


def validate_sft_batch(loss_mask: torch.Tensor, dp_group=None, device=None):
    """Reject empty supervision before model dispatch.

    SPMD callers participate on every model-parallel rank and supply their DP
    group. Without a group, the caller must supply the complete global batch.
    """
    values = loss_mask.values() if loss_mask.is_nested else loss_mask
    num_tokens = values.sum().to(device=device)
    if dp_group is not None:
        dist.all_reduce(num_tokens, op=dist.ReduceOp.SUM, group=dp_group)
    if num_tokens.item() == 0:
        raise ValueError(
            "SFT batch contains no supervised tokens. "
            "Check the loss masks and whether truncation removed all responses."
        )
