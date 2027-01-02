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

"""Schedule-local reuse of dequantized NVFP4 expert weights."""

from collections.abc import Callable

import torch

from verl.utils.distributed.device import get_torch_device


class _CachedWeightSTE(torch.autograd.Function):
    """Each use needs its own edge to the live parameter, even after a no-grad fill."""

    @staticmethod
    def forward(ctx, weight, value):
        return value

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class NVFP4WeightCache:
    """Cache only parameter-backed views while the optimizer cannot write to them."""

    def __init__(self, chunks: list[torch.nn.Module]):
        # Inspect storage, not values: DDP may not have gathered the weights yet.
        self.storages = {p.untyped_storage() for chunk in chunks for p in chunk.parameters()}
        self.entries = {}

    @staticmethod
    def key(weight: torch.Tensor):
        # Pointers stay live through storages. Views of a flat DDP buffer can differ.
        return weight.data_ptr(), weight.shape, weight.stride(), weight.dtype, weight.device, weight.is_neg()

    def store(self, key, weight: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        value = value.detach()
        self.entries[key] = (weight._version, value)
        return _CachedWeightSTE.apply(weight, value)

    def quantize(self, weight: torch.Tensor, qdq: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        # Graphs must include QDQ. Never retain temporary contiguous copies across microbatches.
        if (
            torch.compiler.is_compiling()
            or torch.is_inference_mode_enabled()
            or weight.is_inference()
            or (weight.is_cuda and get_torch_device().is_current_stream_capturing())
            or weight.untyped_storage() not in self.storages
        ):
            return qdq(weight)

        key = self.key(weight)
        entry = self.entries.get(key)
        if entry is not None and entry[0] == weight._version:
            return _CachedWeightSTE.apply(weight, entry[1])
        with torch.no_grad():
            value = qdq(weight)
        return self.store(key, weight, value)

    def clear(self):
        self.entries.clear()
        self.storages.clear()
