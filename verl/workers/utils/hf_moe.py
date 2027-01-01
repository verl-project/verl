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
"""Shared HuggingFace 3-D fused MoE expert projection metadata utilities.

Used by training shard exporters, vLLM sparse weight transfer, and rollout
``rank_local_bake`` so fused 3-D expert tensors expand to identical per-expert
HF names and element offsets everywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch

__all__ = ["FusedMoEEntry", "expand_fused_moe_entry"]


@dataclass(frozen=True)
class FusedMoEEntry:
    """One per-expert HF tensor carved out of an exported 3-D fused MoE source tensor.

    Element ``i`` of the entry is element ``src_elem_offset + i`` of the flattened
    source tensor ``src_name``.
    """

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    src_name: str
    src_elem_offset: int = 0

    @property
    def numel(self) -> int:
        """Return the total number of elements in this entry."""
        return math.prod(int(d) for d in self.shape)

    @property
    def itemsize(self) -> int:
        """Return the byte size of one element."""
        return self.dtype.itemsize

    @property
    def nbytes(self) -> int:
        """Return the total byte size of this entry."""
        return self.numel * self.itemsize

    @property
    def src_byte_offset(self) -> int:
        """Return the byte offset within the flattened source tensor."""
        return self.src_elem_offset * self.itemsize

    def key(self) -> tuple[str, tuple[int, ...], str]:
        """Return a hashable metadata key identifying this entry."""
        return (self.name, tuple(int(d) for d in self.shape), str(self.dtype))


def expand_fused_moe_entry(
    src_name: str,
    full_shape: tuple[int, ...],
    dtype: torch.dtype,
    model_type: Optional[str] = None,
) -> list[FusedMoEEntry]:
    """Expand a 3-D transformers-v5 stacked MoE parameter into per-expert 2-D HF entries.

    * ``*.mlp.experts.gate_up_proj`` ``[E, 2I, H]`` -> per expert ``gate_proj.weight``
      and ``up_proj.weight`` ``[I, H]``, consecutive in the fused tensor.
    * ``*.mlp.experts.down_proj`` ``[E, H, I]`` -> per expert ``down_proj.weight`` ``[H, I]``.
    * ``gpt_oss`` keeps its interleaved 3-D experts unchanged; all other parameters
      map 1-to-1 to themselves.
    """
    shape = tuple(int(d) for d in full_shape)
    if model_type == "gpt_oss" and ".mlp.experts." in src_name and len(shape) == 3:
        return [FusedMoEEntry(src_name, shape, dtype, src_name, 0)]
    if src_name.endswith(".mlp.experts.gate_up_proj") and len(shape) == 3:
        num_experts, two_i, hidden = shape
        if two_i % 2 != 0:
            raise ValueError(f"{src_name}: dim 1 ({two_i}) is not divisible by 2")
        inter = two_i // 2
        base = src_name.removesuffix(".gate_up_proj")
        out: list[FusedMoEEntry] = []
        for e in range(num_experts):
            start = e * two_i * hidden
            out.append(FusedMoEEntry(f"{base}.{e}.gate_proj.weight", (inter, hidden), dtype, src_name, start))
            out.append(
                FusedMoEEntry(f"{base}.{e}.up_proj.weight", (inter, hidden), dtype, src_name, start + inter * hidden)
            )
        return out
    if src_name.endswith(".mlp.experts.down_proj") and len(shape) == 3:
        num_experts, hidden, inter = shape
        base = src_name.removesuffix(".down_proj")
        return [
            FusedMoEEntry(f"{base}.{e}.down_proj.weight", (hidden, inter), dtype, src_name, e * hidden * inter)
            for e in range(num_experts)
        ]
    return [FusedMoEEntry(src_name, shape, dtype, src_name, 0)]
