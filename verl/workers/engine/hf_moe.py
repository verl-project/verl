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

__all__ = ["FusedMoEEntry", "expand_fused_moe_entry", "expand_fused_moe_shard"]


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
        return math.prod(int(d) for d in self.shape)

    @property
    def itemsize(self) -> int:
        return self.dtype.itemsize

    @property
    def nbytes(self) -> int:
        return self.numel * self.itemsize

    @property
    def src_byte_offset(self) -> int:
        return self.src_elem_offset * self.itemsize

    def key(self) -> tuple:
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


def expand_fused_moe_shard(
    name: str,
    local_flat: torch.Tensor,
    spec,
    *,
    model_type: Optional[str] = None,
    meta_only: bool = False,
) -> Optional[list[tuple[str, torch.Tensor, object]]]:
    """Expand a 3-D stacked MoE shard into deterministic per-expert 2-D ``(hf_name, flat, ShardSpec)`` entries.

    Returns ``None`` when ``name``/``spec`` is not an expandable 3-D stacked MoE tensor
    (including interleaved ``gpt_oss`` experts or non-rectangular indexed placements).
    Used upstream of block quantization so FSDP2/DTensor 3-D packed MoE weights match
    VeOmni/Megatron per-expert 2-D quantization without changing M2N/delta exports.
    """
    from .spec import (
        BlockPlacement,
        IndexedPlacement,
        ShardSpec,
        derive_dtensor_placement,
        index_runs_1d,
        runs_to_block_placement,
    )

    shape = tuple(int(d) for d in spec.full_shape)
    if len(shape) != 3 or model_type == "gpt_oss":
        return None
    is_gate_up = name.endswith(".mlp.experts.gate_up_proj")
    is_down = name.endswith(".mlp.experts.down_proj")
    if not (is_gate_up or is_down):
        return None
    if is_gate_up and shape[1] % 2 != 0:
        raise ValueError(f"{name}: dim 1 ({shape[1]}) is not divisible by 2")

    if spec.place is not None:
        place, contributes, pg = spec.place, bool(spec.contributes), spec.gather_group
    else:
        place, contributes, pg = derive_dtensor_placement(spec)

    if isinstance(place, IndexedPlacement):
        runs = place.runs if place.runs is not None else index_runs_1d(place.indices)
        if not runs:
            place = BlockPlacement((0, shape[1], shape[2]), (0, 0, 0), shape)
            contributes = False
        else:
            promoted = runs_to_block_placement(runs, shape)
            if promoted is None:
                return None
            place = promoted

    if isinstance(place, BlockPlacement):
        le, lr, lc = (int(d) for d in place.local_shape)
        e0, r0, c0 = (int(o) for o in place.global_offset)
    elif place == 0:
        le, lr, lc = shape
        e0, r0, c0 = 0, 0, 0
    else:
        return None

    num_experts, full_rows, full_cols = shape
    base = name.removesuffix(".gate_up_proj" if is_gate_up else ".down_proj")
    local_3d = (
        None if (meta_only or not contributes or le == 0 or lr == 0 or lc == 0) else local_flat.reshape(le, lr, lc)
    )
    empty_buf = torch.empty(0, dtype=local_flat.dtype, device="meta" if meta_only else local_flat.device)
    preserve_dt = bool(getattr(spec, "preserve_dtype", False))
    base_collective = bool(getattr(spec, "collective_before", False))

    if is_gate_up:
        half = full_rows // 2
        slices = (("gate_proj.weight", 0, half), ("up_proj.weight", half, full_rows))
    else:
        slices = (("down_proj.weight", 0, full_rows),)

    out: list[tuple[str, torch.Tensor, ShardSpec]] = []
    first = True
    for expert_id in range(num_experts):
        owns_expert = contributes and (e0 <= expert_id < e0 + le)
        for suffix, p_lo, p_hi in slices:
            hf_name = f"{base}.{expert_id}.{suffix}"
            proj_shape = (p_hi - p_lo, full_cols)
            coll = base_collective and first
            first = False
            if owns_expert:
                lo = max(r0, p_lo)
                hi = min(r0 + lr, p_hi)
                if lo < hi and lc > 0:
                    if meta_only:
                        sub = torch.empty(((hi - lo) * lc,), dtype=local_flat.dtype, device="meta")
                    else:
                        assert local_3d is not None
                        sub = local_3d[expert_id - e0, lo - r0 : hi - r0, :].contiguous().reshape(-1)
                    sub_place = BlockPlacement((hi - lo, lc), (lo - p_lo, c0), proj_shape)
                    out.append(
                        (
                            hf_name,
                            sub,
                            ShardSpec(
                                full_shape=proj_shape,
                                place=sub_place,
                                gather_group=pg,
                                contributes=True,
                                preserve_dtype=preserve_dt,
                                collective_before=coll,
                            ),
                        )
                    )
                    continue
            empty_place = BlockPlacement((0, lc), (0, c0), proj_shape)
            out.append(
                (
                    hf_name,
                    empty_buf,
                    ShardSpec(
                        full_shape=proj_shape,
                        place=empty_place,
                        gather_group=pg,
                        contributes=False,
                        preserve_dtype=preserve_dt,
                        collective_before=coll,
                    ),
                )
            )
    return out
