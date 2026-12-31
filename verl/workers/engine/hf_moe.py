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

from typing import Optional

import torch

from verl.workers.utils.hf_moe import FusedMoEEntry, expand_fused_moe_entry

__all__ = ["FusedMoEEntry", "expand_fused_moe_entry", "expand_fused_moe_shard"]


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
