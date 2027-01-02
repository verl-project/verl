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
"""Unified trainer-side HuggingFace-coordinate local shard export contract.

Every training backend (FSDP2, VeOmni, TorchTitan, Megatron) exposes
``engine.get_per_tensor_param_shard(...)`` and is wrapped by
:class:`ShardSpecHFShardSource` so ``sharded_p2p`` sees a single, framework-
agnostic stream of ``(hf_name, local_view, HFShardMeta)`` dense boxes without
touching backend-private internals or all-gathering aligned shards.
"""

from __future__ import annotations

import inspect
import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from typing import Any, Optional

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from verl.plugin.platform import get_platform

from .spec import (
    BlockPlacement,
    IndexedPlacement,
    ShardSpec,
    _row_major_strides,
    _shard_dim,
    derive_dtensor_placement,
    index_runs_1d,
    runs_to_block_placement,
)

logger = logging.getLogger(__name__)

__all__ = [
    "Box",
    "ExportGroup",
    "HFShard",
    "HFShardMeta",
    "HFShardSource",
    "ShardSpecHFShardSource",
    "dense_box",
]

Box = tuple[tuple[int, ...], tuple[int, ...]]
"""Hyper-rectangular region ``(offset, shape)`` in global HuggingFace coordinates."""


@dataclass(frozen=True, slots=True)
class HFShardMeta:
    """Placement metadata for one dense local HuggingFace-coordinate tensor shard."""

    name: str
    global_shape: tuple[int, ...]
    dtype: torch.dtype
    offset: tuple[int, ...]
    local_shape: tuple[int, ...]
    preserve_fused: bool = False
    """When True, keep 3-D stacked MoE tensors fused as-is (e.g. interleaved ``gpt_oss`` experts)."""

    @property
    def box(self) -> Box:
        return self.offset, self.local_shape

    @property
    def numel(self) -> int:
        return math.prod(int(d) for d in self.local_shape)

    @property
    def nbytes(self) -> int:
        return self.numel * self.dtype.itemsize

    @property
    def is_full(self) -> bool:
        return all(o == 0 for o in self.offset) and tuple(self.local_shape) == tuple(self.global_shape)


HFShard = tuple[str, torch.Tensor, HFShardMeta]


@dataclass(frozen=True, slots=True)
class ExportGroup:
    """One ordered trainer export unit discovered by :meth:`HFShardSource.plan`.

    ``metas`` lists this rank's local HF shards produced by this unit (empty when
    this rank does not contribute). ``collective`` is ``True`` when advancing
    through this unit executes a distributed collective across trainer ranks,
    telling the streaming window compiler to schedule all participants in lockstep.
    """

    src_name: str
    metas: tuple[HFShardMeta, ...]
    collective: bool = False


def _close_iter(it) -> None:
    close_fn = getattr(it, "close", None)
    if close_fn is not None:
        close_fn()


class HFShardSource(ABC):
    """Training-engine-agnostic local HF shard exporter.

    :meth:`plan` returns only this rank's active scheduled :class:`ExportGroup`s
    (groups that either emit local shards or participate in a collective), and
    :meth:`iter_groups` streams ``(group.src_name, shards)`` in exact :meth:`plan`
    order (empty collective groups yield ``(src_name, ())``).
    """

    @abstractmethod
    def plan(self, *, force_replan: bool = False) -> list[ExportGroup]:
        """Discover ordered active :class:`ExportGroup` metadata once without retaining tensors."""

    @abstractmethod
    def iter_shards(self) -> Iterator[HFShard]:
        """Stream ``(hf_name, local_view, HFShardMeta)`` in exact :meth:`plan` order."""

    def iter_groups(self) -> Iterator[tuple[str, tuple[HFShard, ...]]]:
        """Stream ``(group.src_name, shards)`` in exact :meth:`plan` order."""
        shard_iter = iter(self.iter_shards())
        try:
            for group in self.plan():
                shards: list[HFShard] = []
                for _ in group.metas:
                    shards.append(next(shard_iter))
                yield group.src_name, tuple(shards)
        finally:
            _close_iter(shard_iter)

    def has_local_shards(self) -> bool:
        """Whether this rank exports at least one non-empty shard."""
        return any(group.metas for group in self.plan())


def _engine_model_type(engine) -> Optional[str]:
    """Best-effort HF ``model_type`` lookup from a training engine."""
    mc = getattr(engine, "model_config", None)
    hf_cfg = getattr(mc, "hf_config", None)
    mt = getattr(hf_cfg, "model_type", None)
    if isinstance(mt, str) and mt:
        return mt
    mod = getattr(engine, "module", None)
    cfg = getattr(mod, "config", None)
    mt = getattr(cfg, "model_type", None)
    return mt if isinstance(mt, str) and mt else None


def _should_preserve_fused(name: str, shape: tuple[int, ...], model_type: Optional[str]) -> bool:
    """True for 3-D interleaved MoE tensors (e.g. ``gpt_oss``) that must stay fused on the wire."""
    return model_type == "gpt_oss" and ".mlp.experts." in name and len(shape) == 3


def dense_box(indices: torch.Tensor, shape: tuple[int, ...]) -> Optional[Box]:
    """Return ``(offset, local_shape)`` if flat row-major ``indices`` cover one dense box in ``shape``."""
    n = int(indices.numel())
    if n == 0:
        return None
    full_shape = tuple(int(d) for d in shape)
    if len(full_shape) == 0:
        if n == 1 and int(indices.reshape(-1)[0].item()) == 0:
            return (), ()
        return None

    idx = indices.reshape(-1).to(torch.int64)
    first = int(idx[0].item())
    last = int(idx[-1].item())
    if first < 0 or last >= math.prod(full_shape):
        return None

    strides = _row_major_strides(full_shape)
    lo_coords: list[int] = []
    hi_coords: list[int] = []
    rem_lo, rem_hi = first, last
    for s in strides:
        lo_coords.append(rem_lo // s)
        rem_lo %= s
        hi_coords.append(rem_hi // s)
        rem_hi %= s

    box_shape = tuple(hi - lo + 1 for lo, hi in zip(lo_coords, hi_coords, strict=True))
    if any(d <= 0 for d in box_shape) or math.prod(box_shape) != n:
        return None

    if last - first + 1 == n:
        expected = torch.arange(first, last + 1, dtype=torch.int64, device=idx.device)
        if torch.equal(idx, expected):
            return tuple(lo_coords), box_shape
        return None

    expected = torch.zeros(1, dtype=torch.int64, device=idx.device)
    for lo, d, stride in zip(lo_coords, box_shape, strides, strict=True):
        axis = torch.arange(lo, lo + d, dtype=torch.int64, device=idx.device) * stride
        expected = (expected.unsqueeze(-1) + axis).reshape(-1)
    if torch.equal(idx, expected):
        return tuple(lo_coords), box_shape
    return None


def _wire_dtype(
    dtype: torch.dtype,
    cast_fp32_to: Optional[torch.dtype],
    *,
    preserve_dtype: bool = False,
) -> torch.dtype:
    if preserve_dtype or not dtype.is_floating_point or dtype.itemsize == 1:
        return dtype
    if cast_fp32_to is not None and dtype == torch.float32:
        return cast_fp32_to
    return dtype


def _cast_tensor(
    tensor: torch.Tensor,
    cast_fp32_to: Optional[torch.dtype],
    *,
    preserve_dtype: bool = False,
) -> torch.Tensor:
    target = _wire_dtype(tensor.dtype, cast_fp32_to, preserve_dtype=preserve_dtype)
    return tensor.to(target) if tensor.dtype != target else tensor


def _has_strided_shard(placements: Optional[tuple]) -> bool:
    return bool(placements) and any(type(p).__name__ == "_StridedShard" for p in placements)


def _derive_placement_no_pg(
    spec: ShardSpec,
) -> tuple[int | BlockPlacement | IndexedPlacement, bool, bool]:
    """Pure geometric placement derivation without creating any new process groups.

    Returns ``(place, contributes, is_dense_box)``.
    Empty ``IndexedPlacement(runs=())`` (e.g. non-owner Megatron PP/EP ranks) is a valid
    local no-op and returns ``is_dense_box=True`` so it never triggers a collective gather.
    """
    full_shape = tuple(int(x) for x in spec.full_shape)
    if spec.place is not None:
        place = spec.place
        contributes = bool(spec.contributes)
        if isinstance(place, IndexedPlacement):
            if place.runs == () and place.indices is None and place.full_shape == full_shape:
                return place, False, True
            runs = place.runs if place.runs is not None else index_runs_1d(place.indices)
            if not runs:
                return IndexedPlacement(full_shape=full_shape, runs=(), indices=None), False, True
            promoted = runs_to_block_placement(runs, full_shape)
            if promoted is not None:
                return promoted, contributes, True
            return IndexedPlacement(full_shape=full_shape, runs=runs, indices=None), contributes, False
        return place, contributes, True

    if spec.mesh is None:
        contributes = (
            True
            if spec.publish_all_replicas
            else ((dist.get_rank() == 0) if (dist.is_available() and dist.is_initialized()) else True)
        )
        return 0, contributes, True

    placements = tuple(spec.placements or ())
    shard_dims = [d for d, p in enumerate(placements) if _shard_dim(p) is not None]

    coord = spec.mesh.get_coordinate()
    contributes = True
    if coord is not None and not spec.publish_all_replicas:
        for d, p in enumerate(placements):
            if p.is_replicate() and int(coord[d]) != 0:
                contributes = False
                break

    if not shard_dims:
        return 0, contributes, True

    if _has_strided_shard(placements):
        cuts: dict[int, int] = {}
        for mesh_dim, p in enumerate(placements):
            tdim = _shard_dim(p)
            if tdim is not None:
                cuts[tdim] = cuts.get(tdim, 1) * int(spec.mesh.size(mesh_dim))
        if any(int(full_shape[tdim]) % total != 0 for tdim, total in cuts.items()):
            return 0, contributes, False

    local_shape, global_offset = compute_local_shape_and_global_offset(full_shape, spec.mesh, list(placements))
    place = BlockPlacement(
        tuple(int(x) for x in local_shape),
        tuple(int(x) for x in global_offset),
        full_shape,
    )
    return place, contributes, True


def _box_of(
    place: int | BlockPlacement | IndexedPlacement,
    full_shape: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ``(local_shape, global_offset)`` for a dense ``place``."""
    full = tuple(int(x) for x in full_shape)
    if isinstance(place, BlockPlacement):
        return tuple(int(x) for x in place.local_shape), tuple(int(x) for x in place.global_offset)
    if isinstance(place, IndexedPlacement):
        assert not place.runs, "non-empty IndexedPlacement is not a dense box"
        return (0, *full[1:]) if full else (), (0,) * len(full)
    assert place == 0, f"non-zero int offset {place} requires BlockPlacement"
    return full, (0,) * len(full)


def _is_v5_stacked_moe(name: str, spec: ShardSpec) -> bool:
    """True when a dim-0 converter spec can travel directly as a 3-D transformers-v5 stacked tensor."""
    if len(spec.full_shape) != 3:
        return False
    if name.endswith(".mlp.experts.down_proj"):
        return True
    if name.endswith(".mlp.experts.gate_up_proj"):
        if spec.full_shape[1] % 2 != 0:
            return False
        if spec.hf_slots and spec.hf_slots[0][0].endswith("gate_up_proj"):
            return False
        return True
    return False


def _can_emit_local_converter(name: str, spec: ShardSpec, lshape: tuple[int, ...], goff: tuple[int, ...]) -> bool:
    """True when a converter shard can be exported locally without collective all-gather."""
    if _is_v5_stacked_moe(name, spec):
        return True
    full = tuple(int(x) for x in spec.full_shape)
    return tuple(lshape[1:]) == full[1:] and all(o == 0 for o in goff[1:])


def _iter_v5_gate_up_subboxes(
    name: str,
    full_shape: tuple[int, ...],
    goff: tuple[int, ...],
    lshape: tuple[int, ...],
):
    """Yield ``(hf_name, global_2d, offset_2d, local_2d, local_expert_idx, dim1_slice)`` per sub-box."""
    prefix = name[: -len(".mlp.experts.gate_up_proj")]
    half = int(full_shape[1]) // 2
    hidden = int(full_shape[2])
    r0 = int(goff[1])
    r1 = r0 + int(lshape[1])
    h0 = int(goff[2])
    hlen = int(lshape[2])
    gshape = (half, hidden)

    g0, g1 = max(r0, 0), min(r1, half)
    if g0 < g1:
        sl = slice(g0 - r0, g1 - r0)
        for i in range(int(lshape[0])):
            e = int(goff[0]) + i
            yield f"{prefix}.mlp.experts.{e}.gate_proj.weight", gshape, (g0, h0), (g1 - g0, hlen), i, sl

    u0, u1 = max(r0, half), min(r1, 2 * half)
    if u0 < u1:
        sl = slice(u0 - r0, u1 - r0)
        for i in range(int(lshape[0])):
            e = int(goff[0]) + i
            yield f"{prefix}.mlp.experts.{e}.up_proj.weight", gshape, (u0 - half, h0), (u1 - u0, hlen), i, sl


def _meta_for_converter(
    name: str,
    spec: ShardSpec,
    dtype: torch.dtype,
    goff: tuple[int, ...],
    lshape: tuple[int, ...],
    *,
    model_type: Optional[str] = None,
) -> tuple[HFShardMeta, ...]:
    """Derive converter output metadata without materializing weights."""
    full_shape = tuple(int(x) for x in spec.full_shape)
    preserve_fused = _should_preserve_fused(name, full_shape, model_type)
    if not preserve_fused and _is_v5_stacked_moe(name, spec):
        if name.endswith(".mlp.experts.down_proj") or (
            tuple(lshape[1:]) == full_shape[1:] and all(o == 0 for o in goff[1:])
        ):
            return (HFShardMeta(name, full_shape, dtype, goff, lshape),)
        return tuple(
            HFShardMeta(hf_name, gshape, dtype, off2d, lshape2d)
            for hf_name, gshape, off2d, lshape2d, _, _ in _iter_v5_gate_up_subboxes(name, full_shape, goff, lshape)
        )
    if spec.hf_slots is None:
        raise NotImplementedError(f"{name}: dim-0 converter ShardSpec requires hf_slots for metadata-only planning")
    n_rows = int(full_shape[0])
    if n_rows <= 0 or len(spec.hf_slots) % n_rows != 0:
        raise ValueError(f"{name}: hf_slots length {len(spec.hf_slots)} is not divisible by dim 0 ({n_rows})")
    slots_per_row = len(spec.hf_slots) // n_rows
    start_row = int(goff[0])
    end_row = start_row + int(lshape[0])
    out: list[HFShardMeta] = []
    for slot_idx in range(start_row * slots_per_row, end_row * slots_per_row):
        hf_name, hf_shape = spec.hf_slots[slot_idx]
        s = tuple(int(x) for x in hf_shape)
        out.append(
            HFShardMeta(
                hf_name,
                s,
                dtype,
                (0,) * len(s),
                s,
                preserve_fused=_should_preserve_fused(hf_name, s, model_type),
            )
        )
    return tuple(out)


def _metas_for_box(
    name: str,
    spec: ShardSpec,
    dtype: torch.dtype,
    goff: tuple[int, ...],
    lshape: tuple[int, ...],
    *,
    model_type: Optional[str] = None,
) -> tuple[HFShardMeta, ...]:
    """Translate a local dense box into its :class:`HFShardMeta` tuple."""
    if 0 in lshape:
        return ()
    full_shape = tuple(int(x) for x in spec.full_shape)
    if spec.to_hf_chunk is not None:
        return _meta_for_converter(name, spec, dtype, goff, lshape, model_type=model_type)
    if spec.hf_slots is not None:
        o0 = int(goff[0])
        row_off = tuple(int(x) for x in goff[1:])
        row_lshape = tuple(int(x) for x in lshape[1:])
        out: list[HFShardMeta] = []
        for r in range(int(lshape[0])):
            hf_name, slot_shape = spec.hf_slots[o0 + r]
            s = tuple(int(x) for x in slot_shape)
            out.append(
                HFShardMeta(
                    hf_name,
                    s,
                    dtype,
                    row_off,
                    row_lshape,
                    preserve_fused=_should_preserve_fused(hf_name, s, model_type),
                )
            )
        return tuple(out)
    return (
        HFShardMeta(
            name,
            full_shape,
            dtype,
            goff,
            lshape,
            preserve_fused=_should_preserve_fused(name, full_shape, model_type),
        ),
    )


def _emit_local(
    name: str,
    view: torch.Tensor,
    spec: ShardSpec,
    goff: tuple[int, ...],
    lshape: tuple[int, ...],
    cast_fp32_to: Optional[torch.dtype],
    *,
    model_type: Optional[str] = None,
) -> Iterator[HFShard]:
    """Emit local ``(hf_name, local_view, HFShardMeta)`` pieces from one dense box."""
    full_shape = tuple(int(x) for x in spec.full_shape)
    preserve_dt = bool(getattr(spec, "preserve_dtype", False))
    view = _cast_tensor(view, cast_fp32_to, preserve_dtype=preserve_dt)
    preserve_fused = _should_preserve_fused(name, full_shape, model_type)

    if spec.to_hf_chunk is not None:
        if not preserve_fused and _is_v5_stacked_moe(name, spec):
            if name.endswith(".mlp.experts.down_proj") or (
                tuple(lshape[1:]) == full_shape[1:] and all(o == 0 for o in goff[1:])
            ):
                yield name, view, HFShardMeta(name, full_shape, view.dtype, goff, lshape)
                return
            for hf_name, gshape, off2d, lshape2d, i, sl in _iter_v5_gate_up_subboxes(name, full_shape, goff, lshape):
                sub = view[i, sl, :]
                yield hf_name, sub, HFShardMeta(hf_name, gshape, sub.dtype, off2d, lshape2d)
            return
        for hf_name, hf_tensor in spec.to_hf_chunk(int(goff[0]), view):
            hf_tensor = _cast_tensor(hf_tensor, cast_fp32_to, preserve_dtype=preserve_dt)
            shape = tuple(int(x) for x in hf_tensor.shape)
            yield (
                hf_name,
                hf_tensor,
                HFShardMeta(
                    hf_name,
                    shape,
                    hf_tensor.dtype,
                    (0,) * len(shape),
                    shape,
                    preserve_fused=_should_preserve_fused(hf_name, shape, model_type),
                ),
            )
        return

    if spec.hf_slots is not None:
        o0 = int(goff[0])
        row_off = tuple(int(x) for x in goff[1:])
        row_lshape = tuple(int(x) for x in lshape[1:])
        for r in range(int(lshape[0])):
            hf_name, slot_shape = spec.hf_slots[o0 + r]
            row_view = view[r]
            s = tuple(int(x) for x in slot_shape)
            yield (
                hf_name,
                row_view,
                HFShardMeta(
                    hf_name,
                    s,
                    row_view.dtype,
                    row_off,
                    row_lshape,
                    preserve_fused=_should_preserve_fused(hf_name, s, model_type),
                ),
            )
        return

    yield name, view, HFShardMeta(name, full_shape, view.dtype, goff, lshape, preserve_fused=preserve_fused)


def _describe_local_piece(
    place: int | BlockPlacement | IndexedPlacement,
    full_shape: tuple[int, ...],
    contributes: bool,
    numel: int,
) -> tuple:
    if not contributes or numel == 0:
        return ("empty",)
    if isinstance(place, IndexedPlacement):
        runs = place.runs if place.runs is not None else ()
        return ("runs", runs)
    lshape, goff = _box_of(place, full_shape)
    if 0 in lshape:
        return ("empty",)
    return ("block", lshape, goff)


def _apply_piece_to_full(full: torch.Tensor, tag: tuple, vals: torch.Tensor) -> None:
    kind = tag[0]
    if kind == "empty" or vals.numel() == 0:
        return
    if kind == "runs":
        flat = full.view(-1)
        for hf, val, n in tag[1]:
            flat[hf : hf + n] = vals[val : val + n]
        return
    _kind, lshape, goff = tag
    slices = tuple(slice(o, o + s) for o, s in zip(goff, lshape, strict=True))
    full[slices] = vals.reshape(lshape)


def _gather_full(
    local_flat: torch.Tensor,
    spec: ShardSpec,
    place: int | BlockPlacement | IndexedPlacement,
    contributes: bool,
    cast_fp32_to: Optional[torch.dtype],
) -> Optional[torch.Tensor]:
    """Reconstruct a full tensor collectively when a shard cannot be exported as a local dense box."""
    full_shape = tuple(int(x) for x in spec.full_shape)
    preserve_dt = bool(getattr(spec, "preserve_dtype", False))

    if spec.place is None and spec.mesh is not None and spec.placements is not None:
        lshape, _ = compute_local_shape_and_global_offset(full_shape, spec.mesh, list(spec.placements))
        dt = DTensor.from_local(
            local_flat.reshape(tuple(int(x) for x in lshape)),
            spec.mesh,
            spec.placements,
            run_check=False,
            shape=torch.Size(full_shape),
            stride=_row_major_strides(full_shape),
        )
        full = dt.full_tensor()
        return _cast_tensor(full, cast_fp32_to, preserve_dtype=preserve_dt) if contributes else None

    pg = spec.gather_group
    if pg is None and spec.place is None and spec.mesh is not None:
        _, _, pg = derive_dtensor_placement(spec)

    flat = local_flat.detach().contiguous().view(-1)
    tag = _describe_local_piece(place, full_shape, contributes, flat.numel())

    if pg is None or not (dist.is_available() and dist.is_initialized()) or dist.get_world_size(pg) == 1:
        if not contributes:
            return None
        if tag[0] == "runs":
            full = torch.empty(full_shape, dtype=flat.dtype, device=flat.device)
            _apply_piece_to_full(full, tag, flat)
            return _cast_tensor(full, cast_fp32_to, preserve_dtype=preserve_dt)
        return _cast_tensor(flat.reshape(full_shape), cast_fp32_to, preserve_dtype=preserve_dt)

    world = dist.get_world_size(pg)
    meta_all: list = [None] * world
    dist.all_gather_object(meta_all, (tag, flat.numel()), group=pg)

    itemsize = flat.element_size()
    max_bytes = max((n * itemsize for t, n in meta_all if t[0] != "empty" and n > 0), default=0)
    pad = torch.zeros(max_bytes, dtype=torch.uint8, device=flat.device)
    if tag[0] != "empty" and flat.numel() > 0:
        nbytes = flat.numel() * itemsize
        pad[:nbytes] = flat.view(torch.uint8)
    gathered = [torch.empty_like(pad) for _ in range(world)]
    dist.all_gather(gathered, pad, group=pg)

    if not contributes:
        return None
    full = torch.empty(full_shape, dtype=flat.dtype, device=flat.device)
    for (peer_tag, peer_numel), buf in zip(meta_all, gathered, strict=True):
        if peer_tag[0] == "empty" or peer_numel == 0:
            continue
        peer_vals = buf[: peer_numel * itemsize].view(flat.dtype)
        _apply_piece_to_full(full, peer_tag, peer_vals)
    return _cast_tensor(full, cast_fp32_to, preserve_dtype=preserve_dt)


def _agree_bool_flags(flags: list[bool], names: Optional[list[str]] = None) -> list[bool]:
    """Agree per-entry boolean flags across WORLD with ``MIN`` so gather fallback stays in lockstep.

    Uses a 1-element scalar ``all_reduce(MIN)`` fast path so ranks whose lengths differ (e.g.
    ``omit_empty_experts=True`` where each EP rank emits only its locally-owned dense expert shards)
    agree in O(1) without requiring equal list lengths. If any rank reports a non-local shard, falls
    back to gathering the set of bad output names across WORLD.
    """
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() <= 1:
        return flags
    platform = get_platform()
    dev = "cpu" if dist.get_backend() == "gloo" or not platform.is_available() else platform.device_name
    all_ok = torch.tensor([1 if all(flags) else 0], dtype=torch.int32, device=dev)
    dist.all_reduce(all_ok, op=dist.ReduceOp.MIN)
    if int(all_ok.item()) == 1:
        return [True] * len(flags)
    if names is not None:
        local_bad = {n for n, ok in zip(names, flags, strict=True) if not ok}
        gathered: list[set[str]] = [set() for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered, local_bad)
        bad_names: set[str] = set().union(*gathered)
        return [n not in bad_names for n in names]
    if not flags:
        return flags
    t = torch.tensor([1 if f else 0 for f in flags], dtype=torch.int32, device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return [bool(x) for x in t.cpu().tolist()]


@dataclass(frozen=True, slots=True)
class _PlannedOutput:
    name: str
    can_local: bool
    contributes: bool
    place: int | BlockPlacement | IndexedPlacement
    metas: tuple[HFShardMeta, ...]


@dataclass(frozen=True, slots=True)
class _PlannedGroup:
    src_name: str
    recipe: Optional[object]
    # ``None`` marks an inactive sequential-backend step with zero collectives and zero output.
    outputs: Optional[tuple[_PlannedOutput, ...]]
    cross_rank_quant: bool = False


RawShardIter = Iterator[tuple[str, torch.Tensor, ShardSpec]]
ReplayFactory = Callable[[], RawShardIter]
ReplayCompiler = Callable[[tuple[int, ...]], ReplayFactory]


@dataclass(frozen=True, slots=True)
class _LocalExportPlan:
    quantizer: Optional[object]
    groups: tuple[ExportGroup, ...]
    steps: tuple[_PlannedGroup, ...]
    replay: ReplayFactory
    batched_cross_rank_recipes: dict[str, object]


def _fn_accepts_kwarg(fn, kwarg: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kwarg in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


class ShardSpecHFShardSource(HFShardSource):
    """Unified :class:`HFShardSource` over ``engine.get_per_tensor_param_shard()``.

    Covers FSDP2, VeOmni (FSDP2 + EP + HSDP), TorchTitan (FSDP2 + TP + EP + CP),
    and Megatron (TP + PP + CP + EP + ETP + DP) in a single planner, with optional
    Stage-1/2 block quantization via ``engine._rollout_weight_quantizer`` (for
    backends where ``engine.supports_sharded_p2p_quant`` is True) and optional
    backend-supplied ``replay_compiler`` for sparse steady-state materialization.
    """

    def __init__(
        self,
        engine,
        cast_fp32_to: Optional[torch.dtype] = torch.bfloat16,
        quantizer=None,
        replay_compiler: Optional[ReplayCompiler] = None,
    ) -> None:
        self.engine = engine
        self.cast_fp32_to = cast_fp32_to
        self._explicit_quantizer = quantizer
        self._replay_compiler = replay_compiler
        self.model_type = _engine_model_type(engine)
        self._plan: Optional[_LocalExportPlan] = None
        fn = engine.get_per_tensor_param_shard
        self._raw_accepts_with_indices = _fn_accepts_kwarg(fn, "with_indices")
        self._raw_accepts_meta_only = _fn_accepts_kwarg(fn, "meta_only")
        self._raw_accepts_keep_fp32 = _fn_accepts_kwarg(fn, "keep_fp32_for_quant")
        self._raw_accepts_omit_empty_experts = _fn_accepts_kwarg(fn, "omit_empty_experts")
        self._raw_accepts_publish_all_replicas = _fn_accepts_kwarg(fn, "publish_all_replicas")
        self._raw_accepts_dense_only = _fn_accepts_kwarg(fn, "dense_only")

    def _active_quantizer(self):
        q = (
            self._explicit_quantizer
            if self._explicit_quantizer is not None
            else getattr(self.engine, "_rollout_weight_quantizer", None)
        )
        if q is not None and not getattr(self.engine, "supports_sharded_p2p_quant", True):
            raise NotImplementedError(
                f"{type(self.engine).__name__} does not support low-precision sharded_p2p quantization; "
                "use MegatronEngine or VeOmniEngine for quantized sharded_p2p weight sync."
            )
        return q

    def invalidate_plan(self) -> None:
        """Clear cached cold plan so the next :meth:`plan` runs fresh discovery."""
        self._plan = None

    def _iter_raw(self, *, planning: bool, keep_fp32_for_quant: bool, dense_only: bool = False) -> RawShardIter:
        kwargs = {}
        if self._raw_accepts_with_indices:
            kwargs["with_indices"] = planning
        if self._raw_accepts_meta_only:
            kwargs["meta_only"] = planning
        if self._raw_accepts_keep_fp32:
            kwargs["keep_fp32_for_quant"] = keep_fp32_for_quant
        if self._raw_accepts_omit_empty_experts and not dense_only:
            kwargs["omit_empty_experts"] = True
        if self._raw_accepts_publish_all_replicas:
            kwargs["publish_all_replicas"] = True
        if dense_only and self._raw_accepts_dense_only:
            kwargs["dense_only"] = True
        gen, _meta = self.engine.get_per_tensor_param_shard(**kwargs)
        return gen

    @staticmethod
    def _quantize_item(
        quantizer,
        name: str,
        local_flat: torch.Tensor,
        spec: ShardSpec,
        *,
        meta_only: bool,
        recipe=None,
        use_cached_recipe: bool = False,
        precomputed_amax: Optional[torch.Tensor] = None,
    ) -> tuple[list[tuple[str, torch.Tensor, ShardSpec]], Optional[object], bool]:
        if quantizer is None:
            return [(name, local_flat, spec)], None, False

        if hasattr(quantizer, "recipe_for_shard"):
            from verl.workers.qat.sharded_quant import needs_cross_rank_quant, quantize_param_shard

            if not use_cached_recipe:
                recipe = quantizer.recipe_for_shard(name, tuple(int(d) for d in spec.full_shape), local_flat.dtype)
            if recipe is None:
                return [(name, local_flat, spec)], None, False
            cross_rank = needs_cross_rank_quant(spec, recipe) if meta_only else False
            return (
                quantize_param_shard(
                    name,
                    local_flat,
                    spec,
                    recipe,
                    meta_only=meta_only,
                    precomputed_amax=precomputed_amax,
                ),
                recipe,
                cross_rank,
            )

        qfn = quantizer.quantize_shards
        if meta_only and _fn_accepts_kwarg(qfn, "meta_only"):
            q_out = list(qfn([(name, local_flat, spec)], meta_only=True))
        else:
            q_out = list(qfn([(name, local_flat, spec)]))
        return q_out, None, False

    def plan(self, *, force_replan: bool = False) -> list[ExportGroup]:
        quantizer = self._active_quantizer()
        if force_replan or (self._plan is not None and self._plan.quantizer is not quantizer):
            self.invalidate_plan()
        if self._plan is not None:
            return list(self._plan.groups)

        raw_groups: list[
            tuple[
                str,
                Optional[object],
                bool,
                bool,
                list[tuple[str, ShardSpec, int | BlockPlacement | IndexedPlacement, bool, bool, torch.dtype]],
            ]
        ] = []
        seen_names: set[str] = set()
        local_ok_flags: list[bool] = []
        local_ok_names: list[str] = []

        raw_iter = self._iter_raw(planning=True, keep_fp32_for_quant=quantizer is not None)
        try:
            for name, local_flat, spec in raw_iter:
                if name in seen_names:
                    raise ValueError(f"ShardSpecHFShardSource: duplicate export group name {name!r}")
                seen_names.add(name)

                base_collective = bool(spec.collective_before)
                q_outputs, recipe, cross_rank_quant = self._quantize_item(
                    quantizer,
                    name,
                    local_flat,
                    spec,
                    meta_only=True,
                )

                items: list[
                    tuple[str, ShardSpec, int | BlockPlacement | IndexedPlacement, bool, bool, torch.dtype]
                ] = []
                for out_name, out_flat, out_spec in q_outputs:
                    place, contributes, dense = _derive_placement_no_pg(out_spec)
                    full_shape = tuple(int(x) for x in out_spec.full_shape)
                    wire_dt = _wire_dtype(
                        out_flat.dtype,
                        self.cast_fp32_to,
                        preserve_dtype=out_spec.preserve_dtype,
                    )
                    if dense:
                        lshape, goff = _box_of(place, full_shape)
                        local_can = (out_spec.to_hf_chunk is None) or _can_emit_local_converter(
                            out_name, out_spec, lshape, goff
                        )
                    else:
                        local_can = False
                    items.append((out_name, out_spec, place, contributes, local_can, wire_dt))
                    local_ok_flags.append(local_can)
                    local_ok_names.append(out_name)
                    del out_flat

                raw_groups.append((name, recipe, base_collective, cross_rank_quant, items))
                del local_flat
        finally:
            _close_iter(raw_iter)

        agreed_ok = _agree_bool_flags(local_ok_flags, names=local_ok_names)
        can_batch_cross_rank = self._raw_accepts_dense_only and hasattr(quantizer, "recipe_for_shard")
        batched_cross_rank_recipes: dict[str, object] = {}
        steps: list[_PlannedGroup] = []
        active_ordinals: list[int] = []
        active_groups: list[ExportGroup] = []
        has_compiler = self._replay_compiler is not None
        flag_idx = 0
        for ordinal, (src_name, recipe, base_collective, cross_rank_quant, items) in enumerate(raw_groups):
            n_items = len(items)
            item_flags = agreed_ok[flag_idx : flag_idx + n_items]
            flag_idx += n_items

            if cross_rank_quant and can_batch_cross_rank and recipe is not None:
                batched_cross_rank_recipes[src_name] = recipe
                group_cross_collective = False
            else:
                group_cross_collective = cross_rank_quant

            # Fast path for empty non-collective groups (e.g. non-owner PP/EP layers):
            # skip constructing _PlannedOutput and ExportGroup objects altogether.
            collective = base_collective or group_cross_collective or not all(item_flags)
            if not collective and not any(contributes for _, _, _, contributes, _, _ in items):
                if not has_compiler:
                    steps.append(_PlannedGroup(src_name=src_name, recipe=recipe, outputs=None))
                continue

            outputs: list[_PlannedOutput] = []
            group_metas: list[HFShardMeta] = []
            for (out_name, spec, place, contributes, local_can, wire_dt), can_local in zip(
                items, item_flags, strict=True
            ):
                full_shape = tuple(int(x) for x in spec.full_shape)
                if not can_local:
                    if not local_can:
                        logger.warning("%s: non-rectangular shard, exporting via gather fallback", out_name)
                    zero_off = (0,) * len(full_shape)
                    metas = (
                        _metas_for_box(out_name, spec, wire_dt, zero_off, full_shape, model_type=self.model_type)
                        if contributes
                        else ()
                    )
                else:
                    lshape, goff = _box_of(place, full_shape)
                    metas = (
                        _metas_for_box(out_name, spec, wire_dt, goff, lshape, model_type=self.model_type)
                        if contributes
                        else ()
                    )
                group_metas.extend(metas)
                outputs.append(_PlannedOutput(out_name, can_local, contributes, place, metas))

            if group_metas or collective:
                active_ordinals.append(ordinal)
                active_groups.append(ExportGroup(src_name=src_name, metas=tuple(group_metas), collective=collective))
                steps.append(
                    _PlannedGroup(
                        src_name=src_name,
                        recipe=recipe,
                        outputs=tuple(outputs),
                        cross_rank_quant=cross_rank_quant,
                    )
                )
            elif not has_compiler:
                steps.append(_PlannedGroup(src_name=src_name, recipe=recipe, outputs=None))

        if self._replay_compiler is not None:
            replay_factory = self._replay_compiler(tuple(active_ordinals))
        else:
            replay_factory = partial(self._iter_raw, planning=False, keep_fp32_for_quant=quantizer is not None)

        self._plan = _LocalExportPlan(
            quantizer=quantizer,
            groups=tuple(active_groups),
            steps=tuple(steps),
            replay=replay_factory,
            batched_cross_rank_recipes=batched_cross_rank_recipes,
        )
        return list(self._plan.groups)

    def iter_groups(self) -> Iterator[tuple[str, tuple[HFShard, ...]]]:
        quantizer = self._active_quantizer()
        plan = self._plan
        if plan is None or plan.quantizer is not quantizer:
            raise RuntimeError(
                "ShardSpecHFShardSource.iter_groups(): missing or stale export plan; "
                "call plan() collectively across all ranks before replay"
            )

        # Eagerly execute ONE batched all_reduce(MAX) across all Stage-2 cross-boundary FP8
        # dense shards before returning the generator so every trainer rank enters the single
        # collective in lockstep at the start of publish_stream() regardless of window layout.
        precomputed_amax: dict[str, torch.Tensor] = {}
        if plan.batched_cross_rank_recipes:
            from verl.workers.qat.sharded_quant import precompute_batched_cross_boundary_amax

            cross_items: list[tuple[str, torch.Tensor, ShardSpec, Any]] = []
            dense_iter = self._iter_raw(planning=False, keep_fp32_for_quant=quantizer is not None, dense_only=True)
            try:
                for name, local_flat, spec in dense_iter:
                    recipe = plan.batched_cross_rank_recipes.get(name)
                    if recipe is not None:
                        cross_items.append((name, local_flat, spec, recipe))
            finally:
                _close_iter(dense_iter)
            if cross_items:
                precomputed_amax = precompute_batched_cross_boundary_amax(cross_items)

        return self._iter_groups_gen(plan, quantizer, precomputed_amax)

    def _iter_groups_gen(
        self,
        plan: _LocalExportPlan,
        quantizer,
        precomputed_amax: dict[str, torch.Tensor],
    ) -> Iterator[tuple[str, tuple[HFShard, ...]]]:
        raw_iter = plan.replay()
        try:
            for pgroup, (name, local_flat, spec) in zip(plan.steps, raw_iter, strict=True):
                if name != pgroup.src_name:
                    raise RuntimeError(
                        f"ShardSpecHFShardSource: export order changed ({name!r} != {pgroup.src_name!r})"
                    )

                if pgroup.outputs is None:
                    continue

                q_outputs, _, _ = self._quantize_item(
                    quantizer,
                    name,
                    local_flat,
                    spec,
                    meta_only=False,
                    recipe=pgroup.recipe,
                    use_cached_recipe=True,
                    precomputed_amax=precomputed_amax.get(name),
                )

                group_shards: list[HFShard] = []
                for out_row, (out_name, out_flat, out_spec) in zip(pgroup.outputs, q_outputs, strict=True):
                    if out_name != out_row.name:
                        raise RuntimeError(
                            f"ShardSpecHFShardSource: quantized export order changed ({out_name!r} != {out_row.name!r})"
                        )
                    if not out_row.can_local:
                        full = _gather_full(out_flat, out_spec, out_row.place, out_row.contributes, self.cast_fp32_to)
                        if full is None:
                            continue
                        full_shape = tuple(int(x) for x in out_spec.full_shape)
                        zero_off = (0,) * len(full_shape)
                        group_shards.extend(
                            _emit_local(
                                out_name,
                                full.reshape(full_shape),
                                out_spec,
                                zero_off,
                                full_shape,
                                self.cast_fp32_to,
                                model_type=self.model_type,
                            )
                        )
                        continue

                    if not out_row.metas:
                        continue

                    if out_spec.to_hf_chunk is None and out_spec.hf_slots is None:
                        meta = out_row.metas[0]
                        view = _cast_tensor(
                            out_flat.reshape(meta.local_shape),
                            self.cast_fp32_to,
                            preserve_dtype=out_spec.preserve_dtype,
                        )
                        if tuple(out_spec.full_shape) != meta.global_shape or view.dtype != meta.dtype:
                            raise RuntimeError(
                                f"ShardSpecHFShardSource: export layout drifted for {meta.name!r} "
                                f"(shape {tuple(out_spec.full_shape)} vs {meta.global_shape}, "
                                f"dtype {view.dtype} vs {meta.dtype})"
                            )
                        group_shards.append((meta.name, view, meta))
                        continue

                    full_shape = tuple(int(d) for d in out_spec.full_shape)
                    lshape, goff = _box_of(out_row.place, full_shape)
                    group_shards.extend(
                        _emit_local(
                            out_name,
                            out_flat.reshape(lshape),
                            out_spec,
                            goff,
                            lshape,
                            self.cast_fp32_to,
                            model_type=self.model_type,
                        )
                    )
                yield pgroup.src_name, tuple(group_shards)
        finally:
            _close_iter(raw_iter)

    def iter_shards(self) -> Iterator[HFShard]:
        group_iter = self.iter_groups()
        try:
            for _gid, shards in group_iter:
                yield from shards
        finally:
            _close_iter(group_iter)
