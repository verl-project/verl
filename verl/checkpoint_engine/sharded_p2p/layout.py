# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Pure geometric layout planner for unified one-sided READ ``sharded_p2p``. No I/O here.

One geometric model serves both publication modes:

* **Snapshot mode** (``publish_mode="snapshot"``): each trainer packs its entire local shard into
  one :class:`SlabLayout` via :func:`build_slab_layout`.
* **Stream mode** (``publish_mode="stream"``): all trainers' ordered :class:`ExportGroup`s compile
  into a sequence of bounded :class:`StreamWindow`s via :func:`compile_stream_windows`, where each
  rank's window slab fits within ``bucket_size`` and collective-backed groups stay in lockstep.

In both modes, every rollout reader compiles bounded :class:`ReadBatch`es via
:func:`compile_read_batches`, guaranteeing that registered receive staging never exceeds
``max_batch_bytes`` regardless of M, N, TP, or model size.

Storage orientation (``canonical``, the default):
    A 2-D tensor rollout cuts on dim 1 (``o_proj``, ``down_proj``, etc.) or a 3-D stacked
    ``down_proj [E, H, I]`` is stored with its last two dims swapped, turning dim-1 / dim-2 TP
    cuts back into a single contiguous RDMA range for any TP width. Oversized tensors exceeding a
    slot or batch budget are split geometrically along outermost stored dimensions into normal
    :class:`Segment` boxes -- no byte-stream chunk reassembly is needed.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, field
from typing import Any, Container, Mapping, Optional, Sequence

import torch

from verl.workers.engine.hf_shard import Box, ExportGroup, HFShardMeta

from . import moe
from .moe import SKIP, WHOLE

__all__ = [
    "Box",
    "COLUMN_MAJOR_NAMES",
    "DEFAULT_ALIGN",
    "MODES",
    "PackItem",
    "ReadBatch",
    "ReadPlan",
    "SKIP",
    "Segment",
    "SegmentKey",
    "SlabLayout",
    "StreamWindow",
    "WHOLE",
    "active_publishers_for_layouts",
    "assign_duplicates",
    "assign_stream_duplicates",
    "box_ranges",
    "build_read_plan",
    "build_slab_layout",
    "coalesce",
    "compile_read_batches",
    "compile_stream_windows",
    "extract_tensor_metas",
    "intersect",
    "is_column_major",
    "slice_windows_for_rank",
    "split_box",
    "split_meta",
]

MODES = ("canonical", "raw")

DEFAULT_ALIGN = 256
"""Segments start on this boundary so any dtype view of a flat uint8 buffer is naturally aligned."""

SegmentKey = tuple[str, tuple[int, ...], tuple[int, ...]]
"""Exact identity ``(name, offset, shape)`` of a segment box for deduplication."""

COLUMN_MAJOR_NAMES = (
    r"\.o_proj\.",
    r"\.down_proj\.",
    r"\.wo\.",
    r"\.wo_b\.",
    r"\.w2\.",
    # GatedDeltaNet / Mamba mixers and CLIP-style vision attention
    r"\.out_proj\.",
    # Qwen-VL vision towers
    r"\.attn\.proj\.",
    r"\.linear_fc2\.",
    r"\.fc2\.",
    r"\.dense_4h_to_h\.",
)
"""HF tensor names rollout cuts on dim 1 under tensor parallelism (vLLM ``RowParallelLinear``).
A miss costs descriptors, never correctness: an unmatched dim-1 cut falls back to one range per row."""


def intersect(a: Box, b: Box) -> Optional[Box]:
    """Return the intersection of boxes ``a`` and ``b``, or ``None`` if disjoint."""
    offset: list[int] = []
    shape: list[int] = []
    for (a_off, a_len), (b_off, b_len) in zip(zip(*a, strict=True), zip(*b, strict=True), strict=True):
        start = max(a_off, b_off)
        stop = min(a_off + a_len, b_off + b_len)
        if stop <= start:
            return None
        offset.append(start)
        shape.append(stop - start)
    return tuple(offset), tuple(shape)


def box_ranges(container: Sequence[int], offset: Sequence[int], shape: Sequence[int], itemsize: int):
    """Yield ``(byte_offset, nbytes)`` runs of a dense box inside a C-contiguous container."""
    ndim = len(container)
    split = ndim
    while split > 0 and offset[split - 1] == 0 and shape[split - 1] == container[split - 1]:
        split -= 1
    run = max(split - 1, 0)
    chunk = math.prod(shape[run:]) * itemsize
    strides, stride = [0] * ndim, 1
    for d in range(ndim - 1, -1, -1):
        strides[d] = stride
        stride *= container[d]
    base = sum(offset[d] * strides[d] for d in range(ndim))
    for index in itertools.product(*[range(shape[d]) for d in range(run)]):
        start = base + sum(index[d] * strides[d] for d in range(run))
        yield start * itemsize, chunk


def coalesce(ranges: Sequence[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Merge ``(local, remote, nbytes)`` ranges that are directly adjacent at both ends."""
    out: list[tuple[int, int, int]] = []
    for local, remote, nbytes in ranges:
        if nbytes == 0:
            continue
        if out and out[-1][1] + out[-1][2] == remote and out[-1][0] + out[-1][2] == local:
            prev_local, prev_remote, prev_nbytes = out[-1]
            out[-1] = (prev_local, prev_remote, prev_nbytes + nbytes)
        else:
            out.append((local, remote, nbytes))
    return out


def is_column_major(name: str, shape: Sequence[int], patterns: Sequence[str] = COLUMN_MAJOR_NAMES) -> bool:
    """Whether ``canonical`` stores this tensor with its last two dims swapped."""
    if len(shape) == 3:
        kind = moe.stacked_kind(name)
        return kind is not None and kind[1] == "down_proj"
    return len(shape) == 2 and any(re.search(pattern, name) for pattern in patterns)


def _swap(dims: Sequence[int]) -> tuple[int, ...]:
    dims = tuple(dims)
    return dims[:-2] + (dims[-1], dims[-2])


def _aligned(offset: int, align: int) -> int:
    if align <= 1:
        return offset
    return (offset + align - 1) // align * align


def split_box(
    offset: Sequence[int],
    shape: Sequence[int],
    itemsize: int,
    max_bytes: int,
    *,
    transposed: bool = False,
) -> list[Box]:
    """Split a box geometrically along outermost stored dimensions so every piece is ``<= max_bytes``.

    Every returned sub-box is a valid dense box AND contiguous in the stored orientation, requiring
    no byte-stream chunk reassembly.
    """
    off = tuple(int(x) for x in offset)
    shp = tuple(int(x) for x in shape)
    total_bytes = math.prod(shp) * itemsize
    if total_bytes <= max_bytes:
        return [(off, shp)]
    if max_bytes < itemsize:
        raise ValueError(f"max_bytes ({max_bytes}) is smaller than element itemsize ({itemsize})")
    if len(shp) == 0:
        raise ValueError(f"0-D scalar ({itemsize} B) exceeds max_bytes ({max_bytes})")

    # Operate in stored-dimension order so every split produces contiguous slices in stored memory.
    stored_off = _swap(off) if transposed else off
    stored_shp = _swap(shp) if transposed else shp
    ndim = len(stored_shp)

    result: list[Box] = []

    def _recurse(dim: int, cur_off: list[int], cur_shp: list[int]) -> None:
        inner_bytes = math.prod(cur_shp[dim + 1 :]) * itemsize
        dim_len = cur_shp[dim]
        if inner_bytes <= max_bytes:
            step = max(1, max_bytes // inner_bytes)
            for pos in range(0, dim_len, step):
                take = min(step, dim_len - pos)
                sub_off = tuple(cur_off[:dim] + [cur_off[dim] + pos] + cur_off[dim + 1 :])
                sub_shp = tuple(cur_shp[:dim] + [take] + cur_shp[dim + 1 :])
                if transposed:
                    result.append((_swap(sub_off), _swap(sub_shp)))
                else:
                    result.append((sub_off, sub_shp))
            return
        if dim + 1 >= ndim:
            raise ValueError(f"Cannot split shape {shp} (itemsize={itemsize}) into <= {max_bytes} bytes")
        next_shp = list(cur_shp)
        next_shp[dim] = 1
        for pos in range(dim_len):
            next_off = list(cur_off)
            next_off[dim] = cur_off[dim] + pos
            _recurse(dim + 1, next_off, next_shp)

    _recurse(0, list(stored_off), list(stored_shp))
    return result


def split_meta(
    meta: HFShardMeta,
    max_bytes: int,
    *,
    transposed: bool = False,
) -> list[HFShardMeta]:
    """Split an oversized :class:`HFShardMeta` geometrically along outermost stored dims."""
    boxes = split_box(meta.offset, meta.local_shape, meta.dtype.itemsize, max_bytes, transposed=transposed)
    if len(boxes) == 1:
        return [meta]
    return [
        HFShardMeta(
            name=meta.name,
            global_shape=tuple(meta.global_shape),
            dtype=meta.dtype,
            offset=sub_off,
            local_shape=sub_shp,
            preserve_fused=meta.preserve_fused,
        )
        for sub_off, sub_shp in boxes
    ]


@dataclass(frozen=True, slots=True)
class Segment:
    """A dense box of one tensor lying contiguously inside a flat uint8 buffer.

    ``offset`` and ``shape`` are always in the tensor's row-major coordinates; ``transposed``
    indicates the bytes are stored with the last two dims swapped.
    """

    name: str
    global_shape: tuple[int, ...]
    dtype: torch.dtype
    offset: tuple[int, ...]
    shape: tuple[int, ...]
    start: int
    """Byte offset of this box in the publisher slab or reader receive buffer."""
    transposed: bool = False
    unstack_moe: bool = True
    """When False, keep 3-D stacked MoE segments fused (e.g. ``gpt_oss`` or unsplit ``gate_up_proj``)."""

    @property
    def key(self) -> SegmentKey:
        return (self.name, self.offset, self.shape)

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize

    @property
    def stored_shape(self) -> tuple[int, ...]:
        return _swap(self.shape) if self.transposed else self.shape

    def view(self, buffer: torch.Tensor) -> torch.Tensor:
        """Return a view in the buffer's stored orientation."""
        flat = buffer[self.start : self.start + self.nbytes]
        return flat.view(self.dtype).view(self.stored_shape)

    def tensor(self, buffer: torch.Tensor) -> torch.Tensor:
        """Return a view in the tensor's row-major orientation (strided when transposed)."""
        view = self.view(buffer)
        return view.transpose(-1, -2) if self.transposed else view

    def unstack(self) -> list[Segment]:
        """Expand a stacked expert segment into one segment per row with zero byte movement."""
        if not self.unstack_moe or not moe.is_stacked(self.name, self.global_shape):
            return [self]
        row_bytes = math.prod(self.shape[1:]) * self.dtype.itemsize
        return [
            Segment(
                name=name,
                global_shape=self.global_shape[1:],
                dtype=self.dtype,
                offset=offset,
                shape=shape,
                start=self.start + row * row_bytes,
                transposed=self.transposed,
                unstack_moe=False,
            )
            for row, (name, (offset, shape)) in enumerate(moe.unstack(self.name, self.offset, self.shape))
        ]


@dataclass(frozen=True, slots=True)
class SlabLayout:
    """One publisher's slab (either a full snapshot slab or a single stream window slot)."""

    mode: str
    total_bytes: int
    segments: tuple[Segment, ...]


def _should_unstack_moe(meta: HFShardMeta, *, did_split_gate_up: bool) -> bool:
    """Whether a 3-D stacked MoE wire segment may be unstacked into per-expert 2-D tensors."""
    if meta.preserve_fused:
        return False
    if moe.is_stacked(meta.name, meta.global_shape):
        kind = moe.stacked_kind(meta.name)
        if kind is not None and kind[1] == "gate_up_proj" and not did_split_gate_up:
            return False
    return True


def _place(meta: HFShardMeta, start: int, transposed: bool, *, unstack_moe: bool = True) -> Segment:
    return Segment(
        name=meta.name,
        global_shape=tuple(int(d) for d in meta.global_shape),
        dtype=meta.dtype,
        offset=tuple(int(x) for x in meta.offset),
        shape=tuple(int(x) for x in meta.local_shape),
        start=start,
        transposed=transposed,
        unstack_moe=unstack_moe,
    )


def build_slab_layout(
    metas: Sequence[HFShardMeta],
    mode: str = "canonical",
    align: int = DEFAULT_ALIGN,
    column_major_names: Sequence[str] = COLUMN_MAJOR_NAMES,
    *,
    apply_split_gate_up: bool = True,
) -> SlabLayout:
    """Lay out one publisher's slab from its ordered local :class:`HFShardMeta`s."""
    if mode not in MODES:
        raise ValueError(f"Unknown slab mode {mode!r}, expected one of {MODES}")

    segments: list[Segment] = []
    offset = 0
    for meta in metas:
        split_gu = moe.split_gate_up(meta) if apply_split_gate_up else None
        did_sgu = split_gu is not None
        wire_meta = split_gu if did_sgu else meta
        if wire_meta.numel == 0:
            continue
        unstack_moe = _should_unstack_moe(wire_meta, did_split_gate_up=did_sgu)
        transposed = (
            mode == "canonical"
            and (unstack_moe or len(wire_meta.global_shape) != 3)
            and is_column_major(wire_meta.name, wire_meta.global_shape, column_major_names)
        )
        seg = _place(wire_meta, _aligned(offset, align), transposed, unstack_moe=unstack_moe)
        segments.append(seg)
        offset = seg.start + seg.nbytes
    return SlabLayout(mode=mode, total_bytes=offset, segments=tuple(segments))


@dataclass(frozen=True, slots=True)
class PackItem:
    """Instruction telling a trainer how to pack one segment into a :class:`StreamWindow` slot."""

    group_id: str
    name: str
    source_offset: tuple[int, ...]
    """Original ``HFShardMeta.offset`` yielded by ``HFShardSource.iter_group`` (pre-split)."""
    sub_offset: tuple[int, ...]
    """Slice offset inside the yielded local tensor (after ``split_gate_up`` if enabled)."""
    sub_shape: tuple[int, ...]
    """Slice shape inside the yielded local tensor."""
    segment: Segment
    """Target segment inside this window's ``SlabLayout``."""
    split_gate_up: bool = False
    """Whether to view ``[E, 2I, H]`` as ``[2E, I, H]`` before slicing."""


@dataclass(frozen=True, slots=True)
class StreamWindow:
    """One logical streaming step across all trainer ranks.

    Every rank's ``SlabLayout`` fits within ``bucket_size``, and every collective ``ExportGroup``
    is scheduled in the exact same window across all ranks that participate in it.
    """

    window_id: int
    layouts: tuple[SlabLayout, ...]
    pack_items: tuple[tuple[PackItem, ...], ...]
    advance_groups: tuple[tuple[str, ...], ...] = ()
    """Per-rank ordered ``group_id`` heads admitted in this window (including empty collective groups)."""


@dataclass(slots=True)
class _GroupPiece:
    """One window-sized packable unit belonging to an ``ExportGroup``."""

    group_id: str
    collective: bool
    items: tuple[tuple[str, tuple[int, ...], tuple[int, ...], tuple[int, ...], HFShardMeta, bool, bool, bool], ...]
    """Tuples of ``(orig_name, orig_offset, sub_offset, sub_shape, wire_meta, transposed, did_sgu, unstack_moe)``."""
    packed_bytes: int = 0
    """Exact aligned span when placed starting at an ``align``-aligned cursor (O(1) fit check)."""

    def fits(self, cursor: int, bucket_size: int, align: int) -> bool:
        if not self.items:
            return True
        return _aligned(cursor, align) + self.packed_bytes <= bucket_size


def _expand_group_to_pieces(
    group: ExportGroup,
    bucket_size: int,
    mode: str,
    align: int,
    column_major_names: Sequence[str],
) -> list[_GroupPiece]:
    """Break an ``ExportGroup`` into one or more window-sized ``_GroupPiece``s.

    Normally an entire group becomes 1 piece. If the group's metas exceed ``bucket_size`` (either
    individually or in aggregate), metas are split geometrically and grouped into consecutive
    window-sized pieces so each piece strictly fits within ``bucket_size``.
    """
    entries: list[tuple[str, tuple[int, ...], tuple[int, ...], tuple[int, ...], HFShardMeta, bool, bool, bool]] = []
    for meta in group.metas:
        if meta.numel == 0:
            continue
        split_gu = moe.split_gate_up(meta)
        did_sgu = split_gu is not None
        wire_meta = split_gu if did_sgu else meta
        unstack_moe = _should_unstack_moe(wire_meta, did_split_gate_up=did_sgu)
        transposed = (
            mode == "canonical"
            and (unstack_moe or len(wire_meta.global_shape) != 3)
            and is_column_major(wire_meta.name, wire_meta.global_shape, column_major_names)
        )
        for sub_meta in split_meta(wire_meta, bucket_size, transposed=transposed):
            sub_off = tuple(s - w for s, w in zip(sub_meta.offset, wire_meta.offset, strict=True))
            entries.append(
                (
                    meta.name,
                    tuple(int(x) for x in meta.offset),
                    sub_off,
                    tuple(int(x) for x in sub_meta.local_shape),
                    sub_meta,
                    transposed,
                    did_sgu,
                    unstack_moe,
                )
            )
    if not entries:
        # Empty collective groups (e.g. non-contributing ETP ranks) MUST still be scheduled in
        # lockstep with contributing ranks so every participant enters the collective together.
        return [_GroupPiece(group.src_name, True, (), 0)] if group.collective else []

    pieces: list[_GroupPiece] = []
    cur: list[tuple[str, tuple[int, ...], tuple[int, ...], tuple[int, ...], HFShardMeta, bool, bool, bool]] = []
    pos = 0
    for entry in entries:
        nbytes = entry[4].nbytes
        next_pos = _aligned(pos, align) + nbytes
        if cur and next_pos > bucket_size:
            pieces.append(_GroupPiece(group.src_name, group.collective, tuple(cur), pos))
            cur = [entry]
            pos = nbytes
        else:
            cur.append(entry)
            pos = next_pos
    if cur:
        pieces.append(_GroupPiece(group.src_name, group.collective, tuple(cur), pos))
    return pieces


def compile_stream_windows(
    all_rank_groups: Sequence[Sequence[ExportGroup]],
    bucket_size: int,
    mode: str = "canonical",
    align: int = DEFAULT_ALIGN,
    column_major_names: Sequence[str] = COLUMN_MAJOR_NAMES,
) -> tuple[StreamWindow, ...]:
    """Compile all trainers' ordered :class:`ExportGroup`s into lockstep :class:`StreamWindow`s.

    Guarantees:
    1. Every rank's slab in every window has ``total_bytes <= bucket_size``.
    2. For any ``collective=True`` group, the first piece (which triggers ``iter_group``) is
       admitted in the **exact same window** on every rank that owns that ``group_id``, preventing
       ring-backpressure collective deadlocks (e.g. Megatron ETP ``all_gather_into_tensor``).
    3. Raises ``ValueError`` if collective groups have an inconsistent cyclic ordering across ranks.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown slab mode {mode!r}, expected one of {MODES}")
    if bucket_size <= 0:
        raise ValueError(f"bucket_size must be positive, got {bucket_size}")

    num_ranks = len(all_rank_groups)
    # Per rank: ordered list of (piece, is_group_head).
    queues: list[list[tuple[_GroupPiece, bool]]] = []
    # Map collective group_id -> sorted tuple of participating ranks.
    collective_owner_lists: dict[str, list[int]] = {}
    for rank, groups in enumerate(all_rank_groups):
        rank_q: list[tuple[_GroupPiece, bool]] = []
        for group in groups:
            pieces = _expand_group_to_pieces(group, bucket_size, mode, align, column_major_names)
            for idx, piece in enumerate(pieces):
                rank_q.append((piece, idx == 0))
                if group.collective and idx == 0:
                    collective_owner_lists.setdefault(group.src_name, []).append(rank)
        queues.append(rank_q)

    collective_owners: dict[str, tuple[int, ...]] = {
        gid: tuple(owners) for gid, owners in collective_owner_lists.items()
    }
    pos = [0] * num_ranks
    q_lens = [len(q) for q in queues]
    remaining_ranks = {r for r in range(num_ranks) if q_lens[r] > 0}
    windows: list[StreamWindow] = []

    # Incremental tracking of collective heads currently at the front of each rank's queue.
    ready_count: dict[str, int] = {}
    fully_ready: set[str] = set()

    def _on_head_entered(rank: int) -> None:
        p = pos[rank]
        if p >= q_lens[rank]:
            remaining_ranks.discard(rank)
            return
        piece, is_head = queues[rank][p]
        if piece.collective and is_head:
            gid = piece.group_id
            cnt = ready_count.get(gid, 0) + 1
            ready_count[gid] = cnt
            if cnt == len(collective_owners[gid]):
                fully_ready.add(gid)

    for r in list(remaining_ranks):
        _on_head_entered(r)

    def _admit(
        rank: int,
        piece: _GroupPiece,
        is_head: bool,
        cursors: list[int],
        win_segs: list[list[Segment]],
        win_packs: list[list[PackItem]],
        win_adv: list[list[str]],
    ) -> None:
        if is_head:
            win_adv[rank].append(piece.group_id)
        cur = cursors[rank]
        for orig_name, orig_off, sub_off, sub_shp, wire_meta, transposed, did_sgu, unstack_moe in piece.items:
            seg = _place(wire_meta, _aligned(cur, align), transposed, unstack_moe=unstack_moe)
            win_segs[rank].append(seg)
            win_packs[rank].append(
                PackItem(
                    group_id=piece.group_id,
                    name=orig_name,
                    source_offset=orig_off,
                    sub_offset=sub_off,
                    sub_shape=sub_shp,
                    segment=seg,
                    split_gate_up=did_sgu,
                )
            )
            cur = seg.start + seg.nbytes
        cursors[rank] = cur
        pos[rank] += 1
        _on_head_entered(rank)

    while remaining_ranks:
        cursors = [0] * num_ranks
        win_segs: list[list[Segment]] = [[] for _ in range(num_ranks)]
        win_packs: list[list[PackItem]] = [[] for _ in range(num_ranks)]
        win_adv: list[list[str]] = [[] for _ in range(num_ranks)]
        admitted_any = False

        # Track ranks whose non-collective head might still advance in this window.
        active_non_coll = set(remaining_ranks)

        # Greedily fill this window while respecting collective lockstep.
        while True:
            progressed = False
            # 1. Admit any ready non-collective piece (or non-head continuation piece of a split group).
            if active_non_coll:
                next_check: list[int] = list(active_non_coll)
                active_non_coll.clear()
                for r in next_check:
                    q_r = queues[r]
                    q_len = q_lens[r]
                    while pos[r] < q_len:
                        piece, is_head = q_r[pos[r]]
                        if piece.collective and is_head:
                            break
                        if not piece.fits(cursors[r], bucket_size, align):
                            break
                        _admit(r, piece, is_head, cursors, win_segs, win_packs, win_adv)
                        admitted_any = True
                        progressed = True

            # 2. Admit collective heads ready on ALL participating ranks simultaneously.
            if fully_ready:
                for gid in sorted(fully_ready):
                    owners = collective_owners[gid]
                    if all(queues[r][pos[r]][0].fits(cursors[r], bucket_size, align) for r in owners):
                        fully_ready.discard(gid)
                        ready_count.pop(gid, None)
                        for r in owners:
                            piece, is_head = queues[r][pos[r]]
                            _admit(r, piece, is_head, cursors, win_segs, win_packs, win_adv)
                            if r in remaining_ranks:
                                active_non_coll.add(r)
                        admitted_any = True
                        progressed = True

            if not progressed:
                break

        if not admitted_any:
            stuck = {r: queues[r][pos[r]][0].group_id for r in sorted(remaining_ranks)}
            raise ValueError(
                f"Collective ExportGroup ordering cycle detected at window {len(windows)}; blocked rank heads: {stuck}"
            )

        windows.append(
            StreamWindow(
                window_id=len(windows),
                layouts=tuple(
                    SlabLayout(mode=mode, total_bytes=cursors[r], segments=tuple(win_segs[r])) for r in range(num_ranks)
                ),
                pack_items=tuple(tuple(win_packs[r]) for r in range(num_ranks)),
                advance_groups=tuple(tuple(win_adv[r]) for r in range(num_ranks)),
            )
        )

    return tuple(windows)


def _expand_segment_metas(layouts_iter) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Collect global ``{name: (shape, dtype)}``, expanding only ``unstack_moe=True`` segments."""
    expandable: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
    preserved: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
    for layout in layouts_iter:
        for seg in layout.segments:
            if seg.unstack_moe:
                expandable.setdefault(seg.name, (seg.global_shape, seg.dtype))
            else:
                preserved.setdefault(seg.name, (seg.global_shape, seg.dtype))
    out = moe.expand_metas(expandable)
    out.update(preserved)
    return out


def extract_tensor_metas(windows: Sequence[StreamWindow]) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Collect global ``{name: (global_shape, dtype)}`` across all windows (expanded for stacked MoE)."""
    return _expand_segment_metas(layout for w in windows for layout in w.layouts)


def slice_windows_for_rank(windows: Sequence[StreamWindow], rank: int) -> tuple[StreamWindow, ...]:
    """Slice ``windows`` down to trainer ``rank``'s own ``SlabLayout`` and ``PackItem``s."""
    return tuple(
        StreamWindow(
            window_id=w.window_id,
            layouts=(w.layouts[rank],),
            pack_items=(w.pack_items[rank],),
            advance_groups=(w.advance_groups[rank],) if w.advance_groups else (),
        )
        for w in windows
    )


def _normalize_want_boxes(
    segment: Segment,
    boxes: Optional[Mapping[str, Any]],
) -> list[Box]:
    """Return all non-empty clipped boxes of ``segment`` requested by ``boxes``."""
    seg_box: Box = (segment.offset, segment.shape)
    if boxes is None:
        return [seg_box]

    want = boxes.get(segment.name, WHOLE)
    if want is WHOLE and segment.unstack_moe and moe.is_stacked(segment.name, segment.global_shape):
        want = moe.stacked_boxes(segment.name, segment.global_shape, boxes)
    if want is WHOLE:
        return [seg_box]
    if want is SKIP:
        return []

    # Accept either a single Box `(offset, shape)` or a sequence of Boxes `(box0, box1, ...)`.
    if (
        isinstance(want, tuple)
        and len(want) == 2
        and isinstance(want[0], Sequence)
        and isinstance(want[1], Sequence)
        and (len(want[0]) == 0 or isinstance(want[0][0], int))
    ):
        candidates: Sequence[Box] = ((tuple(int(x) for x in want[0]), tuple(int(x) for x in want[1])),)
    else:
        candidates = tuple((tuple(int(x) for x in b[0]), tuple(int(x) for x in b[1])) for b in want)

    out: list[Box] = []
    seen: set[Box] = set()
    for cand in candidates:
        clipped = intersect(cand, seg_box)
        if clipped is not None and clipped not in seen:
            seen.add(clipped)
            out.append(clipped)
    return out


def _stored(segment: Segment, want: Box) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """``(container, offset, shape)`` of ``want`` in the segment's stored orientation."""
    inner = tuple(w - s for w, s in zip(want[0], segment.offset, strict=True))
    if not segment.transposed:
        return segment.shape, inner, tuple(want[1])
    return _swap(segment.shape), _swap(inner), _swap(want[1])


@dataclass
class ReadPlan:
    """What one reader reads out of one publisher within a single receive batch."""

    publisher: int
    ranges: list[tuple[int, int, int]] = field(default_factory=list)
    """``(local_offset, remote_offset, nbytes)`` passed directly to ``P2PEngine.read_ranges``."""
    segments: list[Segment] = field(default_factory=list)
    """Boxes brought in by this read, with ``start`` relative to the reader's receive buffer."""

    @property
    def nbytes(self) -> int:
        return sum(n for _local, _remote, n in self.ranges)


@dataclass(frozen=True, slots=True)
class ReadBatch:
    """One bounded receive batch across publishers, strictly fitting in ``max_batch_bytes``."""

    total_bytes: int
    plans: tuple[ReadPlan, ...]


def _assign_replica_affinity_skips(
    holders: Mapping[SegmentKey, list[int]],
    num_publishers: int,
    reader: int,
    *,
    num_readers: Optional[int] = None,
    local_publishers: Optional[tuple[Container[int], Container[int]]] = None,
) -> list[set[SegmentKey]]:
    """Domain-aligned replica-affinity deduplication: pin each reader to one trainer replica.

    Processes smaller-fanout duplicated owner sets first (e.g. HSDP ``dp_replicate`` groups of
    size ``R``) so ``affinity_pubs`` records the exact trainer replica chosen for ``reader``.
    When ``num_readers`` is supplied (Phase #3.1 domain alignment), uses contiguous block
    partitioning ``owners[(reader * len(owners)) // num_readers]`` so contiguous rollout blocks
    map 1:1 onto ``Trainer DP-x`` instead of ``R x R`` modulo interleaving, while preferring
    same-device/same-node publishers for intra-group replicated tensors (norms/routers/scales).
    When ``num_readers`` is ``None``, preserves legacy ``owners[reader % len(owners)]`` behavior.
    """
    skips: list[set[SegmentKey]] = [set() for _ in range(num_publishers)]
    dup_items = [(seg_key, owners) for seg_key, owners in holders.items() if len(owners) >= 2]
    if not dup_items:
        return skips

    dup_items.sort(key=lambda item: len(item[1]))
    same_dev_pubs, same_node_pubs = local_publishers if local_publishers is not None else ((), ())
    use_block = num_readers is not None and num_readers > 0
    affinity_pubs: set[int] = set()
    # Cache chosen keeper per distinct owner-tuple to stay O(num_unique_owner_sets) in Python.
    chosen_by_owners: dict[tuple[int, ...], int] = {}
    for seg_key, owners in dup_items:
        ot = tuple(owners)
        keep = chosen_by_owners.get(ot)
        if keep is None:
            preferred = [o for o in owners if o in affinity_pubs]
            if use_block:
                assert num_readers is not None
                block_idx = min((reader * len(owners)) // num_readers, len(owners) - 1)
                block_cand = owners[block_idx]
                if preferred:
                    # When all affinity publishers own this tensor (e.g. full-world replicated
                    # norms/routers), prefer exact same-device IPC inside the reader's DP domain
                    # without adding any extra peer.
                    if len(preferred) == len(affinity_pubs):
                        dev_hits = [o for o in preferred if o in same_dev_pubs]
                        if dev_hits:
                            keep = dev_hits[reader % len(dev_hits)]
                        elif block_cand in affinity_pubs:
                            keep = block_cand
                        else:
                            node_hits = [o for o in preferred if o in same_node_pubs]
                            keep = (
                                node_hits[reader % len(node_hits)] if node_hits else preferred[reader % len(preferred)]
                            )
                    elif block_cand in affinity_pubs:
                        keep = block_cand
                    else:
                        dev_hits = [o for o in preferred if o in same_dev_pubs]
                        if dev_hits:
                            keep = dev_hits[reader % len(dev_hits)]
                        else:
                            node_hits = [o for o in preferred if o in same_node_pubs]
                            keep = (
                                node_hits[reader % len(node_hits)] if node_hits else preferred[reader % len(preferred)]
                            )
                else:
                    keep = block_cand
            else:
                if preferred:
                    keep = preferred[reader % len(preferred)]
                else:
                    keep = owners[reader % len(owners)]
            affinity_pubs.add(keep)
            chosen_by_owners[ot] = keep
        for owner in owners:
            if owner != keep:
                skips[owner].add(seg_key)
    return skips


def assign_duplicates(
    layouts: Sequence[SlabLayout],
    reader: int = 0,
    *,
    num_readers: Optional[int] = None,
    local_publishers: Optional[tuple[Container[int], Container[int]]] = None,
) -> list[set[SegmentKey]]:
    """Per publisher, the exact ``(name, offset, shape)`` keys a reader skips as duplicates.

    Uses domain-aligned replica-affinity owner pinning so readers stay within a single HSDP / DP
    replica (``O(dp_shard)`` peers instead of ``O(N_trainer)``) while evenly load-balancing
    readers across all replicas. Keying by exact ``(name, offset, shape)`` ensures a publisher
    holding both a duplicated box and a unique box of the same tensor never drops the unique box.
    """
    holders: dict[SegmentKey, list[int]] = {}
    for index, layout in enumerate(layouts):
        for segment in layout.segments:
            holders.setdefault(segment.key, []).append(index)
    return _assign_replica_affinity_skips(
        holders,
        len(layouts),
        reader,
        num_readers=num_readers,
        local_publishers=local_publishers,
    )


def assign_stream_duplicates(
    windows: Sequence[StreamWindow],
    reader: int = 0,
    *,
    num_readers: Optional[int] = None,
    local_publishers: Optional[tuple[Container[int], Container[int]]] = None,
) -> list[set[SegmentKey]]:
    """Global domain-aligned replica-affinity deduplication across all :class:`StreamWindow`s.

    Ensures a replicated box placed in different windows on different trainers is still read
    exactly once per reader, keeps each reader pinned to one trainer replica, and balances
    readers uniformly across all replicas.
    """
    if not windows:
        return []
    num_publishers = len(windows[0].layouts)
    holders: dict[SegmentKey, list[int]] = {}
    for window in windows:
        for pub, layout in enumerate(window.layouts):
            for segment in layout.segments:
                owners = holders.setdefault(segment.key, [])
                if not owners or owners[-1] != pub:
                    if pub not in owners:
                        owners.append(pub)
    return _assign_replica_affinity_skips(
        holders,
        num_publishers,
        reader,
        num_readers=num_readers,
        local_publishers=local_publishers,
    )


def active_publishers_for_layouts(
    window_layouts: Sequence[tuple[int, Sequence[SlabLayout]]],
    *,
    reader: int = 0,
    num_readers: Optional[int] = None,
    local_publishers: Optional[tuple[Container[int], Container[int]]] = None,
    boxes: Optional[Mapping[str, Any]] = None,
) -> list[int]:
    """Return sorted publisher ranks from which ``reader`` pulls at least one byte across all windows."""
    if not window_layouts:
        return []
    dummy_windows = [
        StreamWindow(window_id=wid, layouts=tuple(layouts), pack_items=tuple(() for _ in layouts))
        for wid, layouts in window_layouts
    ]
    skips = assign_stream_duplicates(
        dummy_windows,
        reader=reader,
        num_readers=num_readers,
        local_publishers=local_publishers,
    )
    num_pubs = len(window_layouts[0][1])
    active: list[int] = []
    for pub in range(num_pubs):
        pub_skip = skips[pub]
        found = False
        for _wid, layouts in window_layouts:
            if pub >= len(layouts):
                continue
            for seg in layouts[pub].segments:
                if seg.key in pub_skip or seg.name in pub_skip:
                    continue
                if boxes is None or _normalize_want_boxes(seg, boxes):
                    found = True
                    break
            if found:
                break
        if found:
            active.append(pub)
    return active


def _is_whole_segment(segment: Segment, boxes: Optional[Mapping[str, Any]]) -> bool:
    """True when ``segment`` requires cross-publisher whole-tensor reassembly on the reader."""
    if boxes is None:
        return True
    want = boxes.get(segment.name, WHOLE)
    if want is WHOLE and segment.unstack_moe and moe.is_stacked(segment.name, segment.global_shape):
        want = moe.stacked_boxes(segment.name, segment.global_shape, boxes)
    return want is WHOLE


def build_read_plan(
    layout: SlabLayout,
    publisher: int,
    boxes: Optional[Mapping[str, Any]],
    local_start: int = 0,
    align: int = DEFAULT_ALIGN,
    skip: Container[SegmentKey] = (),
) -> ReadPlan:
    """Build the unbounded :class:`ReadPlan` a reader issues against ``publisher``.

    Adjacent ranges are coalesced both within a segment and across consecutive segments of the
    same publisher.
    """
    plan = ReadPlan(publisher=publisher)
    cursor = _aligned(local_start, align)
    raw_ranges: list[tuple[int, int, int]] = []
    for segment in layout.segments:
        if segment.key in skip or segment.name in skip:
            continue
        for want in _normalize_want_boxes(segment, boxes):
            container, inner, shape = _stored(segment, want)
            local = cursor
            for start, nbytes in box_ranges(container, inner, shape, segment.dtype.itemsize):
                raw_ranges.append((local, segment.start + start, nbytes))
                local += nbytes
            plan.segments.append(
                Segment(
                    name=segment.name,
                    global_shape=segment.global_shape,
                    dtype=segment.dtype,
                    offset=tuple(want[0]),
                    shape=tuple(want[1]),
                    start=cursor,
                    transposed=segment.transposed,
                    unstack_moe=segment.unstack_moe,
                )
            )
            cursor = _aligned(local, align)
    plan.ranges = coalesce(raw_ranges)
    return plan


def compile_read_batches(
    layouts: Sequence[SlabLayout],
    boxes: Optional[Mapping[str, Any]],
    max_batch_bytes: int,
    *,
    reader: int = 0,
    num_readers: Optional[int] = None,
    local_publishers: Optional[tuple[Container[int], Container[int]]] = None,
    align: int = DEFAULT_ALIGN,
    skips: Optional[Sequence[Container[SegmentKey]]] = None,
) -> list[ReadBatch]:
    """Compile reader pulls across ``layouts`` into bounded :class:`ReadBatch`es ``<= max_batch_bytes``.

    Used identically by both ``stream`` mode (per window) and ``snapshot`` mode (full slabs).
    Any single wanted box larger than ``max_batch_bytes`` is split geometrically along outermost
    stored dimensions, so every batch strictly respects ``batch.total_bytes <= max_batch_bytes``.

    When multiple publishers exist, ``Whole`` segments (which require cross-publisher staging on
    the reader) are ordered tensor-major across publishers in deterministic first-seen order so
    each tensor finishes and frees its staging buffer before the next begins, bounding staging
    memory to O(1 tensor) while keeping scatter segments publisher-major for range coalescing.
    """
    if max_batch_bytes <= 0:
        raise ValueError(f"max_batch_bytes must be positive, got {max_batch_bytes}")

    resolved_skips = (
        assign_duplicates(layouts, reader=reader, num_readers=num_readers, local_publishers=local_publishers)
        if skips is None
        else skips
    )
    batches: list[ReadBatch] = []
    cur_plans: dict[int, ReadPlan] = {}
    cur_raw_ranges: dict[int, list[tuple[int, int, int]]] = {}
    cursor = 0

    def _flush() -> None:
        nonlocal cur_plans, cur_raw_ranges, cursor
        if not cur_plans:
            return
        plans: list[ReadPlan] = []
        for pub, plan in cur_plans.items():
            plan.ranges = coalesce(cur_raw_ranges[pub])
            plans.append(plan)
        batches.append(ReadBatch(total_bytes=cursor, plans=tuple(plans)))
        cur_plans = {}
        cur_raw_ranges = {}
        cursor = 0

    n_pubs = len(layouts)
    shift = reader % n_pubs if n_pubs > 0 else 0
    if n_pubs <= 1:
        ordered_entries: list[tuple[int, Segment]] = [
            (publisher, segment)
            for publisher, layout in enumerate(layouts)
            for segment in layout.segments
            if segment.key not in resolved_skips[publisher]
        ]
    else:
        scatter_entries: list[tuple[int, Segment]] = []
        whole_by_name: dict[str, list[tuple[int, Segment]]] = {}
        # Establish canonical tensor order across ALL layouts before applying per-reader skips so
        # every TP reader completes Whole tensors in the exact same deterministic order.
        for publisher, layout in enumerate(layouts):
            for segment in layout.segments:
                if _is_whole_segment(segment, boxes):
                    whole_by_name.setdefault(segment.name, [])
        # Populate scatter (publisher-major) and whole (tensor-major) entries in ring-shifted
        # publisher order so multi-batch pulls avoid N:1 incast across readers.
        for offset in range(n_pubs):
            publisher = (shift + offset) % n_pubs
            layout = layouts[publisher]
            pub_skip = resolved_skips[publisher]
            for segment in layout.segments:
                if segment.key in pub_skip:
                    continue
                if _is_whole_segment(segment, boxes):
                    whole_by_name[segment.name].append((publisher, segment))
                else:
                    scatter_entries.append((publisher, segment))
        ordered_entries = scatter_entries
        for entries in whole_by_name.values():
            if entries:
                ordered_entries.extend(entries)

    for publisher, segment in ordered_entries:
        for want in _normalize_want_boxes(segment, boxes):
            pieces = split_box(
                want[0],
                want[1],
                segment.dtype.itemsize,
                max_batch_bytes,
                transposed=segment.transposed,
            )
            for piece in pieces:
                piece_bytes = math.prod(piece[1]) * segment.dtype.itemsize
                start_pos = _aligned(cursor, align)
                if cur_plans and start_pos + piece_bytes > max_batch_bytes:
                    _flush()
                    start_pos = 0
                if start_pos + piece_bytes > max_batch_bytes:
                    raise ValueError(
                        f"Single piece of {segment.name} ({piece_bytes} B) exceeds "
                        f"max_batch_bytes ({max_batch_bytes} B)"
                    )
                container, inner, shape = _stored(segment, piece)
                local = start_pos
                pub_ranges = cur_raw_ranges.setdefault(publisher, [])
                for r_start, r_nbytes in box_ranges(container, inner, shape, segment.dtype.itemsize):
                    pub_ranges.append((local, segment.start + r_start, r_nbytes))
                    local += r_nbytes
                plan = cur_plans.setdefault(publisher, ReadPlan(publisher=publisher))
                plan.segments.append(
                    Segment(
                        name=segment.name,
                        global_shape=segment.global_shape,
                        dtype=segment.dtype,
                        offset=piece[0],
                        shape=piece[1],
                        start=start_pos,
                        transposed=segment.transposed,
                        unstack_moe=segment.unstack_moe,
                    )
                )
                cursor = local

    _flush()
    return batches
