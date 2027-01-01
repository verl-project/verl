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
"""Production planner capture bridge (live ``sharded_p2p`` objects -> ``TransferPlanArtifact``) & S1–S5 fixtures."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import torch

from verl.checkpoint_engine.sharded_p2p.installer import (
    SKIP_ACTION,
    WHOLE_ACTION,
    BoxSource,
    Scatter,
    ScatterTarget,
    Skip,
    Whole,
)
from verl.checkpoint_engine.sharded_p2p.layout import (
    DEFAULT_ALIGN,
    SKIP,
    WHOLE,
    PackItem,
    ReadBatch,
    Segment,
    SlabLayout,
    StreamWindow,
    assign_stream_duplicates,
    compile_read_batches,
    compile_stream_windows,
)
from verl.checkpoint_engine.sharded_p2p.wire import compress_stream_plan_wire, stream_plan_to_wire
from verl.workers.engine.hf_shard import ExportGroup, HFShardMeta

from .artifact import TransferPlanArtifact, compute_semantic_plan_id, dtype_name


# ---------------------------------------------------------------------------
# Live-Object Serialization Bridge
# ---------------------------------------------------------------------------


def _meta_to_dict(meta: HFShardMeta) -> dict[str, Any]:
    return {
        "name": str(meta.name),
        "global_shape": [int(x) for x in meta.global_shape],
        "dtype": dtype_name(meta.dtype),
        "itemsize": int(meta.dtype.itemsize),
        "offset": [int(x) for x in meta.offset],
        "local_shape": [int(x) for x in meta.local_shape],
        "preserve_fused": bool(meta.preserve_fused),
    }


def _segment_to_dict(seg: Segment) -> dict[str, Any]:
    return {
        "name": str(seg.name),
        "global_shape": [int(x) for x in seg.global_shape],
        "dtype": dtype_name(seg.dtype),
        "itemsize": int(seg.dtype.itemsize),
        "offset": [int(x) for x in seg.offset],
        "shape": [int(x) for x in seg.shape],
        "start": int(seg.start),
        "nbytes": int(seg.nbytes),
        "transposed": bool(seg.transposed),
        "unstack_moe": bool(seg.unstack_moe),
    }


def _slab_to_dict(layout: SlabLayout) -> dict[str, Any]:
    return {
        "mode": str(layout.mode),
        "total_bytes": int(layout.total_bytes),
        "segments": [_segment_to_dict(s) for s in layout.segments],
    }


def _pack_item_to_dict(item: PackItem) -> dict[str, Any]:
    return {
        "group_id": str(item.group_id),
        "name": str(item.name),
        "source_offset": [int(x) for x in item.source_offset],
        "sub_offset": [int(x) for x in item.sub_offset],
        "sub_shape": [int(x) for x in item.sub_shape],
        "split_gate_up": bool(item.split_gate_up),
        "segment": _segment_to_dict(item.segment),
    }


def _window_to_dict(w: StreamWindow) -> dict[str, Any]:
    return {
        "window_id": int(w.window_id),
        "layouts": [_slab_to_dict(lay) for lay in w.layouts],
        "pack_items": [[_pack_item_to_dict(pi) for pi in rank_items] for rank_items in w.pack_items],
        "advance_groups": [[str(g) for g in rank_adv] for rank_adv in w.advance_groups],
    }


def _export_group_to_dict(g: ExportGroup) -> dict[str, Any]:
    return {
        "src_name": str(g.src_name),
        "collective": bool(g.collective),
        "metas": [_meta_to_dict(m) for m in g.metas],
    }


def _boxes_to_tagged(boxes: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    if boxes is None:
        return {"mode": "default_whole", "entries": {}}
    entries: dict[str, Any] = {}
    for name, val in boxes.items():
        if val is SKIP:
            entries[str(name)] = {"kind": "SKIP"}
        elif val is WHOLE:
            entries[str(name)] = {"kind": "WHOLE"}
        elif (
            isinstance(val, tuple)
            and len(val) == 2
            and isinstance(val[0], Sequence)
            and isinstance(val[1], Sequence)
            and (len(val[0]) == 0 or isinstance(val[0][0], int))
        ):
            entries[str(name)] = {
                "kind": "BOX",
                "boxes": [[[int(x) for x in val[0]], [int(x) for x in val[1]]]],
            }
        else:
            entries[str(name)] = {
                "kind": "BOXES",
                "boxes": [[[int(x) for x in b[0]], [int(x) for x in b[1]]] for b in val],
            }
    return {"mode": "explicit", "entries": entries}


def _extract_scatter_targets(box_source: Optional[BoxSource]) -> dict[str, list[dict[str, Any]]]:
    """Capture physical destination storage descriptors without leaking raw pointers.

    Overlapping underlying storage intervals ``[data_ptr, data_ptr + nbytes)`` on the same
    device (e.g., two ``torch.frombuffer`` views at different byte offsets into one buffer)
    are coalesced into a single deterministic ``storage_id`` region with exact relative
    ``storage_base_delta`` byte offsets so deterministic storage-alias checks detect
    cross-storage physical aliasing.
    """
    if box_source is None:
        return {}
    raw_targets = list(box_source.scatter_targets().items())
    by_dev: dict[str, list[tuple[int, int]]] = {}
    for _name, targets in raw_targets:
        for t in targets:
            dst = t.dst
            dev = str(dst.device)
            ptr = int(dst.untyped_storage().data_ptr())
            nb = int(dst.untyped_storage().nbytes())
            by_dev.setdefault(dev, []).append((ptr, ptr + max(nb, 1)))

    dev_regions: dict[str, list[tuple[int, int, str]]] = {}
    reg_counter = 0
    for dev in sorted(by_dev):
        intervals = sorted(by_dev[dev])
        merged: list[list[int]] = []
        for lo, hi in intervals:
            if merged and lo < merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        dev_regions[dev] = []
        for lo, hi in merged:
            dev_regions[dev].append((lo, hi, f"buf_{reg_counter}"))
            reg_counter += 1

    def _resolve_region(dev: str, ptr: int) -> tuple[str, int, int]:
        for lo, hi, rid in dev_regions[dev]:
            if lo <= ptr < hi:
                return rid, ptr - lo, hi - lo
        raise RuntimeError(f"Unmapped storage ptr for device {dev}")

    out: dict[str, list[dict[str, Any]]] = {}
    for name, targets in raw_targets:
        entries: list[dict[str, Any]] = []
        for t in targets:
            dst = t.dst
            dev = str(dst.device)
            ptr = int(dst.untyped_storage().data_ptr())
            rid, base_delta, _reg_nbytes = _resolve_region(dev, ptr)
            entries.append(
                {
                    "box": [[int(x) for x in t.box[0]], [int(x) for x in t.box[1]]],
                    "storage_id": rid,
                    "storage_base_delta": int(base_delta),
                    "storage_nbytes": int(dst.untyped_storage().nbytes()),
                    "storage_offset": int(dst.storage_offset()),
                    "shape": [int(x) for x in dst.shape],
                    "stride": [int(x) for x in dst.stride()],
                    "dtype": dtype_name(dst.dtype),
                    "itemsize": int(dst.element_size()),
                    "device": dev,
                }
            )
        out[str(name)] = entries
    return out


def _read_batch_to_dict(batch: ReadBatch) -> dict[str, Any]:
    return {
        "total_bytes": int(batch.total_bytes),
        "plans": [
            {
                "publisher": int(p.publisher),
                "nbytes": int(p.nbytes),
                "ranges": [[int(l), int(r), int(n)] for l, r, n in p.ranges],
                "segments": [_segment_to_dict(s) for s in p.segments],
            }
            for p in batch.plans
        ],
    }


def build_artifact_from_live_plan(
    *,
    scenario: str,
    all_rank_groups: Sequence[Sequence[ExportGroup]],
    windows: Sequence[StreamWindow],
    reader_boxes: Sequence[Optional[Mapping[str, Any]]],
    reader_batches: Sequence[Sequence[Sequence[ReadBatch]]],
    bucket_size: int,
    layout_mode: str = "canonical",
    align: int = DEFAULT_ALIGN,
    num_buffers: int = 2,
    recv_buffers: int = 2,
    reader_box_sources: Optional[Sequence[Optional[BoxSource]]] = None,
    reader_scatter_targets: Optional[Sequence[Optional[dict[str, list[dict[str, Any]]]]]] = None,
    reader_box_source_names: Optional[Sequence[Optional[str]]] = None,
    reader_indices: Optional[Sequence[int]] = None,
    deterministic_order: bool = False,
    metadata: Optional[dict[str, Any]] = None,
) -> TransferPlanArtifact:
    """Serialize live production ``sharded_p2p`` structures into a ``TransferPlanArtifact``."""
    groups_json = [[_export_group_to_dict(g) for g in rank_groups] for rank_groups in all_rank_groups]
    windows_json = [_window_to_dict(w) for w in windows]
    wire_plan_id, _ = compress_stream_plan_wire(stream_plan_to_wire(windows))

    n_readers = len(reader_batches)
    readers_json: list[dict[str, Any]] = []
    for r in range(n_readers):
        r_idx = int(reader_indices[r]) if reader_indices is not None else r
        bs = reader_box_sources[r] if reader_box_sources is not None else None
        virt_st = reader_scatter_targets[r] if reader_scatter_targets is not None else None
        bs_name_override = reader_box_source_names[r] if reader_box_source_names is not None else None
        boxes_obj = reader_boxes[r] if r < len(reader_boxes) else None
        if boxes_obj is None and bs is not None:
            boxes_obj = bs.layout_boxes()
        per_win_batches = [[_read_batch_to_dict(b) for b in win_b] for win_b in reader_batches[r]]
        action_summary: dict[str, int] = {"scatter": 0, "skip": 0, "whole": 0}
        if bs is not None:
            for act in bs.plans.values():
                if isinstance(act, Scatter):
                    action_summary["scatter"] += 1
                elif isinstance(act, Skip):
                    action_summary["skip"] += 1
                elif isinstance(act, Whole):
                    action_summary["whole"] += 1
        elif boxes_obj is not None:
            for val in boxes_obj.values():
                if val is SKIP:
                    action_summary["skip"] += 1
                elif val is WHOLE:
                    action_summary["whole"] += 1
                else:
                    action_summary["scatter"] += 1
        scatter_targets_json = (
            _extract_scatter_targets(bs)
            if bs is not None
            else (dict(virt_st) if virt_st is not None else {})
        )
        box_source_name = (
            bs_name_override
            if bs_name_override is not None
            else (bs.name if bs is not None else ("virtual_scatter" if virt_st else "raw_boxes"))
        )
        readers_json.append(
            {
                "reader_rank": r,
                "reader_index": r_idx,
                "box_source_name": box_source_name,
                "action_summary": action_summary,
                "deterministic_order": bool(deterministic_order),
                "demands": _boxes_to_tagged(boxes_obj),
                "scatter_targets": scatter_targets_json,
                "per_window_batches": per_win_batches,
            }
        )

    semantic_plan_id = compute_semantic_plan_id(
        bucket_size=int(bucket_size),
        layout_mode=str(layout_mode),
        align=int(align),
        num_buffers=int(num_buffers),
        recv_buffers=int(recv_buffers),
        num_trainers=len(all_rank_groups),
        num_readers=n_readers,
        all_rank_groups=groups_json,
        windows=windows_json,
        readers=readers_json,
    )

    return TransferPlanArtifact(
        scenario=str(scenario),
        bucket_size=int(bucket_size),
        layout_mode=str(layout_mode),
        align=int(align),
        num_buffers=int(num_buffers),
        recv_buffers=int(recv_buffers),
        num_trainers=len(all_rank_groups),
        num_readers=n_readers,
        all_rank_groups=groups_json,
        windows=windows_json,
        readers=readers_json,
        wire_plan_id=wire_plan_id,
        semantic_plan_id=semantic_plan_id,
        metadata=dict(metadata or {}),
    )


def compile_and_capture_plan(
    *,
    scenario: str,
    all_rank_groups: Sequence[Sequence[ExportGroup]],
    reader_boxes: Sequence[Optional[Mapping[str, Any]]],
    bucket_size: int,
    layout_mode: str = "canonical",
    align: int = DEFAULT_ALIGN,
    num_buffers: int = 2,
    recv_buffers: int = 2,
    reader_box_sources: Optional[Sequence[Optional[BoxSource]]] = None,
    reader_scatter_targets: Optional[Sequence[Optional[dict[str, list[dict[str, Any]]]]]] = None,
    reader_box_source_names: Optional[Sequence[Optional[str]]] = None,
    deterministic_order: bool = False,
    metadata: Optional[dict[str, Any]] = None,
) -> tuple[TransferPlanArtifact, tuple[StreamWindow, ...], list[list[list[ReadBatch]]]]:
    """Compile a global streaming plan + per-reader batches using production planners and capture the artifact."""
    windows = compile_stream_windows(
        all_rank_groups,
        bucket_size=int(bucket_size),
        mode=layout_mode,
        align=align,
    )
    n_readers = len(reader_boxes)
    all_reader_batches: list[list[list[ReadBatch]]] = []
    for r in range(n_readers):
        plan_reader = 0 if deterministic_order else r
        skips = assign_stream_duplicates(windows, reader=plan_reader)
        boxes = reader_boxes[r]
        if boxes is None and reader_box_sources is not None and reader_box_sources[r] is not None:
            boxes = reader_box_sources[r].layout_boxes()
        per_win = [
            compile_read_batches(
                w.layouts,
                boxes,
                max_batch_bytes=int(bucket_size),
                reader=plan_reader,
                align=align,
                skips=skips,
            )
            for w in windows
        ]
        all_reader_batches.append(per_win)

    artifact = build_artifact_from_live_plan(
        scenario=scenario,
        all_rank_groups=all_rank_groups,
        windows=windows,
        reader_boxes=reader_boxes,
        reader_batches=all_reader_batches,
        bucket_size=bucket_size,
        layout_mode=layout_mode,
        align=align,
        num_buffers=num_buffers,
        recv_buffers=recv_buffers,
        reader_box_sources=reader_box_sources,
        reader_scatter_targets=reader_scatter_targets,
        reader_box_source_names=reader_box_source_names,
        deterministic_order=deterministic_order,
        metadata=metadata,
    )
    return artifact, windows, all_reader_batches


# ---------------------------------------------------------------------------
# Built-In S1–S5 Selftest Fixtures (CPU-only)
# ---------------------------------------------------------------------------


def _make_scatter_box_source(
    boxes: Mapping[str, Any],
    full_shapes: Mapping[str, tuple[int, ...]],
    dtypes: Mapping[str, torch.dtype],
) -> BoxSource:
    bs = BoxSource()
    bs.name = "synthetic_scatter"
    for name, val in boxes.items():
        if val is SKIP:
            bs.plans[name] = SKIP_ACTION
        elif val is WHOLE:
            bs.plans[name] = WHOLE_ACTION
        else:
            off, shp = val
            dst = torch.empty(shp, dtype=dtypes[name])
            bs.plans[name] = Scatter(targets=(ScatterTarget(box=(off, shp), dst=dst),))
    return bs


def build_synthetic_scenarios() -> list[TransferPlanArtifact]:
    """Build 5 representative synthetic scenarios spanning Dense, MoE, FP8 Quant, gpt_oss, and Whole."""
    artifacts: list[TransferPlanArtifact] = []

    # S1: Dense 2->4 (Column/Row TP, canonical transpose, 0D scalar, 1D norm, tiny bucket forcing splits)
    s1_shapes = {
        "model.layers.0.self_attn.q_proj.weight": (16, 12),
        "model.layers.0.self_attn.o_proj.weight": (12, 16),
        "model.layers.0.mlp.down_proj.weight": (12, 24),
        "model.layers.0.input_layernorm.weight": (12,),
        "model.layers.0.attn_scale": (),
    }
    s1_dtypes = {
        "model.layers.0.self_attn.q_proj.weight": torch.bfloat16,
        "model.layers.0.self_attn.o_proj.weight": torch.bfloat16,
        "model.layers.0.mlp.down_proj.weight": torch.bfloat16,
        "model.layers.0.input_layernorm.weight": torch.float32,
        "model.layers.0.attn_scale": torch.float32,
    }
    s1_groups: list[list[ExportGroup]] = [[], []]
    for name, shp in s1_shapes.items():
        dt = s1_dtypes[name]
        if len(shp) == 2:
            mid = shp[0] // 2
            s1_groups[0].append(ExportGroup(name, (HFShardMeta(name, shp, dt, (0, 0), (mid, shp[1])),), collective=False))
            s1_groups[1].append(
                ExportGroup(name, (HFShardMeta(name, shp, dt, (mid, 0), (shp[0] - mid, shp[1])),), collective=False)
            )
        else:
            for r in range(2):
                s1_groups[r].append(ExportGroup(name, (HFShardMeta(name, shp, dt, (0,) * len(shp), shp),), collective=False))

    s1_reader_boxes = []
    s1_box_sources = []
    for tp in range(4):
        b = {
            "model.layers.0.self_attn.q_proj.weight": ((tp * 4, 0), (4, 12)),
            "model.layers.0.self_attn.o_proj.weight": ((0, tp * 4), (12, 4)),
            "model.layers.0.mlp.down_proj.weight": ((0, tp * 6), (12, 6)),
            "model.layers.0.input_layernorm.weight": WHOLE,
            "model.layers.0.attn_scale": WHOLE,
        }
        s1_reader_boxes.append(b)
        s1_box_sources.append(_make_scatter_box_source(b, s1_shapes, s1_dtypes))

    art1, _, _ = compile_and_capture_plan(
        scenario="S1_dense_2T_4R_canonical_split_bucket",
        all_rank_groups=s1_groups,
        reader_boxes=s1_reader_boxes,
        reader_box_sources=s1_box_sources,
        bucket_size=256,
        layout_mode="canonical",
        align=16,
        num_buffers=2,
        recv_buffers=2,
        metadata={"topology": "M=2->N=4 TP4", "features": ["canonical_transpose", "geometric_split", "0D_scalar", "replicas"]},
    )
    artifacts.append(art1)

    # S2: Stacked MoE 4->4 with split_gate_up, strided non-contiguous EP, empty collective ETP head
    E, I, H = 8, 8, 6
    gu_name = "model.layers.0.mlp.experts.gate_up_proj.weight"
    dn_name = "model.layers.0.mlp.experts.down_proj.weight"
    ln_name = "model.layers.0.post_attention_layernorm.weight"
    s2_groups: list[list[ExportGroup]] = [[] for _ in range(4)]
    for r in range(4):
        s2_groups[r].append(ExportGroup(ln_name, (HFShardMeta(ln_name, (H,), torch.bfloat16, (0,), (H,)),), collective=False))
        if r == 0:
            s2_groups[r].append(ExportGroup(gu_name, (HFShardMeta(gu_name, (E, 2 * I, H), torch.bfloat16, (0, 0, 0), (4, 2 * I, H)),), collective=True))
        elif r == 1:
            s2_groups[r].append(ExportGroup(gu_name, (HFShardMeta(gu_name, (E, 2 * I, H), torch.bfloat16, (4, 0, 0), (4, 2 * I, H)),), collective=True))
        else:
            s2_groups[r].append(ExportGroup(gu_name, (), collective=True))
        s2_groups[r].append(
            ExportGroup(dn_name, (HFShardMeta(dn_name, (E, H, I), torch.bfloat16, (r * 2, 0, 0), (2, H, I)),), collective=False)
        )

    s2_reader_boxes = []
    for r in range(4):
        tp = r % 2
        owned = {r, r + 4}
        b_s2: dict[str, Any] = {ln_name: WHOLE}
        for e in range(E):
            gn = f"model.layers.0.mlp.experts.{e}.gate_proj.weight"
            un = f"model.layers.0.mlp.experts.{e}.up_proj.weight"
            dn = f"model.layers.0.mlp.experts.{e}.down_proj.weight"
            if e in owned:
                b_s2[gn] = ((tp * (I // 2), 0), (I // 2, H))
                b_s2[un] = ((tp * (I // 2), 0), (I // 2, H))
                b_s2[dn] = ((0, tp * (I // 2)), (H, I // 2))
            else:
                b_s2[gn] = SKIP
                b_s2[un] = SKIP
                b_s2[dn] = SKIP
        s2_reader_boxes.append(b_s2)

    s2_shapes = {
        **{f"model.layers.0.mlp.experts.{e}.gate_proj.weight": (I, H) for e in range(E)},
        **{f"model.layers.0.mlp.experts.{e}.up_proj.weight": (I, H) for e in range(E)},
        **{f"model.layers.0.mlp.experts.{e}.down_proj.weight": (H, I) for e in range(E)},
    }
    s2_dtypes = {k: torch.bfloat16 for k in s2_shapes}
    s2_box_sources = [_make_scatter_box_source(b, s2_shapes, s2_dtypes) for b in s2_reader_boxes]

    art2, _, _ = compile_and_capture_plan(
        scenario="S2_moe_4T_4R_strided_EP_empty_ETP_head",
        all_rank_groups=s2_groups,
        reader_boxes=s2_reader_boxes,
        reader_box_sources=s2_box_sources,
        bucket_size=512,
        layout_mode="canonical",
        align=32,
        num_buffers=2,
        recv_buffers=2,
        metadata={"topology": "M=4->N=4 EP+TP2", "features": ["split_gate_up", "strided_noncontiguous_EP", "empty_ETP_collective_head"]},
    )
    artifacts.append(art2)

    # S3: Quantized FP8 + Block Scales (1-byte canonical transpose + Stage-2 scale ownership)
    w_name = "model.layers.0.mlp.down_proj.weight"
    sc_name = "model.layers.0.mlp.down_proj.weight_scale_inv"
    s3_groups = [
        [
            ExportGroup(
                "down_proj_quant",
                (
                    HFShardMeta(w_name, (8, 16), torch.float8_e4m3fn, (0, 0), (4, 16)),
                    HFShardMeta(sc_name, (2, 2), torch.float32, (0, 0), (1, 2)),
                ),
                collective=True,
            ),
        ],
        [
            ExportGroup(
                "down_proj_quant",
                (
                    HFShardMeta(w_name, (8, 16), torch.float8_e4m3fn, (4, 0), (4, 16)),
                    HFShardMeta(sc_name, (2, 2), torch.float32, (1, 0), (1, 2)),
                ),
                collective=True,
            ),
        ],
    ]
    s3_reader_boxes = [
        {w_name: ((0, 0), (8, 8)), sc_name: ((0, 0), (2, 1))},
        {w_name: ((0, 8), (8, 8)), sc_name: ((0, 1), (2, 1))},
    ]
    s3_shapes = {w_name: (8, 16), sc_name: (2, 2)}
    s3_dtypes = {w_name: torch.float8_e4m3fn, sc_name: torch.float32}
    s3_box_sources = [_make_scatter_box_source(b, s3_shapes, s3_dtypes) for b in s3_reader_boxes]
    art3, _, _ = compile_and_capture_plan(
        scenario="S3_fp8_quant_2T_2R_1byte_canonical",
        all_rank_groups=s3_groups,
        reader_boxes=s3_reader_boxes,
        reader_box_sources=s3_box_sources,
        bucket_size=256,
        layout_mode="canonical",
        align=16,
        num_buffers=2,
        recv_buffers=2,
        metadata={"topology": "M=2->N=2 FP8+scale", "features": ["float8_e4m3fn", "1byte_canonical_transpose", "stage2_scale_ownership"]},
    )
    artifacts.append(art3)

    # S4: gpt_oss preserve_fused=True (3D MoE stays fused, no split_gate_up, no 3D transpose)
    s4_gu = "model.layers.0.mlp.experts.gate_up_proj"
    s4_dn = "model.layers.0.mlp.experts.down_proj"
    s4_groups = [
        [
            ExportGroup(s4_gu, (HFShardMeta(s4_gu, (4, 6, 8), torch.bfloat16, (0, 0, 0), (2, 6, 8), preserve_fused=True),)),
            ExportGroup(s4_dn, (HFShardMeta(s4_dn, (4, 8, 6), torch.bfloat16, (0, 0, 0), (2, 8, 6), preserve_fused=True),)),
        ],
        [
            ExportGroup(s4_gu, (HFShardMeta(s4_gu, (4, 6, 8), torch.bfloat16, (2, 0, 0), (2, 6, 8), preserve_fused=True),)),
            ExportGroup(s4_dn, (HFShardMeta(s4_dn, (4, 8, 6), torch.bfloat16, (2, 0, 0), (2, 8, 6), preserve_fused=True),)),
        ],
    ]
    s4_reader_boxes = [
        {s4_gu: ((0, 0, 0), (2, 6, 8)), s4_dn: ((0, 0, 0), (2, 8, 6))},
        {s4_gu: ((2, 0, 0), (2, 6, 8)), s4_dn: ((2, 0, 0), (2, 8, 6))},
    ]
    s4_shapes = {s4_gu: (4, 6, 8), s4_dn: (4, 8, 6)}
    s4_dtypes = {s4_gu: torch.bfloat16, s4_dn: torch.bfloat16}
    s4_box_sources = [_make_scatter_box_source(b, s4_shapes, s4_dtypes) for b in s4_reader_boxes]
    art4, _, _ = compile_and_capture_plan(
        scenario="S4_gpt_oss_preserve_fused_2T_2R",
        all_rank_groups=s4_groups,
        reader_boxes=s4_reader_boxes,
        reader_box_sources=s4_box_sources,
        bucket_size=512,
        layout_mode="canonical",
        align=32,
        num_buffers=2,
        recv_buffers=2,
        metadata={"topology": "M=2->N=2 gpt_oss fused", "features": ["preserve_fused", "no_3d_transpose", "no_unstack"]},
    )
    artifacts.append(art4)

    # S5: Asymmetric 4->2 multi-window Whole-tensor assembly + deterministic_order=True
    s5_groups = [
        [ExportGroup("big_w", (HFShardMeta("big_w", (16, 16), torch.bfloat16, (r * 4, 0), (4, 16)),), collective=False)]
        for r in range(4)
    ]
    art5, _, _ = compile_and_capture_plan(
        scenario="S5_asymmetric_4T_2R_whole_deterministic",
        all_rank_groups=s5_groups,
        reader_boxes=[None, None],
        bucket_size=256,
        layout_mode="canonical",
        align=16,
        num_buffers=2,
        recv_buffers=2,
        deterministic_order=True,
        metadata={"topology": "M=4->N=2 Whole fallback", "features": ["whole_reassembly", "deterministic_order", "multi_window"]},
    )
    artifacts.append(art5)

    return artifacts
