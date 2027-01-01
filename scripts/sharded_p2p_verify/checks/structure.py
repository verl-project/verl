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
"""Structural plan checks: PLAN-SCHEMA, PLAN-SCHED, PLAN-SOURCE, and PLAN-PACK.

Strict one-way dependency: imports only ``..artifact`` and ``.geometry`` (plus production wire codec
for ``wire_plan_id`` roundtrip reconstruction in PLAN-PACK).
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from verl.checkpoint_engine.sharded_p2p.layout import MODES, Segment, SlabLayout, StreamWindow
from verl.checkpoint_engine.sharded_p2p.wire import compress_stream_plan_wire, stream_plan_to_wire

from ..artifact import SCHEMA_VERSION, TransferPlanArtifact
from .geometry import (
    _STACKED_MOE_RE,
    _box_contains,
    _boxes_cover_whole,
    _boxes_exact_equal,
    _coalesce_intervals,
    _dtype_itemsize,
    _effective_source_geometry,
    _expand_logical_box,
    _expand_logical_segments,
    _first_diff,
    _first_interval_overlap,
    _is_legal_split_gate_up,
    _prod,
    _swap_last2,
    CheckResult,
)


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_strict_bool(v: Any) -> bool:
    return isinstance(v, bool)


def _is_strict_int_seq(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and all(_is_strict_int(x) for x in v)


def _validate_segment_schema(seg: Any, ctx: dict[str, Any]) -> Optional[dict[str, Any]]:
    if not isinstance(seg, dict):
        return {"reason": "invalid_segment_type", **ctx}
    for s_key in ("name", "dtype"):
        if not isinstance(seg.get(s_key), str):
            return {"reason": "invalid_segment_field_type", "field": s_key, **ctx}
    for i_key in ("itemsize", "start", "nbytes"):
        if not _is_strict_int(seg.get(i_key)):
            return {"reason": "invalid_segment_field_type", "field": i_key, "value": seg.get(i_key), **ctx}
    for seq_key in ("global_shape", "offset", "shape"):
        if not _is_strict_int_seq(seg.get(seq_key)):
            return {"reason": "invalid_segment_field_type", "field": seq_key, **ctx}
    if not _is_strict_bool(seg.get("transposed")):
        return {"reason": "invalid_segment_field_type", "field": "transposed", "value": seg.get("transposed"), **ctx}
    if "unstack_moe" in seg and not _is_strict_bool(seg.get("unstack_moe")):
        return {"reason": "invalid_segment_field_type", "field": "unstack_moe", "value": seg.get("unstack_moe"), **ctx}
    return None


def _check_schema(artifact: TransferPlanArtifact) -> CheckResult:
    ce: Optional[dict[str, Any]] = None
    if artifact.schema_version != SCHEMA_VERSION:
        ce = {"reason": "schema_version_mismatch", "expected": SCHEMA_VERSION, "actual": artifact.schema_version}
    elif not isinstance(artifact.layout_mode, str) or artifact.layout_mode not in MODES:
        ce = {"reason": "invalid_layout_mode", "expected": list(MODES), "actual": artifact.layout_mode}
    elif (
        not _is_strict_int(artifact.num_trainers)
        or artifact.num_trainers < 1
        or not isinstance(artifact.all_rank_groups, list)
        or len(artifact.all_rank_groups) != artifact.num_trainers
    ):
        ce = {"reason": "invalid_num_trainers", "num_trainers": artifact.num_trainers, "groups_len": len(artifact.all_rank_groups) if isinstance(artifact.all_rank_groups, list) else None}
    elif (
        not _is_strict_int(artifact.num_readers)
        or artifact.num_readers < 1
        or not isinstance(artifact.readers, list)
        or len(artifact.readers) != artifact.num_readers
    ):
        ce = {"reason": "invalid_num_readers", "num_readers": artifact.num_readers, "readers_len": len(artifact.readers) if isinstance(artifact.readers, list) else None}
    elif (
        not _is_strict_int(artifact.bucket_size)
        or not _is_strict_int(artifact.align)
        or not _is_strict_int(artifact.num_buffers)
        or not _is_strict_int(artifact.recv_buffers)
        or artifact.bucket_size <= 0
        or artifact.align <= 0
        or artifact.num_buffers < 1
        or artifact.recv_buffers < 1
    ):
        ce = {
            "reason": "invalid_buffer_config",
            "bucket_size": artifact.bucket_size,
            "align": artifact.align,
            "num_buffers": artifact.num_buffers,
            "recv_buffers": artifact.recv_buffers,
        }
    elif not isinstance(artifact.windows, list):
        ce = {"reason": "invalid_windows_type"}
    else:
        # 1. Validate all_rank_groups nested types
        for r_idx, groups in enumerate(artifact.all_rank_groups):
            if not isinstance(groups, list):
                ce = {"reason": "invalid_rank_groups_type", "rank": r_idx}
                break
            for g_idx, g in enumerate(groups):
                if not isinstance(g, dict):
                    ce = {"reason": "invalid_export_group_type", "rank": r_idx, "group_idx": g_idx}
                    break
                if not isinstance(g.get("src_name"), str) or not _is_strict_bool(g.get("collective")) or not isinstance(g.get("metas"), list):
                    ce = {"reason": "invalid_export_group_field", "rank": r_idx, "group_idx": g_idx}
                    break
                for m_idx, m in enumerate(g["metas"]):
                    if not isinstance(m, dict):
                        ce = {"reason": "invalid_meta_type", "rank": r_idx, "group_idx": g_idx, "meta_idx": m_idx}
                        break
                    if (
                        not isinstance(m.get("name"), str)
                        or not isinstance(m.get("dtype"), str)
                        or not _is_strict_int(m.get("itemsize"))
                        or not _is_strict_int_seq(m.get("global_shape"))
                        or not _is_strict_int_seq(m.get("offset"))
                        or not _is_strict_int_seq(m.get("local_shape"))
                        or ("preserve_fused" in m and not _is_strict_bool(m.get("preserve_fused")))
                    ):
                        ce = {"reason": "invalid_meta_field", "rank": r_idx, "group_idx": g_idx, "meta_idx": m_idx}
                        break
                if ce is not None:
                    break
            if ce is not None:
                break

        # 2. Validate windows, layouts, segments, pack_items, advance_groups
        if ce is None:
            for w_idx, w in enumerate(artifact.windows):
                if not isinstance(w, dict):
                    ce = {"reason": "invalid_window_type", "window": w_idx}
                    break
                wid = w.get("window_id")
                if not _is_strict_int(wid) or wid != w_idx:
                    ce = {"reason": "non_contiguous_window_ids", "window": w_idx, "expected": w_idx, "actual": wid}
                    break
                lays = w.get("layouts")
                if not isinstance(lays, list) or len(lays) != artifact.num_trainers:
                    ce = {"reason": "window_layouts_cardinality_mismatch", "window": w_idx, "expected": artifact.num_trainers, "actual": len(lays) if isinstance(lays, list) else None}
                    break
                pitems = w.get("pack_items")
                if not isinstance(pitems, list) or len(pitems) != artifact.num_trainers:
                    ce = {"reason": "window_pack_items_cardinality_mismatch", "window": w_idx, "expected": artifact.num_trainers, "actual": len(pitems) if isinstance(pitems, list) else None}
                    break
                if "advance_groups" not in w:
                    ce = {"reason": "missing_advance_groups", "window": w_idx}
                    break
                adv = w.get("advance_groups")
                if not isinstance(adv, list) or (len(adv) != 0 and len(adv) != artifact.num_trainers):
                    ce = {"reason": "window_advance_groups_cardinality_mismatch", "window": w_idx, "expected": artifact.num_trainers, "actual": len(adv) if isinstance(adv, list) else None}
                    break
                for r_idx, r_adv in enumerate(adv):
                    if not isinstance(r_adv, list) or not all(isinstance(x, str) for x in r_adv):
                        ce = {"reason": "invalid_advance_groups_entry", "window": w_idx, "rank": r_idx}
                        break
                if ce is not None:
                    break
                for r_idx, lay in enumerate(lays):
                    if not isinstance(lay, dict):
                        ce = {"reason": "invalid_layout_type", "window": w_idx, "rank": r_idx}
                        break
                    if not _is_strict_int(lay.get("total_bytes")) or not isinstance(lay.get("segments"), list):
                        ce = {"reason": "invalid_layout_field", "window": w_idx, "rank": r_idx}
                        break
                    lay_mode = lay.get("mode")
                    if not isinstance(lay_mode, str) or lay_mode not in MODES or lay_mode != artifact.layout_mode:
                        ce = {
                            "reason": "layout_mode_mismatch",
                            "window": w_idx,
                            "rank": r_idx,
                            "expected": artifact.layout_mode,
                            "actual": lay_mode,
                        }
                        break
                    for s_idx, seg in enumerate(lay["segments"]):
                        ce = _validate_segment_schema(seg, {"scope": "publisher_layout", "window": w_idx, "rank": r_idx, "seg_idx": s_idx})
                        if ce is not None:
                            break
                    if ce is not None:
                        break
                if ce is not None:
                    break
                for r_idx, r_items in enumerate(pitems):
                    if not isinstance(r_items, list):
                        ce = {"reason": "invalid_pack_items_type", "window": w_idx, "rank": r_idx}
                        break
                    for p_idx, pi in enumerate(r_items):
                        if not isinstance(pi, dict):
                            ce = {"reason": "invalid_pack_item_type", "window": w_idx, "rank": r_idx, "pack_idx": p_idx}
                            break
                        if (
                            not isinstance(pi.get("group_id"), str)
                            or not isinstance(pi.get("name"), str)
                            or not _is_strict_int_seq(pi.get("source_offset"))
                            or not _is_strict_int_seq(pi.get("sub_offset"))
                            or not _is_strict_int_seq(pi.get("sub_shape"))
                            or ("split_gate_up" in pi and not _is_strict_bool(pi.get("split_gate_up")))
                        ):
                            ce = {"reason": "invalid_pack_item_field", "window": w_idx, "rank": r_idx, "pack_idx": p_idx}
                            break
                        ce = _validate_segment_schema(pi.get("segment"), {"scope": "pack_item", "window": w_idx, "rank": r_idx, "pack_idx": p_idx})
                        if ce is not None:
                            break
                    if ce is not None:
                        break
                if ce is not None:
                    break

        # 3. Validate readers, demands, scatter_targets, per_window_batches, RDMA descriptors
        if ce is None:
            for r_idx, r in enumerate(artifact.readers):
                if not isinstance(r, dict):
                    ce = {"reason": "invalid_reader_type", "reader_idx": r_idx}
                    break
                rr = r.get("reader_rank")
                if not _is_strict_int(rr) or rr != r_idx:
                    ce = {"reason": "non_contiguous_reader_ranks", "expected": r_idx, "actual": rr}
                    break
                if "reader_index" in r and not _is_strict_int(r.get("reader_index")):
                    ce = {"reason": "invalid_reader_index", "reader": rr, "actual": r.get("reader_index")}
                    break
                if "deterministic_order" in r and not _is_strict_bool(r.get("deterministic_order")):
                    ce = {"reason": "invalid_deterministic_order", "reader": rr, "actual": r.get("deterministic_order")}
                    break
                dem = r.get("demands")
                if not isinstance(dem, dict) or not isinstance(dem.get("entries"), dict):
                    ce = {"reason": "invalid_demands_structure", "reader": rr}
                    break
                dem_mode = dem.get("mode")
                if dem_mode not in ("default_whole", "explicit"):
                    ce = {"reason": "invalid_demands_mode", "reader": rr, "mode": dem_mode}
                    break
                if dem_mode == "default_whole" and len(dem["entries"]) != 0:
                    ce = {"reason": "contradictory_default_whole_with_entries", "reader": rr, "num_entries": len(dem["entries"])}
                    break
                for tname, entry in dem["entries"].items():
                    if not isinstance(tname, str) or not isinstance(entry, dict):
                        ce = {"reason": "invalid_demand_entry", "reader": rr, "tensor": tname}
                        break
                    kind = entry.get("kind")
                    if kind not in ("SKIP", "WHOLE", "BOX", "BOXES"):
                        ce = {"reason": "invalid_demand_kind", "reader": rr, "tensor": tname, "kind": kind}
                        break
                    if kind in ("SKIP", "WHOLE"):
                        if "boxes" in entry:
                            ce = {"reason": "contradictory_boxes_on_non_box_demand", "reader": rr, "tensor": tname, "kind": kind}
                            break
                    else:
                        boxes = entry.get("boxes")
                        if (
                            not isinstance(boxes, list)
                            or (kind == "BOX" and len(boxes) != 1)
                            or (kind == "BOXES" and len(boxes) < 1)
                            or any(
                                not isinstance(b, (list, tuple))
                                or len(b) != 2
                                or not _is_strict_int_seq(b[0])
                                or not _is_strict_int_seq(b[1])
                                or len(b[0]) != len(b[1])
                                for b in boxes
                            )
                        ):
                            ce = {"reason": "invalid_demand_boxes", "reader": rr, "tensor": tname, "kind": kind}
                            break
                if ce is not None:
                    break
                st_map = r.get("scatter_targets")
                if st_map is not None:
                    if not isinstance(st_map, dict):
                        ce = {"reason": "invalid_scatter_targets_type", "reader": rr}
                        break
                    for tname, tlist in st_map.items():
                        if not isinstance(tname, str) or not isinstance(tlist, list):
                            ce = {"reason": "invalid_scatter_target_list", "reader": rr, "tensor": tname}
                            break
                        for t_idx, tgt in enumerate(tlist):
                            if not isinstance(tgt, dict):
                                ce = {"reason": "invalid_scatter_target_type", "reader": rr, "tensor": tname, "target_idx": t_idx}
                                break
                            box = tgt.get("box")
                            if (
                                not isinstance(box, (list, tuple))
                                or len(box) != 2
                                or not _is_strict_int_seq(box[0])
                                or not _is_strict_int_seq(box[1])
                                or not isinstance(tgt.get("storage_id"), str)
                                or not isinstance(tgt.get("dtype"), str)
                                or not isinstance(tgt.get("device"), str)
                                or not _is_strict_int(tgt.get("itemsize"))
                                or not _is_strict_int(tgt.get("storage_offset"))
                                or not _is_strict_int(tgt.get("storage_nbytes"))
                                or ("storage_base_delta" in tgt and not _is_strict_int(tgt.get("storage_base_delta")))
                                or not _is_strict_int_seq(tgt.get("shape"))
                                or not _is_strict_int_seq(tgt.get("stride"))
                            ):
                                ce = {"reason": "invalid_scatter_target_field", "reader": rr, "tensor": tname, "target_idx": t_idx}
                                break
                        if ce is not None:
                            break
                    if ce is not None:
                        break
                pwb = r.get("per_window_batches")
                if not isinstance(pwb, list) or len(pwb) != len(artifact.windows):
                    ce = {
                        "reason": "reader_window_count_mismatch",
                        "reader": rr,
                        "expected": len(artifact.windows),
                        "actual": len(pwb) if isinstance(pwb, list) else None,
                    }
                    break
                for w_idx, batches in enumerate(pwb):
                    if not isinstance(batches, list):
                        ce = {"reason": "invalid_batches_list", "reader": rr, "window_idx": w_idx}
                        break
                    for b_idx, batch in enumerate(batches):
                        if not isinstance(batch, dict):
                            ce = {"reason": "invalid_batch_type", "reader": rr, "window_idx": w_idx, "batch_idx": b_idx}
                            break
                        if "window_id" in batch:
                            bwid = batch["window_id"]
                            if not _is_strict_int(bwid) or bwid != w_idx:
                                ce = {
                                    "reason": "reader_batch_window_id_mismatch",
                                    "reader": rr,
                                    "window_idx": w_idx,
                                    "batch_idx": b_idx,
                                    "batch_window_id": bwid,
                                }
                                break
                        btot = batch.get("total_bytes")
                        if not _is_strict_int(btot) or btot < 0 or btot > artifact.bucket_size:
                            ce = {
                                "reason": "invalid_batch_total_bytes",
                                "reader": rr,
                                "window_idx": w_idx,
                                "batch_idx": b_idx,
                                "total_bytes": btot,
                                "bucket_size": artifact.bucket_size,
                            }
                            break
                        plans = batch.get("plans")
                        if not isinstance(plans, list):
                            ce = {"reason": "invalid_batch_plans_type", "reader": rr, "window_idx": w_idx, "batch_idx": b_idx}
                            break
                        for p_idx, plan in enumerate(plans):
                            if not isinstance(plan, dict):
                                ce = {"reason": "invalid_read_plan_type", "reader": rr, "window_idx": w_idx, "batch_idx": b_idx, "plan_idx": p_idx}
                                break
                            if not _is_strict_int(plan.get("publisher")) or not _is_strict_int(plan.get("nbytes")):
                                ce = {"reason": "invalid_read_plan_field", "reader": rr, "window_idx": w_idx, "batch_idx": b_idx, "plan_idx": p_idx}
                                break
                            ranges = plan.get("ranges")
                            if not isinstance(ranges, list):
                                ce = {"reason": "invalid_read_plan_ranges", "reader": rr, "window_idx": w_idx, "batch_idx": b_idx, "plan_idx": p_idx}
                                break
                            for d_idx, rng in enumerate(ranges):
                                if not isinstance(rng, (list, tuple)) or len(rng) != 3 or not all(_is_strict_int(x) for x in rng):
                                    ce = {
                                        "reason": "invalid_rdma_descriptor_type",
                                        "reader": rr,
                                        "window_idx": w_idx,
                                        "batch_idx": b_idx,
                                        "plan_idx": p_idx,
                                        "desc_idx": d_idx,
                                        "range": rng,
                                    }
                                    break
                            if ce is not None:
                                break
                            segs = plan.get("segments")
                            if not isinstance(segs, list):
                                ce = {"reason": "invalid_read_plan_segments", "reader": rr, "window_idx": w_idx, "batch_idx": b_idx, "plan_idx": p_idx}
                                break
                            for s_idx, seg in enumerate(segs):
                                ce = _validate_segment_schema(
                                    seg,
                                    {"scope": "recv_segment", "reader": rr, "window_idx": w_idx, "batch_idx": b_idx, "plan_idx": p_idx, "seg_idx": s_idx},
                                )
                                if ce is not None:
                                    break
                            if ce is not None:
                                break
                        if ce is not None:
                            break
                    if ce is not None:
                        break
                if ce is not None:
                    break

        if ce is None:
            recomputed = artifact.recompute_semantic_plan_id()
            if artifact.semantic_plan_id != recomputed:
                ce = {"reason": "semantic_plan_id_mismatch", "recorded": artifact.semantic_plan_id, "recomputed": recomputed}

    if ce is not None:
        return CheckResult("PLAN-SCHEMA", "COUNTEREXAMPLE", f"Schema/fingerprint violation ({ce['reason']})", counterexample=ce)
    return CheckResult(
        "PLAN-SCHEMA",
        "VALIDATED",
        f"Schema v{SCHEMA_VERSION}, cardinalities ({artifact.num_trainers}T->{artifact.num_readers}R, {len(artifact.windows)}W), strict types, and semantic_plan_id verified",
    )


def _check_schedule(artifact: TransferPlanArtifact) -> CheckResult:
    """Absorbs OPTD-01..04: active-only groups, 1-to-1 advance_groups, collective lockstep, active_shards lifecycle."""
    n_trainers = artifact.num_trainers
    if len(artifact.all_rank_groups) != n_trainers:
        return CheckResult("PLAN-SCHED", "COUNTEREXAMPLE", "all_rank_groups cardinality mismatch")

    # 1. Active-only ExportGroup contract (OPTD-01)
    for r, groups in enumerate(artifact.all_rank_groups):
        for idx, g in enumerate(groups):
            has_nonzero = any(_prod(m["local_shape"]) > 0 for m in g["metas"])
            if not g["collective"] and not has_nonzero:
                return CheckResult(
                    "PLAN-SCHED",
                    "COUNTEREXAMPLE",
                    f"Inactive (empty non-collective) ExportGroup on rank {r}: {g['src_name']}",
                    counterexample={"reason": "inactive_export_group", "rank": r, "ordinal": idx, "src_name": g["src_name"]},
                )

    # 2. Strict 1-to-1 order-preserving advance_groups partition (OPTD-02)
    for r in range(n_trainers):
        expected_ids = [g["src_name"] for g in artifact.all_rank_groups[r]]
        observed_ids: list[str] = []
        for w in artifact.windows:
            adv = w["advance_groups"][r] if (w["advance_groups"] and r < len(w["advance_groups"])) else []
            observed_ids.extend(adv)
        if observed_ids != expected_ids:
            return CheckResult(
                "PLAN-SCHED",
                "COUNTEREXAMPLE",
                f"advance_groups ordering mismatch on trainer rank {r}",
                counterexample={"reason": "advance_groups_mismatch", "rank": r, "first_diff": _first_diff(expected_ids, observed_ids)},
            )

    # 3. Collective lockstep window & intra-window pairwise order agreement (OPTD-03)
    collective_owners: dict[str, set[int]] = {}
    for r, groups in enumerate(artifact.all_rank_groups):
        for g in groups:
            if g["collective"]:
                collective_owners.setdefault(g["src_name"], set()).add(r)

    coll_windows: dict[str, dict[int, list[int]]] = {}
    per_win_seq: dict[int, dict[int, list[str]]] = {}
    for w in artifact.windows:
        wid = int(w["window_id"])
        per_win_seq[wid] = {}
        for r in range(n_trainers):
            adv = w["advance_groups"][r] if (w["advance_groups"] and r < len(w["advance_groups"])) else []
            seq = [gid for gid in adv if gid in collective_owners]
            per_win_seq[wid][r] = seq
            for gid in seq:
                coll_windows.setdefault(gid, {}).setdefault(r, []).append(wid)

    for gid, expected_owners in sorted(collective_owners.items()):
        seen = coll_windows.get(gid, {})
        if set(seen.keys()) != expected_owners:
            return CheckResult(
                "PLAN-SCHED",
                "COUNTEREXAMPLE",
                f"Missing collective participant for {gid}",
                counterexample={"reason": "missing_collective_participant", "group_id": gid},
            )
        wids = {tuple(v) for v in seen.values()}
        if len(wids) != 1 or len(next(iter(wids))) != 1:
            return CheckResult(
                "PLAN-SCHED",
                "COUNTEREXAMPLE",
                f"Collective window skew for {gid}",
                counterexample={"reason": "collective_window_skew", "group_id": gid, "rank_windows": {str(k): v for k, v in seen.items()}},
            )

    for wid, rank_seqs in per_win_seq.items():
        for r1 in range(n_trainers):
            for r2 in range(r1 + 1, n_trainers):
                shared = set(rank_seqs[r1]) & set(rank_seqs[r2])
                if len(shared) >= 2:
                    p1 = [g for g in rank_seqs[r1] if g in shared]
                    p2 = [g for g in rank_seqs[r2] if g in shared]
                    if p1 != p2:
                        return CheckResult(
                            "PLAN-SCHED",
                            "COUNTEREXAMPLE",
                            f"Intra-window collective order inversion at w={wid} between ranks {r1} & {r2}",
                            counterexample={"reason": "intra_window_collective_order_inversion", "window_id": wid, "order_a": p1, "order_b": p2},
                        )

    # 4. active_shards key-lifetime uniqueness, zero unscheduled pack items & full eviction (OPTD-04)
    peak_active = 0
    for r in range(n_trainers):
        groups_by_id = {g["src_name"]: g for g in artifact.all_rank_groups[r]}
        last_win: dict[tuple[str, tuple[int, ...]], int] = {}
        for w in artifact.windows:
            wid = int(w["window_id"])
            for item in w["pack_items"][r]:
                last_win[(item["name"], tuple(item["source_offset"]))] = wid

        live_owner: dict[tuple[str, tuple[int, ...]], tuple[str, int]] = {}
        for w in artifact.windows:
            wid = int(w["window_id"])
            adv = w["advance_groups"][r] if (w["advance_groups"] and r < len(w["advance_groups"])) else []
            for gid in adv:
                g = groups_by_id.get(gid)
                if g is None:
                    return CheckResult("PLAN-SCHED", "COUNTEREXAMPLE", f"Unknown advance_group {gid}", counterexample={"reason": "unknown_advance_group", "group_id": gid})
                for m in g["metas"]:
                    k = (m["name"], tuple(m["offset"]))
                    if last_win.get(k, -1) >= wid:
                        if k in live_owner:
                            return CheckResult(
                                "PLAN-SCHED",
                                "COUNTEREXAMPLE",
                                f"active_shards key collision on rank {r}: {k}",
                                counterexample={"reason": "active_shard_key_collision", "rank": r, "window_id": wid, "key": [k[0], list(k[1])]},
                            )
                        live_owner[k] = (gid, wid)
            peak_active = max(peak_active, len(live_owner))
            for item in w["pack_items"][r]:
                k = (item["name"], tuple(item["source_offset"]))
                if k not in live_owner or live_owner[k][0] != item["group_id"]:
                    return CheckResult(
                        "PLAN-SCHED",
                        "COUNTEREXAMPLE",
                        f"Unscheduled or misowned PackItem on rank {r} w={wid}",
                        counterexample={"reason": "unscheduled_or_misowned_pack_item", "rank": r, "window_id": wid, "key": [k[0], list(k[1])]},
                    )
            for k in list(live_owner):
                if last_win.get(k, -1) <= wid:
                    live_owner.pop(k, None)
        if live_owner:
            return CheckResult(
                "PLAN-SCHED",
                "COUNTEREXAMPLE",
                f"Residual live active_shards at EOF on rank {r}: {len(live_owner)}",
                counterexample={"reason": "unreleased_active_shards_at_eof", "rank": r, "residual_count": len(live_owner)},
            )

    total_groups = sum(len(gs) for gs in artifact.all_rank_groups)
    return CheckResult(
        "PLAN-SCHED",
        "VALIDATED",
        f"Active-only ({total_groups} groups), 1-to-1 advance_groups, {len(collective_owners)} collective lockstep, active_shards (peak={peak_active}, residual=0)",
        details={"total_groups": total_groups, "collective_groups": len(collective_owners), "peak_active_shards": peak_active},
    )


def _build_source_index(
    artifact: TransferPlanArtifact,
) -> tuple[
    dict[tuple[int, str, str, tuple[int, ...]], dict[str, Any]],
    dict[str, tuple[tuple[int, ...], str]],
    dict[str, list[tuple[tuple[int, ...], tuple[int, ...]]]],
    Optional[dict[str, Any]],
]:
    """Build the independent canonical source universe strictly from ``all_rank_groups``.

    Returns:
      - ``src_by_key``: ``(rank, group_id, name, source_offset) -> meta dict`` (nonempty shards only)
      - ``logical_universe``: ``logical_name -> (global_shape, dtype)``
      - ``logical_boxes``: ``logical_name -> list[(offset, shape)]`` across all trainers
      - ``error``: counterexample dict if any source meta is malformed or inconsistent
    """
    src_by_key: dict[tuple[int, str, str, tuple[int, ...]], dict[str, Any]] = {}
    logical_universe: dict[str, tuple[tuple[int, ...], str]] = {}
    logical_boxes: dict[str, list[tuple[tuple[int, ...], tuple[int, ...]]]] = {}
    parent_meta: dict[str, tuple[tuple[int, ...], str, bool]] = {}

    for r, groups in enumerate(artifact.all_rank_groups):
        for g in groups:
            gid = str(g["src_name"])
            for m in g["metas"]:
                name = str(m["name"])
                gs = tuple(int(x) for x in m["global_shape"])
                off = tuple(int(x) for x in m["offset"])
                ls = tuple(int(x) for x in m["local_shape"])
                dt = str(m["dtype"])
                preserve_fused = bool(m.get("preserve_fused", False))
                isz = _dtype_itemsize(dt)
                if isz is None or int(m["itemsize"]) != isz:
                    return src_by_key, logical_universe, logical_boxes, {
                        "reason": "source_meta_invalid_dtype",
                        "rank": r,
                        "group_id": gid,
                        "name": name,
                        "dtype": dt,
                    }
                if len(gs) != len(off) or len(gs) != len(ls):
                    return src_by_key, logical_universe, logical_boxes, {
                        "reason": "source_meta_ndim_mismatch",
                        "rank": r,
                        "group_id": gid,
                        "name": name,
                    }
                if any(x < 0 for x in gs) or any(x < 0 for x in ls) or any(x < 0 for x in off):
                    return src_by_key, logical_universe, logical_boxes, {
                        "reason": "source_meta_negative_dim",
                        "rank": r,
                        "group_id": gid,
                        "name": name,
                    }

                # Parent-level global metadata consistency across ALL trainers (catches mismatched expert counts!)
                prev_parent = parent_meta.get(name)
                cur_parent = (gs, dt, preserve_fused)
                if prev_parent is not None and prev_parent != cur_parent:
                    return src_by_key, logical_universe, logical_boxes, {
                        "reason": "source_parent_meta_conflict",
                        "rank": r,
                        "group_id": gid,
                        "name": name,
                        "prev": [list(prev_parent[0]), prev_parent[1], prev_parent[2]],
                        "cur": [list(cur_parent[0]), cur_parent[1], cur_parent[2]],
                    }
                parent_meta[name] = cur_parent

                if _prod(ls) == 0:
                    continue
                for d in range(len(gs)):
                    if ls[d] <= 0 or off[d] < 0 or off[d] + ls[d] > gs[d]:
                        return src_by_key, logical_universe, logical_boxes, {
                            "reason": "source_meta_oob",
                            "rank": r,
                            "group_id": gid,
                            "name": name,
                            "dim": d,
                            "offset": list(off),
                            "local_shape": list(ls),
                            "global_shape": list(gs),
                        }
                skey = (r, gid, name, off)
                if skey in src_by_key:
                    return src_by_key, logical_universe, logical_boxes, {
                        "reason": "duplicate_source_shard_in_group",
                        "rank": r,
                        "group_id": gid,
                        "name": name,
                        "offset": list(off),
                    }
                src_by_key[skey] = m

                did_sgu = _is_legal_split_gate_up(m)
                eff_gs, eff_off, eff_ls = _effective_source_geometry(m, split_gate_up=did_sgu)
                m_match = _STACKED_MOE_RE.match(name)
                is_stacked_gu = (len(eff_gs) == 3 and m_match is not None and m_match["kind"] == "gate_up_proj")
                unstack = (not preserve_fused) and ((not is_stacked_gu) or did_sgu)

                # Pre-register ALL expected logical expert names for this nonempty parent tensor
                if unstack and len(eff_gs) == 3 and m_match is not None:
                    if m_match["kind"] == "gate_up_proj" and eff_gs[0] % 2 != 0:
                        return src_by_key, logical_universe, logical_boxes, {
                            "reason": "odd_gate_up_expert_axis",
                            "tensor": name,
                            "eff_global_shape": list(eff_gs),
                        }
                    for exp_lname, exp_lgs, exp_ldt, _ in _expand_logical_box(
                        name, eff_gs, dt, (0, 0, 0), eff_gs, unstack_moe=True
                    ):
                        prev_exp = logical_universe.get(exp_lname)
                        if prev_exp is not None and prev_exp != (exp_lgs, exp_ldt):
                            return src_by_key, logical_universe, logical_boxes, {
                                "reason": "source_logical_meta_conflict",
                                "tensor": exp_lname,
                                "prev": [list(prev_exp[0]), prev_exp[1]],
                                "cur": [list(exp_lgs), exp_ldt],
                            }
                        logical_universe[exp_lname] = (exp_lgs, exp_ldt)
                        logical_boxes.setdefault(exp_lname, [])

                for lname, lgs, ldt, lbox in _expand_logical_box(
                    name, eff_gs, dt, eff_off, eff_ls, unstack_moe=unstack
                ):
                    prev = logical_universe.get(lname)
                    if prev is not None and prev != (lgs, ldt):
                        return src_by_key, logical_universe, logical_boxes, {
                            "reason": "source_logical_meta_conflict",
                            "tensor": lname,
                            "prev": [list(prev[0]), prev[1]],
                            "cur": [list(lgs), ldt],
                        }
                    logical_universe[lname] = (lgs, ldt)
                    logical_boxes.setdefault(lname, []).append(lbox)

    # P0-1 (Round 5): Every declared globally nonempty parent tensor MUST have at least one nonempty
    # contributor — catch tensors whose only declared shards across all trainers are 0-volume!
    nonempty_parents = {skey[2] for skey in src_by_key}
    for pname, (pgs, pdt, p_preserve) in parent_meta.items():
        if _prod(pgs) > 0 and pname not in nonempty_parents:
            m_match = _STACKED_MOE_RE.match(pname)
            can_sgu = (not p_preserve) and (m_match is not None) and (m_match["kind"] == "gate_up_proj") and len(pgs) == 3 and (pgs[1] % 2 == 0)
            exp_gs = (2 * pgs[0], pgs[1] // 2, pgs[2]) if can_sgu else pgs
            exp_unstack = (not p_preserve) and (m_match is not None) and len(exp_gs) == 3 and ((m_match["kind"] != "gate_up_proj") or can_sgu)
            for exp_lname, exp_lgs, exp_ldt, _ in _expand_logical_box(
                pname, exp_gs, pdt, tuple(0 for _ in exp_gs), exp_gs, unstack_moe=exp_unstack
            ):
                logical_universe[exp_lname] = (exp_lgs, exp_ldt)
                logical_boxes.setdefault(exp_lname, [])

    return src_by_key, logical_universe, logical_boxes, None


def _check_source(
    artifact: TransferPlanArtifact,
) -> tuple[
    CheckResult,
    dict[tuple[int, str, str, tuple[int, ...]], dict[str, Any]],
    dict[str, tuple[tuple[int, ...], str]],
]:
    """SRC-CONSERVATION: Every declared nonempty source shard is packed completely & disjointly,
    and the global trainer source union covers every canonical logical tensor completely."""
    src_by_key, logical_universe, logical_boxes, err = _build_source_index(artifact)
    if err is not None:
        return CheckResult("PLAN-SOURCE", "COUNTEREXAMPLE", f"Malformed source meta ({err['reason']})", counterexample=err), src_by_key, logical_universe

    # 1. Collect all PackItems grouped by exact declaring source shard (rank, group_id, name, source_offset)
    packed_by_src: dict[tuple[int, str, str, tuple[int, ...]], list[dict[str, Any]]] = {k: [] for k in src_by_key}
    for w in artifact.windows:
        wid = int(w["window_id"])
        for r in range(artifact.num_trainers):
            for idx, item in enumerate(w["pack_items"][r]):
                skey = (r, str(item["group_id"]), str(item["name"]), tuple(int(x) for x in item["source_offset"]))
                if skey not in packed_by_src:
                    return (
                        CheckResult(
                            "PLAN-SOURCE",
                            "COUNTEREXAMPLE",
                            f"PackItem references undeclared source shard {skey} at w={wid}",
                            counterexample={
                                "reason": "pack_item_undeclared_source",
                                "rank": r,
                                "window": wid,
                                "pack_idx": idx,
                                "group_id": item["group_id"],
                                "name": item["name"],
                                "source_offset": item["source_offset"],
                            },
                        ),
                        src_by_key,
                        logical_universe,
                    )
                packed_by_src[skey].append(item)

    # 2. Per-shard exact source-to-pack conservation (catches dropped source shards & duplicate sub_offset!)
    shards_conserved = 0
    for skey, meta in src_by_key.items():
        items = packed_by_src[skey]
        if not items:
            return (
                CheckResult(
                    "PLAN-SOURCE",
                    "COUNTEREXAMPLE",
                    f"Nonempty source shard was never packed: rank={skey[0]} {skey[2]}@{list(skey[3])}",
                    counterexample={
                        "reason": "unpacked_source_shard",
                        "rank": skey[0],
                        "group_id": skey[1],
                        "name": skey[2],
                        "source_offset": list(skey[3]),
                        "local_shape": meta["local_shape"],
                    },
                ),
                src_by_key,
                logical_universe,
            )
        sgu_flags = {bool(it.get("split_gate_up", False)) for it in items}
        if len(sgu_flags) != 1:
            return (
                CheckResult(
                    "PLAN-SOURCE",
                    "COUNTEREXAMPLE",
                    f"Inconsistent split_gate_up flags across PackItems for {skey[2]}",
                    counterexample={"reason": "inconsistent_split_gate_up", "rank": skey[0], "name": skey[2]},
                ),
                src_by_key,
                logical_universe,
            )
        sgu = next(iter(sgu_flags))
        if sgu and not _is_legal_split_gate_up(meta):
            return (
                CheckResult(
                    "PLAN-SOURCE",
                    "COUNTEREXAMPLE",
                    f"Illegal split_gate_up=True on source shard {skey[2]} (shape={meta['global_shape']})",
                    counterexample={
                        "reason": "illegal_split_gate_up",
                        "rank": skey[0],
                        "name": skey[2],
                        "global_shape": meta["global_shape"],
                        "preserve_fused": bool(meta.get("preserve_fused", False)),
                    },
                ),
                src_by_key,
                logical_universe,
            )
        _eff_gs, _eff_off, eff_ls = _effective_source_geometry(meta, split_gate_up=sgu)
        exp_whole = [(tuple(0 for _ in eff_ls), eff_ls)]
        actual_sub_boxes = [
            (tuple(int(x) for x in it["sub_offset"]), tuple(int(x) for x in it["sub_shape"]))
            for it in items
        ]
        berr = _boxes_exact_equal(exp_whole, actual_sub_boxes, eff_ls)
        if berr is not None:
            berr.update({
                "reason": f"source_pack_conservation_failed:{berr['reason']}",
                "rank": skey[0],
                "group_id": skey[1],
                "name": skey[2],
                "source_offset": list(skey[3]),
            })
            return (
                CheckResult(
                    "PLAN-SOURCE",
                    "COUNTEREXAMPLE",
                    f"Source-to-pack conservation failed on rank={skey[0]} {skey[2]}: {berr['reason']}",
                    counterexample=berr,
                ),
                src_by_key,
                logical_universe,
            )
        shards_conserved += 1

    # 3. Global union coverage of every canonical logical tensor across trainers
    for lname, (lgs, _ldt) in logical_universe.items():
        cov_err = _boxes_cover_whole(logical_boxes[lname], lgs)
        if cov_err is not None:
            cov_err["tensor"] = lname
            return (
                CheckResult(
                    "PLAN-SOURCE",
                    "COUNTEREXAMPLE",
                    f"Trainer source shards do not cover full tensor {lname}",
                    counterexample=cov_err,
                ),
                src_by_key,
                logical_universe,
            )

    return (
        CheckResult(
            "PLAN-SOURCE",
            "VALIDATED",
            f"Independent source universe verified: {shards_conserved:,} trainer shards conserved 100% into pack items across {len(logical_universe):,} complete logical tensors",
            details={"shards_conserved": shards_conserved, "logical_tensors": len(logical_universe)},
        ),
        src_by_key,
        logical_universe,
    )


def _check_pack(
    artifact: TransferPlanArtifact,
    src_by_key: dict[tuple[int, str, str, tuple[int, ...]], dict[str, Any]],
) -> CheckResult:
    align = artifact.align
    bucket = artifact.bucket_size
    segs_checked = 0

    reconstructed_windows: list[StreamWindow] = []
    for w in artifact.windows:
        wid = int(w["window_id"])
        win_layouts: list[SlabLayout] = []
        for r in range(artifact.num_trainers):
            lay = w["layouts"][r]
            items = w["pack_items"][r]
            segs = lay["segments"]
            total_bytes = int(lay["total_bytes"])
            if total_bytes < 0 or total_bytes > bucket:
                return CheckResult("PLAN-PACK", "COUNTEREXAMPLE", f"Slab total_bytes OOB at w={wid} r={r}", counterexample={"reason": "slab_total_bytes_oob", "total_bytes": total_bytes, "bucket": bucket})
            if len(items) != len(segs):
                return CheckResult("PLAN-PACK", "COUNTEREXAMPLE", f"PackItem count != SlabSegment count at w={wid} r={r}", counterexample={"reason": "pack_item_count_mismatch"})

            intervals: list[tuple[int, int, Any]] = []
            slab_objs: list[Segment] = []
            for idx, (seg, item) in enumerate(zip(segs, items, strict=True)):
                segs_checked += 1
                if item.get("segment") != seg:
                    return CheckResult("PLAN-PACK", "COUNTEREXAMPLE", f"PackItem.segment != SlabLayout.segments[{idx}] at w={wid} r={r}", counterexample={"reason": "pack_item_segment_mismatch", "window": wid, "rank": r, "idx": idx})

                # PACK-MAP: exact source -> sub-slice -> segment coordinate correspondence
                skey = (r, str(item["group_id"]), str(item["name"]), tuple(int(x) for x in item["source_offset"]))
                src_meta = src_by_key.get(skey)
                if src_meta is None:
                    return CheckResult("PLAN-PACK", "COUNTEREXAMPLE", f"PackItem references unknown source shard {skey}", counterexample={"reason": "pack_item_unknown_source", "window": wid, "rank": r, "idx": idx})
                sgu = bool(item.get("split_gate_up", False))
                if sgu and not _is_legal_split_gate_up(src_meta):
                    return CheckResult("PLAN-PACK", "COUNTEREXAMPLE", f"Illegal split_gate_up=True at w={wid} r={r} idx={idx}", counterexample={"reason": "illegal_split_gate_up", "window": wid, "rank": r, "idx": idx, "name": item["name"]})

                eff_gs, eff_off, eff_ls = _effective_source_geometry(src_meta, split_gate_up=sgu)
                sub_off = tuple(int(x) for x in item["sub_offset"])
                sub_shp = tuple(int(x) for x in item["sub_shape"])
                if not _box_contains((tuple(0 for _ in eff_ls), eff_ls), (sub_off, sub_shp)):
                    return CheckResult(
                        "PLAN-PACK",
                        "COUNTEREXAMPLE",
                        f"PackItem sub-box OOB of source shard at w={wid} r={r} idx={idx}",
                        counterexample={"reason": "pack_sub_box_oob", "window": wid, "rank": r, "idx": idx, "sub_offset": list(sub_off), "sub_shape": list(sub_shp), "eff_local_shape": list(eff_ls)},
                    )
                exp_seg_off = tuple(eff_off[d] + sub_off[d] for d in range(len(eff_off)))
                if (
                    str(seg["name"]) != str(src_meta["name"])
                    or str(seg["dtype"]) != str(src_meta["dtype"])
                    or tuple(int(x) for x in seg["global_shape"]) != eff_gs
                    or tuple(int(x) for x in seg["offset"]) != exp_seg_off
                    or tuple(int(x) for x in seg["shape"]) != sub_shp
                ):
                    return CheckResult(
                        "PLAN-PACK",
                        "COUNTEREXAMPLE",
                        f"PACK-MAP coordinate mismatch at w={wid} r={r} idx={idx} ({seg['name']})",
                        counterexample={
                            "reason": "pack_map_coordinate_mismatch",
                            "window": wid,
                            "rank": r,
                            "idx": idx,
                            "expected_offset": list(exp_seg_off),
                            "actual_offset": seg["offset"],
                            "expected_shape": list(sub_shp),
                            "actual_shape": seg["shape"],
                            "expected_global_shape": list(eff_gs),
                            "actual_global_shape": seg["global_shape"],
                        },
                    )
                if bool(seg["transposed"]) and len(sub_shp) < 2:
                    return CheckResult("PLAN-PACK", "COUNTEREXAMPLE", f"Illegal transposed=True on <2D segment at w={wid} r={r} idx={idx}", counterexample={"reason": "illegal_transposed_ndim", "shape": list(sub_shp)})
                if bool(seg.get("unstack_moe", True)):
                    if bool(src_meta.get("preserve_fused", False)):
                        return CheckResult("PLAN-PACK", "COUNTEREXAMPLE", f"unstack_moe=True violates preserve_fused on {seg['name']}", counterexample={"reason": "unstack_violates_preserve_fused", "name": seg["name"]})
                    m_moe = _STACKED_MOE_RE.match(str(seg["name"]))
                    if len(eff_gs) == 3 and m_moe is not None and m_moe["kind"] == "gate_up_proj" and not sgu:
                        return CheckResult("PLAN-PACK", "COUNTEREXAMPLE", f"unstack_moe=True without split_gate_up on {seg['name']}", counterexample={"reason": "unstack_gate_up_without_split", "name": seg["name"]})

                isz = _dtype_itemsize(seg["dtype"])
                if isz is None or int(seg["itemsize"]) != isz:
                    return CheckResult("PLAN-PACK", "COUNTEREXAMPLE", f"Invalid segment itemsize at w={wid} r={r} idx={idx}", counterexample={"reason": "segment_itemsize_mismatch"})
                exp_nb = _prod(seg["shape"]) * isz
                st = int(seg["start"])
                nb = int(seg["nbytes"])
                if nb != exp_nb or nb <= 0:
                    return CheckResult("PLAN-PACK", "COUNTEREXAMPLE", f"Segment nbytes mismatch at w={wid} r={r} idx={idx}", counterexample={"reason": "segment_nbytes_mismatch", "expected": exp_nb, "actual": nb})
                if st < 0 or st % align != 0 or st % isz != 0 or st + nb > total_bytes:
                    return CheckResult("PLAN-PACK", "COUNTEREXAMPLE", f"Segment alignment/bounds violation at w={wid} r={r} idx={idx}", counterexample={"reason": "segment_alignment_or_bounds", "start": st, "nbytes": nb, "align": align, "total_bytes": total_bytes})
                intervals.append((st, st + nb, {"window": wid, "rank": r, "idx": idx, "name": seg["name"], "range": [st, st + nb]}))
                slab_objs.append(
                    Segment(
                        name=seg["name"],
                        global_shape=tuple(seg["global_shape"]),
                        offset=tuple(seg["offset"]),
                        shape=tuple(seg["shape"]),
                        dtype=getattr(torch, seg["dtype"]),
                        start=st,
                        transposed=bool(seg["transposed"]),
                        unstack_moe=bool(seg.get("unstack_moe", True)),
                    )
                )
            ov = _first_interval_overlap(intervals)
            if ov is not None:
                return CheckResult("PLAN-PACK", "COUNTEREXAMPLE", f"Publisher slab segments overlap at w={wid} r={r}", counterexample={"reason": "publisher_slab_overlap", "seg_a": ov[0], "seg_b": ov[1]})
            win_layouts.append(SlabLayout(segments=tuple(slab_objs), total_bytes=total_bytes, mode=lay.get("mode", artifact.layout_mode)))
        reconstructed_windows.append(StreamWindow(window_id=wid, layouts=tuple(win_layouts), pack_items=tuple(() for _ in win_layouts)))

    wire_id, _ = compress_stream_plan_wire(stream_plan_to_wire(reconstructed_windows))
    if wire_id != artifact.wire_plan_id:
        return CheckResult("PLAN-PACK", "COUNTEREXAMPLE", "wire_plan_id mismatch after roundtrip", counterexample={"reason": "wire_plan_id_mismatch", "expected": wire_id, "actual": artifact.wire_plan_id})

    return CheckResult(
        "PLAN-PACK",
        "VALIDATED",
        f"Verified {segs_checked:,} publisher slab segments: exact PACK-MAP coordinate provenance, {align}B alignment, bounds, 0 overlaps & wire_plan_id match",
        details={"segments_checked": segs_checked},
    )


