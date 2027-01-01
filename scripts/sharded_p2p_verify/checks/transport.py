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
"""Transport & installation checks: PLAN-READ, PLAN-PROVENANCE, PLAN-DEMAND, PLAN-INSTALL, and orchestrator.

Strict one-way dependency: ``transport -> structure -> geometry`` + ``..artifact``.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from ..artifact import TransferPlanArtifact
from .geometry import (
    EXPECTED_PLAN_CHECK_IDS,
    CheckResult,
    PlanCheckReport,
    _box_contains,
    _box_intersect,
    _box_numel,
    _boxes_cover_whole,
    _boxes_exact_equal,
    _check_stride_injective_and_bounds,
    _coalesce_intervals,
    _dtype_itemsize,
    _expand_logical_box,
    _expand_logical_segments,
    _first_interval_overlap,
    _independent_box_byte_runs,
    _intervals_covered_by,
    _prod,
    _swap_last2,
    _target_byte_range,
    _targets_provably_disjoint,
)
from .structure import _check_pack, _check_schedule, _check_schema, _check_source

def _check_read(artifact: TransferPlanArtifact) -> tuple[CheckResult, dict[str, int]]:
    total_desc = 0
    total_desc_bytes = 0
    recv_cap = int(artifact.bucket_size)
    for r_entry in artifact.readers:
        rr = int(r_entry["reader_rank"])
        per_win = r_entry["per_window_batches"]
        if len(per_win) != len(artifact.windows):
            return CheckResult("PLAN-READ", "COUNTEREXAMPLE", f"Reader {rr} window count mismatch"), {"descriptors_checked": total_desc, "descriptor_bytes": total_desc_bytes}
        for w_idx, batches in enumerate(per_win):
            w_art = artifact.windows[w_idx]
            for b_idx, batch in enumerate(batches):
                batch_total = batch.get("total_bytes")
                if isinstance(batch_total, bool) or not isinstance(batch_total, int) or batch_total < 0 or batch_total > recv_cap:
                    return CheckResult(
                        "PLAN-READ",
                        "COUNTEREXAMPLE",
                        f"Invalid ReadBatch.total_bytes={batch_total!r} (reader={rr}, w={w_idx}, b={b_idx}, cap={recv_cap})",
                        counterexample={"reason": "invalid_batch_total_bytes", "reader": rr, "window": w_idx, "batch": b_idx, "total_bytes": batch_total, "recv_cap": recv_cap},
                    ), {"descriptors_checked": total_desc, "descriptor_bytes": total_desc_bytes}
                seen_pubs: set[int] = set()
                batch_local_intervals: list[tuple[int, int, Any]] = []
                for plan in batch["plans"]:
                    pub = plan["publisher"]
                    if isinstance(pub, bool) or not isinstance(pub, int) or pub < 0 or pub >= artifact.num_trainers:
                        return CheckResult(
                            "PLAN-READ",
                            "COUNTEREXAMPLE",
                            f"Invalid publisher {pub!r} on reader {rr}",
                            counterexample={"reason": "invalid_publisher", "reader": rr, "window": w_idx, "batch": b_idx, "publisher": pub},
                        ), {"descriptors_checked": total_desc, "descriptor_bytes": total_desc_bytes}
                    if pub in seen_pubs:
                        return CheckResult(
                            "PLAN-READ",
                            "COUNTEREXAMPLE",
                            f"Duplicate publisher {pub} in single ReadBatch (reader={rr}, w={w_idx}, b={b_idx})",
                            counterexample={"reason": "duplicate_publisher_in_batch", "reader": rr, "window": w_idx, "batch": b_idx, "publisher": pub},
                        ), {"descriptors_checked": total_desc, "descriptor_bytes": total_desc_bytes}
                    seen_pubs.add(pub)

                    pub_lay = w_art["layouts"][pub]
                    pub_total = int(pub_lay["total_bytes"])
                    pub_seg_ranges = [(int(s["start"]), int(s["start"]) + int(s["nbytes"])) for s in pub_lay["segments"]]

                    desc_local_ranges: list[tuple[int, int]] = []
                    desc_remote_ranges: list[tuple[int, int]] = []
                    plan_sum = 0
                    for d_idx, rng in enumerate(plan["ranges"]):
                        lo, ro, nb = rng[0], rng[1], rng[2]
                        if (
                            isinstance(lo, bool) or not isinstance(lo, int)
                            or isinstance(ro, bool) or not isinstance(ro, int)
                            or isinstance(nb, bool) or not isinstance(nb, int)
                        ):
                            return CheckResult(
                                "PLAN-READ",
                                "COUNTEREXAMPLE",
                                f"Non-integer RDMA descriptor (reader={rr}, w={w_idx}, b={b_idx}, pub={pub}, d={d_idx})",
                                counterexample={"reason": "non_int_rdma_descriptor", "range": list(rng)},
                            ), {"descriptors_checked": total_desc, "descriptor_bytes": total_desc_bytes}
                        total_desc += 1
                        total_desc_bytes += nb
                        plan_sum += nb
                        if nb <= 0 or lo < 0 or ro < 0 or lo + nb > batch_total or lo + nb > recv_cap or ro + nb > pub_total:
                            return CheckResult(
                                "PLAN-READ",
                                "COUNTEREXAMPLE",
                                f"RDMA descriptor OOB (reader={rr}, w={w_idx}, b={b_idx}, pub={pub}, d={d_idx})",
                                counterexample={"reason": "rdma_descriptor_oob", "range": [lo, ro, nb], "batch_total": batch_total, "recv_cap": recv_cap, "pub_total": pub_total},
                            ), {"descriptors_checked": total_desc, "descriptor_bytes": total_desc_bytes}
                        desc_local_ranges.append((lo, lo + nb))
                        desc_remote_ranges.append((ro, ro + nb))
                        batch_local_intervals.append((lo, lo + nb, {"pub": pub, "desc_idx": d_idx, "range": [lo, lo + nb]}))

                    if plan_sum != int(plan["nbytes"]):
                        return CheckResult(
                            "PLAN-READ",
                            "COUNTEREXAMPLE",
                            f"ReadPlan.nbytes mismatch (reader={rr}, w={w_idx}, b={b_idx}, pub={pub})",
                            counterexample={"reason": "read_plan_nbytes_mismatch", "expected": plan_sum, "actual": plan["nbytes"]},
                        ), {"descriptors_checked": total_desc, "descriptor_bytes": total_desc_bytes}

                    uncov_rem = _intervals_covered_by(desc_remote_ranges, pub_seg_ranges)
                    if uncov_rem is not None:
                        return CheckResult(
                            "PLAN-READ",
                            "COUNTEREXAMPLE",
                            f"Descriptor reads outside publisher slab segments (reader={rr}, w={w_idx}, pub={pub})",
                            counterexample={"reason": "descriptor_remote_outside_slab", "uncovered_remote": list(uncov_rem)},
                        ), {"descriptors_checked": total_desc, "descriptor_bytes": total_desc_bytes}

                    recv_seg_ranges: list[tuple[int, int]] = []
                    for s_idx, seg in enumerate(plan["segments"]):
                        isz = _dtype_itemsize(seg["dtype"])
                        if isz is None or int(seg["itemsize"]) != isz:
                            return CheckResult("PLAN-READ", "COUNTEREXAMPLE", f"Recv segment itemsize mismatch (r={rr}, w={w_idx}, s={s_idx})"), {"descriptors_checked": total_desc, "descriptor_bytes": total_desc_bytes}
                        exp_nb = _prod(seg["shape"]) * isz
                        st, nb = int(seg["start"]), int(seg["nbytes"])
                        if nb != exp_nb or nb <= 0 or st < 0 or st % isz != 0 or st + nb > batch_total or st + nb > recv_cap:
                            return CheckResult(
                                "PLAN-READ",
                                "COUNTEREXAMPLE",
                                f"Recv segment alignment/bounds error (r={rr}, w={w_idx}, pub={pub}, s={s_idx})",
                                counterexample={"reason": "recv_segment_invalid", "start": st, "nbytes": nb, "itemsize": isz, "batch_total": batch_total, "recv_cap": recv_cap},
                            ), {"descriptors_checked": total_desc, "descriptor_bytes": total_desc_bytes}
                        recv_seg_ranges.append((st, st + nb))

                    if _coalesce_intervals(desc_local_ranges) != _coalesce_intervals(recv_seg_ranges):
                        return CheckResult(
                            "PLAN-READ",
                            "COUNTEREXAMPLE",
                            f"Descriptor local ranges != receive segment ranges (r={rr}, w={w_idx}, b={b_idx}, pub={pub})",
                            counterexample={
                                "reason": "descriptor_recv_segment_mismatch",
                                "desc_ranges": _coalesce_intervals(desc_local_ranges),
                                "recv_ranges": _coalesce_intervals(recv_seg_ranges),
                            },
                        ), {"descriptors_checked": total_desc, "descriptor_bytes": total_desc_bytes}

                expected_batch_total = max((hi for _, hi, _ in batch_local_intervals), default=0)
                if batch_total != expected_batch_total:
                    return CheckResult(
                        "PLAN-READ",
                        "COUNTEREXAMPLE",
                        f"ReadBatch.total_bytes={batch_total} != max local end {expected_batch_total} (r={rr}, w={w_idx}, b={b_idx})",
                        counterexample={"reason": "batch_total_bytes_mismatch", "reader": rr, "window": w_idx, "batch": b_idx, "recorded": batch_total, "expected": expected_batch_total},
                    ), {"descriptors_checked": total_desc, "descriptor_bytes": total_desc_bytes}

                ov = _first_interval_overlap(batch_local_intervals)
                if ov is not None:
                    return CheckResult(
                        "PLAN-READ",
                        "COUNTEREXAMPLE",
                        f"Concurrent RDMA local-buffer write overlap (r={rr}, w={w_idx}, b={b_idx})",
                        counterexample={"reason": "concurrent_rdma_local_overlap", "a": ov[0], "b": ov[1]},
                    ), {"descriptors_checked": total_desc, "descriptor_bytes": total_desc_bytes}

    return CheckResult(
        "PLAN-READ",
        "VALIDATED",
        f"Verified {total_desc:,} RDMA descriptors ({total_desc_bytes:,} B): unique publishers, 0 concurrent local overlaps & exact descriptor==recv_segment byte equality",
        details={"descriptors_checked": total_desc, "descriptor_bytes": total_desc_bytes},
    ), {"descriptors_checked": total_desc, "descriptor_bytes": total_desc_bytes}


def _check_provenance(artifact: TransferPlanArtifact) -> CheckResult:
    """Exact mixed-radix READ-MAP byte-for-byte provenance: P_src(remote + j) == D_dst(local + j).

    For every receive segment Q in every ReadPlan, resolves its unique publisher slab segment P,
    independently computes the exact piecewise-affine local->remote byte runs via mixed-radix
    stored coordinates, and runs an exact O((R + K) log(R + K)) two-pointer sweep against the
    actual RDMA descriptors ``plan.ranges``. Proves exact byte identity for EVERY possible payload.
    """
    bytes_proved = 0
    runs_proved = 0
    segs_proved = 0

    for r_entry in artifact.readers:
        rr = int(r_entry["reader_rank"])
        for w_idx, batches in enumerate(r_entry["per_window_batches"]):
            w_art = artifact.windows[w_idx]
            for b_idx, batch in enumerate(batches):
                for plan in batch["plans"]:
                    pub = plan["publisher"]
                    if isinstance(pub, bool) or not isinstance(pub, int) or pub < 0 or pub >= artifact.num_trainers:
                        return CheckResult(
                            "PLAN-PROVENANCE",
                            "COUNTEREXAMPLE",
                            f"Invalid publisher {pub!r} on reader {rr} (w={w_idx}, b={b_idx})",
                            counterexample={"reason": "invalid_publisher", "reader": rr, "window": w_idx, "batch": b_idx, "publisher": pub},
                        )
                    pub_segs = w_art["layouts"][pub]["segments"]
                    # Index publisher segments by (name, dtype, global_shape) for fast lookup
                    pub_by_name: dict[str, list[dict[str, Any]]] = {}
                    for ps in pub_segs:
                        pub_by_name.setdefault(str(ps["name"]), []).append(ps)

                    # 1. Independently derive exact expected piecewise-affine map:
                    #    expected_runs = sorted list of (local_lo, local_hi, remote_lo) with slope +1.
                    expected_runs: list[tuple[int, int, int]] = []
                    recv_local_intervals: list[tuple[int, int, Any]] = []
                    for s_idx, qseg in enumerate(plan["segments"]):
                        segs_proved += 1
                        qname = str(qseg["name"])
                        qgs = tuple(int(x) for x in qseg["global_shape"])
                        qoff = tuple(int(x) for x in qseg["offset"])
                        qshp = tuple(int(x) for x in qseg["shape"])
                        qdt = str(qseg["dtype"])
                        qisz = _dtype_itemsize(qdt)
                        if qisz is None:
                            return CheckResult("PLAN-PROVENANCE", "COUNTEREXAMPLE", f"Unknown dtype {qdt} on recv segment")
                        q_start = int(qseg["start"])
                        q_nb = int(qseg["nbytes"])
                        recv_local_intervals.append((q_start, q_start + q_nb, {"s_idx": s_idx, "name": qname}))

                        # Find publisher segment(s) in this window containing Q's exact logical box & metadata
                        matches = [
                            ps
                            for ps in pub_by_name.get(qname, ())
                            if str(ps["dtype"]) == qdt
                            and tuple(int(x) for x in ps["global_shape"]) == qgs
                            and bool(ps["transposed"]) == bool(qseg["transposed"])
                            and bool(ps.get("unstack_moe", True)) == bool(qseg.get("unstack_moe", True))
                            and _box_contains(
                                (tuple(int(x) for x in ps["offset"]), tuple(int(x) for x in ps["shape"])),
                                (qoff, qshp),
                            )
                        ]
                        if not matches:
                            return CheckResult(
                                "PLAN-PROVENANCE",
                                "COUNTEREXAMPLE",
                                f"Recv segment {qname} has no compatible publisher slab segment (r={rr}, w={w_idx}, pub={pub})",
                                counterexample={
                                    "reason": "no_matching_publisher_segment",
                                    "reader": rr,
                                    "window": w_idx,
                                    "batch": b_idx,
                                    "publisher": pub,
                                    "recv_seg": qseg,
                                },
                            )
                        # If multiple identical replicas exist on same publisher, prefer the one whose byte range
                        # matches the descriptor covering q_start; otherwise take unique match.
                        pseg = matches[0]
                        if len(matches) > 1:
                            for cand in matches:
                                p_lo, p_hi = int(cand["start"]), int(cand["start"]) + int(cand["nbytes"])
                                if any(
                                    int(d[0]) <= q_start < int(d[0]) + int(d[2])
                                    and p_lo <= int(d[1]) + (q_start - int(d[0])) < p_hi
                                    for d in plan["ranges"]
                                ):
                                    pseg = cand
                                    break

                        p_off = tuple(int(x) for x in pseg["offset"])
                        p_shp = tuple(int(x) for x in pseg["shape"])
                        inner_off = tuple(qoff[d] - p_off[d] for d in range(len(qoff)))
                        if bool(pseg["transposed"]):
                            container = _swap_last2(p_shp)
                            s_inner = _swap_last2(inner_off)
                            s_shape = _swap_last2(qshp)
                        else:
                            container = p_shp
                            s_inner = inner_off
                            s_shape = qshp

                        p_start = int(pseg["start"])
                        cur_local = q_start
                        for rel_remote, run_nb in _independent_box_byte_runs(container, s_inner, s_shape, qisz):
                            expected_runs.append((cur_local, cur_local + run_nb, p_start + rel_remote))
                            cur_local += run_nb
                        if cur_local != q_start + q_nb:
                            return CheckResult(
                                "PLAN-PROVENANCE",
                                "COUNTEREXAMPLE",
                                f"Mixed-radix run byte count mismatch on {qname}",
                                counterexample={"reason": "mixed_radix_nbytes_mismatch", "expected": q_nb, "actual": cur_local - q_start},
                            )

                    ov_recv = _first_interval_overlap(recv_local_intervals)
                    if ov_recv is not None:
                        return CheckResult(
                            "PLAN-PROVENANCE",
                            "COUNTEREXAMPLE",
                            f"Overlapping receive segments in ReadPlan (r={rr}, w={w_idx}, b={b_idx}, pub={pub})",
                            counterexample={"reason": "recv_segments_overlap", "a": ov_recv[0], "b": ov_recv[1]},
                        )

                    # 2. Sort both expected provenance runs & actual RDMA descriptors by local_offset
                    expected_runs.sort(key=lambda x: x[0])
                    actual_descs = sorted(
                        [(int(d[0]), int(d[0]) + int(d[2]), int(d[1])) for d in plan["ranges"]],
                        key=lambda x: x[0],
                    )

                    # 3. Exact linear two-pointer affine slope-1 sweep over EVERY byte
                    ei, di = 0, 0
                    e_pos = expected_runs[0][0] if expected_runs else 0
                    d_pos = actual_descs[0][0] if actual_descs else 0
                    while ei < len(expected_runs) and di < len(actual_descs):
                        e_lo, e_hi, e_ro = expected_runs[ei]
                        d_lo, d_hi, d_ro = actual_descs[di]
                        if e_pos < e_lo:
                            e_pos = e_lo
                        if d_pos < d_lo:
                            d_pos = d_lo
                        if e_pos != d_pos:
                            return CheckResult(
                                "PLAN-PROVENANCE",
                                "COUNTEREXAMPLE",
                                f"Local byte coverage gap between descriptors and recv segments (r={rr}, w={w_idx}, b={b_idx}, pub={pub})",
                                counterexample={
                                    "reason": "provenance_local_offset_gap",
                                    "reader": rr,
                                    "window": w_idx,
                                    "batch": b_idx,
                                    "publisher": pub,
                                    "expected_local_pos": e_pos,
                                    "actual_local_pos": d_pos,
                                },
                            )
                        span_end = min(e_hi, d_hi)
                        # On [e_pos, span_end), both maps have slope +1 => pointwise identical iff
                        # (d_ro - d_lo) == (e_ro - e_lo)!
                        actual_rem_at_pos = d_ro + (e_pos - d_lo)
                        expected_rem_at_pos = e_ro + (e_pos - e_lo)
                        if actual_rem_at_pos != expected_rem_at_pos:
                            return CheckResult(
                                "PLAN-PROVENANCE",
                                "COUNTEREXAMPLE",
                                (
                                    f"Byte-provenance mismatch at local_byte={e_pos} "
                                    f"(actual remote={actual_rem_at_pos} != expected remote={expected_rem_at_pos}, "
                                    f"r={rr}, w={w_idx}, b={b_idx}, pub={pub})"
                                ),
                                counterexample={
                                    "reason": "byte_provenance_mismatch",
                                    "reader": rr,
                                    "window": w_idx,
                                    "batch": b_idx,
                                    "publisher": pub,
                                    "local_byte": e_pos,
                                    "mismatch_nbytes": span_end - e_pos,
                                    "actual_remote_byte": actual_rem_at_pos,
                                    "expected_remote_byte": expected_rem_at_pos,
                                },
                            )
                        bytes_proved += span_end - e_pos
                        runs_proved += 1
                        e_pos = span_end
                        d_pos = span_end
                        if e_pos == e_hi:
                            ei += 1
                        if d_pos == d_hi:
                            di += 1

                    if ei != len(expected_runs) or di != len(actual_descs):
                        return CheckResult(
                            "PLAN-PROVENANCE",
                            "COUNTEREXAMPLE",
                            f"Trailing unmatched provenance runs or RDMA descriptors (r={rr}, w={w_idx}, b={b_idx}, pub={pub})",
                            counterexample={
                                "reason": "provenance_trailing_mismatch",
                                "reader": rr,
                                "window": w_idx,
                                "batch": b_idx,
                                "publisher": pub,
                                "remaining_expected": len(expected_runs) - ei,
                                "remaining_actual": len(actual_descs) - di,
                            },
                        )

    return CheckResult(
        "PLAN-PROVENANCE",
        "PROVED",
        f"Exact mixed-radix READ-MAP byte provenance proved for {bytes_proved:,} B across {runs_proved:,} affine byte runs ({segs_proved:,} recv segments): P_src(remote+j) == D_dst(local+j) for all payloads",
        details={"bytes_proved": bytes_proved, "affine_runs_proved": runs_proved, "recv_segments_proved": segs_proved},
    )


def _collect_emitted_universe(artifact: TransferPlanArtifact) -> tuple[dict[str, tuple[tuple[int, ...], str]], Optional[dict[str, Any]]]:
    emitted: dict[str, tuple[tuple[int, ...], str]] = {}
    for w in artifact.windows:
        for r in range(artifact.num_trainers):
            for seg in w["layouts"][r]["segments"]:
                for tname, gs, dt, _box in _expand_logical_segments(seg):
                    prev = emitted.get(tname)
                    if prev is not None and prev != (gs, dt):
                        return emitted, {"reason": "emitted_tensor_meta_conflict", "tensor": tname, "prev": [list(prev[0]), prev[1]], "cur": [list(gs), dt]}
                    emitted[tname] = (gs, dt)
    return emitted, None


def _check_demand(
    artifact: TransferPlanArtifact,
    source_universe: dict[str, tuple[tuple[int, ...], str]],
) -> tuple[CheckResult, int]:
    emitted, conflict = _collect_emitted_universe(artifact)
    if conflict is not None:
        return CheckResult("PLAN-DEMAND", "COUNTEREXAMPLE", f"Emitted tensor metadata conflict: {conflict['tensor']}", counterexample=conflict), len(source_universe)

    # Verify emitted universe matches independent source logical universe (no vanished/ghost tensors)
    if emitted != source_universe:
        missing = sorted(set(source_universe) - set(emitted))
        extra = sorted(set(emitted) - set(source_universe))
        meta_diff = sorted(k for k in set(source_universe) & set(emitted) if source_universe[k] != emitted[k])
        return (
            CheckResult(
                "PLAN-DEMAND",
                "COUNTEREXAMPLE",
                "Emitted slab universe diverges from independent source logical universe",
                counterexample={
                    "reason": "emitted_vs_source_universe_mismatch",
                    "missing_from_slabs": missing[:8],
                    "ghost_in_slabs": extra[:8],
                    "meta_diff": meta_diff[:8],
                },
            ),
            len(source_universe),
        )

    checks = 0
    for r_entry in artifact.readers:
        rr = int(r_entry["reader_rank"])
        dem = r_entry["demands"]
        entries = dem.get("entries", {})

        recv_by_tensor: dict[str, list[tuple[tuple[int, ...], tuple[int, ...]]]] = {}
        for batches in r_entry["per_window_batches"]:
            for batch in batches:
                for plan in batch["plans"]:
                    for seg in plan["segments"]:
                        for tname, gs, dt, box in _expand_logical_segments(seg):
                            if tname not in source_universe:
                                return CheckResult("PLAN-DEMAND", "COUNTEREXAMPLE", f"Received unemitted tensor {tname} on reader {rr}", counterexample={"reason": "received_unemitted_tensor", "tensor": tname}), len(source_universe)
                            egs, edt = source_universe[tname]
                            if gs != egs or dt != edt:
                                return CheckResult("PLAN-DEMAND", "COUNTEREXAMPLE", f"Received metadata mismatch on {tname}", counterexample={"reason": "recv_meta_mismatch", "tensor": tname}), len(source_universe)
                            recv_by_tensor.setdefault(tname, []).append(box)

        for tname, entry in entries.items():
            if entry["kind"] != "SKIP" and tname not in source_universe:
                return CheckResult("PLAN-DEMAND", "COUNTEREXAMPLE", f"Demanded nonexistent tensor {tname} on reader {rr}", counterexample={"reason": "nonexistent_demanded_tensor", "reader": rr, "tensor": tname}), len(source_universe)

        for tname, (gs, _dt) in source_universe.items():
            entry = entries.get(tname)
            kind = entry["kind"] if entry is not None else "WHOLE"
            got = recv_by_tensor.get(tname, [])
            checks += 1
            if kind == "SKIP":
                if got:
                    return CheckResult("PLAN-DEMAND", "COUNTEREXAMPLE", f"Delivered {len(got)} segment(s) for SKIP tensor {tname} on reader {rr}", counterexample={"reason": "delivered_for_skip", "reader": rr, "tensor": tname}), len(source_universe)
                continue
            if kind == "WHOLE":
                exp = [(tuple(0 for _ in gs), gs)]
            else:
                exp = [(tuple(int(x) for x in b[0]), tuple(int(x) for x in b[1])) for b in entry["boxes"]]
            err = _boxes_exact_equal(exp, got, gs)
            if err is not None:
                err.update({"reader": rr, "tensor": tname, "demand_kind": kind})
                return CheckResult("PLAN-DEMAND", "COUNTEREXAMPLE", f"Demand coverage mismatch on {tname} (reader={rr}, kind={kind}): {err['reason']}", counterexample=err), len(source_universe)

    return CheckResult(
        "PLAN-DEMAND",
        "VALIDATED",
        f"Exact deterministic Nd box-set coverage verified against independent source universe across {checks:,} (reader, tensor) pairs ({len(source_universe):,} tensors): 0 SKIP leaks, 0 overlaps, 0 holes",
        details={"pairs_checked": checks, "logical_tensors": len(source_universe)},
    ), len(source_universe)


def _check_install(
    artifact: TransferPlanArtifact,
    source_universe: dict[str, tuple[tuple[int, ...], str]],
) -> CheckResult:
    targets_checked = 0
    box_demands_checked = 0
    for r_entry in artifact.readers:
        rr = int(r_entry["reader_rank"])
        entries = r_entry["demands"].get("entries", {})
        scatter_map = r_entry.get("scatter_targets") or {}
        per_storage: dict[tuple[str, str], list[tuple[str, dict[str, Any], int]]] = {}

        # P0-2: Every declared scatter_target MUST correspond to an explicit BOX/BOXES demand!
        # Reject undeclared, WHOLE, SKIP, or default-WHOLE scatter targets (production WeightInstaller
        # dispatches by scatter_target map, so an unchecked target can silently alias/corrupt storage).
        for st_name, st_list in scatter_map.items():
            if not st_list:
                return CheckResult(
                    "PLAN-INSTALL",
                    "COUNTEREXAMPLE",
                    f"Empty scatter_targets list declared for {st_name} on reader {rr}",
                    counterexample={"reason": "empty_scatter_target_entry", "reader": rr, "tensor": st_name},
                )
            dem_entry = entries.get(st_name)
            if dem_entry is None or dem_entry.get("kind") not in ("BOX", "BOXES"):
                return CheckResult(
                    "PLAN-INSTALL",
                    "COUNTEREXAMPLE",
                    f"Scatter target declared for non-BOX demand {st_name} (kind={dem_entry.get('kind') if dem_entry else 'IMPLICIT_WHOLE'}) on reader {rr}",
                    counterexample={
                        "reason": "scatter_target_for_non_box_demand",
                        "reader": rr,
                        "tensor": st_name,
                        "demand_kind": dem_entry.get("kind") if dem_entry else "IMPLICIT_WHOLE",
                    },
                )

        for tname, entry in entries.items():
            if entry["kind"] not in ("BOX", "BOXES"):
                continue
            box_demands_checked += 1
            if tname not in source_universe:
                return CheckResult("PLAN-INSTALL", "COUNTEREXAMPLE", f"BOX demand for unemitted tensor {tname}", counterexample={"reason": "box_demand_unemitted", "reader": rr, "tensor": tname})
            tlist = scatter_map.get(tname)
            if not tlist:
                return CheckResult(
                    "PLAN-INSTALL",
                    "COUNTEREXAMPLE",
                    f"Missing or empty scatter_targets for BOX demand {tname} on reader {rr}",
                    counterexample={"reason": "box_demand_missing_or_empty_scatter_target", "reader": rr, "tensor": tname},
                )
            gs, exp_dt = source_universe[tname]
            exp_isz = _dtype_itemsize(exp_dt)
            exp_boxes = [(tuple(int(x) for x in b[0]), tuple(int(x) for x in b[1])) for b in entry["boxes"]]
            tgt_boxes = [(tuple(int(x) for x in t["box"][0]), tuple(int(x) for x in t["box"][1])) for t in tlist]
            berr = _boxes_exact_equal(exp_boxes, tgt_boxes, gs)
            if berr is not None:
                berr.update({"reason": "scatter_target_boxes_diverge_from_demand", "reader": rr, "tensor": tname})
                return CheckResult("PLAN-INSTALL", "COUNTEREXAMPLE", f"Scatter target boxes diverge from demand on {tname} (reader={rr})", counterexample=berr)

            for idx, tgt in enumerate(tlist):
                targets_checked += 1
                if tgt["dtype"] != exp_dt:
                    return CheckResult("PLAN-INSTALL", "COUNTEREXAMPLE", f"Scatter dtype mismatch on {tname}", counterexample={"reason": "scatter_dtype_mismatch", "expected": exp_dt, "actual": tgt["dtype"]})
                if exp_isz is None or int(tgt["itemsize"]) != exp_isz:
                    return CheckResult("PLAN-INSTALL", "COUNTEREXAMPLE", f"Scatter itemsize mismatch on {tname}", counterexample={"reason": "scatter_itemsize_mismatch", "expected": exp_isz, "actual": tgt["itemsize"]})
                if tuple(int(x) for x in tgt["shape"]) != tuple(int(x) for x in tgt["box"][1]):
                    return CheckResult("PLAN-INSTALL", "COUNTEREXAMPLE", f"Scatter shape != box shape on {tname}", counterexample={"reason": "scatter_shape_mismatch"})
                serr = _check_stride_injective_and_bounds(
                    tgt["shape"],
                    tgt["stride"],
                    exp_isz,
                    int(tgt.get("storage_base_delta", 0)),
                    int(tgt["storage_offset"]),
                    int(tgt["storage_nbytes"]),
                )
                if serr is not None:
                    serr.update({"reader": rr, "tensor": tname, "target_idx": idx})
                    return CheckResult("PLAN-INSTALL", "COUNTEREXAMPLE", f"Scatter stride/bounds violation on {tname}: {serr['reason']}", counterexample=serr)

                skey = (str(tgt["device"]), str(tgt["storage_id"]))
                per_storage.setdefault(skey, []).append((tname, tgt, exp_isz))

        for skey, items in per_storage.items():
            for i in range(len(items)):
                na, ta, ia = items[i]
                for j in range(i + 1, len(items)):
                    nb, tb, ib = items[j]
                    if not _targets_provably_disjoint(ta, ia, tb, ib):
                        return CheckResult(
                            "PLAN-INSTALL",
                            "COUNTEREXAMPLE",
                            f"Physical storage alias between {na} and {nb} on {skey} (reader={rr})",
                            counterexample={
                                "reason": "physical_storage_alias_overwrite",
                                "reader": rr,
                                "storage": [skey[0], skey[1]],
                                "tensor_a": na,
                                "tensor_b": nb,
                                "range_a": list(_target_byte_range(ta, ia)),
                                "range_b": list(_target_byte_range(tb, ib)),
                            },
                        )

    if box_demands_checked == 0:
        return CheckResult("PLAN-INSTALL", "NOT_APPLICABLE", "No BOX/BOXES scatter demands in artifact (WHOLE-only plan)")
    return CheckResult(
        "PLAN-INSTALL",
        "VALIDATED",
        f"Verified {targets_checked:,} scatter targets ({box_demands_checked:,} BOX demands): exact box cover, stride injectivity, bounds & 0 physical storage aliases",
        details={"targets_checked": targets_checked, "box_demands_checked": box_demands_checked},
    )


def check_transfer_plan(artifact: TransferPlanArtifact) -> PlanCheckReport:
    """Run all 8 independent deterministic structural & exact byte-provenance checks (zero Z3)."""
    t0 = time.perf_counter()
    o_schema = _check_schema(artifact)
    schema_reason = o_schema.counterexample.get("reason") if isinstance(o_schema.counterexample, dict) else None
    if o_schema.status == "COUNTEREXAMPLE" and schema_reason != "semantic_plan_id_mismatch":
        obs = [o_schema] + [
            CheckResult(
                oid,
                "COUNTEREXAMPLE",
                f"Aborted due to PLAN-SCHEMA precondition failure ({schema_reason})",
                counterexample={"reason": "schema_precondition_failed", "cause": o_schema.counterexample},
            )
            for oid in EXPECTED_PLAN_CHECK_IDS
            if oid != "PLAN-SCHEMA"
        ]
        return PlanCheckReport(
            scenario=artifact.scenario,
            all_passed=False,
            obligations=obs,
            stats={
                "logical_tensors": 0,
                "descriptors_checked": 0,
                "descriptor_bytes": 0,
                "bytes_provenance_proved": 0,
                "wall_time_s": round(time.perf_counter() - t0, 5),
            },
        )

    o_sched = _check_schedule(artifact)
    o_source, src_by_key, source_universe = _check_source(artifact)
    o_pack = _check_pack(artifact, src_by_key)
    o_read, read_stats = _check_read(artifact)
    o_prov = _check_provenance(artifact)
    o_demand, n_tensors = _check_demand(artifact, source_universe)
    o_install = _check_install(artifact, source_universe)

    obs = [o_schema, o_sched, o_source, o_pack, o_read, o_prov, o_demand, o_install]
    all_ok = (
        o_prov.status == "PROVED"
        and o_install.status in ("VALIDATED", "NOT_APPLICABLE")
        and all(o.status in ("PROVED", "VALIDATED") for o in obs if o.obligation_id != "PLAN-INSTALL")
    )
    return PlanCheckReport(
        scenario=artifact.scenario,
        all_passed=all_ok,
        obligations=obs,
        stats={
            "logical_tensors": n_tensors,
            "descriptors_checked": read_stats["descriptors_checked"],
            "descriptor_bytes": read_stats["descriptor_bytes"],
            "bytes_provenance_proved": o_prov.details.get("bytes_proved", 0),
            "wall_time_s": round(time.perf_counter() - t0, 5),
        },
    )

