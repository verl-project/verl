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
"""Independent N-D box, interval, mixed-radix, MoE expansion, stride/alias math, and report types.

Zero Z3 dependencies; never imports from ``synthesis`` or ``capture``.
Note: the mixed-radix provenance sweep runs in output-sensitive ``O((R + K) log(R + K))``;
general N-D box-set equality/cover helpers use exact coordinate compression over box endpoints.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import torch

from ..artifact import EXPECTED_PLAN_CHECK_IDS, EXPECTED_PLAN_CHECK_SET

_STACKED_MOE_RE = re.compile(
    r"^(?P<prefix>.+)\.mlp\.experts\.(?P<kind>gate_up_proj|down_proj)(?:\.(?P<key>\w+))?$"
)



@dataclass
class CheckResult:
    obligation_id: str
    status: str  # PROVED | VALIDATED | BOUNDED_SAFE | OBSERVED_PASS | NOT_APPLICABLE | COUNTEREXAMPLE | INCONCLUSIVE
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    counterexample: Optional[dict[str, Any]] = None


@dataclass
class PlanCheckReport:
    scenario: str
    all_passed: bool
    obligations: list[CheckResult]
    stats: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "all_passed": self.all_passed,
            "obligations": [
                {
                    "obligation_id": o.obligation_id,
                    "status": o.status,
                    "summary": o.summary,
                    "details": o.details,
                    "counterexample": o.counterexample,
                }
                for o in self.obligations
            ],
            "stats": self.stats,
        }


# ---------------------------------------------------------------------------
# Pure deterministic geometry, mixed-radix & interval helpers (zero Z3)
# ---------------------------------------------------------------------------

def _dtype_itemsize(dtype_str: str) -> Optional[int]:
    dt = getattr(torch, dtype_str, None)
    if not isinstance(dt, torch.dtype):
        return None
    return int(torch.empty((), dtype=dt).element_size())


def _prod(dims: Sequence[int]) -> int:
    return math.prod(int(d) for d in dims) if dims else 1


def _swap_last2(dims: Sequence[int]) -> tuple[int, ...]:
    if len(dims) < 2:
        return tuple(int(d) for d in dims)
    return (*tuple(int(d) for d in dims[:-2]), int(dims[-1]), int(dims[-2]))


def _box_numel(box: tuple[tuple[int, ...], tuple[int, ...]]) -> int:
    _off, shp = box
    if any(s <= 0 for s in shp):
        return 0
    return _prod(shp)


def _box_intersect(
    a: tuple[tuple[int, ...], tuple[int, ...]],
    b: tuple[tuple[int, ...], tuple[int, ...]],
) -> Optional[tuple[tuple[int, ...], tuple[int, ...]]]:
    ao, ash = a
    bo, bsh = b
    if len(ao) != len(bo):
        return None
    lo = tuple(max(ao[d], bo[d]) for d in range(len(ao)))
    hi = tuple(min(ao[d] + ash[d], bo[d] + bsh[d]) for d in range(len(ao)))
    if any(hi[d] <= lo[d] for d in range(len(ao))):
        return None
    return lo, tuple(hi[d] - lo[d] for d in range(len(ao)))


def _box_contains(
    outer: tuple[tuple[int, ...], tuple[int, ...]],
    inner: tuple[tuple[int, ...], tuple[int, ...]],
) -> bool:
    oo, osh = outer
    io, ish = inner
    if len(oo) != len(io) or len(osh) != len(ish):
        return False
    return all(ish[d] > 0 and oo[d] <= io[d] and io[d] + ish[d] <= oo[d] + osh[d] for d in range(len(oo)))


def _boxes_exact_equal(
    expected_boxes: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    actual_boxes: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    global_shape: tuple[int, ...],
) -> Optional[dict[str, Any]]:
    """Exact O(|A|*|B|*d) Nd box-set equality without Z3.

    Theorem: If A_i are pairwise disjoint finite sets and B_j are pairwise disjoint finite sets,
    then union(A) == union(B) iff sum(|A_i|) == sum(|B_j|) == sum_{i,j} |A_i cap B_j|.
    """
    ndim = len(global_shape)
    for tag, blist in (("expected", expected_boxes), ("actual", actual_boxes)):
        for i, (off, shp) in enumerate(blist):
            if len(off) != ndim or len(shp) != ndim:
                return {"reason": f"{tag}_box_ndim_mismatch", "box_idx": i, "box": [list(off), list(shp)], "global_shape": list(global_shape)}
            for d in range(ndim):
                if shp[d] <= 0 or off[d] < 0 or off[d] + shp[d] > global_shape[d]:
                    return {"reason": f"{tag}_box_oob_or_empty", "box_idx": i, "dim": d, "box": [list(off), list(shp)], "global_shape": list(global_shape)}
        for i in range(len(blist)):
            for j in range(i + 1, len(blist)):
                inter = _box_intersect(blist[i], blist[j])
                if inter is not None:
                    return {"reason": f"{tag}_boxes_overlap", "idx_a": i, "idx_b": j, "overlap": [list(inter[0]), list(inter[1])]}

    vol_exp = sum(_box_numel(b) for b in expected_boxes)
    vol_act = sum(_box_numel(b) for b in actual_boxes)
    vol_inter = 0
    for a in expected_boxes:
        for b in actual_boxes:
            inter = _box_intersect(a, b)
            if inter is not None:
                vol_inter += _box_numel(inter)

    if vol_exp != vol_act or vol_inter != vol_exp:
        return {
            "reason": "box_set_mismatch",
            "expected_volume": vol_exp,
            "actual_volume": vol_act,
            "intersection_volume": vol_inter,
        }
    return None


def _boxes_cover_whole(
    boxes: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    global_shape: tuple[int, ...],
) -> Optional[dict[str, Any]]:
    """Exact coordinate-compressed Nd union coverage check (allows overlapping replicas)."""
    if not boxes:
        return {"reason": "empty_source_coverage", "global_shape": list(global_shape)}
    ndim = len(global_shape)
    if ndim == 0:
        return None
    # Fast path: single box equals whole
    whole = (tuple(0 for _ in global_shape), global_shape)
    if any(b == whole for b in boxes):
        return None
    # Coordinate compression per axis
    axes: list[list[int]] = []
    for d in range(ndim):
        pts = {0, global_shape[d]}
        for off, shp in boxes:
            pts.add(off[d])
            pts.add(off[d] + shp[d])
        axes.append(sorted(pts))
    intervals = [[(ax[i], ax[i + 1]) for i in range(len(ax) - 1)] for ax in axes]
    for cell in itertools.product(*intervals):
        covered = False
        for off, shp in boxes:
            if all(off[d] <= cell[d][0] and cell[d][1] <= off[d] + shp[d] for d in range(ndim)):
                covered = True
                break
        if not covered:
            return {
                "reason": "source_universe_uncovered_hole",
                "missing_cell_lo": [c[0] for c in cell],
                "missing_cell_hi": [c[1] for c in cell],
                "global_shape": list(global_shape),
            }
    return None


def _independent_box_byte_runs(
    container: Sequence[int],
    inner_offset: Sequence[int],
    inner_shape: Sequence[int],
    itemsize: int,
) -> list[tuple[int, int]]:
    """Independently compute maximal contiguous row-major byte runs ``(byte_offset, nbytes)``
    of sub-box ``(inner_offset, inner_shape)`` inside a contiguous tensor of shape ``container``.

    Does NOT import ``layout.box_ranges`` so checker logic is strictly independent of planner code.
    """
    ndim = len(container)
    if ndim == 0:
        return [(0, itemsize)]
    # Collapse trailing contiguous full-extent dimensions into one contiguous run length
    run_elems = 1
    split_dim = ndim
    for d in range(ndim - 1, -1, -1):
        run_elems *= int(inner_shape[d])
        if int(inner_shape[d]) != int(container[d]):
            split_dim = d
            break
    else:
        return [(0, run_elems * itemsize)]

    # Compute row-major element strides of `container`
    strides = [1] * ndim
    for d in range(ndim - 2, -1, -1):
        strides[d] = strides[d + 1] * int(container[d + 1])

    run_bytes = run_elems * itemsize
    base_inner_tail = int(inner_offset[split_dim]) * strides[split_dim]
    outer_dims = [range(int(inner_offset[d]), int(inner_offset[d]) + int(inner_shape[d])) for d in range(split_dim)]
    runs: list[tuple[int, int]] = []
    for coords in itertools.product(*outer_dims):
        elem_off = base_inner_tail + sum(coords[d] * strides[d] for d in range(split_dim))
        byte_off = elem_off * itemsize
        if runs and runs[-1][0] + runs[-1][1] == byte_off:
            runs[-1] = (runs[-1][0], runs[-1][1] + run_bytes)
        else:
            runs.append((byte_off, run_bytes))
    return runs


def _coalesce_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    out = [ordered[0]]
    for st, en in ordered[1:]:
        pst, pen = out[-1]
        if st <= pen:
            out[-1] = (pst, max(pen, en))
        else:
            out.append((st, en))
    return out


def _first_interval_overlap(intervals: Sequence[tuple[int, int, Any]]) -> Optional[tuple[Any, Any]]:
    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))
    for i in range(len(ordered) - 1):
        _s0, e0, m0 = ordered[i]
        s1, _e1, m1 = ordered[i + 1]
        if s1 < e0:
            return m0, m1
    return None


def _intervals_covered_by(sub: Sequence[tuple[int, int]], sup: Sequence[tuple[int, int]]) -> Optional[tuple[int, int]]:
    """Return the first sub-interval [st, en) not completely covered by coalesced ``sup``."""
    sup_c = _coalesce_intervals(sup)
    for st, en in sub:
        covered = any(cs <= st and en <= ce for cs, ce in sup_c)
        if not covered:
            return (st, en)
    return None


def _first_diff(a: list[str], b: list[str]) -> dict[str, Any]:
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return {"index": i, "expected": a[i], "observed": b[i]}
    return {"index": min(len(a), len(b)), "expected_len": len(a), "observed_len": len(b)}


def _is_legal_split_gate_up(meta: dict[str, Any]) -> bool:
    """Check exact legality preconditions of ``moe.split_gate_up`` on a source ``HFShardMeta``."""
    if bool(meta.get("preserve_fused", False)):
        return False
    gs = meta["global_shape"]
    off = meta["offset"]
    ls = meta["local_shape"]
    if len(gs) != 3 or len(off) != 3 or len(ls) != 3:
        return False
    m = _STACKED_MOE_RE.match(str(meta["name"]))
    if m is None or m["kind"] != "gate_up_proj":
        return False
    if int(gs[1]) % 2 != 0:
        return False
    return (int(off[1]), int(off[2])) == (0, 0) and (int(ls[1]), int(ls[2])) == (int(gs[1]), int(gs[2]))


def _effective_source_geometry(
    meta: dict[str, Any],
    *,
    split_gate_up: bool,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return ``(eff_global_shape, eff_source_offset, eff_local_shape)`` after optional ``split_gate_up``."""
    gs = tuple(int(x) for x in meta["global_shape"])
    off = tuple(int(x) for x in meta["offset"])
    ls = tuple(int(x) for x in meta["local_shape"])
    if split_gate_up:
        return (2 * gs[0], gs[1] // 2, gs[2]), (2 * off[0], 0, 0), (2 * ls[0], ls[1] // 2, ls[2])
    return gs, off, ls


def _expand_logical_box(
    name: str,
    global_shape: tuple[int, ...],
    dtype: str,
    offset: tuple[int, ...],
    shape: tuple[int, ...],
    *,
    unstack_moe: bool,
) -> list[tuple[str, tuple[int, ...], str, tuple[tuple[int, ...], tuple[int, ...]]]]:
    """Expand a 3D stacked MoE box into per-expert logical 2D boxes when ``unstack_moe=True``."""
    if unstack_moe and len(global_shape) == 3:
        m = _STACKED_MOE_RE.match(name)
        if m is not None:
            prefix, kind, key = m["prefix"], m["kind"], m["key"] or "weight"
            out = []
            for e0 in range(offset[0], offset[0] + shape[0]):
                if kind == "gate_up_proj":
                    exp_idx, part = divmod(e0, 2)
                    proj = "gate_proj" if part == 0 else "up_proj"
                    lname = f"{prefix}.mlp.experts.{exp_idx}.{proj}.{key}"
                else:
                    lname = f"{prefix}.mlp.experts.{e0}.down_proj.{key}"
                out.append((lname, global_shape[1:], dtype, (offset[1:], shape[1:])))
            return out
    return [(name, global_shape, dtype, (offset, shape))]


def _expand_logical_segments(
    seg: dict[str, Any],
) -> list[tuple[str, tuple[int, ...], str, tuple[tuple[int, ...], tuple[int, ...]]]]:
    return _expand_logical_box(
        str(seg["name"]),
        tuple(int(x) for x in seg["global_shape"]),
        str(seg["dtype"]),
        tuple(int(x) for x in seg["offset"]),
        tuple(int(x) for x in seg["shape"]),
        unstack_moe=bool(seg.get("unstack_moe", True)),
    )


def _check_stride_injective_and_bounds(
    shape: Sequence[int],
    stride: Sequence[int],
    itemsize: int,
    storage_base_delta: int,
    storage_offset: int,
    storage_nbytes: int,
) -> Optional[dict[str, Any]]:
    """Deterministic stride injectivity & byte bounds check (catches zero strides & radix self-aliasing)."""
    ndim = len(shape)
    if len(stride) != ndim:
        return {"reason": "stride_ndim_mismatch", "shape": list(shape), "stride": list(stride)}
    if storage_base_delta < 0 or storage_offset < 0:
        return {"reason": "negative_storage_offset", "storage_base_delta": storage_base_delta, "storage_offset": storage_offset}

    active = []
    for d in range(ndim):
        n = int(shape[d])
        s = int(stride[d])
        if n <= 0:
            return {"reason": "empty_scatter_target_shape", "dim": d, "shape": list(shape)}
        if n > 1:
            if s == 0:
                return {"reason": "non_injective_dst_stride_self_alias", "dim": d, "stride": list(stride)}
            if s < 0:
                return {"reason": "negative_stride_unsupported", "dim": d, "stride": list(stride)}
            active.append((s, n, d))
    active.sort(key=lambda x: x[0])
    max_span = 0
    for s, n, d in active:
        if s <= max_span:
            return {"reason": "non_injective_dst_stride_self_alias", "dim": d, "stride": list(stride), "shape": list(shape)}
        max_span += (n - 1) * s

    base_in_own_storage = int(storage_offset) * itemsize
    end_in_own_storage = base_in_own_storage + (max_span + 1) * itemsize
    if end_in_own_storage > int(storage_nbytes):
        return {
            "reason": "scatter_dst_oob",
            "base_byte": base_in_own_storage,
            "end_byte": end_in_own_storage,
            "storage_nbytes": int(storage_nbytes),
        }
    return None


def _target_byte_range(tgt: dict[str, Any], itemsize: int) -> tuple[int, int]:
    shape = tgt["shape"]
    stride = tgt["stride"]
    max_span = sum((int(shape[d]) - 1) * int(stride[d]) for d in range(len(shape)) if int(shape[d]) > 1)
    base = int(tgt.get("storage_base_delta", 0)) + int(tgt["storage_offset"]) * itemsize
    return base, base + (max_span + 1) * itemsize


def _enumerate_element_byte_starts(tgt: dict[str, Any], itemsize: int) -> set[int]:
    """Exact set of starting byte offsets for a small strided tensor."""
    base = int(tgt.get("storage_base_delta", 0)) + int(tgt["storage_offset"]) * itemsize
    shape = [int(x) for x in tgt["shape"]]
    stride = [int(x) * itemsize for x in tgt["stride"]]
    offsets = [base]
    for d, st in zip(shape, stride):
        if d <= 1:
            continue
        offsets = [o + i * st for o in offsets for i in range(d)]
    return set(offsets)


def _targets_provably_disjoint(ta: dict[str, Any], isz_a: int, tb: dict[str, Any], isz_b: int) -> bool:
    """Return True iff two scatter targets on the same (device, storage_id) are provably byte-disjoint.

    Soundness contract (fail-closed): NEVER returns True if any physical byte can be written by both targets.
    """
    lo_a, hi_a = _target_byte_range(ta, isz_a)
    lo_b, hi_b = _target_byte_range(tb, isz_b)
    if hi_a <= lo_b or hi_b <= lo_a:
        return True

    # 1. Exact Stride-GCD Congruence Theorem (sound for arbitrary N-D ranks):
    # Every element of A starts at lo_a + k*g_bytes and every element of B at lo_b + m*g_bytes.
    active_byte_strides = [
        int(s) * isz_a for d, s in zip(ta["shape"], ta["stride"]) if int(d) > 1
    ] + [
        int(s) * isz_b for d, s in zip(tb["shape"], tb["stride"]) if int(d) > 1
    ]
    if active_byte_strides:
        g = math.gcd(*active_byte_strides)
        if g > 0:
            delta = (lo_a - lo_b) % g
            if delta >= isz_b and (g - delta) >= isz_a:
                return True

    # 2. Sound Generalized N-D Shared-Stride Slice Disjointness:
    # Only valid modulo period = stride[-2] * isz when EVERY active outer stride (dim < nd-2)
    # is an exact multiple of stride[-2], guaranteeing outer dimensions preserve residue mod period.
    if isz_a == isz_b and len(ta["shape"]) == len(tb["shape"]) and len(ta["shape"]) >= 2:
        nd = len(ta["shape"])
        if int(ta["stride"][-1]) == 1 and int(tb["stride"][-1]) == 1 and list(ta["stride"][:-1]) == list(tb["stride"][:-1]):
            s_prev = int(ta["stride"][-2])
            outer_preserves_mod = s_prev > 0 and all(
                (int(ta["stride"][d]) % s_prev == 0)
                for d in range(nd - 2)
                if int(ta["shape"][d]) > 1 or int(tb["shape"][d]) > 1
            )
            if outer_preserves_mod:
                period = s_prev * isz_a
                col_a0 = lo_a % period
                col_a1 = col_a0 + int(ta["shape"][-1]) * isz_a
                col_b0 = lo_b % period
                col_b1 = col_b0 + int(tb["shape"][-1]) * isz_b
                if col_a1 <= period and col_b1 <= period and (col_a1 <= col_b0 or col_b1 <= col_a0):
                    return True

    # 3. Exact element-level fallback for small irregular strided views (prevents false rejections without losing soundness)
    numel_a = math.prod(int(x) for x in ta["shape"])
    numel_b = math.prod(int(x) for x in tb["shape"])
    if isz_a == isz_b and (lo_a - lo_b) % isz_a == 0 and (numel_a + numel_b) <= 65536:
        return _enumerate_element_byte_starts(ta, isz_a).isdisjoint(_enumerate_element_byte_starts(tb, isz_b))

    return False


# ---------------------------------------------------------------------------
# Eight independent plan & exact byte-provenance obligations
# ---------------------------------------------------------------------------
