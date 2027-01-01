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
"""Concrete schedule Dependency-DAG acyclicity & critical-path certifier (zero Z3)."""

from __future__ import annotations

import collections
import time
from typing import Any, Optional

from ..artifact import TransferPlanArtifact


def certify_schedule_dag(artifact: TransferPlanArtifact) -> dict[str, Any]:
    """Certify acyclicity of the encoded event dependency graph for a concrete ``TransferPlanArtifact``.

    First validates strict ordered window IDs ``0..W-1`` and reader batch window alignment so
    malformed schedules (e.g., ``window_id=[0,0]`` or ``[0,2]``) are unconditionally rejected.

    Encoded graph covers:
      - Per-trainer sequential execution & collective rendezvous barriers (among declaring trainers)
      - Publisher ring-buffer reuse dependencies (``ack(r, t, w - Bp) -> first_op(t, w)``)
      - ``pack(t, w) -> ready(t, w)`` publication visibility
      - Reader per-window/per-batch dependencies (empty windows, single-batch per-peer
        ``READY -> READ -> ACK`` & ``_peer_skip``, and multi-batch all-trainer barrier)
      - Receiver ring-buffer reuse dependencies (``inst(r, b - Br) -> rdma(r, b)``)

    Explicit TCB scope: collective communicator membership/op signatures (external to artifact),
    final drain completion, scheduler fairness, and GPU kernel completion are outside the encoded graph.
    """
    t0 = time.perf_counter()

    def _is_strict_int(v: Any) -> bool:
        return isinstance(v, int) and not isinstance(v, bool)

    def _fail(summary: str, ce: dict[str, Any]) -> dict[str, Any]:
        return {
            "obligation_id": "DAG-PROGRESS",
            "scenario": artifact.scenario,
            "status": "COUNTEREXAMPLE",
            "acyclic": False,
            "nodes": 0,
            "edges": 0,
            "critical_path": None,
            "wall_time_s": round(time.perf_counter() - t0, 5),
            "summary": summary,
            "counterexample": ce,
        }

    if (
        not _is_strict_int(artifact.num_trainers)
        or not _is_strict_int(artifact.num_readers)
        or not _is_strict_int(artifact.num_buffers)
        or not _is_strict_int(artifact.recv_buffers)
        or artifact.num_trainers < 1
        or artifact.num_readers < 1
        or artifact.num_buffers < 1
        or artifact.recv_buffers < 1
        or not isinstance(artifact.all_rank_groups, list)
        or len(artifact.all_rank_groups) != artifact.num_trainers
        or not isinstance(artifact.readers, list)
        or len(artifact.readers) != artifact.num_readers
        or not isinstance(artifact.windows, list)
    ):
        return _fail(
            "Invalid top-level schedule configuration or cardinalities",
            {"reason": "invalid_top_level_schedule_config"},
        )

    M = artifact.num_trainers
    N = artifact.num_readers
    W = len(artifact.windows)
    Bp = artifact.num_buffers
    Br = artifact.recv_buffers

    # Strict window_id == 0..W-1 validation (reject bools, floats, duplicates, or gaps)
    for w_idx, w in enumerate(artifact.windows):
        if not isinstance(w, dict):
            return _fail(f"Window {w_idx} is not an object", {"reason": "invalid_window_type", "window": w_idx})
        wid = w.get("window_id")
        if not _is_strict_int(wid) or wid != w_idx:
            return _fail(
                f"Invalid window_id={wid!r} at index {w_idx} (expected strict int {w_idx}): publisher control channel would stall",
                {"reason": "non_contiguous_window_ids", "window": w_idx, "expected": w_idx, "actual": wid},
            )
    # Validate all_rank_groups nested collective metadata before building the DAG
    for t_idx, groups in enumerate(artifact.all_rank_groups):
        if not isinstance(groups, list):
            return _fail(
                f"Trainer rank {t_idx} export groups is not a list",
                {"reason": "invalid_rank_groups_type", "rank": t_idx},
            )
        for g_idx, g in enumerate(groups):
            if not isinstance(g, dict) or not isinstance(g.get("src_name"), str) or not isinstance(g.get("collective"), bool):
                return _fail(
                    f"Malformed ExportGroup at trainer rank {t_idx} index {g_idx}",
                    {"reason": "invalid_export_group_field", "rank": t_idx, "group_idx": g_idx},
                )

    for w_idx, w_art in enumerate(artifact.windows):
        lays = w_art.get("layouts", [])
        pitems = w_art.get("pack_items", [])
        if "advance_groups" not in w_art:
            return _fail(
                f"Window {w_idx} missing advance_groups",
                {"reason": "missing_advance_groups", "window": w_idx},
            )
        adv = w_art.get("advance_groups")
        if (
            not isinstance(lays, list)
            or not isinstance(pitems, list)
            or len(lays) != M
            or len(pitems) != M
            or not isinstance(adv, list)
            or (len(adv) != 0 and len(adv) != M)
        ):
            return _fail(
                f"Window {w_idx} trainer-dimension cardinality mismatch (expected M={M})",
                {
                    "reason": "window_trainer_cardinality_mismatch",
                    "window": w_idx,
                    "expected_trainers": M,
                    "layouts_len": len(lays) if isinstance(lays, list) else None,
                    "pack_items_len": len(pitems) if isinstance(pitems, list) else None,
                    "advance_groups_len": len(adv) if isinstance(adv, list) else None,
                },
            )
        for r_idx, r_adv in enumerate(adv):
            if not isinstance(r_adv, list) or not all(isinstance(gid, str) for gid in r_adv):
                return _fail(
                    f"Malformed advance_groups entry at window {w_idx} rank {r_idx}",
                    {"reason": "invalid_advance_groups_entry", "window": w_idx, "rank": r_idx},
                )
    for r_idx, r_entry in enumerate(artifact.readers):
        if not isinstance(r_entry, dict):
            return _fail(f"Reader {r_idx} is not an object", {"reason": "invalid_reader_type", "reader_idx": r_idx})
        rr = r_entry.get("reader_rank")
        if not _is_strict_int(rr) or rr != r_idx:
            return _fail(
                f"Invalid reader_rank={rr!r} at index {r_idx}",
                {"reason": "non_contiguous_reader_ranks", "expected": r_idx, "actual": rr},
            )
        pwb = r_entry.get("per_window_batches", [])
        if not isinstance(pwb, list) or len(pwb) != W:
            return _fail(
                f"Reader {rr} has {len(pwb) if isinstance(pwb, list) else None} windows (expected {W})",
                {"reason": "reader_window_count_mismatch", "reader": rr, "expected": W, "actual": len(pwb) if isinstance(pwb, list) else None},
            )
        for w_idx, batches in enumerate(pwb):
            if not isinstance(batches, list):
                return _fail(f"Reader {rr} window {w_idx} batches is not a list", {"reason": "invalid_batches_list", "reader": rr, "window": w_idx})
            for b_idx, batch in enumerate(batches):
                if not isinstance(batch, dict):
                    return _fail(f"Reader {rr} batch {b_idx} at window {w_idx} is not an object", {"reason": "invalid_batch_type", "reader": rr, "window": w_idx, "batch": b_idx})
                if "window_id" in batch:
                    bwid = batch["window_id"]
                    if not _is_strict_int(bwid) or bwid != w_idx:
                        return _fail(
                            f"Reader {rr} batch {b_idx} at window {w_idx} has mismatched window_id={bwid!r}",
                            {"reason": "reader_batch_window_id_mismatch", "reader": rr, "window_idx": w_idx, "batch_window_id": bwid},
                        )
                plans = batch.get("plans", [])
                if not isinstance(plans, list):
                    return _fail(f"Reader {rr} batch {b_idx} plans is not a list", {"reason": "invalid_batch_plans_type", "reader": rr, "window": w_idx, "batch": b_idx})
                for plan in plans:
                    pub = plan.get("publisher") if isinstance(plan, dict) else None
                    if not _is_strict_int(pub) or pub < 0 or pub >= M:
                        return _fail(
                            f"Reader {rr} batch {b_idx} at window {w_idx} has invalid publisher={pub!r}",
                            {"reason": "invalid_publisher", "reader": rr, "window": w_idx, "batch": b_idx, "publisher": pub},
                        )

    adj: dict[str, list[str]] = collections.defaultdict(list)
    indeg: dict[str, int] = collections.defaultdict(int)
    nodes: set[str] = set()

    def _add_node(u: str) -> None:
        if u not in nodes:
            nodes.add(u)
            indeg.setdefault(u, 0)

    def _add_edge(u: str, v: str) -> None:
        _add_node(u)
        _add_node(v)
        adj[u].append(v)
        indeg[v] += 1

    # Identify collective groups & their artifact-declared participating trainers
    # (External communicator membership / signature accuracy is an explicit TCB assumption)
    coll_owners: dict[str, set[int]] = {}
    for t, groups in enumerate(artifact.all_rank_groups):
        for g in groups:
            if g.get("collective", False):
                coll_owners.setdefault(str(g["src_name"]), set()).add(t)

    coll_scheduled: dict[str, list[int]] = collections.defaultdict(list)

    # 1. Trainer sequential, collective rendezvous, pack -> ready, and publisher ring-reuse edges
    prev_trainer_node: list[Optional[str]] = [None] * M
    for w_idx, w_art in enumerate(artifact.windows):
        adv_all = w_art.get("advance_groups") or [[] for _ in range(M)]
        for t in range(M):
            pack_node = f"pack(T{t},w{w_idx})"
            ready_node = f"ready(T{t},w{w_idx})"
            _add_node(pack_node)
            _add_node(ready_node)

            colls_in_w = [gid for gid in (adv_all[t] if t < len(adv_all) else []) if gid in coll_owners]
            for gid in colls_in_w:
                coll_scheduled[gid].append(t)
            first_op = f"coll_enter(T{t},w{w_idx},{colls_in_w[0]})" if colls_in_w else pack_node

            if prev_trainer_node[t] is not None:
                _add_edge(prev_trainer_node[t], first_op)

            if w_idx >= Bp:
                w_old = w_idx - Bp
                for r in range(N):
                    _add_edge(f"ack(R{r},T{t},w{w_old})", first_op)

            cur = None
            for gid in colls_in_w:
                c_enter = f"coll_enter(T{t},w{w_idx},{gid})"
                c_bar = f"coll_barrier({gid})"
                c_exit = f"coll_exit(T{t},w{w_idx},{gid})"
                if cur is not None:
                    _add_edge(cur, c_enter)
                _add_edge(c_enter, c_bar)
                _add_edge(c_bar, c_exit)
                cur = c_exit
            if cur is not None:
                _add_edge(cur, pack_node)

            _add_edge(pack_node, ready_node)
            prev_trainer_node[t] = ready_node

    # 2. Reader sequential, per-peer / multi-batch READY -> RDMA -> INST & ACK, and recv ring-reuse edges
    for r_entry in artifact.readers:
        r = int(r_entry["reader_rank"])
        per_win = r_entry["per_window_batches"]
        prev_rdr_barrier: Optional[str] = None
        global_batch_inst_nodes: list[str] = []

        for w_idx in range(W):
            batches = per_win[w_idx] if w_idx < len(per_win) else []
            win_done = f"rdr_win_done(R{r},w{w_idx})"
            _add_node(win_done)

            if len(batches) == 0:
                e_node = f"empty_win(R{r},w{w_idx})"
                _add_node(e_node)
                if prev_rdr_barrier is not None:
                    _add_edge(prev_rdr_barrier, e_node)
                for t in range(M):
                    _add_edge(f"ready(T{t},w{w_idx})", e_node)
                    ack_node = f"ack(R{r},T{t},w{w_idx})"
                    _add_edge(e_node, ack_node)
                    _add_edge(ack_node, win_done)
            elif len(batches) == 1:
                active_pubs = {int(p["publisher"]) for p in batches[0].get("plans", ())}
                gb_idx = len(global_batch_inst_nodes)
                inst_node = f"inst(R{r},w{w_idx},b0)"
                _add_node(inst_node)
                global_batch_inst_nodes.append(inst_node)

                for t in range(M):
                    ack_node = f"ack(R{r},T{t},w{w_idx})"
                    if t in active_pubs:
                        rdma_p = f"rdma(R{r},T{t},w{w_idx},b0)"
                        _add_edge(f"ready(T{t},w{w_idx})", rdma_p)
                        if prev_rdr_barrier is not None:
                            _add_edge(prev_rdr_barrier, rdma_p)
                        if gb_idx >= Br:
                            _add_edge(global_batch_inst_nodes[gb_idx - Br], rdma_p)
                        _add_edge(rdma_p, ack_node)
                        _add_edge(rdma_p, inst_node)
                    else:
                        skip_p = f"peer_skip(R{r},T{t},w{w_idx})"
                        _add_edge(f"ready(T{t},w{w_idx})", skip_p)
                        if prev_rdr_barrier is not None:
                            _add_edge(prev_rdr_barrier, skip_p)
                        _add_edge(skip_p, ack_node)
                    _add_edge(ack_node, win_done)
                _add_edge(inst_node, win_done)
            else:
                mb_ready = f"mb_all_ready(R{r},w{w_idx})"
                _add_node(mb_ready)
                if prev_rdr_barrier is not None:
                    _add_edge(prev_rdr_barrier, mb_ready)
                for t in range(M):
                    _add_edge(f"ready(T{t},w{w_idx})", mb_ready)

                prev_b_rdma = mb_ready
                for b_idx, _batch in enumerate(batches):
                    gb_idx = len(global_batch_inst_nodes)
                    rdma_b = f"rdma(R{r},w{w_idx},b{b_idx})"
                    inst_b = f"inst(R{r},w{w_idx},b{b_idx})"
                    _add_edge(prev_b_rdma, rdma_b)
                    if gb_idx >= Br:
                        _add_edge(global_batch_inst_nodes[gb_idx - Br], rdma_b)
                    _add_edge(rdma_b, inst_b)
                    global_batch_inst_nodes.append(inst_b)
                    prev_b_rdma = rdma_b

                for t in range(M):
                    ack_node = f"ack(R{r},T{t},w{w_idx})"
                    _add_edge(prev_b_rdma, ack_node)
                    _add_edge(ack_node, win_done)
                _add_edge(global_batch_inst_nodes[-1], win_done)

            prev_rdr_barrier = win_done

    # Check schedule participant completeness against artifact-declared collective owners
    for gid, owners in sorted(coll_owners.items()):
        sched = coll_scheduled.get(gid, [])
        if set(sched) != owners or len(sched) != len(owners):
            wall_s = round(time.perf_counter() - t0, 5)
            return {
                "obligation_id": "DAG-PROGRESS",
                "scenario": artifact.scenario,
                "status": "COUNTEREXAMPLE",
                "acyclic": False,
                "nodes": len(nodes),
                "edges": sum(len(vs) for vs in adj.values()),
                "critical_path": None,
                "wall_time_s": wall_s,
                "summary": f"Collective '{gid}' participant mismatch: expected {sorted(owners)}, scheduled {sorted(sched)}",
                "counterexample": {
                    "reason": "collective_participant_mismatch",
                    "gid": gid,
                    "expected_owners": sorted(owners),
                    "scheduled_trainers": sorted(sched),
                },
            }

    # 3. Kahn's topological sort + longest critical-path depth
    q: collections.deque[str] = collections.deque(sorted(u for u in nodes if indeg[u] == 0))
    depth: dict[str, int] = {u: 1 for u in q}
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        du = depth[u]
        for v in adj.get(u, ()):
            if du + 1 > depth.get(v, 0):
                depth[v] = du + 1
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    total_edges = sum(len(vs) for vs in adj.values())
    wall_s = round(time.perf_counter() - t0, 5)
    if visited == len(nodes):
        crit = max(depth.values(), default=0)
        return {
            "obligation_id": "DAG-PROGRESS",
            "scenario": artifact.scenario,
            "status": "VALIDATED",
            "acyclic": True,
            "nodes": len(nodes),
            "edges": total_edges,
            "critical_path": crit,
            "wall_time_s": wall_s,
            "tcb_scope": "encoded_schedule_dag_only (communicator membership, final drain & GPU kernel completion are TCB)",
            "summary": (
                f"Encoded dependency DAG acyclic ({len(nodes):,} events, {total_edges:,} edges, critical_path={crit}) "
                f"for {M}T->{N}R, {W}W, Bp={Bp}, Br={Br} (communicator membership/final drain/GPU completion are TCB)"
            ),
            "counterexample": None,
        }

    stuck = sorted(u for u in nodes if indeg[u] > 0)
    return {
        "obligation_id": "DAG-PROGRESS",
        "scenario": artifact.scenario,
        "status": "COUNTEREXAMPLE",
        "acyclic": False,
        "nodes": len(nodes),
        "edges": total_edges,
        "critical_path": None,
        "wall_time_s": wall_s,
        "summary": f"Dependency cycle detected ({len(stuck)} nodes in cycle/downstream deadlock)",
        "counterexample": {"reason": "dependency_dag_cycle", "stuck_nodes_sample": stuck[:16], "stuck_count": len(stuck)},
    }
