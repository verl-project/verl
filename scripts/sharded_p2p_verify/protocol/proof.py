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
"""Universal Z3 parameterized inductive safety proof runner (18 UNSAT proofs + 3 SAT controls).

Standalone abstract protocol verification: does NOT take any concrete ``TransferPlanArtifact``.
Imports ``z3`` lazily so offline concrete plan verification has zero SMT solver dependency.
"""

from __future__ import annotations

import time
from typing import Any

from ..verdict import is_protocol_proof_passed
from .model import RS_DMA_READY, _frame_eq, build_protocol_proof_context


def _check_obligation(
    z3: Any,
    oid: str,
    title: str,
    expect_unsat: bool,
    clauses: list[Any],
    *,
    timeout_ms: int = 15000,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    sol = z3.Solver()
    sol.set(timeout=timeout_ms)
    for c in clauses:
        sol.add(c)
    res = sol.check()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    res_str = str(res)
    if expect_unsat:
        ok = res == z3.unsat
        status = "PROVED" if ok else ("UNKNOWN" if res == z3.unknown else "COUNTEREXAMPLE")
    else:
        ok = res == z3.sat
        status = "VALIDATED" if ok else ("UNKNOWN" if res == z3.unknown else "COUNTEREXAMPLE")
    return {
        "obligation_id": oid,
        "title": title,
        "expect": "unsat" if expect_unsat else "sat",
        "z3_result": res_str,
        "status": status,
        "elapsed_ms": elapsed_ms,
    }



def prove_protocol() -> dict[str, Any]:
    """Run the universal Z3 parameterized inductive safety proof for ALL M, N, W, Bw, Bp, Br >= 1."""
    t_start = time.perf_counter()
    import z3

    ctx = build_protocol_proof_context(z3)
    M = ctx.M
    N = ctx.N
    W = ctx.W
    Bw = ctx.Bw
    Bp = ctx.Bp
    Br = ctx.Br
    slot_of = ctx.slot_of
    need_read = ctx.need_read
    bg_axioms = ctx.bg_axioms
    s = ctx.s
    sp = ctx.sp
    r = ctx.r
    t = ctx.t
    w = ctx.w
    b = ctx.b
    ps = ctx.ps
    rs = ctx.rs
    r0 = ctx.r0
    t0 = ctx.t0
    w0 = ctx.w0
    b0 = ctx.b0
    ps0 = ctx.ps0
    rs0 = ctx.rs0
    ow = ctx.ow
    ob = ctx.ob
    _in_r = ctx._in_r
    _in_t = ctx._in_t
    _in_w = ctx._in_w
    _in_b = ctx._in_b
    _in_ps = ctx._in_ps
    _in_rs = ctx._in_rs
    init = ctx.init
    inv_s = ctx.inv_s
    inv_sp = ctx.inv_sp
    safety_s = ctx.safety_s
    transitions = ctx.transitions
    r_batch_claim = ctx.r_batch_claim
    r_rdma_start = ctx.r_rdma_start
    r_batch_seal = ctx.r_batch_seal
    r_send_consumed = ctx.r_send_consumed

    obligations: list[dict[str, Any]] = []

    # A. Base case: Init => Inv
    obligations.append(
        _check_obligation(
            z3,
            "PARAM-INIT",
            "Base case: Init => Inv (forall M, N, W, Bw, Bp, Br >= 1)",
            expect_unsat=True,
            clauses=bg_axioms + [init, z3.Not(inv_s)],
        )
    )

    # B. Inductive steps: Inv /\ Step_k => Inv' for all 12 transitions
    for idx, (tname, trel) in enumerate(transitions, 1):
        obligations.append(
            _check_obligation(
                z3,
                f"PARAM-STEP-{idx:02d}-{tname}",
                f"Inductive step: Inv /\\ {tname} => Inv'",
                expect_unsat=True,
                clauses=bg_axioms + [inv_s, trel, z3.Not(inv_sp)],
            )
        )

    # C. Safety implication: Inv => S1 /\ S2 /\ S3 /\ S4
    obligations.append(
        _check_obligation(
            z3,
            "PARAM-SAFETY",
            "Safety implication: Inv => S1 (pub non-overwrite) /\\ S2 (demand-complete ACK) /\\ S3 (recv staging & uninstalled protection) /\\ S4 (multi-session isolation)",
            expect_unsat=True,
            clauses=bg_axioms + [inv_s, z3.Not(safety_s)],
        )
    )

    # D. Trace-representativeness SAT controls (prove real production executions ARE admitted!)
    # D1: Concurrent multi-peer RDMA into the SAME receive slot (gather_fail_fast)
    t1 = z3.Int("t1")
    obligations.append(
        _check_obligation(
            z3,
            "PARAM-TRACE-CONCURRENT-PEERS",
            "Trace control (SAT): two publishers t0 != t1 concurrently RDMA into SAME receive slot rs0 for (w0, b0)",
            expect_unsat=False,
            clauses=bg_axioms
            + [
                M == 2,
                N == 1,
                W == 1,
                Bw == 1,
                Bp == 1,
                Br == 1,
                inv_s,
                _in_r(r0),
                _in_t(t0),
                _in_t(t1),
                t0 != t1,
                _in_w(w0),
                _in_b(b0),
                _in_rs(rs0),
                s.dma_active(r0, t1, w0, b0),
                s.dma_rslot(r0, t1, w0, b0) == rs0,
                r_rdma_start,
                sp.dma_active(r0, t0, w0, b0),
                sp.dma_active(r0, t1, w0, b0),
                sp.dma_rslot(r0, t0, w0, b0) == rs0,
                sp.dma_rslot(r0, t1, w0, b0) == rs0,
            ],
        )
    )

    # D2: Multi-batch same-publisher repeated read across b0 != b1 in the SAME window w0
    b1 = z3.Int("b1")
    obligations.append(
        _check_obligation(
            z3,
            "PARAM-TRACE-MULTIBATCH-SAME-PEER",
            "Trace control (SAT): same publisher t0 read in batch b1 != b0 after batch b0 completed in SAME window w0",
            expect_unsat=False,
            clauses=bg_axioms
            + [
                M == 1,
                N == 1,
                W == 1,
                Bw == 2,
                Bp == 1,
                Br == 2,
                inv_s,
                _in_r(r0),
                _in_t(t0),
                _in_w(w0),
                _in_b(b0),
                _in_b(b1),
                b0 != b1,
                s.dma_done(r0, t0, w0, b1),
                r_rdma_start,
                sp.dma_done(r0, t0, w0, b1),
                sp.dma_active(r0, t0, w0, b0),
            ],
        )
    )

    # E. Negative controls (both SAT bug-reproduction and UNSAT forbidden-transition checks!)
    # E1: Buggy premature publisher release (dropping ForAll r: consumed_recv) violates S1 (SAT)
    buggy_release = z3.And(
        _in_t(t0),
        _in_ps(ps0),
        s.pub_slot_busy(t0, ps0),
        z3.ForAll([t, ps], sp.pub_slot_busy(t, ps) == z3.If(z3.And(t == t0, ps == ps0), False, s.pub_slot_busy(t, ps))),
        _frame_eq(z3, s, sp, exclude={"pub_slot_busy"}),
    )
    safety_sp_s1 = z3.ForAll(
        [r, t, w, b],
        z3.Implies(
            z3.And(_in_r(r), _in_t(t), _in_w(w), _in_b(b), sp.dma_active(r, t, w, b)),
            z3.And(sp.pub_slot_busy(t, slot_of(w)), sp.pub_slot_win(t, slot_of(w)) == w),
        ),
    )
    obligations.append(
        _check_obligation(
            z3,
            "PARAM-NEG-PREMATURE-REUSE",
            "Negative control (SAT): omitting publisher CONSUMED barrier violates S1",
            expect_unsat=False,
            clauses=bg_axioms
            + [M == 1, N == 1, W == 1, Bw == 1, Bp == 1, Br == 1, inv_s, buggy_release, z3.Not(safety_sp_s1)],
        )
    )

    # E2: Forbidden skip-ACK while required read is incomplete MUST be UNSAT
    obligations.append(
        _check_obligation(
            z3,
            "PARAM-NEG-SKIP-REQUIRED-READ",
            "Forbidden transition (UNSAT): R_send_consumed cannot ACK while need_read(r0,t0,w0,b0) is undone",
            expect_unsat=True,
            clauses=bg_axioms
            + [
                inv_s,
                _in_b(b0),
                need_read(r0, t0, w0, b0),
                z3.Not(s.dma_done(r0, t0, w0, b0)),
                r_send_consumed,
            ],
        )
    )

    # E3: Forbidden overwrite of completed-but-uninstalled (DMA_READY) staging slot MUST be UNSAT
    obligations.append(
        _check_obligation(
            z3,
            "PARAM-NEG-OVERWRITE-UNINSTALLED",
            "Forbidden transition (UNSAT): DMA cannot claim/write a DMA_READY (completed-but-uninstalled) staging slot",
            expect_unsat=True,
            clauses=bg_axioms
            + [
                inv_s,
                _in_r(r0),
                _in_rs(rs0),
                s.recv_slot_state(r0, rs0) == RS_DMA_READY,
                z3.Or(r_batch_claim, r_rdma_start),
            ],
        )
    )

    # E4: Forbidden duplicate batch claim (claiming already-claimed batch (w0, b0) onto a second slot) MUST be UNSAT
    obligations.append(
        _check_obligation(
            z3,
            "PARAM-NEG-DUPLICATE-BATCH-CLAIM",
            "Forbidden transition (UNSAT): cannot claim an already-claimed batch (w0, b0) onto another receive slot",
            expect_unsat=True,
            clauses=bg_axioms
            + [
                inv_s,
                _in_r(r0),
                _in_w(w0),
                _in_b(b0),
                _in_rs(rs0),
                s.batch_claimed(r0, w0, b0),
                r_batch_claim,
            ],
        )
    )

    # E5: Forbidden sealing/installing an unwritten slot (a required peer completed DMA into a different slot) MUST be UNSAT
    obligations.append(
        _check_obligation(
            z3,
            "PARAM-NEG-INSTALL-UNWRITTEN-SLOT",
            "Forbidden transition (UNSAT): cannot seal/install slot rs0 if any required peer did not complete DMA into rs0",
            expect_unsat=True,
            clauses=bg_axioms
            + [
                inv_s,
                _in_r(r0),
                _in_rs(rs0),
                _in_t(t0),
                need_read(r0, t0, ow, ob),
                z3.Or(z3.Not(s.dma_done(r0, t0, ow, ob)), s.dma_done_slot(r0, t0, ow, ob) != rs0),
                r_batch_seal,
            ],
        )
    )

    all_passed = is_protocol_proof_passed({"obligations": obligations})
    return {
        "all_passed": all_passed,
        "parameters": "ALL M >= 1, N >= 1, W >= 1, Bw >= 1, Bp >= 1, Br >= 1; arbitrary slot_of: Int -> [0, Bp); arbitrary need_read(r,t,w,b)",
        "obligations": obligations,
        "wall_time_s": round(time.perf_counter() - t_start, 4),
    }
