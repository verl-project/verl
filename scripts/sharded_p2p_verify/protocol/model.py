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
"""Universal parameterized symbolic model of the ``sharded_p2p`` streaming protocol.

Defines the 4-state receive slot lifecycle (FREE -> DMA_LOADING -> DMA_READY -> INSTALLING -> FREE),
universal topology parameters (ALL M, N, W, Bw, Bp, Br >= 1; arbitrary slot_of and need_read),
Init, inductive invariant Inv, Safety (S1..S4), and all 12 state transitions in one shared
``ProtocolProofContext`` so proofs and control experiments never diverge in formulation.
"""

from __future__ import annotations

from typing import Any

# Receive-slot lifecycle states
RS_FREE = 0
RS_DMA_LOADING = 1
RS_DMA_READY = 2
RS_INSTALLING = 3


class _ProtoState:
    """Symbolic state signature for the universal parameterized protocol transition system."""

    def __init__(self, z3: Any, suffix: str) -> None:
        Int = z3.IntSort()
        Bool = z3.BoolSort()
        # Mutable active session identifier (>= 1)
        self.cur_sess = z3.Int(f"cur_sess{suffix}")

        # Publisher slab ring: (t, ps) -> busy / win / sess
        self.pub_slot_busy = z3.Function(f"pub_slot_busy{suffix}", Int, Int, Bool)
        self.pub_slot_win = z3.Function(f"pub_slot_win{suffix}", Int, Int, Int)
        self.pub_slot_sess = z3.Function(f"pub_slot_sess{suffix}", Int, Int, Int)

        # Control channel: READY(t, w) and CONSUMED(r, t, w)
        self.ready_sent = z3.Function(f"ready_sent{suffix}", Int, Int, Bool)
        self.ready_sess = z3.Function(f"ready_sess{suffix}", Int, Int, Int)
        self.consumed_sent = z3.Function(f"consumed_sent{suffix}", Int, Int, Int, Bool)
        self.consumed_sess = z3.Function(f"consumed_sess{suffix}", Int, Int, Int, Int)
        self.consumed_recv = z3.Function(f"consumed_recv{suffix}", Int, Int, Int, Bool)

        # Batch-indexed per-peer RDMA state: (r, t, w, b)
        self.dma_active = z3.Function(f"dma_active{suffix}", Int, Int, Int, Int, Bool)
        self.dma_rslot = z3.Function(f"dma_rslot{suffix}", Int, Int, Int, Int, Int)
        self.dma_done = z3.Function(f"dma_done{suffix}", Int, Int, Int, Int, Bool)
        self.dma_done_slot = z3.Function(f"dma_done_slot{suffix}", Int, Int, Int, Int, Int)

        # Unique per-session batch-to-receive-slot ownership: (r, w, b)
        self.batch_claimed = z3.Function(f"batch_claimed{suffix}", Int, Int, Int, Bool)
        self.batch_slot = z3.Function(f"batch_slot{suffix}", Int, Int, Int, Int)

        # Receiver staging slot 4-state lifecycle: (r, rs) -> state in {0..3}, owner (win, batch)
        self.recv_slot_state = z3.Function(f"recv_slot_state{suffix}", Int, Int, Int)
        self.recv_slot_win = z3.Function(f"recv_slot_win{suffix}", Int, Int, Int)
        self.recv_slot_batch = z3.Function(f"recv_slot_batch{suffix}", Int, Int, Int)


def _frame_eq(z3: Any, s: _ProtoState, sp: _ProtoState, *, exclude: set[str]) -> Any:
    r, t, w, b, ps, rs = z3.Ints("_fr _ft _fw _fb _fps _frs")
    eqs = []
    if "cur_sess" not in exclude:
        eqs.append(sp.cur_sess == s.cur_sess)
    if "pub_slot_busy" not in exclude:
        eqs.append(z3.ForAll([t, ps], sp.pub_slot_busy(t, ps) == s.pub_slot_busy(t, ps)))
    if "pub_slot_win" not in exclude:
        eqs.append(z3.ForAll([t, ps], sp.pub_slot_win(t, ps) == s.pub_slot_win(t, ps)))
    if "pub_slot_sess" not in exclude:
        eqs.append(z3.ForAll([t, ps], sp.pub_slot_sess(t, ps) == s.pub_slot_sess(t, ps)))
    if "ready_sent" not in exclude:
        eqs.append(z3.ForAll([t, w], sp.ready_sent(t, w) == s.ready_sent(t, w)))
    if "ready_sess" not in exclude:
        eqs.append(z3.ForAll([t, w], sp.ready_sess(t, w) == s.ready_sess(t, w)))
    if "consumed_sent" not in exclude:
        eqs.append(z3.ForAll([r, t, w], sp.consumed_sent(r, t, w) == s.consumed_sent(r, t, w)))
    if "consumed_sess" not in exclude:
        eqs.append(z3.ForAll([r, t, w], sp.consumed_sess(r, t, w) == s.consumed_sess(r, t, w)))
    if "consumed_recv" not in exclude:
        eqs.append(z3.ForAll([r, t, w], sp.consumed_recv(r, t, w) == s.consumed_recv(r, t, w)))
    if "dma_active" not in exclude:
        eqs.append(z3.ForAll([r, t, w, b], sp.dma_active(r, t, w, b) == s.dma_active(r, t, w, b)))
    if "dma_rslot" not in exclude:
        eqs.append(z3.ForAll([r, t, w, b], sp.dma_rslot(r, t, w, b) == s.dma_rslot(r, t, w, b)))
    if "dma_done" not in exclude:
        eqs.append(z3.ForAll([r, t, w, b], sp.dma_done(r, t, w, b) == s.dma_done(r, t, w, b)))
    if "dma_done_slot" not in exclude:
        eqs.append(z3.ForAll([r, t, w, b], sp.dma_done_slot(r, t, w, b) == s.dma_done_slot(r, t, w, b)))
    if "batch_claimed" not in exclude:
        eqs.append(z3.ForAll([r, w, b], sp.batch_claimed(r, w, b) == s.batch_claimed(r, w, b)))
    if "batch_slot" not in exclude:
        eqs.append(z3.ForAll([r, w, b], sp.batch_slot(r, w, b) == s.batch_slot(r, w, b)))
    if "recv_slot_state" not in exclude:
        eqs.append(z3.ForAll([r, rs], sp.recv_slot_state(r, rs) == s.recv_slot_state(r, rs)))
    if "recv_slot_win" not in exclude:
        eqs.append(z3.ForAll([r, rs], sp.recv_slot_win(r, rs) == s.recv_slot_win(r, rs)))
    if "recv_slot_batch" not in exclude:
        eqs.append(z3.ForAll([r, rs], sp.recv_slot_batch(r, rs) == s.recv_slot_batch(r, rs)))
    return z3.And(*eqs) if eqs else z3.BoolVal(True)



class ProtocolProofContext:
    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)


def build_protocol_proof_context(z3: Any) -> ProtocolProofContext:
    """Construct the exact symbolic state, invariant, safety, and 12 transitions in a single Z3 context."""
    Int = z3.IntSort()
    Bool = z3.BoolSort()

    # Universal symbolic topology parameters
    M, N, W, Bw, Bp, Br = z3.Ints("M N W Bw Bp Br")
    slot_of = z3.Function("slot_of", Int, Int)
    need_read = z3.Function("need_read", Int, Int, Int, Int, Bool)

    w_q = z3.Int("w_q")
    bg_axioms = [
        M >= 1,
        N >= 1,
        W >= 1,
        Bw >= 1,
        Bp >= 1,
        Br >= 1,
        z3.ForAll([w_q], z3.Implies(z3.And(0 <= w_q, w_q < W), z3.And(0 <= slot_of(w_q), slot_of(w_q) < Bp))),
    ]

    s = _ProtoState(z3, "")
    sp = _ProtoState(z3, "_p")

    r, t, w, b, ps, rs = z3.Ints("r t w b ps rs")
    r2, t2, w2, b2 = z3.Ints("r2 t2 w2 b2")

    def _in_r(x: Any) -> Any:
        return z3.And(0 <= x, x < N)

    def _in_t(x: Any) -> Any:
        return z3.And(0 <= x, x < M)

    def _in_w(x: Any) -> Any:
        return z3.And(0 <= x, x < W)

    def _in_b(x: Any) -> Any:
        return z3.And(0 <= x, x < Bw)

    def _in_ps(x: Any) -> Any:
        return z3.And(0 <= x, x < Bp)

    def _in_rs(x: Any) -> Any:
        return z3.And(0 <= x, x < Br)

    # Initial state
    init = z3.And(
        s.cur_sess >= 1,
        z3.ForAll([t, ps], z3.Not(s.pub_slot_busy(t, ps))),
        z3.ForAll([t, w], z3.Not(s.ready_sent(t, w))),
        z3.ForAll([r, t, w], z3.Not(s.consumed_sent(r, t, w))),
        z3.ForAll([r, t, w], z3.Not(s.consumed_recv(r, t, w))),
        z3.ForAll([r, t, w, b], z3.Not(s.dma_active(r, t, w, b))),
        z3.ForAll([r, t, w, b], z3.Not(s.dma_done(r, t, w, b))),
        z3.ForAll([r, w, b], z3.Not(s.batch_claimed(r, w, b))),
        z3.ForAll([r, rs], s.recv_slot_state(r, rs) == RS_FREE),
    )

    # Universal inductive invariant Inv(st)
    def make_inv(st: _ProtoState) -> Any:
        i_sess = st.cur_sess >= 1

        # Publisher slot well-formedness & session ownership
        i_pub_slot = z3.ForAll(
            [t, ps],
            z3.Implies(
                z3.And(_in_t(t), _in_ps(ps), st.pub_slot_busy(t, ps)),
                z3.And(
                    _in_w(st.pub_slot_win(t, ps)),
                    slot_of(st.pub_slot_win(t, ps)) == ps,
                    st.pub_slot_sess(t, ps) == st.cur_sess,
                ),
            ),
        )

        # Every published READY(t, w) belongs to cur_sess AND either publisher slot still holds w
        # OR every reader has already been received-ACKed
        i_ready_live = z3.ForAll(
            [t, w],
            z3.Implies(
                z3.And(_in_t(t), _in_w(w), st.ready_sent(t, w)),
                z3.And(
                    st.ready_sess(t, w) == st.cur_sess,
                    z3.Or(
                        z3.And(
                            st.pub_slot_busy(t, slot_of(w)),
                            st.pub_slot_win(t, slot_of(w)) == w,
                            st.pub_slot_sess(t, slot_of(w)) == st.cur_sess,
                        ),
                        z3.ForAll([r], z3.Implies(_in_r(r), st.consumed_recv(r, t, w))),
                    ),
                ),
            ),
        )

        # Active peer RDMA invariants: required by need_read, READY live, not yet ACKed,
        # not yet done, and bound to the UNIQUE receive slot claimed for (w, b) in RS_DMA_LOADING
        i_dma_active = z3.ForAll(
            [r, t, w, b],
            z3.Implies(
                z3.And(_in_r(r), _in_t(t), _in_w(w), _in_b(b), st.dma_active(r, t, w, b)),
                z3.And(
                    need_read(r, t, w, b),
                    st.ready_sent(t, w),
                    st.ready_sess(t, w) == st.cur_sess,
                    z3.Not(st.consumed_sent(r, t, w)),
                    z3.Not(st.dma_done(r, t, w, b)),
                    st.batch_claimed(r, w, b),
                    _in_rs(st.dma_rslot(r, t, w, b)),
                    st.dma_rslot(r, t, w, b) == st.batch_slot(r, w, b),
                    st.recv_slot_state(r, st.dma_rslot(r, t, w, b)) == RS_DMA_LOADING,
                    st.recv_slot_win(r, st.dma_rslot(r, t, w, b)) == w,
                    st.recv_slot_batch(r, st.dma_rslot(r, t, w, b)) == b,
                ),
            ),
        )

        # Completed DMA implies required & READY & not active & bound to batch's unique slot
        i_dma_done = z3.ForAll(
            [r, t, w, b],
            z3.Implies(
                z3.And(_in_r(r), _in_t(t), _in_w(w), _in_b(b), st.dma_done(r, t, w, b)),
                z3.And(
                    need_read(r, t, w, b),
                    st.ready_sent(t, w),
                    z3.Not(st.dma_active(r, t, w, b)),
                    st.batch_claimed(r, w, b),
                    st.dma_done_slot(r, t, w, b) == st.batch_slot(r, w, b),
                ),
            ),
        )

        # Claimed batch slot range invariant
        i_batch_claimed = z3.ForAll(
            [r, w, b],
            z3.Implies(
                z3.And(_in_r(r), _in_w(w), _in_b(b), st.batch_claimed(r, w, b)),
                _in_rs(st.batch_slot(r, w, b)),
            ),
        )

        # CONSUMED(r, t, w) implies READY, cur_sess, AND EVERY required batch b for (r, t, w) finished DMA!
        i_consumed_sent = z3.ForAll(
            [r, t, w],
            z3.Implies(
                z3.And(_in_r(r), _in_t(t), _in_w(w), st.consumed_sent(r, t, w)),
                z3.And(
                    st.ready_sent(t, w),
                    st.consumed_sess(r, t, w) == st.cur_sess,
                    z3.ForAll(
                        [b],
                        z3.Implies(
                            _in_b(b),
                            z3.And(
                                z3.Implies(need_read(r, t, w, b), st.dma_done(r, t, w, b)),
                                z3.Not(st.dma_active(r, t, w, b)),
                            ),
                        ),
                    ),
                ),
            ),
        )

        # Received CONSUMED implies sent CONSUMED
        i_consumed_recv = z3.ForAll(
            [r, t, w],
            z3.Implies(
                z3.And(_in_r(r), _in_t(t), _in_w(w), st.consumed_recv(r, t, w)),
                st.consumed_sent(r, t, w),
            ),
        )

        # Receive-slot 4-state lifecycle invariants (unique batch ownership + slot-bound DMA completeness!)
        i_recv_slot = z3.ForAll(
            [r, rs],
            z3.Implies(
                z3.And(_in_r(r), _in_rs(rs)),
                z3.And(
                    st.recv_slot_state(r, rs) >= RS_FREE,
                    st.recv_slot_state(r, rs) <= RS_INSTALLING,
                    z3.Implies(
                        st.recv_slot_state(r, rs) >= RS_DMA_LOADING,
                        z3.And(
                            _in_w(st.recv_slot_win(r, rs)),
                            _in_b(st.recv_slot_batch(r, rs)),
                            st.batch_claimed(r, st.recv_slot_win(r, rs), st.recv_slot_batch(r, rs)),
                            st.batch_slot(r, st.recv_slot_win(r, rs), st.recv_slot_batch(r, rs)) == rs,
                        ),
                    ),
                    # Sealed (DMA_READY) or INSTALLING slots have ALL required peer DMAs completed DIRECTLY INTO THIS EXACT SLOT rs!
                    z3.Implies(
                        st.recv_slot_state(r, rs) >= RS_DMA_READY,
                        z3.ForAll(
                            [t],
                            z3.Implies(
                                z3.And(_in_t(t), need_read(r, t, st.recv_slot_win(r, rs), st.recv_slot_batch(r, rs))),
                                z3.And(
                                    st.dma_done(r, t, st.recv_slot_win(r, rs), st.recv_slot_batch(r, rs)),
                                    st.dma_done_slot(r, t, st.recv_slot_win(r, rs), st.recv_slot_batch(r, rs)) == rs,
                                    z3.Not(st.dma_active(r, t, st.recv_slot_win(r, rs), st.recv_slot_batch(r, rs))),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )

        return z3.And(
            i_sess,
            i_pub_slot,
            i_ready_live,
            i_dma_active,
            i_dma_done,
            i_batch_claimed,
            i_consumed_sent,
            i_consumed_recv,
            i_recv_slot,
        )

    inv_s = make_inv(s)
    inv_sp = make_inv(sp)

    # Headline Safety Property S1 /\ S2 /\ S3 /\ S4
    safety_s = z3.And(
        # S1: Publisher slab non-overwrite during any active peer RDMA
        z3.ForAll(
            [r, t, w, b],
            z3.Implies(
                z3.And(_in_r(r), _in_t(t), _in_w(w), _in_b(b), s.dma_active(r, t, w, b)),
                z3.And(
                    s.pub_slot_busy(t, slot_of(w)),
                    s.pub_slot_win(t, slot_of(w)) == w,
                    s.pub_slot_sess(t, slot_of(w)) == s.cur_sess,
                ),
            ),
        ),
        # S2: Demand-complete ACK (no CONSUMED sent while any required batch read is undone)
        z3.ForAll(
            [r, t, w, b],
            z3.Implies(
                z3.And(_in_r(r), _in_t(t), _in_w(w), _in_b(b), s.consumed_sent(r, t, w), need_read(r, t, w, b)),
                z3.And(s.dma_done(r, t, w, b), z3.Not(s.dma_active(r, t, w, b))),
            ),
        ),
        # S3a: Receive staging protection: no DMA targets a DMA_READY or INSTALLING slot
        z3.ForAll(
            [r, t, w, b],
            z3.Implies(
                z3.And(_in_r(r), _in_t(t), _in_w(w), _in_b(b), s.dma_active(r, t, w, b)),
                s.recv_slot_state(r, s.dma_rslot(r, t, w, b)) == RS_DMA_LOADING,
            ),
        ),
        # S3b: Receive staging batch exclusivity: two distinct (w1, b1) != (w2, b2) never concurrently DMA into same slot
        z3.ForAll(
            [r, t, w, b, t2, w2, b2],
            z3.Implies(
                z3.And(
                    _in_r(r),
                    _in_t(t),
                    _in_w(w),
                    _in_b(b),
                    _in_t(t2),
                    _in_w(w2),
                    _in_b(b2),
                    s.dma_active(r, t, w, b),
                    s.dma_active(r, t2, w2, b2),
                    s.dma_rslot(r, t, w, b) == s.dma_rslot(r, t2, w2, b2),
                ),
                z3.And(w == w2, b == b2),
            ),
        ),
        # S3c: Slot-bound data completeness: every DMA_READY or INSTALLING slot holds ALL required
        # peer contributions completed DIRECTLY INTO THAT EXACT SLOT rs (prevents installing untouched slot!)
        z3.ForAll(
            [r, rs, t],
            z3.Implies(
                z3.And(
                    _in_r(r),
                    _in_rs(rs),
                    _in_t(t),
                    s.recv_slot_state(r, rs) >= RS_DMA_READY,
                    need_read(r, t, s.recv_slot_win(r, rs), s.recv_slot_batch(r, rs)),
                ),
                z3.And(
                    s.batch_claimed(r, s.recv_slot_win(r, rs), s.recv_slot_batch(r, rs)),
                    s.batch_slot(r, s.recv_slot_win(r, rs), s.recv_slot_batch(r, rs)) == rs,
                    s.dma_done(r, t, s.recv_slot_win(r, rs), s.recv_slot_batch(r, rs)),
                    s.dma_done_slot(r, t, s.recv_slot_win(r, rs), s.recv_slot_batch(r, rs)) == rs,
                ),
            ),
        ),
        # S4: Active session isolation (all active slots, READY, and CONSUMED match cur_sess)
        z3.ForAll(
            [t, ps],
            z3.Implies(z3.And(_in_t(t), _in_ps(ps), s.pub_slot_busy(t, ps)), s.pub_slot_sess(t, ps) == s.cur_sess),
        ),
        z3.ForAll(
            [t, w],
            z3.Implies(z3.And(_in_t(t), _in_w(w), s.ready_sent(t, w)), s.ready_sess(t, w) == s.cur_sess),
        ),
        z3.ForAll(
            [r, t, w],
            z3.Implies(z3.And(_in_r(r), _in_t(t), _in_w(w), s.consumed_sent(r, t, w)), s.consumed_sess(r, t, w) == s.cur_sess),
        ),
    )

    # Free transition parameters
    r0, t0, w0, b0, ps0, rs0, old_sess = z3.Ints("r0 t0 w0 b0 ps0 rs0 old_sess")

    transitions: list[tuple[str, Any]] = []

    # 1. T_pack_ready(t0, w0)
    ps_w0 = slot_of(w0)
    t_pack_ready = z3.And(
        _in_t(t0),
        _in_w(w0),
        z3.Not(s.ready_sent(t0, w0)),
        z3.Not(s.pub_slot_busy(t0, ps_w0)),
        z3.ForAll([t, ps], sp.pub_slot_busy(t, ps) == z3.If(z3.And(t == t0, ps == ps_w0), True, s.pub_slot_busy(t, ps))),
        z3.ForAll([t, ps], sp.pub_slot_win(t, ps) == z3.If(z3.And(t == t0, ps == ps_w0), w0, s.pub_slot_win(t, ps))),
        z3.ForAll([t, ps], sp.pub_slot_sess(t, ps) == z3.If(z3.And(t == t0, ps == ps_w0), s.cur_sess, s.pub_slot_sess(t, ps))),
        z3.ForAll([t, w], sp.ready_sent(t, w) == z3.If(z3.And(t == t0, w == w0), True, s.ready_sent(t, w))),
        z3.ForAll([t, w], sp.ready_sess(t, w) == z3.If(z3.And(t == t0, w == w0), s.cur_sess, s.ready_sess(t, w))),
        _frame_eq(z3, s, sp, exclude={"pub_slot_busy", "pub_slot_win", "pub_slot_sess", "ready_sent", "ready_sess"}),
    )
    transitions.append(("T_pack_ready", t_pack_ready))

    # 2. R_batch_claim_slot(r0, w0, b0, rs0): uniquely claim a FREE staging slot for batch (w0, b0) (at most once per session!)
    r_batch_claim = z3.And(
        _in_r(r0),
        _in_w(w0),
        _in_b(b0),
        _in_rs(rs0),
        z3.Not(s.batch_claimed(r0, w0, b0)),
        s.recv_slot_state(r0, rs0) == RS_FREE,
        z3.ForAll([r, w, b], sp.batch_claimed(r, w, b) == z3.If(z3.And(r == r0, w == w0, b == b0), True, s.batch_claimed(r, w, b))),
        z3.ForAll([r, w, b], sp.batch_slot(r, w, b) == z3.If(z3.And(r == r0, w == w0, b == b0), rs0, s.batch_slot(r, w, b))),
        z3.ForAll([r, rs], sp.recv_slot_state(r, rs) == z3.If(z3.And(r == r0, rs == rs0), RS_DMA_LOADING, s.recv_slot_state(r, rs))),
        z3.ForAll([r, rs], sp.recv_slot_win(r, rs) == z3.If(z3.And(r == r0, rs == rs0), w0, s.recv_slot_win(r, rs))),
        z3.ForAll([r, rs], sp.recv_slot_batch(r, rs) == z3.If(z3.And(r == r0, rs == rs0), b0, s.recv_slot_batch(r, rs))),
        _frame_eq(z3, s, sp, exclude={"batch_claimed", "batch_slot", "recv_slot_state", "recv_slot_win", "recv_slot_batch"}),
    )
    transitions.append(("R_batch_claim_slot", r_batch_claim))

    # 3. R_rdma_start_peer(r0, t0, w0, b0, rs0): concurrent multi-peer RDMA into SAME slot rs0 for (w0, b0)
    r_rdma_start = z3.And(
        _in_r(r0),
        _in_t(t0),
        _in_w(w0),
        _in_b(b0),
        _in_rs(rs0),
        need_read(r0, t0, w0, b0),
        s.ready_sent(t0, w0),
        s.ready_sess(t0, w0) == s.cur_sess,
        z3.Not(s.consumed_sent(r0, t0, w0)),
        z3.Not(s.dma_active(r0, t0, w0, b0)),
        z3.Not(s.dma_done(r0, t0, w0, b0)),
        s.batch_claimed(r0, w0, b0),
        s.batch_slot(r0, w0, b0) == rs0,
        s.recv_slot_state(r0, rs0) == RS_DMA_LOADING,
        s.recv_slot_win(r0, rs0) == w0,
        s.recv_slot_batch(r0, rs0) == b0,
        z3.ForAll([r, t, w, b], sp.dma_active(r, t, w, b) == z3.If(z3.And(r == r0, t == t0, w == w0, b == b0), True, s.dma_active(r, t, w, b))),
        z3.ForAll([r, t, w, b], sp.dma_rslot(r, t, w, b) == z3.If(z3.And(r == r0, t == t0, w == w0, b == b0), rs0, s.dma_rslot(r, t, w, b))),
        _frame_eq(z3, s, sp, exclude={"dma_active", "dma_rslot"}),
    )
    transitions.append(("R_rdma_start_peer", r_rdma_start))

    # 4. R_rdma_done_peer(r0, t0, w0, b0): individual peer RDMA completes & binds dma_done_slot := dma_rslot
    r_rdma_done = z3.And(
        _in_r(r0),
        _in_t(t0),
        _in_w(w0),
        _in_b(b0),
        s.dma_active(r0, t0, w0, b0),
        z3.ForAll([r, t, w, b], sp.dma_active(r, t, w, b) == z3.If(z3.And(r == r0, t == t0, w == w0, b == b0), False, s.dma_active(r, t, w, b))),
        z3.ForAll([r, t, w, b], sp.dma_done(r, t, w, b) == z3.If(z3.And(r == r0, t == t0, w == w0, b == b0), True, s.dma_done(r, t, w, b))),
        z3.ForAll([r, t, w, b], sp.dma_done_slot(r, t, w, b) == z3.If(z3.And(r == r0, t == t0, w == w0, b == b0), s.dma_rslot(r0, t0, w0, b0), s.dma_done_slot(r, t, w, b))),
        _frame_eq(z3, s, sp, exclude={"dma_active", "dma_done", "dma_done_slot"}),
    )
    transitions.append(("R_rdma_done_peer", r_rdma_done))

    # 5. R_batch_dma_seal(r0, rs0): all required peers for owner(r0, rs0) finished DMA INTO THIS EXACT SLOT rs0 -> DMA_READY
    ow = s.recv_slot_win(r0, rs0)
    ob = s.recv_slot_batch(r0, rs0)
    r_batch_seal = z3.And(
        _in_r(r0),
        _in_rs(rs0),
        s.recv_slot_state(r0, rs0) == RS_DMA_LOADING,
        s.batch_claimed(r0, ow, ob),
        s.batch_slot(r0, ow, ob) == rs0,
        z3.ForAll(
            [t],
            z3.Implies(
                z3.And(_in_t(t), need_read(r0, t, ow, ob)),
                z3.And(
                    s.dma_done(r0, t, ow, ob),
                    s.dma_done_slot(r0, t, ow, ob) == rs0,
                    z3.Not(s.dma_active(r0, t, ow, ob)),
                ),
            ),
        ),
        z3.ForAll([r, rs], sp.recv_slot_state(r, rs) == z3.If(z3.And(r == r0, rs == rs0), RS_DMA_READY, s.recv_slot_state(r, rs))),
        _frame_eq(z3, s, sp, exclude={"recv_slot_state"}),
    )
    transitions.append(("R_batch_dma_seal", r_batch_seal))

    # 6. R_send_consumed(r0, t0, w0): demand-complete ACK (covers early per-peer ACK, _peer_skip, and last-batch ACK)
    r_send_consumed = z3.And(
        _in_r(r0),
        _in_t(t0),
        _in_w(w0),
        s.ready_sent(t0, w0),
        s.ready_sess(t0, w0) == s.cur_sess,
        z3.ForAll(
            [b],
            z3.Implies(
                _in_b(b),
                z3.And(
                    z3.Implies(need_read(r0, t0, w0, b), s.dma_done(r0, t0, w0, b)),
                    z3.Not(s.dma_active(r0, t0, w0, b)),
                ),
            ),
        ),
        z3.ForAll([r, t, w], sp.consumed_sent(r, t, w) == z3.If(z3.And(r == r0, t == t0, w == w0), True, s.consumed_sent(r, t, w))),
        z3.ForAll([r, t, w], sp.consumed_sess(r, t, w) == z3.If(z3.And(r == r0, t == t0, w == w0), s.cur_sess, s.consumed_sess(r, t, w))),
        _frame_eq(z3, s, sp, exclude={"consumed_sent", "consumed_sess"}),
    )
    transitions.append(("R_send_consumed", r_send_consumed))

    # 7. T_recv_consumed(r0, t0, w0): trainer receives CONSUMED matching cur_sess
    t_recv_consumed = z3.And(
        _in_r(r0),
        _in_t(t0),
        _in_w(w0),
        s.consumed_sent(r0, t0, w0),
        s.consumed_sess(r0, t0, w0) == s.cur_sess,
        z3.ForAll([r, t, w], sp.consumed_recv(r, t, w) == z3.If(z3.And(r == r0, t == t0, w == w0), True, s.consumed_recv(r, t, w))),
        _frame_eq(z3, s, sp, exclude={"consumed_recv"}),
    )
    transitions.append(("T_recv_consumed", t_recv_consumed))

    # 8. T_release_slot(t0, ps0): trainer frees publisher slab once ALL N readers ACKed
    t_release_slot = z3.And(
        _in_t(t0),
        _in_ps(ps0),
        s.pub_slot_busy(t0, ps0),
        z3.ForAll([r], z3.Implies(_in_r(r), s.consumed_recv(r, t0, s.pub_slot_win(t0, ps0)))),
        z3.ForAll([t, ps], sp.pub_slot_busy(t, ps) == z3.If(z3.And(t == t0, ps == ps0), False, s.pub_slot_busy(t, ps))),
        _frame_eq(z3, s, sp, exclude={"pub_slot_busy"}),
    )
    transitions.append(("T_release_slot", t_release_slot))

    # 9. R_install_start(r0, rs0): GPU scatter/copy starts ONLY on a DMA_READY staging slot
    r_install_start = z3.And(
        _in_r(r0),
        _in_rs(rs0),
        s.recv_slot_state(r0, rs0) == RS_DMA_READY,
        z3.ForAll([r, rs], sp.recv_slot_state(r, rs) == z3.If(z3.And(r == r0, rs == rs0), RS_INSTALLING, s.recv_slot_state(r, rs))),
        _frame_eq(z3, s, sp, exclude={"recv_slot_state"}),
    )
    transitions.append(("R_install_start", r_install_start))

    # 10. R_install_done(r0, rs0): CUDA event fence signals -> staging slot returns to FREE
    r_install_done = z3.And(
        _in_r(r0),
        _in_rs(rs0),
        s.recv_slot_state(r0, rs0) == RS_INSTALLING,
        z3.ForAll([r, rs], sp.recv_slot_state(r, rs) == z3.If(z3.And(r == r0, rs == rs0), RS_FREE, s.recv_slot_state(r, rs))),
        _frame_eq(z3, s, sp, exclude={"recv_slot_state"}),
    )
    transitions.append(("R_install_done", r_install_done))

    # 11. Session_advance: quiescent rollover cur_sess -> cur_sess + 1 with clean per-session reset
    session_advance = z3.And(
        z3.ForAll([t, ps], z3.Implies(z3.And(_in_t(t), _in_ps(ps)), z3.Not(s.pub_slot_busy(t, ps)))),
        z3.ForAll([r, rs], z3.Implies(z3.And(_in_r(r), _in_rs(rs)), s.recv_slot_state(r, rs) == RS_FREE)),
        z3.ForAll([r, t, w, b], z3.Implies(z3.And(_in_r(r), _in_t(t), _in_w(w), _in_b(b)), z3.Not(s.dma_active(r, t, w, b)))),
        sp.cur_sess == s.cur_sess + 1,
        z3.ForAll([t, ps], z3.Not(sp.pub_slot_busy(t, ps))),
        z3.ForAll([t, w], z3.Not(sp.ready_sent(t, w))),
        z3.ForAll([r, t, w], z3.Not(sp.consumed_sent(r, t, w))),
        z3.ForAll([r, t, w], z3.Not(sp.consumed_recv(r, t, w))),
        z3.ForAll([r, t, w, b], z3.Not(sp.dma_active(r, t, w, b))),
        z3.ForAll([r, t, w, b], z3.Not(sp.dma_done(r, t, w, b))),
        z3.ForAll([r, w, b], z3.Not(sp.batch_claimed(r, w, b))),
        z3.ForAll([r, rs], sp.recv_slot_state(r, rs) == RS_FREE),
    )
    transitions.append(("Session_advance", session_advance))

    # 12. Stale_message_drop(old_sess < cur_sess): late READY/CONSUMED from prior session ignored by session guard
    stale_msg_drop = z3.And(
        old_sess >= 1,
        old_sess < s.cur_sess,
        _frame_eq(z3, s, sp, exclude=set()),
    )
    transitions.append(("Stale_message_drop", stale_msg_drop))

    return ProtocolProofContext(
        M=M,
        N=N,
        W=W,
        Bw=Bw,
        Bp=Bp,
        Br=Br,
        slot_of=slot_of,
        need_read=need_read,
        bg_axioms=bg_axioms,
        s=s,
        sp=sp,
        r=r,
        t=t,
        w=w,
        b=b,
        ps=ps,
        rs=rs,
        r0=r0,
        t0=t0,
        w0=w0,
        b0=b0,
        ps0=ps0,
        rs0=rs0,
        ow=ow,
        ob=ob,
        _in_r=_in_r,
        _in_t=_in_t,
        _in_w=_in_w,
        _in_b=_in_b,
        _in_ps=_in_ps,
        _in_rs=_in_rs,
        init=init,
        inv_s=inv_s,
        inv_sp=inv_sp,
        safety_s=safety_s,
        transitions=transitions,
        r_batch_claim=r_batch_claim,
        r_rdma_start=r_rdma_start,
        r_batch_seal=r_batch_seal,
        r_send_consumed=r_send_consumed,
    )
