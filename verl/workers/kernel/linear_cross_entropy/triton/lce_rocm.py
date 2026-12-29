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
"""Triton Gluon kernels for the fused linear cross entropy on AMD CDNA4 (gfx950, MI350X).

Selected by ``impl_backend="triton"`` on gfx950 for supported inputs (``lce_rocm_kernel_gfx950.use_rocm_gluon``;
host orchestration in ``lce_rocm_kernel_gfx950.py``); other devices / inputs use ``lce_cuda.py`` / ``lce_asc.py``.

Structure (all kernels are ``@gluon.jit``; every public factory returns a launcher callable):

* ``_gemm_tile_pp`` (default, ``NUM_BUFFERS=6``): the shared MFMA main loop. One CTA computes a
  256x256 fp32 tile of ``hidden[row0:, :] @ weight[col0:, :].T`` over the full hidden size as four
  128x128 quadrant accumulators with ``v_mfma_f32_16x16x32_bf16``, 8 waves (2x4), double-buffered
  direct-to-LDS async copies into XOR-swizzled LDS tiles, and an 8-wave ping-pong schedule applied
  by the LLVM-IR stages hook at the end of this file (scoped to this file's GEMM kernels).
  ``_gemm_tile`` keeps the older ``NUM_BUFFERS`` 1/2/3/5 main loops (32x32x16 MFMA) as alternatives.
* ``linear_cross_entropy_fwd_mainloop``: GEMM tile + epilogue (bias, softcap, 1/T) + per-row online
  softmax partials (max m, sum exp(z - m), sum exp(z - m) * (z - m)) per vocab tile -> ``[M, num_splits]``,
  and the target logits captured from the same fp32 tile (so ``z_target <= max`` holds exactly).
* ``linear_cross_entropy_fwd_local_reduce`` / ``_finalize_local`` / ``_prepare_reduce`` /
  ``_finalize``: split merge and TP glue. Outputs are kept as separate ``(max, sum_exp, mean - max)``
  (no ``lse = max + log(sum_exp)``, which cancels catastrophically under large logit offsets):
  ``logprob = min(z_t - max, 0) - log(sum_exp)``, ``entropy = log(sum_exp) - (mean - max)``.
* ``linear_cross_entropy_bwd_dlogits``: GEMM tile recompute + softmax/entropy gradient epilogue
  (one-hot label term in-epilogue for small topk) -> bf16 dlogits chunk.
* ``linear_cross_entropy_bwd_label_scatter``: label columns (complete fp32 dlogit incl. the one-hot term)
  stored over the dense bf16 dlogits.
* ``transpose_cast``: ``dst = src.T.to(dst.dtype)`` for the (optional) transposed fp32 dH accumulator.

Tunables live in the ``*_CONFIG`` dicts below (tile sizes, waves, rasterization).
"""

import hashlib
import os
import re

import torch
import triton
from triton import knobs
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.core import builtin

LOG2E = gl.constexpr(1.4426950408889634)
LN2 = gl.constexpr(0.6931471805599453)
# Additive logit penalty for padded vocab columns (finite so that 0 * penalty == 0).
MASK_PENALTY = gl.constexpr(-1.0e30)


@builtin
def _reinterpret(desc, dtype, shape, layout, _semantic=None):
    """View a shared memory descriptor with another dtype / shape / layout. The method is public in
    Triton 3.9 (``reinterpret``); earlier releases only have it as ``_reinterpret``."""
    fn = desc.reinterpret if hasattr(desc, "reinterpret") else desc._reinterpret
    return fn(dtype, shape, layout, _semantic=_semantic)


# ----------------------------------------------------------------------------------------------
# Tunables
# ----------------------------------------------------------------------------------------------
# Forward mainloop: 256x256x64 tile, 8 waves in a 2x4 grid, XCD-contiguous ids with 4-row-tile panels.
# The default NUM_BUFFERS=6 path is the ping-pong main loop described last below; history of the
# alternatives (all 32x32x16 MFMA), measured mainloop at M=65536, V=129280, H=5120 (MI350X):
# 1 LDS stage 120 ms; 2 stages 110 ms (GROUP_M=16), 103 ms (8), 101 ms (4), 107 ms (2); no XCD remap
# 106-114 ms; BLOCK_K=32 137 ms;
# WARPS 4x2 103 ms. NUM_BUFFERS=3 (experimental direct-to-LDS async copy, BLOCK_K=32, 96 KB LDS,
# 168 VGPRs, no register staging) is correct but 127 ms as written.
# NUM_BUFFERS=5 (two direct-to-LDS async-copy stages, single barrier per K slice placed before the last
# K step so the next slice's first fragments are read under its MFMAs, + the "interleave" schedule):
# 97.2 -> 83.6 ms (91.4 ms without the schedule).
# NUM_BUFFERS=6: the same 256x256x64 tile as four 128x128 quadrant accumulators (16x16x32 MFMA) in an
# 8-wave ping-pong (``_gemm_tile_pp``): the two 4-wave groups run one pipeline stage apart, so one group's
# LDS fragment reads + async copies overlap the other group's MFMAs. 83.3 -> 78.7 ms (fwd mainloop).
FWD_CONFIG = dict(BLOCK_M=256, BLOCK_N=256, BLOCK_K=64, WARPS_M=2, WARPS_N=4, GROUP_M=4, NUM_XCDS=8, NUM_BUFFERS=6)
# Backward dlogits recompute (same GEMM tile), launched once per vocab chunk. Per 7168-wide chunk at
# M=65536, H=5120: 5.74 ms (GROUP_M=4), 5.84 (8), 6.45 (16), 5.92 (2); WARPS 4x2 5.82; 1 LDS stage 6.93.
BWD_CONFIG = dict(BLOCK_M=256, BLOCK_N=256, BLOCK_K=64, WARPS_M=2, WARPS_N=4, GROUP_M=4, NUM_XCDS=8, NUM_BUFFERS=6)
# MFMA instruction of the NUM_BUFFERS=6 ping-pong main loop.
PP_INSTR = gl.constexpr([16, 16, 32])
# Largest topk whose one-hot label term is folded into the dlogits epilogue (unrolled compare);
# larger topk uses the sparse label scatter kernel.
BWD_DENSE_LABEL_MAX_TOPK = 8
# Largest topk whose forward target logits are captured by the per-row compare in the mainloop
# epilogue; larger topk uses the bucketed LDS-staged gather (both read the same fp32 tile as max/sum).
# Measured fwd mainloop at M=65536, V=129280, H=5120 (MI350X; no capture 79.0 ms): topk=1 per-row
# compare 79.7-80.0 ms vs gather 84.0 ms; topk=2/4/8 per-row 86.6/90.2/96.5 ms vs gather 83.3/82.9/82.4 ms.
FWD_CAPTURE_ROWS_MAX_TOPK = int(os.environ.get("VERL_LCE_GLUON_CAPTURE_ROWS_MAX_TOPK", "1"))
# Extra Triton-AMD compile options for the two GEMM kernels (e.g. ``schedule_hint``, ``waves_per_eu``).
FWD_COMPILE_OPTIONS: dict = {}
BWD_COMPILE_OPTIONS: dict = {}


# MFMA issue schedule of the NUM_BUFFERS=2 GEMM main loop (see ``_mainloop_sched_*`` below). The
# LLVM AMDGPU scheduler left on its own (a) hoists the LDS stores of the register-prefetched slice
# up next to the buffer loads that produce them (a full global-latency stall per K slice) and (b)
# issues every ds_read group only after the previous MFMA group (LDS latency exposed per 16-wide K
# step). ``"interleave"`` pins: [buffer loads] barrier, 6 ds_reads, then per 16-wide K step
# 8 MFMAs with the next step's 6 ds_reads after MFMAs 0..5, and in the last K step of each slice
# one ds_write (+ one buffer load of the slice after next) per MFMA. ``None`` disables it.
# Measured (M=65536, V=129280, H=5120, MI350X, with the scalar K advance): fwd mainloop ~101 -> ~96 ms,
# dlogits 5.75 -> 5.60 ms/chunk.
GEMM_MAINLOOP_SCHED = "interleave"


def fwd_vocab_tile() -> int:
    """Vocab tile width of the forward mainloop (= one partial-softmax split per tile)."""
    return FWD_CONFIG["BLOCK_N"]


def fwd_row_tile() -> int:
    """Row tile height of the forward mainloop."""
    return FWD_CONFIG["BLOCK_M"]


def fwd_capture_mode(topk: int) -> int:
    """Target-logit capture of the forward epilogue: 2 = per-row compare (small topk), 1 = bucketed gather."""
    return 2 if (topk <= FWD_CAPTURE_ROWS_MAX_TOPK and FWD_CONFIG["NUM_BUFFERS"] == 6) else 1


def fwd_capture_row_tile(topk: int) -> int:
    """Row granularity of the capture's ``tile_offsets`` (half tiles for the per-row compare)."""
    return FWD_CONFIG["BLOCK_M"] // 2 if fwd_capture_mode(topk) == 2 else FWD_CONFIG["BLOCK_M"]


def bwd_vocab_tile() -> int:
    return BWD_CONFIG["BLOCK_N"]


# ----------------------------------------------------------------------------------------------
# Shared device helpers
# ----------------------------------------------------------------------------------------------
@gluon.jit
def _tile_coords(pid, num_pid_m, num_pid_n, GROUP_M: gl.constexpr, NUM_XCDS: gl.constexpr):
    """Map a linear program id to (pid_m, pid_n).

    First the ids are regrouped so that every XCD gets a contiguous range (consecutive ids are
    dispatched round-robin over the XCDs), then a GROUP_M-row panel rasterization (row tiles vary
    fastest inside a panel) keeps the operand working set of the CTAs in flight small.
    """
    grid = num_pid_m * num_pid_n
    if NUM_XCDS > 1:
        pids_per_xcd = (grid + NUM_XCDS - 1) // NUM_XCDS
        tall_xcds = grid % NUM_XCDS
        if tall_xcds == 0:
            tall_xcds = NUM_XCDS
        xcd = pid % NUM_XCDS
        local_pid = pid // NUM_XCDS
        if xcd < tall_xcds:
            pid = xcd * pids_per_xcd + local_pid
        else:
            pid = tall_xcds * pids_per_xcd + (xcd - tall_xcds) * (pids_per_xcd - 1) + local_pid
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = gl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_in_group = pid % num_pid_in_group
    pid_m = first_pid_m + pid_in_group % group_size_m
    pid_n = pid_in_group // group_size_m
    return pid_m, pid_n


@gluon.jit
def _gemm_tile(
    h_ptr,
    w_ptr,
    row0,
    col0,
    M,
    N,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    MMA_K: gl.constexpr = 16,
):
    """fp32 ``hidden[row0:row0+BM] @ weight[col0:col0+BN].T`` in the 32x32x16 MFMA layout.

    Rows past M / vocab rows past N are clamped (their results are masked by the caller), so all
    global loads are unconditional. ``K % BLOCK_K == 0`` is required.
    """
    NUM_WARPS: gl.constexpr = WARPS_M * WARPS_N
    K_ITERS: gl.constexpr = K // BLOCK_K
    # 16-byte (8 x bf16) vector loads along K for both operands.
    VEC: gl.constexpr = 8
    TK: gl.constexpr = BLOCK_K // VEC
    load_mk: gl.constexpr = gl.BlockedLayout([1, VEC], [64 // TK, TK], [NUM_WARPS, 1], [1, 0])
    load_kn: gl.constexpr = gl.BlockedLayout([VEC, 1], [TK, 64 // TK], [1, NUM_WARPS], [0, 1])
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[32, 32, 16], transposed=True, warps_per_cta=[WARPS_M, WARPS_N]
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    smem_a_layout: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=8, order=[1, 0])
    smem_b_layout: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=8, order=[0, 1])

    # Row-block base pointers keep the per-element buffer offsets small (int32).
    a_base = h_ptr + row0.to(gl.int64) * K
    b_base = w_ptr + col0.to(gl.int64) * K
    offs_am = gl.minimum(row0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, load_mk)), M - 1) - row0
    offs_ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, load_mk))
    offs_a = offs_am[:, None] * K + offs_ak[None, :]
    offs_bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, load_kn))
    offs_bn = gl.minimum(col0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, load_kn)), N - 1) - col0
    offs_b = offs_bk[:, None] + offs_bn[None, :] * K

    smem_a = gl.allocate_shared_memory(h_ptr.type.element_ty, [BLOCK_M, BLOCK_K], smem_a_layout)
    smem_b = gl.allocate_shared_memory(w_ptr.type.element_ty, [BLOCK_K, BLOCK_N], smem_b_layout)
    acc = gl.full([BLOCK_M, BLOCK_N], 0.0, gl.float32, layout=mfma)

    a = gl.amd.cdna4.buffer_load(a_base, offs_a)
    b = gl.amd.cdna4.buffer_load(b_base, offs_b)
    if NUM_BUFFERS == 1:
        # Single LDS stage + register prefetch: the loads of slice k+1 are issued before the MFMAs
        # of slice k and written to LDS after them (two CTA barriers per K slice).
        smem_a.store(a)
        for k in range(1, K_ITERS):
            a = gl.amd.cdna4.buffer_load(a_base, offs_a + k * BLOCK_K)
            smem_b.store(b)
            b = gl.amd.cdna4.buffer_load(b_base, offs_b + k * BLOCK_K)
            acc = _mma_lds(smem_a, smem_b, acc, dot_a, dot_b, BLOCK_K, MMA_K)
            smem_a.store(a)
        smem_b.store(b)
        acc = _mma_lds(smem_a, smem_b, acc, dot_a, dot_b, BLOCK_K, MMA_K)
    elif NUM_BUFFERS == 3:
        gl.static_assert(K_ITERS >= 2)
        # Experimental: direct-to-LDS async copies (no register staging), 3 LDS stages, one barrier
        # per K slice: wait(slice k) -> barrier -> issue slice k+2 (its buffer was last read in k-1) -> MMA k.
        bufs_a = gl.allocate_shared_memory(h_ptr.type.element_ty, [3, BLOCK_M, BLOCK_K], smem_a_layout)
        bufs_b = gl.allocate_shared_memory(w_ptr.type.element_ty, [3, BLOCK_K, BLOCK_N], smem_b_layout)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(bufs_a.index(0), a_base, offs_a)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(bufs_b.index(0), b_base, offs_b)
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.buffer_load_to_shared(bufs_a.index(1), a_base, offs_a + BLOCK_K)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(bufs_b.index(1), b_base, offs_b + BLOCK_K)
        gl.amd.cdna4.async_copy.commit_group()
        for k in range(0, K_ITERS - 2):
            gl.amd.cdna4.async_copy.wait_group(1)
            gl.barrier()
            nxt = (k + 2) % 3
            gl.amd.cdna4.async_copy.buffer_load_to_shared(bufs_a.index(nxt), a_base, offs_a + (k + 2) * BLOCK_K)
            gl.amd.cdna4.async_copy.buffer_load_to_shared(bufs_b.index(nxt), b_base, offs_b + (k + 2) * BLOCK_K)
            gl.amd.cdna4.async_copy.commit_group()
            acc = _mma_lds_relaxed(bufs_a.index(k % 3), bufs_b.index(k % 3), acc, dot_a, dot_b, BLOCK_K, MMA_K)
        gl.amd.cdna4.async_copy.wait_group(1)
        gl.barrier()
        acc = _mma_lds_relaxed(
            bufs_a.index((K_ITERS - 2) % 3), bufs_b.index((K_ITERS - 2) % 3), acc, dot_a, dot_b, BLOCK_K, MMA_K
        )
        gl.amd.cdna4.async_copy.wait_group(0)
        gl.barrier()
        acc = _mma_lds_relaxed(
            bufs_a.index((K_ITERS - 1) % 3), bufs_b.index((K_ITERS - 1) % 3), acc, dot_a, dot_b, BLOCK_K, MMA_K
        )
    elif NUM_BUFFERS == 5:
        gl.static_assert(K_ITERS % 2 == 0)
        gl.static_assert(BLOCK_K // MMA_K == 4)
        # Two LDS stages filled by direct-to-LDS async copies (no register staging) with the barrier
        # off the critical path: per K slice the step-3 fragments are read, the copy of the next slice
        # (issued one slice earlier) is waited for, one CTA barrier, then the copy of the slice after
        # next is issued into the stage just consumed and the step-0 fragments of the next slice are
        # read under the step-3 MFMAs.
        # The copies write unswizzled tiles (every direct-to-LDS instruction stores 64 x 16 contiguous
        # bytes: no per-copy ds_bpermute address shuffles) from XOR-permuted global offsets, so that the
        # tiles read through the swizzled view hold the swizzled layout (16 B slot ``p`` of K row ``r``
        # holds K vector ``p ^ (r % 8)``).
        gl.static_assert(BLOCK_K == 64)
        plain_a: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=1, order=[1, 0])
        plain_b: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=1, order=[0, 1])
        offs_a = offs_am[:, None] * K + (offs_ak[None, :] ^ ((offs_am[:, None] & 7) << 3))
        offs_b = offs_bn[None, :] * K + (offs_bk[:, None] ^ ((offs_bn[None, :] & 7) << 3))
        # The XOR only permutes whole 8-element vectors: keep the 16 B vectorization of the copies.
        offs_a = gl.max_contiguous(gl.multiple_of(offs_a, [1, 8]), [1, 8])
        offs_b = gl.max_contiguous(gl.multiple_of(offs_b, [8, 1]), [8, 1])
        smem_a = gl.allocate_shared_memory(h_ptr.type.element_ty, [BLOCK_M, BLOCK_K], plain_a)
        smem_b = gl.allocate_shared_memory(w_ptr.type.element_ty, [BLOCK_K, BLOCK_N], plain_b)
        smem_a1 = gl.allocate_shared_memory(h_ptr.type.element_ty, [BLOCK_M, BLOCK_K], plain_a)
        smem_b1 = gl.allocate_shared_memory(w_ptr.type.element_ty, [BLOCK_K, BLOCK_N], plain_b)
        ra = _reinterpret(smem_a, h_ptr.type.element_ty, [BLOCK_M, BLOCK_K], smem_a_layout)
        rb = _reinterpret(smem_b, w_ptr.type.element_ty, [BLOCK_K, BLOCK_N], smem_b_layout)
        ra1 = _reinterpret(smem_a1, h_ptr.type.element_ty, [BLOCK_M, BLOCK_K], smem_a_layout)
        rb1 = _reinterpret(smem_b1, w_ptr.type.element_ty, [BLOCK_K, BLOCK_N], smem_b_layout)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(smem_a, a_base, offs_a)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(smem_b, b_base, offs_b)
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.buffer_load_to_shared(smem_a1, a_base + BLOCK_K, offs_a)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(smem_b1, b_base + BLOCK_K, offs_b)
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(1)
        gl.barrier()
        fa = gl.amd.cdna4.async_copy.load_shared_relaxed(ra.slice(0, MMA_K, dim=1), dot_a)
        fb = gl.amd.cdna4.async_copy.load_shared_relaxed(rb.slice(0, MMA_K, dim=0), dot_b)
        for k2 in range(0, (K_ITERS - 2) // 2):
            k = 2 * k2 + 2
            acc, fa, fb = _mma_xbar_async(
                smem_a,
                smem_b,
                ra,
                rb,
                ra1,
                rb1,
                fa,
                fb,
                acc,
                a_base + k * BLOCK_K,
                b_base + k * BLOCK_K,
                offs_a,
                offs_b,
                dot_a,
                dot_b,
                MMA_K,
                True,
            )
            acc, fa, fb = _mma_xbar_async(
                smem_a1,
                smem_b1,
                ra1,
                rb1,
                ra,
                rb,
                fa,
                fb,
                acc,
                a_base + (k + 1) * BLOCK_K,
                b_base + (k + 1) * BLOCK_K,
                offs_a,
                offs_b,
                dot_a,
                dot_b,
                MMA_K,
                True,
            )
        acc, fa, fb = _mma_xbar_async(
            smem_a, smem_b, ra, rb, ra1, rb1, fa, fb, acc, a_base, b_base, offs_a, offs_b, dot_a, dot_b, MMA_K, False
        )
        acc = gl.amd.cdna4.mfma(fa, fb, acc)
        for kk in gl.static_range(1, 4):
            fa = gl.amd.cdna4.async_copy.load_shared_relaxed(ra1.slice(kk * MMA_K, MMA_K, dim=1), dot_a)
            fb = gl.amd.cdna4.async_copy.load_shared_relaxed(rb1.slice(kk * MMA_K, MMA_K, dim=0), dot_b)
            acc = gl.amd.cdna4.mfma(fa, fb, acc)
    else:
        # Two LDS stages (separate allocations so the barrier analysis sees them as disjoint) +
        # register prefetch, unrolled by two: one CTA barrier per K slice. The K advance goes into
        # the scalar buffer base (per-lane offsets stay loop-invariant: no per-slice VGPR adds).
        # The main-loop instruction order is pinned by ``GEMM_MAINLOOP_SCHED``.
        smem_a1 = gl.allocate_shared_memory(h_ptr.type.element_ty, [BLOCK_M, BLOCK_K], smem_a_layout)
        smem_b1 = gl.allocate_shared_memory(w_ptr.type.element_ty, [BLOCK_K, BLOCK_N], smem_b_layout)
        smem_a.store(a)
        smem_b.store(b)
        for k2 in range(0, (K_ITERS - 1) // 2):
            k = 2 * k2 + 1
            a = gl.amd.cdna4.buffer_load(a_base + k * BLOCK_K, offs_a)
            b = gl.amd.cdna4.buffer_load(b_base + k * BLOCK_K, offs_b)
            acc = _mma_lds(smem_a, smem_b, acc, dot_a, dot_b, BLOCK_K, MMA_K)
            smem_a1.store(a)
            smem_b1.store(b)
            a = gl.amd.cdna4.buffer_load(a_base + (k + 1) * BLOCK_K, offs_a)
            b = gl.amd.cdna4.buffer_load(b_base + (k + 1) * BLOCK_K, offs_b)
            acc = _mma_lds(smem_a1, smem_b1, acc, dot_a, dot_b, BLOCK_K, MMA_K)
            smem_a.store(a)
            smem_b.store(b)
        if K_ITERS % 2 == 0:
            a = gl.amd.cdna4.buffer_load(a_base + (K_ITERS - 1) * BLOCK_K, offs_a)
            b = gl.amd.cdna4.buffer_load(b_base + (K_ITERS - 1) * BLOCK_K, offs_b)
            acc = _mma_lds(smem_a, smem_b, acc, dot_a, dot_b, BLOCK_K, MMA_K)
            smem_a1.store(a)
            smem_b1.store(b)
            acc = _mma_lds(smem_a1, smem_b1, acc, dot_a, dot_b, BLOCK_K, MMA_K)
        else:
            acc = _mma_lds(smem_a, smem_b, acc, dot_a, dot_b, BLOCK_K, MMA_K)
    return acc


@gluon.jit
def _gemm_tile_pp(
    h_ptr,
    w_ptr,
    row0,
    col0,
    M,
    N,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
):
    """NUM_BUFFERS=6 main loop: ``(acc_tl, acc_tr, acc_bl, acc_br)`` fp32 128x128 quadrants of the
    ``hidden[row0:+BM] @ weight[col0:+BN].T`` tile in the ``_pp_mfma_layout`` layout.

    Each quadrant operand (A top/bottom 128x64, B left/right 64x128) has its own double-buffered LDS
    tile filled by direct-to-LDS async copies (XOR-permuted global offsets, read through the swizzled
    view as in the NUM_BUFFERS=5 path). Per 64-wide K slice four regions run, each one quadrant MFMA
    stage followed by a memory stage (the next operand's fragment read + one quadrant copy), separated
    by CTA barriers. ``_mainloop_sched_patch`` delays waves 4..7 by one barrier before the loop (and
    waves 0..3 after it), so the two 4-wave groups alternate memory and MFMA stages (ping-pong), drops
    the workgroup fences of the stage barriers (their release would wait for every in-flight copy) and
    pins the stage boundaries. Because of the one-stage lag, every copy is waited for one region
    earlier than in lockstep (``wait_group(4)``): the lagging group's wait + barrier must precede the
    leading group's fragment read.
    """
    # The ping-pong patch splits the CTA into two 4-wave groups (threads 0..255 / 256..511).
    gl.static_assert(WARPS_M * WARPS_N == 8)
    BLOCK_K: gl.constexpr = 64
    gl.static_assert(K % (2 * BLOCK_K) == 0)
    HM: gl.constexpr = BLOCK_M // 2
    HN: gl.constexpr = BLOCK_N // 2
    NW: gl.constexpr = WARPS_M * WARPS_N
    lA: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [NW, 1], [1, 0])
    lB: gl.constexpr = gl.BlockedLayout([8, 1], [8, 8], [1, NW], [0, 1])
    pA: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=1, order=[1, 0])
    pB: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=1, order=[0, 1])
    sA: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=8, order=[1, 0])
    sB: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=8, order=[0, 1])
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=PP_INSTR, transposed=True, warps_per_cta=[WARPS_M, WARPS_N]
    )
    dA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    ety: gl.constexpr = h_ptr.type.element_ty

    wAt0 = gl.allocate_shared_memory(ety, [HM, BLOCK_K], pA)
    wAb0 = gl.allocate_shared_memory(ety, [HM, BLOCK_K], pA)
    wBl0 = gl.allocate_shared_memory(ety, [BLOCK_K, HN], pB)
    wBr0 = gl.allocate_shared_memory(ety, [BLOCK_K, HN], pB)
    wAt1 = gl.allocate_shared_memory(ety, [HM, BLOCK_K], pA)
    wAb1 = gl.allocate_shared_memory(ety, [HM, BLOCK_K], pA)
    wBl1 = gl.allocate_shared_memory(ety, [BLOCK_K, HN], pB)
    wBr1 = gl.allocate_shared_memory(ety, [BLOCK_K, HN], pB)
    rAt0 = _reinterpret(wAt0, ety, [HM, BLOCK_K], sA)
    rAb0 = _reinterpret(wAb0, ety, [HM, BLOCK_K], sA)
    rBl0 = _reinterpret(wBl0, ety, [BLOCK_K, HN], sB)
    rBr0 = _reinterpret(wBr0, ety, [BLOCK_K, HN], sB)
    rAt1 = _reinterpret(wAt1, ety, [HM, BLOCK_K], sA)
    rAb1 = _reinterpret(wAb1, ety, [HM, BLOCK_K], sA)
    rBl1 = _reinterpret(wBl1, ety, [BLOCK_K, HN], sB)
    rBr1 = _reinterpret(wBr1, ety, [BLOCK_K, HN], sB)

    offs_am = gl.arange(0, HM, gl.SliceLayout(1, lA))
    offs_ak = gl.arange(0, BLOCK_K, gl.SliceLayout(0, lA))
    offs_bn = gl.arange(0, HN, gl.SliceLayout(0, lB))
    offs_bk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, lB))
    a_base = h_ptr + row0.to(gl.int64) * K
    b_base = w_ptr + col0.to(gl.int64) * K
    # rows / vocab rows past the end are clamped (results masked by the caller); the K vectors are
    # XOR-permuted so the plain direct-to-LDS tiles read through the swizzled views hold the swizzle.
    am_t = gl.minimum(row0 + offs_am, M - 1) - row0
    am_b = gl.minimum(row0 + HM + offs_am, M - 1) - row0
    bn_l = gl.minimum(col0 + offs_bn, N - 1) - col0
    bn_r = gl.minimum(col0 + HN + offs_bn, N - 1) - col0
    xa = offs_ak[None, :] ^ ((offs_am[:, None] & 7) << 3)
    xb = offs_bk[:, None] ^ ((offs_bn[None, :] & 7) << 3)
    o_at = gl.max_contiguous(gl.multiple_of(am_t[:, None] * K + xa, [1, 8]), [1, 8])
    o_ab = gl.max_contiguous(gl.multiple_of(am_b[:, None] * K + xa, [1, 8]), [1, 8])
    o_bl = gl.max_contiguous(gl.multiple_of(bn_l[None, :] * K + xb, [8, 1]), [8, 1])
    o_br = gl.max_contiguous(gl.multiple_of(bn_r[None, :] * K + xb, [8, 1]), [8, 1])

    acc_tl = gl.zeros((HM, HN), gl.float32, mfma)
    acc_bl = gl.zeros((HM, HN), gl.float32, mfma)
    acc_tr = gl.zeros((HM, HN), gl.float32, mfma)
    acc_br = gl.zeros((HM, HN), gl.float32, mfma)
    ITERS: gl.constexpr = K // BLOCK_K

    gl.amd.cdna4.async_copy.buffer_load_to_shared(wBl0, b_base, o_bl)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(wAt0, a_base, o_at)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(wAb0, a_base, o_ab)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(wBr0, b_base, o_br)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(wBl1, b_base + BLOCK_K, o_bl)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(wAt1, a_base + BLOCK_K, o_at)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(wAb1, a_base + BLOCK_K, o_ab)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(wBr1, b_base + BLOCK_K, o_br)
    gl.amd.cdna4.async_copy.commit_group()
    a_base += 2 * BLOCK_K
    b_base += 2 * BLOCK_K
    gl.amd.cdna4.async_copy.wait_group(5)
    gl.barrier()
    b_left = gl.amd.cdna4.async_copy.load_shared_relaxed(rBl0, dB)
    a_top = gl.amd.cdna4.async_copy.load_shared_relaxed(rAt0, dA)

    for k in range(0, ITERS - 2, 2):
        # sub-iter 0 (buffer 0)
        gl.amd.cdna4.async_copy.wait_group(4)
        acc_tl = gl.amd.cdna4.mfma(a_top, b_left, acc_tl)
        gl.barrier()
        a_bot = gl.amd.cdna4.async_copy.load_shared_relaxed(rAb0, dA)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(wBl0, b_base, o_bl)
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(4)
        acc_bl = gl.amd.cdna4.mfma(a_bot, b_left, acc_bl)
        gl.barrier()
        b_right = gl.amd.cdna4.async_copy.load_shared_relaxed(rBr0, dB)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(wAt0, a_base, o_at)
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(4)
        acc_tr = gl.amd.cdna4.mfma(a_top, b_right, acc_tr)
        gl.barrier()
        b_left = gl.amd.cdna4.async_copy.load_shared_relaxed(rBl1, dB)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(wAb0, a_base, o_ab)
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(4)
        acc_br = gl.amd.cdna4.mfma(a_bot, b_right, acc_br)
        gl.barrier()
        a_top = gl.amd.cdna4.async_copy.load_shared_relaxed(rAt1, dA)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(wBr0, b_base, o_br)
        gl.amd.cdna4.async_copy.commit_group()
        # sub-iter 1 (buffer 1)
        gl.amd.cdna4.async_copy.wait_group(4)
        acc_tl = gl.amd.cdna4.mfma(a_top, b_left, acc_tl)
        gl.barrier()
        a_bot = gl.amd.cdna4.async_copy.load_shared_relaxed(rAb1, dA)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(wBl1, b_base + BLOCK_K, o_bl)
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(4)
        acc_bl = gl.amd.cdna4.mfma(a_bot, b_left, acc_bl)
        gl.barrier()
        b_right = gl.amd.cdna4.async_copy.load_shared_relaxed(rBr1, dB)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(wAt1, a_base + BLOCK_K, o_at)
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(4)
        acc_tr = gl.amd.cdna4.mfma(a_top, b_right, acc_tr)
        gl.barrier()
        b_left = gl.amd.cdna4.async_copy.load_shared_relaxed(rBl0, dB)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(wAb1, a_base + BLOCK_K, o_ab)
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(4)
        acc_br = gl.amd.cdna4.mfma(a_bot, b_right, acc_br)
        gl.barrier()
        a_top = gl.amd.cdna4.async_copy.load_shared_relaxed(rAt0, dA)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(wBr1, b_base + BLOCK_K, o_br)
        gl.amd.cdna4.async_copy.commit_group()
        a_base += 2 * BLOCK_K
        b_base += 2 * BLOCK_K

    acc_tl = gl.amd.cdna4.mfma(a_top, b_left, acc_tl)
    gl.amd.cdna4.async_copy.wait_group(5)
    a_bot = gl.amd.cdna4.async_copy.load_shared_relaxed(rAb0, dA)
    acc_bl = gl.amd.cdna4.mfma(a_bot, b_left, acc_bl)
    gl.amd.cdna4.async_copy.wait_group(4)
    b_right = gl.amd.cdna4.async_copy.load_shared_relaxed(rBr0, dB)
    acc_tr = gl.amd.cdna4.mfma(a_top, b_right, acc_tr)
    gl.amd.cdna4.async_copy.wait_group(3)
    b_left = gl.amd.cdna4.async_copy.load_shared_relaxed(rBl1, dB)
    acc_br = gl.amd.cdna4.mfma(a_bot, b_right, acc_br)
    gl.amd.cdna4.async_copy.wait_group(2)
    a_top = gl.amd.cdna4.async_copy.load_shared_relaxed(rAt1, dA)
    acc_tl = gl.amd.cdna4.mfma(a_top, b_left, acc_tl)
    gl.amd.cdna4.async_copy.wait_group(1)
    a_bot = gl.amd.cdna4.async_copy.load_shared_relaxed(rAb1, dA)
    acc_bl = gl.amd.cdna4.mfma(a_bot, b_left, acc_bl)
    gl.amd.cdna4.async_copy.wait_group(0)
    b_right = gl.amd.cdna4.async_copy.load_shared_relaxed(rBr1, dB)
    acc_tr = gl.amd.cdna4.mfma(a_top, b_right, acc_tr)
    acc_br = gl.amd.cdna4.mfma(a_bot, b_right, acc_br)
    return acc_tl, acc_tr, acc_bl, acc_br


@gluon.jit
def _mma_xbar_async(
    cur_wa,
    cur_wb,
    cur_a,
    cur_b,
    nxt_a,
    nxt_b,
    fa,
    fb,
    acc,
    a_next,
    b_next,
    offs_a,
    offs_b,
    dot_a: gl.constexpr,
    dot_b: gl.constexpr,
    MMA_K: gl.constexpr,
    LOAD_NEXT: gl.constexpr,
):
    """One 64-wide K slice of the NUM_BUFFERS=5 main loop (``fa``/``fb``: step-0 fragments of ``cur``;
    the async copy into ``nxt`` was issued one slice earlier); returns the step-0 fragments of ``nxt``."""
    acc = gl.amd.cdna4.mfma(fa, fb, acc)
    fa = gl.amd.cdna4.async_copy.load_shared_relaxed(cur_a.slice(MMA_K, MMA_K, dim=1), dot_a)
    fb = gl.amd.cdna4.async_copy.load_shared_relaxed(cur_b.slice(MMA_K, MMA_K, dim=0), dot_b)
    acc = gl.amd.cdna4.mfma(fa, fb, acc)
    fa = gl.amd.cdna4.async_copy.load_shared_relaxed(cur_a.slice(2 * MMA_K, MMA_K, dim=1), dot_a)
    fb = gl.amd.cdna4.async_copy.load_shared_relaxed(cur_b.slice(2 * MMA_K, MMA_K, dim=0), dot_b)
    acc = gl.amd.cdna4.mfma(fa, fb, acc)
    fa = gl.amd.cdna4.async_copy.load_shared_relaxed(cur_a.slice(3 * MMA_K, MMA_K, dim=1), dot_a)
    fb = gl.amd.cdna4.async_copy.load_shared_relaxed(cur_b.slice(3 * MMA_K, MMA_K, dim=0), dot_b)
    gl.amd.cdna4.async_copy.wait_group(0)
    gl.barrier()
    if LOAD_NEXT:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(cur_wa, a_next, offs_a)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(cur_wb, b_next, offs_b)
        gl.amd.cdna4.async_copy.commit_group()
    fa2 = gl.amd.cdna4.async_copy.load_shared_relaxed(nxt_a.slice(0, MMA_K, dim=1), dot_a)
    fb2 = gl.amd.cdna4.async_copy.load_shared_relaxed(nxt_b.slice(0, MMA_K, dim=0), dot_b)
    acc = gl.amd.cdna4.mfma(fa, fb, acc)
    return acc, fa2, fb2


@gluon.jit
def _mma_lds_relaxed(
    smem_a, smem_b, acc, dot_a: gl.constexpr, dot_b: gl.constexpr, BLOCK_K: gl.constexpr, MMA_K: gl.constexpr
):
    for kk in gl.static_range(BLOCK_K // MMA_K):
        cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(smem_a.slice(kk * MMA_K, MMA_K, dim=1), dot_a)
        cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(smem_b.slice(kk * MMA_K, MMA_K, dim=0), dot_b)
        acc = gl.amd.cdna4.mfma(cur_a, cur_b, acc)
    return acc


@gluon.jit
def _mma_lds(smem_a, smem_b, acc, dot_a: gl.constexpr, dot_b: gl.constexpr, BLOCK_K: gl.constexpr, MMA_K: gl.constexpr):
    # Read the operands in MMA_K-wide K slices so that only one slice of the A/B fragments is live
    # next to the 128-register accumulator (whole-BLOCK_K fragments spill at 2 waves/SIMD).
    for kk in gl.static_range(BLOCK_K // MMA_K):
        cur_a = smem_a.slice(kk * MMA_K, MMA_K, dim=1).load(dot_a)
        cur_b = smem_b.slice(kk * MMA_K, MMA_K, dim=0).load(dot_b)
        acc = gl.amd.cdna4.mfma(cur_a, cur_b, acc)
    return acc


@gluon.jit
def _add_pair(a0, a1, b0, b1):
    return a0 + b0, a1 + b1


@gluon.jit
def _tanh(x):
    # tanh(x) = 1 - 2 / (exp(2x) + 1); saturates cleanly to +-1 (exp overflow -> inf -> 0).
    return 1.0 - 2.0 / (gl.exp2(x * (2.0 * LOG2E)) + 1.0)


# ----------------------------------------------------------------------------------------------
# Forward mainloop
# ----------------------------------------------------------------------------------------------
@gluon.jit
def _fwd_capture_targets(
    z,
    e_begin,
    e_end,
    seg_base,
    col0,
    perm_ptr,
    labels_ptr,
    out_ptr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    TOPK: gl.constexpr,
    BLOCK_E: gl.constexpr,
    PAD: gl.constexpr = 2,
):
    """Write the target logits of this (row tile, vocab tile) from the fp32 ``z`` tile.

    ``col0`` is the GLOBAL vocab id of the tile's first column (``labels`` hold global ids).

    The tile's entries are ``perm[seg_base + e_begin : seg_base + e_end]``: indices ``lp`` local to the
    row tile's ``[BLOCK_M, TOPK]`` label block (flat index ``seg_base + lp`` into ``labels`` / ``out``,
    row ``lp // TOPK`` in the tile). The fp32 tile does not fit in LDS, so it is split (a register
    rename: every lane of the MFMA layout holds column pairs) into its even and odd columns, which are
    staged in turn through one padded ``[BLOCK_M, BLOCK_N / 2]`` fp32 buffer and gathered per entry.
    """
    if e_end > e_begin:
        HALF_N: gl.constexpr = BLOCK_N // 2
        buf_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[HALF_N, PAD]], [BLOCK_M, HALF_N], [1, 0])
        flat_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[HALF_N, PAD]], [BLOCK_M * HALF_N], [0])
        e_l: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
        buf = gl.allocate_shared_memory(gl.float32, [BLOCK_M, HALF_N], buf_l)
        flat_buf = _reinterpret(buf, gl.float32, [BLOCK_M * HALF_N], flat_l)
        z_even, z_odd = gl.split(gl.reshape(z, [BLOCK_M, HALF_N, 2]))
        for e0 in range(e_begin, e_end, BLOCK_E):
            e = e0 + gl.arange(0, BLOCK_E, layout=e_l)
            m = e < e_end
            lp = gl.load(perm_ptr + seg_base + e, mask=m, other=0).to(gl.int32)
            flat = seg_base + lp
            c = gl.load(labels_ptr + flat, mask=m, other=0).to(gl.int32) - col0
            odd = (c & 1) != 0
            li = gl.where(m, (lp // TOPK) * (BLOCK_N // 2) + (c >> 1), 0)
            gl.barrier()
            buf.store(z_even)
            gl.barrier()
            v_even = flat_buf.gather(li, 0)
            gl.barrier()
            buf.store(z_odd)
            gl.barrier()
            v_odd = flat_buf.gather(li, 0)
            gl.store(out_ptr + flat, gl.where(odd, v_odd, v_even), mask=m)


@gluon.jit
def _fwd_capture_targets_lr(
    z_l,
    z_r,
    e_begin,
    e_end,
    seg_base,
    col0,
    perm_ptr,
    labels_ptr,
    out_ptr,
    R_OFF,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    TOPK: gl.constexpr,
    BLOCK_E: gl.constexpr,
    PAD: gl.constexpr = 2,
):
    """``_fwd_capture_targets`` for the left/right ``[BLOCK_M, BLOCK_N]`` quadrants (rows ``R_OFF`` ..)
    of a NUM_BUFFERS=6 vocab tile: one pass over the tile's entries, four staging phases."""
    if e_end > e_begin:
        HALF_N: gl.constexpr = BLOCK_N // 2
        buf_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[HALF_N, PAD]], [BLOCK_M, HALF_N], [1, 0])
        flat_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[HALF_N, PAD]], [BLOCK_M * HALF_N], [0])
        e_l: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
        buf = gl.allocate_shared_memory(gl.float32, [BLOCK_M, HALF_N], buf_l)
        flat_buf = _reinterpret(buf, gl.float32, [BLOCK_M * HALF_N], flat_l)
        zl_even, zl_odd = gl.split(gl.reshape(z_l, [BLOCK_M, HALF_N, 2]))
        zr_even, zr_odd = gl.split(gl.reshape(z_r, [BLOCK_M, HALF_N, 2]))
        for e0 in range(e_begin, e_end, BLOCK_E):
            e = e0 + gl.arange(0, BLOCK_E, layout=e_l)
            m = e < e_end
            lp = gl.load(perm_ptr + seg_base + e, mask=m, other=0).to(gl.int32)
            flat = seg_base + lp
            c = gl.load(labels_ptr + flat, mask=m, other=0).to(gl.int32) - col0
            r = lp // TOPK - R_OFF
            m = m & (r >= 0) & (r < BLOCK_M)
            right = c >= BLOCK_N
            cq = gl.where(right, c - BLOCK_N, c)
            odd = (cq & 1) != 0
            li = gl.where(m, r * HALF_N + (cq >> 1), 0)
            gl.barrier()
            buf.store(zl_even)
            gl.barrier()
            v_le = flat_buf.gather(li, 0)
            gl.barrier()
            buf.store(zl_odd)
            gl.barrier()
            v_lo = flat_buf.gather(li, 0)
            gl.barrier()
            buf.store(zr_even)
            gl.barrier()
            v_re = flat_buf.gather(li, 0)
            gl.barrier()
            buf.store(zr_odd)
            gl.barrier()
            v_ro = flat_buf.gather(li, 0)
            v = gl.where(right, gl.where(odd, v_ro, v_re), gl.where(odd, v_lo, v_le))
            gl.store(out_ptr + flat, v, mask=m)


@gluon.jit
def _fwd_capture_targets_rows(
    z_l,
    z_r,
    rows,
    row_valid,
    tile_col0,
    tile_cols,
    labels_ptr,
    out_ptr,
    TOPK: gl.constexpr,
    HN: gl.constexpr,
    col_l: gl.constexpr,
):
    """Small-topk target capture (only called for 128-row halves that hold at least one entry, per the
    host bucketing): per label slot, a per-row compare against the tile's columns.

    ``tile_col0`` is the global vocab id of the left quadrant's column 0 and ``tile_cols`` the number of
    valid (in-shard) columns of the ``2 * HN`` wide tile. Each hit row gets exactly the fp32 ``z`` value
    (a masked row sum with a single non-zero term), i.e. the same value the row max/sum were built from.
    """
    cols = gl.arange(0, HN, layout=col_l)
    rows64 = gl.where(row_valid, rows, 0).to(gl.int64) * TOPK
    for q in gl.static_range(TOPK):
        lab = gl.load(labels_ptr + rows64 + q, mask=row_valid, other=-1) - tile_col0
        hit = row_valid & (lab >= 0) & (lab < tile_cols)
        lab = gl.where(hit, lab, -1).to(gl.int32)
        sel = gl.where(cols[None, :] == lab[:, None], z_l, 0.0) + gl.where(
            (cols + HN)[None, :] == lab[:, None], z_r, 0.0
        )
        gl.store(out_ptr + rows64 + q, gl.sum(sel, axis=1), mask=hit)


@gluon.jit
def _fwd_pp_half(
    acc_l,
    acc_r,
    half: gl.constexpr,
    row0,
    col0,
    pid_n,
    bias_ptr,
    pmax_ptr,
    psum_ptr,
    pwsum_ptr,
    M,
    N,
    num_splits,
    inv_temperature,
    inv_softcap,
    softcap_x_inv_t,
    cap_begin,
    cap_end,
    cap_perm_ptr,
    cap_labels_ptr,
    cap_out_ptr,
    vocab_start,
    HAS_BIAS: gl.constexpr,
    HAS_SOFTCAP: gl.constexpr,
    HM: gl.constexpr,
    HN: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    layout: gl.constexpr,
    CAPTURE: gl.constexpr,
    CAP_TOPK: gl.constexpr,
    CAP_BLOCK_E: gl.constexpr,
):
    """Forward epilogue of one 128-row half (left + right quadrants) of a NUM_BUFFERS=6 tile.

    Partials per row: tile max ``m``, ``sum exp(z - m)`` and ``sum exp(z - m) * (z - m)`` (the
    weighted sum relative to the tile max, so large common logit offsets do not cancel).
    ``CAPTURE``: 0 none, 1 bucketed LDS-staged gather (``_fwd_capture_targets_lr``, entries
    ``[cap_begin, cap_end)``), 2 per-row compare (``_fwd_capture_targets_rows``, small topk; ``cap_end`` =
    number of entries in this half).
    """
    row_l: gl.constexpr = gl.SliceLayout(1, layout)
    col_l: gl.constexpr = gl.SliceLayout(0, layout)
    cols_l = col0 + gl.arange(0, HN, layout=col_l)
    cols_r = cols_l + HN
    rows = row0 + half * HM + gl.arange(0, HM, layout=row_l)
    row_valid = rows < M
    if HAS_BIAS:
        acc_l = acc_l + gl.load(bias_ptr + cols_l, mask=cols_l < N, other=0.0)[None, :]
        acc_r = acc_r + gl.load(bias_ptr + cols_r, mask=cols_r < N, other=0.0)[None, :]
    if HAS_SOFTCAP:
        z_l = _tanh(acc_l * inv_softcap) * softcap_x_inv_t
        z_r = _tanh(acc_r * inv_softcap) * softcap_x_inv_t
    else:
        z_l = acc_l * inv_temperature
        z_r = acc_r * inv_temperature
    if CAPTURE == 1:
        seg_base = row0.to(gl.int64) * CAP_TOPK
        _fwd_capture_targets_lr(
            z_l,
            z_r,
            cap_begin,
            cap_end,
            seg_base,
            vocab_start + col0,
            cap_perm_ptr,
            cap_labels_ptr,
            cap_out_ptr,
            half * HM,
            HM,
            HN,
            NUM_WARPS,
            CAP_TOPK,
            CAP_BLOCK_E,
        )
    elif CAPTURE == 2:
        if cap_end > 0:
            _fwd_capture_targets_rows(
                z_l,
                z_r,
                rows,
                row_valid,
                vocab_start + col0,
                gl.minimum(N - col0, 2 * HN),
                cap_labels_ptr,
                cap_out_ptr,
                CAP_TOPK,
                HN,
                col_l,
            )
    z_l = z_l + gl.where(cols_l < N, 0.0, MASK_PENALTY)[None, :]
    z_r = z_r + gl.where(cols_r < N, 0.0, MASK_PENALTY)[None, :]
    row_max = gl.maximum(gl.max(z_l, axis=1), gl.max(z_r, axis=1))
    d_l = z_l - row_max[:, None]
    d_r = z_r - row_max[:, None]
    p_l = gl.exp2(d_l * LOG2E)
    p_r = gl.exp2(d_r * LOG2E)
    s_l, w_l = gl.reduce((p_l, p_l * d_l), 1, _add_pair)
    s_r, w_r = gl.reduce((p_r, p_r * d_r), 1, _add_pair)
    out = rows.to(gl.int64) * num_splits + pid_n
    gl.store(pmax_ptr + out, row_max, mask=row_valid)
    gl.store(psum_ptr + out, s_l + s_r, mask=row_valid)
    gl.store(pwsum_ptr + out, w_l + w_r, mask=row_valid)


@gluon.jit
def _fwd_mainloop_kernel(
    h_ptr,
    w_ptr,
    bias_ptr,
    pmax_ptr,
    psum_ptr,
    pwsum_ptr,
    M,
    N,
    num_splits,
    inv_temperature,
    inv_softcap,
    softcap_x_inv_t,
    cap_off_ptr,
    cap_perm_ptr,
    cap_labels_ptr,
    cap_out_ptr,
    vocab_start,
    K: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    HAS_SOFTCAP: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    GROUP_M: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    CAPTURE: gl.constexpr = 0,
    CAP_TOPK: gl.constexpr = 1,
    CAP_BLOCK_E: gl.constexpr = 512,
):
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[32, 32, 16], transposed=True, warps_per_cta=[WARPS_M, WARPS_N]
    )

    num_pid_m = gl.cdiv(M, BLOCK_M)
    pid_m, pid_n = _tile_coords(gl.program_id(0), num_pid_m, num_splits, GROUP_M, NUM_XCDS)
    row0 = pid_m * BLOCK_M
    col0 = pid_n * BLOCK_N
    # Issued before the main loop so that their latency is hidden.
    if CAPTURE == 1:
        cap_begin = gl.load(cap_off_ptr + pid_m * (num_splits + 1) + pid_n)
        cap_end = gl.load(cap_off_ptr + pid_m * (num_splits + 1) + pid_n + 1)
    else:
        cap_begin = 0
        cap_end = 0
    if CAPTURE == 2:
        # Entry counts per 128-row half tile (the offsets are bucketed at BLOCK_M / 2 rows).
        num_half_tiles = gl.cdiv(M, BLOCK_M // 2)
        h1_ok = 2 * pid_m + 1 < num_half_tiles
        off0 = cap_off_ptr + (2 * pid_m) * (num_splits + 1) + pid_n
        off1 = off0 + (num_splits + 1)
        cap_hits0 = gl.load(off0 + 1) - gl.load(off0)
        cap_hits1 = gl.load(off1 + 1, mask=h1_ok, other=0) - gl.load(off1, mask=h1_ok, other=0)
    else:
        cap_hits0 = 0
        cap_hits1 = 0

    if NUM_BUFFERS == 6:
        pp_l: gl.constexpr = gl.amd.AMDMFMALayout(
            version=4, instr_shape=PP_INSTR, transposed=True, warps_per_cta=[WARPS_M, WARPS_N]
        )
        acc_tl, acc_tr, acc_bl, acc_br = _gemm_tile_pp(
            h_ptr, w_ptr, row0, col0, M, N, K, BLOCK_M, BLOCK_N, WARPS_M, WARPS_N
        )
        for half in gl.static_range(2):
            if half == 0:
                acc_l = acc_tl
                acc_r = acc_tr
            else:
                acc_l = acc_bl
                acc_r = acc_br
            if CAPTURE == 2:
                if half == 0:
                    cap_end = cap_hits0
                else:
                    cap_end = cap_hits1
            _fwd_pp_half(
                acc_l,
                acc_r,
                half,
                row0,
                col0,
                pid_n,
                bias_ptr,
                pmax_ptr,
                psum_ptr,
                pwsum_ptr,
                M,
                N,
                num_splits,
                inv_temperature,
                inv_softcap,
                softcap_x_inv_t,
                cap_begin,
                cap_end,
                cap_perm_ptr,
                cap_labels_ptr,
                cap_out_ptr,
                vocab_start,
                HAS_BIAS,
                HAS_SOFTCAP,
                BLOCK_M // 2,
                BLOCK_N // 2,
                WARPS_M * WARPS_N,
                pp_l,
                CAPTURE,
                CAP_TOPK,
                CAP_BLOCK_E,
            )
    else:
        _fwd_tile_epilogue(
            h_ptr,
            w_ptr,
            bias_ptr,
            pmax_ptr,
            psum_ptr,
            pwsum_ptr,
            M,
            N,
            num_splits,
            inv_temperature,
            inv_softcap,
            softcap_x_inv_t,
            cap_perm_ptr,
            cap_labels_ptr,
            cap_out_ptr,
            vocab_start,
            row0,
            col0,
            pid_n,
            cap_begin,
            cap_end,
            K,
            HAS_BIAS,
            HAS_SOFTCAP,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            WARPS_M,
            WARPS_N,
            NUM_BUFFERS,
            CAPTURE,
            CAP_TOPK,
            CAP_BLOCK_E,
            mfma,
        )


@gluon.jit
def _fwd_tile_epilogue(
    h_ptr,
    w_ptr,
    bias_ptr,
    pmax_ptr,
    psum_ptr,
    pwsum_ptr,
    M,
    N,
    num_splits,
    inv_temperature,
    inv_softcap,
    softcap_x_inv_t,
    cap_perm_ptr,
    cap_labels_ptr,
    cap_out_ptr,
    vocab_start,
    row0,
    col0,
    pid_n,
    cap_begin,
    cap_end,
    K: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    HAS_SOFTCAP: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    CAPTURE: gl.constexpr,
    CAP_TOPK: gl.constexpr,
    CAP_BLOCK_E: gl.constexpr,
    mfma: gl.constexpr,
):
    """Single-accumulator main loop (NUM_BUFFERS 1/2/3/5) + forward epilogue of one tile (``CAPTURE`` 0 or 1)."""
    gl.static_assert(CAPTURE != 2)
    row_l: gl.constexpr = gl.SliceLayout(1, mfma)
    col_l: gl.constexpr = gl.SliceLayout(0, mfma)
    acc = _gemm_tile(h_ptr, w_ptr, row0, col0, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N, NUM_BUFFERS)

    cols = col0 + gl.arange(0, BLOCK_N, layout=col_l)
    col_valid = cols < N
    if HAS_BIAS:
        bias = gl.load(bias_ptr + cols, mask=col_valid, other=0.0)
        acc = acc + bias[None, :]
    if HAS_SOFTCAP:
        z = _tanh(acc * inv_softcap) * softcap_x_inv_t
    else:
        z = acc * inv_temperature
    if CAPTURE == 1:
        _fwd_capture_targets(
            z,
            cap_begin,
            cap_end,
            row0.to(gl.int64) * CAP_TOPK,
            vocab_start + col0,
            cap_perm_ptr,
            cap_labels_ptr,
            cap_out_ptr,
            BLOCK_M,
            BLOCK_N,
            WARPS_M * WARPS_N,
            CAP_TOPK,
            CAP_BLOCK_E,
        )
    # Columns past N get a large finite penalty instead of -inf: exp2 underflows them to exactly 0
    # and p * z stays 0 (no inf * 0), with a single add per element instead of a select.
    z = z + gl.where(col_valid, 0.0, MASK_PENALTY)[None, :]
    row_max = gl.max(z, axis=1)
    d = z - row_max[:, None]
    p = gl.exp2(d * LOG2E)
    # One two-operand reduction: each element's p and p*(z - max) are folded in the same pass, so the
    # probability tile never has to stay live next to the logits tile.
    row_sum, row_wsum = gl.reduce((p, p * d), 1, _add_pair)

    rows = row0 + gl.arange(0, BLOCK_M, layout=row_l)
    out = rows.to(gl.int64) * num_splits + pid_n
    row_valid = rows < M
    gl.store(pmax_ptr + out, row_max, mask=row_valid)
    gl.store(psum_ptr + out, row_sum, mask=row_valid)
    gl.store(pwsum_ptr + out, row_wsum, mask=row_valid)


def linear_cross_entropy_fwd_mainloop(N: int, K: int, HAS_BIAS: bool = False, HAS_SOFTCAP: bool = False, **overrides):
    """Return ``launch(hidden, weight, bias_fp32, inv_t, inv_softcap, softcap, pmax, psum, pwsum, capture=None)``.

    ``num_splits = cdiv(N, BLOCK_N)`` must match the partial buffers' second dimension. Partials per
    (row, vocab tile): max ``m``, ``sum exp(z - m)``, ``sum exp(z - m) * (z - m)``.
    """
    opts = {**FWD_COMPILE_OPTIONS, **overrides.pop("compile_options", {})}
    cfg = {**FWD_CONFIG, **overrides}
    assert K % cfg["BLOCK_K"] == 0, f"hidden size {K} must be a multiple of {cfg['BLOCK_K']}"
    num_warps = cfg["WARPS_M"] * cfg["WARPS_N"]
    num_splits = triton.cdiv(N, cfg["BLOCK_N"])

    def launch(hidden, weight, bias, inv_temperature, inv_softcap, softcap, pmax, psum, pwsum, capture=None):
        """``capture = (tile_offsets, perm, labels, out, vocab_start)`` writes the target logits ``out``
        [M, topk] from the fp32 logits tile (see ``_fwd_capture_targets``; ``tile_offsets`` is
        ``[cdiv(M, BLOCK_M), num_splits + 1]`` over this shard's local vocab tiles, ``labels`` are global
        ids, ``vocab_start`` the shard's first global id). Labels outside the shard are not written."""
        M = hidden.shape[0]
        assert pmax.shape == (M, num_splits)
        grid = (triton.cdiv(M, cfg["BLOCK_M"]) * num_splits,)
        if capture is None:
            cap_args = (pmax, pmax, pmax, pmax, 0)
            cap_kw = {}
        else:
            tile_offsets, perm, labels, out, vocab_start = capture
            topk = labels.shape[1]
            mode = fwd_capture_mode(topk)
            assert mode == 1 or cfg["NUM_BUFFERS"] == 6
            assert tile_offsets.shape[0] == triton.cdiv(M, cfg["BLOCK_M"] // (2 if mode == 2 else 1))
            cap_args = (tile_offsets, perm, labels, out, int(vocab_start))
            cap_kw = dict(CAPTURE=mode, CAP_TOPK=topk)
        return _fwd_mainloop_kernel[grid](
            hidden,
            weight,
            bias,
            pmax,
            psum,
            pwsum,
            M,
            N,
            num_splits,
            float(inv_temperature),
            float(inv_softcap),
            float(softcap) * float(inv_temperature),
            *cap_args,
            K=K,
            HAS_BIAS=HAS_BIAS,
            HAS_SOFTCAP=HAS_SOFTCAP,
            num_warps=num_warps,
            **cap_kw,
            **opts,
            **cfg,
        )

    return launch


# ----------------------------------------------------------------------------------------------
# Split merge / finalize / TP glue
# ----------------------------------------------------------------------------------------------
_RED_BLOCK_R = 16
_RED_BLOCK_S = 64
_RED_WARPS = 4


@gluon.jit
def _merge_splits(
    pmax_ptr,
    psum_ptr,
    pwsum_ptr,
    rows,
    row_valid,
    num_splits,
    BLOCK_R: gl.constexpr,
    BLOCK_S: gl.constexpr,
    layout: gl.constexpr,
):
    """Online merge of the per-split (max, sum, weighted sum) of ``rows`` (SliceLayout(1, layout)).

    Every split's ``sum`` and ``wsum = sum exp(z - m) * (z - m)`` are relative to its own max ``m``; the
    result is relative to the merged max ``M``: ``wsum_M = sum_j e^(m_j - M) * (wsum_j + (m_j - M) * sum_j)``.
    """
    row_l: gl.constexpr = gl.SliceLayout(1, layout)
    s_l: gl.constexpr = gl.SliceLayout(0, layout)
    run_max = gl.full([BLOCK_R], float("-inf"), gl.float32, layout=row_l)
    run_sum = gl.full([BLOCK_R], 0.0, gl.float32, layout=row_l)
    run_wsum = gl.full([BLOCK_R], 0.0, gl.float32, layout=row_l)
    base = rows.to(gl.int64)[:, None] * num_splits
    for s0 in range(0, num_splits, BLOCK_S):
        splits = s0 + gl.arange(0, BLOCK_S, layout=s_l)
        mask = row_valid[:, None] & (splits < num_splits)[None, :]
        offs = base + splits[None, :]
        pm = gl.load(pmax_ptr + offs, mask=mask, other=float("-inf"))
        ps = gl.load(psum_ptr + offs, mask=mask, other=0.0)
        pw = gl.load(pwsum_ptr + offs, mask=mask, other=0.0)
        new_max = gl.maximum(run_max, gl.max(pm, axis=1))
        # Guard rows whose max is still -inf (only masked rows): avoid (-inf) - (-inf).
        safe_max = gl.where(new_max == float("-inf"), 0.0, new_max)
        delta = gl.where(mask, pm - safe_max[:, None], 0.0)
        coef = gl.where(mask, gl.exp2(delta * LOG2E), 0.0)
        run_delta = gl.where(run_max == float("-inf"), 0.0, run_max - safe_max)
        rescale = gl.exp2(run_delta * LOG2E)
        run_wsum = (run_wsum + run_delta * run_sum) * rescale + gl.sum((pw + delta * ps) * coef, axis=1)
        run_sum = run_sum * rescale + gl.sum(ps * coef, axis=1)
        run_max = new_max
    return run_max, run_sum, run_wsum


@gluon.jit
def _fwd_local_reduce_kernel(
    pmax_ptr,
    psum_ptr,
    pwsum_ptr,
    out_max_ptr,
    out_sum_ptr,
    out_wsum_ptr,
    M,
    num_splits,
    BLOCK_R: gl.constexpr,
    BLOCK_S: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [NUM_WARPS, 1], [1, 0])
    rows = gl.program_id(0) * BLOCK_R + gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, layout))
    row_valid = rows < M
    m, s, w = _merge_splits(pmax_ptr, psum_ptr, pwsum_ptr, rows, row_valid, num_splits, BLOCK_R, BLOCK_S, layout)
    gl.store(out_max_ptr + rows, m, mask=row_valid)
    gl.store(out_sum_ptr + rows, s, mask=row_valid)
    gl.store(out_wsum_ptr + rows, w, mask=row_valid)


def linear_cross_entropy_fwd_local_reduce(num_splits: int):
    """Return ``launch(pmax, psum, pwsum, out_max, out_sum, out_wsum)`` merging ``[M, num_splits]`` partials."""

    def launch(partial_max, partial_sum, partial_weighted_sum, out_max, out_sum, out_weighted_sum):
        M = partial_max.shape[0]
        assert partial_max.shape[1] == num_splits
        _fwd_local_reduce_kernel[(triton.cdiv(M, _RED_BLOCK_R),)](
            partial_max,
            partial_sum,
            partial_weighted_sum,
            out_max,
            out_sum,
            out_weighted_sum,
            M,
            num_splits,
            BLOCK_R=_RED_BLOCK_R,
            BLOCK_S=_RED_BLOCK_S,
            NUM_WARPS=_RED_WARPS,
            num_warps=_RED_WARPS,
        )

    return launch


@gluon.jit
def _fwd_finalize_local_kernel(
    pmax_ptr,
    psum_ptr,
    pwsum_ptr,
    target_ptr,
    logprobs_ptr,
    entropy_ptr,
    max_ptr,
    sum_ptr,
    mean_ptr,
    M,
    num_splits,
    TOPK: gl.constexpr,
    BLOCK_R: gl.constexpr,
    BLOCK_S: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [NUM_WARPS, 1], [1, 0])
    rows = gl.program_id(0) * BLOCK_R + gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, layout))
    row_valid = rows < M
    m, s, w = _merge_splits(pmax_ptr, psum_ptr, pwsum_ptr, rows, row_valid, num_splits, BLOCK_R, BLOCK_S, layout)
    log_s = gl.log(s)
    mean_shift = w / s  # mean - max (<= 0)
    gl.store(max_ptr + rows, m, mask=row_valid)
    gl.store(sum_ptr + rows, s, mask=row_valid)
    gl.store(mean_ptr + rows, mean_shift, mask=row_valid)
    gl.store(entropy_ptr + rows, log_s - mean_shift, mask=row_valid)
    _store_logprobs(target_ptr, logprobs_ptr, rows, row_valid, m, log_s, TOPK, 0, TOPK, BLOCK_S, layout)


@gluon.jit
def _store_logprobs(
    src_ptr,
    logprobs_ptr,
    rows,
    row_valid,
    row_max,
    log_sum,
    TOPK: gl.constexpr,
    SRC_OFF: gl.constexpr,
    SRC_STRIDE: gl.constexpr,
    BLOCK_Q: gl.constexpr,
    layout: gl.constexpr,
):
    q_l: gl.constexpr = gl.SliceLayout(0, layout)
    for q0 in gl.static_range(0, TOPK, BLOCK_Q):
        q = q0 + gl.arange(0, BLOCK_Q, layout=q_l)
        mask = row_valid[:, None] & (q < TOPK)[None, :]
        r64 = rows.to(gl.int64)[:, None]
        t = gl.load(src_ptr + r64 * SRC_STRIDE + SRC_OFF + q[None, :], mask=mask, other=0.0)
        # z_t <= max holds by construction (same fp32 tile); the clamp is only a safety net.
        lp = gl.minimum(t - row_max[:, None], 0.0) - log_sum[:, None]
        gl.store(logprobs_ptr + r64 * TOPK + q[None, :], lp, mask=mask)


def linear_cross_entropy_fwd_finalize_local(num_splits: int, topk: int):
    """Return ``launch(pmax, psum, pwsum, target_logits, logprobs, entropy, max_logits, sum_exp, mean_shift)``
    (TP=1; ``mean_shift`` = softmax-weighted mean logit minus ``max_logits``)."""

    def launch(
        partial_max,
        partial_sum,
        partial_weighted_sum,
        target_logits,
        logprobs,
        entropy,
        max_logits,
        sum_exp,
        mean_shift,
    ):
        M = partial_max.shape[0]
        _fwd_finalize_local_kernel[(triton.cdiv(M, _RED_BLOCK_R),)](
            partial_max,
            partial_sum,
            partial_weighted_sum,
            target_logits,
            logprobs,
            entropy,
            max_logits,
            sum_exp,
            mean_shift,
            M,
            num_splits,
            TOPK=topk,
            BLOCK_R=_RED_BLOCK_R,
            BLOCK_S=_RED_BLOCK_S,
            NUM_WARPS=_RED_WARPS,
            num_warps=_RED_WARPS,
        )

    return launch


@gluon.jit
def _fwd_prepare_reduce_kernel(
    local_max_ptr,
    global_max_ptr,
    local_sum_ptr,
    local_wsum_ptr,
    target_ptr,
    reduced_ptr,
    M,
    TOPK: gl.constexpr,
    BLOCK_R: gl.constexpr,
    BLOCK_Q: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [NUM_WARPS, 1], [1, 0])
    rows = gl.program_id(0) * BLOCK_R + gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, layout))
    row_valid = rows < M
    lm = gl.load(local_max_ptr + rows, mask=row_valid, other=0.0)
    gm = gl.load(global_max_ptr + rows, mask=row_valid, other=0.0)
    delta = lm - gm
    scale = gl.exp2(delta * LOG2E)
    ls = gl.load(local_sum_ptr + rows, mask=row_valid, other=0.0)
    lw = gl.load(local_wsum_ptr + rows, mask=row_valid, other=0.0)
    r64 = rows.to(gl.int64)
    # Rescale the local (sum, weighted sum) from the local max to the global max.
    gl.store(reduced_ptr + r64 * (TOPK + 2), ls * scale, mask=row_valid)
    gl.store(reduced_ptr + r64 * (TOPK + 2) + 1, (lw + delta * ls) * scale, mask=row_valid)
    q_l: gl.constexpr = gl.SliceLayout(0, layout)
    for q0 in gl.static_range(0, TOPK, BLOCK_Q):
        q = q0 + gl.arange(0, BLOCK_Q, layout=q_l)
        mask = row_valid[:, None] & (q < TOPK)[None, :]
        t = gl.load(target_ptr + r64[:, None] * TOPK + q[None, :], mask=mask, other=0.0)
        gl.store(reduced_ptr + r64[:, None] * (TOPK + 2) + 2 + q[None, :], t, mask=mask)


def linear_cross_entropy_fwd_prepare_reduce(topk: int):
    """Return ``launch(local_max, global_max, local_sum, local_wsum, target_logits, reduced[M, topk+2])``.

    ``reduced[:, 0]`` / ``[:, 1]`` = sum / weighted sum relative to ``global_max``; ``[:, 2:]`` = target
    logits (0 for labels outside this shard), to be all-reduced (SUM) across the TP ranks.
    """

    def launch(local_max, global_max, local_sum, local_weighted_sum, target_logits, reduced):
        M = local_max.shape[0]
        _fwd_prepare_reduce_kernel[(triton.cdiv(M, _RED_BLOCK_R),)](
            local_max,
            global_max,
            local_sum,
            local_weighted_sum,
            target_logits,
            reduced,
            M,
            TOPK=topk,
            BLOCK_R=_RED_BLOCK_R,
            BLOCK_Q=_RED_BLOCK_S,
            NUM_WARPS=_RED_WARPS,
            num_warps=_RED_WARPS,
        )

    return launch


@gluon.jit
def _fwd_finalize_kernel(
    global_max_ptr,
    reduced_ptr,
    logprobs_ptr,
    entropy_ptr,
    sum_ptr,
    mean_ptr,
    M,
    TOPK: gl.constexpr,
    BLOCK_R: gl.constexpr,
    BLOCK_Q: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [NUM_WARPS, 1], [1, 0])
    rows = gl.program_id(0) * BLOCK_R + gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, layout))
    row_valid = rows < M
    r64 = rows.to(gl.int64)
    gm = gl.load(global_max_ptr + rows, mask=row_valid, other=0.0)
    s = gl.load(reduced_ptr + r64 * (TOPK + 2), mask=row_valid, other=1.0)
    w = gl.load(reduced_ptr + r64 * (TOPK + 2) + 1, mask=row_valid, other=0.0)
    log_s = gl.log(s)
    mean_shift = w / s
    gl.store(sum_ptr + rows, s, mask=row_valid)
    gl.store(mean_ptr + rows, mean_shift, mask=row_valid)
    gl.store(entropy_ptr + rows, log_s - mean_shift, mask=row_valid)
    _store_logprobs(reduced_ptr, logprobs_ptr, rows, row_valid, gm, log_s, TOPK, 2, TOPK + 2, BLOCK_Q, layout)


def linear_cross_entropy_fwd_finalize(topk: int):
    """Return ``launch(global_max, reduced, logprobs, entropy, sum_exp, mean_shift)`` (TP > 1; the row max
    to save for the backward is ``global_max`` itself)."""

    def launch(global_max, reduced, logprobs, entropy, sum_exp, mean_shift):
        M = global_max.shape[0]
        _fwd_finalize_kernel[(triton.cdiv(M, _RED_BLOCK_R),)](
            global_max,
            reduced,
            logprobs,
            entropy,
            sum_exp,
            mean_shift,
            M,
            TOPK=topk,
            BLOCK_R=_RED_BLOCK_R,
            BLOCK_Q=_RED_BLOCK_S,
            NUM_WARPS=_RED_WARPS,
            num_warps=_RED_WARPS,
        )

    return launch


# ----------------------------------------------------------------------------------------------
# Backward dlogits recompute
# ----------------------------------------------------------------------------------------------
@gluon.jit
def _bwd_row_consts(
    rows_c,
    max_ptr,
    sum_ptr,
    mean_ptr,
    glp_sum_ptr,
    gent_ptr,
    HAS_LOGPROBS_GRAD: gl.constexpr,
    HAS_ENTROPY_GRAD: gl.constexpr,
    BLOCK_M: gl.constexpr,
    layout: gl.constexpr,
):
    """Per-row constants of the dlogits epilogues: ``(max, a, b)`` with ``grad = e * (a - b * d)``.

    ``d = z - max``, ``e = exp(d)``, ``prob = e / sum_exp`` (no ``lse = max + log(sum_exp)``, which
    cancels under large logit offsets). With ``mean - z = mean_shift - d``:
    ``grad = prob * (-sum_q g_q + g_ent * (mean - z))``, so ``a = (-sum_q g_q + g_ent * mean_shift) / sum_exp``
    and ``b = g_ent / sum_exp`` (``1 / sum_exp`` folded into the per-row constants).
    """
    row_max = gl.load(max_ptr + rows_c)
    inv_sum = 1.0 / gl.load(sum_ptr + rows_c)
    if HAS_LOGPROBS_GRAD:
        a = -gl.load(glp_sum_ptr + rows_c)
    else:
        a = gl.full([BLOCK_M], 0.0, gl.float32, layout=layout)
    if HAS_ENTROPY_GRAD:
        g_ent = gl.load(gent_ptr + rows_c)
        a = a + g_ent * gl.load(mean_ptr + rows_c)
        g_ent = g_ent * inv_sum
    else:
        g_ent = a
    return row_max, a * inv_sum, g_ent


@gluon.jit
def _bwd_dlogits_kernel(
    h_ptr,
    w_ptr,
    labels_ptr,
    bias_ptr,
    max_ptr,
    sum_ptr,
    mean_ptr,
    glp_ptr,
    glp_sum_ptr,
    gent_ptr,
    dl_ptr,
    M,
    N,
    vocab_start,
    vocab_offset,
    dl_stride,
    num_pid_n,
    inv_temperature,
    inv_softcap,
    softcap_x_inv_t,
    K: gl.constexpr,
    TOPK: gl.constexpr,
    DENSE_LABELS: gl.constexpr,
    HAS_LOGPROBS_GRAD: gl.constexpr,
    HAS_ENTROPY_GRAD: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    HAS_SOFTCAP: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    GROUP_M: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    TRANS_OUT: gl.constexpr = 0,
    BUF_STORE: gl.constexpr = False,
):
    """dlogits[:, chunk tile] = d(loss)/d(raw logits) for one vocab chunk starting at ``vocab_offset``.

    ``TRANS_OUT``: the tile is computed with swapped operands (``weight @ hidden.T``, vocab along the
    MFMA rows) and stored to the transposed ``[chunk, M]`` dlogits (``dl_stride`` = its row stride).

    dz = p * (-g_sum + g_ent * (mean - z)) with p = exp(z - max) / sum_exp (+ g_q at each label q when
    DENSE_LABELS), chained through 1/T and the softcap tanh. ``DENSE_LABELS == 0`` leaves the label
    columns to the scatter kernel (which overwrites them with their complete fp32 dlogit).
    """
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[32, 32, 16], transposed=True, warps_per_cta=[WARPS_M, WARPS_N]
    )
    row_l: gl.constexpr = gl.SliceLayout(1, mfma)
    col_l: gl.constexpr = gl.SliceLayout(0, mfma)

    num_pid_m = gl.cdiv(M, BLOCK_M)
    pid_m, pid_n = _tile_coords(gl.program_id(0), num_pid_m, num_pid_n, GROUP_M, NUM_XCDS)
    row0 = pid_m * BLOCK_M
    col0 = vocab_offset + pid_n * BLOCK_N

    if NUM_BUFFERS == 6:
        gl.static_assert(TRANS_OUT != 1)
        pp_l: gl.constexpr = gl.amd.AMDMFMALayout(
            version=4, instr_shape=PP_INSTR, transposed=True, warps_per_cta=[WARPS_M, WARPS_N]
        )
        acc_tl, acc_tr, acc_bl, acc_br = _gemm_tile_pp(
            h_ptr, w_ptr, row0, col0, M, N, K, BLOCK_M, BLOCK_N, WARPS_M, WARPS_N
        )
        # Each 128x128 quadrant is a sub-tile of the chunk: store column (2 * pid_n + q) * BLOCK_N / 2.
        for q in gl.static_range(4):
            if q == 0:
                acc_q = acc_tl
            elif q == 1:
                acc_q = acc_tr
            elif q == 2:
                acc_q = acc_bl
            else:
                acc_q = acc_br
            _bwd_dlogits_epilogue_n(
                acc_q,
                row0 + (q // 2) * (BLOCK_M // 2),
                col0 + (q % 2) * (BLOCK_N // 2),
                2 * pid_n + (q % 2),
                labels_ptr,
                bias_ptr,
                max_ptr,
                sum_ptr,
                mean_ptr,
                glp_ptr,
                glp_sum_ptr,
                gent_ptr,
                dl_ptr,
                M,
                N,
                vocab_start,
                dl_stride,
                inv_temperature,
                inv_softcap,
                softcap_x_inv_t,
                TOPK,
                DENSE_LABELS,
                HAS_LOGPROBS_GRAD,
                HAS_ENTROPY_GRAD,
                HAS_BIAS,
                HAS_SOFTCAP,
                BLOCK_M // 2,
                BLOCK_N // 2,
                gl.SliceLayout(1, pp_l),
                gl.SliceLayout(0, pp_l),
                TRANS_OUT == 2,
                BUF_STORE,
            )
    elif TRANS_OUT == 1:
        gl.static_assert(BLOCK_M == BLOCK_N)
        acc = _gemm_tile(w_ptr, h_ptr, col0, row0, N, M, K, BLOCK_N, BLOCK_M, BLOCK_K, WARPS_M, WARPS_N, NUM_BUFFERS)
        _bwd_dlogits_epilogue_t(
            acc,
            row0,
            col0,
            pid_n,
            labels_ptr,
            bias_ptr,
            max_ptr,
            sum_ptr,
            mean_ptr,
            glp_ptr,
            glp_sum_ptr,
            gent_ptr,
            dl_ptr,
            M,
            N,
            vocab_start,
            dl_stride,
            inv_temperature,
            inv_softcap,
            softcap_x_inv_t,
            TOPK,
            DENSE_LABELS,
            HAS_LOGPROBS_GRAD,
            HAS_ENTROPY_GRAD,
            HAS_BIAS,
            HAS_SOFTCAP,
            BLOCK_M,
            BLOCK_N,
            row_l,
            col_l,
        )
    else:
        acc = _gemm_tile(h_ptr, w_ptr, row0, col0, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N, NUM_BUFFERS)
        _bwd_dlogits_epilogue_n(
            acc,
            row0,
            col0,
            pid_n,
            labels_ptr,
            bias_ptr,
            max_ptr,
            sum_ptr,
            mean_ptr,
            glp_ptr,
            glp_sum_ptr,
            gent_ptr,
            dl_ptr,
            M,
            N,
            vocab_start,
            dl_stride,
            inv_temperature,
            inv_softcap,
            softcap_x_inv_t,
            TOPK,
            DENSE_LABELS,
            HAS_LOGPROBS_GRAD,
            HAS_ENTROPY_GRAD,
            HAS_BIAS,
            HAS_SOFTCAP,
            BLOCK_M,
            BLOCK_N,
            row_l,
            col_l,
            TRANS_OUT == 2,
            BUF_STORE,
        )


@gluon.jit
def _bwd_dlogits_epilogue_n(
    acc,
    row0,
    col0,
    pid_n,
    labels_ptr,
    bias_ptr,
    max_ptr,
    sum_ptr,
    mean_ptr,
    glp_ptr,
    glp_sum_ptr,
    gent_ptr,
    dl_ptr,
    M,
    N,
    vocab_start,
    dl_stride,
    inv_temperature,
    inv_softcap,
    softcap_x_inv_t,
    TOPK: gl.constexpr,
    DENSE_LABELS: gl.constexpr,
    HAS_LOGPROBS_GRAD: gl.constexpr,
    HAS_ENTROPY_GRAD: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    HAS_SOFTCAP: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    row_l: gl.constexpr,
    col_l: gl.constexpr,
    TSTORE: gl.constexpr = False,
    BUF_STORE: gl.constexpr = False,
):
    rows = row0 + gl.arange(0, BLOCK_M, layout=row_l)
    row_valid = rows < M
    rows_c = gl.minimum(rows, M - 1)
    cols = gl.arange(0, BLOCK_N, layout=col_l)
    col_valid = col0 + cols < N

    row_max, a, g_ent = _bwd_row_consts(
        rows_c, max_ptr, sum_ptr, mean_ptr, glp_sum_ptr, gent_ptr, HAS_LOGPROBS_GRAD, HAS_ENTROPY_GRAD, BLOCK_M, row_l
    )

    if HAS_BIAS:
        acc = acc + gl.load(bias_ptr + col0 + cols, mask=col_valid, other=0.0)[None, :]
    # Padded vocab columns are zeroed through the per-column scale (finite * 0 == 0).
    col_scale = gl.where(col_valid, inv_temperature, 0.0)
    if HAS_SOFTCAP:
        t = _tanh(acc * inv_softcap)
        z = t * softcap_x_inv_t
    else:
        z = acc * inv_temperature
    d = z - row_max[:, None]
    e = gl.exp2(d * LOG2E)
    if HAS_ENTROPY_GRAD:
        g = e * (a[:, None] - g_ent[:, None] * d)
    else:
        g = e * a[:, None]
    if DENSE_LABELS > 0:
        tile_start = vocab_start + col0
        for q in gl.static_range(DENSE_LABELS):
            lab = (gl.load(labels_ptr + rows_c.to(gl.int64) * TOPK + q) - tile_start).to(gl.int32)
            g_q = gl.load(glp_ptr + rows_c.to(gl.int64) * TOPK + q)
            g = g + gl.where(cols[None, :] == lab[:, None], g_q[:, None], 0.0)
    if HAS_SOFTCAP:
        g = g * (1.0 - t * t) * col_scale[None, :]
    else:
        g = g * col_scale[None, :]

    # Stored straight from the MFMA layout (4 consecutive bf16 per lane). Measured per 7168-wide
    # chunk: this row-predicated store 5.74 ms; unpredicated (padded scratch) 6.34 ms and int32-offset
    # buffer_store 6.39 ms (both let the scheduler overlap the epilogue with the last K slices and
    # spill ~120 registers); convert_layout to a 16-byte blocked store layout 6.20 ms.
    if TSTORE:
        offs = (pid_n * BLOCK_N + cols).to(gl.int64)[None, :] * dl_stride + rows[:, None]
        gl.store(dl_ptr + offs, g.to(dl_ptr.dtype.element_ty), mask=row_valid[:, None])
    elif BUF_STORE:
        # Scalar row-tile base + int32 per-element offsets (no 64-bit per-element addresses).
        base = dl_ptr + row0.to(gl.int64) * dl_stride
        offs32 = (rows - row0)[:, None] * dl_stride + (pid_n * BLOCK_N + cols)[None, :]
        gl.amd.cdna4.buffer_store(g.to(dl_ptr.dtype.element_ty), base, offs32, mask=row_valid[:, None])
    else:
        offs = rows.to(gl.int64)[:, None] * dl_stride + (pid_n * BLOCK_N + cols)[None, :]
        gl.store(dl_ptr + offs, g.to(dl_ptr.dtype.element_ty), mask=row_valid[:, None])


@gluon.jit
def _bwd_dlogits_epilogue_t(
    acc,
    row0,
    col0,
    pid_n,
    labels_ptr,
    bias_ptr,
    max_ptr,
    sum_ptr,
    mean_ptr,
    glp_ptr,
    glp_sum_ptr,
    gent_ptr,
    dl_ptr,
    M,
    N,
    vocab_start,
    dl_stride,
    inv_temperature,
    inv_softcap,
    softcap_x_inv_t,
    TOPK: gl.constexpr,
    DENSE_LABELS: gl.constexpr,
    HAS_LOGPROBS_GRAD: gl.constexpr,
    HAS_ENTROPY_GRAD: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    HAS_SOFTCAP: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    row_l: gl.constexpr,
    col_l: gl.constexpr,
):
    """Transposed twin of ``_bwd_dlogits_epilogue_n``: ``acc`` is [vocab (BLOCK_N), tokens (BLOCK_M)]."""
    rows = row0 + gl.arange(0, BLOCK_M, layout=col_l)
    row_valid = rows < M
    rows_c = gl.minimum(rows, M - 1)
    cols = gl.arange(0, BLOCK_N, layout=row_l)
    col_valid = col0 + cols < N

    row_max, a, g_ent = _bwd_row_consts(
        rows_c, max_ptr, sum_ptr, mean_ptr, glp_sum_ptr, gent_ptr, HAS_LOGPROBS_GRAD, HAS_ENTROPY_GRAD, BLOCK_M, col_l
    )

    if HAS_BIAS:
        acc = acc + gl.load(bias_ptr + col0 + cols, mask=col_valid, other=0.0)[:, None]
    col_scale = gl.where(col_valid, inv_temperature, 0.0)
    if HAS_SOFTCAP:
        t = _tanh(acc * inv_softcap)
        z = t * softcap_x_inv_t
    else:
        z = acc * inv_temperature
    d = z - row_max[None, :]
    e = gl.exp2(d * LOG2E)
    if HAS_ENTROPY_GRAD:
        g = e * (a[None, :] - g_ent[None, :] * d)
    else:
        g = e * a[None, :]
    if DENSE_LABELS > 0:
        tile_start = vocab_start + col0
        for q in gl.static_range(DENSE_LABELS):
            lab = (gl.load(labels_ptr + rows_c.to(gl.int64) * TOPK + q) - tile_start).to(gl.int32)
            g_q = gl.load(glp_ptr + rows_c.to(gl.int64) * TOPK + q)
            g = g + gl.where(cols[:, None] == lab[None, :], g_q[None, :], 0.0)
    if HAS_SOFTCAP:
        g = g * (1.0 - t * t) * col_scale[:, None]
    else:
        g = g * col_scale[:, None]
    offs = (pid_n * BLOCK_N + cols).to(gl.int64)[:, None] * dl_stride + rows[None, :]
    gl.store(dl_ptr + offs, g.to(dl_ptr.dtype.element_ty), mask=row_valid[None, :])


def linear_cross_entropy_bwd_dlogits(
    N: int,
    K: int,
    topk: int,
    HAS_LOGPROBS_GRAD: bool,
    HAS_ENTROPY_GRAD: bool,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
    DENSE_LABELS: bool = True,
    TRANS_OUT: int = 0,
    **overrides,
):
    """Return ``launch(hidden, weight, labels, bias_fp32, max_logits, sum_exp, mean_shift, grad_logprobs,
    grad_logprobs_sum, grad_entropy, inv_t, inv_softcap, softcap, vocab_start, vocab_offset, num_cols, dlogits)``.

    ``TRANS_OUT``: ``dlogits`` is the transposed ``[>= num_cols, M]`` chunk (row ``j`` = vocab ``vocab_offset + j``).

    Computes ``num_cols`` (a multiple of BLOCK_N) dlogits columns starting at local vocab index
    ``vocab_offset`` into ``dlogits`` ([M, >= num_cols], row stride ``dlogits.stride(0)``).
    ``DENSE_LABELS`` folds the one-hot label term into the epilogue (requires topk <= 8).
    """
    opts = {**BWD_COMPILE_OPTIONS, **overrides.pop("compile_options", {})}
    cfg = {**BWD_CONFIG, **overrides}
    assert K % cfg["BLOCK_K"] == 0, f"hidden size {K} must be a multiple of {cfg['BLOCK_K']}"
    dense = topk if (DENSE_LABELS and HAS_LOGPROBS_GRAD) else 0
    assert dense <= BWD_DENSE_LABEL_MAX_TOPK
    num_warps = cfg["WARPS_M"] * cfg["WARPS_N"]

    def launch(
        hidden,
        weight,
        labels,
        bias,
        max_logits,
        sum_exp,
        mean_shift,
        grad_logprobs,
        grad_logprobs_sum,
        grad_entropy,
        inv_temperature,
        inv_softcap,
        softcap,
        vocab_start,
        vocab_offset,
        num_cols,
        dlogits,
    ):
        M = hidden.shape[0]
        assert num_cols % cfg["BLOCK_N"] == 0 and dlogits.stride(1) == 1
        num_pid_n = num_cols // cfg["BLOCK_N"]
        num_pid_m = triton.cdiv(M, cfg["BLOCK_M"])
        grid = (num_pid_m * num_pid_n,)
        return _bwd_dlogits_kernel[grid](
            hidden,
            weight,
            labels,
            bias,
            max_logits,
            sum_exp,
            mean_shift,
            grad_logprobs,
            grad_logprobs_sum,
            grad_entropy,
            dlogits,
            M,
            N,
            int(vocab_start),
            int(vocab_offset),
            dlogits.stride(0),
            num_pid_n,
            float(inv_temperature),
            float(inv_softcap),
            float(softcap) * float(inv_temperature),
            K=K,
            TOPK=topk,
            DENSE_LABELS=dense,
            HAS_LOGPROBS_GRAD=HAS_LOGPROBS_GRAD,
            HAS_ENTROPY_GRAD=HAS_ENTROPY_GRAD,
            HAS_BIAS=HAS_BIAS,
            HAS_SOFTCAP=HAS_SOFTCAP,
            TRANS_OUT=int(TRANS_OUT),
            num_warps=num_warps,
            **opts,
            **cfg,
        )

    return launch


# ----------------------------------------------------------------------------------------------
# Backward dense GEMM on the shared main loop: C[M, N] (+)= A[M, K] @ B[N, K]^T (both K-contiguous)
# ----------------------------------------------------------------------------------------------
@gluon.jit
def _bwd_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    out_ptr,
    M,
    N,
    c_stride,
    out_stride,
    K: gl.constexpr,
    ACCUM: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    GROUP_M: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
):
    """``out = (c if ACCUM else 0) + a @ b.T`` (fp32 accumulate; ``out``'s dtype). ``c``/``out`` may alias."""
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[32, 32, 16], transposed=True, warps_per_cta=[WARPS_M, WARPS_N]
    )
    row_l: gl.constexpr = gl.SliceLayout(1, mfma)
    col_l: gl.constexpr = gl.SliceLayout(0, mfma)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    num_pid_n = gl.cdiv(N, BLOCK_N)
    pid_m, pid_n = _tile_coords(gl.program_id(0), num_pid_m, num_pid_n, GROUP_M, NUM_XCDS)
    row0 = pid_m * BLOCK_M
    col0 = pid_n * BLOCK_N
    acc = _gemm_tile(a_ptr, b_ptr, row0, col0, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N, NUM_BUFFERS)
    rows = row0 + gl.arange(0, BLOCK_M, layout=row_l)
    cols = col0 + gl.arange(0, BLOCK_N, layout=col_l)
    mask = (rows < M)[:, None] & (cols < N)[None, :]
    if ACCUM:
        acc = acc + gl.load(c_ptr + rows.to(gl.int64)[:, None] * c_stride + cols[None, :], mask=mask, other=0.0)
    gl.store(
        out_ptr + rows.to(gl.int64)[:, None] * out_stride + cols[None, :], acc.to(out_ptr.dtype.element_ty), mask=mask
    )


def bwd_gemm(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, c: torch.Tensor | None = None, **overrides):
    """``out[:] = (c or 0) + a @ b.T`` for row-major K-contiguous ``a`` [M, K], ``b`` [N, K] (row stride K)."""
    cfg = {**BWD_GEMM_CONFIG, **overrides}
    M, K = a.shape
    N = b.shape[0]
    assert b.shape[1] == K and a.stride(0) == K and b.stride(0) == K and a.stride(1) == 1 and b.stride(1) == 1
    assert K % (2 * cfg["BLOCK_K"]) == 0 and out.stride(1) == 1 and out.shape == (M, N)
    grid = (triton.cdiv(M, cfg["BLOCK_M"]) * triton.cdiv(N, cfg["BLOCK_N"]),)
    _bwd_gemm_kernel[grid](
        a,
        b,
        c if c is not None else out,
        out,
        M,
        N,
        c.stride(0) if c is not None else 0,
        out.stride(0),
        K=K,
        ACCUM=c is not None,
        num_warps=cfg["WARPS_M"] * cfg["WARPS_N"],
        **cfg,
    )
    return out


BWD_GEMM_CONFIG = dict(BLOCK_M=256, BLOCK_N=256, BLOCK_K=64, WARPS_M=2, WARPS_N=4, GROUP_M=4, NUM_XCDS=8, NUM_BUFFERS=5)


# ----------------------------------------------------------------------------------------------
# Backward dlogits epilogue over precomputed fp32 logits (vendor-GEMM recompute path)
# ----------------------------------------------------------------------------------------------
@gluon.jit
def _bwd_dlogits_epilogue_kernel(
    x_ptr,
    labels_ptr,
    bias_ptr,
    max_ptr,
    sum_ptr,
    mean_ptr,
    glp_ptr,
    glp_sum_ptr,
    gent_ptr,
    dl_ptr,
    M,
    width,
    x_stride,
    dl_stride,
    label_offset,
    bias_offset,
    inv_temperature,
    inv_softcap,
    softcap_x_inv_t,
    TOPK: gl.constexpr,
    DENSE_LABELS: gl.constexpr,
    HAS_LOGPROBS_GRAD: gl.constexpr,
    HAS_ENTROPY_GRAD: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    HAS_SOFTCAP: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    VEC: gl.constexpr,
    TPW_M: gl.constexpr,
    TPW_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """dl[:, :width] = d(loss)/d(raw logits) from the raw fp32 logits x[:, :width] (same math as
    ``_bwd_dlogits_kernel``'s epilogue; ``label_offset`` = global vocab index of column 0)."""
    layout: gl.constexpr = gl.BlockedLayout([1, VEC], [TPW_M, TPW_N], [NUM_WARPS, 1], [1, 0])
    row_l: gl.constexpr = gl.SliceLayout(1, layout)
    col_l: gl.constexpr = gl.SliceLayout(0, layout)
    rows = gl.program_id(1) * BLOCK_M + gl.arange(0, BLOCK_M, layout=row_l)
    cols = gl.program_id(0) * BLOCK_N + gl.arange(0, BLOCK_N, layout=col_l)
    row_valid = rows < M
    col_valid = cols < width
    mask = row_valid[:, None] & col_valid[None, :]
    rows_c = gl.minimum(rows, M - 1)
    rows64 = rows_c.to(gl.int64)

    x = gl.load(x_ptr + rows64[:, None] * x_stride + cols[None, :], mask=mask, other=0.0)

    row_max, a, g_ent = _bwd_row_consts(
        rows_c, max_ptr, sum_ptr, mean_ptr, glp_sum_ptr, gent_ptr, HAS_LOGPROBS_GRAD, HAS_ENTROPY_GRAD, BLOCK_M, row_l
    )

    if HAS_BIAS:
        x = x + gl.load(bias_ptr + bias_offset + cols, mask=col_valid, other=0.0)[None, :]
    if HAS_SOFTCAP:
        t = _tanh(x * inv_softcap)
        z = t * softcap_x_inv_t
    else:
        z = x * inv_temperature
    d = z - row_max[:, None]
    e = gl.exp2(d * LOG2E)
    if HAS_ENTROPY_GRAD:
        g = e * (a[:, None] - g_ent[:, None] * d)
    else:
        g = e * a[:, None]
    if DENSE_LABELS > 0:
        for q in gl.static_range(DENSE_LABELS):
            lab = (gl.load(labels_ptr + rows64 * TOPK + q) - label_offset).to(gl.int32)
            g_q = gl.load(glp_ptr + rows64 * TOPK + q)
            g = g + gl.where(cols[None, :] == lab[:, None], g_q[:, None], 0.0)
    if HAS_SOFTCAP:
        g = g * (1.0 - t * t) * inv_temperature
    else:
        g = g * inv_temperature
    gl.store(dl_ptr + rows64[:, None] * dl_stride + cols[None, :], g.to(dl_ptr.dtype.element_ty), mask=mask)


EPI_CONFIG = dict(BLOCK_M=16, BLOCK_N=512, VEC=8, NUM_WARPS=4)
if os.environ.get("VERL_LCE_GLUON_EPI"):
    EPI_CONFIG = dict(
        zip(
            ("BLOCK_M", "BLOCK_N", "VEC", "NUM_WARPS"),
            map(int, os.environ["VERL_LCE_GLUON_EPI"].split(",")),
            strict=False,
        )
    )


def linear_cross_entropy_bwd_dlogits_epilogue(
    topk: int,
    HAS_LOGPROBS_GRAD: bool,
    HAS_ENTROPY_GRAD: bool,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
    DENSE_LABELS: bool = True,
    **overrides,
):
    """Return ``launch(logits, labels, bias_fp32, max_logits, sum_exp, mean_shift, grad_logprobs, grad_logprobs_sum,
    grad_entropy, inv_t, inv_softcap, softcap, vocab_start, vocab_offset, dlogits)``.

    ``logits`` [M, w] are the raw fp32 ``hidden @ weight[vocab_offset:vocab_offset + w].T``; writes the
    bf16 dlogits for those ``w`` columns into ``dlogits`` [M, >= w] (unit column stride).
    """
    cfg = {**EPI_CONFIG, **overrides}
    dense = topk if (DENSE_LABELS and HAS_LOGPROBS_GRAD) else 0
    assert dense <= BWD_DENSE_LABEL_MAX_TOPK
    block_m, block_n, vec, nw = cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["VEC"], cfg["NUM_WARPS"]
    tpw_n = min(64, block_n // vec)
    tpw_m = 64 // tpw_n

    def launch(
        logits,
        labels,
        bias,
        max_logits,
        sum_exp,
        mean_shift,
        grad_logprobs,
        grad_logprobs_sum,
        grad_entropy,
        inv_temperature,
        inv_softcap,
        softcap,
        vocab_start,
        vocab_offset,
        dlogits,
    ):
        M, width = logits.shape
        assert logits.stride(1) == 1 and dlogits.stride(1) == 1
        grid = (triton.cdiv(width, block_n), triton.cdiv(M, block_m))
        _bwd_dlogits_epilogue_kernel[grid](
            logits,
            labels,
            bias,
            max_logits,
            sum_exp,
            mean_shift,
            grad_logprobs,
            grad_logprobs_sum,
            grad_entropy,
            dlogits,
            M,
            width,
            logits.stride(0),
            dlogits.stride(0),
            int(vocab_start) + int(vocab_offset),
            int(vocab_offset),
            float(inv_temperature),
            float(inv_softcap),
            float(softcap) * float(inv_temperature),
            TOPK=topk,
            DENSE_LABELS=dense,
            HAS_LOGPROBS_GRAD=HAS_LOGPROBS_GRAD,
            HAS_ENTROPY_GRAD=HAS_ENTROPY_GRAD,
            HAS_BIAS=HAS_BIAS,
            HAS_SOFTCAP=HAS_SOFTCAP,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            VEC=vec,
            TPW_M=tpw_m,
            TPW_N=tpw_n,
            NUM_WARPS=nw,
            num_warps=nw,
        )

    return launch


# ----------------------------------------------------------------------------------------------
# Sparse one-hot label term (large topk)
# ----------------------------------------------------------------------------------------------
@gluon.jit
def _bwd_label_scatter_kernel(
    rows_ptr,
    cols_ptr,
    vals_ptr,
    dl_ptr,
    start,
    end,
    vocab_offset,
    dl_stride,
    BLOCK: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    idx = start + gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = idx < end
    row = gl.load(rows_ptr + idx, mask=mask, other=0)
    col = gl.load(cols_ptr + idx, mask=mask, other=0) - vocab_offset
    val = gl.load(vals_ptr + idx, mask=mask, other=0.0)
    ptrs = dl_ptr + row.to(gl.int64) * dl_stride + col
    gl.store(ptrs, val.to(dl_ptr.dtype.element_ty), mask=mask)


def linear_cross_entropy_bwd_label_scatter(block=1024, num_warps=4):
    """Return ``launch(rows, cols, vals, start, end, vocab_offset, dlogits)``: ``dlogits[r, c - off] = v``
    (``v`` = the complete fp32 dlogit of a label column, overwriting the dense epilogue's value).

    The (row, col) entries in ``[start, end)`` must be unique (the host deduplicates per row), so no
    atomics are needed.
    """

    def launch(rows, cols, vals, start, end, vocab_offset, dlogits):
        if end <= start:
            return
        grid = (triton.cdiv(end - start, block),)
        _bwd_label_scatter_kernel[grid](
            rows,
            cols,
            vals,
            dlogits,
            int(start),
            int(end),
            int(vocab_offset),
            dlogits.stride(0),
            BLOCK=block,
            NUM_WARPS=num_warps,
            num_warps=num_warps,
        )

    return launch


@gluon.jit
def _bwd_label_dedup_kernel(
    labels_ptr,
    glp_ptr,
    tgt_ptr,
    max_ptr,
    sum_ptr,
    mean_ptr,
    glp_sum_ptr,
    gent_ptr,
    cols_ptr,
    vals_ptr,
    M,
    vocab_start,
    vocab_size,
    inv_temperature,
    temp_over_softcap,
    TOPK: gl.constexpr,
    BLOCK_R: gl.constexpr,
    BLOCK_Q: gl.constexpr,
    HAS_SOFTCAP: gl.constexpr,
    HAS_ENTROPY_GRAD: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Per-row label dedup without sorting: entry q keeps its local column iff no q' < q has the same
    label; other entries get ``vocab_size``. The value is the COMPLETE dlogit of that column in fp32,
    ``(sum_{q': label_q' == label_q} g_q' + p_t * (-sum_q g_q + g_ent * (mean - z_t))) * dz/draw`` with
    ``p_t = exp(z_t - max) / sum_exp`` from the forward target logit ``z_t``, which the scatter kernel
    stores over the bf16 dense dlogit (adding ``+g`` to an already bf16-rounded ``-p * g`` would lose
    ``1 - p_t`` on confident tokens)."""
    layout: gl.constexpr = gl.BlockedLayout([1, BLOCK_Q // 64], [1, 64], [NUM_WARPS, 1], [1, 0])
    rows = gl.program_id(0) * BLOCK_R + gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, layout))
    q = gl.arange(0, BLOCK_Q, layout=gl.SliceLayout(0, layout))
    rmask = rows < M
    rows64 = gl.minimum(rows, M - 1).to(gl.int64) * TOPK
    mask = rmask[:, None] & (q < TOPK)[None, :]
    offs = rows64[:, None] + q[None, :]
    lab = gl.load(labels_ptr + offs, mask=mask, other=-1) - vocab_start
    valid = mask & (lab >= 0) & (lab < vocab_size)
    acc = gl.zeros([BLOCK_R, BLOCK_Q], gl.float32, layout)
    dup = gl.zeros([BLOCK_R, BLOCK_Q], gl.int32, layout)
    for qp in range(TOPK):
        lq = gl.load(labels_ptr + rows64 + qp) - vocab_start
        gq = gl.load(glp_ptr + rows64 + qp)
        eq = lab == lq[:, None]
        acc = acc + gl.where(eq, gq[:, None], 0.0)
        dup = dup | (eq & (q[None, :] > qp)).to(gl.int32)
    # Dense softmax/entropy term of the target column (same math as the dlogits epilogues).
    rows_c = gl.minimum(rows, M - 1)
    row_max, a, b = _bwd_row_consts(
        rows_c,
        max_ptr,
        sum_ptr,
        mean_ptr,
        glp_sum_ptr,
        gent_ptr,
        True,
        HAS_ENTROPY_GRAD,
        BLOCK_R,
        gl.SliceLayout(1, layout),
    )
    z_t = gl.load(tgt_ptr + offs, mask=mask, other=0.0)
    d = gl.minimum(z_t - row_max[:, None], 0.0)
    e = gl.exp2(d * LOG2E)
    if HAS_ENTROPY_GRAD:
        acc = acc + e * (a[:, None] - b[:, None] * d)
    else:
        acc = acc + e * a[:, None]
    if HAS_SOFTCAP:
        t = z_t * temp_over_softcap
        acc = acc * ((1.0 - t * t) * inv_temperature)
    else:
        acc = acc * inv_temperature
    keep = valid & (dup == 0)
    gl.store(cols_ptr + offs, gl.where(keep, lab, vocab_size).to(gl.int32), mask=mask)
    gl.store(vals_ptr + offs, acc, mask=mask)


def label_dedup_rows(labels, grad_logprobs, target_logits, vocab_start, vocab_size, temperature, softcap, row_stats):
    """Gluon equivalent of the sort-based per-row dedup: returns (int32 cols, fp32 vals), both [M, topk].

    ``row_stats = (max_logits, sum_exp, mean_shift, grad_logprobs_sum, grad_entropy or None)``; ``vals``
    are complete fp32 dlogits of the label columns (see ``_bwd_label_dedup_kernel``).
    """
    max_logits, sum_exp, mean_shift, grad_logprobs_sum, grad_entropy = row_stats
    M, topk = labels.shape
    cols = torch.empty((M, topk), dtype=torch.int32, device=labels.device)
    vals = torch.empty((M, topk), dtype=torch.float32, device=labels.device)
    block_q = max(64, triton.next_power_of_2(topk))
    block_r, nw = 4, 4
    _bwd_label_dedup_kernel[(triton.cdiv(M, block_r),)](
        labels,
        grad_logprobs,
        target_logits,
        max_logits,
        sum_exp,
        mean_shift,
        grad_logprobs_sum,
        grad_entropy if grad_entropy is not None else max_logits,
        cols,
        vals,
        M,
        int(vocab_start),
        int(vocab_size),
        1.0 / temperature,
        (temperature / softcap) if softcap is not None else 0.0,
        TOPK=topk,
        BLOCK_R=block_r,
        BLOCK_Q=block_q,
        HAS_SOFTCAP=softcap is not None,
        HAS_ENTROPY_GRAD=grad_entropy is not None,
        NUM_WARPS=nw,
        num_warps=nw,
    )
    return cols, vals


@gluon.jit
def _bwd_label_scatter_rows_kernel(
    cols_ptr,
    vals_ptr,
    dl_ptr,
    total,
    col_lo,
    col_hi,
    dl_stride,
    TOPK: gl.constexpr,
    BLOCK: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    idx = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout=layout)
    in_range = idx < total
    col = gl.load(cols_ptr + idx, mask=in_range, other=-1)
    mask = in_range & (col >= col_lo) & (col < col_hi)
    val = gl.load(vals_ptr + idx, mask=mask, other=0.0)
    row = idx // TOPK
    ptrs = dl_ptr + row.to(gl.int64) * dl_stride + (col - col_lo)
    gl.store(ptrs, val.to(dl_ptr.dtype.element_ty), mask=mask)


def linear_cross_entropy_bwd_label_scatter_rows(topk: int, block=1024, num_warps=4):
    """Return ``launch(cols, vals, col_lo, col_hi, dlogits)``.

    For every flat entry ``i`` of the row-major [M, topk] ``cols``/``vals`` with ``col_lo <= cols[i] < col_hi``:
    ``dlogits[i // topk, cols[i] - col_lo] = vals[i]`` (complete fp32 label-column dlogits, see
    ``_bwd_label_dedup_kernel``).

    Entries of a row must have unique columns (deduplicated); out-of-range entries are skipped, so the
    same unsorted entry list serves every vocab chunk (no global chunk sort, no host sync).
    """

    def launch(cols, vals, col_lo, col_hi, dlogits):
        total = cols.numel()
        grid = (triton.cdiv(total, block),)
        _bwd_label_scatter_rows_kernel[grid](
            cols,
            vals,
            dlogits,
            total,
            int(col_lo),
            int(col_hi),
            dlogits.stride(0),
            TOPK=topk,
            BLOCK=block,
            NUM_WARPS=num_warps,
            num_warps=num_warps,
        )

    return launch


# ----------------------------------------------------------------------------------------------
# dH transpose-cast
# ----------------------------------------------------------------------------------------------
@gluon.jit
def _transpose_cast_kernel(
    src_ptr, dst_ptr, R, C, BLOCK_R: gl.constexpr, BLOCK_C: gl.constexpr, NUM_WARPS: gl.constexpr
):
    # Coalesced read along C, coalesced write along R; convert_layout transposes through LDS.
    load_l: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [NUM_WARPS, 1], [1, 0])
    store_l: gl.constexpr = gl.BlockedLayout([4, 1], [16, 4], [1, NUM_WARPS], [0, 1])
    r = gl.program_id(0) * BLOCK_R + gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, load_l))
    c = gl.program_id(1) * BLOCK_C + gl.arange(0, BLOCK_C, layout=gl.SliceLayout(0, load_l))
    mask = (r[:, None] < R) & (c[None, :] < C)
    x = gl.load(src_ptr + r.to(gl.int64)[:, None] * C + c[None, :], mask=mask)
    x = gl.convert_layout(x.to(dst_ptr.dtype.element_ty), store_l)
    r2 = gl.program_id(0) * BLOCK_R + gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, store_l))
    c2 = gl.program_id(1) * BLOCK_C + gl.arange(0, BLOCK_C, layout=gl.SliceLayout(0, store_l))
    mask2 = (r2[:, None] < R) & (c2[None, :] < C)
    gl.store(dst_ptr + c2.to(gl.int64)[None, :] * R + r2[:, None], x, mask=mask2)


def transpose_cast(src: torch.Tensor, dst: torch.Tensor):
    """``dst = src.T.to(dst.dtype)`` for a contiguous 2-D ``src`` [R, C] and contiguous ``dst`` [C, R]."""
    R, C = src.shape
    block_r, block_c, num_warps = 64, 64, 4
    grid = (triton.cdiv(R, block_r), triton.cdiv(C, block_c))
    _transpose_cast_kernel[grid](
        src, dst, R, C, BLOCK_R=block_r, BLOCK_C=block_c, NUM_WARPS=num_warps, num_warps=num_warps
    )


# ----------------------------------------------------------------------------------------------
# GEMM main-loop MFMA scheduling (LLVM IR post-pass, applied to this file's GEMM kernels only)
# ----------------------------------------------------------------------------------------------
_SCHED_KERNELS = ("_fwd_mainloop_kernel", "_bwd_dlogits_kernel", "_bwd_gemm_kernel")
_SCHED_DECL = "declare void @llvm.amdgcn.sched.group.barrier(i32 immarg, i32 immarg, i32 immarg)"
_SG_MFMA, _SG_VMEM_READ, _SG_DS_READ, _SG_DS_WRITE = 0x8, 0x20, 0x100, 0x200
_THIS_FILE = os.path.realpath(__file__)


def _mainloop_sched_groups(n_slices: int, vmem_per_slice: int):
    """sched_group_barrier sequence for the 2x-unrolled K loop body (``n_slices`` 64-wide K slices,
    each 4 x 8 MFMAs, 24 ds_reads, 8 ds_writes; the first slice also issues the 8 buffer loads at
    the top and the next 8 interleaved with its last K step)."""
    seq = []
    for sl in range(n_slices):
        if sl == 0:
            seq.append((_SG_VMEM_READ, vmem_per_slice))
        seq.append((_SG_DS_READ, 6))
        for kk in range(4):
            for j in range(8):
                seq.append((_SG_MFMA, 1))
                if kk < 3:
                    if j < 6:
                        seq.append((_SG_DS_READ, 1))
                else:
                    seq.append((_SG_DS_WRITE, 1))
                    if sl == 0:
                        seq.append((_SG_VMEM_READ, 1))
    return seq


XBAR_ASYNC_VARIANT = os.environ.get("VERL_LCE_GLUON_XBAR_ASYNC_VARIANT", "a")


def _xbar_async_sched_groups(n_slices: int):
    """NUM_BUFFERS=5 (async copy, cross-barrier) body: per slice, K steps 0..2 each 8 MFMAs with the
    next step's 6 ds_reads; [barrier]; step 3: the 6 step-0 ds_reads of the next slice and the 8
    direct-to-LDS copies of the slice after next, interleaved with its 8 MFMAs."""
    v = XBAR_ASYNC_VARIANT
    seq = []
    for _ in range(n_slices):
        for kk in range(3):
            for j in range(8):
                seq.append((_SG_MFMA, 1))
                if v in "bcd" and kk == 2:
                    # step-3 fragments early: they must land before the barrier's lgkmcnt(0)
                    if j < 3:
                        seq.append((_SG_DS_READ, 2))
                elif j < 6:
                    seq.append((_SG_DS_READ, 1))
        for j in range(8):
            if v == "a":
                if j < 6:
                    seq.append((_SG_DS_READ, 1))
                seq.append((_SG_VMEM_READ, 1))
                seq.append((_SG_MFMA, 1))
            elif v == "b":
                if j == 0:
                    seq.append((_SG_DS_READ, 6))
                seq.append((_SG_MFMA, 1))
                seq.append((_SG_VMEM_READ, 1))
            elif v == "c":
                if j < 6:
                    seq.append((_SG_DS_READ, 1))
                seq.append((_SG_MFMA, 1))
                seq.append((_SG_VMEM_READ, 1))
            else:  # "d": copies first (longest latency), then the fragment reads
                seq.append((_SG_VMEM_READ, 1))
                if 2 <= j:
                    seq.append((_SG_DS_READ, 1))
                seq.append((_SG_MFMA, 1))
    return seq


def _is_this_file(llir: str) -> bool:
    m = re.search(r'!DIFile\(filename: "([^"]*)", directory: "([^"]*)"\)', llir)
    return m is not None and os.path.realpath(os.path.join(m.group(2), m.group(1))) == _THIS_FILE


def _pingpong_patch(lines, i: int, j: int):
    """NUM_BUFFERS=6 main loop (block ``lines[i]`` .. its terminator ``lines[j]``): 8-wave ping-pong.

    Waves 4..7 pass one extra CTA barrier before the loop and waves 0..3 one after it, so the two 4-wave
    groups run the loop's (MFMA stage | memory stage) sequence one barrier apart. The workgroup fences
    of the stage barriers are dropped (their release would wait vmcnt(0) on every in-flight direct-to-LDS
    copy; the copies are ordered by the explicit async waits, which keep their barrier and lgkmcnt(0)),
    and every barrier is a full scheduling fence so no MFMA crosses a stage boundary.
    Returns the patched line list, or None if the block does not have the expected shape."""
    mh = re.match(r"^(\d+):\s+; preds = (.*)$", lines[i])
    H = mh.group(1)
    preds = [x.strip()[1:] for x in mh.group(2).split(",") if x.strip() != "%" + H]
    mt = re.match(r"\s*br i1 (%\S+), label %(\S+), label %([^,\s]+)(,.*)?$", lines[j])
    if len(preds) != 1 or mt is None or H not in (mt.group(2), mt.group(3)):
        return None
    P = preds[0]
    E = mt.group(3) if mt.group(2) == H else mt.group(2)
    body = []
    for ln in lines[i + 1 : j]:
        if ln.lstrip().startswith('fence syncscope("workgroup")'):
            continue
        if "@llvm.amdgcn.s.barrier()" in ln:
            body += [
                "  call void @llvm.amdgcn.sched.barrier(i32 0)",
                ln,
                "  call void @llvm.amdgcn.sched.barrier(i32 0)",
            ]
        else:
            body.append(ln.replace(f", %{P} ]", ", %pp_pre_join ]") if " phi " in ln else ln)
    term = lines[j].replace(f"label %{E}", "label %pp_exit_chk")
    exit_blk = [
        "pp_exit_chk:",
        "  %pp_t2 = call i32 @llvm.amdgcn.workitem.id.x()",
        "  %pp_c2 = icmp ult i32 %pp_t2, 256",
        "  br i1 %pp_c2, label %pp_exit_bar, label %pp_exit_join",
        "pp_exit_bar:",
        "  call void @llvm.amdgcn.s.barrier()",
        "  br label %pp_exit_join",
        "pp_exit_join:",
        f"  br label %{E}",
    ]
    out = lines[: i + 1] + body + [term] + exit_blk + lines[j + 1 :]
    found_e = found_p = False
    for k in range(len(out)):
        if not found_e and re.match(rf"^{E}:\s+; preds = ", out[k]):
            out[k] = out[k].replace(f"%{H}", "%pp_exit_join")
            q = k + 1
            while " phi " in out[q]:
                out[q] = out[q].replace(f", %{H} ]", ", %pp_exit_join ]")
                q += 1
            found_e = True
        if not found_p and re.match(rf"^{P}:", out[k]):
            q = k + 1
            while not out[q].lstrip().startswith("br "):
                q += 1
            if out[q].strip() != f"br label %{H}" and not out[q].strip().startswith(f"br label %{H},"):
                return None
            out[q : q + 1] = [
                "  %pp_t1 = call i32 @llvm.amdgcn.workitem.id.x()",
                "  %pp_c1 = icmp uge i32 %pp_t1, 256",
                "  br i1 %pp_c1, label %pp_pre_bar, label %pp_pre_join",
                "pp_pre_bar:",
                "  call void @llvm.amdgcn.s.barrier()",
                "  br label %pp_pre_join",
                "pp_pre_join:",
                f"  br label %{H}",
            ]
            found_p = True
    if not (found_e and found_p):
        return None
    return out


def _mainloop_sched_patch(llir: str) -> str:
    """Append the interleave schedule to the (unique, self-looping) K-loop block of the GEMM kernels."""
    if GEMM_MAINLOOP_SCHED != "interleave":
        return llir
    m = re.search(r"define amdgpu_kernel void @(\w+)\(", llir)
    if m is None or m.group(1) not in _SCHED_KERNELS or not _is_this_file(llir):
        return llir
    lines = llir.split("\n")
    for i, ln in enumerate(lines):
        mm = re.match(r"^(\d+):\s+; preds = (.*)$", ln)
        if not mm or ("%" + mm.group(1)) not in [s.strip() for s in mm.group(2).split(",")]:
            continue
        j = i + 1
        while j < len(lines) and not lines[j].lstrip().startswith("br "):
            j += 1
        body = lines[i:j]
        # NUM_BUFFERS=6 (8 waves, 256x256x64, 2x-unrolled): 8 x (16 MFMA 16x16x32 + 2 copies), 16 barriers.
        if (
            sum("@llvm.amdgcn.mfma.f32.16x16x32" in b for b in body) == 128
            and sum("@llvm.amdgcn.s.barrier()" in b for b in body) == 16
            and sum("@llvm.amdgcn.raw.ptr.buffer.load.lds" in b for b in body) == 16
        ):
            out = _pingpong_patch(lines, i, j)
            if out is None:
                return llir
            res = "\n".join(out)
            for decl in (
                "declare void @llvm.amdgcn.sched.barrier(i32 immarg)",
                "declare i32 @llvm.amdgcn.workitem.id.x()",
                "declare void @llvm.amdgcn.s.barrier()",
            ):
                name = decl.split("@")[1].split("(")[0]
                if not re.search(r"declare [^\n]*@" + re.escape(name) + r"\(", res):
                    res += "\n" + decl + "\n"
            return res
        n_mfma = sum("@llvm.amdgcn.mfma.f32.32x32x16" in b for b in body)
        n_dsr = sum(" load " in b and "addrspace(3)" in b for b in body)
        n_dsw = sum(b.lstrip().startswith("store ") and "addrspace(3)" in b for b in body)
        n_vmr = sum("@llvm.amdgcn.raw.ptr.buffer.load" in b for b in body)
        # Only the expected 2x-unrolled 256x256x64 (8 waves, 2x4) main-loop bodies are rescheduled.
        if n_mfma == 64 and n_dsr == 48 and n_dsw == 0 and n_vmr == 16:
            groups = _xbar_async_sched_groups(2)
        elif not (n_mfma == 64 and n_dsr == 48 and n_dsw == 16 and n_vmr == 16):
            return llir
        else:
            groups = _mainloop_sched_groups(2, 8)
        calls = [f"  call void @llvm.amdgcn.sched.group.barrier(i32 {mask}, i32 {n}, i32 0)" for mask, n in groups]
        out = "\n".join(lines[:j] + calls + lines[j:])
        if _SCHED_DECL not in out:
            out += "\n" + _SCHED_DECL + "\n"
        return out
    return llir


_PREV_STAGES_HOOK = knobs.runtime.add_stages_inspection_hook


def _stages_hook(*args):
    if not args:
        key, hsh = ("", "") if _PREV_STAGES_HOOK is None else _PREV_STAGES_HOOK()
        tag = f"lce_gluon_mainloop_sched_v3pp_{GEMM_MAINLOOP_SCHED}_{XBAR_ASYNC_VARIANT}_{_THIS_FILE}"
        return key + tag, hashlib.sha256((hsh + tag).encode()).hexdigest()
    if _PREV_STAGES_HOOK is not None:
        _PREV_STAGES_HOOK(*args)
    stages = args[1]
    if "llir" in stages:
        make_llir = stages["llir"]

        def llir_stage(src, metadata):
            return _mainloop_sched_patch(make_llir(src, metadata))

        stages["llir"] = llir_stage


knobs.runtime.add_stages_inspection_hook = _stages_hook


def transpose_into(src: torch.Tensor, dst: torch.Tensor):
    """``dst.copy_(src.T)`` (same dtype) for 2-D ``src`` [R, C] and ``dst`` [C, R], both with unit column stride."""
    R, C = src.shape
    assert dst.shape == (C, R) and src.stride(1) == 1 and dst.stride(1) == 1
    block_r, block_c, num_warps = 64, 64, 4
    grid = (triton.cdiv(R, block_r), triton.cdiv(C, block_c))
    _transpose_strided_kernel[grid](
        src,
        dst,
        R,
        C,
        src.stride(0),
        dst.stride(0),
        BLOCK_R=block_r,
        BLOCK_C=block_c,
        NUM_WARPS=num_warps,
        num_warps=num_warps,
    )
    return dst


@gluon.jit
def _transpose_strided_kernel(
    src_ptr,
    dst_ptr,
    R,
    C,
    src_stride,
    dst_stride,
    BLOCK_R: gl.constexpr,
    BLOCK_C: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    load_l: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [NUM_WARPS, 1], [1, 0])
    store_l: gl.constexpr = gl.BlockedLayout([8, 1], [8, 8], [1, NUM_WARPS], [0, 1])
    r = gl.program_id(0) * BLOCK_R + gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, load_l))
    c = gl.program_id(1) * BLOCK_C + gl.arange(0, BLOCK_C, layout=gl.SliceLayout(0, load_l))
    mask = (r[:, None] < R) & (c[None, :] < C)
    x = gl.load(src_ptr + r.to(gl.int64)[:, None] * src_stride + c[None, :], mask=mask)
    x = gl.convert_layout(x, store_l)
    r2 = gl.program_id(0) * BLOCK_R + gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, store_l))
    c2 = gl.program_id(1) * BLOCK_C + gl.arange(0, BLOCK_C, layout=gl.SliceLayout(0, store_l))
    mask2 = (r2[:, None] < R) & (c2[None, :] < C)
    gl.store(dst_ptr + c2.to(gl.int64)[None, :] * dst_stride + r2[:, None], x, mask=mask2)
