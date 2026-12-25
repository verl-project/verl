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
import functools

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S


@functools.lru_cache(maxsize=16)
def _device_core_counts(device_idx: int) -> tuple[int, int]:
    props = torch.npu.get_device_properties(device_idx)
    cube_cores = props.cube_core_num
    vector_cores = getattr(props, "vector_core_num", 2 * cube_cores)
    return cube_cores, vector_cores


def _num_cube_cores() -> int:
    return _device_core_counts(torch.npu.current_device())[0]


def _num_vector_cores() -> int:
    return _device_core_counts(torch.npu.current_device())[1]


def _normalize_dtype(dtype):
    if dtype in (torch.bfloat16, "bfloat16"):
        return T.bfloat16
    if dtype in (torch.float16, "float16"):
        return T.float16
    if dtype in (torch.float32, "float32"):
        return T.float32
    return dtype


def _select_block_k(K: int) -> int:
    if K >= 256 and K % 256 == 0:
        return 256
    if K >= 128 and K % 128 == 0:
        return 128
    return 64


def _simd_tanh_scaled(x, neg_two_scale, one, mask):
    """Compute tanh(x * scale) in SimdVF via (1 - exp(min(-2 * scale * x, 20))) / (1 + ...)."""
    e = S.vexp(S.vmins(S.vmuls(x, neg_two_scale, mask), 20.0, mask), mask)
    return S.vdiv(S.vsub(one, e, mask), S.vadd(one, e, mask), mask)


@tilelang.jit(target="ascend")
def linear_cross_entropy_fwd_mainloop(
    N: int,
    K: int,
    topk: int,
    dtype=T.bfloat16,
    BLOCK_M=64,
    BLOCK_N=256,
    BLOCK_K=64,
    VOCAB_PER_CTA=512,
    num_threads=128,
    num_stages=2,
    min_blocks_per_sm=1,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
):
    """Compute rank-local online softmax, weighted-logit statistics, and target logits on Ascend mixed cores.

    Uses 256x256xBLOCK_K Cube tiles with hardware unit-flag L0C->UB handoff, L2-grouped
    split persistence, and barrier-free `SimdVF` vector reductions (`vcmax`, `vexpdif`, `vcadd`).
    Target logits are extracted directly from the same scaled GEMM tile in UB that feeds
    `vcmax`/`vexpdif`, guaranteeing `target_logit <= global_max` and `log p <= 0`.
    """
    del BLOCK_M, BLOCK_K, num_threads, min_blocks_per_sm
    dtype = _normalize_dtype(dtype)
    assert VOCAB_PER_CTA % BLOCK_N == 0
    assert BLOCK_N % 64 == 0

    TILE_M = 256
    TILE_N = BLOCK_N
    TILE_K = _select_block_k(K)
    half_m = TILE_M // 2
    VL = 64
    M = T.dynamic("M")
    num_splits = T.ceildiv(N, VOCAB_PER_CTA)
    num_vocab_tiles = VOCAB_PER_CTA // TILE_N
    k_tiles = T.ceildiv(K, TILE_K)
    num_cores = _num_cube_cores()
    need_col_mask = (N % TILE_N) != 0
    num_c_chunks = TILE_N // VL
    # Use group_size=1 so TileLang's symbolic schedule analysis stays fast and never hits
    # Z3 RLimit cancellations across arbitrary unaligned vocab sizes and softcap variants.
    split_group_size = 1
    bias_size = N if HAS_BIAS else 1
    is_multi_k = topk > 1
    cache_top1_in_ub = (not is_multi_k) and (VOCAB_PER_CTA <= 32767)
    bsearch_steps = topk.bit_length()
    label_shape = [2, M, topk] if is_multi_k else [M, 1]
    label_dtype = T.int32 if is_multi_k else T.int64

    @T.prim_func
    def kernel(
        hidden: T.Tensor([M, K], dtype),
        weight: T.Tensor([N, K], dtype),
        labels: T.Tensor(label_shape, label_dtype),
        bias: T.Tensor([bias_size], T.float32),
        inv_temperature: T.float32,
        inv_softcap: T.float32,
        softcap: T.float32,
        vocab_start: T.int32,
        partial_max: T.Tensor([M, num_splits], T.float32),
        partial_sum: T.Tensor([M, num_splits], T.float32),
        partial_weighted_sum: T.Tensor([M, num_splits], T.float32),
        target_logits: T.Tensor([M, topk], T.float32),
    ):
        with T.MixedKernel(num_cores, sids=2) as (core_id, sid):
            if cache_top1_in_ub:
                labels_1d = T.view(labels, (M * 2,), dtype=T.int32)
            hidden_l1 = T.alloc_l1((TILE_M, TILE_K), dtype)
            weight_l1 = T.alloc_l1((TILE_N, TILE_K), dtype)
            logits_l0c = T.alloc_l0c((TILE_M, TILE_N), T.float32)
            logits_ub = T.alloc_shared((half_m, TILE_N), T.float32)
            if HAS_BIAS:
                bias_ub = T.alloc_shared((TILE_N,), T.float32)
            local_max_ub = T.alloc_shared((half_m,), T.float32)
            local_sum_ub = T.alloc_shared((half_m,), T.float32)
            local_wsum_ub = T.alloc_shared((half_m,), T.float32)
            old_max_ub = T.alloc_shared((half_m,), T.float32)
            tile_sum_ub = T.alloc_shared((half_m,), T.float32)
            tile_wsum_ub = T.alloc_shared((half_m,), T.float32)
            if is_multi_k:
                ptr_ub = T.alloc_shared((half_m,), T.int32)
                next_lbl_ub = T.alloc_shared((half_m,), T.int32)
            elif cache_top1_in_ub:
                label_col_ub = T.alloc_shared((half_m,), T.int16)
                lbl_ub = T.alloc_shared((half_m * 2,), T.int32)
            T.annotate_buffer_versions({hidden_l1: num_stages, weight_l1: num_stages})

            for split, m_tile in T.Persistent(
                [num_splits, T.ceildiv(M, TILE_M)],
                num_cores,
                core_id,
                group_size=split_group_size,
            ):
                m_offset = m_tile * TILE_M
                row_base = m_offset + sid * half_m
                split_vocab_base = split * VOCAB_PER_CTA
                split_global_vocab = vocab_start + split_vocab_base
                split_valid_n = T.min(VOCAB_PER_CTA, N - split_vocab_base)
                with T.SimdVF():
                    mask = S.pset(32)
                    ninf = S.vdup(-T.infinity(T.float32), T.float32, mask)
                    zero = S.vdup(0.0, T.float32, mask)
                    for r in range(0, half_m, VL):
                        S.vsts(local_max_ub[r], ninf, mask)
                        S.vsts(local_sum_ub[r], zero, mask)
                        S.vsts(local_wsum_ub[r], zero, mask)

                if is_multi_k:
                    with T.SimtVF(threads=half_m):
                        for i in T.Parallel(half_m):
                            row = row_base + i
                            lo = T.alloc_var(T.int32, init=topk)
                            nxt_init = T.alloc_var(T.int32, init=N)
                            if row < M:
                                lo = 0
                                hi = T.alloc_var(T.int32, init=topk)
                                for _ in range(bsearch_steps):
                                    if lo < hi:
                                        mid = (lo + hi) >> 1
                                        if labels[0, row, mid] < split_vocab_base:
                                            lo = mid + 1
                                        else:
                                            hi = mid
                                if lo < topk:
                                    nxt_init = labels[0, row, lo]
                            ptr_ub[i] = lo
                            next_lbl_ub[i] = nxt_init
                elif cache_top1_in_ub:
                    if row_base + half_m <= M:
                        eb = row_base * 2
                        T.copy(labels_1d[eb : eb + half_m * 2], lbl_ub)
                        with T.SimtVF(threads=half_m):
                            for i in T.Parallel(half_m):
                                lo = lbl_ub[2 * i]
                                hi = lbl_ub[2 * i + 1]
                                in_split = (
                                    (hi == 0)
                                    and (lo >= split_global_vocab)
                                    and (lo < split_global_vocab + split_valid_n)
                                )
                                label_col_ub[i] = T.cast(lo - split_global_vocab, T.int16) if in_split else T.int16(-1)
                    else:
                        with T.SimtVF(threads=half_m):
                            for i in T.Parallel(half_m):
                                row = row_base + i
                                if row < M:
                                    col64 = labels[row, 0] - T.cast(split_global_vocab, T.int64)
                                    if (col64 >= 0) and (col64 < T.cast(split_valid_n, T.int64)):
                                        label_col_ub[i] = T.cast(T.cast(col64, T.int32), T.int16)
                                    else:
                                        label_col_ub[i] = T.int16(-1)
                                else:
                                    label_col_ub[i] = T.int16(-1)

                for vocab_tile in range(num_vocab_tiles):
                    tile_col_offset = vocab_tile * TILE_N
                    vocab_offset = split_vocab_base + tile_col_offset
                    if vocab_offset < N:
                        for k_tile in T.Pipelined(k_tiles, num_stages=num_stages):
                            T.copy(
                                hidden[m_offset : m_offset + TILE_M, k_tile * TILE_K : (k_tile + 1) * TILE_K],
                                hidden_l1,
                            )
                            T.copy(
                                weight[vocab_offset : vocab_offset + TILE_N, k_tile * TILE_K : (k_tile + 1) * TILE_K],
                                weight_l1,
                                l2_cache_ctrl="NOTALLOC_KEEP",
                            )
                            T.gemm(
                                hidden_l1,
                                weight_l1,
                                logits_l0c,
                                transpose_B=True,
                                clear_accum=(k_tile == 0),
                                unit_flag_ctrl=T.Select(k_tile == k_tiles - 1, 3, 2),
                            )
                        if HAS_BIAS:
                            T.copy(bias[vocab_offset : vocab_offset + TILE_N], bias_ub)
                        T.dual_copy(logits_l0c, logits_ub, unit_flag_ctrl=3)

                        with T.SimdVF():
                            mask = S.pset(32)
                            one_mask = S.pset(32, "PAT_VL1")
                            ninf = S.vdup(-T.infinity(T.float32), T.float32, mask)
                            zero = S.vdup(0.0, T.float32, mask)
                            if HAS_SOFTCAP:
                                one = S.vdup(1.0, T.float32, mask)
                            if need_col_mask:
                                lanes = S.vci(0, T.int32)
                                valid_cs = S.alloc_local((num_c_chunks,), "bool")
                                for ci in T.Unroll(num_c_chunks, explicit=True):
                                    valid_cs[ci] = S.vcmps(S.vadds(lanes, vocab_offset + ci * VL), N, mask, op="lt")
                            for r in range(0, half_m, VL):
                                S.vsts(old_max_ub[r], S.vld(local_max_ub[r]), mask)

                            for r in range(half_m):
                                rmax_vec = S.alloc_var(T.float32)
                                rmax_vec = ninf
                                for ci in T.Unroll(num_c_chunks, explicit=True):
                                    c = ci * VL
                                    raw = S.vld(logits_ub[r, c])
                                    if HAS_BIAS:
                                        raw = S.vadd(raw, S.vld(bias_ub[c]), mask)
                                    if HAS_SOFTCAP:
                                        tanh_val = _simd_tanh_scaled(raw, -2.0 * inv_softcap, one, mask)
                                        s_raw = S.vmuls(tanh_val, softcap * inv_temperature, mask)
                                    else:
                                        s_raw = S.vmuls(raw, inv_temperature, mask)
                                    s_val = S.vsel(s_raw, ninf, valid_cs[ci]) if need_col_mask else s_raw
                                    S.vsts(logits_ub[r, c], s_val, mask)
                                    rmax_vec = S.vmax(rmax_vec, s_val, mask)
                                S.vsts(local_max_ub[r], S.vcmax(rmax_vec, mask), one_mask, "ONEPT_B32")
                            S.mem_bar("VST_VLD")

                            for r in range(0, half_m, VL):
                                S.vsts(
                                    local_max_ub[r],
                                    S.vmax(S.vld(old_max_ub[r]), S.vld(local_max_ub[r]), mask),
                                    mask,
                                )
                            S.mem_bar("VST_VLD")

                            for r in range(half_m):
                                m_brc = S.vld(local_max_ub[r], "BRC_B32")
                                sum_vec = S.alloc_var(T.float32)
                                wsum_vec = S.alloc_var(T.float32)
                                sum_vec = zero
                                wsum_vec = zero
                                for ci in T.Unroll(num_c_chunks, explicit=True):
                                    c = ci * VL
                                    l_val = S.vld(logits_ub[r, c])
                                    e_val = S.vexpdif(l_val, m_brc, mask)
                                    c_val = S.vsel(l_val, zero, valid_cs[ci]) if need_col_mask else l_val
                                    sum_vec = S.vadd(sum_vec, e_val, mask)
                                    S.vmula(wsum_vec, c_val, e_val, mask)
                                S.vsts(tile_sum_ub[r], S.vcadd(sum_vec, mask), one_mask, "ONEPT_B32")
                                S.vsts(tile_wsum_ub[r], S.vcadd(wsum_vec, mask), one_mask, "ONEPT_B32")
                            S.mem_bar("VST_VLD")

                            for r in range(0, half_m, VL):
                                rescale = S.vexpdif(S.vld(old_max_ub[r]), S.vld(local_max_ub[r]), mask)
                                S.vsts(
                                    local_sum_ub[r],
                                    S.vadd(S.vmul(S.vld(local_sum_ub[r]), rescale, mask), S.vld(tile_sum_ub[r]), mask),
                                    mask,
                                )
                                S.vsts(
                                    local_wsum_ub[r],
                                    S.vadd(
                                        S.vmul(S.vld(local_wsum_ub[r]), rescale, mask),
                                        S.vld(tile_wsum_ub[r]),
                                        mask,
                                    ),
                                    mask,
                                )

                        tile_valid_n = T.min(TILE_N, N - vocab_offset)
                        if is_multi_k:
                            tile_end = vocab_offset + tile_valid_n
                            with T.SimtVF(threads=half_m):
                                for i in T.Parallel(half_m):
                                    row = row_base + i
                                    nxt = T.alloc_var(T.int32, init=next_lbl_ub[i])
                                    p = T.alloc_var(T.int32, init=ptr_ub[i])
                                    while (p < topk) and (nxt < tile_end):
                                        col = nxt - vocab_offset
                                        k = labels[1, row, p]
                                        target_logits[row, k] = logits_ub[i, col]
                                        p = p + 1
                                        nxt = labels[0, row, p] if p < topk else N
                                    ptr_ub[i] = p
                                    next_lbl_ub[i] = nxt
                        elif cache_top1_in_ub:
                            with T.SimtVF(threads=half_m):
                                for i in T.Parallel(half_m):
                                    row = row_base + i
                                    if row < M:
                                        col = T.cast(label_col_ub[i], T.int32) - tile_col_offset
                                        if (col >= 0) and (col < tile_valid_n):
                                            target_logits[row, 0] = logits_ub[i, col]
                        else:
                            tile_global_vocab = vocab_start + vocab_offset
                            with T.SimtVF(threads=half_m):
                                for i in T.Parallel(half_m):
                                    row = row_base + i
                                    if row < M:
                                        col64 = labels[row, 0] - T.cast(tile_global_vocab, T.int64)
                                        if (col64 >= 0) and (col64 < T.cast(tile_valid_n, T.int64)):
                                            target_logits[row, 0] = logits_ub[i, T.cast(col64, T.int32)]

                with T.SimtVF(threads=128):
                    for i in T.Parallel(half_m):
                        row = row_base + i
                        if row < M:
                            partial_max[row, split] = local_max_ub[i]
                            partial_sum[row, split] = local_sum_ub[i]
                            partial_weighted_sum[row, split] = local_wsum_ub[i]

    return kernel


@tilelang.jit(target="ascend")
def linear_cross_entropy_fwd_local_reduce(
    num_splits: int,
    BLOCK_M=8,
    BLOCK_S=32,
    num_threads=128,
):
    """Merge rank-local vocabulary-split statistics without cross-thread barriers."""
    del BLOCK_M, BLOCK_S, num_threads
    M = T.dynamic("M")
    num_cores = _num_vector_cores()
    ROWS = 64
    use_fast_dma = num_splits <= 192
    ELEMS = ROWS * max(1, min(num_splits, 192))

    @T.prim_func
    def kernel(
        partial_max: T.Tensor([M, num_splits], T.float32),
        partial_sum: T.Tensor([M, num_splits], T.float32),
        partial_weighted_sum: T.Tensor([M, num_splits], T.float32),
        local_max: T.Tensor([M], T.float32),
        local_sum: T.Tensor([M], T.float32),
        local_weighted_sum: T.Tensor([M], T.float32),
    ):
        with T.Kernel(num_cores) as core_id:
            pm_1d = T.view(partial_max, (M * num_splits,), dtype=T.float32)
            ps_1d = T.view(partial_sum, (M * num_splits,), dtype=T.float32)
            pws_1d = T.view(partial_weighted_sum, (M * num_splits,), dtype=T.float32)
            pm_ub = T.alloc_shared((ELEMS,), T.float32)
            ps_ub = T.alloc_shared((ELEMS,), T.float32)
            pws_ub = T.alloc_shared((ELEMS,), T.float32)
            out_max_ub = T.alloc_shared((ROWS,), T.float32)
            out_sum_ub = T.alloc_shared((ROWS,), T.float32)
            out_wsum_ub = T.alloc_shared((ROWS,), T.float32)

            for m_tile in T.Persistent([T.ceildiv(M, ROWS)], num_cores, core_id, group_size=1):
                row_base = m_tile * ROWS
                if use_fast_dma and (row_base + ROWS <= M):
                    eb = row_base * num_splits
                    T.copy(pm_1d[eb : eb + ROWS * num_splits], pm_ub)
                    T.copy(ps_1d[eb : eb + ROWS * num_splits], ps_ub)
                    T.copy(pws_1d[eb : eb + ROWS * num_splits], pws_ub)
                    with T.SimtVF(threads=ROWS):
                        for i in T.Parallel(ROWS):
                            base = i * num_splits
                            rmax = T.alloc_var(T.float32, init=-T.infinity(T.float32))
                            for s in range(num_splits):
                                v = pm_ub[base + s]
                                rmax = T.max(rmax, v)
                            rsum = T.alloc_var(T.float32, init=0.0)
                            rwsum = T.alloc_var(T.float32, init=0.0)
                            for s in range(num_splits):
                                coeff = T.exp(pm_ub[base + s] - rmax)
                                rsum = rsum + coeff * ps_ub[base + s]
                                rwsum = rwsum + coeff * pws_ub[base + s]
                            out_max_ub[i] = rmax
                            out_sum_ub[i] = rsum
                            out_wsum_ub[i] = rwsum
                    T.copy(out_max_ub, local_max[row_base : row_base + ROWS])
                    T.copy(out_sum_ub, local_sum[row_base : row_base + ROWS])
                    T.copy(out_wsum_ub, local_weighted_sum[row_base : row_base + ROWS])
                else:
                    with T.SimtVF(threads=ROWS):
                        for i in T.Parallel(ROWS):
                            row = row_base + i
                            if row < M:
                                rmax = T.alloc_var(T.float32, init=-T.infinity(T.float32))
                                for s in range(num_splits):
                                    rmax = T.max(rmax, partial_max[row, s])
                                rsum = T.alloc_var(T.float32, init=0.0)
                                rwsum = T.alloc_var(T.float32, init=0.0)
                                for s in range(num_splits):
                                    coeff = T.exp(partial_max[row, s] - rmax)
                                    rsum = rsum + coeff * partial_sum[row, s]
                                    rwsum = rwsum + coeff * partial_weighted_sum[row, s]
                                local_max[row] = rmax
                                local_sum[row] = rsum
                                local_weighted_sum[row] = rwsum

    return kernel


@tilelang.jit(target="ascend")
def linear_cross_entropy_fwd_finalize_local(
    num_splits: int,
    topk: int,
    BLOCK_M=8,
    BLOCK_S=32,
    num_threads=128,
):
    """Merge local statistics and produce single-device outputs."""
    del BLOCK_M, BLOCK_S, num_threads
    M = T.dynamic("M")
    num_cores = _num_vector_cores()
    ROWS = 64 if topk <= 192 else (32 if topk <= 384 else (16 if topk <= 768 else 8))
    max_fast_topk = 1536
    use_fast_dma = (num_splits <= 192) and (topk <= max_fast_topk)
    SPLIT_ELEMS = ROWS * max(1, min(num_splits, 192))
    TOPK_ELEMS = ROWS * max(1, min(topk, max_fast_topk))

    @T.prim_func
    def kernel(
        partial_max: T.Tensor([M, num_splits], T.float32),
        partial_sum: T.Tensor([M, num_splits], T.float32),
        partial_weighted_sum: T.Tensor([M, num_splits], T.float32),
        target_logits: T.Tensor([M, topk], T.float32),
        logprobs: T.Tensor([M, topk], T.float32),
        entropy: T.Tensor([M], T.float32),
        max_logits: T.Tensor([M], T.float32),
        sum_exp: T.Tensor([M], T.float32),
        mean_logits: T.Tensor([M], T.float32),
    ):
        with T.Kernel(num_cores) as core_id:
            pm_1d = T.view(partial_max, (M * num_splits,), dtype=T.float32)
            ps_1d = T.view(partial_sum, (M * num_splits,), dtype=T.float32)
            pws_1d = T.view(partial_weighted_sum, (M * num_splits,), dtype=T.float32)
            tlog_1d = T.view(target_logits, (M * topk,), dtype=T.float32)
            lp_1d = T.view(logprobs, (M * topk,), dtype=T.float32)

            pm_ub = T.alloc_shared((SPLIT_ELEMS,), T.float32)
            ps_ub = T.alloc_shared((SPLIT_ELEMS,), T.float32)
            pws_ub = T.alloc_shared((SPLIT_ELEMS,), T.float32)
            tlog_ub = T.alloc_shared((TOPK_ELEMS,), T.float32)
            lp_ub = T.alloc_shared((TOPK_ELEMS,), T.float32)
            ent_ub = T.alloc_shared((ROWS,), T.float32)
            max_ub = T.alloc_shared((ROWS,), T.float32)
            sum_ub = T.alloc_shared((ROWS,), T.float32)
            mean_ub = T.alloc_shared((ROWS,), T.float32)

            for m_tile in T.Persistent([T.ceildiv(M, ROWS)], num_cores, core_id, group_size=1):
                row_base = m_tile * ROWS
                if use_fast_dma and (row_base + ROWS <= M):
                    sb = row_base * num_splits
                    kb = row_base * topk
                    T.copy(pm_1d[sb : sb + ROWS * num_splits], pm_ub)
                    T.copy(ps_1d[sb : sb + ROWS * num_splits], ps_ub)
                    T.copy(pws_1d[sb : sb + ROWS * num_splits], pws_ub)
                    T.copy(tlog_1d[kb : kb + ROWS * topk], tlog_ub)
                    with T.SimtVF(threads=ROWS):
                        for i in T.Parallel(ROWS):
                            s_off = i * num_splits
                            rmax = T.alloc_var(T.float32, init=-T.infinity(T.float32))
                            for s in range(num_splits):
                                rmax = T.max(rmax, pm_ub[s_off + s])
                            rsum = T.alloc_var(T.float32, init=0.0)
                            rwsum = T.alloc_var(T.float32, init=0.0)
                            for s in range(num_splits):
                                coeff = T.exp(pm_ub[s_off + s] - rmax)
                                rsum = rsum + coeff * ps_ub[s_off + s]
                                rwsum = rwsum + coeff * pws_ub[s_off + s]
                            log_rsum = T.log(rsum)
                            row_mean = rwsum / rsum
                            max_ub[i] = rmax
                            sum_ub[i] = rsum
                            mean_ub[i] = row_mean
                            ent_ub[i] = log_rsum + (rmax - row_mean)
                            k_off = i * topk
                            for k in range(topk):
                                lp_ub[k_off + k] = (tlog_ub[k_off + k] - rmax) - log_rsum
                    T.copy(lp_ub, lp_1d[kb : kb + ROWS * topk])
                    T.copy(ent_ub, entropy[row_base : row_base + ROWS])
                    T.copy(max_ub, max_logits[row_base : row_base + ROWS])
                    T.copy(sum_ub, sum_exp[row_base : row_base + ROWS])
                    T.copy(mean_ub, mean_logits[row_base : row_base + ROWS])
                else:
                    with T.SimtVF(threads=ROWS):
                        for i in T.Parallel(ROWS):
                            row = row_base + i
                            if row < M:
                                rmax = T.alloc_var(T.float32, init=-T.infinity(T.float32))
                                for s in range(num_splits):
                                    rmax = T.max(rmax, partial_max[row, s])
                                rsum = T.alloc_var(T.float32, init=0.0)
                                rwsum = T.alloc_var(T.float32, init=0.0)
                                for s in range(num_splits):
                                    coeff = T.exp(partial_max[row, s] - rmax)
                                    rsum = rsum + coeff * partial_sum[row, s]
                                    rwsum = rwsum + coeff * partial_weighted_sum[row, s]
                                log_rsum = T.log(rsum)
                                row_mean = rwsum / rsum
                                max_logits[row] = rmax
                                sum_exp[row] = rsum
                                mean_logits[row] = row_mean
                                entropy[row] = log_rsum + (rmax - row_mean)
                                for k in range(topk):
                                    logprobs[row, k] = (target_logits[row, k] - rmax) - log_rsum

    return kernel


@tilelang.jit(target="ascend")
def linear_cross_entropy_fwd_prepare_reduce(
    topk: int,
    BLOCK_M=64,
    num_threads=128,
):
    """Rescale local statistics to the TP-global maximum and pack them."""
    del BLOCK_M, num_threads
    M = T.dynamic("M")
    num_cores = _num_vector_cores()
    ROWS = 64 if topk <= 192 else (32 if topk <= 384 else (16 if topk <= 768 else 8))
    out_cols = topk + 2
    max_fast_topk = 1536
    use_fast_dma = topk <= max_fast_topk
    IN_ELEMS = ROWS * max(1, min(topk, max_fast_topk))
    OUT_ELEMS = ROWS * max(3, min(out_cols, max_fast_topk + 2))

    @T.prim_func
    def kernel(
        local_max: T.Tensor([M], T.float32),
        global_max: T.Tensor([M], T.float32),
        local_sum: T.Tensor([M], T.float32),
        local_weighted_sum: T.Tensor([M], T.float32),
        target_logits: T.Tensor([M, topk], T.float32),
        reduced: T.Tensor([M, out_cols], T.float32),
    ):
        with T.Kernel(num_cores) as core_id:
            tlog_1d = T.view(target_logits, (M * topk,), dtype=T.float32)
            red_1d = T.view(reduced, (M * out_cols,), dtype=T.float32)
            lmax_ub = T.alloc_shared((ROWS,), T.float32)
            gmax_ub = T.alloc_shared((ROWS,), T.float32)
            lsum_ub = T.alloc_shared((ROWS,), T.float32)
            lwsum_ub = T.alloc_shared((ROWS,), T.float32)
            tlog_ub = T.alloc_shared((IN_ELEMS,), T.float32)
            red_ub = T.alloc_shared((OUT_ELEMS,), T.float32)

            for m_tile in T.Persistent([T.ceildiv(M, ROWS)], num_cores, core_id, group_size=1):
                row_base = m_tile * ROWS
                if use_fast_dma and (row_base + ROWS <= M):
                    T.copy(local_max[row_base : row_base + ROWS], lmax_ub)
                    T.copy(global_max[row_base : row_base + ROWS], gmax_ub)
                    T.copy(local_sum[row_base : row_base + ROWS], lsum_ub)
                    T.copy(local_weighted_sum[row_base : row_base + ROWS], lwsum_ub)
                    T.copy(tlog_1d[row_base * topk : (row_base + ROWS) * topk], tlog_ub)
                    with T.SimtVF(threads=ROWS):
                        for i in T.Parallel(ROWS):
                            scale = T.exp(lmax_ub[i] - gmax_ub[i])
                            out_off = i * out_cols
                            in_off = i * topk
                            red_ub[out_off] = lsum_ub[i] * scale
                            red_ub[out_off + 1] = lwsum_ub[i] * scale
                            for k in range(topk):
                                red_ub[out_off + 2 + k] = tlog_ub[in_off + k]
                    T.copy(red_ub, red_1d[row_base * out_cols : (row_base + ROWS) * out_cols])
                else:
                    with T.SimtVF(threads=ROWS):
                        for i in T.Parallel(ROWS):
                            row = row_base + i
                            if row < M:
                                scale = T.exp(local_max[row] - global_max[row])
                                reduced[row, 0] = local_sum[row] * scale
                                reduced[row, 1] = local_weighted_sum[row] * scale
                                for k in range(topk):
                                    reduced[row, k + 2] = target_logits[row, k]

    return kernel


@tilelang.jit(target="ascend")
def linear_cross_entropy_fwd_finalize(
    topk: int,
    BLOCK_M=64,
    num_threads=128,
):
    """Produce TP-global logprobs and entropy."""
    del BLOCK_M, num_threads
    M = T.dynamic("M")
    num_cores = _num_vector_cores()
    ROWS = 64 if topk <= 192 else (32 if topk <= 384 else (16 if topk <= 768 else 8))
    in_cols = topk + 2
    max_fast_topk = 1536
    use_fast_dma = topk <= max_fast_topk
    IN_ELEMS = ROWS * max(3, min(in_cols, max_fast_topk + 2))
    OUT_ELEMS = ROWS * max(1, min(topk, max_fast_topk))

    @T.prim_func
    def kernel(
        global_max: T.Tensor([M], T.float32),
        reduced: T.Tensor([M, in_cols], T.float32),
        logprobs: T.Tensor([M, topk], T.float32),
        entropy: T.Tensor([M], T.float32),
        sum_exp: T.Tensor([M], T.float32),
        mean_logits: T.Tensor([M], T.float32),
    ):
        with T.Kernel(num_cores) as core_id:
            red_1d = T.view(reduced, (M * in_cols,), dtype=T.float32)
            lp_1d = T.view(logprobs, (M * topk,), dtype=T.float32)
            gmax_ub = T.alloc_shared((ROWS,), T.float32)
            red_ub = T.alloc_shared((IN_ELEMS,), T.float32)
            lp_ub = T.alloc_shared((OUT_ELEMS,), T.float32)
            ent_ub = T.alloc_shared((ROWS,), T.float32)
            sum_ub = T.alloc_shared((ROWS,), T.float32)
            mean_ub = T.alloc_shared((ROWS,), T.float32)

            for m_tile in T.Persistent([T.ceildiv(M, ROWS)], num_cores, core_id, group_size=1):
                row_base = m_tile * ROWS
                if use_fast_dma and (row_base + ROWS <= M):
                    T.copy(global_max[row_base : row_base + ROWS], gmax_ub)
                    T.copy(red_1d[row_base * in_cols : (row_base + ROWS) * in_cols], red_ub)
                    with T.SimtVF(threads=ROWS):
                        for i in T.Parallel(ROWS):
                            in_off = i * in_cols
                            out_off = i * topk
                            rsum = red_ub[in_off]
                            rwsum = red_ub[in_off + 1]
                            gmax = gmax_ub[i]
                            log_rsum = T.log(rsum)
                            row_mean = rwsum / rsum
                            sum_ub[i] = rsum
                            mean_ub[i] = row_mean
                            ent_ub[i] = log_rsum + (gmax - row_mean)
                            for k in range(topk):
                                lp_ub[out_off + k] = (red_ub[in_off + 2 + k] - gmax) - log_rsum
                    T.copy(lp_ub, lp_1d[row_base * topk : (row_base + ROWS) * topk])
                    T.copy(ent_ub, entropy[row_base : row_base + ROWS])
                    T.copy(sum_ub, sum_exp[row_base : row_base + ROWS])
                    T.copy(mean_ub, mean_logits[row_base : row_base + ROWS])
                else:
                    with T.SimtVF(threads=ROWS):
                        for i in T.Parallel(ROWS):
                            row = row_base + i
                            if row < M:
                                rsum = reduced[row, 0]
                                rwsum = reduced[row, 1]
                                gmax = global_max[row]
                                log_rsum = T.log(rsum)
                                row_mean = rwsum / rsum
                                sum_exp[row] = rsum
                                mean_logits[row] = row_mean
                                entropy[row] = log_rsum + (gmax - row_mean)
                                for k in range(topk):
                                    logprobs[row, k] = (reduced[row, k + 2] - gmax) - log_rsum

    return kernel


@tilelang.jit(target="ascend")
def _bwd_dlogits_dense(
    N: int,
    K: int,
    topk: int,
    NUM_V_TILES: int,
    HAS_LOGPROBS_GRAD: bool,
    HAS_ENTROPY_GRAD: bool,
    dtype=T.bfloat16,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
):
    """Recompute dense logits chunk and write softmax + entropy + target gradient contribution.

    Adds sparse target-label gradients to `logits_ub` in FP32 before casting to BF16/FP16 so
    high-confidence `(1 - p_t)` gradients do not suffer BF16/FP16 rounding cancellation.
    Uses a dynamic `SPLIT_V` width so tail chunks write directly into a contiguous flat
    workspace view without an extra `.contiguous()` copy.
    """
    dtype = _normalize_dtype(dtype)
    is_fp32 = dtype == T.float32
    TILE_M = 256
    # Reserve half of UB for `sech2_ub` when fusing softcap + target-label gradients in FP32.
    TILE_N = 128 if (HAS_SOFTCAP and HAS_LOGPROBS_GRAD) else 256
    TILE_K = _select_block_k(K)
    half_m = TILE_M // 2
    VL = 64
    M = T.dynamic("M")
    SPLIT_V = T.dynamic("SPLIT_V")
    num_cores = _num_cube_cores()
    k_tiles = T.ceildiv(K, TILE_K)
    need_col_mask = (N % TILE_N) != 0
    num_c_chunks = TILE_N // VL
    bias_size = N if HAS_BIAS else 1
    is_top1 = HAS_LOGPROBS_GRAD and (topk == 1)
    is_multi_k = HAS_LOGPROBS_GRAD and (topk > 1)
    lbl_cols = topk if is_multi_k else 1
    bsearch_steps = topk.bit_length()
    defer_sech2 = HAS_SOFTCAP and HAS_LOGPROBS_GRAD

    @T.prim_func
    def kernel(
        hidden: T.Tensor([M, K], dtype),
        weight: T.Tensor([N, K], dtype),
        bias: T.Tensor([bias_size], T.float32),
        max_logits: T.Tensor([M], T.float32),
        sum_exp: T.Tensor([M], T.float32),
        mean_logits: T.Tensor([M], T.float32),
        grad_lp_sum: T.Tensor([M], T.float32),
        grad_entropy: T.Tensor([M], T.float32),
        labels_i64: T.Tensor([M, 1], T.int64),
        local_labels: T.Tensor([M, lbl_cols], T.int32),
        scaled_glp: T.Tensor([M, lbl_cols], T.float32),
        inv_temperature: T.float32,
        inv_softcap: T.float32,
        softcap: T.float32,
        vocab_start: T.int32,
        vocab_offset: T.int32,
        dlogits: T.Tensor([M, SPLIT_V], dtype),
    ):
        with T.MixedKernel(num_cores, sids=2) as (core_id, sid):
            hidden_l1 = T.alloc_l1((TILE_M, TILE_K), dtype)
            weight_l1 = T.alloc_l1((TILE_N, TILE_K), dtype)
            logits_l0c = T.alloc_l0c((TILE_M, TILE_N), T.float32)
            logits_ub = T.alloc_shared((half_m, TILE_N), T.float32)
            if defer_sech2:
                sech2_ub = T.alloc_shared((half_m, TILE_N), T.float32)
            dlogits_ub = T.view(logits_ub, (half_m if is_fp32 else half_m * 2, TILE_N), dtype=dtype)
            if HAS_BIAS:
                bias_ub = T.alloc_shared((TILE_N,), T.float32)
            max_ub = T.alloc_shared((half_m,), T.float32)
            sum_ub = T.alloc_shared((half_m,), T.float32)
            mean_ub = T.alloc_shared((half_m,), T.float32)
            glp_ub = T.alloc_shared((half_m,), T.float32)
            gent_ub = T.alloc_shared((half_m,), T.float32)
            T.annotate_buffer_versions({hidden_l1: 2, weight_l1: 2})

            for vocab_tile, m_tile in T.Persistent(
                [NUM_V_TILES, T.ceildiv(M, TILE_M)],
                num_cores,
                core_id,
                group_size=1,
            ):
                m_offset = m_tile * TILE_M
                row_base = m_offset + sid * half_m
                local_vocab_offset = vocab_offset + vocab_tile * TILE_N

                for k_tile in T.Pipelined(k_tiles, num_stages=2):
                    T.copy(
                        hidden[m_offset : m_offset + TILE_M, k_tile * TILE_K : (k_tile + 1) * TILE_K],
                        hidden_l1,
                    )
                    T.copy(
                        weight[
                            local_vocab_offset : local_vocab_offset + TILE_N, k_tile * TILE_K : (k_tile + 1) * TILE_K
                        ],
                        weight_l1,
                        l2_cache_ctrl="NOTALLOC_KEEP",
                    )
                    T.gemm(
                        hidden_l1,
                        weight_l1,
                        logits_l0c,
                        transpose_B=True,
                        clear_accum=(k_tile == 0),
                        unit_flag_ctrl=T.Select(k_tile == k_tiles - 1, 3, 2),
                    )

                if HAS_BIAS:
                    T.copy(bias[local_vocab_offset : local_vocab_offset + TILE_N], bias_ub)

                if row_base + half_m <= M:
                    T.copy(max_logits[row_base : row_base + half_m], max_ub)
                    T.copy(sum_exp[row_base : row_base + half_m], sum_ub)
                    if HAS_LOGPROBS_GRAD:
                        T.copy(grad_lp_sum[row_base : row_base + half_m], glp_ub)
                    if HAS_ENTROPY_GRAD:
                        T.copy(mean_logits[row_base : row_base + half_m], mean_ub)
                        T.copy(grad_entropy[row_base : row_base + half_m], gent_ub)
                else:
                    with T.SimtVF(threads=half_m):
                        for i in T.Parallel(half_m):
                            row = row_base + i
                            max_ub[i] = max_logits[row] if row < M else 0.0
                            sum_ub[i] = sum_exp[row] if row < M else 1.0
                            if HAS_LOGPROBS_GRAD:
                                glp_ub[i] = grad_lp_sum[row] if row < M else 0.0
                            if HAS_ENTROPY_GRAD:
                                mean_ub[i] = mean_logits[row] if row < M else 0.0
                                gent_ub[i] = grad_entropy[row] if row < M else 0.0

                T.dual_copy(logits_l0c, logits_ub, unit_flag_ctrl=3)

                with T.SimdVF():
                    mask = S.pset(32)
                    zero = S.vdup(0.0, T.float32, mask)
                    one = S.vdup(1.0, T.float32, mask)
                    for r in range(0, half_m, VL):
                        S.vsts(sum_ub[r], S.vdiv(one, S.vld(sum_ub[r]), mask), mask)
                    S.mem_bar("VST_VLD")
                    if need_col_mask:
                        lanes = S.vci(0, T.int32)
                        valid_cs = S.alloc_local((num_c_chunks,), "bool")
                        for ci in T.Unroll(num_c_chunks, explicit=True):
                            valid_cs[ci] = S.vcmps(S.vadds(lanes, local_vocab_offset + ci * VL), N, mask, op="lt")
                    for r in range(half_m):
                        max_brc = S.vld(max_ub[r], "BRC_B32")
                        inv_sum_brc = S.vld(sum_ub[r], "BRC_B32")
                        if HAS_LOGPROBS_GRAD:
                            neg_glp = S.vmuls(S.vld(glp_ub[r], "BRC_B32"), -inv_temperature, mask)
                        if HAS_ENTROPY_GRAD:
                            mean_brc = S.vld(mean_ub[r], "BRC_B32")
                            neg_gent = S.vmuls(S.vld(gent_ub[r], "BRC_B32"), -inv_temperature, mask)
                        for ci in T.Unroll(num_c_chunks, explicit=True):
                            c = ci * VL
                            raw = S.vld(logits_ub[r, c])
                            if HAS_BIAS:
                                raw = S.vadd(raw, S.vld(bias_ub[c]), mask)
                            if HAS_SOFTCAP:
                                tanh_val = _simd_tanh_scaled(raw, -2.0 * inv_softcap, one, mask)
                                logit = S.vmuls(tanh_val, softcap * inv_temperature, mask)
                            else:
                                logit = S.vmuls(raw, inv_temperature, mask)
                            prob = S.vmul(S.vexpdif(logit, max_brc, mask), inv_sum_brc, mask)
                            if HAS_LOGPROBS_GRAD and HAS_ENTROPY_GRAD:
                                term = S.vadd(neg_glp, S.vmul(neg_gent, S.vsub(logit, mean_brc, mask), mask), mask)
                                g_raw = S.vmul(prob, term, mask)
                            elif HAS_LOGPROBS_GRAD:
                                g_raw = S.vmul(prob, neg_glp, mask)
                            elif HAS_ENTROPY_GRAD:
                                g_raw = S.vmul(prob, S.vmul(neg_gent, S.vsub(logit, mean_brc, mask), mask), mask)
                            else:
                                g_raw = zero
                            if defer_sech2:
                                sech2 = S.vsub(one, S.vmul(tanh_val, tanh_val, mask), mask)
                                S.vsts(
                                    sech2_ub[r, c], S.vsel(sech2, zero, valid_cs[ci]) if need_col_mask else sech2, mask
                                )
                                S.vsts(
                                    logits_ub[r, c], S.vsel(g_raw, zero, valid_cs[ci]) if need_col_mask else g_raw, mask
                                )
                            else:
                                if HAS_SOFTCAP:
                                    sech2 = S.vsub(one, S.vmul(tanh_val, tanh_val, mask), mask)
                                    g_raw = S.vmul(g_raw, sech2, mask)
                                g = S.vsel(g_raw, zero, valid_cs[ci]) if need_col_mask else g_raw
                                if is_fp32 or HAS_LOGPROBS_GRAD:
                                    S.vsts(logits_ub[r, c], g, mask)
                                else:
                                    S.vsts(dlogits_ub[r, c], S.vcvt(g, dtype, mask), mask, dist="PK_B32")

                if is_top1:
                    tile_end = T.min(local_vocab_offset + TILE_N, N)
                    with T.SimtVF(threads=half_m):
                        for i in T.Parallel(half_m):
                            row = row_base + i
                            if row < M:
                                lbl64 = labels_i64[row, 0] - T.cast(vocab_start, T.int64)
                                if (lbl64 >= T.cast(local_vocab_offset, T.int64)) and (
                                    lbl64 < T.cast(tile_end, T.int64)
                                ):
                                    col = T.cast(lbl64, T.int32) - local_vocab_offset
                                    logits_ub[i, col] = logits_ub[i, col] + glp_ub[i] * inv_temperature
                elif is_multi_k:
                    tile_end = T.min(local_vocab_offset + TILE_N, N)
                    with T.SimtVF(threads=half_m):
                        for i in T.Parallel(half_m):
                            row = row_base + i
                            if row < M:
                                lo = T.alloc_var(T.int32, init=0)
                                hi = T.alloc_var(T.int32, init=topk)
                                for _ in range(bsearch_steps):
                                    if lo < hi:
                                        mid = (lo + hi) >> 1
                                        if local_labels[row, mid] < local_vocab_offset:
                                            lo = mid + 1
                                        else:
                                            hi = mid
                                done = T.alloc_var(T.int32, init=0)
                                while (lo < topk) and (done == 0):
                                    lbl = local_labels[row, lo]
                                    if lbl < tile_end:
                                        col = lbl - local_vocab_offset
                                        logits_ub[i, col] = logits_ub[i, col] + scaled_glp[row, lo]
                                        lo = lo + 1
                                    else:
                                        done = 1

                if defer_sech2 or (HAS_LOGPROBS_GRAD and (not is_fp32)):
                    with T.SimdVF():
                        mask = S.pset(32)
                        for r in range(half_m):
                            for ci in T.Unroll(num_c_chunks, explicit=True):
                                c = ci * VL
                                g = S.vld(logits_ub[r, c])
                                if defer_sech2:
                                    g = S.vmul(g, S.vld(sech2_ub[r, c]), mask)
                                if is_fp32:
                                    S.vsts(logits_ub[r, c], g, mask)
                                else:
                                    S.vsts(dlogits_ub[r, c], S.vcvt(g, dtype, mask), mask, dist="PK_B32")

                T.dual_copy(
                    dlogits_ub[0:half_m, 0:TILE_N],
                    dlogits[m_offset : m_offset + TILE_M, vocab_tile * TILE_N : (vocab_tile + 1) * TILE_N],
                    l2_cache_ctrl="NOTALLOC_PW",
                )

    return kernel


def linear_cross_entropy_bwd_dlogits(
    N: int,
    K: int,
    topk: int,
    VOCAB_CHUNK: int,
    HAS_LOGPROBS_GRAD: bool,
    HAS_ENTROPY_GRAD: bool,
    dtype=T.bfloat16,
    BLOCK_M=64,
    BLOCK_N=256,
    BLOCK_K=64,
    num_threads=128,
    num_stages=2,
    min_blocks_per_sm=1,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
):
    """Recompute one vocabulary chunk and produce `dlogits` on Ascend.

    Fuses the sparse target-label gradient update into `_bwd_dlogits_dense` in FP32
    before softcap scaling and BF16/FP16 conversion so `(1 - p_t)` gradients retain
    full FP32 precision.
    """
    del VOCAB_CHUNK, BLOCK_M, BLOCK_N, BLOCK_K, num_threads, num_stages, min_blocks_per_sm
    norm_dtype = _normalize_dtype(dtype)
    dense_topk = topk if HAS_LOGPROBS_GRAD else 1
    tile_n = 128 if (HAS_SOFTCAP and HAS_LOGPROBS_GRAD) else 256
    dense_kernels: dict[int, object] = {}

    state: dict[str, torch.Tensor | None] = {
        "grad_lp_sum": None,
        "local_labels": None,
        "scaled_glp": None,
        "dummy_i32": None,
        "dummy_i64": None,
        "dummy_f32": None,
    }

    def run(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        bias: torch.Tensor,
        max_logits: torch.Tensor,
        sum_exp: torch.Tensor,
        mean_logits: torch.Tensor,
        grad_logprobs: torch.Tensor,
        grad_entropy: torch.Tensor,
        inv_temperature: float,
        inv_softcap: float,
        softcap: float,
        vocab_start: int,
        vocab_offset: int,
        dlogits: torch.Tensor,
    ):
        M = hidden.shape[0]
        if not HAS_LOGPROBS_GRAD:
            grad_lp_sum = max_logits
            if state["dummy_i64"] is None or state["dummy_i64"].shape[0] != M:
                state["dummy_i64"] = torch.empty((M, 1), dtype=torch.int64, device=hidden.device)
                state["dummy_i32"] = torch.empty((M, 1), dtype=torch.int32, device=hidden.device)
                state["dummy_f32"] = torch.empty((M, 1), dtype=torch.float32, device=hidden.device)
            labels_i64 = state["dummy_i64"]
            local_labels = state["dummy_i32"]
            scaled_glp = state["dummy_f32"]
        elif topk == 1:
            grad_lp_sum = grad_logprobs.reshape(M)
            if state["dummy_i32"] is None or state["dummy_i32"].shape[0] != M:
                state["dummy_i32"] = torch.empty((M, 1), dtype=torch.int32, device=hidden.device)
                state["dummy_f32"] = torch.empty((M, 1), dtype=torch.float32, device=hidden.device)
            labels_i64 = labels
            local_labels = state["dummy_i32"]
            scaled_glp = state["dummy_f32"]
        else:
            if vocab_offset == 0 or state["grad_lp_sum"] is None:
                local_labels = labels[0]
                sorted_pos = labels[1].to(torch.int64)
                grad_lp_sum = grad_logprobs.sum(dim=-1)
                scaled_glp = grad_logprobs.gather(1, sorted_pos).mul_(inv_temperature)
                state["local_labels"] = local_labels
                state["scaled_glp"] = scaled_glp
                state["grad_lp_sum"] = grad_lp_sum
                if state["dummy_i64"] is None or state["dummy_i64"].shape[0] != M:
                    state["dummy_i64"] = torch.empty((M, 1), dtype=torch.int64, device=hidden.device)
            grad_lp_sum = state["grad_lp_sum"]
            labels_i64 = state["dummy_i64"]
            local_labels = state["local_labels"]
            scaled_glp = state["scaled_glp"]

        valid_vocab = dlogits.shape[1]
        num_v_tiles = (valid_vocab + tile_n - 1) // tile_n
        dense_kernel = dense_kernels.get(num_v_tiles)
        if dense_kernel is None:
            dense_kernel = _bwd_dlogits_dense(
                N,
                K,
                dense_topk,
                num_v_tiles,
                HAS_LOGPROBS_GRAD,
                HAS_ENTROPY_GRAD,
                dtype=norm_dtype,
                HAS_BIAS=HAS_BIAS,
                HAS_SOFTCAP=HAS_SOFTCAP,
            )
            dense_kernels[num_v_tiles] = dense_kernel
        dense_kernel(
            hidden,
            weight,
            bias,
            max_logits,
            sum_exp,
            mean_logits,
            grad_lp_sum,
            grad_entropy,
            labels_i64,
            local_labels,
            scaled_glp,
            inv_temperature,
            inv_softcap,
            softcap,
            vocab_start,
            vocab_offset,
            dlogits,
        )

        if vocab_offset + valid_vocab >= N:
            state["grad_lp_sum"] = None
            state["local_labels"] = None
            state["scaled_glp"] = None
            state["dummy_i32"] = None
            state["dummy_i64"] = None
            state["dummy_f32"] = None

    return run
