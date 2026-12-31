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
import tilelang
import tilelang.language as T


def _use_int32_query_index(vocab_size: int, topk: int, block_m: int, block_n: int) -> bool:
    num_edges = (vocab_size + block_n - 1) // block_n + 1
    return (
        vocab_size < (1 << 31) and (num_edges + block_m * topk) < (1 << 31) and (block_m * topk * block_n) < (1 << 31)
    )


@tilelang.jit(pass_configs={"tl.disable_shared_memory_reuse": True})
def linear_cross_entropy_fwd_mainloop_sm100(
    N: int,
    K: int,
    topk: int,
    dtype=T.bfloat16,
    BLOCK_M=128,
    BLOCK_N=256,
    BLOCK_K=64,
    VOCAB_PER_CTA=1024,
    num_threads=384,
    num_stages=5,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
):
    """Blackwell SM100 2-CTA warp-specialized 2-stage TMEM TMA + tcgen05 forward mainloop."""
    assert VOCAB_PER_CTA % BLOCK_N == 0
    assert num_threads == 384
    M = T.dynamic("M")
    num_splits = (N + VOCAB_PER_CTA - 1) // VOCAB_PER_CTA
    num_vocab_tiles = VOCAB_PER_CTA // BLOCK_N
    k_iters = (K + BLOCK_K - 1) // BLOCK_K
    use_small_k = topk <= 8
    num_edges = (N + BLOCK_N - 1) // BLOCK_N + 1
    label_shape = [M, topk] if use_small_k else [T.ceildiv(M, BLOCK_M), num_edges + BLOCK_M * topk]
    label_dtype = T.int64 if use_small_k or not _use_int32_query_index(N, topk, BLOCK_M, BLOCK_N) else T.int32
    effective_num_stages = num_stages if use_small_k else min(num_stages, 4)
    bias_size = N if HAS_BIAS else 1
    half_n = BLOCK_N // 2
    row_half_layout = T.Fragment((BLOCK_M, 2), forward_thread_fn=lambda i, h: h * BLOCK_M + i)
    swizzle_half_fp32 = T.Layout((BLOCK_M, half_n), lambda i, j: (i, j ^ ((i & 7) << 2)))

    @T.prim_func
    def linear_cross_entropy_fwd_mainloop_sm100_kernel(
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
        with T.ClusterKernel(
            T.ceildiv(M, BLOCK_M * 2) * 2,
            num_splits,
            threads=num_threads,
            cluster_dims=2,
        ) as (bx, by):
            hidden_shared = T.alloc_shared([effective_num_stages, BLOCK_M, BLOCK_K], dtype)
            weight_shared = T.alloc_shared([effective_num_stages, BLOCK_N // 2, BLOCK_K], dtype)
            logits_tmem = T.alloc_tmem([BLOCK_M, BLOCK_N], T.float32)
            logits_tmem_1 = T.alloc_tmem([BLOCK_M, BLOCK_N], T.float32)
            if HAS_BIAS:
                bias_shared = T.alloc_shared([BLOCK_N], T.float32)
            if use_small_k:
                label_col_s = T.alloc_shared([BLOCK_M, topk], T.int32)
                any_hit_s = T.alloc_shared([1], T.int32)
            else:
                logits_s = T.alloc_shared([BLOCK_M, half_n], T.float32)
                T.annotate_layout({logits_s: swizzle_half_fp32})

            loaded = T.alloc_cluster_barrier([32 * 2] * effective_num_stages)
            consumed = T.alloc_cluster_barrier([1] * effective_num_stages)
            tmem_full = T.alloc_barrier([1, 1])
            tmem_empty = T.alloc_cluster_barrier([256 * 2, 256 * 2])

            tx = T.get_thread_binding()
            cta_id = T.block_rank_in_cluster()
            T.assume(cta_id < 2)
            T.use_swizzle(16)

            if tx >= 256:
                with T.ws(2):
                    T.dec_max_nreg(32)
                    if tx < 256 + 32:
                        for vocab_tile in T.Serial(num_vocab_tiles):
                            vocab_offset = by * VOCAB_PER_CTA + vocab_tile * BLOCK_N
                            if vocab_offset < N:
                                weight_cta_offset = vocab_offset + cta_id * (BLOCK_N // 2)
                                for k_tile in T.Serial(k_iters):
                                    step = vocab_tile * k_iters + k_tile
                                    stage = step % effective_num_stages
                                    parity = (step // effective_num_stages) & 1
                                    T.mbarrier_wait_parity(consumed[stage], parity ^ 1)
                                    T.tma_copy(
                                        hidden[
                                            bx * BLOCK_M : (bx + 1) * BLOCK_M,
                                            k_tile * BLOCK_K : (k_tile + 1) * BLOCK_K,
                                        ],
                                        hidden_shared[stage, :, :],
                                        barrier=loaded[stage],
                                    )
                                    T.tma_copy(
                                        weight[
                                            weight_cta_offset : weight_cta_offset + (BLOCK_N // 2),
                                            k_tile * BLOCK_K : (k_tile + 1) * BLOCK_K,
                                        ],
                                        weight_shared[stage, :, :],
                                        barrier=loaded[stage],
                                    )
                                    T.mbarrier_arrive(loaded[stage], 0)
                    elif cta_id == 0 and tx < 256 + 64:
                        for vocab_tile in T.Serial(num_vocab_tiles):
                            vocab_offset = by * VOCAB_PER_CTA + vocab_tile * BLOCK_N
                            if vocab_offset < N:
                                tmem_stage = vocab_tile & 1
                                tmem_parity = (vocab_tile >> 1) & 1
                                if vocab_tile >= 2:
                                    T.mbarrier_wait_parity(tmem_empty[tmem_stage], tmem_parity ^ 1)
                                for k_tile in T.Serial(k_iters):
                                    step = vocab_tile * k_iters + k_tile
                                    stage = step % effective_num_stages
                                    parity = (step // effective_num_stages) & 1
                                    T.mbarrier_wait_parity(loaded[stage], parity)
                                    if tmem_stage == 0:
                                        T.tcgen05_gemm(
                                            hidden_shared[stage, :, :],
                                            weight_shared[stage, :, :],
                                            logits_tmem,
                                            transpose_B=True,
                                            mbar=consumed[stage],
                                            clear_accum=k_tile == 0,
                                            use_2cta=True,
                                        )
                                    else:
                                        T.tcgen05_gemm(
                                            hidden_shared[stage, :, :],
                                            weight_shared[stage, :, :],
                                            logits_tmem_1,
                                            transpose_B=True,
                                            mbar=consumed[stage],
                                            clear_accum=k_tile == 0,
                                            use_2cta=True,
                                        )
                                T.tcgen05_mma_arrive(tmem_full[tmem_stage], arrive_2cta=True)
            else:
                with T.ws(0, 1):
                    T.inc_max_nreg(232)
                    buf = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)
                    local_max = T.alloc_fragment([BLOCK_M], T.float32)
                    tile_max = T.alloc_fragment([BLOCK_M], T.float32)
                    new_max = T.alloc_fragment([BLOCK_M], T.float32)
                    local_sum = T.alloc_fragment([BLOCK_M], T.float32)
                    tile_sum = T.alloc_fragment([BLOCK_M], T.float32)
                    local_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)
                    tile_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)
                    half_sum = T.alloc_fragment([BLOCK_M, 2], T.float32)
                    half_wsum = T.alloc_fragment([BLOCK_M, 2], T.float32)
                    T.annotate_layout({half_sum: row_half_layout, half_wsum: row_half_layout})

                    T.fill(local_max, -T.infinity(T.float32))
                    T.clear(local_sum)
                    T.clear(local_weighted_sum)

                    if use_small_k:
                        if tx == 0:
                            any_hit_s[0] = 0
                        split_global_vocab = vocab_start + by * VOCAB_PER_CTA
                        split_valid_cols = T.min(VOCAB_PER_CTA, N - by * VOCAB_PER_CTA)
                        for i, idx in T.Parallel(BLOCK_M, topk):
                            row = bx * BLOCK_M + i
                            col = T.if_then_else(row < M, labels[row, idx] - split_global_vocab, T.int64(-1))
                            in_split = (col >= 0) & (col < split_valid_cols)
                            label_col_s[i, idx] = T.if_then_else(in_split, T.cast(col, T.int32), -1)
                            if in_split:
                                any_hit_s[0] = 1

                    for vocab_tile in T.Serial(num_vocab_tiles):
                        tile_col_offset = vocab_tile * BLOCK_N
                        vocab_offset = by * VOCAB_PER_CTA + tile_col_offset
                        if vocab_offset < N:
                            tmem_stage = vocab_tile & 1
                            tmem_parity = (vocab_tile >> 1) & 1
                            T.mbarrier_wait_parity(tmem_full[tmem_stage], tmem_parity)

                            if HAS_BIAS:
                                for j in T.Parallel(BLOCK_N):
                                    bias_shared[j] = T.if_then_else(vocab_offset + j < N, bias[vocab_offset + j], 0.0)

                            if tmem_stage == 0:
                                T.copy(logits_tmem, buf)
                            else:
                                T.copy(logits_tmem_1, buf)
                            T.mbarrier_arrive(tmem_empty[tmem_stage], 0)

                            for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                                raw_logit = buf[i, j] + bias_shared[j] if HAS_BIAS else buf[i, j]
                                scaled = (
                                    T.tanh(raw_logit * inv_softcap) * (softcap * inv_temperature)
                                    if HAS_SOFTCAP
                                    else raw_logit * inv_temperature
                                )
                                buf[i, j] = T.if_then_else(
                                    (bx * BLOCK_M + i < M) & (vocab_offset + j < N),
                                    scaled,
                                    -T.infinity(T.float32),
                                )
                            if use_small_k:
                                if any_hit_s[0] != 0:
                                    for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                                        row = bx * BLOCK_M + i
                                        col_in_split = tile_col_offset + j
                                        for idx in T.unroll(topk):
                                            if (
                                                (row < M)
                                                & (vocab_offset + j < N)
                                                & (col_in_split == label_col_s[i, idx])
                                            ):
                                                target_logits[row, idx] = buf[i, j]
                            elif bx * BLOCK_M < M:
                                tile = vocab_offset // BLOCK_N
                                begin = T.cast(labels[bx, tile], T.int32)
                                end = T.cast(labels[bx, tile + 1], T.int32)
                                if begin < end:
                                    for half in T.Serial(2):
                                        for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                                            if (j >= half * half_n) & (j < (half + 1) * half_n):
                                                logits_s[i, j - half * half_n] = buf[i, j]
                                        for step in T.Serial(T.ceildiv(end - begin, 256)):
                                            for lane in T.Parallel(256):
                                                pos = begin + step * 256 + lane
                                                if pos < end:
                                                    entry = labels[bx, pos]
                                                    col = entry % BLOCK_N
                                                    if (col >= half * half_n) & (col < (half + 1) * half_n):
                                                        query = entry // BLOCK_N
                                                        i = query // topk
                                                        target_logits[bx * BLOCK_M + i, query % topk] = logits_s[
                                                            i, col - half * half_n
                                                        ]

                            T.reduce_max(buf, tile_max, dim=-1)
                            for i in T.Parallel(BLOCK_M):
                                new_max[i] = T.max(local_max[i], tile_max[i])

                            for i, h in T.Parallel(BLOCK_M, 2, loop_layout=row_half_layout):
                                s_acc = T.alloc_var(T.float32, init=0.0)
                                ws_acc = T.alloc_var(T.float32, init=0.0)
                                row_valid = bx * BLOCK_M + i < M
                                m_val = new_max[i]
                                for jj in T.unroll(BLOCK_N // 2):
                                    j = h * (BLOCK_N // 2) + jj
                                    if row_valid & (vocab_offset + j < N):
                                        s = buf[i, j]
                                        p = T.alloc_var(T.float32, init=T.exp(s - m_val))
                                        s_acc += p
                                        ws_acc += s * p
                                half_sum[i, h] = s_acc
                                half_wsum[i, h] = ws_acc

                            T.reduce_sum(half_sum, tile_sum, dim=-1)
                            T.reduce_sum(half_wsum, tile_weighted_sum, dim=-1)

                            for i in T.Parallel(BLOCK_M):
                                rescale = T.exp(local_max[i] - new_max[i])
                                local_sum[i] = local_sum[i] * rescale + tile_sum[i]
                                local_weighted_sum[i] = local_weighted_sum[i] * rescale + tile_weighted_sum[i]
                                local_max[i] = new_max[i]

                    for i in T.Parallel(BLOCK_M):
                        if bx * BLOCK_M + i < M:
                            partial_max[bx * BLOCK_M + i, by] = local_max[i]
                            partial_sum[bx * BLOCK_M + i, by] = local_sum[i]
                            partial_weighted_sum[bx * BLOCK_M + i, by] = local_weighted_sum[i]

    return linear_cross_entropy_fwd_mainloop_sm100_kernel


@tilelang.jit(pass_configs={"tl.disable_shared_memory_reuse": True, "tl.disable_warp_specialized": True})
def linear_cross_entropy_fwd_mainloop_sm90(
    N: int,
    K: int,
    topk: int,
    dtype=T.bfloat16,
    BLOCK_M=64,
    BLOCK_N=128,
    BLOCK_K=64,
    VOCAB_PER_CTA=512,
    num_threads=384,
    num_stages=3,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
):
    """Hopper SM90 3-warpgroup vocab-tile ping-pong TMA + WGMMA forward mainloop."""
    assert VOCAB_PER_CTA % (2 * BLOCK_N) == 0
    assert num_threads == 384
    M = T.dynamic("M")
    k_iters = (K + BLOCK_K - 1) // BLOCK_K
    num_splits = (N + VOCAB_PER_CTA - 1) // VOCAB_PER_CTA
    use_wg1 = N > BLOCK_N
    tiles_per_wg = (VOCAB_PER_CTA // BLOCK_N) // 2 if use_wg1 else 1
    use_small_k = topk <= 8
    num_edges = (N + BLOCK_N - 1) // BLOCK_N + 1
    label_shape = [M, topk] if use_small_k else [T.ceildiv(M, BLOCK_M), num_edges + BLOCK_M * topk]
    label_dtype = T.int64 if use_small_k or not _use_int32_query_index(N, topk, BLOCK_M, BLOCK_N) else T.int32
    bias_size = N if HAS_BIAS else 1
    use_pingpong_lock = use_wg1 and ((K <= 2048) or HAS_SOFTCAP)
    swizzle_fp32 = T.Layout((BLOCK_M, BLOCK_N), lambda i, j: (i, j ^ ((i & 7) << 2)))

    @T.macro
    def run_consumer_wg(
        wg_id,
        labels,
        bias,
        inv_temperature,
        inv_softcap,
        softcap,
        partial_max,
        partial_sum,
        partial_weighted_sum,
        target_logits,
        A_s,
        B_s,
        logits_s,
        bias_s,
        label_col_s,
        any_hit_s,
        merge_max_s,
        merge_sum_s,
        merge_wsum_s,
        full_bar,
        empty_bar,
        my_turn,
        other_turn,
        merge_bar,
        bx,
        by,
    ):
        T.inc_max_nreg(232)
        logits = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)
        probs = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)
        row_max = T.alloc_fragment([BLOCK_M], T.float32)
        row_sum = T.alloc_fragment([BLOCK_M], T.float32)
        row_wsum = T.alloc_fragment([BLOCK_M], T.float32)
        tile_max = T.alloc_fragment([BLOCK_M], T.float32)
        tile_sum = T.alloc_fragment([BLOCK_M], T.float32)
        tile_wsum = T.alloc_fragment([BLOCK_M], T.float32)

        T.fill(row_max, -T.infinity(T.float32))
        T.clear(row_sum)
        T.clear(row_wsum)

        for lt in T.Serial(tiles_per_wg):
            vt = lt * 2 + wg_id
            vocab_offset = by * VOCAB_PER_CTA + vt * BLOCK_N
            if vocab_offset < N:
                if use_pingpong_lock:
                    if wg_id == 0:
                        if lt > 0:
                            T.mbarrier_wait_parity(my_turn[0], (lt - 1) & 1)
                    else:
                        T.mbarrier_wait_parity(my_turn[0], lt & 1)

                T.clear(logits)
                for k_tile in T.Serial(k_iters):
                    step = lt * k_iters + k_tile
                    s = step % num_stages
                    p = (step // num_stages) & 1
                    T.mbarrier_wait_parity(full_bar[s], p)
                    T.gemm(A_s[s, :, :], B_s[s, :, :], logits, transpose_B=True)
                    T.mbarrier_arrive(empty_bar[s])

                if use_pingpong_lock:
                    T.mbarrier_arrive(other_turn[0])

                if HAS_BIAS:
                    for j in T.Parallel(BLOCK_N):
                        bias_s[j] = T.if_then_else(vocab_offset + j < N, bias[vocab_offset + j], 0.0)

                if not use_small_k:
                    tile = vocab_offset // BLOCK_N
                    begin = T.cast(labels[bx, tile], T.int32)
                    end = T.cast(labels[bx, tile + 1], T.int32)
                    if begin < end:
                        for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                            raw_val = logits[i, j] + bias_s[j] if HAS_BIAS else logits[i, j]
                            val_hit = T.alloc_var(
                                T.float32,
                                init=(
                                    T.tanh(raw_val * inv_softcap) * (softcap * inv_temperature)
                                    if HAS_SOFTCAP
                                    else raw_val * inv_temperature
                                ),
                            )
                            scaled = T.alloc_var(
                                T.float32,
                                init=T.if_then_else(
                                    (bx * BLOCK_M + i < M) & (vocab_offset + j < N),
                                    val_hit,
                                    -T.infinity(T.float32),
                                ),
                            )
                            logits[i, j] = scaled
                            logits_s[i, j] = scaled
                        for step in T.Serial(T.ceildiv(end - begin, 128)):
                            for lane in T.Parallel(128):
                                pos = begin + step * 128 + lane
                                if pos < end:
                                    entry = labels[bx, pos]
                                    query = entry // BLOCK_N
                                    row_local = query // topk
                                    target_logits[bx * BLOCK_M + row_local, query % topk] = logits_s[
                                        row_local, entry % BLOCK_N
                                    ]
                    else:
                        for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                            raw_val = logits[i, j] + bias_s[j] if HAS_BIAS else logits[i, j]
                            val_nohit = (
                                T.tanh(raw_val * inv_softcap) * (softcap * inv_temperature)
                                if HAS_SOFTCAP
                                else raw_val * inv_temperature
                            )
                            logits[i, j] = T.if_then_else(
                                (bx * BLOCK_M + i < M) & (vocab_offset + j < N),
                                val_nohit,
                                -T.infinity(T.float32),
                            )
                else:
                    for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                        row = bx * BLOCK_M + i
                        is_valid = (row < M) & (vocab_offset + j < N)
                        raw_val = logits[i, j] + bias_s[j] if HAS_BIAS else logits[i, j]
                        val_small = T.alloc_var(
                            T.float32,
                            init=(
                                T.tanh(raw_val * inv_softcap) * (softcap * inv_temperature)
                                if HAS_SOFTCAP
                                else raw_val * inv_temperature
                            ),
                        )
                        scaled = T.alloc_var(
                            T.float32,
                            init=T.if_then_else(is_valid, val_small, -T.infinity(T.float32)),
                        )
                        logits[i, j] = scaled
                        if any_hit_s[0] != 0:
                            if is_valid:
                                col_in_cta = vt * BLOCK_N + j
                                for idx in T.unroll(topk):
                                    if col_in_cta == label_col_s[i, idx]:
                                        target_logits[row, idx] = scaled

                T.reduce_max(logits, tile_max, dim=-1)
                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    is_valid = (bx * BLOCK_M + i < M) & (vocab_offset + j < N)
                    logit_v = logits[i, j]
                    e = T.if_then_else(is_valid, T.exp(logit_v - tile_max[i]), 0.0)
                    probs[i, j] = e
                    logits[i, j] = T.if_then_else(is_valid, e * logit_v, 0.0)
                T.reduce_sum(probs, tile_sum, dim=-1)
                T.reduce_sum(logits, tile_wsum, dim=-1)

                for i in T.Parallel(BLOCK_M):
                    m_tile = tile_max[i]
                    m_prev = row_max[i]
                    m_new = T.alloc_var(T.float32, init=T.max(m_prev, m_tile))
                    scale_prev = T.alloc_var(
                        T.float32,
                        init=T.if_then_else(
                            m_prev == -T.infinity(T.float32),
                            0.0,
                            T.exp(T.if_then_else(m_prev == -T.infinity(T.float32), 0.0, m_prev - m_new)),
                        ),
                    )
                    scale_tile = T.alloc_var(
                        T.float32,
                        init=T.if_then_else(
                            m_tile == -T.infinity(T.float32),
                            0.0,
                            T.exp(T.if_then_else(m_tile == -T.infinity(T.float32), 0.0, m_tile - m_new)),
                        ),
                    )
                    row_max[i] = m_new
                    row_sum[i] = row_sum[i] * scale_prev + tile_sum[i] * scale_tile
                    row_wsum[i] = row_wsum[i] * scale_prev + tile_wsum[i] * scale_tile

        if not use_wg1:
            for i in T.Parallel(BLOCK_M):
                row = bx * BLOCK_M + i
                if row < M:
                    partial_max[row, by] = row_max[i]
                    partial_sum[row, by] = row_sum[i]
                    partial_weighted_sum[row, by] = row_wsum[i]
        elif wg_id == 0:
            for i in T.Parallel(BLOCK_M):
                merge_max_s[i] = row_max[i]
                merge_sum_s[i] = row_sum[i]
                merge_wsum_s[i] = row_wsum[i]
            T.mbarrier_arrive(merge_bar[0])
        else:
            T.mbarrier_wait_parity(merge_bar[0], 0)
            for i in T.Parallel(BLOCK_M):
                row = bx * BLOCK_M + i
                if row < M:
                    m0 = merge_max_s[i]
                    s0 = merge_sum_s[i]
                    w0 = merge_wsum_s[i]
                    m1 = row_max[i]
                    s1 = row_sum[i]
                    w1 = row_wsum[i]
                    m_out = T.alloc_var(T.float32, init=T.max(m0, m1))
                    sc0 = T.alloc_var(
                        T.float32,
                        init=T.if_then_else(
                            m0 == -T.infinity(T.float32),
                            0.0,
                            T.exp(T.if_then_else(m0 == -T.infinity(T.float32), 0.0, m0 - m_out)),
                        ),
                    )
                    sc1 = T.alloc_var(
                        T.float32,
                        init=T.if_then_else(
                            m1 == -T.infinity(T.float32),
                            0.0,
                            T.exp(T.if_then_else(m1 == -T.infinity(T.float32), 0.0, m1 - m_out)),
                        ),
                    )
                    partial_max[row, by] = m_out
                    partial_sum[row, by] = s0 * sc0 + s1 * sc1
                    partial_weighted_sum[row, by] = w0 * sc0 + w1 * sc1

    @T.prim_func
    def linear_cross_entropy_fwd_mainloop_sm90_kernel(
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
        with T.Kernel(T.ceildiv(M, BLOCK_M), num_splits, threads=num_threads) as (bx, by):
            A0 = T.alloc_shared([num_stages, BLOCK_M, BLOCK_K], dtype)
            B0 = T.alloc_shared([num_stages, BLOCK_N, BLOCK_K], dtype)
            if use_wg1:
                A1 = T.alloc_shared([num_stages, BLOCK_M, BLOCK_K], dtype)
                B1 = T.alloc_shared([num_stages, BLOCK_N, BLOCK_K], dtype)
            if not use_small_k:
                logits_s0 = T.alloc_shared([BLOCK_M, BLOCK_N], T.float32)
                T.annotate_layout({logits_s0: swizzle_fp32})
                if use_wg1:
                    logits_s1 = T.alloc_shared([BLOCK_M, BLOCK_N], T.float32)
                    T.annotate_layout({logits_s1: swizzle_fp32})
            else:
                logits_s0 = T.alloc_shared([1], T.float32)
                if use_wg1:
                    logits_s1 = T.alloc_shared([1], T.float32)
            if HAS_BIAS:
                bias_s0 = T.alloc_shared([BLOCK_N], T.float32)
                if use_wg1:
                    bias_s1 = T.alloc_shared([BLOCK_N], T.float32)
            else:
                bias_s0 = T.alloc_shared([1], T.float32)
                if use_wg1:
                    bias_s1 = T.alloc_shared([1], T.float32)
            if use_small_k:
                label_col_s = T.alloc_shared([BLOCK_M, topk], T.int32)
                any_hit_s = T.alloc_shared([1], T.int32)
            else:
                label_col_s = T.alloc_shared([1], T.int32)
                any_hit_s = T.alloc_shared([1], T.int32)
            merge_max_s = T.alloc_shared([BLOCK_M], T.float32)
            merge_sum_s = T.alloc_shared([BLOCK_M], T.float32)
            merge_wsum_s = T.alloc_shared([BLOCK_M], T.float32)

            full0 = T.alloc_barrier([1] * num_stages)
            empty0 = T.alloc_barrier([128] * num_stages)
            full1 = T.alloc_barrier([1] * num_stages)
            empty1 = T.alloc_barrier([128] * num_stages)
            turn0 = T.alloc_barrier([128])
            turn1 = T.alloc_barrier([128])
            merge_bar = T.alloc_barrier([128])
            any_init_bar = T.alloc_barrier([1])
            label_ready = T.alloc_barrier([128])

            tx = T.get_thread_binding()
            T.use_swizzle(8)

            if tx >= 256:
                with T.ws(2):
                    T.dec_max_nreg(40)
                    if use_small_k:
                        if tx == 256:
                            any_hit_s[0] = 0
                            T.mbarrier_arrive(any_init_bar[0])
                        T.mbarrier_wait_parity(any_init_bar[0], 0)
                        cta_local_base = by * VOCAB_PER_CTA
                        cta_global_vocab = vocab_start + cta_local_base
                        cta_valid_cols = T.min(VOCAB_PER_CTA, N - cta_local_base)
                        for i, idx in T.Parallel(BLOCK_M, topk):
                            row = bx * BLOCK_M + i
                            col = T.if_then_else(row < M, labels[row, idx] - cta_global_vocab, T.int64(-1))
                            in_cta = (col >= 0) & (col < cta_valid_cols)
                            label_col_s[i, idx] = T.if_then_else(in_cta, T.cast(col, T.int32), -1)
                            if in_cta:
                                any_hit_s[0] = 1
                        T.mbarrier_arrive(label_ready[0])

                    if tx == 256:
                        for lt in T.Serial(tiles_per_wg):
                            vt = lt * 2
                            vocab_offset = by * VOCAB_PER_CTA + vt * BLOCK_N
                            if vocab_offset < N:
                                for k_tile in T.Serial(k_iters):
                                    step = lt * k_iters + k_tile
                                    s = step % num_stages
                                    p = (step // num_stages) & 1
                                    T.mbarrier_wait_parity(empty0[s], p ^ 1)
                                    T.tma_copy(
                                        hidden[
                                            bx * BLOCK_M : (bx + 1) * BLOCK_M,
                                            k_tile * BLOCK_K : (k_tile + 1) * BLOCK_K,
                                        ],
                                        A0[s, :, :],
                                        barrier=full0[s],
                                    )
                                    T.tma_copy(
                                        weight[
                                            vocab_offset : vocab_offset + BLOCK_N,
                                            k_tile * BLOCK_K : (k_tile + 1) * BLOCK_K,
                                        ],
                                        B0[s, :, :],
                                        barrier=full0[s],
                                    )
                                    T.mbarrier_arrive(full0[s])
                    elif use_wg1 and tx == 288:
                        for lt in T.Serial(tiles_per_wg):
                            vt = lt * 2 + 1
                            vocab_offset = by * VOCAB_PER_CTA + vt * BLOCK_N
                            if vocab_offset < N:
                                for k_tile in T.Serial(k_iters):
                                    step = lt * k_iters + k_tile
                                    s = step % num_stages
                                    p = (step // num_stages) & 1
                                    T.mbarrier_wait_parity(empty1[s], p ^ 1)
                                    T.tma_copy(
                                        hidden[
                                            bx * BLOCK_M : (bx + 1) * BLOCK_M,
                                            k_tile * BLOCK_K : (k_tile + 1) * BLOCK_K,
                                        ],
                                        A1[s, :, :],
                                        barrier=full1[s],
                                    )
                                    T.tma_copy(
                                        weight[
                                            vocab_offset : vocab_offset + BLOCK_N,
                                            k_tile * BLOCK_K : (k_tile + 1) * BLOCK_K,
                                        ],
                                        B1[s, :, :],
                                        barrier=full1[s],
                                    )
                                    T.mbarrier_arrive(full1[s])
            elif tx < 128:
                with T.ws(0):
                    if use_small_k:
                        T.mbarrier_wait_parity(label_ready[0], 0)
                    run_consumer_wg(
                        0,
                        labels,
                        bias,
                        inv_temperature,
                        inv_softcap,
                        softcap,
                        partial_max,
                        partial_sum,
                        partial_weighted_sum,
                        target_logits,
                        A0,
                        B0,
                        logits_s0,
                        bias_s0,
                        label_col_s,
                        any_hit_s,
                        merge_max_s,
                        merge_sum_s,
                        merge_wsum_s,
                        full0,
                        empty0,
                        turn0,
                        turn1,
                        merge_bar,
                        bx,
                        by,
                    )
            else:
                if use_wg1:
                    with T.ws(1):
                        if use_small_k:
                            T.mbarrier_wait_parity(label_ready[0], 0)
                        run_consumer_wg(
                            1,
                            labels,
                            bias,
                            inv_temperature,
                            inv_softcap,
                            softcap,
                            partial_max,
                            partial_sum,
                            partial_weighted_sum,
                            target_logits,
                            A1,
                            B1,
                            logits_s1,
                            bias_s1,
                            label_col_s,
                            any_hit_s,
                            merge_max_s,
                            merge_sum_s,
                            merge_wsum_s,
                            full1,
                            empty1,
                            turn1,
                            turn0,
                            merge_bar,
                            bx,
                            by,
                        )

    return linear_cross_entropy_fwd_mainloop_sm90_kernel


@tilelang.jit
def linear_cross_entropy_fwd_mainloop(
    N: int,
    K: int,
    topk: int,
    dtype=T.bfloat16,
    BLOCK_M=64,
    BLOCK_N=128,
    BLOCK_K=64,
    VOCAB_PER_CTA=512,
    num_threads=128,
    num_stages=2,
    min_blocks_per_sm=1,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
):
    """Compute rank-local logits and online softmax statistics (generic CUDA fallback).

    Args:
        N: Local vocabulary size.
        K: Hidden size.
        topk: Number of target labels per token.
    """
    assert VOCAB_PER_CTA % BLOCK_N == 0
    assert num_threads % 32 == 0
    M = T.dynamic("M")
    num_splits = (N + VOCAB_PER_CTA - 1) // VOCAB_PER_CTA
    num_vocab_tiles = VOCAB_PER_CTA // BLOCK_N
    use_small_k = topk <= 8
    num_edges = (N + BLOCK_N - 1) // BLOCK_N + 1
    label_shape = [M, topk] if use_small_k else [T.ceildiv(M, BLOCK_M), num_edges + BLOCK_M * topk]
    label_dtype = T.int64 if use_small_k or not _use_int32_query_index(N, topk, BLOCK_M, BLOCK_N) else T.int32
    bias_size = N if HAS_BIAS else 1

    @T.prim_func
    def linear_cross_entropy_fwd_mainloop_kernel(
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
        with T.Kernel(T.ceildiv(M, BLOCK_M), num_splits, threads=num_threads) as (bx, by):
            T.annotate_min_blocks_per_sm(min_blocks_per_sm)
            hidden_shared = T.alloc_shared([BLOCK_M, BLOCK_K], dtype)
            weight_shared = T.alloc_shared([BLOCK_N, BLOCK_K], dtype)
            logits = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)
            probs = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)
            if HAS_BIAS:
                bias_shared = T.alloc_shared([BLOCK_N], T.float32)
            if use_small_k:
                label_col_s = T.alloc_shared([BLOCK_M, topk], T.int32)
                any_hit_s = T.alloc_shared([1], T.int32)
            else:
                logits_s = T.alloc_shared([BLOCK_M, BLOCK_N], T.float32)

            local_max = T.alloc_fragment([BLOCK_M], T.float32)
            tile_max = T.alloc_fragment([BLOCK_M], T.float32)
            new_max = T.alloc_fragment([BLOCK_M], T.float32)
            local_sum = T.alloc_fragment([BLOCK_M], T.float32)
            tile_sum = T.alloc_fragment([BLOCK_M], T.float32)
            local_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)
            tile_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)

            tx = T.get_thread_binding()
            T.fill(local_max, -T.infinity(T.float32))
            T.clear(local_sum)
            T.clear(local_weighted_sum)

            if use_small_k:
                if tx == 0:
                    any_hit_s[0] = 0
                split_global_vocab = vocab_start + by * VOCAB_PER_CTA
                for i, idx in T.Parallel(BLOCK_M, topk):
                    row = bx * BLOCK_M + i
                    col = T.if_then_else(row < M, labels[row, idx] - split_global_vocab, T.int64(-1))
                    in_split = (col >= 0) & (col < VOCAB_PER_CTA)
                    label_col_s[i, idx] = T.if_then_else(in_split, T.cast(col, T.int32), -1)
                    if in_split:
                        any_hit_s[0] = 1

            for vocab_tile in T.Serial(num_vocab_tiles):
                tile_col_offset = vocab_tile * BLOCK_N
                vocab_offset = by * VOCAB_PER_CTA + tile_col_offset
                T.clear(logits)

                for k_tile in T.Pipelined(
                    T.ceildiv(K, BLOCK_K),
                    num_stages=num_stages,
                ):
                    for i, k in T.Parallel(BLOCK_M, BLOCK_K):
                        hidden_shared[i, k] = T.if_then_else(
                            (bx * BLOCK_M + i < M) & (k_tile * BLOCK_K + k < K),
                            hidden[bx * BLOCK_M + i, k_tile * BLOCK_K + k],
                            0,
                        )
                    for j, k in T.Parallel(BLOCK_N, BLOCK_K):
                        weight_shared[j, k] = T.if_then_else(
                            (vocab_offset + j < N) & (k_tile * BLOCK_K + k < K),
                            weight[vocab_offset + j, k_tile * BLOCK_K + k],
                            0,
                        )
                    T.gemm(
                        hidden_shared,
                        weight_shared,
                        logits,
                        transpose_B=True,
                    )

                if HAS_BIAS:
                    for j in T.Parallel(BLOCK_N):
                        bias_shared[j] = T.if_then_else(vocab_offset + j < N, bias[vocab_offset + j], 0.0)

                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    raw_logit = logits[i, j] + bias_shared[j] if HAS_BIAS else logits[i, j]
                    scaled = (
                        T.tanh(raw_logit * inv_softcap) * (softcap * inv_temperature)
                        if HAS_SOFTCAP
                        else raw_logit * inv_temperature
                    )
                    logits[i, j] = T.if_then_else(
                        (bx * BLOCK_M + i < M) & (vocab_offset + j < N),
                        scaled,
                        -T.infinity(T.float32),
                    )

                if use_small_k:
                    if any_hit_s[0] != 0:
                        for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                            row = bx * BLOCK_M + i
                            col_in_split = tile_col_offset + j
                            for idx in T.unroll(topk):
                                if (row < M) & (vocab_offset + j < N) & (col_in_split == label_col_s[i, idx]):
                                    target_logits[row, idx] = logits[i, j]
                elif vocab_offset < N:
                    tile = vocab_offset // BLOCK_N
                    begin = T.cast(labels[bx, tile], T.int32)
                    end = T.cast(labels[bx, tile + 1], T.int32)
                    if begin < end:
                        T.copy(logits, logits_s)
                        for step in T.Serial(T.ceildiv(end - begin, num_threads)):
                            for lane in T.Parallel(num_threads):
                                pos = begin + step * num_threads + lane
                                if pos < end:
                                    entry = labels[bx, pos]
                                    query = entry // BLOCK_N
                                    i = query // topk
                                    target_logits[bx * BLOCK_M + i, query % topk] = logits_s[i, entry % BLOCK_N]

                T.reduce_max(logits, tile_max, dim=-1)
                for i in T.Parallel(BLOCK_M):
                    new_max[i] = T.max(local_max[i], tile_max[i])

                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    is_valid = (bx * BLOCK_M + i < M) & (vocab_offset + j < N)
                    probs[i, j] = T.if_then_else(
                        is_valid,
                        T.exp(logits[i, j] - new_max[i]),
                        0.0,
                    )
                    logits[i, j] = T.if_then_else(
                        is_valid,
                        logits[i, j] * probs[i, j],
                        0.0,
                    )

                T.reduce_sum(probs, tile_sum, dim=-1)
                T.reduce_sum(logits, tile_weighted_sum, dim=-1)
                for i in T.Parallel(BLOCK_M):
                    rescale = T.exp(local_max[i] - new_max[i])
                    local_sum[i] = local_sum[i] * rescale + tile_sum[i]
                    local_weighted_sum[i] = local_weighted_sum[i] * rescale + tile_weighted_sum[i]
                    local_max[i] = new_max[i]

            for i in T.Parallel(BLOCK_M):
                if bx * BLOCK_M + i < M:
                    partial_max[bx * BLOCK_M + i, by] = local_max[i]
                    partial_sum[bx * BLOCK_M + i, by] = local_sum[i]
                    partial_weighted_sum[bx * BLOCK_M + i, by] = local_weighted_sum[i]

    return linear_cross_entropy_fwd_mainloop_kernel


@tilelang.jit
def linear_cross_entropy_fwd_local_reduce(
    num_splits: int,
    BLOCK_M=32,
    BLOCK_S=32,
    num_threads=128,
):
    """Merge the vocabulary-split statistics produced on one rank."""
    M = T.dynamic("M")
    split_layout = T.Fragment(
        (BLOCK_M, BLOCK_S),
        forward_thread_fn=lambda i, j: (i % (num_threads // 32)) * 32 + j,
    )

    @T.prim_func
    def linear_cross_entropy_fwd_local_reduce_kernel(
        partial_max: T.Tensor([M, num_splits], T.float32),
        partial_sum: T.Tensor([M, num_splits], T.float32),
        partial_weighted_sum: T.Tensor([M, num_splits], T.float32),
        local_max: T.Tensor([M], T.float32),
        local_sum: T.Tensor([M], T.float32),
        local_weighted_sum: T.Tensor([M], T.float32),
    ):
        with T.Kernel(T.ceildiv(M, BLOCK_M), threads=num_threads) as bx:
            rank_max = T.alloc_fragment([BLOCK_M], T.float32)
            rank_sum = T.alloc_fragment([BLOCK_M], T.float32)
            rank_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)
            split_max_values = T.alloc_fragment([BLOCK_M, BLOCK_S], T.float32)
            split_sum_values = T.alloc_fragment([BLOCK_M, BLOCK_S], T.float32)
            split_weighted_sum_values = T.alloc_fragment([BLOCK_M, BLOCK_S], T.float32)
            split_max = T.alloc_fragment([BLOCK_M], T.float32)
            split_sum = T.alloc_fragment([BLOCK_M], T.float32)
            split_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)
            new_max = T.alloc_fragment([BLOCK_M], T.float32)
            T.annotate_layout(
                {
                    split_max_values: split_layout,
                    split_sum_values: split_layout,
                    split_weighted_sum_values: split_layout,
                }
            )

            T.fill(rank_max, -T.infinity(T.float32))
            T.clear(rank_sum)
            T.clear(rank_weighted_sum)

            for split_block in T.Serial(T.ceildiv(num_splits, BLOCK_S)):
                for i, j in T.Parallel(
                    BLOCK_M,
                    BLOCK_S,
                    loop_layout=split_layout,
                ):
                    row = bx * BLOCK_M + i
                    split = split_block * BLOCK_S + j
                    is_valid = (row < M) & (split < num_splits)
                    split_max_values[i, j] = T.if_then_else(
                        is_valid,
                        partial_max[row, split],
                        -T.infinity(T.float32),
                    )
                    split_sum_values[i, j] = T.if_then_else(
                        is_valid,
                        partial_sum[row, split],
                        0.0,
                    )
                    split_weighted_sum_values[i, j] = T.if_then_else(
                        is_valid,
                        partial_weighted_sum[row, split],
                        0.0,
                    )

                T.reduce_max(split_max_values, split_max, dim=-1)
                for i in T.Parallel(BLOCK_M):
                    new_max[i] = T.max(rank_max[i], split_max[i])

                for i, j in T.Parallel(
                    BLOCK_M,
                    BLOCK_S,
                    loop_layout=split_layout,
                ):
                    coefficient = T.exp(split_max_values[i, j] - new_max[i])
                    split_sum_values[i, j] *= coefficient
                    split_weighted_sum_values[i, j] *= coefficient

                T.reduce_sum(split_sum_values, split_sum, dim=-1)
                T.reduce_sum(
                    split_weighted_sum_values,
                    split_weighted_sum,
                    dim=-1,
                )
                for i in T.Parallel(BLOCK_M):
                    rank_rescale = T.exp(rank_max[i] - new_max[i])
                    rank_sum[i] = rank_sum[i] * rank_rescale + split_sum[i]
                    rank_weighted_sum[i] = rank_weighted_sum[i] * rank_rescale + split_weighted_sum[i]
                    rank_max[i] = new_max[i]

            for i in T.Parallel(BLOCK_M):
                if bx * BLOCK_M + i < M:
                    row = bx * BLOCK_M + i
                    local_max[row] = rank_max[i]
                    local_sum[row] = rank_sum[i]
                    local_weighted_sum[row] = rank_weighted_sum[i]

    return linear_cross_entropy_fwd_local_reduce_kernel


@tilelang.jit
def linear_cross_entropy_fwd_finalize_local(
    num_splits: int,
    topk: int,
    BLOCK_M=32,
    BLOCK_S=32,
    num_threads=128,
):
    """Merge rank-local statistics and produce single-device outputs."""
    M = T.dynamic("M")
    split_layout = T.Fragment(
        (BLOCK_M, BLOCK_S),
        forward_thread_fn=lambda i, j: (i % (num_threads // 32)) * 32 + j,
    )

    @T.prim_func
    def linear_cross_entropy_fwd_finalize_local_kernel(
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
        with T.Kernel(T.ceildiv(M, BLOCK_M), threads=num_threads) as bx:
            rank_max = T.alloc_fragment([BLOCK_M], T.float32)
            rank_sum = T.alloc_fragment([BLOCK_M], T.float32)
            rank_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)
            split_max_values = T.alloc_fragment(
                [BLOCK_M, BLOCK_S],
                T.float32,
            )
            split_sum_values = T.alloc_fragment(
                [BLOCK_M, BLOCK_S],
                T.float32,
            )
            split_weighted_sum_values = T.alloc_fragment(
                [BLOCK_M, BLOCK_S],
                T.float32,
            )
            split_max = T.alloc_fragment([BLOCK_M], T.float32)
            split_sum = T.alloc_fragment([BLOCK_M], T.float32)
            split_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)
            new_max = T.alloc_fragment([BLOCK_M], T.float32)
            T.annotate_layout(
                {
                    split_max_values: split_layout,
                    split_sum_values: split_layout,
                    split_weighted_sum_values: split_layout,
                }
            )

            T.fill(rank_max, -T.infinity(T.float32))
            T.clear(rank_sum)
            T.clear(rank_weighted_sum)

            for split_block in T.Serial(T.ceildiv(num_splits, BLOCK_S)):
                for i, j in T.Parallel(
                    BLOCK_M,
                    BLOCK_S,
                    loop_layout=split_layout,
                ):
                    row = bx * BLOCK_M + i
                    split = split_block * BLOCK_S + j
                    is_valid = (row < M) & (split < num_splits)
                    split_max_values[i, j] = T.if_then_else(
                        is_valid,
                        partial_max[row, split],
                        -T.infinity(T.float32),
                    )
                    split_sum_values[i, j] = T.if_then_else(
                        is_valid,
                        partial_sum[row, split],
                        0.0,
                    )
                    split_weighted_sum_values[i, j] = T.if_then_else(
                        is_valid,
                        partial_weighted_sum[row, split],
                        0.0,
                    )

                T.reduce_max(split_max_values, split_max, dim=-1)
                for i in T.Parallel(BLOCK_M):
                    new_max[i] = T.max(rank_max[i], split_max[i])

                for i, j in T.Parallel(
                    BLOCK_M,
                    BLOCK_S,
                    loop_layout=split_layout,
                ):
                    coefficient = T.exp(split_max_values[i, j] - new_max[i])
                    split_sum_values[i, j] *= coefficient
                    split_weighted_sum_values[i, j] *= coefficient

                T.reduce_sum(split_sum_values, split_sum, dim=-1)
                T.reduce_sum(
                    split_weighted_sum_values,
                    split_weighted_sum,
                    dim=-1,
                )
                for i in T.Parallel(BLOCK_M):
                    rank_rescale = T.exp(rank_max[i] - new_max[i])
                    rank_sum[i] = rank_sum[i] * rank_rescale + split_sum[i]
                    rank_weighted_sum[i] = rank_weighted_sum[i] * rank_rescale + split_weighted_sum[i]
                    rank_max[i] = new_max[i]

            for i in T.Parallel(BLOCK_M):
                row = bx * BLOCK_M + i
                if row < M:
                    row_max = rank_max[i]
                    row_sum = rank_sum[i]
                    row_mean = rank_weighted_sum[i] / row_sum
                    max_logits[row] = row_max
                    sum_exp[row] = row_sum
                    mean_logits[row] = row_mean
                    entropy[row] = T.log(row_sum) + (row_max - row_mean)

            for i, label_idx in T.Parallel(BLOCK_M, topk):
                row = bx * BLOCK_M + i
                if row < M:
                    logprobs[row, label_idx] = (target_logits[row, label_idx] - rank_max[i]) - T.log(rank_sum[i])

    return linear_cross_entropy_fwd_finalize_local_kernel


@tilelang.jit
def linear_cross_entropy_fwd_prepare_reduce(
    topk: int,
    BLOCK_M=128,
    num_threads=128,
):
    """Rescale rank-local statistics to the TP-global maximum and pack them."""
    M = T.dynamic("M")

    @T.prim_func
    def linear_cross_entropy_fwd_prepare_reduce_kernel(
        local_max: T.Tensor([M], T.float32),
        global_max: T.Tensor([M], T.float32),
        local_sum: T.Tensor([M], T.float32),
        local_weighted_sum: T.Tensor([M], T.float32),
        target_logits: T.Tensor([M, topk], T.float32),
        reduced: T.Tensor([M, topk + 2], T.float32),
    ):
        with T.Kernel(T.ceildiv(M, BLOCK_M), threads=num_threads) as bx:
            for i in T.Parallel(BLOCK_M):
                if bx * BLOCK_M + i < M:
                    row = bx * BLOCK_M + i
                    scale = T.exp(local_max[row] - global_max[row])
                    reduced[row, 0] = local_sum[row] * scale
                    reduced[row, 1] = local_weighted_sum[row] * scale

            for i, label_idx in T.Parallel(BLOCK_M, topk):
                if bx * BLOCK_M + i < M:
                    row = bx * BLOCK_M + i
                    reduced[row, label_idx + 2] = target_logits[row, label_idx]

    return linear_cross_entropy_fwd_prepare_reduce_kernel


@tilelang.jit
def linear_cross_entropy_fwd_finalize(
    topk: int,
    BLOCK_M=128,
    num_threads=128,
):
    """Produce logprobs and entropy from TP-global reduced statistics."""
    M = T.dynamic("M")

    @T.prim_func
    def linear_cross_entropy_fwd_finalize_kernel(
        global_max: T.Tensor([M], T.float32),
        reduced: T.Tensor([M, topk + 2], T.float32),
        logprobs: T.Tensor([M, topk], T.float32),
        entropy: T.Tensor([M], T.float32),
        sum_exp: T.Tensor([M], T.float32),
        mean_logits: T.Tensor([M], T.float32),
    ):
        with T.Kernel(T.ceildiv(M, BLOCK_M), threads=num_threads) as bx:
            for i in T.Parallel(BLOCK_M):
                if bx * BLOCK_M + i < M:
                    row = bx * BLOCK_M + i
                    row_max = global_max[row]
                    row_sum = reduced[row, 0]
                    row_mean = reduced[row, 1] / row_sum
                    sum_exp[row] = row_sum
                    mean_logits[row] = row_mean
                    entropy[row] = T.log(row_sum) + (row_max - row_mean)

            for i, label_idx in T.Parallel(BLOCK_M, topk):
                if bx * BLOCK_M + i < M:
                    row = bx * BLOCK_M + i
                    logprobs[row, label_idx] = (reduced[row, label_idx + 2] - global_max[row]) - T.log(reduced[row, 0])

    return linear_cross_entropy_fwd_finalize_kernel


@tilelang.jit(pass_configs={"tl.disable_shared_memory_reuse": True})
def linear_cross_entropy_bwd_dlogits_sm100(
    N: int,
    K: int,
    topk: int,
    VOCAB_CHUNK: int,
    HAS_LOGPROBS_GRAD: bool,
    HAS_ENTROPY_GRAD: bool,
    dtype=T.bfloat16,
    BLOCK_M=128,
    BLOCK_N=256,
    BLOCK_K=64,
    TILES_PER_CTA=4,
    num_threads=384,
    num_stages=5,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
):
    """Blackwell SM100 2-CTA warp-specialized 2-stage TMEM TMA + tcgen05 backward dlogits kernel."""
    assert VOCAB_CHUNK % BLOCK_N == 0
    assert num_threads == 384
    M = T.dynamic("M")
    k_iters = (K + BLOCK_K - 1) // BLOCK_K
    use_small_k = topk <= 8
    use_tile_index = (not use_small_k) and HAS_LOGPROBS_GRAD
    num_edges = (N + BLOCK_N - 1) // BLOCK_N + 1
    label_shape = [M, topk] if use_small_k else [T.ceildiv(M, BLOCK_M), num_edges + BLOCK_M * topk]
    label_dtype = T.int64 if use_small_k or not _use_int32_query_index(N, topk, BLOCK_M, BLOCK_N) else T.int32
    bias_size = N if HAS_BIAS else 1
    eff_tiles = min(TILES_PER_CTA, VOCAB_CHUNK // BLOCK_N)
    vocab_per_cta = eff_tiles * BLOCK_N
    half_n = BLOCK_N // 2
    store_n = 64 if use_tile_index else half_n
    num_store_chunks = BLOCK_N // store_n
    effective_num_stages = min(num_stages, 4) if use_tile_index else min(num_stages, 5)
    swizzle_half_fp32 = T.Layout((BLOCK_M, half_n), lambda i, j: (i, j ^ ((i & 7) << 2)))

    @T.macro
    def store_buf_to_dlogits(buf, dlogits_s, dlogits, bx, chunk_col_offset):
        for sc in T.Serial(num_store_chunks):
            for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                if (j >= sc * store_n) & (j < (sc + 1) * store_n):
                    dlogits_s[i, j - sc * store_n] = T.cast(buf[i, j], dtype)
            T.copy(
                dlogits_s,
                dlogits[
                    bx * BLOCK_M : (bx + 1) * BLOCK_M,
                    chunk_col_offset + sc * store_n : chunk_col_offset + (sc + 1) * store_n,
                ],
            )

    @T.macro
    def scatter_and_store_no_softcap(
        buf,
        dlogits_fp32_s,
        dlogits_s,
        dlogits,
        labels,
        grad_logprobs,
        bx,
        chunk_col_offset,
        begin,
        end,
        inv_temperature,
    ):
        for half in T.Serial(2):
            for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                if (j >= half * half_n) & (j < (half + 1) * half_n):
                    dlogits_fp32_s[i, j - half * half_n] = buf[i, j]
            for step in T.Serial(T.ceildiv(end - begin, 256)):
                for lane in T.Parallel(256):
                    pos = begin + step * 256 + lane
                    if pos < end:
                        entry = labels[bx, pos]
                        col = entry % BLOCK_N
                        if (col >= half * half_n) & (col < (half + 1) * half_n):
                            query = entry // BLOCK_N
                            row_local = query // topk
                            T.atomic_add(
                                dlogits_fp32_s[row_local, col - half * half_n],
                                grad_logprobs[bx * BLOCK_M + row_local, query % topk] * inv_temperature,
                            )
            for sub in T.Serial(half_n // store_n):
                c0 = sub * store_n
                for i, j in T.Parallel(BLOCK_M, store_n):
                    dlogits_s[i, j] = T.cast(dlogits_fp32_s[i, c0 + j], dtype)
                T.copy(
                    dlogits_s,
                    dlogits[
                        bx * BLOCK_M : (bx + 1) * BLOCK_M,
                        chunk_col_offset + half * half_n + c0 : chunk_col_offset + half * half_n + c0 + store_n,
                    ],
                )

    @T.macro
    def scatter_and_store_softcap(
        buf,
        dlogits_fp32_s,
        dlogits_s,
        dlogits,
        labels,
        grad_logprobs,
        max_f,
        inv_sum_f,
        mean_f,
        grad_ent_f,
        grad_lp_sum_f,
        bx,
        local_vocab_offset,
        chunk_col_offset,
        begin,
        end,
        inv_temperature,
        inv_softcap,
        softcap,
    ):
        for half in T.Serial(2):
            for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                if (j >= half * half_n) & (j < (half + 1) * half_n):
                    row = bx * BLOCK_M + i
                    local_vocab_id = local_vocab_offset + j
                    is_valid = (row < M) & (local_vocab_id < N)
                    tanh_val = T.alloc_var(T.float32, init=T.tanh(buf[i, j] * inv_softcap))
                    logit = tanh_val * (softcap * inv_temperature)
                    buf[i, j] = (1.0 - tanh_val * tanh_val) * inv_temperature
                    prob = T.if_then_else(is_valid, T.exp(logit - max_f[i]) * inv_sum_f[i], 0.0)
                    grad = T.alloc_var(T.float32, init=-grad_lp_sum_f[i] * prob)
                    if HAS_ENTROPY_GRAD:
                        grad -= grad_ent_f[i] * prob * (logit - mean_f[i])
                    dlogits_fp32_s[i, j - half * half_n] = T.if_then_else(is_valid, grad, 0.0)
            for step in T.Serial(T.ceildiv(end - begin, 256)):
                for lane in T.Parallel(256):
                    pos = begin + step * 256 + lane
                    if pos < end:
                        entry = labels[bx, pos]
                        col = entry % BLOCK_N
                        if (col >= half * half_n) & (col < (half + 1) * half_n):
                            query = entry // BLOCK_N
                            row_local = query // topk
                            T.atomic_add(
                                dlogits_fp32_s[row_local, col - half * half_n],
                                grad_logprobs[bx * BLOCK_M + row_local, query % topk],
                            )
            for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                if (j >= half * half_n) & (j < (half + 1) * half_n):
                    buf[i, j] = dlogits_fp32_s[i, j - half * half_n] * buf[i, j]
        store_buf_to_dlogits(buf, dlogits_s, dlogits, bx, chunk_col_offset)

    @T.prim_func
    def linear_cross_entropy_bwd_dlogits_sm100_kernel(
        hidden: T.Tensor([M, K], dtype),
        weight: T.Tensor([N, K], dtype),
        labels: T.Tensor(label_shape, label_dtype),
        bias: T.Tensor([bias_size], T.float32),
        max_logits: T.Tensor([M], T.float32),
        sum_exp: T.Tensor([M], T.float32),
        mean_logits: T.Tensor([M], T.float32),
        grad_logprobs: T.Tensor([M, topk], T.float32),
        grad_logprobs_sum: T.Tensor([M], T.float32),
        grad_entropy: T.Tensor([M], T.float32),
        inv_temperature: T.float32,
        inv_softcap: T.float32,
        softcap: T.float32,
        vocab_start: T.int32,
        vocab_offset: T.int32,
        dlogits: T.Tensor([M, VOCAB_CHUNK], dtype),
    ):
        with T.ClusterKernel(
            T.ceildiv(M, BLOCK_M * 2) * 2,
            T.min(T.ceildiv(VOCAB_CHUNK, vocab_per_cta), T.ceildiv(N - vocab_offset, vocab_per_cta)),
            threads=num_threads,
            cluster_dims=2,
        ) as (bx, by):
            hidden_shared = T.alloc_shared([effective_num_stages, BLOCK_M, BLOCK_K], dtype)
            weight_shared = T.alloc_shared([effective_num_stages, BLOCK_N // 2, BLOCK_K], dtype)
            logits_tmem = T.alloc_tmem([BLOCK_M, BLOCK_N], T.float32)
            logits_tmem_1 = T.alloc_tmem([BLOCK_M, BLOCK_N], T.float32)

            if use_tile_index:
                dlogits_fp32_s = T.alloc_shared([BLOCK_M, half_n], T.float32)
                T.annotate_layout({dlogits_fp32_s: swizzle_half_fp32})
            dlogits_s = T.alloc_shared([BLOCK_M, store_n], dtype)

            if HAS_BIAS:
                bias_s = T.alloc_shared([BLOCK_N], T.float32)
            if use_small_k and HAS_LOGPROBS_GRAD:
                label_col_s = T.alloc_shared([BLOCK_M, topk], T.int32)
                grad_lp_s = T.alloc_shared([BLOCK_M, topk], T.float32)
                any_hit_s = T.alloc_shared([1], T.int32)

            loaded = T.alloc_cluster_barrier([32 * 2] * effective_num_stages)
            consumed = T.alloc_cluster_barrier([1] * effective_num_stages)
            tmem_full = T.alloc_barrier([1, 1])
            tmem_empty = T.alloc_cluster_barrier([256 * 2, 256 * 2])

            tx = T.get_thread_binding()
            cta_id = T.block_rank_in_cluster()
            T.assume(cta_id < 2)
            T.use_swizzle(16)

            if tx >= 256:
                with T.ws(2):
                    T.dec_max_nreg(32)
                    if tx < 256 + 32:
                        for vt in T.Serial(eff_tiles):
                            chunk_col_offset = by * vocab_per_cta + vt * BLOCK_N
                            local_vocab_offset = vocab_offset + chunk_col_offset
                            if (chunk_col_offset < VOCAB_CHUNK) & (local_vocab_offset < N):
                                weight_cta_offset = local_vocab_offset + cta_id * (BLOCK_N // 2)
                                for k_tile in T.Serial(k_iters):
                                    step = vt * k_iters + k_tile
                                    stage = step % effective_num_stages
                                    parity = (step // effective_num_stages) & 1
                                    T.mbarrier_wait_parity(consumed[stage], parity ^ 1)
                                    T.tma_copy(
                                        hidden[
                                            bx * BLOCK_M : (bx + 1) * BLOCK_M,
                                            k_tile * BLOCK_K : (k_tile + 1) * BLOCK_K,
                                        ],
                                        hidden_shared[stage, :, :],
                                        barrier=loaded[stage],
                                    )
                                    T.tma_copy(
                                        weight[
                                            weight_cta_offset : weight_cta_offset + (BLOCK_N // 2),
                                            k_tile * BLOCK_K : (k_tile + 1) * BLOCK_K,
                                        ],
                                        weight_shared[stage, :, :],
                                        barrier=loaded[stage],
                                    )
                                    T.mbarrier_arrive(loaded[stage], 0)
                    elif cta_id == 0 and tx < 256 + 64:
                        for vt in T.Serial(eff_tiles):
                            chunk_col_offset = by * vocab_per_cta + vt * BLOCK_N
                            local_vocab_offset = vocab_offset + chunk_col_offset
                            if (chunk_col_offset < VOCAB_CHUNK) & (local_vocab_offset < N):
                                tmem_stage = vt & 1
                                tmem_parity = (vt >> 1) & 1
                                if vt >= 2:
                                    T.mbarrier_wait_parity(tmem_empty[tmem_stage], tmem_parity ^ 1)
                                for k_tile in T.Serial(k_iters):
                                    step = vt * k_iters + k_tile
                                    stage = step % effective_num_stages
                                    parity = (step // effective_num_stages) & 1
                                    T.mbarrier_wait_parity(loaded[stage], parity)
                                    if tmem_stage == 0:
                                        T.tcgen05_gemm(
                                            hidden_shared[stage, :, :],
                                            weight_shared[stage, :, :],
                                            logits_tmem,
                                            transpose_B=True,
                                            mbar=consumed[stage],
                                            clear_accum=k_tile == 0,
                                            use_2cta=True,
                                        )
                                    else:
                                        T.tcgen05_gemm(
                                            hidden_shared[stage, :, :],
                                            weight_shared[stage, :, :],
                                            logits_tmem_1,
                                            transpose_B=True,
                                            mbar=consumed[stage],
                                            clear_accum=k_tile == 0,
                                            use_2cta=True,
                                        )
                                T.tcgen05_mma_arrive(tmem_full[tmem_stage], arrive_2cta=True)
            else:
                with T.ws(0, 1):
                    T.inc_max_nreg(232)
                    buf = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)
                    max_f = T.alloc_fragment([BLOCK_M], T.float32)
                    inv_sum_f = T.alloc_fragment([BLOCK_M], T.float32)
                    mean_f = T.alloc_fragment([BLOCK_M], T.float32)
                    grad_ent_f = T.alloc_fragment([BLOCK_M], T.float32)
                    grad_lp_sum_f = T.alloc_fragment([BLOCK_M], T.float32)

                    if bx * BLOCK_M < M:
                        for i in T.Parallel(BLOCK_M):
                            row = bx * BLOCK_M + i
                            max_f[i] = T.if_then_else(row < M, max_logits[row], 0.0)
                            inv_sum_f[i] = T.if_then_else(row < M, 1.0 / sum_exp[row], 0.0)
                            grad_lp_sum_f[i] = (
                                T.if_then_else(row < M, grad_logprobs_sum[row], 0.0) if HAS_LOGPROBS_GRAD else 0.0
                            )
                            mean_f[i] = T.if_then_else(row < M, mean_logits[row], 0.0) if HAS_ENTROPY_GRAD else 0.0
                            grad_ent_f[i] = T.if_then_else(row < M, grad_entropy[row], 0.0) if HAS_ENTROPY_GRAD else 0.0

                        if use_small_k and HAS_LOGPROBS_GRAD:
                            if tx == 0:
                                any_hit_s[0] = 0
                            cta_local_base = vocab_offset + by * vocab_per_cta
                            cta_global_vocab = vocab_start + cta_local_base
                            cta_valid_cols = T.min(vocab_per_cta, N - cta_local_base)
                            for i, idx in T.Parallel(BLOCK_M, topk):
                                row = bx * BLOCK_M + i
                                col = T.if_then_else(row < M, labels[row, idx] - cta_global_vocab, T.int64(-1))
                                in_cta = (col >= 0) & (col < cta_valid_cols)
                                label_col_s[i, idx] = T.if_then_else(in_cta, T.cast(col, T.int32), -1)
                                grad_lp_s[i, idx] = T.if_then_else(in_cta, grad_logprobs[row, idx], 0.0)
                                if in_cta:
                                    any_hit_s[0] = 1

                    for vt in T.Serial(eff_tiles):
                        chunk_col_offset = by * vocab_per_cta + vt * BLOCK_N
                        local_vocab_offset = vocab_offset + chunk_col_offset
                        if (chunk_col_offset < VOCAB_CHUNK) & (local_vocab_offset < N):
                            tmem_stage = vt & 1
                            tmem_parity = (vt >> 1) & 1
                            T.mbarrier_wait_parity(tmem_full[tmem_stage], tmem_parity)
                            if tmem_stage == 0:
                                T.copy(logits_tmem, buf)
                            else:
                                T.copy(logits_tmem_1, buf)
                            T.mbarrier_arrive(tmem_empty[tmem_stage], 0)

                            if bx * BLOCK_M < M:
                                if HAS_BIAS:
                                    for j in T.Parallel(BLOCK_N):
                                        bias_s[j] = T.if_then_else(
                                            local_vocab_offset + j < N, bias[local_vocab_offset + j], 0.0
                                        )

                                if not use_tile_index:
                                    for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                                        row = bx * BLOCK_M + i
                                        local_vocab_id = local_vocab_offset + j
                                        is_valid = (row < M) & (local_vocab_id < N)
                                        raw_logit = buf[i, j] + bias_s[j] if HAS_BIAS else buf[i, j]
                                        if HAS_SOFTCAP:
                                            tanh_val = T.alloc_var(T.float32, init=T.tanh(raw_logit * inv_softcap))
                                            logit = tanh_val * (softcap * inv_temperature)
                                            dlogit_scale = (1.0 - tanh_val * tanh_val) * inv_temperature
                                        else:
                                            logit = raw_logit * inv_temperature
                                            dlogit_scale = inv_temperature
                                        prob = T.if_then_else(is_valid, T.exp(logit - max_f[i]) * inv_sum_f[i], 0.0)
                                        grad = T.alloc_var(T.float32, init=-grad_lp_sum_f[i] * prob)
                                        if HAS_ENTROPY_GRAD:
                                            grad -= grad_ent_f[i] * prob * (logit - mean_f[i])
                                        if use_small_k and HAS_LOGPROBS_GRAD:
                                            if any_hit_s[0] != 0:
                                                col_in_cta = vt * BLOCK_N + j
                                                for idx in T.unroll(topk):
                                                    if col_in_cta == label_col_s[i, idx]:
                                                        grad += grad_lp_s[i, idx]
                                        buf[i, j] = T.if_then_else(is_valid, grad * dlogit_scale, 0.0)
                                    store_buf_to_dlogits(buf, dlogits_s, dlogits, bx, chunk_col_offset)
                                else:
                                    tile = local_vocab_offset // BLOCK_N
                                    begin = T.cast(labels[bx, tile], T.int32)
                                    end = T.cast(labels[bx, tile + 1], T.int32)
                                    if begin < end:
                                        if not HAS_SOFTCAP:
                                            for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                                                row = bx * BLOCK_M + i
                                                local_vocab_id = local_vocab_offset + j
                                                is_valid = (row < M) & (local_vocab_id < N)
                                                raw_logit = buf[i, j] + bias_s[j] if HAS_BIAS else buf[i, j]
                                                logit = raw_logit * inv_temperature
                                                prob = T.if_then_else(
                                                    is_valid, T.exp(logit - max_f[i]) * inv_sum_f[i], 0.0
                                                )
                                                grad = T.alloc_var(T.float32, init=-grad_lp_sum_f[i] * prob)
                                                if HAS_ENTROPY_GRAD:
                                                    grad -= grad_ent_f[i] * prob * (logit - mean_f[i])
                                                buf[i, j] = T.if_then_else(is_valid, grad * inv_temperature, 0.0)
                                            scatter_and_store_no_softcap(
                                                buf,
                                                dlogits_fp32_s,
                                                dlogits_s,
                                                dlogits,
                                                labels,
                                                grad_logprobs,
                                                bx,
                                                chunk_col_offset,
                                                begin,
                                                end,
                                                inv_temperature,
                                            )
                                        else:
                                            if HAS_BIAS:
                                                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                                                    buf[i, j] = buf[i, j] + bias_s[j]
                                            scatter_and_store_softcap(
                                                buf,
                                                dlogits_fp32_s,
                                                dlogits_s,
                                                dlogits,
                                                labels,
                                                grad_logprobs,
                                                max_f,
                                                inv_sum_f,
                                                mean_f,
                                                grad_ent_f,
                                                grad_lp_sum_f,
                                                bx,
                                                local_vocab_offset,
                                                chunk_col_offset,
                                                begin,
                                                end,
                                                inv_temperature,
                                                inv_softcap,
                                                softcap,
                                            )
                                    else:
                                        for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                                            row = bx * BLOCK_M + i
                                            local_vocab_id = local_vocab_offset + j
                                            is_valid = (row < M) & (local_vocab_id < N)
                                            raw_logit = buf[i, j] + bias_s[j] if HAS_BIAS else buf[i, j]
                                            if HAS_SOFTCAP:
                                                tanh_val = T.alloc_var(T.float32, init=T.tanh(raw_logit * inv_softcap))
                                                logit = tanh_val * (softcap * inv_temperature)
                                                dlogit_scale = (1.0 - tanh_val * tanh_val) * inv_temperature
                                            else:
                                                logit = raw_logit * inv_temperature
                                                dlogit_scale = inv_temperature
                                            prob = T.if_then_else(is_valid, T.exp(logit - max_f[i]) * inv_sum_f[i], 0.0)
                                            grad = T.alloc_var(T.float32, init=-grad_lp_sum_f[i] * prob)
                                            if HAS_ENTROPY_GRAD:
                                                grad -= grad_ent_f[i] * prob * (logit - mean_f[i])
                                            buf[i, j] = T.if_then_else(is_valid, grad * dlogit_scale, 0.0)
                                        store_buf_to_dlogits(buf, dlogits_s, dlogits, bx, chunk_col_offset)

    return linear_cross_entropy_bwd_dlogits_sm100_kernel


@tilelang.jit(pass_configs={"tl.disable_shared_memory_reuse": True, "tl.disable_warp_specialized": True})
def linear_cross_entropy_bwd_dlogits_sm90(
    N: int,
    K: int,
    topk: int,
    VOCAB_CHUNK: int,
    HAS_LOGPROBS_GRAD: bool,
    HAS_ENTROPY_GRAD: bool,
    dtype=T.bfloat16,
    BLOCK_M=64,
    BLOCK_N=128,
    BLOCK_K=64,
    TILES_PER_CTA=4,
    num_threads=384,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
):
    """Hopper SM90 3-warpgroup vocab-tile ping-pong TMA + WGMMA backward dlogits kernel."""
    assert VOCAB_CHUNK % BLOCK_N == 0
    assert TILES_PER_CTA % 2 == 0
    assert num_threads == 384
    M = T.dynamic("M")
    k_iters = (K + BLOCK_K - 1) // BLOCK_K
    use_small_k = topk <= 8
    use_tile_index = (not use_small_k) and HAS_LOGPROBS_GRAD
    num_stages = 2 if use_tile_index else 3
    num_edges = (N + BLOCK_N - 1) // BLOCK_N + 1
    label_shape = [M, topk] if use_small_k else [T.ceildiv(M, BLOCK_M), num_edges + BLOCK_M * topk]
    label_dtype = T.int64 if use_small_k or not _use_int32_query_index(N, topk, BLOCK_M, BLOCK_N) else T.int32
    bias_size = N if HAS_BIAS else 1
    use_wg1 = (N > BLOCK_N) and (VOCAB_CHUNK > BLOCK_N)
    if use_wg1:
        eff_tiles = min(TILES_PER_CTA, VOCAB_CHUNK // BLOCK_N)
        if eff_tiles < 2:
            eff_tiles = 2
        elif eff_tiles % 2 != 0:
            eff_tiles += 1
        tiles_per_wg = eff_tiles // 2
    else:
        eff_tiles = 1
        tiles_per_wg = 1
    vocab_per_cta = eff_tiles * BLOCK_N
    use_pingpong_lock = use_wg1 and (K <= 2048)
    swizzle_fp32 = T.Layout((BLOCK_M, BLOCK_N), lambda i, j: (i, j ^ ((i & 7) << 2)))

    @T.macro
    def run_consumer_wg(
        wg_id,
        labels,
        bias,
        max_logits,
        sum_exp,
        mean_logits,
        grad_logprobs,
        grad_logprobs_sum,
        grad_entropy,
        inv_temperature,
        inv_softcap,
        softcap,
        vocab_offset,
        dlogits,
        A_s,
        B_s,
        dlogits_s,
        dlogits_fp32_s,
        bias_s,
        label_col_s,
        grad_lp_s,
        any_hit_s,
        full_bar,
        empty_bar,
        my_turn,
        other_turn,
        bx,
        by,
    ):
        T.inc_max_nreg(232)
        buf = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)
        max_f = T.alloc_fragment([BLOCK_M], T.float32)
        inv_sum_f = T.alloc_fragment([BLOCK_M], T.float32)
        mean_f = T.alloc_fragment([BLOCK_M], T.float32)
        grad_ent_f = T.alloc_fragment([BLOCK_M], T.float32)
        grad_lp_sum_f = T.alloc_fragment([BLOCK_M], T.float32)

        for i in T.Parallel(BLOCK_M):
            row = bx * BLOCK_M + i
            max_f[i] = T.if_then_else(row < M, max_logits[row], 0.0)
            inv_sum_f[i] = T.if_then_else(row < M, 1.0 / sum_exp[row], 0.0)
            grad_lp_sum_f[i] = T.if_then_else(row < M, grad_logprobs_sum[row], 0.0) if HAS_LOGPROBS_GRAD else 0.0
            mean_f[i] = T.if_then_else(row < M, mean_logits[row], 0.0) if HAS_ENTROPY_GRAD else 0.0
            grad_ent_f[i] = T.if_then_else(row < M, grad_entropy[row], 0.0) if HAS_ENTROPY_GRAD else 0.0

        for lt in T.Serial(tiles_per_wg):
            vt = lt * 2 + wg_id
            chunk_col_offset = by * vocab_per_cta + vt * BLOCK_N
            local_vocab_offset = vocab_offset + chunk_col_offset
            if (chunk_col_offset < VOCAB_CHUNK) & (local_vocab_offset < N):
                if use_pingpong_lock:
                    if wg_id == 0:
                        if lt > 0:
                            T.mbarrier_wait_parity(my_turn[0], (lt - 1) & 1)
                    else:
                        T.mbarrier_wait_parity(my_turn[0], lt & 1)

                T.clear(buf)
                for k_tile in T.Serial(k_iters):
                    step = lt * k_iters + k_tile
                    s = step % num_stages
                    p = (step // num_stages) & 1
                    T.mbarrier_wait_parity(full_bar[s], p)
                    T.gemm(A_s[s, :, :], B_s[s, :, :], buf, transpose_B=True)
                    T.mbarrier_arrive(empty_bar[s])

                if use_pingpong_lock:
                    T.mbarrier_arrive(other_turn[0])

                if HAS_BIAS:
                    for j in T.Parallel(BLOCK_N):
                        bias_s[j] = T.if_then_else(local_vocab_offset + j < N, bias[local_vocab_offset + j], 0.0)

                if not use_tile_index:
                    for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                        row = bx * BLOCK_M + i
                        local_vocab_id = local_vocab_offset + j
                        is_valid = (row < M) & (local_vocab_id < N)
                        raw_logit = buf[i, j] + bias_s[j] if HAS_BIAS else buf[i, j]
                        if HAS_SOFTCAP:
                            tanh_val = T.alloc_var(T.float32, init=T.tanh(raw_logit * inv_softcap))
                            logit = tanh_val * (softcap * inv_temperature)
                            dlogit_scale = (1.0 - tanh_val * tanh_val) * inv_temperature
                        else:
                            logit = raw_logit * inv_temperature
                            dlogit_scale = inv_temperature
                        prob = T.if_then_else(is_valid, T.exp(logit - max_f[i]) * inv_sum_f[i], 0.0)
                        grad = T.alloc_var(T.float32, init=(-grad_lp_sum_f[i] * prob) if HAS_LOGPROBS_GRAD else 0.0)
                        if HAS_ENTROPY_GRAD:
                            grad -= grad_ent_f[i] * prob * (logit - mean_f[i])
                        if use_small_k and HAS_LOGPROBS_GRAD:
                            if any_hit_s[0] != 0:
                                col_in_cta = vt * BLOCK_N + j
                                for idx in T.unroll(topk):
                                    if col_in_cta == label_col_s[i, idx]:
                                        grad += grad_lp_s[i, idx]
                        dlogits_s[i, j] = T.if_then_else(
                            is_valid, T.cast(grad * dlogit_scale, dtype), T.cast(0.0, dtype)
                        )
                    T.copy(
                        dlogits_s,
                        dlogits[bx * BLOCK_M : (bx + 1) * BLOCK_M, chunk_col_offset : chunk_col_offset + BLOCK_N],
                    )
                else:
                    tile = local_vocab_offset // BLOCK_N
                    begin = T.cast(labels[bx, tile], T.int32)
                    end = T.cast(labels[bx, tile + 1], T.int32)
                    if begin < end:
                        for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                            row = bx * BLOCK_M + i
                            local_vocab_id = local_vocab_offset + j
                            is_valid = (row < M) & (local_vocab_id < N)
                            raw_logit = buf[i, j] + bias_s[j] if HAS_BIAS else buf[i, j]
                            if HAS_SOFTCAP:
                                tanh_val = T.alloc_var(T.float32, init=T.tanh(raw_logit * inv_softcap))
                                logit = tanh_val * (softcap * inv_temperature)
                                buf[i, j] = (1.0 - tanh_val * tanh_val) * inv_temperature
                            else:
                                logit = raw_logit * inv_temperature
                            prob = T.if_then_else(is_valid, T.exp(logit - max_f[i]) * inv_sum_f[i], 0.0)
                            grad = T.alloc_var(T.float32, init=-grad_lp_sum_f[i] * prob)
                            if HAS_ENTROPY_GRAD:
                                grad -= grad_ent_f[i] * prob * (logit - mean_f[i])
                            dlogits_fp32_s[i, j] = T.if_then_else(
                                is_valid, grad if HAS_SOFTCAP else grad * inv_temperature, 0.0
                            )
                        for step in T.Serial(T.ceildiv(end - begin, 128)):
                            for lane in T.Parallel(128):
                                pos = begin + step * 128 + lane
                                if pos < end:
                                    entry = labels[bx, pos]
                                    query = entry // BLOCK_N
                                    row_local = query // topk
                                    g = grad_logprobs[bx * BLOCK_M + row_local, query % topk]
                                    T.atomic_add(
                                        dlogits_fp32_s[row_local, entry % BLOCK_N],
                                        g if HAS_SOFTCAP else g * inv_temperature,
                                    )
                        for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                            is_valid = (bx * BLOCK_M + i < M) & (local_vocab_offset + j < N)
                            val = dlogits_fp32_s[i, j] * buf[i, j] if HAS_SOFTCAP else dlogits_fp32_s[i, j]
                            dlogits_s[i, j] = T.if_then_else(is_valid, T.cast(val, dtype), T.cast(0.0, dtype))
                        T.copy(
                            dlogits_s,
                            dlogits[bx * BLOCK_M : (bx + 1) * BLOCK_M, chunk_col_offset : chunk_col_offset + BLOCK_N],
                        )
                    else:
                        for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                            row = bx * BLOCK_M + i
                            local_vocab_id = local_vocab_offset + j
                            is_valid = (row < M) & (local_vocab_id < N)
                            raw_logit = buf[i, j] + bias_s[j] if HAS_BIAS else buf[i, j]
                            if HAS_SOFTCAP:
                                tanh_val = T.alloc_var(T.float32, init=T.tanh(raw_logit * inv_softcap))
                                logit = tanh_val * (softcap * inv_temperature)
                                dlogit_scale = (1.0 - tanh_val * tanh_val) * inv_temperature
                            else:
                                logit = raw_logit * inv_temperature
                                dlogit_scale = inv_temperature
                            prob = T.if_then_else(is_valid, T.exp(logit - max_f[i]) * inv_sum_f[i], 0.0)
                            grad = T.alloc_var(T.float32, init=-grad_lp_sum_f[i] * prob)
                            if HAS_ENTROPY_GRAD:
                                grad -= grad_ent_f[i] * prob * (logit - mean_f[i])
                            dlogits_s[i, j] = T.if_then_else(
                                is_valid, T.cast(grad * dlogit_scale, dtype), T.cast(0.0, dtype)
                            )
                        T.copy(
                            dlogits_s,
                            dlogits[bx * BLOCK_M : (bx + 1) * BLOCK_M, chunk_col_offset : chunk_col_offset + BLOCK_N],
                        )

    @T.prim_func
    def linear_cross_entropy_bwd_dlogits_sm90_kernel(
        hidden: T.Tensor([M, K], dtype),
        weight: T.Tensor([N, K], dtype),
        labels: T.Tensor(label_shape, label_dtype),
        bias: T.Tensor([bias_size], T.float32),
        max_logits: T.Tensor([M], T.float32),
        sum_exp: T.Tensor([M], T.float32),
        mean_logits: T.Tensor([M], T.float32),
        grad_logprobs: T.Tensor([M, topk], T.float32),
        grad_logprobs_sum: T.Tensor([M], T.float32),
        grad_entropy: T.Tensor([M], T.float32),
        inv_temperature: T.float32,
        inv_softcap: T.float32,
        softcap: T.float32,
        vocab_start: T.int32,
        vocab_offset: T.int32,
        dlogits: T.Tensor([M, VOCAB_CHUNK], dtype),
    ):
        with T.Kernel(
            T.ceildiv(M, BLOCK_M),
            T.min(T.ceildiv(VOCAB_CHUNK, vocab_per_cta), T.ceildiv(N - vocab_offset, vocab_per_cta)),
            threads=num_threads,
        ) as (bx, by):
            A0 = T.alloc_shared([num_stages, BLOCK_M, BLOCK_K], dtype)
            B0 = T.alloc_shared([num_stages, BLOCK_N, BLOCK_K], dtype)
            if use_wg1:
                A1 = T.alloc_shared([num_stages, BLOCK_M, BLOCK_K], dtype)
                B1 = T.alloc_shared([num_stages, BLOCK_N, BLOCK_K], dtype)
            dlogits_s0 = T.alloc_shared([BLOCK_M, BLOCK_N], dtype)
            if use_wg1:
                dlogits_s1 = T.alloc_shared([BLOCK_M, BLOCK_N], dtype)
            if use_tile_index:
                dlogits_fp32_s0 = T.alloc_shared([BLOCK_M, BLOCK_N], T.float32)
                T.annotate_layout({dlogits_fp32_s0: swizzle_fp32})
                if use_wg1:
                    dlogits_fp32_s1 = T.alloc_shared([BLOCK_M, BLOCK_N], T.float32)
                    T.annotate_layout({dlogits_fp32_s1: swizzle_fp32})
            else:
                dlogits_fp32_s0 = T.alloc_shared([1], T.float32)
                if use_wg1:
                    dlogits_fp32_s1 = T.alloc_shared([1], T.float32)
            if HAS_BIAS:
                bias_s0 = T.alloc_shared([BLOCK_N], T.float32)
                if use_wg1:
                    bias_s1 = T.alloc_shared([BLOCK_N], T.float32)
            else:
                bias_s0 = T.alloc_shared([1], T.float32)
                if use_wg1:
                    bias_s1 = T.alloc_shared([1], T.float32)
            if use_small_k and HAS_LOGPROBS_GRAD:
                label_col_s = T.alloc_shared([BLOCK_M, topk], T.int32)
                grad_lp_s = T.alloc_shared([BLOCK_M, topk], T.float32)
                any_hit_s = T.alloc_shared([1], T.int32)
            else:
                label_col_s = T.alloc_shared([1], T.int32)
                grad_lp_s = T.alloc_shared([1], T.float32)
                any_hit_s = T.alloc_shared([1], T.int32)

            full0 = T.alloc_barrier([1] * num_stages)
            empty0 = T.alloc_barrier([128] * num_stages)
            full1 = T.alloc_barrier([1] * num_stages)
            empty1 = T.alloc_barrier([128] * num_stages)
            turn0 = T.alloc_barrier([128])
            turn1 = T.alloc_barrier([128])
            any_init_bar = T.alloc_barrier([1])
            label_ready = T.alloc_barrier([128])

            tx = T.get_thread_binding()
            T.use_swizzle(8)

            if tx >= 256:
                with T.ws(2):
                    T.dec_max_nreg(40)
                    if use_small_k and HAS_LOGPROBS_GRAD:
                        if tx == 256:
                            any_hit_s[0] = 0
                            T.mbarrier_arrive(any_init_bar[0])
                        T.mbarrier_wait_parity(any_init_bar[0], 0)
                        cta_local_base = vocab_offset + by * vocab_per_cta
                        cta_global_vocab = vocab_start + cta_local_base
                        cta_valid_cols = T.min(vocab_per_cta, N - cta_local_base)
                        for i, idx in T.Parallel(BLOCK_M, topk):
                            row = bx * BLOCK_M + i
                            col = T.if_then_else(row < M, labels[row, idx] - cta_global_vocab, T.int64(-1))
                            in_cta = (col >= 0) & (col < cta_valid_cols)
                            label_col_s[i, idx] = T.if_then_else(in_cta, T.cast(col, T.int32), -1)
                            grad_lp_s[i, idx] = T.if_then_else(in_cta, grad_logprobs[row, idx], 0.0)
                            if in_cta:
                                any_hit_s[0] = 1
                        T.mbarrier_arrive(label_ready[0])

                    if tx == 256:
                        for lt in T.Serial(tiles_per_wg):
                            vt = lt * 2
                            chunk_col_offset = by * vocab_per_cta + vt * BLOCK_N
                            local_vocab_offset = vocab_offset + chunk_col_offset
                            if (chunk_col_offset < VOCAB_CHUNK) & (local_vocab_offset < N):
                                for k_tile in T.Serial(k_iters):
                                    step = lt * k_iters + k_tile
                                    s = step % num_stages
                                    p = (step // num_stages) & 1
                                    T.mbarrier_wait_parity(empty0[s], p ^ 1)
                                    T.tma_copy(
                                        hidden[
                                            bx * BLOCK_M : (bx + 1) * BLOCK_M,
                                            k_tile * BLOCK_K : (k_tile + 1) * BLOCK_K,
                                        ],
                                        A0[s, :, :],
                                        barrier=full0[s],
                                    )
                                    T.tma_copy(
                                        weight[
                                            local_vocab_offset : local_vocab_offset + BLOCK_N,
                                            k_tile * BLOCK_K : (k_tile + 1) * BLOCK_K,
                                        ],
                                        B0[s, :, :],
                                        barrier=full0[s],
                                    )
                                    T.mbarrier_arrive(full0[s])
                    elif use_wg1 and tx == 288:
                        for lt in T.Serial(tiles_per_wg):
                            vt = lt * 2 + 1
                            chunk_col_offset = by * vocab_per_cta + vt * BLOCK_N
                            local_vocab_offset = vocab_offset + chunk_col_offset
                            if (chunk_col_offset < VOCAB_CHUNK) & (local_vocab_offset < N):
                                for k_tile in T.Serial(k_iters):
                                    step = lt * k_iters + k_tile
                                    s = step % num_stages
                                    p = (step // num_stages) & 1
                                    T.mbarrier_wait_parity(empty1[s], p ^ 1)
                                    T.tma_copy(
                                        hidden[
                                            bx * BLOCK_M : (bx + 1) * BLOCK_M,
                                            k_tile * BLOCK_K : (k_tile + 1) * BLOCK_K,
                                        ],
                                        A1[s, :, :],
                                        barrier=full1[s],
                                    )
                                    T.tma_copy(
                                        weight[
                                            local_vocab_offset : local_vocab_offset + BLOCK_N,
                                            k_tile * BLOCK_K : (k_tile + 1) * BLOCK_K,
                                        ],
                                        B1[s, :, :],
                                        barrier=full1[s],
                                    )
                                    T.mbarrier_arrive(full1[s])
            elif tx < 128:
                with T.ws(0):
                    if use_small_k and HAS_LOGPROBS_GRAD:
                        T.mbarrier_wait_parity(label_ready[0], 0)
                    run_consumer_wg(
                        0,
                        labels,
                        bias,
                        max_logits,
                        sum_exp,
                        mean_logits,
                        grad_logprobs,
                        grad_logprobs_sum,
                        grad_entropy,
                        inv_temperature,
                        inv_softcap,
                        softcap,
                        vocab_offset,
                        dlogits,
                        A0,
                        B0,
                        dlogits_s0,
                        dlogits_fp32_s0,
                        bias_s0,
                        label_col_s,
                        grad_lp_s,
                        any_hit_s,
                        full0,
                        empty0,
                        turn0,
                        turn1,
                        bx,
                        by,
                    )
            else:
                if use_wg1:
                    with T.ws(1):
                        if use_small_k and HAS_LOGPROBS_GRAD:
                            T.mbarrier_wait_parity(label_ready[0], 0)
                        run_consumer_wg(
                            1,
                            labels,
                            bias,
                            max_logits,
                            sum_exp,
                            mean_logits,
                            grad_logprobs,
                            grad_logprobs_sum,
                            grad_entropy,
                            inv_temperature,
                            inv_softcap,
                            softcap,
                            vocab_offset,
                            dlogits,
                            A1,
                            B1,
                            dlogits_s1,
                            dlogits_fp32_s1,
                            bias_s1,
                            label_col_s,
                            grad_lp_s,
                            any_hit_s,
                            full1,
                            empty1,
                            turn1,
                            turn0,
                            bx,
                            by,
                        )

    return linear_cross_entropy_bwd_dlogits_sm90_kernel


@tilelang.jit
def linear_cross_entropy_bwd_dlogits(
    N: int,
    K: int,
    topk: int,
    VOCAB_CHUNK: int,
    HAS_LOGPROBS_GRAD: bool,
    HAS_ENTROPY_GRAD: bool,
    dtype=T.bfloat16,
    BLOCK_M=64,
    BLOCK_N=128,
    BLOCK_K=64,
    num_threads=128,
    num_stages=2,
    min_blocks_per_sm=1,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
):
    """Recompute one vocabulary chunk and produce its dlogits (generic CUDA fallback)."""
    assert VOCAB_CHUNK % BLOCK_N == 0
    M = T.dynamic("M")
    use_small_k = topk <= 8
    num_edges = (N + BLOCK_N - 1) // BLOCK_N + 1
    label_shape = [M, topk] if use_small_k else [T.ceildiv(M, BLOCK_M), num_edges + BLOCK_M * topk]
    label_dtype = T.int64 if use_small_k or not _use_int32_query_index(N, topk, BLOCK_M, BLOCK_N) else T.int32
    bias_size = N if HAS_BIAS else 1

    @T.prim_func
    def linear_cross_entropy_bwd_dlogits_kernel(
        hidden: T.Tensor([M, K], dtype),
        weight: T.Tensor([N, K], dtype),
        labels: T.Tensor(label_shape, label_dtype),
        bias: T.Tensor([bias_size], T.float32),
        max_logits: T.Tensor([M], T.float32),
        sum_exp: T.Tensor([M], T.float32),
        mean_logits: T.Tensor([M], T.float32),
        grad_logprobs: T.Tensor([M, topk], T.float32),
        grad_logprobs_sum: T.Tensor([M], T.float32),
        grad_entropy: T.Tensor([M], T.float32),
        inv_temperature: T.float32,
        inv_softcap: T.float32,
        softcap: T.float32,
        vocab_start: T.int32,
        vocab_offset: T.int32,
        dlogits: T.Tensor([M, VOCAB_CHUNK], dtype),
    ):
        with T.Kernel(
            T.ceildiv(M, BLOCK_M),
            T.min(T.ceildiv(VOCAB_CHUNK, BLOCK_N), T.ceildiv(N - vocab_offset, BLOCK_N)),
            threads=num_threads,
        ) as (bx, by):
            T.annotate_min_blocks_per_sm(min_blocks_per_sm)
            hidden_shared = T.alloc_shared([BLOCK_M, BLOCK_K], dtype)
            weight_shared = T.alloc_shared([BLOCK_N, BLOCK_K], dtype)
            buf = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)

            if not use_small_k and HAS_LOGPROBS_GRAD:
                dlogits_fp32_s = T.alloc_shared([BLOCK_M, BLOCK_N], T.float32)

            max_s = T.alloc_shared([BLOCK_M], T.float32)
            inv_sum_s = T.alloc_shared([BLOCK_M], T.float32)
            mean_s = T.alloc_shared([BLOCK_M], T.float32)
            grad_ent_s = T.alloc_shared([BLOCK_M], T.float32)
            grad_lp_sum_s = T.alloc_shared([BLOCK_M], T.float32)
            if HAS_BIAS:
                bias_s = T.alloc_shared([BLOCK_N], T.float32)
            if use_small_k and HAS_LOGPROBS_GRAD:
                label_col_s = T.alloc_shared([BLOCK_M, topk], T.int64)
                grad_lp_s = T.alloc_shared([BLOCK_M, topk], T.float32)

            local_vocab_offset = vocab_offset + by * BLOCK_N
            tile_global_vocab = vocab_start + local_vocab_offset

            T.clear(buf)
            for k_tile in T.Pipelined(T.ceildiv(K, BLOCK_K), num_stages=num_stages):
                for i, k in T.Parallel(BLOCK_M, BLOCK_K):
                    hidden_shared[i, k] = T.if_then_else(
                        (bx * BLOCK_M + i < M) & (k_tile * BLOCK_K + k < K),
                        hidden[bx * BLOCK_M + i, k_tile * BLOCK_K + k],
                        0,
                    )
                for j, k in T.Parallel(BLOCK_N, BLOCK_K):
                    weight_shared[j, k] = T.if_then_else(
                        (local_vocab_offset + j < N) & (k_tile * BLOCK_K + k < K),
                        weight[local_vocab_offset + j, k_tile * BLOCK_K + k],
                        0,
                    )
                T.gemm(hidden_shared, weight_shared, buf, transpose_B=True)

            for i in T.Parallel(BLOCK_M):
                row = bx * BLOCK_M + i
                max_s[i] = T.if_then_else(row < M, max_logits[row], 0.0)
                inv_sum_s[i] = T.if_then_else(row < M, 1.0 / sum_exp[row], 0.0)
                if HAS_LOGPROBS_GRAD and not use_small_k:
                    grad_lp_sum_s[i] = T.if_then_else(row < M, grad_logprobs_sum[row], 0.0)
                else:
                    grad_lp_sum_s[i] = 0.0
                if HAS_ENTROPY_GRAD:
                    mean_s[i] = T.if_then_else(row < M, mean_logits[row], 0.0)
                    grad_ent_s[i] = T.if_then_else(row < M, grad_entropy[row], 0.0)
                else:
                    mean_s[i] = 0.0
                    grad_ent_s[i] = 0.0

            if HAS_BIAS:
                for j in T.Parallel(BLOCK_N):
                    bias_s[j] = T.if_then_else(local_vocab_offset + j < N, bias[local_vocab_offset + j], 0.0)

            if use_small_k and HAS_LOGPROBS_GRAD:
                for i, idx in T.Parallel(BLOCK_M, topk):
                    row = bx * BLOCK_M + i
                    label_col_s[i, idx] = T.if_then_else(row < M, labels[row, idx] - tile_global_vocab, -1)
                    grad_lp_s[i, idx] = T.if_then_else(row < M, grad_logprobs[row, idx], 0.0)
                for i in T.Parallel(BLOCK_M):
                    acc = T.alloc_var(T.float32, init=0.0)
                    for idx in T.unroll(topk):
                        acc += grad_lp_s[i, idx]
                    grad_lp_sum_s[i] = acc

            if use_small_k or not HAS_LOGPROBS_GRAD:
                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    row = bx * BLOCK_M + i
                    local_vocab_id = local_vocab_offset + j
                    chunk_vocab_id = by * BLOCK_N + j
                    is_valid = (row < M) & (local_vocab_id < N)
                    raw_logit = buf[i, j] + bias_s[j] if HAS_BIAS else buf[i, j]
                    if HAS_SOFTCAP:
                        tanh_val = T.alloc_var(T.float32, init=T.tanh(raw_logit * inv_softcap))
                        logit = tanh_val * (softcap * inv_temperature)
                        dlogit_scale = (1.0 - tanh_val * tanh_val) * inv_temperature
                    else:
                        logit = raw_logit * inv_temperature
                        dlogit_scale = inv_temperature
                    prob = T.if_then_else(is_valid, T.exp(logit - max_s[i]) * inv_sum_s[i], 0.0)
                    grad = T.alloc_var(T.float32, init=-grad_lp_sum_s[i] * prob)
                    if HAS_ENTROPY_GRAD:
                        grad -= grad_ent_s[i] * prob * (logit - mean_s[i])
                    if use_small_k and HAS_LOGPROBS_GRAD:
                        for idx in T.unroll(topk):
                            if j == label_col_s[i, idx]:
                                grad += grad_lp_s[i, idx]
                    if row < M:
                        dlogits[row, chunk_vocab_id] = T.if_then_else(
                            is_valid,
                            T.cast(grad * dlogit_scale, dtype),
                            0,
                        )
            else:
                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    row = bx * BLOCK_M + i
                    local_vocab_id = local_vocab_offset + j
                    is_valid = (row < M) & (local_vocab_id < N)
                    raw_logit = buf[i, j] + bias_s[j] if HAS_BIAS else buf[i, j]
                    if HAS_SOFTCAP:
                        tanh_val = T.alloc_var(T.float32, init=T.tanh(raw_logit * inv_softcap))
                        logit = tanh_val * (softcap * inv_temperature)
                        buf[i, j] = 1.0 - tanh_val * tanh_val
                    else:
                        logit = raw_logit * inv_temperature
                    prob = T.if_then_else(is_valid, T.exp(logit - max_s[i]) * inv_sum_s[i], 0.0)
                    grad = T.alloc_var(T.float32, init=-grad_lp_sum_s[i] * prob)
                    if HAS_ENTROPY_GRAD:
                        grad -= grad_ent_s[i] * prob * (logit - mean_s[i])
                    if HAS_SOFTCAP:
                        dlogits_fp32_s[i, j] = T.if_then_else(is_valid, grad, 0.0)
                    else:
                        # Write to buf first so max_s/inv_sum_s/mean_s/grad_*_s die before
                        # dlogits_fp32_s becomes live, letting dlogits_fp32_s alias them at
                        # offset 0 (32 KB total smem -> 3 CTAs/SM on SM120 instead of 2).
                        buf[i, j] = T.if_then_else(is_valid, grad, 0.0)

                if not HAS_SOFTCAP:
                    T.copy(buf, dlogits_fp32_s)

                if local_vocab_offset < N:
                    tile = local_vocab_offset // BLOCK_N
                    begin = T.cast(labels[bx, tile], T.int32)
                    end = T.cast(labels[bx, tile + 1], T.int32)
                    if begin < end:
                        for step in T.Serial(T.ceildiv(end - begin, num_threads)):
                            for lane in T.Parallel(num_threads):
                                pos = begin + step * num_threads + lane
                                if pos < end:
                                    entry = labels[bx, pos]
                                    query = entry // BLOCK_N
                                    i = query // topk
                                    g = grad_logprobs[bx * BLOCK_M + i, query % topk]
                                    T.atomic_add(dlogits_fp32_s[i, entry % BLOCK_N], g)

                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    is_valid = (bx * BLOCK_M + i < M) & (local_vocab_offset + j < N)
                    dlogit_scale = buf[i, j] * inv_temperature if HAS_SOFTCAP else inv_temperature
                    if bx * BLOCK_M + i < M:
                        dlogits[bx * BLOCK_M + i, by * BLOCK_N + j] = T.if_then_else(
                            is_valid,
                            T.cast(dlogits_fp32_s[i, j] * dlogit_scale, dtype),
                            0,
                        )

    return linear_cross_entropy_bwd_dlogits_kernel
