# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ascend NPU TileLang kernels for FP8 E4M3 block quantization."""

from functools import lru_cache
from typing import Literal

import tilelang
import tilelang.ascend.language as T
import torch

tilelang.set_log_level("WARNING")

__all__ = [
    "block_quant_kernel",
    "grouped_block_fake_quant_kernel",
    "grouped_block_quant_kernel",
    "grouped_row_fake_quant_kernel",
    "grouped_row_quant_kernel",
    "row_quant_kernel",
]

_FP8 = "float8_e4m3fn"
_E8M0 = "float8_e8m0fnu"
_FP32 = "float32"
_UINT8 = "uint8"
_UINT32 = "uint32"
_FP8_MAX = 448.0
_MIN_AMAX = 1e-4
_ROW_UB_BUDGET_BYTES = 32768
_BLOCK_UB_BUDGET_BYTES = 98304
ScaleFormat = Literal["e8m0", "ue8m0"]


@lru_cache(maxsize=16)
def _device_vector_cores(device_idx: int) -> int:
    props = torch.npu.get_device_properties(device_idx)
    return getattr(props, "vector_core_num", 2 * props.cube_core_num)


def _num_vector_cores() -> int:
    return _device_vector_cores(torch.npu.current_device())


def _dtype_bytes(dtype: str) -> int:
    if dtype == _FP32:
        return 4
    if dtype in ("bfloat16", "float16"):
        return 2
    return 1


def _select_row_tile_groups(block_cols: int, in_bytes: int, out_bytes: int, in_place: bool) -> tuple[int, bool]:
    """Select how many 1D row-blocks fit per UB tile and whether DMA fast path is eligible."""
    per_group_bytes = block_cols * (in_bytes if in_place else (in_bytes + out_bytes))
    max_groups = _ROW_UB_BUDGET_BYTES // max(1, per_group_bytes)
    if max_groups < 1:
        return 32, False
    # Round down to a power of two in [1, 128].
    block_groups = 128
    while block_groups > max_groups and block_groups > 1:
        block_groups //= 2
    dma_aligned = ((block_groups * block_cols * in_bytes) % 32 == 0) and (
        (block_groups * block_cols * out_bytes) % 32 == 0
    )
    return block_groups, dma_aligned


def _fp8_scale_and_e8m0(amax, use_e8m0_scale: bool, scale_divisor: float = _FP8_MAX):
    """Match DeepSeek-V4's FP8 scale recipe and return (fp32_scale, e8m0_byte)."""
    raw_scale = T.max(amax, _MIN_AMAX) * (1.0 / scale_divisor)
    if use_e8m0_scale:
        bits = T.reinterpret(raw_scale, _UINT32)
        exponent = (bits >> 23) & 0xFF
        mantissa = bits & ((1 << 23) - 1)
        e8m0 = exponent + T.if_then_else(mantissa != 0, 1, 0)
        scale = T.reinterpret(e8m0 << 23, _FP32)
        return scale, T.Cast(_UINT8, e8m0)
    return raw_scale, T.Cast(_UINT8, 0)


@tilelang.jit(target="ascend")
def _build_row_quant_kernel(
    cols: int,
    block_cols: int,
    in_dtype: str,
    scale_dtype: str,
    use_e8m0_scale: bool,
    dequant: bool,
    num_cores: int,
    scale_divisor: float = _FP8_MAX,
):
    """Compile and cache row-wise FP8 quantization on Ascend vector cores."""
    rows = T.dynamic("rows")
    scale_cols = cols // block_cols
    is_e8m0 = scale_dtype == _E8M0
    out_dtype = in_dtype if dequant else _FP8
    y_buf_dtype = in_dtype if dequant else _UINT8
    s_buf_dtype = _UINT8 if is_e8m0 else _FP32
    in_bytes = _dtype_bytes(in_dtype)
    out_bytes = _dtype_bytes(out_dtype)
    s_bytes = 1 if is_e8m0 else 4
    block_groups, use_fast_dma = _select_row_tile_groups(block_cols, in_bytes, out_bytes, in_place=dequant)
    s_dma_aligned = use_fast_dma and ((block_groups * s_bytes) % 32 == 0)
    threads = max(32, block_groups)

    @T.prim_func
    def row_quant(
        X: T.Tensor[(rows, cols), in_dtype],
        Y: T.Tensor[(rows, cols), out_dtype],
        S: T.Tensor[(rows, scale_cols), scale_dtype],
    ):
        total_groups = rows * scale_cols
        with T.Kernel(num_cores) as core_id:
            if not dequant:
                y_u8 = T.view(Y, (rows, cols), dtype=_UINT8)
            if is_e8m0:
                s_u8 = T.view(S, (rows, scale_cols), dtype=_UINT8)
            if use_fast_dma:
                x_1d = T.view(X, (total_groups * block_cols,), dtype=in_dtype)
                y_1d = T.view(Y, (total_groups * block_cols,), dtype=y_buf_dtype)
                s_1d = T.view(S, (total_groups,), dtype=s_buf_dtype)

                x_ub = T.alloc_shared((block_groups, block_cols), in_dtype)
                x_ub_1d = T.view(x_ub, (block_groups * block_cols,), dtype=in_dtype)
                if not dequant:
                    y_ub = T.alloc_shared((block_groups, block_cols), y_buf_dtype)
                    y_ub_1d = T.view(y_ub, (block_groups * block_cols,), dtype=y_buf_dtype)
                if s_dma_aligned:
                    s_ub = T.alloc_shared((block_groups,), s_buf_dtype)

            for tile_idx in T.Persistent([T.ceildiv(total_groups, block_groups)], num_cores, core_id):
                g_base = tile_idx * block_groups
                if use_fast_dma and (g_base + block_groups <= total_groups):
                    elem_off = g_base * block_cols
                    T.copy(x_1d[elem_off : elem_off + block_groups * block_cols], x_ub_1d)
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(threads):
                            if i < block_groups:
                                amax = T.alloc_var(_FP32, init=0.0)
                                for j in range(block_cols):
                                    amax = T.max(amax, T.abs(T.Cast(_FP32, x_ub[i, j])))
                                scale, e8m0 = _fp8_scale_and_e8m0(amax, use_e8m0_scale, scale_divisor)
                                s_val = e8m0 if is_e8m0 else scale
                                if s_dma_aligned:
                                    s_ub[i] = s_val
                                else:
                                    s_1d[g_base + i] = s_val
                                for j in range(block_cols):
                                    q = T.Cast(
                                        _FP8,
                                        T.clamp(T.Cast(_FP32, x_ub[i, j]) / scale, -_FP8_MAX, _FP8_MAX),
                                    )
                                    if dequant:
                                        x_ub[i, j] = T.Cast(out_dtype, T.Cast(_FP32, q) * scale)
                                    else:
                                        y_ub[i, j] = T.reinterpret(q, _UINT8)
                    if dequant:
                        T.copy(x_ub_1d, y_1d[elem_off : elem_off + block_groups * block_cols])
                    else:
                        T.copy(y_ub_1d, y_1d[elem_off : elem_off + block_groups * block_cols])
                    if s_dma_aligned:
                        T.copy(s_ub, s_1d[g_base : g_base + block_groups])
                else:
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(threads):
                            if i < block_groups:
                                g = g_base + i
                                if g < total_groups:
                                    row = g // scale_cols
                                    col_group = g % scale_cols
                                    col_base = col_group * block_cols
                                    amax = T.alloc_var(_FP32, init=0.0)
                                    for j in range(block_cols):
                                        amax = T.max(amax, T.abs(T.Cast(_FP32, X[row, col_base + j])))
                                    scale, e8m0 = _fp8_scale_and_e8m0(amax, use_e8m0_scale, scale_divisor)
                                    if is_e8m0:
                                        s_u8[row, col_group] = e8m0
                                    else:
                                        S[row, col_group] = scale
                                    for j in range(block_cols):
                                        q = T.Cast(
                                            _FP8,
                                            T.clamp(
                                                T.Cast(_FP32, X[row, col_base + j]) / scale,
                                                -_FP8_MAX,
                                                _FP8_MAX,
                                            ),
                                        )
                                        if dequant:
                                            Y[row, col_base + j] = T.Cast(out_dtype, T.Cast(_FP32, q) * scale)
                                        else:
                                            y_u8[row, col_base + j] = T.reinterpret(q, _UINT8)

    return row_quant


def row_quant_kernel(
    cols: int,
    block_cols: int,
    in_dtype: str,
    scale_dtype: str,
    scale_fmt: ScaleFormat | None,
    dequant: bool,
    scale_divisor: float = _FP8_MAX,
):
    """Return a callable executing Ascend row-wise FP8 quantization."""
    return _build_row_quant_kernel(
        cols, block_cols, in_dtype, scale_dtype, scale_fmt is not None, dequant, _num_vector_cores(), scale_divisor
    )


@tilelang.jit(target="ascend")
def _build_block_quant_kernel(
    cols: int,
    block_rows: int,
    block_cols: int,
    in_dtype: str,
    scale_dtype: str,
    use_e8m0_scale: bool,
    dequant: bool,
    num_cores: int,
    scale_divisor: float = _FP8_MAX,
):
    """Compile and cache 2D block FP8 quantization on Ascend vector cores."""
    rows = T.dynamic("rows")
    scale_rows = rows // block_rows
    scale_cols = cols // block_cols
    is_e8m0 = scale_dtype == _E8M0
    out_dtype = in_dtype if dequant else _FP8
    in_bytes = _dtype_bytes(in_dtype)
    out_bytes = _dtype_bytes(out_dtype)
    ub_bytes = block_rows * block_cols * (in_bytes if dequant else (in_bytes + out_bytes))
    use_ub = (
        (ub_bytes <= _BLOCK_UB_BUDGET_BYTES)
        and ((block_cols * in_bytes) % 32 == 0)
        and ((block_cols * out_bytes) % 32 == 0)
    )
    threads = 128
    block_elems = block_rows * block_cols

    @T.prim_func
    def block_quant(
        X: T.Tensor[(rows, cols), in_dtype],
        Y: T.Tensor[(rows, cols), out_dtype],
        S: T.Tensor[(scale_rows, scale_cols), scale_dtype],
    ):
        with T.Kernel(num_cores) as core_id:
            if use_ub:
                x_ub = T.alloc_shared((block_rows, block_cols), in_dtype)
                if not dequant:
                    y_ub = T.alloc_shared((block_rows, block_cols), out_dtype)
            elif not dequant:
                y_u8 = T.view(Y, (rows, cols), dtype=_UINT8)
            scale_ub = T.alloc_shared((1,), _FP32)
            if is_e8m0:
                s_u8 = T.view(S, (scale_rows, scale_cols), dtype=_UINT8)
                e8m0_ub = T.alloc_shared((1,), _UINT8)

            for pid_m, pid_n in T.Persistent([scale_rows, scale_cols], num_cores, core_id):
                row_base = pid_m * block_rows
                col_base = pid_n * block_cols
                if use_ub:
                    T.copy(
                        X[row_base : row_base + block_rows, col_base : col_base + block_cols],
                        x_ub,
                    )
                    with T.SimtVF(threads=threads):
                        acc = T.alloc_reducer((1,), _FP32, op="max")
                        T.reducer_init(acc)
                        for i, j in T.Parallel(block_rows, block_cols):
                            T.reducer_update(acc[0], T.abs(T.Cast(_FP32, x_ub[i, j])))
                        amax_frag = T.alloc_fragment((1,), _FP32)
                        T.finalize_reducer(acc, amax_frag)
                        if T.get_thread_binding() == 0:
                            scale, e8m0 = _fp8_scale_and_e8m0(amax_frag[0], use_e8m0_scale, scale_divisor)
                            scale_ub[0] = scale
                            if is_e8m0:
                                e8m0_ub[0] = e8m0
                        for i, j in T.Parallel(block_rows, block_cols):
                            sc = scale_ub[0]
                            q = T.Cast(_FP8, T.clamp(T.Cast(_FP32, x_ub[i, j]) / sc, -_FP8_MAX, _FP8_MAX))
                            if dequant:
                                x_ub[i, j] = T.Cast(out_dtype, T.Cast(_FP32, q) * sc)
                            else:
                                y_ub[i, j] = q
                    if dequant:
                        T.copy(
                            x_ub,
                            Y[row_base : row_base + block_rows, col_base : col_base + block_cols],
                        )
                    else:
                        T.copy(
                            y_ub,
                            Y[row_base : row_base + block_rows, col_base : col_base + block_cols],
                        )
                else:
                    with T.SimtVF(threads=threads):
                        acc = T.alloc_reducer((1,), _FP32, op="max")
                        T.reducer_init(acc)
                        for i, j in T.Parallel(block_rows, block_cols):
                            T.reducer_update(acc[0], T.abs(T.Cast(_FP32, X[row_base + i, col_base + j])))
                        amax_frag = T.alloc_fragment((1,), _FP32)
                        T.finalize_reducer(acc, amax_frag)
                        if T.get_thread_binding() == 0:
                            scale, e8m0 = _fp8_scale_and_e8m0(amax_frag[0], use_e8m0_scale, scale_divisor)
                            scale_ub[0] = scale
                            if is_e8m0:
                                e8m0_ub[0] = e8m0
                        for tid in T.Parallel(threads):
                            sc = scale_ub[0]
                            for step in range((block_elems + threads - 1) // threads):
                                idx = tid + step * threads
                                if idx < block_elems:
                                    i = idx // block_cols
                                    j = idx % block_cols
                                    q = T.Cast(
                                        _FP8,
                                        T.clamp(
                                            T.Cast(_FP32, X[row_base + i, col_base + j]) / sc,
                                            -_FP8_MAX,
                                            _FP8_MAX,
                                        ),
                                    )
                                    if dequant:
                                        Y[row_base + i, col_base + j] = T.Cast(out_dtype, T.Cast(_FP32, q) * sc)
                                    else:
                                        y_u8[row_base + i, col_base + j] = T.reinterpret(q, _UINT8)

                if is_e8m0:
                    s_u8[pid_m, pid_n] = e8m0_ub[0]
                else:
                    S[pid_m, pid_n] = scale_ub[0]

    return block_quant


def block_quant_kernel(
    cols: int,
    block_rows: int,
    block_cols: int,
    in_dtype: str,
    scale_dtype: str,
    scale_fmt: ScaleFormat | None,
    dequant: bool,
    scale_divisor: float = _FP8_MAX,
):
    """Return a callable executing Ascend 2D block FP8 quantization."""
    return _build_block_quant_kernel(
        cols,
        block_rows,
        block_cols,
        in_dtype,
        scale_dtype,
        scale_fmt is not None,
        dequant,
        _num_vector_cores(),
        scale_divisor,
    )


@tilelang.jit(target="ascend")
def _build_grouped_row_fake_quant_kernel(
    num_groups: int,
    rows: int,
    cols: int,
    block_cols: int,
    in_dtype: str,
    use_e8m0_scale: bool,
    num_cores: int,
):
    """Compile and cache row-wise QDQ over expert matrices on Ascend."""
    scale_cols = cols // block_cols
    groups_per_expert = rows * scale_cols
    in_bytes = _dtype_bytes(in_dtype)
    block_groups, use_fast_dma = _select_row_tile_groups(block_cols, in_bytes, in_bytes, in_place=True)
    threads = max(32, block_groups)
    num_tiles = (groups_per_expert + block_groups - 1) // block_groups

    @T.prim_func
    def grouped_row_fake_quant(
        X_ptrs: T.Tensor[(num_groups,), T.ptr],
        Y: T.Tensor[(num_groups, rows, cols), in_dtype],
    ):
        with T.Kernel(num_cores) as core_id:
            if use_fast_dma:
                y_2d = T.view(Y, (num_groups, groups_per_expert * block_cols), dtype=in_dtype)
                x_ub = T.alloc_shared((block_groups, block_cols), in_dtype)
                x_ub_1d = T.view(x_ub, (block_groups * block_cols,), dtype=in_dtype)

            for pid_g, tile_idx in T.Persistent([num_groups, num_tiles], num_cores, core_id):
                g_base = tile_idx * block_groups
                if use_fast_dma and (g_base + block_groups <= groups_per_expert):
                    X_1d = T.make_tensor(X_ptrs[pid_g], (groups_per_expert * block_cols,), in_dtype)
                    elem_off = g_base * block_cols
                    T.copy(X_1d[elem_off : elem_off + block_groups * block_cols], x_ub_1d)
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(threads):
                            if i < block_groups:
                                amax = T.alloc_var(_FP32, init=0.0)
                                for j in range(block_cols):
                                    amax = T.max(amax, T.abs(T.Cast(_FP32, x_ub[i, j])))
                                scale, _ = _fp8_scale_and_e8m0(amax, use_e8m0_scale)
                                for j in range(block_cols):
                                    q = T.Cast(
                                        _FP8,
                                        T.clamp(T.Cast(_FP32, x_ub[i, j]) / scale, -_FP8_MAX, _FP8_MAX),
                                    )
                                    x_ub[i, j] = T.Cast(in_dtype, T.Cast(_FP32, q) * scale)
                    T.copy(x_ub_1d, y_2d[pid_g, elem_off : elem_off + block_groups * block_cols])
                else:
                    X = T.make_tensor(X_ptrs[pid_g], (rows, cols), in_dtype)
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(threads):
                            if i < block_groups:
                                g = g_base + i
                                if g < groups_per_expert:
                                    row = g // scale_cols
                                    col_base = (g % scale_cols) * block_cols
                                    amax = T.alloc_var(_FP32, init=0.0)
                                    for j in range(block_cols):
                                        amax = T.max(amax, T.abs(T.Cast(_FP32, X[row, col_base + j])))
                                    scale, _ = _fp8_scale_and_e8m0(amax, use_e8m0_scale)
                                    for j in range(block_cols):
                                        q = T.Cast(
                                            _FP8,
                                            T.clamp(
                                                T.Cast(_FP32, X[row, col_base + j]) / scale,
                                                -_FP8_MAX,
                                                _FP8_MAX,
                                            ),
                                        )
                                        Y[pid_g, row, col_base + j] = T.Cast(in_dtype, T.Cast(_FP32, q) * scale)

    return grouped_row_fake_quant


def grouped_row_fake_quant_kernel(
    num_groups: int,
    rows: int,
    cols: int,
    block_cols: int,
    in_dtype: str,
    scale_fmt: ScaleFormat | None,
):
    """Return a callable executing grouped row-wise QDQ on Ascend."""
    return _build_grouped_row_fake_quant_kernel(
        num_groups, rows, cols, block_cols, in_dtype, scale_fmt is not None, _num_vector_cores()
    )


@tilelang.jit(target="ascend")
def _build_grouped_block_fake_quant_kernel(
    num_groups: int,
    rows: int,
    cols: int,
    block_rows: int,
    block_cols: int,
    in_dtype: str,
    use_e8m0_scale: bool,
    num_cores: int,
):
    """Compile and cache 2D block QDQ over expert matrices on Ascend."""
    scale_rows = rows // block_rows
    scale_cols = cols // block_cols
    in_bytes = _dtype_bytes(in_dtype)
    use_ub = ((block_rows * block_cols * in_bytes) <= _BLOCK_UB_BUDGET_BYTES) and ((block_cols * in_bytes) % 32 == 0)
    threads = 128

    @T.prim_func
    def grouped_block_fake_quant(
        X_ptrs: T.Tensor[(num_groups,), T.ptr],
        Y: T.Tensor[(num_groups, rows, cols), in_dtype],
    ):
        with T.Kernel(num_cores) as core_id:
            if use_ub:
                x_ub = T.alloc_shared((block_rows, block_cols), in_dtype)
            scale_ub = T.alloc_shared((1,), _FP32)

            for pid_g, pid_m, pid_n in T.Persistent([num_groups, scale_rows, scale_cols], num_cores, core_id):
                X = T.make_tensor(X_ptrs[pid_g], (rows, cols), in_dtype)
                row_base = pid_m * block_rows
                col_base = pid_n * block_cols
                if use_ub:
                    T.copy(
                        X[row_base : row_base + block_rows, col_base : col_base + block_cols],
                        x_ub,
                    )
                    with T.SimtVF(threads=threads):
                        acc = T.alloc_reducer((1,), _FP32, op="max")
                        T.reducer_init(acc)
                        for i, j in T.Parallel(block_rows, block_cols):
                            T.reducer_update(acc[0], T.abs(T.Cast(_FP32, x_ub[i, j])))
                        amax_frag = T.alloc_fragment((1,), _FP32)
                        T.finalize_reducer(acc, amax_frag)
                        if T.get_thread_binding() == 0:
                            scale, _ = _fp8_scale_and_e8m0(amax_frag[0], use_e8m0_scale)
                            scale_ub[0] = scale
                        for i, j in T.Parallel(block_rows, block_cols):
                            sc = scale_ub[0]
                            q = T.Cast(_FP8, T.clamp(T.Cast(_FP32, x_ub[i, j]) / sc, -_FP8_MAX, _FP8_MAX))
                            x_ub[i, j] = T.Cast(in_dtype, T.Cast(_FP32, q) * sc)
                    T.copy(
                        x_ub,
                        Y[pid_g, row_base : row_base + block_rows, col_base : col_base + block_cols],
                    )
                else:
                    with T.SimtVF(threads=threads):
                        acc = T.alloc_reducer((1,), _FP32, op="max")
                        T.reducer_init(acc)
                        for i, j in T.Parallel(block_rows, block_cols):
                            T.reducer_update(acc[0], T.abs(T.Cast(_FP32, X[row_base + i, col_base + j])))
                        amax_frag = T.alloc_fragment((1,), _FP32)
                        T.finalize_reducer(acc, amax_frag)
                        if T.get_thread_binding() == 0:
                            scale, _ = _fp8_scale_and_e8m0(amax_frag[0], use_e8m0_scale)
                            scale_ub[0] = scale
                        for i, j in T.Parallel(block_rows, block_cols):
                            sc = scale_ub[0]
                            q = T.Cast(
                                _FP8,
                                T.clamp(
                                    T.Cast(_FP32, X[row_base + i, col_base + j]) / sc,
                                    -_FP8_MAX,
                                    _FP8_MAX,
                                ),
                            )
                            Y[pid_g, row_base + i, col_base + j] = T.Cast(in_dtype, T.Cast(_FP32, q) * sc)

    return grouped_block_fake_quant


def grouped_block_fake_quant_kernel(
    num_groups: int,
    rows: int,
    cols: int,
    block_rows: int,
    block_cols: int,
    in_dtype: str,
    scale_fmt: ScaleFormat | None,
):
    """Return a callable executing grouped 2D block QDQ on Ascend."""
    return _build_grouped_block_fake_quant_kernel(
        num_groups, rows, cols, block_rows, block_cols, in_dtype, scale_fmt is not None, _num_vector_cores()
    )


@tilelang.jit(target="ascend")
def _build_grouped_row_quant_kernel(
    cols: int,
    block_cols: int,
    in_dtype: str,
    scale_dtype: str,
    use_e8m0_scale: bool,
    dequant: bool,
    num_cores: int,
    scale_divisor: float = _FP8_MAX,
):
    """Compile and cache grouped row-wise FP8 quantization over independent 2D tensors on Ascend."""
    num_groups = T.dynamic("num_groups")
    rows = T.dynamic("rows")
    scale_cols = cols // block_cols
    is_e8m0 = scale_dtype == _E8M0
    out_dtype = in_dtype if dequant else _FP8
    y_buf_dtype = in_dtype if dequant else _UINT8
    s_buf_dtype = _UINT8 if is_e8m0 else _FP32
    in_bytes = _dtype_bytes(in_dtype)
    out_bytes = _dtype_bytes(out_dtype)
    s_bytes = 1 if is_e8m0 else 4
    block_groups, use_fast_dma = _select_row_tile_groups(block_cols, in_bytes, out_bytes, in_place=dequant)
    s_dma_aligned = use_fast_dma and ((block_groups * s_bytes) % 32 == 0)
    threads = max(32, block_groups)

    @T.prim_func
    def grouped_row_quant(
        X_ptrs: T.Tensor[(num_groups,), T.ptr],
        Y: T.Tensor[(num_groups, rows, cols), out_dtype],
        S: T.Tensor[(num_groups, rows, scale_cols), scale_dtype],
    ):
        groups_per_expert = rows * scale_cols
        num_tiles = T.ceildiv(groups_per_expert, block_groups)
        with T.Kernel(num_cores) as core_id:
            if not dequant:
                y_u8 = T.view(Y, (num_groups, rows, cols), dtype=_UINT8)
            if is_e8m0:
                s_u8 = T.view(S, (num_groups, rows, scale_cols), dtype=_UINT8)
            if use_fast_dma:
                y_2d = T.view(Y, (num_groups, groups_per_expert * block_cols), dtype=y_buf_dtype)
                s_2d = T.view(S, (num_groups, groups_per_expert), dtype=s_buf_dtype)
                x_ub = T.alloc_shared((block_groups, block_cols), in_dtype)
                x_ub_1d = T.view(x_ub, (block_groups * block_cols,), dtype=in_dtype)
                if not dequant:
                    y_ub = T.alloc_shared((block_groups, block_cols), y_buf_dtype)
                    y_ub_1d = T.view(y_ub, (block_groups * block_cols,), dtype=y_buf_dtype)
                if s_dma_aligned:
                    s_ub = T.alloc_shared((block_groups,), s_buf_dtype)

            for pid_g, tile_idx in T.Persistent([num_groups, num_tiles], num_cores, core_id):
                g_base = tile_idx * block_groups
                if use_fast_dma and (g_base + block_groups <= groups_per_expert):
                    X_1d = T.make_tensor(X_ptrs[pid_g], (groups_per_expert * block_cols,), in_dtype)
                    elem_off = g_base * block_cols
                    T.copy(X_1d[elem_off : elem_off + block_groups * block_cols], x_ub_1d)
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(threads):
                            if i < block_groups:
                                amax = T.alloc_var(_FP32, init=0.0)
                                for j in range(block_cols):
                                    amax = T.max(amax, T.abs(T.Cast(_FP32, x_ub[i, j])))
                                scale, e8m0 = _fp8_scale_and_e8m0(amax, use_e8m0_scale, scale_divisor)
                                s_val = e8m0 if is_e8m0 else scale
                                if s_dma_aligned:
                                    s_ub[i] = s_val
                                else:
                                    s_2d[pid_g, g_base + i] = s_val
                                for j in range(block_cols):
                                    q = T.Cast(
                                        _FP8,
                                        T.clamp(T.Cast(_FP32, x_ub[i, j]) / scale, -_FP8_MAX, _FP8_MAX),
                                    )
                                    if dequant:
                                        x_ub[i, j] = T.Cast(out_dtype, T.Cast(_FP32, q) * scale)
                                    else:
                                        y_ub[i, j] = T.reinterpret(q, _UINT8)
                    if dequant:
                        T.copy(x_ub_1d, y_2d[pid_g, elem_off : elem_off + block_groups * block_cols])
                    else:
                        T.copy(y_ub_1d, y_2d[pid_g, elem_off : elem_off + block_groups * block_cols])
                    if s_dma_aligned:
                        T.copy(s_ub, s_2d[pid_g, g_base : g_base + block_groups])
                else:
                    X = T.make_tensor(X_ptrs[pid_g], (rows, cols), in_dtype)
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(threads):
                            if i < block_groups:
                                g = g_base + i
                                if g < groups_per_expert:
                                    row = g // scale_cols
                                    col_group = g % scale_cols
                                    col_base = col_group * block_cols
                                    amax = T.alloc_var(_FP32, init=0.0)
                                    for j in range(block_cols):
                                        amax = T.max(amax, T.abs(T.Cast(_FP32, X[row, col_base + j])))
                                    scale, e8m0 = _fp8_scale_and_e8m0(amax, use_e8m0_scale, scale_divisor)
                                    if is_e8m0:
                                        s_u8[pid_g, row, col_group] = e8m0
                                    else:
                                        S[pid_g, row, col_group] = scale
                                    for j in range(block_cols):
                                        q = T.Cast(
                                            _FP8,
                                            T.clamp(
                                                T.Cast(_FP32, X[row, col_base + j]) / scale,
                                                -_FP8_MAX,
                                                _FP8_MAX,
                                            ),
                                        )
                                        if dequant:
                                            Y[pid_g, row, col_base + j] = T.Cast(out_dtype, T.Cast(_FP32, q) * scale)
                                        else:
                                            y_u8[pid_g, row, col_base + j] = T.reinterpret(q, _UINT8)

    return grouped_row_quant


def grouped_row_quant_kernel(
    cols: int,
    block_cols: int,
    in_dtype: str,
    scale_dtype: str,
    scale_fmt: ScaleFormat | None,
    dequant: bool,
    scale_divisor: float = _FP8_MAX,
):
    """Return a callable executing grouped Ascend row-wise FP8 quantization."""
    return _build_grouped_row_quant_kernel(
        cols, block_cols, in_dtype, scale_dtype, scale_fmt is not None, dequant, _num_vector_cores(), scale_divisor
    )


@tilelang.jit(target="ascend")
def _build_grouped_block_quant_kernel(
    cols: int,
    block_rows: int,
    block_cols: int,
    in_dtype: str,
    scale_dtype: str,
    use_e8m0_scale: bool,
    dequant: bool,
    num_cores: int,
    scale_divisor: float = _FP8_MAX,
):
    """Compile and cache grouped 2D block FP8 quantization over independent 2D tensors on Ascend."""
    num_groups = T.dynamic("num_groups")
    rows = T.dynamic("rows")
    scale_rows = rows // block_rows
    scale_cols = cols // block_cols
    is_e8m0 = scale_dtype == _E8M0
    out_dtype = in_dtype if dequant else _FP8
    in_bytes = _dtype_bytes(in_dtype)
    out_bytes = _dtype_bytes(out_dtype)
    ub_bytes = block_rows * block_cols * (in_bytes if dequant else (in_bytes + out_bytes))
    use_ub = (
        (ub_bytes <= _BLOCK_UB_BUDGET_BYTES)
        and ((block_cols * in_bytes) % 32 == 0)
        and ((block_cols * out_bytes) % 32 == 0)
    )
    threads = 128
    block_elems = block_rows * block_cols

    @T.prim_func
    def grouped_block_quant(
        X_ptrs: T.Tensor[(num_groups,), T.ptr],
        Y: T.Tensor[(num_groups, rows, cols), out_dtype],
        S: T.Tensor[(num_groups, scale_rows, scale_cols), scale_dtype],
    ):
        with T.Kernel(num_cores) as core_id:
            if use_ub:
                x_ub = T.alloc_shared((block_rows, block_cols), in_dtype)
                if not dequant:
                    y_ub = T.alloc_shared((block_rows, block_cols), out_dtype)
            elif not dequant:
                y_u8 = T.view(Y, (num_groups, rows, cols), dtype=_UINT8)
            scale_ub = T.alloc_shared((1,), _FP32)
            if is_e8m0:
                s_u8 = T.view(S, (num_groups, scale_rows, scale_cols), dtype=_UINT8)
                e8m0_ub = T.alloc_shared((1,), _UINT8)

            for pid_g, pid_m, pid_n in T.Persistent([num_groups, scale_rows, scale_cols], num_cores, core_id):
                X = T.make_tensor(X_ptrs[pid_g], (rows, cols), in_dtype)
                row_base = pid_m * block_rows
                col_base = pid_n * block_cols
                if use_ub:
                    T.copy(
                        X[row_base : row_base + block_rows, col_base : col_base + block_cols],
                        x_ub,
                    )
                    with T.SimtVF(threads=threads):
                        acc = T.alloc_reducer((1,), _FP32, op="max")
                        T.reducer_init(acc)
                        for i, j in T.Parallel(block_rows, block_cols):
                            T.reducer_update(acc[0], T.abs(T.Cast(_FP32, x_ub[i, j])))
                        amax_frag = T.alloc_fragment((1,), _FP32)
                        T.finalize_reducer(acc, amax_frag)
                        if T.get_thread_binding() == 0:
                            scale, e8m0 = _fp8_scale_and_e8m0(amax_frag[0], use_e8m0_scale, scale_divisor)
                            scale_ub[0] = scale
                            if is_e8m0:
                                e8m0_ub[0] = e8m0
                        for i, j in T.Parallel(block_rows, block_cols):
                            sc = scale_ub[0]
                            q = T.Cast(_FP8, T.clamp(T.Cast(_FP32, x_ub[i, j]) / sc, -_FP8_MAX, _FP8_MAX))
                            if dequant:
                                x_ub[i, j] = T.Cast(out_dtype, T.Cast(_FP32, q) * sc)
                            else:
                                y_ub[i, j] = q
                    if dequant:
                        T.copy(
                            x_ub,
                            Y[pid_g, row_base : row_base + block_rows, col_base : col_base + block_cols],
                        )
                    else:
                        T.copy(
                            y_ub,
                            Y[pid_g, row_base : row_base + block_rows, col_base : col_base + block_cols],
                        )
                else:
                    with T.SimtVF(threads=threads):
                        acc = T.alloc_reducer((1,), _FP32, op="max")
                        T.reducer_init(acc)
                        for i, j in T.Parallel(block_rows, block_cols):
                            T.reducer_update(acc[0], T.abs(T.Cast(_FP32, X[row_base + i, col_base + j])))
                        amax_frag = T.alloc_fragment((1,), _FP32)
                        T.finalize_reducer(acc, amax_frag)
                        if T.get_thread_binding() == 0:
                            scale, e8m0 = _fp8_scale_and_e8m0(amax_frag[0], use_e8m0_scale, scale_divisor)
                            scale_ub[0] = scale
                            if is_e8m0:
                                e8m0_ub[0] = e8m0
                        for tid in T.Parallel(threads):
                            sc = scale_ub[0]
                            for step in range((block_elems + threads - 1) // threads):
                                idx = tid + step * threads
                                if idx < block_elems:
                                    i = idx // block_cols
                                    j = idx % block_cols
                                    q = T.Cast(
                                        _FP8,
                                        T.clamp(
                                            T.Cast(_FP32, X[row_base + i, col_base + j]) / sc,
                                            -_FP8_MAX,
                                            _FP8_MAX,
                                        ),
                                    )
                                    if dequant:
                                        Y[pid_g, row_base + i, col_base + j] = T.Cast(out_dtype, T.Cast(_FP32, q) * sc)
                                    else:
                                        y_u8[pid_g, row_base + i, col_base + j] = T.reinterpret(q, _UINT8)

                if is_e8m0:
                    s_u8[pid_g, pid_m, pid_n] = e8m0_ub[0]
                else:
                    S[pid_g, pid_m, pid_n] = scale_ub[0]

    return grouped_block_quant


def grouped_block_quant_kernel(
    cols: int,
    block_rows: int,
    block_cols: int,
    in_dtype: str,
    scale_dtype: str,
    scale_fmt: ScaleFormat | None,
    dequant: bool,
    scale_divisor: float = _FP8_MAX,
):
    """Return a callable executing grouped Ascend 2D block FP8 quantization."""
    return _build_grouped_block_quant_kernel(
        cols,
        block_rows,
        block_cols,
        in_dtype,
        scale_dtype,
        scale_fmt is not None,
        dequant,
        _num_vector_cores(),
        scale_divisor,
    )
