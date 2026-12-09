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

"""Ascend NPU TileLang kernels for MXFP4 E2M1 row-wise quantization."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch

tilelang.set_log_level("WARNING")

__all__ = ["fp4_grouped_fake_quant_kernel", "fp4_quant_kernel"]

MXFP4_GROUP_SIZE = 32

_FP32 = "float32"
_UINT8 = "uint8"
_UINT32 = "uint32"
_FP4_MAX = 6.0
_MIN_AMAX = 6.0 * (2.0**-126)


@lru_cache(maxsize=16)
def _device_vector_cores(device_idx: int) -> int:
    props = torch.npu.get_device_properties(device_idx)
    return getattr(props, "vector_core_num", 2 * props.cube_core_num)


def _num_vector_cores() -> int:
    return _device_vector_cores(torch.npu.current_device())


def _mxfp4_scale_and_e8m0(amax):
    """Match DeepSeek-V4's FP4 UE8M0 scale recipe and return (fp32_scale, e8m0_byte)."""
    raw_scale = T.max(amax, _MIN_AMAX) * (1.0 / _FP4_MAX)
    bits = T.reinterpret(_UINT32, raw_scale)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & ((1 << 23) - 1)
    e8m0 = exponent + T.if_then_else(mantissa != 0, 1, 0)
    scale = T.reinterpret(_FP32, e8m0 << 23)
    return scale, T.Cast(_UINT8, e8m0)


def _encode_e2m1_code(value):
    """Encode an FP32 value clamped to [-6, 6] into a 4-bit E2M1 code (round-to-nearest-even)."""
    bits = T.reinterpret(_UINT32, value)
    sign_bit = (bits >> 31) << 3
    a = T.abs(value)
    mag = T.if_then_else(
        a <= 0.25,
        0,
        T.if_then_else(
            a < 0.75,
            1,
            T.if_then_else(
                a <= 1.25,
                2,
                T.if_then_else(
                    a < 1.75,
                    3,
                    T.if_then_else(
                        a <= 2.5,
                        4,
                        T.if_then_else(a < 3.5, 5, T.if_then_else(a <= 5.0, 6, 7)),
                    ),
                ),
            ),
        ),
    )
    return T.Cast(_UINT32, mag) | sign_bit


def _quant_dequant_e2m1(value):
    """Quantize-dequantize an FP32 value clamped to [-6, 6] onto the E2M1 grid (round-to-nearest-even)."""
    bits = T.reinterpret(_UINT32, value)
    is_neg = (bits >> 31) != 0
    a = T.abs(value)
    mag = T.if_then_else(
        a <= 0.25,
        0.0,
        T.if_then_else(
            a < 0.75,
            0.5,
            T.if_then_else(
                a <= 1.25,
                1.0,
                T.if_then_else(
                    a < 1.75,
                    1.5,
                    T.if_then_else(
                        a <= 2.5,
                        2.0,
                        T.if_then_else(a < 3.5, 3.0, T.if_then_else(a <= 5.0, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    return T.if_then_else(is_neg, -mag, mag)


def _build_fp4_quant_kernel(
    cols: int,
    in_dtype: str,
    dequant: bool,
):
    """Compile row-wise MXFP4 quantization on Ascend vector cores."""
    rows = T.dynamic("rows")
    num_col_groups = cols // MXFP4_GROUP_SIZE
    block_groups = 128
    num_cores = _num_vector_cores()
    packed_cols = cols // 2
    out_cols = cols if dequant else packed_cols
    out_group_cols = MXFP4_GROUP_SIZE if dequant else MXFP4_GROUP_SIZE // 2
    out_dtype = in_dtype if dequant else _UINT8

    @tilelang.jit(target="ascend")
    def kernel():
        @T.prim_func
        def fp4_quant(
            X: T.Tensor[(rows, cols), in_dtype],
            Y: T.Tensor[(rows, out_cols), out_dtype],
            S: T.Tensor[(rows, num_col_groups), _UINT8],
        ):
            total_groups = rows * num_col_groups
            with T.Kernel(num_cores) as core_id:
                x_1d = T.view(X, (total_groups * MXFP4_GROUP_SIZE,), dtype=in_dtype)
                y_1d = T.view(Y, (total_groups * out_group_cols,), dtype=out_dtype)
                s_1d = T.view(S, (total_groups,), dtype=_UINT8)

                x_ub = T.alloc_shared((block_groups, MXFP4_GROUP_SIZE), in_dtype)
                x_ub_1d = T.view(x_ub, (block_groups * MXFP4_GROUP_SIZE,), dtype=in_dtype)
                y_ub = T.alloc_shared((block_groups, out_group_cols), out_dtype)
                y_ub_1d = T.view(y_ub, (block_groups * out_group_cols,), dtype=out_dtype)
                s_ub = T.alloc_shared((block_groups,), _UINT8)

                for tile_idx in T.Persistent([T.ceildiv(total_groups, block_groups)], num_cores, core_id):
                    g_base = tile_idx * block_groups
                    if g_base + block_groups <= total_groups:
                        x_off = g_base * MXFP4_GROUP_SIZE
                        y_off = g_base * out_group_cols
                        T.copy(x_1d[x_off : x_off + block_groups * MXFP4_GROUP_SIZE], x_ub_1d)
                        with T.SimtVF(threads=block_groups):
                            for i in T.Parallel(block_groups):
                                amax = T.alloc_var(_FP32, init=0.0)
                                for j in range(MXFP4_GROUP_SIZE):
                                    amax = T.max(amax, T.abs(T.Cast(_FP32, x_ub[i, j])))
                                scale, e8m0 = _mxfp4_scale_and_e8m0(amax)
                                s_ub[i] = e8m0
                                if dequant:
                                    for j in range(MXFP4_GROUP_SIZE):
                                        v = T.clamp(T.Cast(_FP32, x_ub[i, j]) / scale, -_FP4_MAX, _FP4_MAX)
                                        y_ub[i, j] = T.Cast(out_dtype, _quant_dequant_e2m1(v) * scale)
                                else:
                                    for p in range(MXFP4_GROUP_SIZE // 2):
                                        v0 = T.clamp(T.Cast(_FP32, x_ub[i, 2 * p]) / scale, -_FP4_MAX, _FP4_MAX)
                                        v1 = T.clamp(T.Cast(_FP32, x_ub[i, 2 * p + 1]) / scale, -_FP4_MAX, _FP4_MAX)
                                        c0 = _encode_e2m1_code(v0)
                                        c1 = _encode_e2m1_code(v1)
                                        y_ub[i, p] = T.Cast(_UINT8, c0 | (c1 << 4))
                        T.copy(y_ub_1d, y_1d[y_off : y_off + block_groups * out_group_cols])
                        T.copy(s_ub, s_1d[g_base : g_base + block_groups])
                    else:
                        with T.SimtVF(threads=block_groups):
                            for i in T.Parallel(block_groups):
                                g = g_base + i
                                if g < total_groups:
                                    row = g // num_col_groups
                                    col_group = g % num_col_groups
                                    col_base = col_group * MXFP4_GROUP_SIZE
                                    amax = T.alloc_var(_FP32, init=0.0)
                                    for j in range(MXFP4_GROUP_SIZE):
                                        amax = T.max(amax, T.abs(T.Cast(_FP32, X[row, col_base + j])))
                                    scale, e8m0 = _mxfp4_scale_and_e8m0(amax)
                                    S[row, col_group] = e8m0
                                    if dequant:
                                        for j in range(MXFP4_GROUP_SIZE):
                                            v = T.clamp(
                                                T.Cast(_FP32, X[row, col_base + j]) / scale, -_FP4_MAX, _FP4_MAX
                                            )
                                            Y[row, col_base + j] = T.Cast(out_dtype, _quant_dequant_e2m1(v) * scale)
                                    else:
                                        pack_base = col_group * (MXFP4_GROUP_SIZE // 2)
                                        for p in range(MXFP4_GROUP_SIZE // 2):
                                            v0 = T.clamp(
                                                T.Cast(_FP32, X[row, col_base + 2 * p]) / scale,
                                                -_FP4_MAX,
                                                _FP4_MAX,
                                            )
                                            v1 = T.clamp(
                                                T.Cast(_FP32, X[row, col_base + 2 * p + 1]) / scale,
                                                -_FP4_MAX,
                                                _FP4_MAX,
                                            )
                                            c0 = _encode_e2m1_code(v0)
                                            c1 = _encode_e2m1_code(v1)
                                            Y[row, pack_base + p] = T.Cast(_UINT8, c0 | (c1 << 4))

        return fp4_quant

    return kernel()


def fp4_quant_kernel(
    cols: int,
    in_dtype: str,
    dequant: bool,
):
    """Return a callable executing Ascend row-wise MXFP4 quantization."""
    compiled = _build_fp4_quant_kernel(cols, in_dtype, dequant)

    def run(x: torch.Tensor, y: torch.Tensor, s: torch.Tensor) -> None:
        y_arg = y if dequant else y.view(torch.uint8)
        compiled(x, y_arg, s.view(torch.uint8))

    return run


def fp4_grouped_fake_quant_kernel(
    num_groups: int,
    rows: int,
    cols: int,
    in_dtype: str,
):
    """Compile MXFP4 QDQ over independently allocated expert matrices on Ascend."""
    num_col_groups = cols // MXFP4_GROUP_SIZE
    groups_per_expert = rows * num_col_groups
    block_groups = 128
    num_cores = _num_vector_cores()
    num_tiles = (groups_per_expert + block_groups - 1) // block_groups

    @tilelang.jit(target="ascend")
    def kernel():
        @T.prim_func
        def fp4_grouped_fake_quant(
            X_ptrs: T.Tensor[(num_groups,), T.ptr],
            Y: T.Tensor[(num_groups, rows, cols), in_dtype],
        ):
            with T.Kernel(num_cores) as core_id:
                y_2d = T.view(Y, (num_groups, groups_per_expert * MXFP4_GROUP_SIZE), dtype=in_dtype)
                x_ub = T.alloc_shared((block_groups, MXFP4_GROUP_SIZE), in_dtype)
                x_ub_1d = T.view(x_ub, (block_groups * MXFP4_GROUP_SIZE,), dtype=in_dtype)

                for pid_g, tile_idx in T.Persistent([num_groups, num_tiles], num_cores, core_id):
                    g_base = tile_idx * block_groups
                    if g_base + block_groups <= groups_per_expert:
                        X_1d = T.make_tensor(X_ptrs[pid_g], (groups_per_expert * MXFP4_GROUP_SIZE,), in_dtype)
                        elem_off = g_base * MXFP4_GROUP_SIZE
                        T.copy(X_1d[elem_off : elem_off + block_groups * MXFP4_GROUP_SIZE], x_ub_1d)
                        with T.SimtVF(threads=block_groups):
                            for i in T.Parallel(block_groups):
                                amax = T.alloc_var(_FP32, init=0.0)
                                for j in range(MXFP4_GROUP_SIZE):
                                    amax = T.max(amax, T.abs(T.Cast(_FP32, x_ub[i, j])))
                                scale, _ = _mxfp4_scale_and_e8m0(amax)
                                for j in range(MXFP4_GROUP_SIZE):
                                    v = T.clamp(T.Cast(_FP32, x_ub[i, j]) / scale, -_FP4_MAX, _FP4_MAX)
                                    x_ub[i, j] = T.Cast(in_dtype, _quant_dequant_e2m1(v) * scale)
                        T.copy(x_ub_1d, y_2d[pid_g, elem_off : elem_off + block_groups * MXFP4_GROUP_SIZE])
                    else:
                        X = T.make_tensor(X_ptrs[pid_g], (rows, cols), in_dtype)
                        with T.SimtVF(threads=block_groups):
                            for i in T.Parallel(block_groups):
                                g = g_base + i
                                if g < groups_per_expert:
                                    row = g // num_col_groups
                                    col_base = (g % num_col_groups) * MXFP4_GROUP_SIZE
                                    amax = T.alloc_var(_FP32, init=0.0)
                                    for j in range(MXFP4_GROUP_SIZE):
                                        amax = T.max(amax, T.abs(T.Cast(_FP32, X[row, col_base + j])))
                                    scale, _ = _mxfp4_scale_and_e8m0(amax)
                                    for j in range(MXFP4_GROUP_SIZE):
                                        v = T.clamp(T.Cast(_FP32, X[row, col_base + j]) / scale, -_FP4_MAX, _FP4_MAX)
                                        Y[pid_g, row, col_base + j] = T.Cast(in_dtype, _quant_dequant_e2m1(v) * scale)

        return fp4_grouped_fake_quant

    return kernel()
