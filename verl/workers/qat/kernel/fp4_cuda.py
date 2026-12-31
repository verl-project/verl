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

"""CUDA TileLang kernels for MXFP4 E2M1 row-wise quantization."""

import tilelang
import tilelang.language as T

tilelang.set_log_level("WARNING")
pass_configs = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
}

__all__ = ["fp4_grouped_fake_quant_kernel", "fp4_grouped_quant_kernel", "fp4_quant_kernel"]

MXFP4_GROUP_SIZE = 32

_FP4 = "float4_e2m1fn"
_E8M0 = "float8_e8m0fnu"
_FP32 = "float32"


def _round_up_to_power_of_two(value):
    """Round a positive FP32 value upward to the nearest power of two."""
    bits = T.reinterpret(value, "uint32")
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & ((1 << 23) - 1)
    ceil_exponent = T.Cast("int32", exponent - 127 + T.if_then_else(mantissa != 0, 1, 0))
    return T.reinterpret((ceil_exponent + 127) << 23, "float32")


def _mxfp4_scale(amax, scale_divisor: float = 6.0):
    """Match DeepSeek-V4's FP4 UE8M0 scale recipe."""
    min_amax = max(6.0, scale_divisor) * (2.0**-126)
    scale = T.max(amax, min_amax) * (1.0 / scale_divisor)
    return _round_up_to_power_of_two(scale)


@tilelang.jit(pass_configs=pass_configs)
def fp4_quant_kernel(
    cols: int,
    in_dtype: str,
    dequant: bool,
    scale_divisor: float = 6.0,
):
    """Compile and cache row-wise MXFP4 quantization with 32 rows per CTA."""
    rows = T.dynamic("rows")
    tile_rows = 32
    fp4_max = 6.0
    out_dtype = in_dtype if dequant else _FP4

    @T.prim_func
    def fp4_quant(
        X: T.Tensor[(rows, cols), in_dtype],
        Y: T.Tensor[(rows, cols), out_dtype],
        S: T.Tensor[(rows, cols // MXFP4_GROUP_SIZE), _E8M0],
    ):
        with T.Kernel(T.ceildiv(rows, tile_rows), cols // MXFP4_GROUP_SIZE, threads=128) as (pid_m, pid_n):
            x_shared = T.alloc_shared((tile_rows, MXFP4_GROUP_SIZE), in_dtype)
            y_shared = T.alloc_shared((tile_rows, MXFP4_GROUP_SIZE), out_dtype)
            amax_local = T.alloc_fragment((tile_rows,), _FP32)
            scale_local = T.alloc_fragment((tile_rows,), _FP32)
            scale_shared = T.alloc_shared((tile_rows,), _FP32)

            T.copy(X[pid_m * tile_rows, pid_n * MXFP4_GROUP_SIZE], x_shared, disable_tma=True)
            T.reduce_absmax(x_shared, amax_local, dim=1)
            for i in T.Parallel(tile_rows):
                scale_local[i] = _mxfp4_scale(amax_local[i], scale_divisor)
            T.copy(scale_local, scale_shared, disable_tma=True)

            for i, j in T.Parallel(tile_rows, MXFP4_GROUP_SIZE):
                quantized = T.Cast(
                    _FP4,
                    T.clamp(T.Cast(_FP32, x_shared[i, j]) / scale_shared[i], -fp4_max, fp4_max),
                )
                if dequant:
                    y_shared[i, j] = T.Cast(out_dtype, T.Cast(_FP32, quantized) * scale_shared[i])
                else:
                    y_shared[i, j] = quantized

            T.copy(
                y_shared,
                Y[pid_m * tile_rows, pid_n * MXFP4_GROUP_SIZE],
                disable_tma=True,
            )
            for i in T.Parallel(tile_rows):
                row = pid_m * tile_rows + i
                if row < rows:
                    S[row, pid_n] = T.Cast(_E8M0, scale_shared[i])

    return fp4_quant


@tilelang.jit(pass_configs=pass_configs)
def fp4_grouped_fake_quant_kernel(
    num_groups: int,
    rows: int,
    cols: int,
    in_dtype: str,
):
    """Compile and cache MXFP4 QDQ over independently allocated expert matrices."""
    tile_rows = 32
    fp4_max = 6.0

    @T.prim_func
    def fp4_grouped_fake_quant(
        X_ptrs: T.Tensor[(num_groups,), T.ptr],
        Y: T.Tensor[(num_groups, rows, cols), in_dtype],
    ):
        with T.Kernel(
            num_groups,
            T.ceildiv(rows, tile_rows),
            cols // MXFP4_GROUP_SIZE,
            threads=128,
        ) as (pid_g, pid_m, pid_n):
            X = T.make_tensor(X_ptrs[pid_g], (rows, cols), in_dtype)
            x_shared = T.alloc_shared((tile_rows, MXFP4_GROUP_SIZE), in_dtype)
            y_shared = T.alloc_shared((tile_rows, MXFP4_GROUP_SIZE), in_dtype)
            amax_local = T.alloc_fragment((tile_rows,), _FP32)
            scale_local = T.alloc_fragment((tile_rows,), _FP32)
            scale_shared = T.alloc_shared((tile_rows,), _FP32)

            T.copy(X[pid_m * tile_rows, pid_n * MXFP4_GROUP_SIZE], x_shared, disable_tma=True)
            T.reduce_absmax(x_shared, amax_local, dim=1)
            for i in T.Parallel(tile_rows):
                scale_local[i] = _mxfp4_scale(amax_local[i])
            T.copy(scale_local, scale_shared, disable_tma=True)

            for i, j in T.Parallel(tile_rows, MXFP4_GROUP_SIZE):
                quantized = T.Cast(
                    _FP4,
                    T.clamp(x_shared[i, j] / scale_shared[i], -fp4_max, fp4_max),
                )
                y_shared[i, j] = T.Cast(in_dtype, T.Cast(_FP32, quantized) * scale_shared[i])

            T.copy(
                y_shared,
                Y[pid_g, pid_m * tile_rows, pid_n * MXFP4_GROUP_SIZE],
                disable_tma=True,
            )

    return fp4_grouped_fake_quant


@tilelang.jit(pass_configs=pass_configs)
def fp4_grouped_quant_kernel(
    cols: int,
    in_dtype: str,
    dequant: bool,
    scale_divisor: float = 6.0,
):
    """Compile and cache grouped MXFP4 quantization over independently allocated 2D tensors."""
    num_groups = T.dynamic("num_groups")
    rows = T.dynamic("rows")
    tile_rows = 32
    fp4_max = 6.0
    out_dtype = in_dtype if dequant else _FP4

    @T.prim_func
    def fp4_grouped_quant(
        X_ptrs: T.Tensor[(num_groups,), T.ptr],
        Y: T.Tensor[(num_groups, rows, cols), out_dtype],
        S: T.Tensor[(num_groups, rows, cols // MXFP4_GROUP_SIZE), _E8M0],
    ):
        with T.Kernel(
            num_groups,
            T.ceildiv(rows, tile_rows),
            cols // MXFP4_GROUP_SIZE,
            threads=128,
        ) as (pid_g, pid_m, pid_n):
            X = T.make_tensor(X_ptrs[pid_g], (rows, cols), in_dtype)
            x_shared = T.alloc_shared((tile_rows, MXFP4_GROUP_SIZE), in_dtype)
            y_shared = T.alloc_shared((tile_rows, MXFP4_GROUP_SIZE), out_dtype)
            amax_local = T.alloc_fragment((tile_rows,), _FP32)
            scale_local = T.alloc_fragment((tile_rows,), _FP32)
            scale_shared = T.alloc_shared((tile_rows,), _FP32)

            T.copy(X[pid_m * tile_rows, pid_n * MXFP4_GROUP_SIZE], x_shared, disable_tma=True)
            T.reduce_absmax(x_shared, amax_local, dim=1)
            for i in T.Parallel(tile_rows):
                scale_local[i] = _mxfp4_scale(amax_local[i], scale_divisor)
            T.copy(scale_local, scale_shared, disable_tma=True)

            for i, j in T.Parallel(tile_rows, MXFP4_GROUP_SIZE):
                quantized = T.Cast(
                    _FP4,
                    T.clamp(T.Cast(_FP32, x_shared[i, j]) / scale_shared[i], -fp4_max, fp4_max),
                )
                if dequant:
                    y_shared[i, j] = T.Cast(out_dtype, T.Cast(_FP32, quantized) * scale_shared[i])
                else:
                    y_shared[i, j] = quantized

            T.copy(
                y_shared,
                Y[pid_g, pid_m * tile_rows, pid_n * MXFP4_GROUP_SIZE],
                disable_tma=True,
            )
            for i in T.Parallel(tile_rows):
                row = pid_m * tile_rows + i
                if row < rows:
                    S[pid_g, row, pid_n] = T.Cast(_E8M0, scale_shared[i])

    return fp4_grouped_quant
