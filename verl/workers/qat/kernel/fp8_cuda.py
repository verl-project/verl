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

"""CUDA TileLang kernels for FP8 E4M3 block quantization."""

from functools import cache
from typing import Literal

import tilelang
import tilelang.language as T
import torch

from verl.utils.distributed.device import get_torch_device

tilelang.set_log_level("WARNING")
pass_configs = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
}

__all__ = [
    "block_quant_kernel",
    "grouped_block_fake_quant_kernel",
    "grouped_row_fake_quant_kernel",
    "row_quant_kernel",
]

_FP8 = "float8_e4m3"
_FP32 = "float32"
ScaleFormat = Literal["e8m0", "ue8m0"]


def _dtype_bytes(dtype: str) -> int:
    if dtype == _FP32:
        return 4
    if dtype in ("bfloat16", "float16"):
        return 2
    return 1


def _max_block_shared_memory(device: torch.device) -> int:
    """Return the per-workgroup dynamic shared memory ceiling in bytes for ``device``."""
    props = get_torch_device().get_device_properties(device)
    if getattr(torch.version, "hip", None) is not None:
        return int(props.shared_memory_per_block)
    return int(max(props.shared_memory_per_block, getattr(props, "shared_memory_per_block_optin", 0)))


def _round_up_to_power_of_two(value):
    """Round a positive FP32 value upward to the nearest power of two."""
    bits = T.reinterpret(value, "uint32")
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & ((1 << 23) - 1)
    ceil_exponent = T.Cast("int32", exponent - 127 + T.if_then_else(mantissa != 0, 1, 0))
    return T.reinterpret((ceil_exponent + 127) << 23, "float32")


def _fp8_scale(amax, use_e8m0_scale: bool, scale_divisor: float = 448.0):
    """Match DeepSeek-V4's FP8 scale recipe."""
    scale = T.max(amax, 1e-4) * (1.0 / scale_divisor)
    if use_e8m0_scale:
        scale = _round_up_to_power_of_two(scale)
    return scale


@tilelang.jit(pass_configs=pass_configs)
def _build_row_quant_kernel(
    cols: int,
    block_cols: int,
    in_dtype: str,
    scale_dtype: str,
    use_e8m0_scale: bool,
    dequant: bool,
    scale_divisor: float = 448.0,
):
    """Compile and cache row-wise quantization with several independent rows per CTA."""
    rows = T.dynamic("rows")
    scale_cols = cols // block_cols
    cta_rows = 32
    fp8_max = 448.0
    out_dtype = in_dtype if dequant else _FP8

    @T.prim_func
    def row_quant(
        X: T.Tensor[(rows, cols), in_dtype],
        Y: T.Tensor[(rows, cols), out_dtype],
        S: T.Tensor[(rows, scale_cols), scale_dtype],
    ):
        with T.Kernel(scale_cols, T.ceildiv(rows, cta_rows), threads=128) as (pid_n, pid_m):
            x_shared = T.alloc_shared((cta_rows, block_cols), in_dtype)
            y_shared = T.alloc_shared((cta_rows, block_cols), out_dtype)
            amax_rows = T.alloc_fragment((cta_rows,), _FP32)
            scale_local = T.alloc_fragment((cta_rows,), _FP32)
            scale_shared = T.alloc_shared((cta_rows,), _FP32)

            T.copy(X[pid_m * cta_rows, pid_n * block_cols], x_shared, disable_tma=True)
            T.reduce_absmax(x_shared, amax_rows, dim=1)
            for i in T.Parallel(cta_rows):
                scale_local[i] = _fp8_scale(amax_rows[i], use_e8m0_scale, scale_divisor)
            T.copy(scale_local, scale_shared, disable_tma=True)

            for i, j in T.Parallel(cta_rows, block_cols):
                quantized = T.Cast(_FP8, T.clamp(T.Cast(_FP32, x_shared[i, j]) / scale_shared[i], -fp8_max, fp8_max))
                if dequant:
                    y_shared[i, j] = T.Cast(out_dtype, T.Cast(_FP32, quantized) * scale_shared[i])
                else:
                    y_shared[i, j] = quantized

            T.copy(y_shared, Y[pid_m * cta_rows, pid_n * block_cols], disable_tma=True)
            for i in T.Parallel(cta_rows):
                row = pid_m * cta_rows + i
                if row < rows:
                    S[row, pid_n] = T.Cast(scale_dtype, scale_shared[i])

    return row_quant


def row_quant_kernel(
    cols: int,
    block_cols: int,
    in_dtype: str,
    scale_dtype: str,
    scale_fmt: ScaleFormat | None,
    dequant: bool,
    scale_divisor: float = 448.0,
):
    """Return a callable executing CUDA row-wise FP8 quantization."""
    return _build_row_quant_kernel(
        cols, block_cols, in_dtype, scale_dtype, scale_fmt is not None, dequant, scale_divisor
    )


@tilelang.jit(pass_configs=pass_configs)
def _build_block_quant_kernel(
    cols: int,
    block_rows: int,
    block_cols: int,
    in_dtype: str,
    scale_dtype: str,
    use_e8m0_scale: bool,
    dequant: bool,
    scale_divisor: float = 448.0,
):
    """Compile and cache two-dimensional quantization with one independently scaled block per CTA."""
    rows = T.dynamic("rows")
    scale_rows = rows // block_rows
    scale_cols = cols // block_cols
    fp8_max = 448.0
    out_dtype = in_dtype if dequant else _FP8

    @T.prim_func
    def block_quant(
        X: T.Tensor[(rows, cols), in_dtype],
        Y: T.Tensor[(rows, cols), out_dtype],
        S: T.Tensor[(scale_rows, scale_cols), scale_dtype],
    ):
        with T.Kernel(scale_cols, scale_rows, threads=128) as (pid_n, pid_m):
            x_shared = T.alloc_shared((block_rows, block_cols), in_dtype)
            y_shared = T.alloc_shared((block_rows, block_cols), out_dtype)
            amax_rows = T.alloc_fragment((block_rows,), _FP32)
            scale_local = T.alloc_fragment((1,), _FP32)
            scale_shared = T.alloc_shared((1,), _FP32)

            T.copy(X[pid_m * block_rows, pid_n * block_cols], x_shared, disable_tma=True)
            T.reduce_absmax(x_shared, amax_rows, dim=1)
            T.reduce_absmax(amax_rows, scale_local, dim=0)
            scale_local[0] = _fp8_scale(scale_local[0], use_e8m0_scale, scale_divisor)
            T.copy(scale_local, scale_shared, disable_tma=True)

            for i, j in T.Parallel(block_rows, block_cols):
                quantized = T.Cast(_FP8, T.clamp(T.Cast(_FP32, x_shared[i, j]) / scale_shared[0], -fp8_max, fp8_max))
                if dequant:
                    y_shared[i, j] = T.Cast(out_dtype, T.Cast(_FP32, quantized) * scale_shared[0])
                else:
                    y_shared[i, j] = quantized

            T.copy(y_shared, Y[pid_m * block_rows, pid_n * block_cols], disable_tma=True)
            if T.get_thread_binding(0) == 0:
                S[pid_m, pid_n] = T.Cast(scale_dtype, scale_shared[0])

    return block_quant


@cache
def _full_block_quant_kernel(
    cols: int,
    block_rows: int,
    block_cols: int,
    in_dtype: str,
    scale_dtype: str,
    scale_fmt: ScaleFormat | None,
    dequant: bool,
    scale_divisor: float = 448.0,
):
    """Return a callable executing CUDA 2D block FP8 quantization."""
    return _build_block_quant_kernel(
        cols, block_rows, block_cols, in_dtype, scale_dtype, scale_fmt is not None, dequant, scale_divisor
    )


@tilelang.jit(pass_configs=pass_configs)
def _build_grouped_row_fake_quant_kernel(
    num_groups: int,
    rows: int,
    cols: int,
    block_cols: int,
    in_dtype: str,
    use_e8m0_scale: bool,
):
    """Compile and cache row-wise QDQ over independently allocated expert matrices."""
    scale_cols = cols // block_cols
    cta_rows = 32
    fp8_max = 448.0

    @T.prim_func
    def grouped_row_fake_quant(
        X_ptrs: T.Tensor[(num_groups,), T.ptr],
        Y: T.Tensor[(num_groups, rows, cols), in_dtype],
    ):
        with T.Kernel(scale_cols, num_groups, T.ceildiv(rows, cta_rows), threads=128) as (
            pid_n,
            pid_g,
            pid_m,
        ):
            X = T.make_tensor(X_ptrs[pid_g], (rows, cols), in_dtype)
            x_shared = T.alloc_shared((cta_rows, block_cols), in_dtype)
            y_shared = T.alloc_shared((cta_rows, block_cols), in_dtype)
            amax_rows = T.alloc_fragment((cta_rows,), _FP32)
            scale_local = T.alloc_fragment((cta_rows,), _FP32)
            scale_shared = T.alloc_shared((cta_rows,), _FP32)

            T.copy(X[pid_m * cta_rows, pid_n * block_cols], x_shared, disable_tma=True)
            T.reduce_absmax(x_shared, amax_rows, dim=1)
            for i in T.Parallel(cta_rows):
                scale_local[i] = _fp8_scale(amax_rows[i], use_e8m0_scale)
            T.copy(scale_local, scale_shared, disable_tma=True)

            for i, j in T.Parallel(cta_rows, block_cols):
                quantized = T.Cast(_FP8, T.clamp(x_shared[i, j] / scale_shared[i], -fp8_max, fp8_max))
                y_shared[i, j] = T.Cast(in_dtype, T.Cast(_FP32, quantized) * scale_shared[i])

            T.copy(
                y_shared,
                Y[pid_g, pid_m * cta_rows, pid_n * block_cols],
                disable_tma=True,
            )

    return grouped_row_fake_quant


@cache
def _striped_block_quant_kernel(
    cols: int,
    block_rows: int,
    block_cols: int,
    strip_rows: int,
    in_dtype: str,
    scale_dtype: str,
    scale_fmt: ScaleFormat | None,
    dequant: bool,
    scale_divisor: float = 448.0,
):
    """Compile two-dimensional block quantization in row strips for <=64 KiB LDS devices (e.g. ROCm MI300)."""
    rows = T.dynamic("rows")
    scale_rows = rows // block_rows
    scale_cols = cols // block_cols
    num_strips = block_rows // strip_rows
    fp8_max = 448.0
    out_dtype = in_dtype if dequant else _FP8
    use_e8m0_scale = scale_fmt is not None

    @tilelang.jit(pass_configs=pass_configs)
    def kernel():
        @T.prim_func
        def striped_block_quant(
            X: T.Tensor[(rows, cols), in_dtype],
            Y: T.Tensor[(rows, cols), out_dtype],
            S: T.Tensor[(scale_rows, scale_cols), scale_dtype],
        ):
            with T.Kernel(scale_cols, scale_rows, threads=128) as (pid_n, pid_m):
                x_shared = T.alloc_shared((strip_rows, block_cols), in_dtype)
                y_shared = T.alloc_shared((strip_rows, block_cols), out_dtype)
                amax_rows = T.alloc_fragment((strip_rows,), _FP32)
                scale_local = T.alloc_fragment((1,), _FP32)
                scale_shared = T.alloc_shared((1,), _FP32)
                strip_amax_shared = T.alloc_shared((num_strips,), _FP32)

                for s in T.serial(num_strips):
                    T.copy(
                        X[pid_m * block_rows + s * strip_rows, pid_n * block_cols],
                        x_shared,
                        disable_tma=True,
                    )
                    T.reduce_absmax(x_shared, amax_rows, dim=1)
                    T.reduce_absmax(amax_rows, scale_local, dim=0)
                    T.copy(scale_local, scale_shared, disable_tma=True)
                    if T.get_thread_binding(0) == 0:
                        strip_amax_shared[s] = scale_shared[0]

                if T.get_thread_binding(0) == 0:
                    block_amax = T.alloc_var(_FP32)
                    block_amax = strip_amax_shared[0]
                    for s in T.serial(num_strips):
                        block_amax = T.max(block_amax, strip_amax_shared[s])
                    scale_shared[0] = _fp8_scale(block_amax, use_e8m0_scale, scale_divisor)

                for s in T.serial(num_strips):
                    T.copy(
                        X[pid_m * block_rows + s * strip_rows, pid_n * block_cols],
                        x_shared,
                        disable_tma=True,
                    )
                    for i, j in T.Parallel(strip_rows, block_cols):
                        quantized = T.Cast(
                            _FP8,
                            T.clamp(T.Cast(_FP32, x_shared[i, j]) / scale_shared[0], -fp8_max, fp8_max),
                        )
                        if dequant:
                            y_shared[i, j] = T.Cast(out_dtype, T.Cast(_FP32, quantized) * scale_shared[0])
                        else:
                            y_shared[i, j] = quantized
                    T.copy(
                        y_shared,
                        Y[pid_m * block_rows + s * strip_rows, pid_n * block_cols],
                        disable_tma=True,
                    )

                if T.get_thread_binding(0) == 0:
                    S[pid_m, pid_n] = T.Cast(scale_dtype, scale_shared[0])

        return striped_block_quant

    return kernel()


def _select_strip_rows(block_rows: int, block_cols: int, in_dtype: str, out_dtype: str, max_shmem: int) -> int:
    """Pick the largest divisor ``d`` of ``block_rows`` (``1 <= d <= 32``) fitting within ``max_shmem``."""
    elem_bytes = _dtype_bytes(in_dtype) + _dtype_bytes(out_dtype)
    for d in range(min(block_rows, 32), 0, -1):
        if block_rows % d == 0 and d * block_cols * elem_bytes + 4 * (block_rows // d) + 1024 <= max_shmem:
            return d
    return 1


def block_quant_kernel(
    cols: int,
    block_rows: int,
    block_cols: int,
    in_dtype: str,
    scale_dtype: str,
    scale_fmt: ScaleFormat | None,
    dequant: bool,
    scale_divisor: float = 448.0,
):
    """Return a callable executing 2D block FP8 quantization, striping across rows when shared memory is bounded."""
    out_dtype = in_dtype if dequant else _FP8
    required_shmem = block_rows * block_cols * (_dtype_bytes(in_dtype) + _dtype_bytes(out_dtype)) + 1024

    def run(x: torch.Tensor, y: torch.Tensor, s: torch.Tensor) -> None:
        max_shmem = _max_block_shared_memory(x.device)
        if required_shmem > max_shmem:
            strip_rows = _select_strip_rows(block_rows, block_cols, in_dtype, out_dtype, max_shmem)
            compiled = _striped_block_quant_kernel(
                cols,
                block_rows,
                block_cols,
                strip_rows,
                in_dtype,
                scale_dtype,
                scale_fmt,
                dequant,
                scale_divisor,
            )
        else:
            compiled = _full_block_quant_kernel(
                cols,
                block_rows,
                block_cols,
                in_dtype,
                scale_dtype,
                scale_fmt,
                dequant,
                scale_divisor,
            )
        compiled(x, y, s)

    return run


def grouped_row_fake_quant_kernel(
    num_groups: int,
    rows: int,
    cols: int,
    block_cols: int,
    in_dtype: str,
    scale_fmt: ScaleFormat | None,
):
    """Return a callable executing grouped row-wise QDQ on CUDA."""
    return _build_grouped_row_fake_quant_kernel(num_groups, rows, cols, block_cols, in_dtype, scale_fmt is not None)


@tilelang.jit(pass_configs=pass_configs)
def _build_grouped_block_fake_quant_kernel(
    num_groups: int,
    rows: int,
    cols: int,
    block_rows: int,
    block_cols: int,
    in_dtype: str,
    use_e8m0_scale: bool,
):
    """Compile and cache 2D block QDQ over independently allocated expert matrices."""
    scale_rows = rows // block_rows
    scale_cols = cols // block_cols
    fp8_max = 448.0

    @T.prim_func
    def grouped_block_fake_quant(
        X_ptrs: T.Tensor[(num_groups,), T.ptr],
        Y: T.Tensor[(num_groups, rows, cols), in_dtype],
    ):
        with T.Kernel(scale_cols, num_groups, scale_rows, threads=128) as (pid_n, pid_g, pid_m):
            X = T.make_tensor(X_ptrs[pid_g], (rows, cols), in_dtype)
            x_shared = T.alloc_shared((block_rows, block_cols), in_dtype)
            y_shared = T.alloc_shared((block_rows, block_cols), in_dtype)
            amax_rows = T.alloc_fragment((block_rows,), _FP32)
            scale_local = T.alloc_fragment((1,), _FP32)
            scale_shared = T.alloc_shared((1,), _FP32)

            T.copy(X[pid_m * block_rows, pid_n * block_cols], x_shared, disable_tma=True)
            T.reduce_absmax(x_shared, amax_rows, dim=1)
            T.reduce_absmax(amax_rows, scale_local, dim=0)
            scale_local[0] = _fp8_scale(scale_local[0], use_e8m0_scale)
            T.copy(scale_local, scale_shared, disable_tma=True)

            for i, j in T.Parallel(block_rows, block_cols):
                quantized = T.Cast(_FP8, T.clamp(x_shared[i, j] / scale_shared[0], -fp8_max, fp8_max))
                y_shared[i, j] = T.Cast(in_dtype, T.Cast(_FP32, quantized) * scale_shared[0])

            T.copy(
                y_shared,
                Y[pid_g, pid_m * block_rows, pid_n * block_cols],
                disable_tma=True,
            )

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
    """Return a callable executing grouped 2D block QDQ on CUDA."""
    return _build_grouped_block_fake_quant_kernel(
        num_groups, rows, cols, block_rows, block_cols, in_dtype, scale_fmt is not None
    )
