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

"""FP8 E4M3 block quantization shared by QAT and weight export."""

from collections.abc import Sequence
from typing import Literal

import torch

__all__ = ["fp8_grouped_fake_quant", "fp8_grouped_quant", "fp8_quant"]

_E8M0 = "float8_e8m0fnu"
_FP32 = "float32"
_TORCH_TO_TILELANG_DTYPE = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
}
ScaleFormat = Literal["e8m0", "ue8m0"]


def _get_backend_kernels(device_type: str):
    """Return the TileLang FP8 kernel module for an accelerator type.

    Args:
        device_type: Accelerator type, either ``"cuda"`` or ``"npu"``.

    Returns:
        The device-specific TileLang kernel module.

    Raises:
        ValueError: If the device type is unsupported.
    """
    if device_type == "cuda":
        from . import fp8_cuda

        return fp8_cuda
    if device_type == "npu":
        from . import fp8_asc

        return fp8_asc
    raise ValueError(f"Unsupported device type: {device_type}")


def _normalize_block_shape(block_shape: Sequence[int]) -> tuple[int, int]:
    if len(block_shape) != 2:
        raise ValueError(f"block_shape must contain two dimensions, got {tuple(block_shape)}")
    block_rows, block_cols = (int(size) for size in block_shape)
    if block_rows <= 0 or block_cols <= 0:
        raise ValueError(f"block dimensions must be positive, got {(block_rows, block_cols)}")
    return block_rows, block_cols


def fp8_grouped_fake_quant(
    tensors: Sequence[torch.Tensor],
    block_shape: Sequence[int] = (128, 128),
    *,
    scale_fmt: ScaleFormat | None = None,
) -> torch.Tensor:
    """Fake-quantize separate expert matrices without first stacking their inputs."""
    if not tensors:
        raise ValueError("fp8_grouped_fake_quant expects at least one tensor")
    first = tensors[0]
    if first.ndim != 2:
        raise ValueError(f"fp8_grouped_fake_quant expects 2D tensors, got shape {tuple(first.shape)}")
    if first.device.type not in ("cuda", "npu"):
        raise ValueError("fp8_grouped_fake_quant expects CUDA or NPU tensors")
    if first.dtype not in _TORCH_TO_TILELANG_DTYPE:
        raise TypeError(f"fp8_grouped_fake_quant supports BF16, FP16, and FP32 inputs, got {first.dtype}")
    if scale_fmt not in (None, "e8m0", "ue8m0"):
        raise ValueError(f"scale_fmt must be None, 'e8m0', or 'ue8m0', got {scale_fmt!r}")
    if any(
        tensor.shape != first.shape or tensor.dtype != first.dtype or tensor.device != first.device
        for tensor in tensors
    ):
        raise ValueError("fp8_grouped_fake_quant requires tensors with identical shapes, dtypes, and devices")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("fp8_grouped_fake_quant requires contiguous tensors")

    block_rows, block_cols = _normalize_block_shape(block_shape)
    rows, cols = first.shape
    if rows % block_rows or cols % block_cols:
        raise ValueError(f"matrix shape {(rows, cols)} is not divisible by block_shape {(block_rows, block_cols)}")

    pointer_table = torch.tensor(
        [tensor.data_ptr() for tensor in tensors],
        dtype=torch.int64,
        device=first.device,
    )
    output = torch.empty((len(tensors), rows, cols), dtype=first.dtype, device=first.device)
    backend_kernels = _get_backend_kernels(first.device.type)
    kernel_args = (len(tensors), rows, cols)
    if block_rows == 1:
        kernel = backend_kernels.grouped_row_fake_quant_kernel(
            *kernel_args,
            block_cols,
            _TORCH_TO_TILELANG_DTYPE[first.dtype],
            scale_fmt,
        )
    else:
        kernel = backend_kernels.grouped_block_fake_quant_kernel(
            *kernel_args,
            block_rows,
            block_cols,
            _TORCH_TO_TILELANG_DTYPE[first.dtype],
            scale_fmt,
        )
    kernel(pointer_table, output)
    return output


def fp8_grouped_quant(
    tensors: Sequence[torch.Tensor],
    block_shape: Sequence[int] = (128, 128),
    *,
    scale_dtype: torch.dtype = torch.float32,
    scale_fmt: ScaleFormat | None = None,
    dequant: bool = False,
    scale_divisor: float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Quantize a group of same-shape 2D tensors in one pointer-table kernel launch without stacking inputs."""
    if not tensors:
        raise ValueError("fp8_grouped_quant expects at least one tensor")
    first = tensors[0]
    if first.ndim != 2:
        raise ValueError(f"fp8_grouped_quant expects 2D tensors, got shape {tuple(first.shape)}")
    if first.device.type not in ("cuda", "npu"):
        raise ValueError("fp8_grouped_quant expects CUDA or NPU tensors")
    if first.dtype not in _TORCH_TO_TILELANG_DTYPE:
        raise TypeError(f"fp8_grouped_quant supports BF16, FP16, and FP32 inputs, got {first.dtype}")
    if first.shape[0] == 0 or first.shape[1] == 0:
        raise ValueError(f"fp8_grouped_quant does not support empty matrix dimensions, got shape {tuple(first.shape)}")
    if scale_fmt not in (None, "e8m0", "ue8m0"):
        raise ValueError(f"scale_fmt must be None, 'e8m0', or 'ue8m0', got {scale_fmt!r}")
    if scale_dtype not in (torch.float32, torch.float8_e8m0fnu):
        raise TypeError(f"scale_dtype must be torch.float32 or torch.float8_e8m0fnu, got {scale_dtype}")
    if scale_dtype == torch.float8_e8m0fnu and scale_fmt is None:
        raise ValueError("E8M0 scale storage requires scale_fmt='e8m0' or 'ue8m0'")
    if any(
        tensor.shape != first.shape or tensor.dtype != first.dtype or tensor.device != first.device
        for tensor in tensors
    ):
        raise ValueError("fp8_grouped_quant requires tensors with identical shapes, dtypes, and devices")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("fp8_grouped_quant requires contiguous tensors")

    block_rows, block_cols = _normalize_block_shape(block_shape)
    rows, cols = first.shape
    if rows % block_rows or cols % block_cols:
        raise ValueError(f"matrix shape {(rows, cols)} is not divisible by block_shape {(block_rows, block_cols)}")

    num_groups = len(tensors)
    scale_rows = rows // block_rows
    scale_cols = cols // block_cols
    pointer_table = torch.tensor(
        [tensor.data_ptr() for tensor in tensors],
        dtype=torch.int64,
        device=first.device,
    )
    out_dtype = first.dtype if dequant else torch.float8_e4m3fn
    output = torch.empty((num_groups, rows, cols), dtype=out_dtype, device=first.device)
    e8m0_on_hip = scale_dtype == torch.float8_e8m0fnu and first.device.type == "cuda" and torch.version.hip is not None
    kernel_scale_dtype = torch.float32 if e8m0_on_hip else scale_dtype
    scales = torch.empty((num_groups, scale_rows, scale_cols), dtype=kernel_scale_dtype, device=first.device)
    in_dtype = _TORCH_TO_TILELANG_DTYPE[first.dtype]
    tl_scale_dtype = _E8M0 if kernel_scale_dtype == torch.float8_e8m0fnu else _FP32

    backend_kernels = _get_backend_kernels(first.device.type)
    div = 448.0 if scale_divisor is None else float(scale_divisor)
    if block_rows == 1:
        kernel = backend_kernels.grouped_row_quant_kernel(
            cols,
            block_cols,
            in_dtype,
            tl_scale_dtype,
            scale_fmt,
            dequant,
            scale_divisor=div,
        )
    else:
        kernel = backend_kernels.grouped_block_quant_kernel(
            cols,
            block_rows,
            block_cols,
            in_dtype,
            tl_scale_dtype,
            scale_fmt,
            dequant,
            scale_divisor=div,
        )
    kernel(pointer_table, output, scales)

    if dequant:
        return output
    return output, scales.to(torch.float8_e8m0fnu) if e8m0_on_hip else scales


def fp8_quant(
    x: torch.Tensor,
    block_shape: Sequence[int] = (128, 128),
    *,
    scale_dtype: torch.dtype = torch.float32,
    scale_fmt: ScaleFormat | None = None,
    dequant: bool = False,
    scale_divisor: float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Quantize the last two dimensions of a tensor in independent FP8 blocks.

    Leading dimensions are treated as a batch of matrices. Matrix dimensions
    must be divisible by their corresponding block dimensions.

    Args:
        x: Contiguous or strided CUDA or NPU tensor in BF16, FP16, or FP32.
        block_shape: ``(rows, columns)`` sharing one scale. Common recipes use
            ``(128, 128)`` for FP8 weights, ``(1, 128)`` for FP8 activations,
            and ``(1, 32)`` for MXFP8 operands.
        scale_dtype: Scale storage dtype, either FP32 or E8M0.
        scale_fmt: ``None`` keeps the FP32 scale. ``"e8m0"`` and ``"ue8m0"``
            both select DeepSeek's upward power-of-two rounding recipe.
        dequant: Return the fused quantize-dequantize result in ``x.dtype``.
            Otherwise return the FP8 tensor and its scales.
    Returns:
        If ``dequant`` is false, ``(quantized, scales)``. The scale shape is
        ``x.shape[:-2] + (ceil(rows / block_rows), ceil(cols / block_cols))``.
        If ``dequant`` is true, only the dequantized tensor is returned.
    """
    if x.ndim < 2:
        raise ValueError(f"fp8_quant expects at least two dimensions, got shape {tuple(x.shape)}")
    if x.device.type not in ("cuda", "npu"):
        raise ValueError("fp8_quant expects a CUDA or NPU tensor")
    if x.dtype not in _TORCH_TO_TILELANG_DTYPE:
        raise TypeError(f"fp8_quant supports BF16, FP16, and FP32 inputs, got {x.dtype}")
    if x.shape[-2] == 0 or x.shape[-1] == 0:
        raise ValueError(f"fp8_quant does not support empty matrix dimensions, got shape {tuple(x.shape)}")
    if scale_fmt not in (None, "e8m0", "ue8m0"):
        raise ValueError(f"scale_fmt must be None, 'e8m0', or 'ue8m0', got {scale_fmt!r}")
    if scale_dtype not in (torch.float32, torch.float8_e8m0fnu):
        raise TypeError(f"scale_dtype must be torch.float32 or torch.float8_e8m0fnu, got {scale_dtype}")
    if scale_dtype == torch.float8_e8m0fnu and scale_fmt is None:
        raise ValueError("E8M0 scale storage requires scale_fmt='e8m0' or 'ue8m0'")

    block_rows, block_cols = _normalize_block_shape(block_shape)
    rows, cols = x.shape[-2:]
    if rows % block_rows or cols % block_cols:
        raise ValueError(f"matrix shape {(rows, cols)} is not divisible by block_shape {(block_rows, block_cols)}")
    scale_rows = rows // block_rows
    scale_cols = cols // block_cols
    scale_shape = (*x.shape[:-2], scale_rows, scale_cols)

    x = x.contiguous()
    output = torch.empty_like(x) if dequant else torch.empty_like(x, dtype=torch.float8_e4m3fn)
    e8m0_on_hip = scale_dtype == torch.float8_e8m0fnu and x.device.type == "cuda" and torch.version.hip is not None
    kernel_scale_dtype = torch.float32 if e8m0_on_hip else scale_dtype
    scales = torch.empty(scale_shape, dtype=kernel_scale_dtype, device=x.device)
    in_dtype = _TORCH_TO_TILELANG_DTYPE[x.dtype]
    tl_scale_dtype = _E8M0 if kernel_scale_dtype == torch.float8_e8m0fnu else _FP32

    backend_kernels = _get_backend_kernels(x.device.type)
    div = 448.0 if scale_divisor is None else float(scale_divisor)
    if block_rows == 1:
        kernel = backend_kernels.row_quant_kernel(
            cols,
            block_cols,
            in_dtype,
            tl_scale_dtype,
            scale_fmt,
            dequant,
            scale_divisor=div,
        )
    else:
        kernel = backend_kernels.block_quant_kernel(
            cols,
            block_rows,
            block_cols,
            in_dtype,
            tl_scale_dtype,
            scale_fmt,
            dequant,
            scale_divisor=div,
        )
    kernel(
        x.view(-1, cols),
        output.view(-1, cols),
        scales.view(-1, scale_cols),
    )

    if dequant:
        return output
    return output, scales.to(torch.float8_e8m0fnu) if e8m0_on_hip else scales
