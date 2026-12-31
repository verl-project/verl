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

"""MXFP4 E2M1 row-wise quantization shared by QAT and weight export."""

from collections.abc import Sequence

import torch

__all__ = ["MXFP4_GROUP_SIZE", "fp4_grouped_fake_quant", "fp4_grouped_quant", "fp4_quant"]

MXFP4_GROUP_SIZE = 32

_TORCH_TO_TILELANG_DTYPE = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
}


def _get_backend_kernels(device_type: str):
    """Return the TileLang MXFP4 kernel module for an accelerator type.

    Args:
        device_type: Accelerator type, either ``"cuda"`` or ``"npu"``.

    Returns:
        The device-specific TileLang kernel module.

    Raises:
        ValueError: If the device type is unsupported.
    """
    if device_type == "cuda":
        from . import fp4_cuda

        return fp4_cuda
    if device_type == "npu":
        from . import fp4_asc

        return fp4_asc
    raise ValueError(f"Unsupported device type: {device_type}")


def fp4_grouped_fake_quant(tensors: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Fake-quantize separate expert matrices without first stacking their inputs."""
    if not tensors:
        raise ValueError("fp4_grouped_fake_quant expects at least one tensor")
    first = tensors[0]
    if first.ndim != 2:
        raise ValueError(f"fp4_grouped_fake_quant expects 2D tensors, got shape {tuple(first.shape)}")
    if first.device.type not in ("cuda", "npu"):
        raise ValueError("fp4_grouped_fake_quant expects CUDA or NPU tensors")
    if first.dtype not in _TORCH_TO_TILELANG_DTYPE:
        raise TypeError(f"fp4_grouped_fake_quant supports BF16, FP16, and FP32 inputs, got {first.dtype}")
    if any(
        tensor.shape != first.shape or tensor.dtype != first.dtype or tensor.device != first.device
        for tensor in tensors
    ):
        raise ValueError("fp4_grouped_fake_quant requires tensors with identical shapes, dtypes, and devices")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("fp4_grouped_fake_quant requires contiguous tensors")

    rows, cols = first.shape
    if cols == 0 or cols % MXFP4_GROUP_SIZE:
        raise ValueError(f"the last dimension must be a nonzero multiple of {MXFP4_GROUP_SIZE}, got {cols}")

    pointer_table = torch.tensor(
        [tensor.data_ptr() for tensor in tensors],
        dtype=torch.int64,
        device=first.device,
    )
    output = torch.empty((len(tensors), rows, cols), dtype=first.dtype, device=first.device)
    backend_kernels = _get_backend_kernels(first.device.type)
    kernel = backend_kernels.fp4_grouped_fake_quant_kernel(
        len(tensors),
        rows,
        cols,
        _TORCH_TO_TILELANG_DTYPE[first.dtype],
    )
    kernel(pointer_table, output)
    return output


def fp4_grouped_quant(
    tensors: Sequence[torch.Tensor],
    *,
    dequant: bool = False,
    scale_divisor: float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Quantize a group of same-shape 2D tensors with MXFP4 in one pointer-table kernel launch."""
    if not tensors:
        raise ValueError("fp4_grouped_quant expects at least one tensor")
    first = tensors[0]
    if first.ndim != 2:
        raise ValueError(f"fp4_grouped_quant expects 2D tensors, got shape {tuple(first.shape)}")
    if first.device.type not in ("cuda", "npu"):
        raise ValueError("fp4_grouped_quant expects CUDA or NPU tensors")
    if first.dtype not in _TORCH_TO_TILELANG_DTYPE:
        raise TypeError(f"fp4_grouped_quant supports BF16, FP16, and FP32 inputs, got {first.dtype}")
    if first.shape[0] == 0:
        raise ValueError(f"fp4_grouped_quant does not support empty matrix dimensions, got shape {tuple(first.shape)}")
    if any(
        tensor.shape != first.shape or tensor.dtype != first.dtype or tensor.device != first.device
        for tensor in tensors
    ):
        raise ValueError("fp4_grouped_quant requires tensors with identical shapes, dtypes, and devices")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("fp4_grouped_quant requires contiguous tensors")

    rows, cols = first.shape
    if cols == 0 or cols % MXFP4_GROUP_SIZE:
        raise ValueError(f"the last dimension must be a nonzero multiple of {MXFP4_GROUP_SIZE}, got {cols}")

    num_groups = len(tensors)
    pointer_table = torch.tensor(
        [tensor.data_ptr() for tensor in tensors],
        dtype=torch.int64,
        device=first.device,
    )
    scales = torch.empty(
        (num_groups, rows, cols // MXFP4_GROUP_SIZE),
        dtype=torch.float8_e8m0fnu,
        device=first.device,
    )
    if dequant:
        output = torch.empty((num_groups, rows, cols), dtype=first.dtype, device=first.device)
    else:
        output = torch.empty(
            (num_groups, rows, cols // 2),
            dtype=torch.float4_e2m1fn_x2,
            device=first.device,
        )

    backend_kernels = _get_backend_kernels(first.device.type)
    div = 6.0 if scale_divisor is None else float(scale_divisor)
    kernel = backend_kernels.fp4_grouped_quant_kernel(
        cols,
        _TORCH_TO_TILELANG_DTYPE[first.dtype],
        dequant,
        scale_divisor=div,
    )
    kernel(pointer_table, output, scales)

    if dequant:
        return output
    return output, scales


def fp4_quant(
    x: torch.Tensor,
    *,
    dequant: bool = False,
    scale_divisor: float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Quantize the last dimension using the MXFP4 1x32 recipe.

    Leading dimensions are flattened into independent rows. The quantized
    output packs two E2M1 values per byte, while each 32-value group stores one
    E8M0 scale. With ``dequant=True``, the kernel returns the fused QDQ result
    in the input dtype for use with a straight-through estimator.
    """
    if x.ndim < 1:
        raise ValueError("fp4_quant expects at least one dimension")
    if x.device.type not in ("cuda", "npu"):
        raise ValueError("fp4_quant expects a CUDA or NPU tensor")
    if x.dtype not in _TORCH_TO_TILELANG_DTYPE:
        raise TypeError(f"fp4_quant supports BF16, FP16, and FP32 inputs, got {x.dtype}")
    cols = x.shape[-1]
    if cols == 0 or cols % MXFP4_GROUP_SIZE:
        raise ValueError(
            f"the last dimension must be a nonzero multiple of {MXFP4_GROUP_SIZE}, got shape {tuple(x.shape)}"
        )

    x = x.contiguous()
    scale_shape = (*x.shape[:-1], cols // MXFP4_GROUP_SIZE)
    scales = torch.empty(scale_shape, dtype=torch.float8_e8m0fnu, device=x.device)
    if dequant:
        output = torch.empty_like(x)
    else:
        output = torch.empty((*x.shape[:-1], cols // 2), dtype=torch.float4_e2m1fn_x2, device=x.device)

    backend_kernels = _get_backend_kernels(x.device.type)
    div = 6.0 if scale_divisor is None else float(scale_divisor)
    kernel = backend_kernels.fp4_quant_kernel(
        cols,
        _TORCH_TO_TILELANG_DTYPE[x.dtype],
        dequant,
        scale_divisor=div,
    )
    kernel(
        x.view(-1, cols),
        output.view(-1, output.shape[-1]),
        scales.view(-1, cols // MXFP4_GROUP_SIZE),
    )

    if dequant:
        return output
    return output, scales
