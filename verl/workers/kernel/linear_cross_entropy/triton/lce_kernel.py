#
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import math
import typing

import torch
import torch.distributed as dist

from verl.plugin.platform import get_platform


def _get_backend_kernels(device_type: str):
    """Return the Triton kernel module for an accelerator type.

    Args:
        device_type: Accelerator type, either ``"cuda"`` or ``"npu"``.

    Returns:
        The device-specific Triton kernel module.

    Raises:
        ValueError: If the device type is unsupported.
    """
    if device_type == "cuda":
        from . import lce_cuda

        return lce_cuda
    if device_type == "npu":
        from . import lce_asc

        return lce_asc
    raise ValueError(f"Unsupported device type: {device_type}")


class LinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        temperature: float = 1.0,
        reduction: str = "none",
        dist_process_group: typing.Optional[dist.ProcessGroup] = None,
        bias: typing.Optional[torch.Tensor] = None,
        softcap: typing.Optional[float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return selected log probabilities matching ``labels.shape`` and per-token entropy."""
        if isinstance(temperature, bool) or not isinstance(temperature, int | float) or temperature <= 0.0:
            raise ValueError(f"temperature must be a positive float, but got {temperature!r}")
        if softcap is not None:
            if (
                isinstance(softcap, bool)
                or not isinstance(softcap, int | float)
                or not math.isfinite(softcap)
                or softcap <= 0.0
            ):
                raise ValueError(f"softcap must be a positive finite float, but got {softcap!r}")
            softcap = float(softcap)
        if not isinstance(reduction, str):
            raise TypeError(f"reduction must be a str, but got {type(reduction)}")
        if hidden.ndim < 2 or weight.ndim != 2 or hidden.shape[-1] != weight.shape[-1]:
            raise ValueError(
                "hidden and weight must have shapes [..., K] and [N, K], "
                f"got {tuple(hidden.shape)} and {tuple(weight.shape)}"
            )
        if labels.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"labels must have dtype torch.int32 or torch.int64, got {labels.dtype}")
        if bias is not None:
            if not isinstance(bias, torch.Tensor):
                raise TypeError(f"bias must be a torch.Tensor or None, got {type(bias)}")
            if bias.ndim != 1 or bias.shape[0] != weight.shape[0]:
                raise ValueError(f"bias must have shape [{weight.shape[0]}], got {tuple(bias.shape)}")
            if bias.device != hidden.device:
                raise ValueError("hidden, weight, labels, and bias must be on the same accelerator device")
            if not bias.is_floating_point():
                raise ValueError(f"bias must have a floating-point dtype, got {bias.dtype}")
        if hidden.device.type != "cuda" and (bias is not None or softcap is not None):
            raise NotImplementedError("Triton bias and softcap support is currently implemented for CUDA only")

        temperature = float(temperature)
        reduction = reduction.lower()
        original_hidden_shape = hidden.shape
        original_labels_shape = labels.shape
        num_tokens = hidden.numel() // hidden.shape[-1]
        valid_labels_shape = (
            original_labels_shape == original_hidden_shape[:-1]
            or (labels.ndim == hidden.ndim and original_labels_shape[:-1] == original_hidden_shape[:-1])
            or (labels.ndim == 1 and labels.numel() == num_tokens)
        )
        if not valid_labels_shape:
            raise ValueError(
                f"labels shape {tuple(original_labels_shape)} is incompatible with "
                f"hidden shape {tuple(original_hidden_shape)}"
            )

        has_bias = bias is not None
        bias_dtype = bias.dtype if has_bias else None

        with get_platform().nvtx_range("LinearCrossEntropy-forward"):
            backend_kernels = _get_backend_kernels(hidden.device.type)
            reduction_enum = backend_kernels.get_entropy_reduction_enum_number(reduction)

            hidden = hidden.reshape(num_tokens, hidden.shape[-1]).contiguous()
            weight = weight.contiguous()
            labels = labels.reshape(num_tokens, -1).contiguous()
            if num_tokens == 0 or weight.shape[0] == 0 or labels.shape[1] == 0:
                raise ValueError("M, N, and topk must be positive")
            if labels.shape[1] > 1 and reduction != "none":
                raise ValueError("multi-label queries require reduction='none'")
            bias_fp32 = bias.to(torch.float32).contiguous() if has_bias else None

            if hidden.device.type == "cuda":
                logprobs, entropy, maximum, accumulate, entropy_b = backend_kernels.efficient_entropy_forward(
                    hidden,
                    weight,
                    labels,
                    reduction_enum,
                    temperature,
                    dist_process_group,
                    bias_fp32,
                    softcap,
                )
            else:
                logprobs, entropy, maximum, accumulate, entropy_b = backend_kernels.efficient_entropy_forward(
                    hidden,
                    weight,
                    labels,
                    reduction_enum,
                    temperature,
                    dist_process_group,
                )

            ctx.set_materialize_grads(False)
            if has_bias:
                ctx.save_for_backward(hidden, weight, labels, maximum, accumulate, entropy_b, bias_fp32)
            else:
                ctx.save_for_backward(hidden, weight, labels, maximum, accumulate, entropy_b)
            ctx.original_hidden_shape = original_hidden_shape
            ctx.original_labels_shape = original_labels_shape
            ctx.reduction_enum = reduction_enum
            ctx.reduction = reduction
            ctx.dist_process_group = dist_process_group
            ctx.should_return_fp32_grad = False
            ctx.temperature = temperature
            ctx.has_bias = has_bias
            ctx.bias_dtype = bias_dtype
            ctx.softcap = softcap

        entropy = entropy.reshape(original_hidden_shape[:-1])
        if reduction == "none":
            logprobs = logprobs.reshape(original_labels_shape)
        return logprobs, entropy

    @staticmethod
    def backward(
        ctx,
        dlogprobs: typing.Optional[torch.Tensor],
        dentropy: typing.Optional[torch.Tensor],
    ) -> tuple[
        typing.Optional[torch.Tensor],
        typing.Optional[torch.Tensor],
        None,
        None,
        None,
        None,
        typing.Optional[torch.Tensor],
        None,
    ]:
        if dlogprobs is None and dentropy is None:
            return (None, None, None, None, None, None, None, None)

        with get_platform().nvtx_range("LinearCrossEntropy-backward"):
            if ctx.has_bias:
                hidden, weight, labels, maximum, accumulate, entropy_b, bias_fp32 = ctx.saved_tensors
            else:
                hidden, weight, labels, maximum, accumulate, entropy_b = ctx.saved_tensors
                bias_fp32 = None
            backend_kernels = _get_backend_kernels(hidden.device.type)

            if dlogprobs is None:
                dlogprobs_arg = torch.zeros(
                    labels.shape if ctx.reduction == "none" else (),
                    dtype=torch.float32,
                    device=hidden.device,
                )
            elif ctx.reduction == "none":
                if dlogprobs.shape != ctx.original_labels_shape:
                    raise ValueError(
                        f"dlogprobs must have shape {tuple(ctx.original_labels_shape)}, got {tuple(dlogprobs.shape)}"
                    )
                dlogprobs_arg = dlogprobs.reshape_as(labels).contiguous()
            else:
                if dlogprobs.ndim != 0:
                    raise ValueError(
                        f"dlogprobs must be a 0D scalar when reduction={ctx.reduction!r}, got {tuple(dlogprobs.shape)}"
                    )
                dlogprobs_arg = dlogprobs.contiguous()

            if dentropy is None:
                dentropy_arg = torch.zeros((hidden.shape[0],), dtype=torch.float32, device=hidden.device)
            else:
                if dentropy.shape != ctx.original_hidden_shape[:-1]:
                    raise ValueError(
                        f"dentropy must have shape {tuple(ctx.original_hidden_shape[:-1])}, got {tuple(dentropy.shape)}"
                    )
                dentropy_arg = dentropy.reshape(-1).contiguous()

            if hidden.device.type == "cuda":
                d_hidden, d_weight, d_bias = backend_kernels.efficient_entropy_backward(
                    dlogprobs_arg,
                    dentropy_arg,
                    hidden,
                    weight,
                    labels,
                    maximum,
                    accumulate,
                    entropy_b,
                    ctx.reduction_enum,
                    ctx.should_return_fp32_grad,
                    ctx.temperature,
                    ctx.dist_process_group,
                    bias_fp32,
                    ctx.softcap,
                    ctx.bias_dtype,
                    ctx.has_bias and ctx.needs_input_grad[6],
                )
            else:
                d_hidden, d_weight = backend_kernels.efficient_entropy_backward(
                    dlogprobs_arg,
                    dentropy_arg,
                    hidden,
                    weight,
                    labels,
                    maximum,
                    accumulate,
                    entropy_b,
                    ctx.reduction_enum,
                    ctx.should_return_fp32_grad,
                    ctx.temperature,
                    ctx.dist_process_group,
                )
                d_bias = None
            d_hidden = d_hidden.view(ctx.original_hidden_shape)

        return (d_hidden, d_weight, None, None, None, None, d_bias, None)


linear_cross_entropy = LinearCrossEntropy.apply
