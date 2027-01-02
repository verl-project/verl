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
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return selected log probabilities matching ``labels.shape`` and per-token entropy."""
        if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
            raise TypeError(f"ignore_index must be an int, but got {type(ignore_index)}")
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
            topk = labels.shape[1]
            if num_tokens == 0 or weight.shape[0] == 0 or topk == 0:
                raise ValueError("M, N, and topk must be positive")
            if topk > 1 and reduction != "none":
                raise ValueError("multi-label queries require reduction='none'")

            active_idx = torch.nonzero(labels[:, 0] != ignore_index, as_tuple=False).squeeze(-1)
            num_active = active_idx.numel()

            ctx.set_materialize_grads(False)
            ctx.original_hidden_shape = original_hidden_shape
            ctx.original_labels_shape = original_labels_shape
            ctx.num_tokens = num_tokens
            ctx.topk = topk
            ctx.reduction_enum = reduction_enum
            ctx.reduction = reduction
            ctx.dist_process_group = dist_process_group
            ctx.should_return_fp32_grad = False
            ctx.temperature = temperature
            ctx.has_bias = has_bias
            ctx.bias_dtype = bias_dtype
            ctx.softcap = softcap
            ctx.all_ignored = num_active == 0
            ctx.is_compacted = 0 < num_active < num_tokens

            if num_active == 0:
                ctx.hidden_dtype = hidden.dtype
                ctx.weight_shape = weight.shape
                ctx.weight_dtype = weight.dtype
                ctx.device = hidden.device
                ctx.save_for_backward()
                entropy = torch.zeros(original_hidden_shape[:-1], dtype=torch.float32, device=hidden.device)
                if reduction == "none":
                    logprobs = torch.zeros(original_labels_shape, dtype=torch.float32, device=hidden.device)
                elif reduction == "sum":
                    logprobs = torch.zeros((), dtype=torch.float32, device=hidden.device)
                else:
                    logprobs = torch.full((), float("nan"), dtype=torch.float32, device=hidden.device)
                return logprobs, entropy

            bias_fp32 = bias.to(torch.float32).contiguous() if has_bias else None
            hidden_exec = hidden.index_select(0, active_idx) if ctx.is_compacted else hidden
            labels_exec = labels.index_select(0, active_idx) if ctx.is_compacted else labels

            logprobs_exec, entropy_exec, maximum, accumulate, entropy_b = backend_kernels.efficient_entropy_forward(
                hidden_exec,
                weight,
                labels_exec,
                reduction_enum,
                temperature,
                dist_process_group,
                bias_fp32,
                softcap,
            )

            saved: list[torch.Tensor] = [hidden_exec, weight, labels_exec, maximum, accumulate, entropy_b]
            if has_bias:
                assert bias_fp32 is not None
                saved.append(bias_fp32)
            if ctx.is_compacted:
                saved.append(active_idx)
            ctx.save_for_backward(*saved)

            if ctx.is_compacted:
                entropy_full = torch.zeros((num_tokens,), dtype=torch.float32, device=hidden.device)
                entropy_full.index_copy_(0, active_idx, entropy_exec.reshape(num_active))
                entropy = entropy_full.reshape(original_hidden_shape[:-1])
                if reduction == "none":
                    logprobs_full = torch.zeros((num_tokens, topk), dtype=torch.float32, device=hidden.device)
                    logprobs_full.index_copy_(0, active_idx, logprobs_exec.reshape(num_active, topk))
                    logprobs = logprobs_full.reshape(original_labels_shape)
                else:
                    logprobs = logprobs_exec
            else:
                entropy = entropy_exec.reshape(original_hidden_shape[:-1])
                logprobs = logprobs_exec.reshape(original_labels_shape) if reduction == "none" else logprobs_exec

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
        None,
    ]:
        if dlogprobs is None and dentropy is None:
            return (None, None, None, None, None, None, None, None, None)

        if dlogprobs is not None:
            if ctx.reduction == "none":
                if dlogprobs.shape != ctx.original_labels_shape:
                    raise ValueError(
                        f"dlogprobs must have shape {tuple(ctx.original_labels_shape)}, got {tuple(dlogprobs.shape)}"
                    )
            elif dlogprobs.ndim != 0:
                raise ValueError(
                    f"dlogprobs must be a 0D scalar when reduction={ctx.reduction!r}, got {tuple(dlogprobs.shape)}"
                )
        if dentropy is not None and dentropy.shape != ctx.original_hidden_shape[:-1]:
            raise ValueError(
                f"dentropy must have shape {tuple(ctx.original_hidden_shape[:-1])}, got {tuple(dentropy.shape)}"
            )

        if ctx.all_ignored:
            d_hidden = (
                torch.zeros(ctx.original_hidden_shape, dtype=ctx.hidden_dtype, device=ctx.device)
                if ctx.needs_input_grad[0]
                else None
            )
            d_weight = (
                torch.zeros(ctx.weight_shape, dtype=ctx.weight_dtype, device=ctx.device)
                if ctx.needs_input_grad[1]
                else None
            )
            target_bias_dtype = torch.float32 if ctx.should_return_fp32_grad else (ctx.bias_dtype or ctx.hidden_dtype)
            d_bias = (
                torch.zeros((ctx.weight_shape[0],), dtype=target_bias_dtype, device=ctx.device)
                if (ctx.has_bias and ctx.needs_input_grad[6])
                else None
            )
            return (d_hidden, d_weight, None, None, None, None, d_bias, None, None)

        with get_platform().nvtx_range("LinearCrossEntropy-backward"):
            saved = ctx.saved_tensors
            hidden, weight, labels, maximum, accumulate, entropy_b = saved[:6]
            idx = 6
            bias_fp32 = None
            if ctx.has_bias:
                bias_fp32 = saved[idx]
                idx += 1
            active_idx = saved[idx] if ctx.is_compacted else None

            backend_kernels = _get_backend_kernels(hidden.device.type)

            if dlogprobs is None:
                dlogprobs_arg = torch.zeros(
                    labels.shape if ctx.reduction == "none" else (),
                    dtype=torch.float32,
                    device=hidden.device,
                )
            elif ctx.reduction == "none":
                if active_idx is not None:
                    dlogprobs_arg = dlogprobs.reshape(ctx.num_tokens, ctx.topk).index_select(0, active_idx).contiguous()
                else:
                    dlogprobs_arg = dlogprobs.reshape_as(labels).contiguous()
            else:
                dlogprobs_arg = dlogprobs.contiguous()

            if dentropy is None:
                dentropy_arg = torch.zeros((hidden.shape[0],), dtype=torch.float32, device=hidden.device)
            elif active_idx is not None:
                dentropy_arg = dentropy.reshape(ctx.num_tokens).index_select(0, active_idx).contiguous()
            else:
                dentropy_arg = dentropy.reshape(-1).contiguous()

            d_hidden_exec, d_weight, d_bias = backend_kernels.efficient_entropy_backward(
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
            if active_idx is not None:
                d_hidden_full = d_hidden_exec.new_zeros((ctx.num_tokens, d_hidden_exec.shape[1]))
                d_hidden_full.index_copy_(0, active_idx, d_hidden_exec)
                d_hidden = d_hidden_full.view(ctx.original_hidden_shape)
            else:
                d_hidden = d_hidden_exec.view(ctx.original_hidden_shape)

        return (d_hidden, d_weight, None, None, None, None, d_bias, None, None)


linear_cross_entropy = LinearCrossEntropy.apply
