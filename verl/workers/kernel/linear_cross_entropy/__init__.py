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

import typing

import torch
import torch.distributed as dist


class _AllIgnoredZeroLCE(torch.autograd.Function):
    """Return value-independent differentiable zero ``(logprobs, entropy)`` when all rows are ignored."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: typing.Optional[torch.Tensor],
        labels_shape: torch.Size,
        entropy_shape: torch.Size,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        ctx.hidden_shape, ctx.hidden_dtype = hidden.shape, hidden.dtype
        ctx.weight_shape, ctx.weight_dtype = weight.shape, weight.dtype
        ctx.bias_meta = (bias.shape, bias.dtype) if isinstance(bias, torch.Tensor) else None
        ctx.device = hidden.device
        logprobs = torch.zeros(labels_shape, dtype=torch.float32, device=hidden.device)
        entropy = torch.zeros(entropy_shape, dtype=torch.float32, device=hidden.device)
        return logprobs, entropy

    @staticmethod
    def backward(
        ctx,
        dlogprobs: typing.Optional[torch.Tensor],
        dentropy: typing.Optional[torch.Tensor],
    ) -> tuple[
        typing.Optional[torch.Tensor],
        typing.Optional[torch.Tensor],
        typing.Optional[torch.Tensor],
        None,
        None,
    ]:
        if dlogprobs is None and dentropy is None:
            return None, None, None, None, None
        d_hidden = (
            torch.zeros(ctx.hidden_shape, dtype=ctx.hidden_dtype, device=ctx.device)
            if ctx.needs_input_grad[0]
            else None
        )
        d_weight = (
            torch.zeros(ctx.weight_shape, dtype=ctx.weight_dtype, device=ctx.device)
            if ctx.needs_input_grad[1]
            else None
        )
        d_bias = (
            torch.zeros(ctx.bias_meta[0], dtype=ctx.bias_meta[1], device=ctx.device)
            if (ctx.bias_meta is not None and ctx.needs_input_grad[2])
            else None
        )
        return d_hidden, d_weight, d_bias, None, None


def _call_rocm_gluon_with_ignore_index(
    rocm_gluon_lce: typing.Callable[..., tuple[torch.Tensor, torch.Tensor]],
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    dist_process_group: typing.Optional[dist.ProcessGroup],
    bias: typing.Optional[torch.Tensor],
    softcap: typing.Optional[float],
    ignore_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compact ``labels != ignore_index`` rows around the ROCm gfx950 Gluon ``reduction='none'`` kernel."""
    if hidden.ndim < 2 or hidden.shape[-1] == 0 or labels.dtype not in (torch.int32, torch.int64):
        return rocm_gluon_lce(hidden, weight, labels, temperature, dist_process_group, bias, softcap)

    original_hidden_shape = hidden.shape
    original_labels_shape = labels.shape
    num_tokens = hidden.numel() // hidden.shape[-1]
    is_single_label = original_labels_shape == original_hidden_shape[:-1] or (
        labels.ndim == 1 and labels.numel() == num_tokens
    )
    is_multi_label = labels.ndim == hidden.ndim and original_labels_shape[:-1] == original_hidden_shape[:-1]
    if num_tokens == 0 or not (is_single_label or is_multi_label) or labels.numel() == 0:
        return rocm_gluon_lce(hidden, weight, labels, temperature, dist_process_group, bias, softcap)

    labels_2d = labels.reshape(num_tokens, -1)
    active_idx = torch.nonzero(labels_2d[:, 0] != ignore_index, as_tuple=False).squeeze(-1)
    num_active = active_idx.numel()
    if num_active == num_tokens:
        return rocm_gluon_lce(hidden, weight, labels, temperature, dist_process_group, bias, softcap)

    if num_active == 0:
        return _AllIgnoredZeroLCE.apply(hidden, weight, bias, original_labels_shape, original_hidden_shape[:-1])

    hidden_active = hidden.reshape(num_tokens, hidden.shape[-1]).index_select(0, active_idx)
    if is_single_label:
        labels_active = labels.reshape(num_tokens).index_select(0, active_idx)
    else:
        labels_active = labels_2d.index_select(0, active_idx)

    lp_active, ent_active = rocm_gluon_lce(
        hidden_active,
        weight,
        labels_active,
        temperature,
        dist_process_group,
        bias,
        softcap,
    )
    ent_full = (
        ent_active.new_zeros((num_tokens,))
        .index_copy(0, active_idx, ent_active.reshape(num_active))
        .reshape(original_hidden_shape[:-1])
    )
    if is_single_label:
        lp_full = (
            lp_active.new_zeros((num_tokens,))
            .index_copy(0, active_idx, lp_active.reshape(num_active))
            .reshape(original_labels_shape)
        )
    else:
        topk = labels_2d.shape[1]
        lp_full = (
            lp_active.new_zeros((num_tokens, topk))
            .index_copy(0, active_idx, lp_active.reshape(num_active, topk))
            .reshape(original_labels_shape)
        )
    return lp_full, ent_full


def configure_liger_flsce(
    *,
    max_tokens: int,
    hidden_size: int,
    local_vocab_size: int,
    process_group: dist.ProcessGroup,
    device: torch.device,
) -> bool:
    """Configure the workspace used by the Liger TP-FLSCE backend.

    Args:
        max_tokens: Maximum number of tokens in one invocation.
        hidden_size: Model hidden dimension.
        local_vocab_size: Vocabulary size held by each tensor-parallel rank.
        process_group: Tensor-parallel process group.
        device: Device on which to allocate the workspace.

    Returns:
        Whether the collective configuration succeeded.
    """
    from .liger import configure_liger_flsce as configure

    return configure(
        max_tokens=max_tokens,
        hidden_size=hidden_size,
        local_vocab_size=local_vocab_size,
        process_group=process_group,
        device=device,
    )


def linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    temperature: typing.Optional[float] = 1.0,
    reduction: typing.Optional[str] = "none",
    dist_process_group: typing.Optional[dist.ProcessGroup] = None,
    *,
    bias: typing.Optional[torch.Tensor] = None,
    softcap: typing.Optional[float] = None,
    ignore_index: int = -100,
    impl_backend: str = "triton",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute fused linear projection, target log-probabilities, and token-level Shannon entropy.

    Fuses ``logits = (hidden @ weight.T + bias)`` with optional tanh softcapping
    (``softcap * tanh(logits / softcap)``), temperature scaling (``/ temperature``), online
    softmax, log-probability extraction, and entropy computation so the full
    ``[num_tokens, vocab_size]`` logits tensor does not need to be materialized in device memory
    during forward or backward passes. Supports both single-rank execution and vocabulary-parallel
    tensor parallelism (TP).

    Args:
        hidden (torch.Tensor): Input hidden states of shape ``(..., hidden_size)`` (typically
            ``(num_tokens, hidden_size)`` or ``(batch_size, seq_len, hidden_size)``).
        weight (torch.Tensor): Language-model head weight matrix of shape
            ``(local_vocab_size, hidden_size)``, where ``local_vocab_size = vocab_size // tp_size``
            when ``dist_process_group`` is provided.
        labels (torch.Tensor): Target global vocabulary indices. Supports either single-label
            targets with ``labels.numel() == num_tokens`` (e.g., ``(num_tokens,)`` or
            ``(batch_size, seq_len)``) or multi-label queries of shape ``(..., topk)`` matching
            ``hidden.shape[:-1] + (topk,)`` with ``reduction="none"`` and ``torch.int32`` or
            ``torch.int64`` dtype. ``"liger"`` supports multi-label queries only without a TP
            group: column zero is the target and subsequent columns are selected token IDs.
            Rows whose target (column zero for multi-label queries) equals ``ignore_index``
            are skipped and produce zero outputs and zero gradients across all backends.
        temperature (float, optional): Positive scaling factor dividing the logits before
            softmax. Defaults to ``1.0`` (``None`` is treated as ``1.0``).
        reduction (str, optional): Reduction applied to ``logprobs``. ``"triton"`` supports
            ``"none"``, ``"sum"``, and ``"mean"``; ``"tilelang"`` and ``"liger"`` support
            ``"none"`` only. Note that ``logprobs`` are negative cross-entropy values (``<= 0``),
            and ``entropy`` is always returned unreduced per token. Defaults to ``"none"``.
        dist_process_group (dist.ProcessGroup, optional): Tensor-parallel process group across
            which ``weight`` is sharded along the vocabulary dimension. Note that in TP backward,
            ``hidden`` gradients are rank-local partial sums and must be all-reduced across
            ``dist_process_group`` by the caller when needed (except where handled internally by
            ``"liger"``). Defaults to ``None`` (single rank).
        bias (torch.Tensor, optional): Optional language-model head bias of shape
            ``(local_vocab_size,)`` added to ``hidden @ weight.T`` before softcapping and
            temperature scaling. Supported by ``"triton"`` and ``"tilelang"`` on CUDA GPUs
            and Ascend NPUs. Defaults to ``None``.
        softcap (float, optional): Optional positive finite logit softcapping value
            (e.g., ``final_logit_softcapping``). When set, applies
            ``softcap * tanh(logits / softcap)`` in float32 before dividing by ``temperature``.
            Supported by ``"triton"`` and ``"tilelang"`` on CUDA GPUs and Ascend NPUs.
            Defaults to ``None``.
        ignore_index (int, optional): Target index to skip in projection, log-probability,
            entropy, and backward gradient computation (e.g., prompt, tool-observation, and
            sequence-padding tokens). Defaults to ``-100``.
        impl_backend (str, optional): Kernel implementation backend to dispatch to:
            - ``"triton"``: Triton fused kernel on CUDA GPUs and Ascend NPUs. On AMD gfx950 GPUs
              (MI350X / MI355X) with bfloat16 inputs and ``reduction="none"`` it dispatches to the
              Triton Gluon implementation (``triton/lce_rocm_kernel_gfx950.py``; set
              ``VERL_LCE_TRITON_ROCM_GLUON=0`` to opt out); other ROCm GPUs (e.g. gfx942) and inputs use
              the Triton kernels.
            - ``"tilelang"``: TileLang fused kernel on CUDA GPUs and Ascend NPUs.
            - ``"liger"``: Liger FLSCE / TP-FLSCE kernel (multi-label only without TP).
            Defaults to ``"triton"``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A ``(logprobs, entropy)`` pair in ``torch.float32``:
            - ``logprobs``: Selected target log-probabilities (i.e., ``-cross_entropy``). Has shape
              ``(..., topk)`` for multi-label queries, token-wise shape when ``reduction="none"``
              with single-label targets, or a scalar ``0D`` tensor when ``reduction`` is ``"sum"``
              or ``"mean"``.
            - ``entropy``: Token-level Shannon entropy ``-sum(p * log(p))`` for each hidden row.
    """
    if not isinstance(impl_backend, str):
        raise TypeError(f"impl_backend must be a string, got {type(impl_backend)}")
    if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
        raise TypeError(f"ignore_index must be an int, got {type(ignore_index)}")
    impl_backend = impl_backend.lower()
    if impl_backend == "auto":
        from verl.workers.config.model import resolve_fused_kernel_backend

        impl_backend = resolve_fused_kernel_backend(impl_backend)
    if temperature is None:
        temperature = 1.0
    if reduction is None:
        reduction = "none"

    if impl_backend == "triton":
        if hidden.device.type == "cuda" and torch.version.hip is not None:
            # AMD gfx950: Triton Gluon implementation tuned for the CDNA4 memory hierarchy (160 KiB LDS,
            # direct-to-LDS async copies), which gfx942 cannot satisfy. Unsupported devices / inputs keep
            # the Triton kernels below. Imported lazily: the Gluon kernels load only when selected.
            from .triton.lce_rocm_kernel_gfx950 import use_rocm_gluon

            if use_rocm_gluon(hidden, weight, reduction):
                from .triton.lce_rocm_kernel_gfx950 import linear_cross_entropy as rocm_gluon_lce

                return _call_rocm_gluon_with_ignore_index(
                    rocm_gluon_lce,
                    hidden,
                    weight,
                    labels,
                    float(temperature),
                    dist_process_group,
                    bias,
                    softcap,
                    ignore_index,
                )

        from .triton import linear_cross_entropy as triton_lce

        return triton_lce(
            hidden,
            weight,
            labels,
            float(temperature),
            str(reduction),
            dist_process_group,
            bias,
            softcap,
            ignore_index,
        )

    if impl_backend == "liger":
        from .liger import linear_cross_entropy as liger_lce

        return liger_lce(
            hidden,
            weight,
            labels,
            float(temperature),
            str(reduction),
            dist_process_group,
            bias=bias,
            softcap=softcap,
            ignore_index=ignore_index,
        )

    if impl_backend == "tilelang":
        if hidden.device.type not in ("cuda", "npu"):
            raise RuntimeError("The TileLang linear cross entropy backend requires a CUDA or Ascend NPU device")
        if reduction != "none":
            raise ValueError("The TileLang linear cross entropy backend only supports reduction='none'")

        from .tilelang import linear_cross_entropy as tilelang_lce

        return tilelang_lce(
            hidden,
            weight,
            labels,
            float(temperature),
            dist_process_group,
            bias,
            softcap,
            ignore_index,
        )

    raise ValueError(
        f"Unsupported linear cross entropy backend {impl_backend!r}; choose 'triton', 'liger', or 'tilelang'"
    )


__all__ = ["configure_liger_flsce", "linear_cross_entropy"]
