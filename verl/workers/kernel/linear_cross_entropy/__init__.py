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
            A target of ``-100`` zeros all outputs and gradients for that row in Liger.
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
        impl_backend (str, optional): Kernel implementation backend to dispatch to:
            - ``"triton"``: Triton fused kernel on CUDA GPUs and Ascend NPUs.
            - ``"tilelang"``: TileLang fused kernel on CUDA GPUs and Ascend NPUs.
            - ``"liger"``: Liger FLSCE / TP-FLSCE kernel (multi-label only without TP).
            - ``"gluon"``: Triton Gluon fused kernel on AMD gfx950 GPUs (ROCm only, ``reduction="none"``,
              any ``hidden_size``; unaligned H is zero-padded to a multiple of 128 internally).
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
    impl_backend = impl_backend.lower()
    if impl_backend == "auto":
        from verl.workers.config.model import resolve_fused_kernel_backend

        impl_backend = resolve_fused_kernel_backend(impl_backend)
    if temperature is None:
        temperature = 1.0
    if reduction is None:
        reduction = "none"

    if impl_backend == "triton":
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
        )

    if impl_backend == "gluon":
        # ROCm-only backend (Triton Gluon with explicit AMD CDNA4 MFMA layouts), tuned for gfx950 (MI350X / MI355X).
        # Imported lazily so that the gluon kernels and their Triton compile hook are only loaded when selected.
        if hidden.device.type != "cuda" or torch.version.hip is None:
            raise RuntimeError("The Gluon linear cross entropy backend requires a ROCm GPU")
        arch = getattr(torch.cuda.get_device_properties(hidden.device), "gcnArchName", "")
        if not arch.startswith("gfx950"):
            raise RuntimeError(
                f"The Gluon linear cross entropy backend requires an AMD gfx950 GPU (MI350X / MI355X), got {arch!r}"
            )
        if reduction != "none":
            raise ValueError("The Gluon linear cross entropy backend only supports reduction='none'")

        from .gluon import linear_cross_entropy as gluon_lce

        return gluon_lce(
            hidden,
            weight,
            labels,
            float(temperature),
            dist_process_group,
            bias,
            softcap,
        )

    raise ValueError(
        f"Unsupported linear cross entropy backend {impl_backend!r}; choose 'triton', 'liger', 'tilelang', or 'gluon'"
    )


__all__ = ["configure_liger_flsce", "linear_cross_entropy"]
