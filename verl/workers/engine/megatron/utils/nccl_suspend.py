# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Megatron NCCL communicator suspend/resume via ``megatron.core.parallel_state``.

Reflective walk over ``megatron.core.parallel_state`` named process-group globals;
generic ``ncclCommSuspend`` / ``ncclCommResume`` primitives live in
``verl.utils.distributed.nccl_suspend``. State is module-level (process-scoped) because
``parallel_state`` itself is a process-global module.
"""

from __future__ import annotations

import logging
import os

import torch

from verl.utils.distributed.device import get_device_name
from verl.utils.distributed.nccl_suspend import (
    ResumeResult,
    SuspendResult,
    is_supported,
    resume_batch,
    suspend_batch,
)

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_megatron_suspended: bool = False
_megatron_suspended_handles: list[tuple[str, int]] = []


def _collect_megatron_comms() -> list[tuple[str, int]]:
    """Collect warm NCCL handles from ``megatron.core.parallel_state`` globals.

    Walks ``_*GROUP*`` attrs (skipping ``_*GLOO*``), supports singleton / list /
    dict container shapes, and dedups by ``ncclComm_t`` handle since PyTorch
    may share one communicator across multiple ``ProcessGroup`` objects.
    The default ``WORLD`` communicator is explicitly excluded so trainer/worker
    barriers remain operational while Megatron comms are suspended.

    Raises ``RuntimeError`` if Megatron is not importable. Returns ``[]``
    (with ERROR log) if model parallel is not yet initialized.
    """
    try:
        from megatron.core import parallel_state as ps
    except ImportError as e:
        raise RuntimeError(
            "suspend_nccl_comms=True requires Megatron, but megatron.core is not "
            "importable. Install Megatron or set suspend_nccl_comms=False."
        ) from e

    try:
        if not ps.model_parallel_is_initialized():
            logger.error("Megatron model parallel not initialized; skipping comm collection.")
            return []
    except Exception as e:
        logger.error("Megatron model_parallel_is_initialized check failed: %s", e)
        return []

    device = torch.device(get_device_name())
    handles: list[tuple[str, int]] = []
    seen_ptrs: set[int] = set()

    # Never suspend the default WORLD communicator: trainer/worker barriers
    # (e.g. torch.distributed.barrier() before rollout KV-cache resume) rely on it.
    if torch.distributed.is_initialized() and torch.distributed.group.WORLD is not None:
        try:
            world_backend = torch.distributed.group.WORLD._get_backend(device)
            if hasattr(world_backend, "_comm_ptr"):
                world_ptr = world_backend._comm_ptr()
                if world_ptr:
                    seen_ptrs.add(int(world_ptr))
        except Exception:
            pass

    for attr_name in sorted(dir(ps)):
        if not attr_name.startswith("_") or "GROUP" not in attr_name or "GLOO" in attr_name:
            continue
        attr = getattr(ps, attr_name, None)
        if attr is None:
            continue

        if isinstance(attr, dict):
            items = [(f"{attr_name.lstrip('_')}[{k}]", v) for k, v in attr.items()]
        elif isinstance(attr, list | tuple):
            items = [(f"{attr_name.lstrip('_')}[{i}]", v) for i, v in enumerate(attr)]
        else:
            items = [(attr_name.lstrip("_"), attr)]

        for label, pg in items:
            if pg is None:
                continue
            try:
                backend = pg._get_backend(device)
            except Exception:
                continue
            if not hasattr(backend, "_comm_ptr"):
                continue
            try:
                ptr = backend._comm_ptr()
            except Exception:
                continue
            if ptr == 0 or ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            handles.append((label, int(ptr)))

    logger.info(
        "Discovered %d warm Megatron NCCL comm(s): %s",
        len(handles),
        [name for name, _ in handles],
    )
    return handles


def suspend_via_parallel_state(*, measure_per_comm: bool = False) -> SuspendResult:
    """Suspend all warm NCCL comms reachable via ``megatron.core.parallel_state``.

    Idempotent: returns a no-op result if already suspended.
    """
    global _megatron_suspended, _megatron_suspended_handles

    if not is_supported():
        return SuspendResult(success=False, skipped_reason="nccl_too_old")

    if _megatron_suspended:
        logger.debug("Megatron NCCL comms already suspended; no-op.")
        return SuspendResult(success=False, skipped_reason="already_suspended")

    handles = _collect_megatron_comms()
    if not handles:
        return SuspendResult(success=False, skipped_reason="no_warm_comms")

    result = suspend_batch(handles, measure_per_comm=measure_per_comm)
    if result.success:
        _megatron_suspended = True
        _megatron_suspended_handles = handles
    return result


def resume_via_parallel_state(*, measure_per_comm: bool = False) -> ResumeResult:
    """Resume Megatron NCCL comms suspended by ``suspend_via_parallel_state``.

    Idempotent: returns a no-op result if not suspended.
    """
    global _megatron_suspended

    if not is_supported():
        return ResumeResult(success=False, skipped_reason="nccl_too_old")

    if not _megatron_suspended:
        logger.debug("Megatron NCCL comms not suspended; no-op.")
        return ResumeResult(success=False, skipped_reason="not_suspended")

    handles = _megatron_suspended_handles
    if not handles:
        return ResumeResult(success=False, skipped_reason="no_warm_comms")

    result = resume_batch(handles, measure_per_comm=measure_per_comm)
    if result.success:
        _megatron_suspended = False
    return result
