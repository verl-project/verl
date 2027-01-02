# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Shared P2P transport, staging buffer, accelerator event, and option helpers for ``sharded_p2p``."""

from __future__ import annotations

import asyncio
import os
from typing import Any

import torch

from verl.plugin.platform import get_platform
from verl.plugin.platform.p2p import P2PBackendRegistry, P2PEngine, Role
from verl.utils.distributed.device import get_device_name, get_torch_device

__all__ = [
    "PUBLISH_MODES",
    "allocate_buffer",
    "copy_tensor_bytes",
    "create_p2p_engine",
    "record_device_event",
    "reject_legacy_write_kwargs",
    "resolve_staging_device",
    "wait_device_event_async",
]

PUBLISH_MODES = ("stream", "snapshot")
_LEGACY_WRITE_KWARGS = frozenset({"ownership", "rollout_dtype", "align", "ack_timeout_s", "notif_timeout_s"})


def _as_uint8_view(tensor: torch.Tensor) -> torch.Tensor:
    """Return a zero-copy ``uint8`` view of a 1-byte tensor without invoking ``Tensor.view``.

    Preserves arbitrary strides (including non-unit last-dim strides) and avoids monkey-patched
    ``Tensor.view`` wrappers (e.g. MegatronAdaptor's ``ensure_contiguous_wrapper`` on Ascend)
    that silently return a detached contiguous copy and discard writes to non-contiguous targets.
    """
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        tensor.untyped_storage(), tensor.storage_offset(), tensor.shape, tensor.stride()
    )


_E8M0_DTYPE = getattr(torch, "float8_e8m0fnu", None)


def copy_tensor_bytes(dst: torch.Tensor, src: torch.Tensor, *, non_blocking: bool = False) -> None:
    """Copy ``src`` into ``dst`` safely for 1-byte dtypes (FP8 / E8M0) that lack strided copy kernels."""
    if (
        dst.element_size() == 1
        and src.element_size() == 1
        and (
            (src.dtype == dst.dtype and dst.dtype != torch.uint8)
            or (_E8M0_DTYPE is not None and {src.dtype, dst.dtype} == {torch.uint8, _E8M0_DTYPE})
        )
    ):
        _as_uint8_view(dst).copy_(_as_uint8_view(src), non_blocking=non_blocking)
    else:
        dst.copy_(src, non_blocking=non_blocking)


def reject_legacy_write_kwargs(kwargs: dict[str, Any]) -> None:
    """Reject removed legacy one-sided WRITE configuration keys with an actionable error."""
    bad = sorted(_LEGACY_WRITE_KWARGS.intersection(kwargs))
    if bad:
        raise ValueError(
            f"Unsupported legacy sharded_p2p WRITE option(s) {bad}; unified one-sided READ sharded_p2p "
            "derives rollout ownership via BoxSource and preserves native shard dtypes."
        )


def record_device_event(device: torch.device) -> Any:
    """Record an accelerator Event on the current stream of ``device`` (or ``None`` on CPU)."""
    if device.type == "cuda":
        ev = torch.cuda.Event()
        ev.record()
        return ev
    if device.type == "npu":
        ev = torch.npu.Event()
        ev.record()
        return ev
    if device.type != "cpu":
        mod = getattr(torch, device.type, None)
        if mod is not None and hasattr(mod, "Event"):
            ev = mod.Event()
            ev.record()
            return ev
    return None


async def wait_device_event_async(event: Any) -> None:
    """Cooperatively wait in asyncio until accelerator ``event`` completes."""
    if event is None:
        return
    if hasattr(event, "query"):
        while not event.query():
            await asyncio.sleep(0.0005)
        return
    event.synchronize()


def resolve_staging_device(device: str, publish_mode: str = "stream") -> str:
    """Resolve ``device="auto"`` to the appropriate staging location for ``publish_mode``."""
    if device != "auto":
        return device
    if publish_mode == "snapshot":
        return "cpu"
    if os.getenv("VERL_P2P_HIXL_HOST_ONLY", "").strip().lower() in ("1", "true", "yes"):
        return "cpu"
    platform = get_platform()
    if platform.is_available():
        hixl_host_only = getattr(platform, "hixl_host_only", None)
        if callable(hixl_host_only) and hixl_host_only():
            return "cpu"
        return platform.device_name
    name = get_device_name()
    if name == "cuda" and torch.cuda.is_available():
        return "cuda"
    if name == "npu":
        try:
            if get_torch_device().is_available():
                return "npu"
        except Exception:  # noqa: BLE001
            pass
    return "cpu"


def _cuda_expandable_segments_enabled() -> bool:
    """Return True if PyTorch's CUDA caching allocator currently has expandable_segments enabled."""
    for env_var in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        conf = os.getenv(env_var, "")
        for item in conf.split(","):
            key, sep, val = item.partition(":")
            if sep and key.strip() == "expandable_segments" and val.strip().lower() in ("true", "1"):
                return True
    try:
        if torch.cuda.is_available():
            dev = torch.cuda.current_device()
            for seg in torch.cuda.memory_snapshot():
                if seg.get("device") == dev and seg.get("is_expandable"):
                    return True
    except Exception:  # noqa: BLE001
        pass
    return False


def allocate_buffer(nbytes: int, device: str) -> torch.Tensor:
    """Allocate a contiguous uint8 staging buffer using platform P2P-registrable allocators.

    Uses ``platform.alloc_pinned_host()`` for host buffers (plain malloc on Ascend 950 host RoCE,
    pinned host on CUDA and Ascend A2/A3) and ``platform.alloc_p2p_device()`` for accelerator
    buffers (dedicated ``torch.npu.MemPool`` on Ascend for HCCS IPC registration). On CUDA,
    temporarily disables ``expandable_segments`` around allocation so NIXL/UCX can obtain valid
    ``cudaIpcGetMemHandle`` handles without requiring CuPy.
    """
    size = max(int(nbytes), 1)
    platform = get_platform()
    if device == "cpu":
        return platform.alloc_pinned_host(size)
    if device == "cuda" and platform.is_available() and platform.device_name == "cuda":
        expseg_was_enabled = _cuda_expandable_segments_enabled()
        if expseg_was_enabled:
            platform.set_allocator_settings("expandable_segments:False")
            platform.empty_cache()
        try:
            return platform.alloc_p2p_device(size)
        finally:
            if expseg_was_enabled:
                platform.set_allocator_settings("expandable_segments:True")
    if platform.is_available() and device == platform.device_name:
        return platform.alloc_p2p_device(size)
    return torch.empty(size, dtype=torch.uint8, device=torch.device(device))


def create_p2p_engine(
    *,
    role: Role,
    device: str,
    p2p_backend: str = "auto",
    **p2p_options: Any,
) -> P2PEngine:
    """Instantiate the platform's L0 :class:`P2PEngine`."""
    platform = get_platform()
    default_backend = platform.default_p2p_backend()
    vendor = platform.vendor_name
    engine_cls = P2PBackendRegistry.resolve(backend=p2p_backend, vendor=vendor, default=default_backend)
    if engine_cls is None:
        raise RuntimeError(
            f"No P2P backend available for sharded_p2p (requested={p2p_backend!r}, "
            f"platform_default={default_backend!r}, registered={sorted(P2PBackendRegistry.names())})"
        )
    return engine_cls(role=role, device=device, **p2p_options)
