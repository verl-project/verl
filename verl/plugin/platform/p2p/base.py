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
"""One-sided RDMA READ / WRITE, as much of it as every platform's library agrees on.

The contract is the *intersection* of NIXL (CUDA, ROCm, and vendor NIXL builds) and asymmetric
client/server fabrics such as Ascend CANN HIXL, not their union, so that neither needs a shim
the other cannot honour:

    init -> register every local buffer -> connect_info/add_peer -> read_ranges / write_ranges -> close

Registering local buffers before connecting satisfies fabrics that exchange their memory table at
``connect`` time; symmetric fabrics such as NIXL tolerate it transparently. A remote buffer is a
:class:`RemoteRegion` -- a peer id, a base address and a length -- plus offsets into it, because
that is what every library can turn into descriptors, while none can consume another's descriptor
objects.
"""

from __future__ import annotations

import importlib
import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence

import torch

logger = logging.getLogger(__name__)

__all__ = ["MemHandle", "P2PBackendRegistry", "P2PEngine", "ReadRange", "RemoteRegion", "Role", "WriteRange"]

ReadRange = tuple[int, int, int]
"""``(local offset, remote offset, nbytes)``, relative to a local :class:`MemHandle` and a
:class:`RemoteRegion`."""

WriteRange = tuple[int, int, int]
"""``(local offset, remote offset, nbytes)``, relative to a local :class:`MemHandle` and a
:class:`RemoteRegion` (same tuple layout as :data:`ReadRange`)."""

Role = Literal["target", "initiator"]
"""A ``target`` exposes registered memory via :attr:`MemHandle.remote_region` and must be
reachable (binding a listening port on asymmetric fabrics); an ``initiator`` only issues
one-sided operations."""


@dataclass(frozen=True)
class RemoteRegion:
    """A registered region on a peer: everything needed to read or write any box inside it.

    Travels through the control plane (ZMQ or a Ray actor), so it holds no handles and pickles
    cleanly. It is valid only while the peer that registered it is alive and has not
    re-registered -- see :meth:`P2PEngine.invalidate_peer`.
    """

    peer: str
    """Opaque peer id: a NIXL agent name, a ``"host:port"`` endpoint string, ..."""
    addr: int
    nbytes: int
    kind: str
    """``"host"`` or ``"device"``."""
    dev_id: int = 0


class MemHandle:
    """A local registration. Backends subclass this; callers pass it back to transfer and
    unregister calls, and targets expose it to peers via :attr:`remote_region`."""

    def __init__(self, tensor: torch.Tensor, region: Optional[RemoteRegion] = None):
        if not tensor.is_contiguous():
            raise ValueError(
                f"P2P registration requires a contiguous tensor, got shape={tuple(tensor.shape)} "
                f"stride={tuple(tensor.stride())}"
            )
        self.tensor = tensor
        self.addr = tensor.data_ptr()
        self.nbytes = tensor.numel() * tensor.element_size()
        self.kind = "host" if tensor.device.type == "cpu" else "device"
        self.dev_id = 0 if tensor.device.index is None else tensor.device.index
        self._region: Optional[RemoteRegion] = region
        self._unregistered: bool = False

    @property
    def remote_region(self) -> RemoteRegion:
        """How a peer addresses this registration (valid only on a live ``target`` handle)."""
        if self._unregistered:
            raise RuntimeError("this registration has been unregistered and has no remote_region")
        if self._region is None:
            raise RuntimeError("an initiator has nothing to offer: build the target with role='target'")
        return self._region

    def _invalidate(self) -> None:
        self._region = None
        self._unregistered = True


class P2PEngine(ABC):
    """One-sided RDMA READ and WRITE over whatever fabric the platform has.

    Register slabs before connecting, address peers by byte offsets, and treat a peer id as
    opaque. ``role`` is fixed at construction because a ``target`` on asymmetric fabrics must
    bind a reachable port.
    """

    max_read_bytes = int(os.getenv("VERL_P2P_MAX_READ_BYTES", 512 << 20))
    """Largest single descriptor. Some fabrics serialise one oversized descriptor while NIXL
    pipelines better across several, so the split is shared policy rather than backend-specific."""

    supports_reregister: bool = True
    """Whether buffers can be unregistered and re-registered across persistent peer connections."""

    def __init__(self, role: Role = "initiator", device: str = "cpu", **options: Any):
        self.role = role
        self.device = device
        self.options = options

    # -- memory ------------------------------------------------------------------------------

    @abstractmethod
    def register(self, tensor: torch.Tensor) -> MemHandle:
        """Register one local buffer. Register slabs/buckets rather than individual model
        tensors so fabrics with bounded registration tables stay within budget.

        When ``self.role == "target"``, the returned :class:`MemHandle` exposes its
        :attr:`~MemHandle.remote_region`; on an ``initiator``, accessing it raises.
        """

    @abstractmethod
    def unregister(self, mem: MemHandle) -> None:
        """Release a registration. Failure is logged, never raised: NIXL reports
        ``no available backends for mem type 'DRAM_SEG'`` on teardown in some containers."""

    def _bind_region(self, mem: MemHandle, peer: str) -> None:
        """Attach a :class:`RemoteRegion` to ``mem`` when this engine is a ``target``."""
        if self.role == "target":
            mem._region = RemoteRegion(peer, mem.addr, mem.nbytes, mem.kind, mem.dev_id)

    # -- peers -------------------------------------------------------------------------------

    @abstractmethod
    def connect_info(self) -> bytes:
        """Everything a peer needs to address this engine, exchanged out of band.

        Each distinct engine instance must produce distinct bytes (for example via a unique agent
        name or instance nonce) so peers can detect a restarted target from ``connect_info`` alone.
        """

    @abstractmethod
    def add_peer(self, info: bytes) -> str:
        """Learn a peer from its :meth:`connect_info`; returns its id, as in ``RemoteRegion.peer``."""

    def invalidate_peer(self, peer: str) -> None:  # noqa: B027
        """Forget a peer: it restarted, or a transfer against it failed.

        Every region of that peer is stale afterwards, which defends against a restarted peer
        handing out a virtual address that is still mapped but now holds different data.
        """

    def warmup_peers(self, regions: Sequence[RemoteRegion]) -> None:  # noqa: B027
        """Optionally pre-establish fabric links to ``regions`` after local buffers are registered."""

    # -- transfer ----------------------------------------------------------------------------

    @abstractmethod
    async def read_ranges(self, mem: MemHandle, region: RemoteRegion, ranges: Sequence[ReadRange]) -> None:
        """One batched one-sided READ of ``ranges`` out of ``region`` into ``mem``.

        Returns when every range has landed. Raises on a failed or timed-out transfer, after
        which the local buffer holds undefined bytes and the caller must not use them.
        """

    @abstractmethod
    async def write_ranges(self, mem: MemHandle, region: RemoteRegion, ranges: Sequence[WriteRange]) -> None:
        """One batched one-sided WRITE of ``ranges`` out of ``mem`` into ``region``.

        Returns only after every range has completed (hardware ACK observed), so any out-of-band
        notification sent afterwards on TCP/ZMQ cannot overtake the RDMA payload.
        """

    def quiesce(self, timeout: float = 60.0) -> None:  # noqa: B027
        """Synchronously wait up to ``timeout`` seconds for any cancelled or abandoned in-flight
        transfers to stop touching local registered buffers; raise ``RuntimeError`` if still active.
        """

    @abstractmethod
    def close(self) -> None:
        """Deregister everything, drop every peer, and shut the engine down."""

    # -- shared policy -----------------------------------------------------------------------

    def validate_and_split(
        self,
        mem: MemHandle,
        region: RemoteRegion,
        ranges: Sequence[tuple[int, int, int]],
    ) -> list[tuple[int, int, int]]:
        """Validate ``mem`` registration and ``ranges`` bounds, then split by :attr:`max_read_bytes`."""
        if mem._unregistered:
            raise RuntimeError("local MemHandle has been unregistered")
        out: list[tuple[int, int, int]] = []
        for local, remote, nbytes in ranges:
            if local < 0 or remote < 0 or nbytes < 0:
                raise ValueError(f"P2P range must be non-negative, got {(local, remote, nbytes)}")
            if local + nbytes > mem.nbytes:
                raise ValueError(f"local range [{local}, {local + nbytes}) exceeds MemHandle size {mem.nbytes}")
            if remote + nbytes > region.nbytes:
                raise ValueError(
                    f"remote range [{remote}, {remote + nbytes}) exceeds RemoteRegion size {region.nbytes}"
                )
            if self.max_read_bytes <= 0:
                if nbytes > 0:
                    out.append((local, remote, nbytes))
                continue
            offset = 0
            while offset < nbytes:
                chunk = min(self.max_read_bytes, nbytes - offset)
                out.append((local + offset, remote + offset, chunk))
                offset += chunk
        return out

    def split(self, ranges: Sequence[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
        """``ranges`` with every descriptor cut down to :attr:`max_read_bytes` (``<= 0`` disables splitting)."""
        out: list[tuple[int, int, int]] = []
        for local, remote, nbytes in ranges:
            if self.max_read_bytes <= 0:
                if nbytes > 0:
                    out.append((local, remote, nbytes))
                continue
            offset = 0
            while offset < nbytes:
                chunk = min(self.max_read_bytes, nbytes - offset)
                out.append((local + offset, remote + offset, chunk))
                offset += chunk
        return out


_CORE_BACKENDS = {
    # name -> (module, class). Imported on resolve, never at import time: NIXL and HIXL are
    # optional dependencies and the platform package is imported by everything.
    "nixl": (".backends.nixl", "NixlEngine"),
    "hixl": (".backends.hixl", "HixlEngine"),
    "loopback": (".backends.loopback", "LoopbackEngine"),
}


class P2PBackendRegistry:
    """Name (and vendor) to :class:`P2PEngine` class.

    A platform method alone would not be enough: ROCm's platform class lives in verl core
    (``platform_rocm.py``, a ``PlatformCUDA`` subclass) while AMD's own one-sided library (MoRI-IO)
    lives in ``verl-hardware-plugin``, which does not own that class. Backends therefore register
    by name and, optionally, by vendor::

        @P2PBackendRegistry.register("mori", vendor="amd")
        class MoriEngine(P2PEngine): ...

    Core carries only the contract, this registry, NIXL, HIXL and the loopback backend. Everything
    else plugs in from the plugin repository.
    """

    _by_name: dict[str, type[P2PEngine]] = {}
    _by_vendor: dict[str, str] = {}
    _import_errors: dict[str, ImportError] = {}

    @classmethod
    def register(cls, backend: str, vendor: Optional[str] = None):
        """Register a backend class under `backend`, and as `vendor`'s default if given."""

        def wrapper(engine_cls: type[P2PEngine]) -> type[P2PEngine]:
            cls._by_name[backend] = engine_cls
            if vendor is not None:
                cls._by_vendor[vendor] = backend
            return engine_cls

        return wrapper

    @classmethod
    def get(cls, backend: str) -> Optional[type[P2PEngine]]:
        """The class registered under `backend`, importing a core backend on first use."""
        if backend not in cls._by_name and backend in _CORE_BACKENDS:
            module, name = _CORE_BACKENDS[backend]
            try:
                importlib.import_module(module, __package__)
            except ImportError as e:
                cls._import_errors[backend] = e
                logger.debug("P2P backend %s is unavailable: %s", backend, e)
                return None
        return cls._by_name.get(backend)

    @classmethod
    def resolve(
        cls,
        backend: str = "auto",
        vendor: Optional[str] = None,
        default: Optional[str] = None,
    ) -> Optional[type[P2PEngine]]:
        """The backend class for this platform, or None if it has no one-sided library.

        In order: an explicit `backend`, the one registered for `vendor`, the platform `default`.
        An explicit name that is registered but fails to import raises, because silently falling
        back to another fabric is never what the user asked for.
        """
        if backend and backend != "auto":
            engine_cls = cls.get(backend)
            if engine_cls is None:
                error = cls._import_errors.get(backend)
                raise ValueError(
                    f"P2P backend {backend!r} is not available"
                    + (f": {error}" if error else f", registered backends: {sorted(cls.names())}")
                )
            return engine_cls
        for candidate in (cls._by_vendor.get(vendor or ""), default):
            if candidate:
                engine_cls = cls.get(candidate)
                if engine_cls is not None:
                    return engine_cls
        return None

    @classmethod
    def names(cls) -> set[str]:
        """Every backend name that could be resolved, whether or not it has been imported."""
        return set(cls._by_name) | set(_CORE_BACKENDS)
