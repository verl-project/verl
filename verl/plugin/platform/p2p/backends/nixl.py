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
"""NIXL backend: the CUDA default, inherited by ROCm (which has a ``nixl_rocm`` wheel).

NIXL is symmetric -- an agent is addressed by its name plus an opaque metadata blob, and only the
initiator calls ``add_remote_agent`` -- so ``role`` changes nothing here. What does matter is the
container's RoCE devices: a NIC whose GID table is all zeros is visible but unusable, and
``nixl_agent()`` dies inside ``uct_iface_open(rc_verbs/mlx5_bond_7:1): Address not valid`` when
UCX tries to open it. Filtering those out, and binding one NIC per local rank, is the difference
between 20-28 GiB/s per peer and 1.3-2.1 GiB/s with every bond shared by every rank.
"""

from __future__ import annotations

import asyncio
import logging
import os
import pickle
import time
import uuid
from typing import Any, Literal, Optional, Sequence

import nixl._api as nixl_api
import torch

from ..base import MemHandle, P2PBackendRegistry, P2PEngine, ReadRange, RemoteRegion, Role, WriteRange
from ..utils import configure_ucx

logger = logging.getLogger(__name__)

__all__ = ["NixlEngine"]


class _NixlMem(MemHandle):
    def __init__(self, agent, tensor: torch.Tensor):
        super().__init__(tensor)
        self.descs = agent.register_memory(tensor)
        self.mem_type = "DRAM" if self.kind == "host" else "VRAM"


@P2PBackendRegistry.register("nixl")
class NixlEngine(P2PEngine):
    """One NIXL agent, reading and writing by ``(address, length)`` descriptors built from offsets.

    Args:
        role: Unused by NIXL, part of the contract for asymmetric fabrics (e.g. HIXL).
        device: Where this engine's buffers live; NIXL learns the memory type per registration.
        backends: NIXL plugins to load, ``("UCX",)`` by default.
        name: Agent name; a fresh unique one by default.
        xfer_timeout: Seconds one batched transfer may take before it is abandoned and the peer
            dropped (defaults to ``VERL_P2P_XFER_TIMEOUT`` or ``300``).
    """

    def __init__(
        self,
        role: Role = "initiator",
        device: str = "cpu",
        backends: Sequence[str] = ("UCX",),
        name: Optional[str] = None,
        xfer_timeout: float = float(os.getenv("VERL_P2P_XFER_TIMEOUT", 300)),
        **options,
    ):
        super().__init__(role=role, device=device, **options)
        if torch.cuda.is_available():
            # UCX reads the active CUDA context on this thread when opening its CUDA transport
            # to pick the nearest NIC (verl PR #8395 / 1fe78ada); with no context it falls back to
            # "unknown" and spreads lanes across remote PCIe switches at a fraction of line rate.
            # Establish the context before configure_ucx() so PCIe topology probing sees the active GPU.
            torch.zeros(1, device=torch.cuda.current_device())
        configure_ucx()
        self.xfer_timeout = xfer_timeout
        self.name = name or f"verl-p2p-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.agent = nixl_api.nixl_agent(self.name, nixl_api.nixl_agent_config(backends=list(backends)))
        self.peers: set[str] = set()
        self.mems: list[_NixlMem] = []
        self._active_handles: set[Any] = set()
        self._active_outcomes: dict[Any, list[tuple[str, Any]]] = {}
        self._orphans: list[Any] = []

    def register(self, tensor: torch.Tensor) -> _NixlMem:
        mem = _NixlMem(self.agent, tensor)
        self._bind_region(mem, self.name)
        self.mems.append(mem)
        return mem

    def unregister(self, mem: _NixlMem) -> None:
        try:
            self.agent.deregister_memory(mem.descs)
        except Exception as e:  # NIXL reports no backend for DRAM_SEG on teardown in some setups
            logger.warning("NIXL deregister_memory failed, continuing: %s", e)
        mem._invalidate()
        if mem in self.mems:
            self.mems.remove(mem)

    def connect_info(self) -> bytes:
        return pickle.dumps((self.name, self.agent.get_agent_metadata()))

    def add_peer(self, info: bytes) -> str:
        name, metadata = pickle.loads(info)
        if name not in self.peers:
            self.agent.add_remote_agent(metadata)
            self.peers.add(name)
        return name

    def invalidate_peer(self, peer: str) -> None:
        if peer in self.peers:
            try:
                self.agent.remove_remote_agent(peer)
            except Exception as e:
                logger.warning("NIXL remove_remote_agent(%s) failed, continuing: %s", peer, e)
            self.peers.discard(peer)

    def _is_proc(self, handle: Any) -> bool:
        try:
            return self.agent.check_xfer_state(handle) == "PROC"
        except Exception:
            return False

    def _release_handle(self, handle: Any) -> None:
        self._active_handles.discard(handle)
        self._active_outcomes.pop(handle, None)
        try:
            self.agent.release_xfer_handle(handle)
        except Exception as e:
            logger.warning("NIXL release_xfer_handle failed, continuing: %s", e)

    def _reap_orphans(self, include_active: bool = False) -> None:
        if self._orphans:
            still_orphans: list[Any] = []
            for h in self._orphans:
                if self._is_proc(h):
                    still_orphans.append(h)
                else:
                    self._release_handle(h)
            self._orphans = still_orphans
        if include_active and self._active_handles:
            for h in list(self._active_handles):
                try:
                    state = self.agent.check_xfer_state(h)
                except Exception as exc:
                    outcome = self._active_outcomes.pop(h, None)
                    if outcome is not None:
                        outcome.append(("EXCEPTION", str(exc)))
                    self._release_handle(h)
                    continue
                if state != "PROC":
                    outcome = self._active_outcomes.pop(h, None)
                    if outcome is not None:
                        outcome.append(("STATE", state))
                    self._release_handle(h)

    def quiesce(self, timeout: float = 60.0) -> None:
        """Wait for cancelled/abandoned UCX transfers to leave ``PROC`` before reusing buffers."""
        if not self._orphans and not self._active_handles:
            return
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            self._reap_orphans(include_active=True)
            if not self._orphans and not self._active_handles:
                return
            if time.monotonic() > deadline:
                n = len(set(self._orphans) | self._active_handles)
                raise RuntimeError(f"NIXL transfers still running after {timeout}s ({n} handle(s))")
            time.sleep(0.001)

    async def _xfer_ranges(
        self,
        op: Literal["READ", "WRITE"],
        mem: _NixlMem,
        region: RemoteRegion,
        ranges: Sequence[tuple[int, int, int]],
    ) -> None:
        ranges = self.validate_and_split(mem, region, ranges)
        if not ranges:
            return
        if region.peer not in self.peers:
            raise RuntimeError(f"NIXL: peer {region.peer} is unknown; add_peer() before {op.lower()}ing")
        self._reap_orphans()
        local = self.agent.get_xfer_descs([(mem.addr + lo, n, mem.dev_id) for lo, _ro, n in ranges], mem.mem_type)
        remote = self.agent.get_xfer_descs(
            [(region.addr + ro, n, region.dev_id) for _lo, ro, n in ranges],
            "DRAM" if region.kind == "host" else "VRAM",
        )
        handle = self.agent.initialize_xfer(op, local, remote, region.peer, b"")
        reaped: list[tuple[str, Any]] = []
        self._active_handles.add(handle)
        self._active_outcomes[handle] = reaped
        deadline = time.monotonic() + self.xfer_timeout if self.xfer_timeout > 0 else None
        state = "PROC"
        try:
            state = self.agent.transfer(handle)
            while state != "DONE":
                if state == "ERR":
                    raise RuntimeError(f"NIXL {op} against {region.peer} failed")
                if deadline is not None and time.monotonic() > deadline:
                    self.invalidate_peer(region.peer)
                    raise TimeoutError(f"NIXL {op} against {region.peer} took longer than {self.xfer_timeout}s")
                await asyncio.sleep(0)
                if reaped or handle not in self._active_handles or self._active_outcomes.get(handle) is not reaped:
                    # Already drained and released by a synchronous quiesce().
                    if not reaped:
                        raise RuntimeError(f"NIXL {op} against {region.peer} was aborted before DONE")
                    kind, detail = reaped[0]
                    if kind == "STATE":
                        if detail == "DONE":
                            return
                        if detail == "ERR":
                            raise RuntimeError(f"NIXL {op} against {region.peer} failed")
                        raise RuntimeError(f"NIXL {op} against {region.peer} returned unexpected state={detail!r}")
                    raise RuntimeError(f"NIXL check_xfer_state({region.peer}) raised: {detail}")
                state = self.agent.check_xfer_state(handle)
        finally:
            if self._active_outcomes.get(handle) is reaped:
                self._active_outcomes.pop(handle, None)
                if handle in self._active_handles:
                    # Releasing a still-running UCX handle only requests cancellation while DMA may
                    # still touch the registered buffer; park it until quiesce() observes it leave PROC.
                    if state == "PROC" and self._is_proc(handle):
                        self._active_handles.discard(handle)
                        if handle not in self._orphans:
                            self._orphans.append(handle)
                    else:
                        self._release_handle(handle)

    async def read_ranges(self, mem: _NixlMem, region: RemoteRegion, ranges: Sequence[ReadRange]) -> None:
        await self._xfer_ranges("READ", mem, region, ranges)

    async def write_ranges(self, mem: _NixlMem, region: RemoteRegion, ranges: Sequence[WriteRange]) -> None:
        await self._xfer_ranges("WRITE", mem, region, ranges)

    def close(self) -> None:
        self._reap_orphans()
        for mem in list(self.mems):
            self.unregister(mem)
        for peer in list(self.peers):
            self.invalidate_peer(peer)
