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
"""Loopback backend: the same contract over a socket, so CI can exercise it without a fabric.

The point is not speed. Everything above :class:`~verl.plugin.platform.p2p.base.P2PEngine` --
slab/bucket layouts, read/write plans, leases, the torn-read fence, a peer restarting --
is hardware-independent, and without this backend none of it could be tested on a CPU runner.

It enforces a strict target/initiator split: a target serves reads and writes against its
registered regions from a background thread, an initiator issues them by address, and any access
outside a registered region is refused rather than quietly dereferenced. That keeps asymmetric
fabrics (such as Ascend HIXL) honest in CPU CI.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import ctypes
import logging
import os
import pickle
import socket
import struct
import threading
from typing import Optional, Sequence

import torch

from ..base import MemHandle, P2PBackendRegistry, P2PEngine, ReadRange, RemoteRegion, Role, WriteRange

logger = logging.getLogger(__name__)

__all__ = ["LoopbackEngine"]

_OP_READ = 1
_OP_WRITE = 2
_HEADER = struct.Struct("!BI")
_RANGE = struct.Struct("!QQ")
_WRITE_OK = b"\x00"
_WRITE_ERR = b"\x01"


def _recv_exactly(sock: socket.socket, nbytes: int) -> bytes:
    chunks, got = [], 0
    while got < nbytes:
        chunk = sock.recv(min(1 << 20, nbytes - got))
        if not chunk:
            raise ConnectionError(f"peer closed after {got} of {nbytes} bytes")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


class _LoopbackMem(MemHandle):
    def __init__(self, tensor: torch.Tensor):
        super().__init__(tensor)
        # Device buffers are served through a host staging copy: the server thread has no
        # stream of its own, and the point here is correctness, not bandwidth.
        self.host = tensor if tensor.device.type == "cpu" else None


@P2PBackendRegistry.register("loopback")
class LoopbackEngine(P2PEngine):
    """One-sided reads and writes over TCP, for tests and for platforms with no RDMA library.

    Args:
        role: ``target`` binds a port and serves its registered regions; ``initiator`` only issues
            operations. A ``target`` can also initiate operations to other ``target`` peers.
        device: Where this engine's buffers live.
        host: Address the target binds and advertises (defaults to ``VERL_P2P_HOST`` or
            ``"127.0.0.1"``).
        port: Target port; 0 (the default) picks a free one.
    """

    def __init__(
        self,
        role: Role = "initiator",
        device: str = "cpu",
        host: Optional[str] = None,
        port: int = 0,
        **options,
    ):
        super().__init__(role=role, device=device, **options)
        raw_host = host or os.environ.get("VERL_P2P_HOST", "127.0.0.1")
        self.host = raw_host.strip("[]")
        self.mems: list[_LoopbackMem] = []
        self._lock = threading.Lock()
        self._server: Optional[socket.socket] = None
        self._clients: dict[str, socket.socket] = {}
        self._client_locks: dict[str, threading.Lock] = {}
        self._peers: set[str] = set()
        self._closing = threading.Event()
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="verl-p2p-lb")
        self._inflight_futs: set[concurrent.futures.Future] = set()
        self._instance_nonce = f"{os.getpid()}-{id(self):x}"
        if role == "target":
            family, socktype, proto, _, sockaddr = socket.getaddrinfo(self.host, port, type=socket.SOCK_STREAM)[0]
            self._server = socket.socket(family, socktype, proto)
            self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._server.bind(sockaddr)
            self._server.listen(64)
            bound_host, bound_port = self._server.getsockname()[:2]
            self.name = f"[{bound_host}]:{bound_port}" if ":" in bound_host else f"{bound_host}:{bound_port}"
            threading.Thread(target=self._serve, name="verl-p2p-loopback", daemon=True).start()
        else:
            host_fmt = f"[{self.host}]" if ":" in self.host else self.host
            self.name = f"{host_fmt}:0-{self._instance_nonce}"

    # -- target side -------------------------------------------------------------------------

    def _serve(self) -> None:
        while not self._closing.is_set():
            try:
                conn, _addr = self._server.accept()
            except OSError:
                return
            threading.Thread(target=self._serve_one, args=(conn,), daemon=True).start()

    def _serve_one(self, conn: socket.socket) -> None:
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while not self._closing.is_set():
                try:
                    header = _recv_exactly(conn, _HEADER.size)
                    op, count = _HEADER.unpack(header)
                except (ConnectionError, OSError):
                    return
                if op == _OP_READ:
                    try:
                        payload = _recv_exactly(conn, count * _RANGE.size)
                        for i in range(count):
                            addr, nbytes = _RANGE.unpack_from(payload, i * _RANGE.size)
                            conn.sendall(self._bytes_at(addr, nbytes))
                    except (ConnectionError, OSError):
                        return
                    except ValueError as e:
                        logger.error("loopback target %s refused a read: %s", self.name, e)
                        return
                elif op == _OP_WRITE:
                    try:
                        for _ in range(count):
                            hdr = _recv_exactly(conn, _RANGE.size)
                            addr, nbytes = _RANGE.unpack(hdr)
                            data = _recv_exactly(conn, nbytes)
                            self._write_at(addr, data)
                        conn.sendall(_WRITE_OK)
                    except (ConnectionError, OSError):
                        return
                    except ValueError as e:
                        logger.error("loopback target %s refused a write: %s", self.name, e)
                        try:
                            conn.sendall(_WRITE_ERR)
                        except OSError:
                            pass
                        return
                else:
                    logger.error("loopback target %s received unknown op %s", self.name, op)
                    return

    def _find_mem(self, addr: int, nbytes: int) -> _LoopbackMem:
        with self._lock:
            mems = list(self.mems)
        for mem in mems:
            if mem.addr <= addr and addr + nbytes <= mem.addr + mem.nbytes:
                return mem
        raise ValueError(f"[{addr:#x}, {addr + nbytes:#x}) is in no registered region")

    def _bytes_at(self, addr: int, nbytes: int) -> bytes:
        mem = self._find_mem(addr, nbytes)
        if mem.host is not None:
            return ctypes.string_at(addr, nbytes)
        offset = addr - mem.addr
        return mem.tensor.view(-1).view(torch.uint8)[offset : offset + nbytes].cpu().numpy().tobytes()

    def _write_at(self, addr: int, data: bytes) -> None:
        nbytes = len(data)
        if nbytes == 0:
            self._find_mem(addr, 0)
            return
        mem = self._find_mem(addr, nbytes)
        offset = addr - mem.addr
        src = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        mem.tensor.view(-1).view(torch.uint8)[offset : offset + nbytes].copy_(src)

    # -- contract ----------------------------------------------------------------------------

    def register(self, tensor: torch.Tensor) -> _LoopbackMem:
        mem = _LoopbackMem(tensor)
        if self._server is not None:
            self._bind_region(mem, self.name)
        with self._lock:
            self.mems.append(mem)
        return mem

    def unregister(self, mem: _LoopbackMem) -> None:
        mem._invalidate()
        with self._lock:
            if mem in self.mems:
                self.mems.remove(mem)

    def connect_info(self) -> bytes:
        return pickle.dumps((self.name, self._instance_nonce))

    def add_peer(self, info: bytes) -> str:
        unpacked = pickle.loads(info)
        peer = unpacked[0] if isinstance(unpacked, tuple) else unpacked
        with self._lock:
            self._peers.add(peer)
            self._client_locks.setdefault(peer, threading.Lock())
        return peer

    def invalidate_peer(self, peer: str) -> None:
        with self._lock:
            self._peers.discard(peer)
            sock = self._clients.pop(peer, None)
            self._client_locks.pop(peer, None)
        if sock is not None:
            sock.close()

    def _client(self, peer: str) -> tuple[socket.socket, threading.Lock]:
        with self._lock:
            sock = self._clients.get(peer)
            lock = self._client_locks.setdefault(peer, threading.Lock())
        if sock is None:
            host_part, port_part = peer.rsplit(":", 1)
            host = host_part.strip("[]")
            port = int(port_part.split("-", 1)[0])
            if port == 0:
                raise RuntimeError(f"peer {peer} never bound a port; it was built as an initiator")
            sock = socket.create_connection((host, port))
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self._lock:
                if peer in self._clients:
                    sock.close()
                    sock = self._clients[peer]
                else:
                    self._clients[peer] = sock
        return sock, lock

    def _drop_client_sock(self, peer: str, bad_sock: socket.socket) -> None:
        with self._lock:
            if self._clients.get(peer) is bad_sock:
                self._clients.pop(peer, None)
        try:
            bad_sock.close()
        except OSError:
            pass

    def _read_blocking(self, mem: _LoopbackMem, region: RemoteRegion, ranges: Sequence[ReadRange]) -> None:
        sock, lock = self._client(region.peer)
        with lock:
            try:
                request = [_HEADER.pack(_OP_READ, len(ranges))]
                for _lo, ro, n in ranges:
                    request.append(_RANGE.pack(region.addr + ro, n))
                sock.sendall(b"".join(request))
                dst_u8 = mem.tensor.view(-1).view(torch.uint8)
                for lo, _ro, n in ranges:
                    data = _recv_exactly(sock, n)
                    if n:
                        dst_u8[lo : lo + n].copy_(torch.frombuffer(bytearray(data), dtype=torch.uint8))
            except Exception:
                self._drop_client_sock(region.peer, sock)
                raise

    def _write_blocking(self, mem: _LoopbackMem, region: RemoteRegion, ranges: Sequence[WriteRange]) -> None:
        sock, lock = self._client(region.peer)
        with lock:
            try:
                src_u8 = mem.tensor.view(-1).view(torch.uint8)
                parts = [_HEADER.pack(_OP_WRITE, len(ranges))]
                for lo, ro, n in ranges:
                    parts.append(_RANGE.pack(region.addr + ro, n))
                    if mem.host is not None:
                        parts.append(ctypes.string_at(mem.addr + lo, n))
                    else:
                        parts.append(src_u8[lo : lo + n].cpu().numpy().tobytes())
                sock.sendall(b"".join(parts))
                status = _recv_exactly(sock, 1)
                if status != _WRITE_OK:
                    raise ConnectionError(f"loopback target {region.peer} refused write outside registered region")
            except Exception:
                self._drop_client_sock(region.peer, sock)
                raise

    async def _run_in_pool(self, fn, *args) -> None:
        fut = self._executor.submit(fn, *args)
        with self._lock:
            self._inflight_futs.add(fut)
        fut.add_done_callback(lambda f: self._discard_fut(f))
        await asyncio.wrap_future(fut)

    def _discard_fut(self, fut: concurrent.futures.Future) -> None:
        with self._lock:
            self._inflight_futs.discard(fut)

    async def read_ranges(self, mem: _LoopbackMem, region: RemoteRegion, ranges: Sequence[ReadRange]) -> None:
        ranges = self.validate_and_split(mem, region, ranges)
        if not ranges:
            return
        if region.peer not in self._peers:
            raise RuntimeError(f"loopback: peer {region.peer} is unknown; add_peer() before reading")
        await self._run_in_pool(self._read_blocking, mem, region, ranges)

    async def write_ranges(self, mem: _LoopbackMem, region: RemoteRegion, ranges: Sequence[WriteRange]) -> None:
        ranges = self.validate_and_split(mem, region, ranges)
        if not ranges:
            return
        if region.peer not in self._peers:
            raise RuntimeError(f"loopback: peer {region.peer} is unknown; add_peer() before writing")
        await self._run_in_pool(self._write_blocking, mem, region, ranges)

    def quiesce(self, timeout: float = 60.0) -> None:
        with self._lock:
            pending = set(self._inflight_futs)
        if not pending:
            return
        _done, not_done = concurrent.futures.wait(pending, timeout=max(0.0, timeout))
        if not_done:
            raise RuntimeError(f"loopback transfers still running after {timeout}s ({len(not_done)} in flight)")

    def close(self) -> None:
        self._closing.set()
        for peer in list(self._clients):
            self.invalidate_peer(peer)
        if self._server is not None:
            self._server.close()
            self._server = None
        self._executor.shutdown(wait=False)
        with self._lock:
            for mem in self.mems:
                mem._invalidate()
            self.mems = []
