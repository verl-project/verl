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
"""Minimal target-binds-only ZMQ flow control for ``publish_mode="stream"``.

Only trainers (targets) bind a ZMQ ``ROUTER`` socket; rollout workers (initiators) connect with
``DEALER`` sockets and bind zero ports (no ``VERL_ZMQ_IP`` needed on non-Ray worker processes).

3-message session-scoped protocol::

    reader  -> trainer: ("JOIN",     session_id, reader_id)
    trainer -> reader:  ("READY",    session_id, window_id)
    reader  -> trainer: ("CONSUMED", session_id, window_id)
"""

from __future__ import annotations

import asyncio
import logging
import os
import pickle
import time
from collections import defaultdict
from collections.abc import Awaitable, Sequence
from dataclasses import dataclass
from typing import Any

import zmq
import zmq.asyncio

from verl.utils.distributed.net_utils import get_free_port, is_valid_ipv6_address

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

__all__ = ["StreamInitiatorFlow", "StreamTargetFlow", "gather_fail_fast", "resolve_bind_ip"]


async def gather_fail_fast(coros: Sequence[Awaitable[Any]]) -> list[Any]:
    """Run ``coros`` concurrently; on first error cancel & await all sibling tasks before re-raising."""
    tasks = [asyncio.create_task(c) for c in coros]
    if not tasks:
        return []
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        first_exc: BaseException | None = None
        for t in done:
            exc = asyncio.CancelledError() if t.cancelled() else t.exception()
            if exc is not None and first_exc is None:
                first_exc = exc
        if first_exc is not None:
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            raise first_exc
        return [t.result() for t in tasks]
    except BaseException:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def resolve_bind_ip() -> str:
    """Resolve a reachable IP address for a trainer ZMQ ``ROUTER`` socket."""
    for env_key in ("VERL_ZMQ_IP", "VERL_P2P_HOST"):
        env_ip = os.getenv(env_key)
        if env_ip:
            return env_ip.strip("[]")
    try:
        import ray

        if ray.is_initialized():
            return ray.util.get_node_ip_address().strip("[]")
    except Exception:  # noqa: BLE001
        pass
    return "127.0.0.1"


def _format_tcp_addr(ip: str, port: int) -> tuple[str, bool]:
    clean = ip.strip("[]")
    if is_valid_ipv6_address(clean):
        return f"tcp://[{clean}]:{port}", True
    return f"tcp://{clean}:{port}", False


class StreamTargetFlow:
    """Trainer-side ZMQ ``ROUTER`` coordinating ring-slot readiness and consumption."""

    def __init__(self, *, bind_ip: str | None = None, timeout: float = 300.0) -> None:
        self.ip = bind_ip or resolve_bind_ip()
        self.port, _ = get_free_port(self.ip)
        self.timeout = float(timeout)
        self.addr, is_v6 = _format_tcp_addr(self.ip, self.port)

        ctx = zmq.asyncio.Context.instance()
        self._sock: zmq.asyncio.Socket = ctx.socket(zmq.ROUTER)
        self._sock.setsockopt(zmq.RCVHWM, 0)
        self._sock.setsockopt(zmq.SNDHWM, 0)
        self._sock.setsockopt(zmq.LINGER, 0)
        if is_v6:
            self._sock.setsockopt(zmq.IPV6, 1)
        self._sock.bind(self.addr)

        # session_id -> set of ZMQ router identities that sent JOIN
        self._joined: dict[int, set[bytes]] = defaultdict(set)
        # (session_id, window_id) -> set of ZMQ router identities that sent CONSUMED
        self._consumed: dict[tuple[int, int], set[bytes]] = defaultdict(set)

    async def _recv_one(self, deadline: float) -> None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"StreamTargetFlow timed out after {self.timeout:.1f}s waiting for readers")
        frames = await asyncio.wait_for(self._sock.recv_multipart(), timeout=remaining)
        identity, payload = frames[0], frames[-1]
        kind, session_id, arg = pickle.loads(payload)
        if kind == "JOIN":
            self._joined[int(session_id)].add(identity)
        elif kind == "CONSUMED":
            self._consumed[(int(session_id), int(arg))].add(identity)
        else:
            logger.warning("StreamTargetFlow ignoring unknown message kind %r", kind)

    async def wait_join(self, session_id: int, num_readers: int) -> list[bytes]:
        """Wait until all ``num_readers`` readers have sent ``JOIN(session_id)``."""
        deadline = time.monotonic() + self.timeout
        while len(self._joined[session_id]) < num_readers:
            await self._recv_one(deadline)
        return list(self._joined[session_id])

    async def broadcast_ready(self, session_id: int, window_id: int, readers: list[bytes]) -> None:
        """Notify every joined reader that ``window_id`` is packed and ready to READ."""
        payload = pickle.dumps(("READY", int(session_id), int(window_id)))
        for identity in readers:
            await self._sock.send_multipart([identity, payload])

    async def wait_consumed(self, session_id: int, window_id: int, num_readers: int) -> None:
        """Wait until all ``num_readers`` readers have finished reading ``window_id``."""
        key = (int(session_id), int(window_id))
        deadline = time.monotonic() + self.timeout
        while len(self._consumed[key]) < num_readers:
            await self._recv_one(deadline)

    def clear_session(self, session_id: int) -> None:
        self._joined.pop(session_id, None)
        for key in [k for k in self._consumed if k[0] == session_id]:
            self._consumed.pop(key, None)

    def close(self) -> None:
        if self._sock is not None and not self._sock.closed:
            self._sock.close(linger=0)
        self._joined.clear()
        self._consumed.clear()


@dataclass
class _PendingRecv:
    future: asyncio.Future[list[bytes]]
    waiters: int = 0


class StreamInitiatorFlow:
    """Rollout-side ZMQ ``DEALER`` pool (one per publishing trainer; binds zero ports)."""

    def __init__(self, reader_id: str, *, timeout: float = 300.0) -> None:
        self.reader_id = reader_id
        self.timeout = float(timeout)
        self._sockets: dict[int, zmq.asyncio.Socket] = {}
        self._addrs: dict[int, str] = {}
        self._pending_recvs: dict[int, _PendingRecv] = {}
        # (trainer_rank, session_id) -> set of received ready window_ids
        self._ready: dict[tuple[int, int], set[int]] = defaultdict(set)

    def connect(self, trainer_addrs: dict[int, str]) -> None:
        """Connect (or reconnect on address change) one ``DEALER`` per trainer rank."""
        ctx = zmq.asyncio.Context.instance()
        for rank in list(self._sockets):
            if rank not in trainer_addrs:
                self._disconnect_one(rank)
        for rank, addr in trainer_addrs.items():
            if self._addrs.get(rank) == addr and rank in self._sockets:
                continue
            self._disconnect_one(rank)
            sock = ctx.socket(zmq.DEALER)
            sock.setsockopt(zmq.IDENTITY, f"{self.reader_id}:t{rank}".encode())
            sock.setsockopt(zmq.RCVHWM, 0)
            sock.setsockopt(zmq.SNDHWM, 0)
            sock.setsockopt(zmq.LINGER, 0)
            if "://[" in addr:
                sock.setsockopt(zmq.IPV6, 1)
            sock.connect(addr)
            self._sockets[rank] = sock
            self._addrs[rank] = addr

    def _disconnect_one(self, rank: int) -> None:
        self._addrs.pop(rank, None)
        pending = self._pending_recvs.pop(rank, None)
        if pending is not None:
            future = pending.future
            if not future.cancel() and not future.cancelled():
                future.exception()
        for key in [k for k in self._ready if k[0] == rank]:
            self._ready.pop(key, None)
        sock = self._sockets.pop(rank, None)
        if sock is not None and not sock.closed:
            sock.close(linger=0)

    def _release_recv(self, rank: int, pending: _PendingRecv) -> None:
        pending.waiters -= 1
        future = pending.future

        if self._pending_recvs.get(rank) is not pending:
            return
        if pending.waiters and not future.done():
            return

        del self._pending_recvs[rank]

        if not future.done():
            future.cancel()
            return
        if future.cancelled() or future.exception() is not None:
            return

        # A completed recv has already dequeued the message from ZMQ; record it even if this
        # waiter is being cancelled so sibling or subsequent waiters never lose READY signals.
        kind, msg_session, msg_window = pickle.loads(future.result()[-1])
        if kind == "READY":
            self._ready[(rank, int(msg_session))].add(int(msg_window))
        else:
            logger.warning("StreamInitiatorFlow ignoring unknown message kind %r", kind)

    async def send_join(self, session_id: int) -> None:
        payload = pickle.dumps(("JOIN", int(session_id), self.reader_id))
        for sock in self._sockets.values():
            await sock.send_multipart([payload])

    async def _wait_one_ready(self, rank: int, session_id: int, window_id: int, timeout: float | None = None) -> None:
        key = (rank, int(session_id))
        sock = self._sockets[rank]
        step_timeout = self.timeout if timeout is None else timeout
        deadline = time.monotonic() + step_timeout
        while window_id not in self._ready[key]:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"StreamInitiatorFlow({self.reader_id}) timed out waiting for READY(session={session_id}, "
                    f"window={window_id}) from trainer {rank}"
                )
            pending = self._pending_recvs.get(rank)
            if pending is None:
                pending = _PendingRecv(asyncio.ensure_future(sock.recv_multipart()))
                self._pending_recvs[rank] = pending
            pending.waiters += 1
            future = pending.future
            prev_ready = len(self._ready[key])
            try:
                done, _ = await asyncio.wait((future,), timeout=remaining)
            finally:
                self._release_recv(rank, pending)

            if self._sockets.get(rank) is not sock:
                raise ConnectionError(f"StreamInitiatorFlow({self.reader_id}) lost connection to trainer {rank}")

            if done:
                if future.cancelled():
                    raise ConnectionError(
                        f"StreamInitiatorFlow({self.reader_id}) receive from trainer {rank} was cancelled"
                    )
                future.result()
                if len(self._ready[key]) > prev_ready:
                    deadline = time.monotonic() + step_timeout

    async def wait_ready(self, session_id: int, window_id: int, trainer_ranks: list[int] | None = None) -> None:
        """Wait until every trainer in ``trainer_ranks`` signals ``READY(session_id, window_id)``."""
        ranks = list(self._sockets) if trainer_ranks is None else list(trainer_ranks)
        if len(ranks) == 1:
            await self._wait_one_ready(ranks[0], session_id, window_id)
            return
        await gather_fail_fast([self._wait_one_ready(r, session_id, window_id) for r in ranks])

    async def send_consumed(self, session_id: int, window_id: int, trainer_ranks: list[int] | None = None) -> None:
        """Notify trainers that this reader finished reading ``window_id``."""
        ranks = list(self._sockets) if trainer_ranks is None else list(trainer_ranks)
        payload = pickle.dumps(("CONSUMED", int(session_id), int(window_id)))
        for r in ranks:
            await self._sockets[r].send_multipart([payload])

    def clear_session(self, session_id: int) -> None:
        for key in [k for k in self._ready if k[1] == session_id]:
            self._ready.pop(key, None)

    def close(self) -> None:
        for rank in list(self._sockets):
            self._disconnect_one(rank)
        self._ready.clear()
