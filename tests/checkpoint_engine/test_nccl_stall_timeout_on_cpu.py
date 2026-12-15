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
"""CPU tests for the NCCL checkpoint engine's stall timeout and abort propagation.

Every rank runs on its own thread and event loop, sharing an in-process stand-in for the NCCL
group: `broadcast` only enqueues, and `torch.cuda.synchronize` blocks until the peers have done
their side, so a rank that stops participating hangs its peers exactly where NCCL would.
"""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import zmq

from verl.checkpoint_engine import CheckpointEngineAbortedError, CheckpointEngineStallError
from verl.checkpoint_engine import nccl_checkpoint_engine as nccl_module
from verl.checkpoint_engine.nccl_checkpoint_engine import NCCLCheckpointEngine

BUCKET_SIZE = 64
TOPIC = "bucket_metadata"


class _FabricClosed(RuntimeError):
    pass


class _Fabric:
    """Broadcast group stand-in. The source's sync completes once every receiver took the bucket."""

    def __init__(self, num_receivers: int) -> None:
        self.num_receivers = num_receivers
        self.cond = threading.Condition()
        self.payloads: dict[int, bytes] = {}
        self.taken = collections.Counter()
        self.pending = collections.defaultdict(list)
        self.next_seq = collections.Counter()
        self.closed = False
        self.local = threading.local()

    def bind(self, rank: int) -> None:
        self.local.rank = rank

    def broadcast(self, tensor, src_rank: int, group_name: str) -> None:
        rank = self.local.rank
        with self.cond:
            seq = self.next_seq[rank]
            self.next_seq[rank] += 1
            if rank == src_rank:
                self.payloads[seq] = np.asarray(tensor).tobytes()
                self.cond.notify_all()
            self.pending[rank].append((seq, tensor))

    def synchronize(self, device=None) -> None:
        rank = self.local.rank
        with self.cond:
            ops, self.pending[rank] = self.pending[rank], []
            for seq, tensor in ops:
                if rank == 0:
                    self._wait(lambda seq=seq: self.taken[seq] == self.num_receivers)
                    continue
                self._wait(lambda seq=seq: seq in self.payloads)
                tensor.copy_(torch.frombuffer(bytearray(self.payloads[seq]), dtype=torch.uint8))
                self.taken[seq] += 1
                self.cond.notify_all()

    def _wait(self, ready) -> None:
        self.cond.wait_for(lambda: self.closed or ready())
        if self.closed:
            raise _FabricClosed()

    def close(self) -> None:
        with self.cond:
            self.closed = True
            self.cond.notify_all()


@pytest.fixture
def fabric(monkeypatch):
    fabric = _Fabric(num_receivers=2)
    monkeypatch.setattr(nccl_module, "collective", SimpleNamespace(broadcast=fabric.broadcast))
    monkeypatch.setattr(nccl_module, "cp", SimpleNamespace(asarray=np.asarray))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", fabric.synchronize)
    yield fabric
    fabric.close()


@pytest.fixture
def sockets():
    """One publisher and two subscribers, connected before the test starts."""
    context = zmq.Context()
    context.setsockopt(zmq.LINGER, 0)
    publisher = context.socket(zmq.XPUB)
    publisher.setsockopt(zmq.XPUB_VERBOSE, 1)  # report the second, identical subscription too
    port = publisher.bind_to_random_port("tcp://127.0.0.1")
    subscribers = []
    try:
        for _ in range(2):
            sub = context.socket(zmq.SUB)
            sub.connect(f"tcp://127.0.0.1:{port}")
            sub.setsockopt_string(zmq.SUBSCRIBE, TOPIC)
            subscribers.append(sub)
        # XPUB sees each subscription, so nothing published later is dropped as a slow join.
        for _ in subscribers:
            assert publisher.poll(5000), "subscriber did not connect"
            publisher.recv()
        yield publisher, subscribers
    finally:
        context.destroy()


def _engine(rank: int, socket: zmq.Socket, stall_timeout_s: float) -> NCCLCheckpointEngine:
    engine = NCCLCheckpointEngine(bucket_size=BUCKET_SIZE, stall_timeout_s=stall_timeout_s)
    engine.rank, engine.world_size, engine.num_senders = rank, 3, 1
    engine.socket = socket
    if rank == 0:
        engine.send_buf, engine.recv_buf = np.zeros(BUCKET_SIZE, np.uint8), np.zeros(BUCKET_SIZE, np.uint8)
    else:
        engine.send_buf = torch.zeros(BUCKET_SIZE, dtype=torch.uint8)
        engine.recv_buf = torch.zeros(BUCKET_SIZE, dtype=torch.uint8)
    return engine


def _weights() -> dict[str, torch.Tensor]:
    # 40 + 40 + 100 bytes in 64-byte buckets: [a], [b], [c 0:64], [c 64:100].
    return {
        "a": torch.arange(10, dtype=torch.float32),
        "b": torch.arange(10, 20, dtype=torch.float32),
        "c": torch.arange(25, dtype=torch.float32) * -1,
    }


async def _receive(engine: NCCLCheckpointEngine, stop_after: int | None = None) -> dict[str, torch.Tensor]:
    received = {}
    async for name, weight in engine.receive_weights():
        received[name] = weight.clone()
        if stop_after is not None and len(received) == stop_after:
            break
    return received


def _run_ranks(fabric: _Fabric, coros: dict, timeout: float = 30.0) -> dict:
    """Run each rank's coroutine on its own thread and loop; return its result or its exception."""
    outcomes = {rank: concurrent.futures.Future() for rank in coros}
    executors = {
        rank: concurrent.futures.ThreadPoolExecutor(max_workers=4, initializer=fabric.bind, initargs=(rank,))
        for rank in coros
    }

    def run(rank: int, make_coro) -> None:
        fabric.bind(rank)
        loop = asyncio.new_event_loop()
        loop.set_default_executor(executors[rank])

        async def main():
            start = time.monotonic()
            try:
                result = await make_coro()
            except Exception as e:
                result = e
            outcomes[rank].set_result((result, time.monotonic() - start))

        try:
            loop.run_until_complete(main())
        finally:
            loop.close()

    threads = [threading.Thread(target=run, args=(rank, make_coro), daemon=True) for rank, make_coro in coros.items()]
    for thread in threads:
        thread.start()
    try:
        return {rank: outcome.result(timeout=timeout) for rank, outcome in outcomes.items()}
    finally:
        # Release syncs left waiting on a peer that is gone, then wait for every worker thread so
        # none is still using a socket when the fixture closes it.
        fabric.close()
        for thread in threads:
            thread.join(timeout=5)
        for executor in executors.values():
            executor.shutdown(wait=True)


def test_multi_bucket_sync_delivers_every_weight(fabric, sockets):
    publisher, (sub1, sub2) = sockets
    weights = _weights()
    sender = _engine(0, publisher, stall_timeout_s=30)
    receivers = [_engine(1, sub1, stall_timeout_s=30), _engine(2, sub2, stall_timeout_s=30)]

    outcomes = _run_ranks(
        fabric,
        {
            0: lambda: sender.send_weights(iter(weights.items())),
            1: lambda: _receive(receivers[0]),
            2: lambda: _receive(receivers[1]),
        },
    )

    assert outcomes[0][0] is None
    for rank in (1, 2):
        received, _ = outcomes[rank]
        assert received.keys() == weights.keys()
        for name, weight in weights.items():
            torch.testing.assert_close(received[name], weight)


def test_sender_failure_reaches_receivers_before_the_deadline(fabric, sockets):
    publisher, (sub1, sub2) = sockets
    weights = _weights()

    def failing_weights():
        yield "a", weights["a"]
        yield "b", weights["b"]
        raise RuntimeError("export failed on layer 7")

    stall_timeout_s = 30
    sender = _engine(0, publisher, stall_timeout_s)
    receivers = [_engine(1, sub1, stall_timeout_s), _engine(2, sub2, stall_timeout_s)]

    outcomes = _run_ranks(
        fabric,
        {
            0: lambda: sender.send_weights(failing_weights()),
            1: lambda: _receive(receivers[0]),
            2: lambda: _receive(receivers[1]),
        },
    )

    sender_error, _ = outcomes[0]
    assert isinstance(sender_error, RuntimeError) and "layer 7" in str(sender_error)
    for rank in (1, 2):
        error, elapsed = outcomes[rank]
        assert isinstance(error, CheckpointEngineAbortedError)
        assert "RuntimeError: export failed on layer 7" in str(error)
        assert elapsed < stall_timeout_s / 3


def test_silent_sender_times_out_receivers(fabric, sockets):
    publisher, (sub1, sub2) = sockets
    weights = _weights()
    receivers_done = threading.Event()
    finished = []

    async def stuck_weights():
        yield "a", weights["a"]
        yield "b", weights["b"]
        # The trainer stops producing without raising, until the receivers have given up.
        await asyncio.get_running_loop().run_in_executor(None, receivers_done.wait)
        raise RuntimeError("trainer resumed")

    async def receive(engine):
        try:
            return await _receive(engine)
        finally:
            finished.append(engine.rank)
            if len(finished) == 2:
                receivers_done.set()

    stall_timeout_s = 1.0
    sender = _engine(0, publisher, stall_timeout_s=60)
    receivers = [_engine(1, sub1, stall_timeout_s), _engine(2, sub2, stall_timeout_s)]

    outcomes = _run_ranks(
        fabric,
        {
            0: lambda: sender.send_weights(stuck_weights()),
            1: lambda: receive(receivers[0]),
            2: lambda: receive(receivers[1]),
        },
    )

    for rank in (1, 2):
        error, elapsed = outcomes[rank]
        assert isinstance(error, CheckpointEngineStallError)
        assert f"rank {rank}" in str(error) and "bucket 1" in str(error)
        assert stall_timeout_s <= elapsed < stall_timeout_s + 5


def test_dead_receiver_times_out_sender_and_aborts_the_others(fabric, sockets):
    publisher, (sub1, sub2) = sockets
    weights = _weights()
    stall_timeout_s = 1.0
    sender = _engine(0, publisher, stall_timeout_s)
    receivers = [_engine(1, sub1, stall_timeout_s=30), _engine(2, sub2, stall_timeout_s=30)]

    outcomes = _run_ranks(
        fabric,
        {
            0: lambda: sender.send_weights(iter(weights.items())),
            1: lambda: _receive(receivers[0]),
            2: lambda: _receive(receivers[1], stop_after=1),  # exits after the first bucket
        },
    )

    sender_error, elapsed = outcomes[0]
    assert isinstance(sender_error, CheckpointEngineStallError)
    assert "rank 0" in str(sender_error)
    assert stall_timeout_s <= elapsed < stall_timeout_s + 5

    error, _ = outcomes[1]
    assert isinstance(error, CheckpointEngineAbortedError)
    assert "CheckpointEngineStallError" in str(error)


def _break_source_broadcast(monkeypatch, fabric: _Fabric, seq: int, fail) -> None:
    """Run `fail` when rank 0 reaches its `seq`-th broadcast, after that bucket's metadata went out."""

    def broadcast(tensor, src_rank: int, group_name: str) -> None:
        if fabric.local.rank == 0 and fabric.next_seq[0] == seq:
            fail()
        fabric.broadcast(tensor, src_rank, group_name)

    monkeypatch.setattr(nccl_module, "collective", SimpleNamespace(broadcast=broadcast))


def test_receivers_waiting_on_a_bucket_see_the_sender_abort(fabric, sockets, monkeypatch):
    publisher, (sub1, sub2) = sockets

    def nccl_error():
        raise RuntimeError("NCCL error on bucket 1")

    # The receivers get bucket 1's metadata and wait in device synchronization for its data.
    _break_source_broadcast(monkeypatch, fabric, seq=1, fail=nccl_error)
    stall_timeout_s = 30
    sender = _engine(0, publisher, stall_timeout_s)
    receivers = [_engine(1, sub1, stall_timeout_s), _engine(2, sub2, stall_timeout_s)]

    outcomes = _run_ranks(
        fabric,
        {
            0: lambda: sender.send_weights(iter(_weights().items())),
            1: lambda: _receive(receivers[0]),
            2: lambda: _receive(receivers[1]),
        },
    )

    sender_error, _ = outcomes[0]
    assert isinstance(sender_error, RuntimeError) and "bucket 1" in str(sender_error)
    for rank in (1, 2):
        error, elapsed = outcomes[rank]
        assert isinstance(error, CheckpointEngineAbortedError)
        assert "during bucket 1" in str(error) and "NCCL error on bucket 1" in str(error)
        assert elapsed < stall_timeout_s / 3


def test_export_error_is_not_held_back_by_a_stuck_broadcast(fabric, sockets, monkeypatch):
    publisher, (sub1, sub2) = sockets
    weights = _weights()

    def hang():
        with fabric.cond:
            fabric._wait(lambda: False)

    def failing_weights():
        yield "a", weights["a"]
        yield "b", weights["b"]
        yield "d", torch.arange(10, dtype=torch.float32)  # starts bucket 2, after bucket 1 went out
        raise RuntimeError("export failed on layer 7")

    # Bucket 1's broadcast never returns, and the sender waits without a limit.
    _break_source_broadcast(monkeypatch, fabric, seq=1, fail=hang)
    sender = _engine(0, publisher, stall_timeout_s=None)
    receivers = [_engine(1, sub1, stall_timeout_s=30), _engine(2, sub2, stall_timeout_s=30)]

    outcomes = _run_ranks(
        fabric,
        {
            0: lambda: sender.send_weights(failing_weights()),
            1: lambda: _receive(receivers[0]),
            2: lambda: _receive(receivers[1]),
        },
        timeout=20,
    )

    sender_error, elapsed = outcomes[0]
    assert isinstance(sender_error, RuntimeError) and "layer 7" in str(sender_error)
    assert elapsed < 10
    for rank in (1, 2):
        error, _ = outcomes[rank]
        assert isinstance(error, CheckpointEngineAbortedError)
        assert "export failed on layer 7" in str(error)
