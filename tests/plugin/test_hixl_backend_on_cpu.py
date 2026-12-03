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
"""CPU contract and CANN-quirk tests for ``HixlEngine`` against a ``hixl_py.cc``-faithful stub.

Exercises every Ascend-specific invariant from CANN's ``hixl_py.cc`` and ``HixlServer::Initialize``
without requiring physical NPU hardware:
1. ``role="target"`` binds a non-zero listening port and exposes ``MemHandle.remote_region``;
   ``role="initiator"`` omits the port and accessing ``MemHandle.remote_region`` raises.
2. ``register()`` always precedes ``connect()``, even when ``add_peer()`` is called before
   ``register()`` (lazy link establishment on first transfer).
3. Both one-sided ``read_ranges`` and ``write_ranges`` poll ``WAITING -> COMPLETED`` (no ``DONE``)
   and consume terminal records once observed.
4. Restarting a target on the same ``ip:port`` emits distinct ``connect_info()`` bytes and forces
   the initiator to disconnect and reconnect cleanly.
5. Overdue ``WAITING`` transfers disconnect the peer, drain the orphan handle, and raise
   ``TimeoutError``; cancelled transfers park their handle until :meth:`HixlEngine.quiesce`.
6. ``CLIENT_SERVER_COMM`` capability auto-injects ``LocalCommRes={"version":"1.3"}``, while older
   CANN builds without ``transfer_async`` fall back cleanly to single-thread ``transfer_sync``.
"""

from __future__ import annotations

import asyncio
import ctypes
import importlib
import sys
from dataclasses import dataclass
from enum import Enum
from types import ModuleType

import pytest
import torch

from verl.plugin.platform.p2p import P2PBackendRegistry, RemoteRegion


def _build_fake_hixl(*, support_cs: bool = True, has_async: bool = True):
    """Build an in-process stub matching ``hixl/src/python/hixl_py/hixl_py.cc``."""
    mod = ModuleType("hixl")
    mod.SUCCESS = 0
    mod.PARAM_INVALID = 1
    mod.TIMEOUT = 2
    mod.NOT_CONNECTED = 3
    mod.ALREADY_CONNECTED = 4
    mod.UNSUPPORTED = 6
    mod.FAILED = 7

    mod.OPTION_LOCAL_COMM_RES = "LocalCommRes"
    mod.OPTION_GLOBAL_RESOURCE_CONFIG = "GlobalResourceConfig"
    mod.FEATURE_SUPPORTED = 1
    mod.FEATURE_NOT_SUPPORTED = 0

    class MemType(Enum):
        MEM_DEVICE = 0
        MEM_HOST = 1

    class TransferOp(Enum):
        READ = 0
        WRITE = 1

    class TransferStatus(Enum):
        WAITING = 0
        COMPLETED = 1
        TIMEOUT = 2
        FAILED = 3

    class FeatureType(Enum):
        AUTO_CONNECT = 0
        CLIENT_SERVER_COMM = 1

    @dataclass
    class MemDesc:
        addr: int
        len: int
        local_only: bool = False

    @dataclass
    class TransferOpDesc:
        local_addr: int
        remote_addr: int
        len: int

    mod.MemType = MemType
    mod.TransferOp = TransferOp
    mod.TransferStatus = TransferStatus
    mod.FeatureType = FeatureType
    mod.MemDesc = MemDesc
    mod.TransferOpDesc = TransferOpDesc

    servers: dict[str, FakeHixl] = {}
    mod._servers = servers
    mod.hang_reads = False
    mod.fail_status = None

    def get_capability(feature):
        if feature == FeatureType.CLIENT_SERVER_COMM and support_cs:
            return mod.SUCCESS, mod.FEATURE_SUPPORTED
        return mod.SUCCESS, mod.FEATURE_NOT_SUPPORTED

    mod.get_capability = get_capability

    class FakeHixl:
        _next_handle = 1
        _next_req = 100

        def __init__(self):
            self.local_engine = ""
            self.options: dict[str, str] = {}
            self.listening = False
            self.initialized = False
            self.connected_called = False
            self.mems: dict[int, tuple[int, int, MemType]] = {}
            self.peers: set[str] = set()
            self.connect_calls: list[str] = []
            self.disconnect_calls: list[str] = []
            self._requests: dict[int, list] = {}

        def initialize(self, local_engine: str, options: dict[str, str] | None = None) -> int:
            if self.initialized:
                return mod.FAILED
            # Enforce ParseListenInfo: ipv4 host[:port] or ipv6 [host][:port]
            if local_engine.startswith("["):
                right = local_engine.find("]")
                if right < 0:
                    return mod.PARAM_INVALID
                rest = local_engine[right + 1 :]
                port = int(rest[1:]) if rest.startswith(":") else 0
            elif ":" in local_engine:
                _ip, port_s = local_engine.split(":", 1)
                if not port_s.isdigit():
                    return mod.PARAM_INVALID
                port = int(port_s)
            else:
                port = 0

            self.local_engine = local_engine
            self.options = dict(options or {})
            self.listening = port > 0
            self.initialized = True
            if self.listening:
                servers[local_engine] = self
            return mod.SUCCESS

        def register_mem(self, desc: MemDesc, mem_type: MemType) -> tuple[int, int]:
            if not self.initialized:
                return mod.FAILED, 0
            # HIXL constraint: every local memory must be registered before Connect!
            if self.connected_called:
                return mod.FAILED, 0
            hid = FakeHixl._next_handle
            FakeHixl._next_handle += 1
            self.mems[hid] = (desc.addr, desc.len, mem_type)
            return mod.SUCCESS, hid

        def deregister_mem(self, handle: int) -> int:
            if handle == 0 or not self.initialized:
                return mod.PARAM_INVALID
            self.mems.pop(handle, None)
            return mod.SUCCESS

        def connect(self, remote_engine: str, timeout_in_millis: int = 1000) -> int:
            if not self.initialized or remote_engine == self.local_engine:
                return mod.FAILED
            target = servers.get(remote_engine)
            if target is None or not target.listening:
                return mod.NOT_CONNECTED
            self.connected_called = True
            self.connect_calls.append(remote_engine)
            if remote_engine in self.peers:
                return mod.ALREADY_CONNECTED
            self.peers.add(remote_engine)
            return mod.SUCCESS

        def disconnect(self, remote_engine: str, timeout_in_millis: int = 1000) -> int:
            self.disconnect_calls.append(remote_engine)
            self.peers.discard(remote_engine)
            # Disconnecting aborts in-flight requests to FAILED on next query.
            for req, states in list(self._requests.items()):
                if states == ["HANG"]:
                    self._requests[req] = [TransferStatus.FAILED]
            return mod.SUCCESS

        def _copy_descs(self, remote_engine: str, op: TransferOp, op_descs: list[TransferOpDesc]) -> int:
            if op not in (TransferOp.READ, TransferOp.WRITE) or remote_engine not in self.peers:
                return mod.NOT_CONNECTED
            target = servers.get(remote_engine)
            if target is None:
                return mod.NOT_CONNECTED
            for d in op_descs:
                if not any(a <= d.remote_addr and d.remote_addr + d.len <= a + n for a, n, _ in target.mems.values()):
                    return mod.PARAM_INVALID
                if not any(a <= d.local_addr and d.local_addr + d.len <= a + n for a, n, _ in self.mems.values()):
                    return mod.PARAM_INVALID
                if op == TransferOp.READ:
                    ctypes.memmove(d.local_addr, d.remote_addr, d.len)
                else:
                    ctypes.memmove(d.remote_addr, d.local_addr, d.len)
            return mod.SUCCESS

        def transfer_sync(self, remote_engine: str, op: TransferOp, op_descs, timeout_in_millis: int = 1000) -> int:
            return self._copy_descs(remote_engine, op, op_descs)

        if has_async:

            def transfer_async(self, remote_engine: str, op: TransferOp, op_descs, args=None) -> tuple[int, int]:
                req = FakeHixl._next_req
                FakeHixl._next_req += 1
                if mod.hang_reads:
                    self._requests[req] = ["HANG"]
                    return mod.SUCCESS, req
                if mod.fail_status is not None:
                    self._requests[req] = [TransferStatus.WAITING, mod.fail_status]
                    return mod.SUCCESS, req
                rc = self._copy_descs(remote_engine, op, op_descs)
                if rc != mod.SUCCESS:
                    return rc, 0
                # Simulate realistic WAITING -> COMPLETED polling, then auto-destroy record
                self._requests[req] = [TransferStatus.WAITING, TransferStatus.COMPLETED]
                return mod.SUCCESS, req

            def get_transfer_status(self, req: int):
                queue = self._requests.get(req)
                if queue is None:
                    return mod.PARAM_INVALID, TransferStatus.FAILED
                if queue == ["HANG"]:
                    return mod.SUCCESS, TransferStatus.WAITING
                st = queue.pop(0)
                if st != TransferStatus.WAITING:
                    self._requests.pop(req, None)
                return mod.SUCCESS, st

        def finalize(self) -> None:
            if self.listening:
                servers.pop(self.local_engine, None)
            self.peers.clear()
            self.mems.clear()
            self.initialized = False

    mod.Hixl = FakeHixl
    return mod


@pytest.fixture
def hixl_env(monkeypatch):
    fake = _build_fake_hixl(support_cs=True, has_async=True)
    monkeypatch.setitem(sys.modules, "hixl", fake)
    sys.modules.pop("verl.plugin.platform.p2p.hixl_backend", None)
    P2PBackendRegistry._by_name.pop("hixl", None)
    P2PBackendRegistry._import_errors.pop("hixl", None)
    backend_mod = importlib.import_module("verl.plugin.platform.p2p.hixl_backend")
    yield fake, backend_mod.HixlEngine
    sys.modules.pop("verl.plugin.platform.p2p.hixl_backend", None)
    P2PBackendRegistry._by_name.pop("hixl", None)


def test_registry_resolves_hixl_for_npu_default(hixl_env):
    _fake, HixlEngine = hixl_env
    assert P2PBackendRegistry.resolve("auto", vendor="huawei", default="hixl") is HixlEngine
    assert P2PBackendRegistry.resolve("hixl") is HixlEngine


def test_target_binds_nonzero_port_and_auto_enables_hixl_cs(hixl_env):
    _fake, HixlEngine = hixl_env
    target = HixlEngine(role="target", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", host="127.0.0.1")
    try:
        assert target.port > 0
        assert target.engine.listening is True
        assert target.engine.options.get("LocalCommRes") == '{"version":"1.3"}'
        assert initiator.port == 0
        assert initiator.engine.listening is False
        mem = initiator.register(torch.zeros(64, dtype=torch.uint8))
        with pytest.raises(RuntimeError, match="initiator"):
            _ = mem.remote_region
    finally:
        initiator.close()
        target.close()


def test_add_peer_before_register_defers_connect_until_transfer(hixl_env):
    """HIXL forbids register_mem after connect; add_peer before register must still succeed."""
    _fake, HixlEngine = hixl_env
    target = HixlEngine(role="target", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", host="127.0.0.1")
    try:
        slab = torch.arange(1 << 16, dtype=torch.int32).view(torch.uint8).clone()
        region = target.register(slab).remote_region
        # Call add_peer BEFORE registering destination buffer (same order as test_p2p_contract_on_gpu)
        initiator.add_peer(target.connect_info())
        assert initiator.engine.connected_called is False

        dst = torch.zeros(4096, dtype=torch.uint8)
        dst_mem = initiator.register(dst)
        asyncio.run(initiator.read_ranges(dst_mem, region, [(0, 1024, 2048), (2048, 8192, 2048)]))
        assert initiator.engine.connected_called is True
        assert torch.equal(dst[:2048], slab[1024:3072])
        assert torch.equal(dst[2048:], slab[8192:10240])
    finally:
        initiator.close()
        target.close()


def test_write_ranges_lands_exact_bytes(hixl_env):
    _fake, HixlEngine = hixl_env
    target = HixlEngine(role="target", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", host="127.0.0.1")
    try:
        slab = torch.zeros(1 << 16, dtype=torch.uint8)
        region = target.register(slab).remote_region
        src = torch.arange(1024, dtype=torch.int32).view(torch.uint8).clone()
        src_mem = initiator.register(src)
        initiator.add_peer(target.connect_info())

        asyncio.run(initiator.write_ranges(src_mem, region, [(0, 1024, 2048), (2048, 8192, 2048)]))
        assert torch.equal(slab[1024:3072], src[:2048])
        assert torch.equal(slab[8192:10240], src[2048:])
        assert int(slab[:1024].sum()) == 0
    finally:
        initiator.close()
        target.close()


def test_unknown_peer_and_restarted_peer_same_port(hixl_env):
    _fake, HixlEngine = hixl_env
    target1 = HixlEngine(role="target", host="127.0.0.1")
    port = target1.port
    initiator = HixlEngine(role="initiator", host="127.0.0.1")
    try:
        slab1 = torch.full((256,), 11, dtype=torch.uint8)
        r1 = target1.register(slab1).remote_region
        dst = torch.zeros(256, dtype=torch.uint8)
        dst_mem = initiator.register(dst)

        stranger = RemoteRegion("127.0.0.1:9", r1.addr, 256, "host", 0)
        with pytest.raises(RuntimeError, match="unknown"):
            asyncio.run(initiator.read_ranges(dst_mem, stranger, [(0, 0, 256)]))
        with pytest.raises(RuntimeError, match="unknown"):
            asyncio.run(initiator.write_ranges(dst_mem, stranger, [(0, 0, 256)]))

        info1 = target1.connect_info()
        initiator.add_peer(info1)
        asyncio.run(initiator.read_ranges(dst_mem, r1, [(0, 0, 256)]))
        assert torch.all(dst == 11)
        target1.close()

        # New target rebinds the exact same ip:port: distinct connect_info forces disconnect + reconnect
        target2 = HixlEngine(role="target", host="127.0.0.1", port=port)
        try:
            assert target2.connect_info() != info1
            slab2 = torch.full((256,), 77, dtype=torch.uint8)
            r2 = target2.register(slab2).remote_region
            initiator.add_peer(target2.connect_info())
            assert len(initiator.engine.disconnect_calls) == 1
            asyncio.run(initiator.read_ranges(dst_mem, r2, [(0, 0, 256)]))
            assert len(initiator.engine.connect_calls) == 2
            assert torch.all(dst == 77)
        finally:
            target2.close()
    finally:
        initiator.close()
        target1.close()


def test_timeout_disconnects_peer_and_drains_orphan_handle(hixl_env):
    fake, HixlEngine = hixl_env
    target = HixlEngine(role="target", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", host="127.0.0.1", xfer_timeout=0.02, orphan_drain_timeout=0.05)
    try:
        slab = torch.ones(256, dtype=torch.uint8)
        region = target.register(slab).remote_region
        dst_mem = initiator.register(torch.zeros(256, dtype=torch.uint8))
        initiator.add_peer(target.connect_info())

        fake.hang_reads = True
        with pytest.raises(TimeoutError, match="longer than"):
            asyncio.run(initiator.read_ranges(dst_mem, region, [(0, 0, 256)]))
        # Peer was disconnected and the aborted request record was drained cleanly
        assert region.peer in initiator.engine.disconnect_calls
        assert len(initiator._orphan_handles) == 0
    finally:
        fake.hang_reads = False
        initiator.close()
        target.close()


def test_cancelled_transfer_is_tracked_until_quiesce(hixl_env):
    fake, HixlEngine = hixl_env
    target = HixlEngine(role="target", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", host="127.0.0.1")
    try:
        slab = torch.ones(256, dtype=torch.uint8)
        region = target.register(slab).remote_region
        src_mem = initiator.register(torch.zeros(256, dtype=torch.uint8))
        initiator.add_peer(target.connect_info())

        fake.hang_reads = True

        async def _start_and_cancel():
            task = asyncio.create_task(initiator.write_ranges(src_mem, region, [(0, 0, 256)]))
            await asyncio.sleep(0.002)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_start_and_cancel())
        assert len(initiator._orphan_handles) == 1
        with pytest.raises(RuntimeError, match="still running"):
            initiator.quiesce(timeout=0.01)

        # Once HIXL marks the request COMPLETED, quiesce drains and clears it.
        req = next(iter(initiator._orphan_handles))
        initiator.engine._requests[req] = [fake.TransferStatus.COMPLETED]
        initiator.quiesce(timeout=0.5)
        assert not initiator._orphan_handles
    finally:
        fake.hang_reads = False
        initiator.close()
        target.close()


def test_older_cann_without_transfer_async_falls_back_to_sync(monkeypatch):
    fake = _build_fake_hixl(support_cs=False, has_async=False)
    monkeypatch.setitem(sys.modules, "hixl", fake)
    sys.modules.pop("verl.plugin.platform.p2p.hixl_backend", None)
    P2PBackendRegistry._by_name.pop("hixl", None)
    backend_mod = importlib.import_module("verl.plugin.platform.p2p.hixl_backend")
    HixlEngine = backend_mod.HixlEngine

    target = HixlEngine(role="target", host="::1")
    initiator = HixlEngine(role="initiator", host="::1")
    try:
        assert target.endpoint.startswith("[::1]:")
        assert initiator.endpoint == "[::1]"
        assert "LocalCommRes" not in target.engine.options
        slab = torch.arange(512, dtype=torch.int16).view(torch.uint8).clone()
        region = target.register(slab).remote_region
        dst = torch.zeros_like(slab)
        dst_mem = initiator.register(dst)
        src = (slab ^ 0x3C).clone()
        src_mem = initiator.register(src)
        initiator.add_peer(target.connect_info())
        asyncio.run(initiator.read_ranges(dst_mem, region, [(0, 0, slab.numel())]))
        assert torch.equal(dst, slab)

        asyncio.run(initiator.write_ranges(src_mem, region, [(0, 0, src.numel())]))
        assert torch.equal(slab, src)
    finally:
        initiator.close()
        target.close()
        sys.modules.pop("verl.plugin.platform.p2p.hixl_backend", None)
        P2PBackendRegistry._by_name.pop("hixl", None)
