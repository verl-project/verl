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
"""CPU unit tests for the P2P RDMA capability layer (no accelerator or fabric needed).

Covers:
1. Generic ``P2PEngine`` contract (loopback backend), ``P2PBackendRegistry``, and platform hooks.
2. ``NixlEngine`` cancel-safe orphan quiescing (fake ``nixl._api``) and container RoCE NIC filtering.
3. ``HixlEngine`` Ascend CANN invariants (fake ``hixl_py.cc`` stub): deferred connect, same-port
   restart nonce, timeout/cancel orphan drain, HixlCS auto-probe, and ``transfer_sync`` fallback.
"""

from __future__ import annotations

import asyncio
import ctypes
import importlib
import sys
import threading
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from tests.plugin import test_p2p_contract_on_gpu as p2p_contract
from verl.plugin.platform.p2p import P2PBackendRegistry, P2PEngine, RemoteRegion
from verl.plugin.platform.p2p.loopback import LoopbackEngine
from verl.plugin.platform.p2p.nic import local_rdma_devices, select_rdma_device
from verl.plugin.platform.platform_base import PlatformBase
from verl.plugin.platform.platform_npu import PlatformNPU
from verl.utils.distributed.device import AscendHardwareVersion, get_npu_hardware_version


def test_hixl_target_acknowledges_after_engine_close(monkeypatch):
    platform = Mock(device_name="npu")
    platform.current_device.return_value = 3
    monkeypatch.setattr(p2p_contract, "get_platform", lambda: platform)
    engine = platform.new_p2p_engine.return_value
    engine.connect_info.return_value = b"peer"
    engine.register.return_value.remote_region = "region"
    conn = Mock()
    conn.recv.return_value = "close"
    events = Mock()
    events.attach_mock(conn.send, "send")
    events.attach_mock(engine.close, "close")

    p2p_contract._target_slab_worker(conn, 16, "host", None)

    assert events.mock_calls == [call.send((True, (b"peer", "region"))), call.close(), call.send((True, "closed"))]
    assert platform.set_device.call_args_list == [call(0), call(3)]
    conn.close.assert_called_once()


def test_hixl_target_waits_for_runtime_exit_after_engine_close():
    conn = Mock()
    conn.recv.return_value = (True, "closed")
    proc = Mock(pid=1, exitcode=0)
    proc.is_alive.return_value = False

    p2p_contract._stop_target(conn, proc)

    conn.send.assert_called_once_with("close")
    conn.poll.assert_called_once_with(10)
    proc.join.assert_called_once_with(timeout=30)
    conn.close.assert_called_once()
    proc.kill.assert_not_called()


@pytest.mark.parametrize(
    ("engine_closed", "error", "joins"),
    [
        (False, "did not close its engine", [call(timeout=5)]),
        (True, "did not exit after closing its engine", [call(timeout=30), call(timeout=5)]),
    ],
)
def test_hixl_target_kills_worker_when_shutdown_exceeds_its_deadline(engine_closed, error, joins):
    conn = Mock()
    conn.poll.return_value = engine_closed
    conn.recv.return_value = (True, "closed")
    proc = Mock(pid=1)
    proc.is_alive.return_value = True

    with pytest.raises(TimeoutError, match=error):
        p2p_contract._stop_target(conn, proc)

    conn.close.assert_called_once()
    proc.kill.assert_called_once()
    assert proc.join.call_args_list == joins


# ---------------------------------------------------------------- loopback & registry


@pytest.fixture
def pair():
    """A loopback target holding 4 MiB of known bytes and a connected initiator."""
    target, initiator = LoopbackEngine(role="target"), LoopbackEngine(role="initiator")
    slab = torch.arange(1 << 20, dtype=torch.int32).view(torch.uint8).clone()
    region = target.register(slab).remote_region
    initiator.add_peer(target.connect_info())
    try:
        yield target, initiator, slab, region
    finally:
        initiator.close()
        target.close()


def _read(initiator, dst_mem, region, ranges):
    asyncio.run(initiator.read_ranges(dst_mem, region, ranges))


def _write(initiator, src_mem, region, ranges):
    asyncio.run(initiator.write_ranges(src_mem, region, ranges))


def test_loopback_read_write_and_empty_ranges(pair):
    _target, initiator, slab, region = pair
    dst = torch.zeros(4096, dtype=torch.uint8)
    dst_mem = initiator.register(dst)
    _read(initiator, dst_mem, region, [])
    _write(initiator, dst_mem, region, [])

    _read(initiator, dst_mem, region, [(0, 1024, 2048), (2048, 1 << 19, 2048)])
    assert torch.equal(dst[:2048], slab[1024:3072])
    assert torch.equal(dst[2048:], slab[1 << 19 : (1 << 19) + 2048])

    slab.zero_()
    src = torch.arange(1024, dtype=torch.int32).view(torch.uint8).clone()
    src_mem = initiator.register(src)
    _write(initiator, src_mem, region, [(0, 1024, 2048), (2048, 1 << 19, 2048)])
    assert torch.equal(slab[1024:3072], src[:2048])
    assert torch.equal(slab[1 << 19 : (1 << 19) + 2048], src[2048:])
    assert int(slab[:1024].sum()) == 0


def test_loopback_rejects_unknown_oob_and_invalidated_peers(pair):
    _target, initiator, _slab, region = pair
    mem = initiator.register(torch.zeros(64, dtype=torch.uint8))

    stranger = RemoteRegion("127.0.0.1:1", region.addr, region.nbytes, "host", 0)
    with pytest.raises(RuntimeError, match="unknown"):
        _read(initiator, mem, stranger, [(0, 0, 64)])
    with pytest.raises(RuntimeError, match="unknown"):
        _write(initiator, mem, stranger, [(0, 0, 64)])

    beyond = RemoteRegion(region.peer, region.addr + region.nbytes, 64, "host", 0)
    with pytest.raises((ConnectionError, OSError)):
        _read(initiator, mem, beyond, [(0, 0, 64)])
    with pytest.raises((ConnectionError, OSError)):
        _write(initiator, mem, beyond, [(0, 0, 64)])

    _read(initiator, mem, region, [(0, 0, 64)])
    initiator.invalidate_peer(region.peer)
    with pytest.raises(RuntimeError, match="unknown"):
        _read(initiator, mem, region, [(0, 0, 64)])
    with pytest.raises(RuntimeError, match="unknown"):
        _write(initiator, mem, region, [(0, 0, 64)])


def test_mem_handle_remote_region_lifecycle():
    init = LoopbackEngine(role="initiator")
    tgt = LoopbackEngine(role="target")
    try:
        init_mem = init.register(torch.zeros(64, dtype=torch.uint8))
        with pytest.raises(RuntimeError, match="initiator"):
            _ = init_mem.remote_region

        tgt_mem = tgt.register(torch.zeros(64, dtype=torch.uint8))
        assert tgt_mem.remote_region.peer == tgt.name
        tgt.unregister(tgt_mem)
        with pytest.raises(RuntimeError, match="unregistered"):
            _ = tgt_mem.remote_region
    finally:
        init.close()
        tgt.close()


def test_split_and_oversized_transfers(pair):
    _target, initiator, slab, region = pair
    initiator.max_read_bytes = 1024
    assert initiator.split([(0, 100, 2500)]) == [(0, 100, 1024), (1024, 1124, 1024), (2048, 2148, 452)]
    assert sum(n for _lo, _ro, n in initiator.split([(0, 0, 4097)])) == 4097

    initiator.max_read_bytes = 4096
    dst = torch.zeros(1 << 16, dtype=torch.uint8)
    _read(initiator, initiator.register(dst), region, [(0, 0, 1 << 16)])
    assert torch.equal(dst, slab[: 1 << 16])

    src = (dst ^ 0x5A).clone()
    _write(initiator, initiator.register(src), region, [(0, 0, 1 << 16)])
    assert torch.equal(slab[: 1 << 16], src)


def test_loopback_quiesce_waits_for_inflight_and_times_out_when_stuck():
    engine = LoopbackEngine(role="initiator")
    gate, started = threading.Event(), threading.Event()

    def _blocked():
        started.set()
        gate.wait(timeout=5.0)

    try:
        fut = engine._executor.submit(_blocked)
        engine._inflight_futs.add(fut)
        fut.add_done_callback(lambda f: engine._discard_fut(f))
        started.wait(timeout=1.0)
        with pytest.raises(RuntimeError, match="still running"):
            engine.quiesce(timeout=0.01)
        gate.set()
        engine.quiesce(timeout=1.0)
        assert not engine._inflight_futs
    finally:
        gate.set()
        engine.close()


def test_registry_resolution_and_platform_hooks(monkeypatch):
    from verl.plugin.platform import get_platform

    @P2PBackendRegistry.register("test-vendor-backend", vendor="test-vendor")
    class _Vendor(P2PEngine):
        def register(self, tensor): ...
        def unregister(self, mem): ...
        def connect_info(self): ...
        def add_peer(self, info): ...
        async def read_ranges(self, mem, region, ranges): ...
        async def write_ranges(self, mem, region, ranges): ...
        def close(self): ...

    try:
        assert P2PBackendRegistry.resolve("test-vendor-backend") is _Vendor
        assert P2PBackendRegistry.resolve("auto", vendor="test-vendor") is _Vendor
        # Vendor override wins over the platform default.
        assert P2PBackendRegistry.resolve("auto", vendor="test-vendor", default="loopback") is _Vendor
        assert P2PBackendRegistry.resolve("auto", vendor="nobody", default="loopback") is LoopbackEngine
        assert P2PBackendRegistry.resolve("auto", vendor="nobody") is None
        with pytest.raises(ValueError, match="not available"):
            P2PBackendRegistry.resolve("no-such-backend", default="loopback")
    finally:
        P2PBackendRegistry._by_name.pop("test-vendor-backend", None)
        P2PBackendRegistry._by_vendor.pop("test-vendor", None)

    platform = get_platform()
    slab = platform.alloc_pinned_host(4096)
    assert slab.dtype == torch.uint8 and slab.numel() == 4096 and slab.device.type == "cpu"

    monkeypatch.setattr(type(platform), "default_p2p_backend", lambda self: "loopback", raising=False)
    engine = platform.new_p2p_engine(role="initiator")
    assert isinstance(engine, LoopbackEngine)
    engine.close()
    monkeypatch.setattr(type(platform), "default_p2p_backend", lambda self: None, raising=False)
    assert platform.new_p2p_engine(role="initiator") is None


# ---------------------------------------------------------------- NIXL & container NICs


def test_nixl_orphan_quiesce_keeps_proc_handle_until_done(monkeypatch):
    """Cancelled NIXL transfers in PROC must not release early; quiesce() drains or raises."""
    fake_nixl, fake_api = ModuleType("nixl"), ModuleType("nixl._api")
    agent_holder = []

    class _FakeAgent:
        def __init__(self):
            self.states: dict[object, str] = {}
            self.released: list[object] = []

        def register_memory(self, t):
            return ("reg", t.data_ptr())

        def deregister_memory(self, d):
            pass

        def get_xfer_descs(self, descs, mem_type):
            return (mem_type, descs)

        def initialize_xfer(self, op, local, remote, peer, notif):
            h = object()
            self.states[h] = "PROC"
            return h

        def transfer(self, h):
            return self.states[h]

        def check_xfer_state(self, h):
            return self.states[h]

        def release_xfer_handle(self, h):
            self.released.append(h)

    fake_api.nixl_agent = lambda name, cfg=None: (agent_holder.append(_FakeAgent()), agent_holder[-1])[1]
    fake_api.nixl_agent_config = lambda backends=None: backends
    fake_nixl._api = fake_api
    monkeypatch.setitem(sys.modules, "nixl", fake_nixl)
    monkeypatch.setitem(sys.modules, "nixl._api", fake_api)
    sys.modules.pop("verl.plugin.platform.p2p.nixl_backend", None)
    P2PBackendRegistry._by_name.pop("nixl", None)
    P2PBackendRegistry._import_errors.pop("nixl", None)

    try:
        from verl.plugin.platform.p2p.nixl_backend import NixlEngine

        eng = NixlEngine(role="initiator")
        try:
            ag = agent_holder[0]
            mem = eng.register(torch.zeros(64, dtype=torch.uint8))
            with pytest.raises(RuntimeError, match="initiator"):
                _ = mem.remote_region
            eng.peers.add("peer0")
            region = RemoteRegion("peer0", 0x1000, 64, "host", 0)

            async def _start_and_cancel():
                task = asyncio.create_task(eng.write_ranges(mem, region, [(0, 0, 64)]))
                await asyncio.sleep(0)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

            asyncio.run(_start_and_cancel())
            assert len(eng._orphans) == 1 and ag.released == []
            with pytest.raises(RuntimeError, match="still running"):
                eng.quiesce(timeout=0.005)
            assert len(eng._orphans) == 1 and ag.released == []

            h = eng._orphans[0]
            ag.states[h] = "DONE"
            eng.quiesce(timeout=0.5)
            assert eng._orphans == [] and ag.released == [h]
        finally:
            eng.close()
    finally:
        P2PBackendRegistry._by_name.pop("nixl", None)
        P2PBackendRegistry._import_errors.pop("nixl", None)
        sys.modules.pop("verl.plugin.platform.p2p.nixl_backend", None)


def _fake_sysfs(tmp_path, devices):
    for device, gids in devices.items():
        port = tmp_path / device / "ports" / "1" / "gids"
        port.mkdir(parents=True)
        for i, gid in enumerate(gids):
            (port / str(i)).write_text(gid + "\n")
    return str(tmp_path)


def test_rdma_nic_filtering_and_natural_sort(tmp_path):
    zero = "0000:0000:0000:0000:0000:0000:0000:0000"
    gid = "fe80:0000:0000:0000:0a00:27ff:fe4e:66a1"

    assert local_rdma_devices(str(tmp_path / "missing")) == []

    all_zero = _fake_sysfs(tmp_path / "zero", {"mlx5_bond_0": [zero]})
    assert local_rdma_devices(all_zero) == []
    assert select_rdma_device(0, all_zero) is None

    mixed = _fake_sysfs(
        tmp_path / "mixed",
        {"mlx5_10": [zero, gid], "mlx5_2": [gid], "mlx5_3": [gid], "mlx5_bad": [zero, zero]},
    )
    (tmp_path / "mixed" / "mlx5_2" / "ports" / "1" / "state").write_text("4: ACTIVE\n")
    (tmp_path / "mixed" / "mlx5_3" / "ports" / "1" / "state").write_text("1: DOWN\n")
    assert local_rdma_devices(mixed) == ["mlx5_2:1", "mlx5_10:1"]


def test_rdma_nic_uverbs_and_rank_selection(tmp_path):
    gid = "fe80:0000:0000:0000:5054:00ff:fe60:9505"
    # Container sysfs exposes host NICs whose /dev/infiniband/uverbs* device is not mapped.
    root = _fake_sysfs(tmp_path / "class" / "infiniband", {"mlx5_0": [gid], "mlx5_bond_1": [gid]})
    dev = tmp_path / "dev"
    dev.mkdir()
    for uverbs, ibdev in (("uverbs0", "mlx5_bond_1"), ("uverbs5", "mlx5_0")):
        (tmp_path / "class" / "infiniband_verbs" / uverbs).mkdir(parents=True)
        (tmp_path / "class" / "infiniband_verbs" / uverbs / "ibdev").write_text(ibdev + "\n")
    (dev / "uverbs0").touch()
    assert local_rdma_devices(root, str(dev)) == ["mlx5_bond_1:1"]

    ranks_root = _fake_sysfs(tmp_path / "ranks", {f"mlx5_bond_{i}": [gid] for i in range(4)})
    assert [select_rdma_device(rank, ranks_root) for rank in range(5)] == [
        "mlx5_bond_0:1",
        "mlx5_bond_1:1",
        "mlx5_bond_2:1",
        "mlx5_bond_3:1",
        "mlx5_bond_0:1",
    ]


# ---------------------------------------------------------------- Ascend HIXL


def _build_fake_hixl(*, support_cs: bool = True, has_async: bool = True):
    """In-process stub matching ``hixl/src/python/hixl_py/hixl_py.cc``."""
    mod = ModuleType("hixl")
    mod.SUCCESS, mod.PARAM_INVALID, mod.TIMEOUT = 0, 1, 2
    mod.NOT_CONNECTED, mod.ALREADY_CONNECTED, mod.FAILED = 3, 4, 7
    mod.OPTION_LOCAL_COMM_RES = "LocalCommRes"
    mod.OPTION_GLOBAL_RESOURCE_CONFIG = "GlobalResourceConfig"
    mod.FEATURE_SUPPORTED, mod.FEATURE_NOT_SUPPORTED = 1, 0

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
        CLIENT_SERVER_COMM = 1

    @dataclass
    class MemDesc:
        addr: int
        len: int

    @dataclass
    class TransferOpDesc:
        local_addr: int
        remote_addr: int
        len: int

    mod.MemType, mod.TransferOp, mod.TransferStatus = MemType, TransferOp, TransferStatus
    mod.FeatureType, mod.MemDesc, mod.TransferOpDesc = FeatureType, MemDesc, TransferOpDesc
    mod.hang_reads = False
    servers: dict[str, FakeHixl] = {}

    mod.get_capability = lambda feat: (
        mod.SUCCESS,
        mod.FEATURE_SUPPORTED if (feat == FeatureType.CLIENT_SERVER_COMM and support_cs) else mod.FEATURE_NOT_SUPPORTED,
    )

    class FakeHixl:
        _next_id = 1

        def __init__(self):
            self.local_engine = ""
            self.options: dict[str, str] = {}
            self.listening = False
            self.connected_called = False
            self.mems: dict[int, tuple[int, int]] = {}
            self.peers: set[str] = set()
            self.connect_calls: list[str] = []
            self.disconnect_calls: list[str] = []
            self._requests: dict[int, list] = {}

        def initialize(self, local_engine: str, options: dict[str, str] | None = None) -> int:
            port_s = local_engine.rsplit(":", 1)[1] if ":" in local_engine.split("]")[-1] else "0"
            self.local_engine = local_engine
            self.options = dict(options or {})
            self.listening = int(port_s) > 0
            if self.listening:
                servers[local_engine] = self
            return mod.SUCCESS

        def register_mem(self, desc: MemDesc, _mem_type: MemType) -> tuple[int, int]:
            # HIXL forbids registering local memory after connect().
            if self.connected_called:
                return mod.FAILED, 0
            hid = FakeHixl._next_id
            FakeHixl._next_id += 1
            self.mems[hid] = (desc.addr, desc.len)
            return mod.SUCCESS, hid

        def deregister_mem(self, handle: int) -> int:
            self.mems.pop(handle, None)
            return mod.SUCCESS

        def connect(self, remote_engine: str, timeout_in_millis: int = 1000) -> int:
            target = servers.get(remote_engine)
            if target is None or not target.listening or remote_engine == self.local_engine:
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
            for req, states in list(self._requests.items()):
                if states == ["HANG"]:
                    self._requests[req] = [TransferStatus.FAILED]
            return mod.SUCCESS

        def _copy_descs(self, remote_engine: str, op: TransferOp, op_descs: list[TransferOpDesc]) -> int:
            target = servers.get(remote_engine)
            if target is None or remote_engine not in self.peers:
                return mod.NOT_CONNECTED
            for d in op_descs:
                if not any(a <= d.remote_addr and d.remote_addr + d.len <= a + n for a, n in target.mems.values()):
                    return mod.PARAM_INVALID
                if not any(a <= d.local_addr and d.local_addr + d.len <= a + n for a, n in self.mems.values()):
                    return mod.PARAM_INVALID
                dst, src = (d.local_addr, d.remote_addr) if op == TransferOp.READ else (d.remote_addr, d.local_addr)
                ctypes.memmove(dst, src, d.len)
            return mod.SUCCESS

        def transfer_sync(self, remote_engine: str, op: TransferOp, op_descs, timeout_in_millis: int = 1000) -> int:
            return self._copy_descs(remote_engine, op, op_descs)

        if has_async:

            def transfer_async(self, remote_engine: str, op: TransferOp, op_descs, args=None) -> tuple[int, int]:
                req = FakeHixl._next_id
                FakeHixl._next_id += 1
                if mod.hang_reads:
                    self._requests[req] = ["HANG"]
                    return mod.SUCCESS, req
                rc = self._copy_descs(remote_engine, op, op_descs)
                if rc != mod.SUCCESS:
                    return rc, 0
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
            servers.pop(self.local_engine, None)
            self.peers.clear()
            self.mems.clear()

    mod.Hixl = FakeHixl
    return mod


def _load_hixl_backend(monkeypatch, *, support_cs: bool = True, has_async: bool = True):
    fake = _build_fake_hixl(support_cs=support_cs, has_async=has_async)
    monkeypatch.setitem(sys.modules, "hixl", fake)
    sys.modules.pop("verl.plugin.platform.p2p.hixl_backend", None)
    P2PBackendRegistry._by_name.pop("hixl", None)
    P2PBackendRegistry._import_errors.pop("hixl", None)
    return fake, importlib.import_module("verl.plugin.platform.p2p.hixl_backend").HixlEngine


@pytest.fixture
def hixl_env(monkeypatch):
    fake, HixlEngine = _load_hixl_backend(monkeypatch, support_cs=True, has_async=True)
    try:
        yield fake, HixlEngine
    finally:
        sys.modules.pop("verl.plugin.platform.p2p.hixl_backend", None)
        P2PBackendRegistry._by_name.pop("hixl", None)


def test_hixl_lifecycle_read_write_and_deferred_connect(hixl_env):
    _fake, HixlEngine = hixl_env
    assert P2PBackendRegistry.resolve("auto", vendor="huawei", default="hixl") is HixlEngine
    assert P2PBackendRegistry.resolve("hixl") is HixlEngine

    target = HixlEngine(role="target", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", host="127.0.0.1")
    try:
        assert target.port > 0 and target.engine.listening
        assert target.engine.options.get("LocalCommRes") == '{"version":"1.3"}'
        assert initiator.port == 0 and not initiator.engine.listening

        slab = torch.arange(1 << 16, dtype=torch.int32).view(torch.uint8).clone()
        region = target.register(slab).remote_region

        # add_peer() before register() must defer connect() until the first transfer.
        initiator.add_peer(target.connect_info())
        assert not initiator.engine.connected_called

        dst = torch.zeros(4096, dtype=torch.uint8)
        src = torch.arange(1024, dtype=torch.int32).view(torch.uint8).clone()
        dst_mem, src_mem = initiator.register(dst), initiator.register(src)
        with pytest.raises(RuntimeError, match="initiator"):
            _ = dst_mem.remote_region

        _read(initiator, dst_mem, region, [(0, 1024, 2048), (2048, 8192, 2048)])
        assert initiator.engine.connected_called
        assert torch.equal(dst[:2048], slab[1024:3072])
        assert torch.equal(dst[2048:], slab[8192:10240])

        slab.zero_()
        _write(initiator, src_mem, region, [(0, 1024, 2048), (2048, 8192, 2048)])
        assert torch.equal(slab[1024:3072], src[:2048])
        assert torch.equal(slab[8192:10240], src[2048:])
        assert int(slab[:1024].sum()) == 0
    finally:
        initiator.close()
        target.close()


def test_hixl_unknown_peer_and_restarted_peer_same_port(hixl_env):
    _fake, HixlEngine = hixl_env
    target1 = HixlEngine(role="target", host="127.0.0.1")
    port = target1.port
    initiator = HixlEngine(role="initiator", host="127.0.0.1")
    try:
        r1 = target1.register(torch.full((256,), 11, dtype=torch.uint8)).remote_region
        dst = torch.zeros(256, dtype=torch.uint8)
        dst_mem = initiator.register(dst)

        stranger = RemoteRegion("127.0.0.1:9", r1.addr, 256, "host", 0)
        with pytest.raises(RuntimeError, match="unknown"):
            _read(initiator, dst_mem, stranger, [(0, 0, 256)])
        with pytest.raises(RuntimeError, match="unknown"):
            _write(initiator, dst_mem, stranger, [(0, 0, 256)])

        info1 = target1.connect_info()
        initiator.add_peer(info1)
        _read(initiator, dst_mem, r1, [(0, 0, 256)])
        assert torch.all(dst == 11)
        target1.close()

        # Rebinding the same ip:port emits distinct connect_info bytes and forces reconnect.
        target2 = HixlEngine(role="target", host="127.0.0.1", port=port)
        try:
            assert target2.connect_info() != info1
            r2 = target2.register(torch.full((256,), 77, dtype=torch.uint8)).remote_region
            initiator.add_peer(target2.connect_info())
            assert len(initiator.engine.disconnect_calls) == 1
            _read(initiator, dst_mem, r2, [(0, 0, 256)])
            assert len(initiator.engine.connect_calls) == 2
            assert torch.all(dst == 77)
        finally:
            target2.close()
    finally:
        initiator.close()
        target1.close()


def test_hixl_timeout_and_cancel_orphan_quiesce(hixl_env):
    fake, HixlEngine = hixl_env
    target = HixlEngine(role="target", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", host="127.0.0.1", xfer_timeout=0.02, orphan_drain_timeout=0.05)
    try:
        region = target.register(torch.ones(256, dtype=torch.uint8)).remote_region
        buf_mem = initiator.register(torch.zeros(256, dtype=torch.uint8))
        initiator.add_peer(target.connect_info())

        fake.hang_reads = True
        with pytest.raises(TimeoutError, match="longer than"):
            _read(initiator, buf_mem, region, [(0, 0, 256)])
        assert region.peer in initiator.engine.disconnect_calls
        assert not initiator._orphan_handles

        # Re-register peer, then cancel an in-flight write and verify quiesce() drains it.
        initiator.add_peer(target.connect_info())

        async def _start_and_cancel():
            task = asyncio.create_task(initiator.write_ranges(buf_mem, region, [(0, 0, 256)]))
            await asyncio.sleep(0.002)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_start_and_cancel())
        assert len(initiator._orphan_handles) == 1
        with pytest.raises(RuntimeError, match="still running"):
            initiator.quiesce(timeout=0.01)

        req = next(iter(initiator._orphan_handles))
        initiator.engine._requests[req] = [fake.TransferStatus.COMPLETED]
        initiator.quiesce(timeout=0.5)
        assert not initiator._orphan_handles
    finally:
        fake.hang_reads = False
        initiator.close()
        target.close()


@pytest.mark.parametrize(
    ("device_name", "generation", "pin_memory"),
    [
        ("Ascend910B", AscendHardwareVersion.A2, True),
        ("Ascend910_9382", AscendHardwareVersion.A3, True),
        ("Ascend950DT_9582", AscendHardwareVersion.A5, False),
        ("unrecognized chip", AscendHardwareVersion.MAX_VERSION, True),
        (None, AscendHardwareVersion.NONE, True),
    ],
)
def test_npu_host_allocator_uses_runtime_chip_name(monkeypatch, caplog, device_name, generation, pin_memory):
    torch_npu = SimpleNamespace(npu=SimpleNamespace(get_device_name=lambda: device_name))
    if device_name is None:
        torch_npu.npu.get_device_name = Mock(side_effect=RuntimeError("no device"))
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)
    monkeypatch.delenv("VERL_P2P_HOST_ALLOC", raising=False)
    platform = PlatformNPU()
    monkeypatch.setattr(platform, "is_available", lambda: True)
    allocate = Mock()
    monkeypatch.setattr(torch, "empty", allocate)

    assert get_npu_hardware_version() == generation
    assert platform.alloc_pinned_host(32) is allocate.return_value
    allocate.assert_called_once_with(32, dtype=torch.uint8, pin_memory=pin_memory)
    assert ("VERL_P2P_HOST_ALLOC=pinned|malloc" in caplog.text) == (generation == AscendHardwareVersion.NONE)


@pytest.mark.parametrize("has_mempool", [True, False])
def test_npu_hixl_device_allocator_owns_pool(monkeypatch, has_mempool):
    pool = object()
    npu = SimpleNamespace()
    if has_mempool:
        npu.MemPool = Mock(return_value=pool)
        npu.use_mem_pool = Mock(return_value=nullcontext())
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    slab = SimpleNamespace()
    allocate = Mock(return_value=slab)
    monkeypatch.setattr(PlatformBase, "alloc_p2p_device", allocate)
    platform = PlatformNPU()

    assert platform.alloc_p2p_device(32) is slab
    allocate.assert_called_once_with(32)
    if has_mempool:
        npu.use_mem_pool.assert_called_once_with(pool)
        assert slab._verl_p2p_pool is pool
    else:
        assert not hasattr(slab, "_verl_p2p_pool")


@pytest.mark.parametrize(
    ("chip", "roce", "expect_hint"),
    [("Ascend910_9382", "0", True), ("Ascend910_9382", "1", False), ("Ascend950DT_9582", "0", False)],
)
def test_hixl_native_host_connect_failure_reports_hccs_hint(hixl_env, monkeypatch, chip, roce, expect_hint):
    fake, HixlEngine = hixl_env
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=SimpleNamespace(get_device_name=lambda: chip)))
    monkeypatch.setenv("HCCL_INTRA_ROCE_ENABLE", roce)
    target = HixlEngine(role="target", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", host="127.0.0.1")
    target.device = initiator.device = "npu"
    try:
        slab = torch.zeros(16, dtype=torch.uint8)
        registration = target.register(slab)
        region = registration.remote_region
        assert target.engine.mems[registration.handle] == (slab.data_ptr(), 16)
        dst = initiator.register(torch.zeros_like(slab))
        initiator.add_peer(target.connect_info())
        monkeypatch.setattr(initiator.engine, "connect", Mock(return_value=fake.FAILED))

        with pytest.raises(RuntimeError, match=f"HIXL connect.*code={fake.FAILED}") as exc:
            _read(initiator, dst, region, [(0, 0, 16)])
        assert ("HCCL_INTRA_ROCE_ENABLE=1" in str(exc.value)) == expect_hint
    finally:
        initiator.close()
        target.close()


@pytest.mark.parametrize(
    ("role", "chip", "hint"),
    [
        ("target", "Ascend910_9382", "use a remote device buffer"),
        ("initiator", "Ascend910B", "use a local device buffer"),
        ("initiator", "Ascend910_9382", None),
    ],
)
def test_hixl_native_host_registration_failure_reports_hccs_hint(hixl_env, monkeypatch, role, chip, hint):
    fake, HixlEngine = hixl_env
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=SimpleNamespace(get_device_name=lambda: chip)))
    monkeypatch.delenv("HCCL_INTRA_ROCE_ENABLE", raising=False)
    engine = HixlEngine(role=role, device="npu", host="127.0.0.1")
    try:
        monkeypatch.setattr(engine.engine, "register_mem", Mock(return_value=(fake.FAILED, 0)))
        with pytest.raises(RuntimeError, match=f"HIXL register_mem.*code={fake.FAILED}") as exc:
            engine.register(torch.zeros(16, dtype=torch.uint8))
        if hint:
            assert hint in str(exc.value)
        else:
            assert "HCCL_INTRA_ROCE_ENABLE" not in str(exc.value)
    finally:
        engine.close()


@pytest.mark.parametrize("has_async", [True, False])
def test_hixl_native_host_transfer_failure_reports_hccs_hint(monkeypatch, has_async):
    fake, HixlEngine = _load_hixl_backend(monkeypatch, has_async=has_async)
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu=SimpleNamespace(get_device_name=lambda: "Ascend910_9382"))
    )
    monkeypatch.delenv("HCCL_INTRA_ROCE_ENABLE", raising=False)
    target = HixlEngine(role="target", device="npu", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", device="npu", host="127.0.0.1")
    try:
        remote = target.register(torch.ones(16, dtype=torch.uint8)).remote_region
        dst = initiator.register(torch.zeros(16, dtype=torch.uint8))
        initiator.add_peer(target.connect_info())
        method = "transfer_async" if has_async else "transfer_sync"
        ret = (fake.FAILED, 0) if has_async else fake.FAILED
        monkeypatch.setattr(initiator.engine, method, Mock(return_value=ret))
        with pytest.raises(RuntimeError, match=rf"HIXL {method} READ.*use a remote device buffer"):
            _read(initiator, dst, remote, [(0, 0, 16)])
        assert initiator.engine.disconnect_calls == [remote.peer]
    finally:
        initiator.close()
        target.close()
        sys.modules.pop("verl.plugin.platform.p2p.hixl_backend", None)
        P2PBackendRegistry._by_name.pop("hixl", None)


@pytest.mark.parametrize("export_timeout", [True, False])
def test_hixl_sync_timeout_invalidates_peer(monkeypatch, export_timeout):
    fake, HixlEngine = _load_hixl_backend(monkeypatch, has_async=False)
    timeout = fake.TIMEOUT
    if not export_timeout:
        monkeypatch.delattr(fake, "TIMEOUT")
        timeout = 103901
    target = HixlEngine(role="target", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", host="127.0.0.1")
    try:
        remote = target.register(torch.ones(16, dtype=torch.uint8)).remote_region
        dst = initiator.register(torch.zeros(16, dtype=torch.uint8))
        initiator.add_peer(target.connect_info())
        native_sync = initiator.engine.transfer_sync
        monkeypatch.setattr(initiator.engine, "transfer_sync", Mock(return_value=timeout))

        with pytest.raises(TimeoutError, match=f"transfer_sync READ.*timed out: code={timeout}"):
            _read(initiator, dst, remote, [(0, 0, 16)])
        assert initiator.engine.disconnect_calls == [remote.peer]
        with pytest.raises(RuntimeError, match="unknown"):
            _read(initiator, dst, remote, [(0, 0, 16)])

        monkeypatch.setattr(initiator.engine, "transfer_sync", native_sync)
        initiator.add_peer(target.connect_info())
        _read(initiator, dst, remote, [(0, 0, 16)])
        assert dst.tensor.tolist() == [1] * 16
    finally:
        initiator.close()
        target.close()
        sys.modules.pop("verl.plugin.platform.p2p.hixl_backend", None)
        P2PBackendRegistry._by_name.pop("hixl", None)


def test_hixl_cancelled_sync_timeout_invalidates_peer_after_transfer_returns(monkeypatch):
    fake, HixlEngine = _load_hixl_backend(monkeypatch, has_async=False)
    target = HixlEngine(role="target", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", host="127.0.0.1")
    started = threading.Event()
    release = threading.Event()
    native_sync = initiator.engine.transfer_sync

    def _blocked_sync(*args, **kwargs):
        started.set()
        assert release.wait(5), "test did not release the simulated SDK transfer"
        return fake.TIMEOUT

    try:
        remote = target.register(torch.ones(16, dtype=torch.uint8)).remote_region
        dst = initiator.register(torch.zeros(16, dtype=torch.uint8))
        initiator.add_peer(target.connect_info())
        monkeypatch.setattr(initiator.engine, "transfer_sync", _blocked_sync)

        async def _cancel_in_flight():
            task = asyncio.create_task(initiator.read_ranges(dst, remote, [(0, 0, 16)]))
            assert await asyncio.to_thread(started.wait, 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_cancel_in_flight())
        assert not initiator.engine.disconnect_calls
        with pytest.raises(RuntimeError, match="still running"):
            initiator.quiesce(timeout=0)

        release.set()
        initiator.quiesce(timeout=2)
        assert initiator.engine.disconnect_calls == [remote.peer]
        with pytest.raises(RuntimeError, match="unknown"):
            _read(initiator, dst, remote, [(0, 0, 16)])

        monkeypatch.setattr(initiator.engine, "transfer_sync", native_sync)
        initiator.add_peer(target.connect_info())
        _read(initiator, dst, remote, [(0, 0, 16)])
        assert dst.tensor.tolist() == [1] * 16
    finally:
        release.set()
        initiator.close()
        target.close()
        sys.modules.pop("verl.plugin.platform.p2p.hixl_backend", None)
        P2PBackendRegistry._by_name.pop("hixl", None)


def test_hixl_sync_restart_keeps_new_registration_after_cancelled_transfer_times_out(monkeypatch):
    fake, HixlEngine = _load_hixl_backend(monkeypatch, has_async=False)
    target = HixlEngine(role="target", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", host="127.0.0.1")
    replacement = None
    started = threading.Event()
    release = threading.Event()
    native_sync = initiator.engine.transfer_sync

    def _blocked_sync(*args, **kwargs):
        started.set()
        assert release.wait(5), "test did not release the simulated SDK transfer"
        return fake.TIMEOUT

    try:
        old_region = target.register(torch.ones(16, dtype=torch.uint8)).remote_region
        dst = initiator.register(torch.zeros(16, dtype=torch.uint8))
        ranges = [(0, 0, 16)]
        initiator.add_peer(target.connect_info())
        blocked_sync = Mock(side_effect=_blocked_sync)
        monkeypatch.setattr(initiator.engine, "transfer_sync", blocked_sync)

        async def _restart_while_transfer_is_running():
            nonlocal replacement
            task = asyncio.create_task(initiator.read_ranges(dst, old_region, ranges))
            assert await asyncio.to_thread(started.wait, 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            queued = asyncio.create_task(initiator.read_ranges(dst, old_region, ranges))
            await asyncio.sleep(0)  # Submit the old request before replacing the peer.
            target.close()
            replacement = HixlEngine(role="target", host="127.0.0.1", port=target.port)
            remote = replacement.register(torch.full((16,), 7, dtype=torch.uint8)).remote_region
            assert remote.peer == old_region.peer
            initiator.add_peer(replacement.connect_info())
            assert not initiator.engine.disconnect_calls
            with pytest.raises(RuntimeError, match="still running"):
                initiator.quiesce(timeout=0)
            release.set()
            with pytest.raises(RuntimeError, match="registration .* changed"):
                await queued
            blocked_sync.assert_called_once()

            monkeypatch.setattr(initiator.engine, "transfer_sync", native_sync)
            await initiator.read_ranges(dst, remote, ranges)
            assert initiator.engine.disconnect_calls == [old_region.peer]
            assert initiator.engine.connect_calls == [old_region.peer, remote.peer]
            assert dst.tensor.tolist() == [7] * 16

        asyncio.run(_restart_while_transfer_is_running())
    finally:
        release.set()
        initiator.close()
        target.close()
        if replacement is not None:
            replacement.close()
        sys.modules.pop("verl.plugin.platform.p2p.hixl_backend", None)
        P2PBackendRegistry._by_name.pop("hixl", None)


def test_hixl_sync_fallback_and_ipv6_without_hixl_cs(monkeypatch):
    _fake, HixlEngine = _load_hixl_backend(monkeypatch, support_cs=False, has_async=False)
    target = HixlEngine(role="target", host="::1")
    initiator = HixlEngine(role="initiator", host="::1")
    try:
        assert target.endpoint.startswith("[::1]:") and initiator.endpoint == "[::1]"
        assert "LocalCommRes" not in target.engine.options

        slab = torch.arange(512, dtype=torch.int16).view(torch.uint8).clone()
        region = target.register(slab).remote_region
        dst, src = torch.zeros_like(slab), (slab ^ 0x3C).clone()
        dst_mem, src_mem = initiator.register(dst), initiator.register(src)
        with pytest.raises(RuntimeError, match="unknown"):
            _read(initiator, dst_mem, region, [(0, 0, slab.numel())])
        assert initiator._executor is None
        initiator.add_peer(target.connect_info())

        _read(initiator, dst_mem, region, [(0, 0, slab.numel())])
        assert torch.equal(dst, slab)
        _write(initiator, src_mem, region, [(0, 0, src.numel())])
        assert torch.equal(slab, src)
    finally:
        initiator.close()
        target.close()
        sys.modules.pop("verl.plugin.platform.p2p.hixl_backend", None)
        P2PBackendRegistry._by_name.pop("hixl", None)
