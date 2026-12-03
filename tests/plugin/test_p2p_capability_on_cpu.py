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
"""The P2P contract, on the loopback backend: no accelerator and no fabric needed.

What a backend must get right is exercised here against ``loopback``; ``nixl`` (and vendor/Ascend
backends) run the same contract on hardware. The container-NIC filtering that keeps
``nixl_agent()`` from dying in ``uct_iface_open`` is tested against a fake sysfs tree, since a CI
runner has neither a good nor a bad RoCE device.
"""

import asyncio
import sys
import threading
import types

import pytest
import torch

from verl.plugin.platform.p2p import P2PBackendRegistry, P2PEngine, RemoteRegion
from verl.plugin.platform.p2p.loopback import LoopbackEngine
from verl.plugin.platform.p2p.nic import local_rdma_devices, select_rdma_device


@pytest.fixture
def pair():
    """A target holding 4 MiB of known bytes and an initiator connected to it."""
    target, initiator = LoopbackEngine(role="target"), LoopbackEngine(role="initiator")
    slab = torch.arange(1 << 20, dtype=torch.int32).view(torch.uint8).clone()
    mem = target.register(slab)
    region = mem.remote_region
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


def test_read_ranges_lands_exactly_the_requested_bytes(pair):
    _target, initiator, slab, region = pair
    dst = torch.zeros(4096, dtype=torch.uint8)
    mem = initiator.register(dst)
    _read(initiator, mem, region, [(0, 1024, 2048), (2048, 1 << 19, 2048)])
    assert torch.equal(dst[:2048], slab[1024:3072])
    assert torch.equal(dst[2048:], slab[1 << 19 : (1 << 19) + 2048])


def test_write_ranges_lands_exactly_the_requested_bytes(pair):
    _target, initiator, slab, region = pair
    slab.zero_()
    src = torch.arange(1024, dtype=torch.int32).view(torch.uint8).clone()
    mem = initiator.register(src)
    _write(initiator, mem, region, [(0, 1024, 2048), (2048, 1 << 19, 2048)])
    assert torch.equal(slab[1024:3072], src[:2048])
    assert torch.equal(slab[1 << 19 : (1 << 19) + 2048], src[2048:])
    assert int(slab[:1024].sum()) == 0


def test_empty_read_and_write_are_no_ops(pair):
    _target, initiator, _slab, region = pair
    mem = initiator.register(torch.zeros(16, dtype=torch.uint8))
    _read(initiator, mem, region, [])
    _write(initiator, mem, region, [])


def test_reading_and_writing_unknown_peer_are_refused(pair):
    _target, initiator, _slab, region = pair
    mem = initiator.register(torch.zeros(64, dtype=torch.uint8))
    stranger = RemoteRegion("127.0.0.1:1", region.addr, region.nbytes, "host", 0)
    with pytest.raises(RuntimeError, match="unknown"):
        _read(initiator, mem, stranger, [(0, 0, 64)])
    with pytest.raises(RuntimeError, match="unknown"):
        _write(initiator, mem, stranger, [(0, 0, 64)])


def test_reading_and_writing_outside_registered_region_are_refused(pair):
    _target, initiator, _slab, region = pair
    mem = initiator.register(torch.zeros(64, dtype=torch.uint8))
    beyond = RemoteRegion(region.peer, region.addr + region.nbytes, 64, "host", 0)
    with pytest.raises((ConnectionError, OSError)):
        _read(initiator, mem, beyond, [(0, 0, 64)])
    with pytest.raises((ConnectionError, OSError)):
        _write(initiator, mem, beyond, [(0, 0, 64)])


def test_invalidate_peer_drops_the_connection(pair):
    _target, initiator, _slab, region = pair
    mem = initiator.register(torch.zeros(64, dtype=torch.uint8))
    _read(initiator, mem, region, [(0, 0, 64)])
    initiator.invalidate_peer(region.peer)
    with pytest.raises(RuntimeError, match="unknown"):
        _read(initiator, mem, region, [(0, 0, 64)])
    with pytest.raises(RuntimeError, match="unknown"):
        _write(initiator, mem, region, [(0, 0, 64)])


def test_an_initiator_has_nothing_to_offer():
    engine = LoopbackEngine(role="initiator")
    mem = engine.register(torch.zeros(64, dtype=torch.uint8))
    with pytest.raises(RuntimeError, match="initiator"):
        _ = mem.remote_region
    engine.close()


def test_unregistered_target_handle_clears_remote_region():
    engine = LoopbackEngine(role="target")
    try:
        mem = engine.register(torch.zeros(64, dtype=torch.uint8))
        assert mem.remote_region.peer == engine.name
        engine.unregister(mem)
        with pytest.raises(RuntimeError, match="unregistered"):
            _ = mem.remote_region
    finally:
        engine.close()


def test_split_caps_one_descriptor_and_keeps_the_bytes():
    engine = LoopbackEngine(role="initiator")
    engine.max_read_bytes = 1024
    assert engine.split([(0, 100, 2500)]) == [(0, 100, 1024), (1024, 1124, 1024), (2048, 2148, 452)]
    assert sum(n for _lo, _ro, n in engine.split([(0, 0, 4097)])) == 4097
    engine.close()


def test_oversized_read_and_write_are_split_and_still_correct(pair):
    _target, initiator, slab, region = pair
    initiator.max_read_bytes = 4096
    dst = torch.zeros(1 << 16, dtype=torch.uint8)
    mem = initiator.register(dst)
    _read(initiator, mem, region, [(0, 0, 1 << 16)])
    assert torch.equal(dst, slab[: 1 << 16])

    src = (dst ^ 0x5A).clone()
    src_mem = initiator.register(src)
    _write(initiator, src_mem, region, [(0, 0, 1 << 16)])
    assert torch.equal(slab[: 1 << 16], src)


def test_loopback_quiesce_waits_for_inflight_and_times_out_when_stuck():
    engine = LoopbackEngine(role="initiator")
    gate = threading.Event()
    started = threading.Event()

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


def test_nixl_orphan_quiesce_keeps_proc_handle_until_done(monkeypatch):
    """Cancelled NIXL transfers in PROC must not release early; quiesce() drains or raises."""
    fake_nixl = types.ModuleType("nixl")
    fake_api = types.ModuleType("nixl._api")

    class _FakeAgent:
        def __init__(self):
            self.states: dict[object, str] = {}
            self.released: list[object] = []

        def register_memory(self, t):
            return ("reg", t.data_ptr())

        def deregister_memory(self, d):
            pass

        def get_agent_metadata(self):
            return b"meta"

        def add_remote_agent(self, meta):
            return b"peer"

        def remove_remote_agent(self, peer):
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

    agent_holder = []

    def _make_agent(name, cfg=None):
        ag = _FakeAgent()
        agent_holder.append(ag)
        return ag

    fake_api.nixl_agent = _make_agent
    fake_api.nixl_agent_config = lambda backends=None: backends
    fake_nixl._api = fake_api
    monkeypatch.setitem(sys.modules, "nixl", fake_nixl)
    monkeypatch.setitem(sys.modules, "nixl._api", fake_api)
    sys.modules.pop("verl.plugin.platform.p2p.nixl_backend", None)

    from verl.plugin.platform.p2p.nixl_backend import NixlEngine

    eng = NixlEngine(role="initiator")
    ag = agent_holder[0]
    buf = torch.zeros(64, dtype=torch.uint8)
    mem = eng.register(buf)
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
    # Still PROC: handle must be parked in _orphans, NOT released!
    assert len(eng._orphans) == 1 and ag.released == []
    with pytest.raises(RuntimeError, match="still running"):
        eng.quiesce(timeout=0.005)
    assert len(eng._orphans) == 1 and ag.released == []

    # Once UCX finishes DMA, quiesce() releases the handle cleanly.
    h = eng._orphans[0]
    ag.states[h] = "DONE"
    eng.quiesce(timeout=0.5)
    assert eng._orphans == [] and ag.released == [h]
    eng.close()
    P2PBackendRegistry._by_name.pop("nixl", None)
    sys.modules.pop("verl.plugin.platform.p2p.nixl_backend", None)


# ---------------------------------------------------------------- registry


def test_registry_resolution_order():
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
        # the vendor's own backend wins over the platform default
        assert P2PBackendRegistry.resolve("auto", vendor="test-vendor", default="loopback") is _Vendor
        assert P2PBackendRegistry.resolve("auto", vendor="nobody", default="loopback") is LoopbackEngine
        assert P2PBackendRegistry.resolve("auto", vendor="nobody") is None
    finally:
        P2PBackendRegistry._by_name.pop("test-vendor-backend", None)
        P2PBackendRegistry._by_vendor.pop("test-vendor", None)


def test_an_unknown_backend_is_an_error_rather_than_a_fallback():
    with pytest.raises(ValueError, match="not available"):
        P2PBackendRegistry.resolve("no-such-backend", default="loopback")


def test_platform_hands_out_the_engine_it_has(monkeypatch):
    from verl.plugin.platform import get_platform

    platform = get_platform()
    monkeypatch.setattr(type(platform), "default_p2p_backend", lambda self: "loopback", raising=False)
    engine = platform.new_p2p_engine(role="initiator")
    assert isinstance(engine, LoopbackEngine)
    engine.close()
    monkeypatch.setattr(type(platform), "default_p2p_backend", lambda self: None, raising=False)
    assert platform.new_p2p_engine(role="initiator") is None


def test_alloc_pinned_host_is_a_flat_byte_buffer():
    from verl.plugin.platform import get_platform

    slab = get_platform().alloc_pinned_host(4096)
    assert slab.dtype == torch.uint8 and slab.numel() == 4096 and slab.device.type == "cpu"


# ---------------------------------------------------------------- container NICs


def _fake_sysfs(tmp_path, devices):
    for device, gids in devices.items():
        port = tmp_path / device / "ports" / "1" / "gids"
        port.mkdir(parents=True)
        for i, gid in enumerate(gids):
            (port / str(i)).write_text(gid + "\n")
    return str(tmp_path)


def test_empty_gid_devices_are_dropped(tmp_path):
    zero = "0000:0000:0000:0000:0000:0000:0000:0000"
    root = _fake_sysfs(
        tmp_path,
        {
            "mlx5_bond_0": [zero, "fe80:0000:0000:0000:0a00:27ff:fe4e:66a1"],
            "mlx5_bond_1": [zero, zero],
        },
    )
    assert local_rdma_devices(root) == ["mlx5_bond_0:1"]


def test_no_usable_device_at_all(tmp_path):
    zero = "0000:0000:0000:0000:0000:0000:0000:0000"
    root = _fake_sysfs(tmp_path, {"mlx5_bond_0": [zero]})
    assert local_rdma_devices(root) == []
    assert select_rdma_device(0, root) is None


def test_one_nic_per_local_rank(tmp_path):
    gid = "fe80:0000:0000:0000:0a00:27ff:fe4e:66a1"
    root = _fake_sysfs(tmp_path, {f"mlx5_bond_{i}": [gid] for i in range(4)})
    assert [select_rdma_device(rank, root) for rank in range(5)] == [
        "mlx5_bond_0:1",
        "mlx5_bond_1:1",
        "mlx5_bond_2:1",
        "mlx5_bond_3:1",
        "mlx5_bond_0:1",
    ]


def test_missing_sysfs_is_not_an_error(tmp_path):
    assert local_rdma_devices(str(tmp_path / "nothing-here")) == []


def test_host_nics_without_a_uverbs_device_are_dropped(tmp_path):
    """sysfs shows a container the host's NICs, GIDs and all; only /dev/infiniband says which
    ones it can open. This is the 4x H20 container: a live GID on mlx5_0, which is not mapped."""
    gid = "fe80:0000:0000:0000:5054:00ff:fe60:9505"
    root = _fake_sysfs(tmp_path / "class" / "infiniband", {"mlx5_0": [gid], "mlx5_bond_1": [gid]})
    dev = tmp_path / "dev"
    dev.mkdir()
    for uverbs, ibdev in (("uverbs0", "mlx5_bond_1"), ("uverbs5", "mlx5_0")):
        (tmp_path / "class" / "infiniband_verbs" / uverbs).mkdir(parents=True)
        (tmp_path / "class" / "infiniband_verbs" / uverbs / "ibdev").write_text(ibdev + "\n")
    (dev / "uverbs0").touch()
    assert local_rdma_devices(root, str(dev)) == ["mlx5_bond_1:1"]


def test_inactive_ports_are_dropped_and_devices_sort_naturally(tmp_path):
    gid = "fe80:0000:0000:0000:0a00:27ff:fe4e:66a1"
    root = _fake_sysfs(tmp_path, {f"mlx5_{i}": [gid] for i in (10, 2, 3)})
    (tmp_path / "mlx5_2" / "ports" / "1" / "state").write_text("4: ACTIVE\n")
    (tmp_path / "mlx5_3" / "ports" / "1" / "state").write_text("1: DOWN\n")
    assert local_rdma_devices(root) == ["mlx5_2:1", "mlx5_10:1"]
