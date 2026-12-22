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
3. ``HixlEngine`` Ascend CANN invariants (fake ``hixl_py.cc`` stub): deferred non-blocking connect,
   same-port restart nonce, registration-guarded invalidation, timeout/cancel orphan drain, and
   HixlCS auto-probe.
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
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from verl.plugin.platform.p2p import P2PBackendRegistry, P2PEngine, RemoteRegion
from verl.plugin.platform.p2p.backends.loopback import LoopbackEngine
from verl.plugin.platform.p2p.utils import local_rdma_devices, rdma_device_ipv4, resolve_npu_roce_ip, select_rdma_device
from verl.plugin.platform.platform_base import PlatformBase
from verl.plugin.platform.platform_npu import PlatformNPU
from verl.utils.distributed.device import AscendHardwareVersion, get_npu_hardware_version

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


def test_p2p_register_rejects_non_contiguous_and_supports_multidim_contiguous(pair):
    _target, initiator, slab, region = pair
    base = torch.arange(32, dtype=torch.int32).reshape(4, 8)
    for bad in (base.t(), base[:, ::2], torch.zeros(4, dtype=torch.uint8).expand(4, 4)):
        with pytest.raises(ValueError, match="contiguous"):
            initiator.register(bad)

    dst_2d = torch.zeros((4, 8), dtype=torch.int32)
    dst_mem = initiator.register(dst_2d)
    nbytes = dst_2d.numel() * dst_2d.element_size()
    _read(initiator, dst_mem, region, [(0, 256, nbytes)])
    assert torch.equal(dst_2d.view(-1).view(torch.uint8), slab[256 : 256 + nbytes])

    src_2d = torch.arange(32, dtype=torch.int32).reshape(4, 8)
    src_mem = initiator.register(src_2d)
    _write(initiator, src_mem, region, [(0, 512, nbytes)])
    assert torch.equal(slab[512 : 512 + nbytes], src_2d.view(-1).view(torch.uint8))


def test_p2p_validate_and_split_bounds_and_unregistered(pair):
    _target, initiator, _slab, region = pair
    mem = initiator.register(torch.zeros(64, dtype=torch.uint8))

    # Zero-byte in-bounds range is a no-op.
    _read(initiator, mem, region, [(64, region.nbytes, 0)])
    _write(initiator, mem, region, [(64, region.nbytes, 0)])

    for bad_ranges, pattern in (
        ([(-1, 0, 8)], "non-negative"),
        ([(0, -1, 8)], "non-negative"),
        ([(0, 0, -4)], "non-negative"),
        ([(32, 0, 33)], "local range"),
        ([(65, 0, 0)], "local range"),
        ([(0, region.nbytes - 4, 8)], "remote range"),
        ([(0, region.nbytes + 1, 0)], "remote range"),
    ):
        with pytest.raises(ValueError, match=pattern):
            _read(initiator, mem, region, bad_ranges)
        with pytest.raises(ValueError, match=pattern):
            _write(initiator, mem, region, bad_ranges)

    initiator.unregister(mem)
    for ranges in ([], [(0, 0, 8)]):
        with pytest.raises(RuntimeError, match="unregistered"):
            _read(initiator, mem, region, ranges)
        with pytest.raises(RuntimeError, match="unregistered"):
            _write(initiator, mem, region, ranges)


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
    sys.modules.pop("verl.plugin.platform.p2p.backends.nixl", None)
    P2PBackendRegistry._by_name.pop("nixl", None)
    P2PBackendRegistry._import_errors.pop("nixl", None)

    try:
        from verl.plugin.platform.p2p.backends.nixl import NixlEngine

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
        sys.modules.pop("verl.plugin.platform.p2p.backends.nixl", None)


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
    assert select_rdma_device(all_zero) is None

    mixed = _fake_sysfs(
        tmp_path / "mixed",
        {"mlx5_10": [zero, gid], "mlx5_2": [gid], "mlx5_3": [gid], "mlx5_bad": [zero, zero]},
    )
    (tmp_path / "mixed" / "mlx5_2" / "ports" / "1" / "state").write_text("4: ACTIVE\n")
    (tmp_path / "mixed" / "mlx5_3" / "ports" / "1" / "state").write_text("1: DOWN\n")
    assert local_rdma_devices(mixed) == ["mlx5_2:1", "mlx5_10:1"]


def test_rdma_nic_uverbs_and_rank_selection(tmp_path, monkeypatch):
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
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    selected = []
    for rank in range(5):
        monkeypatch.setenv("LOCAL_RANK", str(rank))
        selected.append(select_rdma_device(ranks_root, pci_root=str(tmp_path / "no_pci"), gpu_pci_bdf=""))
    assert selected == [
        "mlx5_bond_0:1",
        "mlx5_bond_1:1",
        "mlx5_bond_2:1",
        "mlx5_bond_3:1",
        "mlx5_bond_0:1",
    ]


def test_rdma_nic_nvml_physical_index_without_env_parsing(tmp_path, monkeypatch):
    """Physical GPU index comes from NVML by PCIe BDF; CUDA_VISIBLE_DEVICES is never parsed."""
    import verl.plugin.platform.p2p.utils as p2p_utils

    gid = "fe80:0000:0000:0000:5054:00ff:fe60:9505"
    ranks_root = _fake_sysfs(tmp_path / "ranks", {f"mlx5_bond_{i}": [gid] for i in range(8)})
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-uuid-isolated")

    # Even without PCIe sysfs, NVML resolves the GPU BDF to its physical index on the node.
    bdf_to_idx = {f"0000:{0x10 + i:02x}:00.0": i for i in range(8)}
    monkeypatch.setattr(p2p_utils, "_nvml_physical_index", lambda bdf: bdf_to_idx.get(bdf))
    for bdf, phys_gpu in bdf_to_idx.items():
        assert (
            select_rdma_device(ranks_root, pci_root=str(tmp_path / "no_pci"), gpu_pci_bdf=bdf)
            == f"mlx5_bond_{phys_gpu}:1"
        )

    # Without NVML or PCIe sysfs, CUDA_VISIBLE_DEVICES is not parsed; selection falls back to LOCAL_RANK.
    monkeypatch.setattr(p2p_utils, "_nvml_physical_index", lambda _bdf: None)
    monkeypatch.setattr(p2p_utils, "_active_gpu_device", lambda: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6")
    monkeypatch.setenv("LOCAL_RANK", "2")
    assert select_rdma_device(ranks_root, pci_root=str(tmp_path / "no_pci"), gpu_pci_bdf="") == "mlx5_bond_2:1"


def test_rdma_nic_pcie_topology_autodetect(tmp_path, monkeypatch):
    """PCIe topology probing picks the PIX NIC behind the same switch regardless of LOCAL_RANK or UUIDs."""
    gid = "fe80:0000:0000:0000:5054:00ff:fe60:9505"
    ib_root = _fake_sysfs(tmp_path / "infiniband", {f"mlx5_bond_{i}": [gid] for i in range(4)})
    pci_root = tmp_path / "pci"
    pci_root.mkdir()
    sys_dev = tmp_path / "devices"

    # Mirror an H20-style dual-NUMA PCIe tree where GPU i and mlx5_bond_i share a PCIe switch.
    topo = [
        (
            "0000:03:00.0",
            "pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:00.0/0000:03:00.0",
            "pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:01.0/0000:04:00.0",
            0,
        ),
        (
            "0000:16:00.0",
            "pci0000:12/0000:12:01.1/0000:13:00.0/0000:14:01.0/0000:16:00.0",
            "pci0000:12/0000:12:01.1/0000:13:00.0/0000:14:00.0/0000:15:00.0",
            0,
        ),
        (
            "0000:1c:00.0",
            "pci0000:12/0000:12:03.1/0000:19:00.0/0000:1a:01.0/0000:1c:00.0",
            "pci0000:12/0000:12:03.1/0000:19:00.0/0000:1a:00.0/0000:1b:00.0",
            0,
        ),
        (
            "0000:84:00.0",
            "pci0000:80/0000:80:01.1/0000:81:00.0/0000:82:01.0/0000:84:00.0",
            "pci0000:80/0000:80:01.1/0000:81:00.0/0000:82:00.0/0000:83:00.0",
            1,
        ),
    ]
    for i, (bdf, gpu_rel, nic_rel, numa) in enumerate(topo):
        gpu_dir = sys_dev / gpu_rel
        nic_dir = sys_dev / nic_rel
        gpu_dir.mkdir(parents=True)
        nic_dir.mkdir(parents=True)
        (gpu_dir / "numa_node").write_text(f"{numa}\n")
        (nic_dir / "numa_node").write_text(f"{numa}\n")
        (pci_root / bdf).symlink_to(gpu_dir)
        (Path(ib_root) / f"mlx5_bond_{i}" / "device").symlink_to(nic_dir)

    from verl.plugin.platform.p2p import utils as p2p_utils

    # Even with LOCAL_RANK=0 and UUID-style CUDA_VISIBLE_DEVICES, PCIe proximity picks the exact PIX NIC
    # without needing NVML / physical rank resolution when a single NIC is nearest.
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-deadbeef-uuid")
    orig_resolve_gpu_rank = p2p_utils._resolve_gpu_physical_rank
    monkeypatch.setattr(
        p2p_utils,
        "_resolve_gpu_physical_rank",
        Mock(side_effect=AssertionError("must not resolve physical rank when PCIe match is unique")),
    )
    for i, (bdf, *_rest) in enumerate(topo):
        assert select_rdma_device(ib_root, pci_root=str(pci_root), gpu_pci_bdf=bdf) == f"mlx5_bond_{i}:1"
    monkeypatch.setattr(p2p_utils, "_resolve_gpu_physical_rank", orig_resolve_gpu_rank)

    # Tie-breaker: two NICs on the exact same switch split cleanly by NVML physical GPU index,
    # even when LOCAL_RANK=0 and CUDA_VISIBLE_DEVICES is a UUID.

    dual_root = _fake_sysfs(tmp_path / "dual_ib", {"mlx5_0": [gid], "mlx5_1": [gid]})
    sw = sys_dev / "pci0000:50/0000:50:01.0/0000:51:00.0"
    for name in ("0000:52:00.0", "0000:53:00.0", "0000:54:00.0"):
        d = sw / name
        d.mkdir(parents=True)
        (d / "numa_node").write_text("0\n")
    (pci_root / "0000:52:00.0").symlink_to(sw / "0000:52:00.0")
    (Path(dual_root) / "mlx5_0" / "device").symlink_to(sw / "0000:53:00.0")
    (Path(dual_root) / "mlx5_1" / "device").symlink_to(sw / "0000:54:00.0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-deadbeef-uuid")
    monkeypatch.setattr(p2p_utils, "_nvml_physical_index", lambda bdf: 0 if bdf == "0000:52:00.0" else None)
    assert select_rdma_device(dual_root, pci_root=str(pci_root), gpu_pci_bdf="0000:52:00.0") == "mlx5_0:1"
    monkeypatch.setattr(p2p_utils, "_nvml_physical_index", lambda bdf: 1 if bdf == "0000:52:00.0" else None)
    assert select_rdma_device(dual_root, pci_root=str(pci_root), gpu_pci_bdf="0000:52:00.0") == "mlx5_1:1"

    # Without NVML, ties fall back to LOCAL_RANK.
    monkeypatch.setattr(p2p_utils, "_nvml_physical_index", lambda _bdf: None)
    monkeypatch.setattr(p2p_utils, "_active_gpu_device", lambda: None)
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert select_rdma_device(dual_root, pci_root=str(pci_root), gpu_pci_bdf="0000:52:00.0") == "mlx5_1:1"


# ---------------------------------------------------------------- Ascend HIXL


def _build_fake_hixl(*, support_cs: bool = True):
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


def _load_hixl_backend(monkeypatch, *, support_cs: bool = True):
    fake = _build_fake_hixl(support_cs=support_cs)
    monkeypatch.setitem(sys.modules, "hixl", fake)
    sys.modules.pop("verl.plugin.platform.p2p.backends.hixl", None)
    P2PBackendRegistry._by_name.pop("hixl", None)
    P2PBackendRegistry._import_errors.pop("hixl", None)
    return fake, importlib.import_module("verl.plugin.platform.p2p.backends.hixl").HixlEngine


@pytest.fixture
def hixl_env(monkeypatch):
    fake, HixlEngine = _load_hixl_backend(monkeypatch, support_cs=True)
    try:
        yield fake, HixlEngine
    finally:
        sys.modules.pop("verl.plugin.platform.p2p.backends.hixl", None)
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


@pytest.mark.parametrize("options, expected", [({}, 0.0005), ({"read_poll_interval": 0.001}, 0.001)])
def test_hixl_read_poll_interval(hixl_env, monkeypatch, options, expected):
    _, engine = hixl_env
    target = engine(role="target", host="127.0.0.1")
    client = PlatformNPU().new_p2p_engine(backend="hixl", host="127.0.0.1", **options)
    waits = []

    async def sleep(delay):
        waits.append(delay)

    backend = sys.modules[engine.__module__]
    monkeypatch.setattr(backend, "asyncio", SimpleNamespace(get_running_loop=asyncio.get_running_loop, sleep=sleep))
    try:
        region = target.register(torch.ones(64, dtype=torch.uint8)).remote_region
        buf = client.register(torch.zeros(64, dtype=torch.uint8))
        client.add_peer(target.connect_info())
        _read(client, buf, region, [(0, 0, 64)])
        _write(client, buf, region, [(0, 0, 64)])
        assert waits == [expected, 0.0005]

        # A longer configured sleep must not consume more than the remaining timeout.
        client.xfer_timeout = 0.0002
        ticks = iter([0.0, 0.00005, 1.0, 1.00005])
        with monkeypatch.context() as scoped:
            scoped.setattr(backend, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
            _read(client, buf, region, [(0, 0, 64)])
            _write(client, buf, region, [(0, 0, 64)])
        assert waits == pytest.approx([expected, 0.0005, 0.00015, 0.00015])
    finally:
        client.close()
        target.close()


@pytest.mark.parametrize("interval", [True, False, 0.0, -1.0, float("inf"), float("nan")])
def test_hixl_rejects_invalid_read_poll_interval(hixl_env, interval):
    _, engine = hixl_env
    with pytest.raises(ValueError, match="read_poll_interval"):
        engine(host="127.0.0.1", read_poll_interval=interval)


@pytest.mark.parametrize("failure", ["status", "exception"])
def test_hixl_failed_staging_rollback_keeps_buffer_until_retry(hixl_env, monkeypatch, failure):
    from verl.checkpoint_engine.sharded_p2p_checkpoint_engine import ShardedP2PCheckpointEngine

    fake, HixlEngine = hixl_env
    transport = HixlEngine(role="target", host="127.0.0.1")
    trainer = ShardedP2PCheckpointEngine(bucket_size=256, device="cpu", p2p_backend="loopback")
    trainer.p2p = transport
    native = transport.engine
    original_register, original_remove = native.register_mem, native.deregister_mem
    retained = []
    fail_registration = True
    fail_deregister = True

    def register_mem(desc, kind):
        if fail_registration and retained:
            return fake.FAILED, 0
        result = original_register(desc, kind)
        if not retained:
            retained.append(result[1])
        return result

    def deregister_mem(handle):
        if fail_deregister:
            if failure == "exception":
                raise OSError("injected deregister")
            return fake.FAILED
        return original_remove(handle)

    monkeypatch.setattr(native, "register_mem", register_mem)
    monkeypatch.setattr(native, "deregister_mem", deregister_mem)
    try:
        with pytest.raises(RuntimeError, match="deregister_mem") as error:
            trainer.prepare()
        assert "register_mem" in str(error.value.__context__)
        [handle] = retained
        [mem] = transport.mems
        assert mem.handle == handle and not mem._unregistered
        assert handle in native.mems
        assert not trainer.bufs and not trainer.regions
        assert trainer.reg_mems == [mem]

        fail_registration = False
        with pytest.raises(RuntimeError, match="deregister_mem"):
            trainer.prepare()
        assert set(native.mems) == {handle}
        assert trainer.reg_mems == [mem]
        assert not trainer.bufs

        fail_deregister = False
        trainer.prepare()
        assert mem._unregistered and handle not in native.mems
        assert len(native.mems) == len(trainer.bufs) == trainer.num_buffers
    finally:
        fail_deregister = False
        trainer.close()
    assert not native.mems


@pytest.mark.parametrize("failure", ["status", "exception"])
def test_hixl_failed_disconnect_blocks_growth_until_link_retires(hixl_env, monkeypatch, failure):
    from verl.checkpoint_engine.sharded_p2p_checkpoint_engine import ShardedP2PCheckpointEngine

    fake, HixlEngine = hixl_env
    target = HixlEngine(role="target", host="127.0.0.1")
    transport = HixlEngine(role="target", host="127.0.0.1")
    trainer = ShardedP2PCheckpointEngine(bucket_size=256, device="cpu", p2p_backend="loopback")
    trainer.p2p = transport
    native = transport.engine
    native_disconnect = native.disconnect
    fail_disconnect = True

    def disconnect(peer, timeout_in_millis=1000):
        if fail_disconnect:
            if failure == "exception":
                raise OSError("injected disconnect")
            return fake.FAILED
        result = native_disconnect(peer, timeout_in_millis)
        # Once the last link has been retired the stub permits new registrations.
        native.connected_called = bool(native.peers)
        return result

    try:
        trainer.prepare()
        region = target.register(torch.zeros(32, dtype=torch.uint8)).remote_region
        info = target.connect_info()
        peer = transport.add_peer(info)
        trainer.peers[peer] = SimpleNamespace(name=peer, meta=SimpleNamespace(p2p_info=info))
        _write(transport, trainer.reg_mems[0], region, [(0, 0, 32)])
        old_handles = set(native.mems)
        connect_count = len(native.connect_calls)
        transfers = Mock(wraps=native.transfer_async)
        monkeypatch.setattr(native, "transfer_async", transfers)
        monkeypatch.setattr(native, "disconnect", disconnect)

        with pytest.raises(RuntimeError, match="disconnect"):
            trainer._ensure_send_capacity(1 << 20)
        assert set(native.mems) == old_handles
        assert peer in native.peers
        # A new registration cannot turn the unconfirmed link into a usable link.
        with pytest.raises(RuntimeError, match="disconnect"):
            transport.add_peer(info)
        with pytest.raises(RuntimeError, match="disconnect|unknown"):
            _write(transport, trainer.reg_mems[0], region, [(0, 0, 32)])
        assert len(native.connect_calls) == connect_count
        transfers.assert_not_called()

        fail_disconnect = False
        trainer._ensure_send_capacity(1 << 20)
        assert not old_handles.intersection(native.mems)
        trainer.bufs[0][:32].fill_(19)
        _write(transport, trainer.reg_mems[0], region, [(0, 0, 32)])
        assert len(native.connect_calls) == connect_count + 1
        assert torch.all(target.mems[0].tensor == 19)
    finally:
        fail_disconnect = False
        trainer.close()
        target.close()


def test_hixl_close_retries_unconfirmed_deregistration(hixl_env, monkeypatch):
    fake, HixlEngine = hixl_env
    transport = HixlEngine(role="target", host="127.0.0.1")
    mem = transport.register(torch.zeros(64, dtype=torch.uint8))
    handle = mem.handle
    original = transport.engine.deregister_mem
    finalize = Mock(wraps=transport.engine.finalize)
    with monkeypatch.context() as faults:
        faults.setattr(transport.engine, "deregister_mem", lambda handle: fake.FAILED)
        faults.setattr(transport.engine, "finalize", finalize)
        with pytest.raises(RuntimeError, match="deregister_mem"):
            transport.close()
        assert transport.mems == [mem] and not mem._unregistered
        assert handle in transport.engine.mems
        finalize.assert_not_called()
        faults.setattr(transport.engine, "deregister_mem", original)
        transport.close()
        finalize.assert_called_once()
        assert not transport.mems and mem._unregistered


def test_hixl_disconnect_not_connected_retires_link(hixl_env, monkeypatch):
    fake, HixlEngine = hixl_env
    target = HixlEngine(role="target", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", host="127.0.0.1")
    try:
        region = target.register(torch.zeros(32, dtype=torch.uint8)).remote_region
        mem = initiator.register(torch.ones(32, dtype=torch.uint8))
        peer = initiator.add_peer(target.connect_info())
        _write(initiator, mem, region, [(0, 0, 32)])
        initiator.engine.peers.clear()
        with monkeypatch.context() as faults:
            faults.setattr(initiator.engine, "disconnect", lambda *args, **kwargs: fake.NOT_CONNECTED)
            initiator.invalidate_peer(peer)
        assert peer not in initiator._connected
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


def test_hixl_timeout_and_cancel_orphan_quiesce(hixl_env, monkeypatch):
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

        async def _start_and_cancel():
            task = asyncio.create_task(initiator.write_ranges(buf_mem, region, [(0, 0, 256)]))
            while not initiator._active_handles:
                await asyncio.sleep(0.001)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        # Cancelled orphan disconnects the stalled peer during quiesce() and drains cleanly.
        initiator.add_peer(target.connect_info())
        disconnects_before = len(initiator.engine.disconnect_calls)
        asyncio.run(_start_and_cancel())
        assert len(initiator._orphan_handles) == 1
        initiator.quiesce(timeout=0.5)
        assert not initiator._orphan_handles
        assert len(initiator.engine.disconnect_calls) == disconnects_before + 1

        # If a handle still remains WAITING even after disconnect(), quiesce() fails until terminal.
        initiator.add_peer(target.connect_info())
        asyncio.run(_start_and_cancel())
        assert len(initiator._orphan_handles) == 1
        orig_disconnect = initiator.engine.disconnect
        monkeypatch.setattr(initiator.engine, "disconnect", lambda peer, timeout_in_millis=1000: fake.SUCCESS)
        with pytest.raises(RuntimeError, match="still running"):
            initiator.quiesce(timeout=0.01)

        monkeypatch.setattr(initiator.engine, "disconnect", orig_disconnect)
        req = next(iter(initiator._orphan_handles))
        initiator.engine._requests[req] = [fake.TransferStatus.COMPLETED]
        initiator.quiesce(timeout=0.5)
        assert not initiator._orphan_handles
    finally:
        fake.hang_reads = False
        initiator.close()
        target.close()


@pytest.mark.parametrize(
    ("device_name", "raises", "generation", "pin_memory"),
    [
        ("Ascend910B", False, AscendHardwareVersion.A2, True),
        ("Ascend910_9382", False, AscendHardwareVersion.A3, True),
        ("Ascend950DT_9582", False, AscendHardwareVersion.A5, False),
        ("unrecognized chip", False, AscendHardwareVersion.MAX_VERSION, True),
        (None, False, AscendHardwareVersion.NONE, True),
        (None, True, AscendHardwareVersion.NONE, True),
    ],
)
def test_npu_host_allocator_uses_runtime_chip_name(monkeypatch, caplog, device_name, raises, generation, pin_memory):
    get_name = Mock(side_effect=RuntimeError("no device")) if raises else (lambda: device_name)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=SimpleNamespace(get_device_name=get_name)))
    monkeypatch.delenv("VERL_P2P_HOST_ALLOC", raising=False)
    platform = PlatformNPU()
    monkeypatch.setattr(platform, "is_available", lambda: True)
    allocate = Mock()
    monkeypatch.setattr(torch, "empty", allocate)

    assert get_npu_hardware_version() == generation
    assert platform.alloc_pinned_host(32) is allocate.return_value
    allocate.assert_called_once_with(32, dtype=torch.uint8, pin_memory=pin_memory)
    assert ("VERL_P2P_HOST_ALLOC=pinned|malloc" in caplog.text) == (generation == AscendHardwareVersion.NONE)


@pytest.mark.parametrize("npu_mode", ["mempool", "no_mempool", "no_torch_npu"])
def test_npu_hixl_device_allocator_owns_pool(monkeypatch, npu_mode):
    pool = object()
    if npu_mode == "no_torch_npu":
        monkeypatch.delattr(torch, "npu", raising=False)
    else:
        npu = SimpleNamespace()
        if npu_mode == "mempool":
            npu.MemPool = Mock(return_value=pool)
            npu.use_mem_pool = Mock(return_value=nullcontext())
        monkeypatch.setattr(torch, "npu", npu, raising=False)
    slab = SimpleNamespace()
    allocate = Mock(return_value=slab)
    monkeypatch.setattr(PlatformBase, "alloc_p2p_device", allocate)
    platform = PlatformNPU()

    assert platform.alloc_p2p_device(32) is slab
    allocate.assert_called_once_with(32)
    if npu_mode == "mempool":
        npu.use_mem_pool.assert_called_once_with(pool)
        assert slab._verl_p2p_pool is pool
    else:
        assert not hasattr(slab, "_verl_p2p_pool")


@pytest.mark.parametrize(
    ("chip", "remote", "roce", "expect_hint", "expect_fabric"),
    [
        ("Ascend910B", True, "0", True, False),
        ("Ascend910B", False, "0", True, False),
        ("Ascend910_9382", True, "0", True, True),
        ("Ascend910_9382", False, "0", False, False),
        ("Ascend910_9382", True, "1", False, False),
        ("Ascend950DT_9582", True, "0", False, False),
    ],
)
def test_hixl_host_memory_hint_matrix(hixl_env, monkeypatch, chip, remote, roce, expect_hint, expect_fabric):
    _fake, HixlEngine = hixl_env
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=SimpleNamespace(get_device_name=lambda: chip)))
    monkeypatch.setenv("HCCL_INTRA_ROCE_ENABLE", roce)
    engine = HixlEngine(role="initiator", device="npu", host="127.0.0.1")
    try:
        hint = engine._host_memory_hint("host", remote=remote)
        assert bool(hint) == expect_hint
        if expect_hint:
            assert "platform.alloc_p2p_device()" in hint
            assert "HCCL_INTRA_ROCE_ENABLE=1" in hint
        assert ("EnableUseFabricMem" in hint) == expect_fabric
        assert engine._host_memory_hint("device", remote=remote) == ""
    finally:
        engine.close()


def test_hixl_host_hint_wired_to_register_connect_and_transfer(hixl_env, monkeypatch):
    fake, HixlEngine = hixl_env
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu=SimpleNamespace(get_device_name=lambda: "Ascend910_9382"))
    )
    monkeypatch.delenv("HCCL_INTRA_ROCE_ENABLE", raising=False)
    target = HixlEngine(role="target", device="npu", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", device="npu", host="127.0.0.1")
    try:
        slab = torch.ones(16, dtype=torch.uint8)
        region = target.register(slab).remote_region
        dst = initiator.register(torch.zeros_like(slab))
        initiator.add_peer(target.connect_info())

        monkeypatch.setattr(target.engine, "register_mem", Mock(return_value=(fake.FAILED, 0)))
        with pytest.raises(RuntimeError, match="HIXL register_mem.*HCCL_INTRA_ROCE_ENABLE=1"):
            target.register(torch.zeros(16, dtype=torch.uint8))

        native_connect = initiator.engine.connect
        monkeypatch.setattr(initiator.engine, "connect", Mock(return_value=fake.FAILED))
        with pytest.raises(RuntimeError, match="HIXL connect.*HCCL_INTRA_ROCE_ENABLE=1"):
            _read(initiator, dst, region, [(0, 0, 16)])

        monkeypatch.setattr(initiator.engine, "connect", native_connect)
        monkeypatch.setattr(initiator.engine, "transfer_async", Mock(return_value=(fake.FAILED, 0)))
        with pytest.raises(RuntimeError, match="HIXL transfer_async READ.*HCCL_INTRA_ROCE_ENABLE=1"):
            _read(initiator, dst, region, [(0, 0, 16)])
        assert initiator.engine.disconnect_calls == [region.peer]
    finally:
        initiator.close()
        target.close()


def test_hixl_async_connect_does_not_block_event_loop(hixl_env, monkeypatch):
    _fake, HixlEngine = hixl_env
    target = HixlEngine(role="target", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", host="127.0.0.1")
    started = threading.Event()
    release = threading.Event()
    native_connect = initiator.engine.connect

    def _slow_connect(peer, timeout_in_millis=1000):
        started.set()
        assert release.wait(5), "test did not release slow connect"
        return native_connect(peer, timeout_in_millis=timeout_in_millis)

    try:
        region = target.register(torch.full((64,), 9, dtype=torch.uint8)).remote_region
        dst = initiator.register(torch.zeros(64, dtype=torch.uint8))
        initiator.add_peer(target.connect_info())
        monkeypatch.setattr(initiator.engine, "connect", _slow_connect)

        async def _run():
            read_task = asyncio.create_task(initiator.read_ranges(dst, region, [(0, 0, 64)]))
            assert await asyncio.to_thread(started.wait, 2)
            # Event loop must stay responsive while connect() is blocked on the worker thread.
            progressed = False

            async def _other_coro():
                nonlocal progressed
                await asyncio.sleep(0)
                progressed = True

            await _other_coro()
            assert progressed
            release.set()
            await read_task

        asyncio.run(_run())
        assert torch.all(dst.tensor == 9)
    finally:
        release.set()
        initiator.close()
        target.close()


@pytest.mark.parametrize("raises", [False, True])
@pytest.mark.parametrize("second_op", ["write", "read"])
def test_hixl_connect_failure_fences_queued_transfer(hixl_env, monkeypatch, raises, second_op):
    """Both buckets using the failed registration must stop before transfer_async."""
    _fake, HixlEngine = hixl_env
    target = HixlEngine(role="target", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", host="127.0.0.1")
    started = threading.Event()
    release = threading.Event()
    original = initiator.engine.connect
    calls = []

    def fail_once(peer, timeout_in_millis):
        calls.append(peer)
        if len(calls) == 1:
            started.set()
            assert release.wait(5)
            if raises:
                raise RuntimeError("connect raised")
            return 103900
        return original(peer, timeout_in_millis=timeout_in_millis)

    try:
        slab = torch.zeros(32, dtype=torch.uint8)
        region = target.register(slab).remote_region
        src = initiator.register(torch.full((32,), 9, dtype=torch.uint8))
        peer = initiator.add_peer(target.connect_info())
        monkeypatch.setattr(initiator.engine, "connect", fail_once)

        async def exercise():
            first = asyncio.create_task(initiator.write_ranges(src, region, [(0, 0, 16)]))
            assert await asyncio.to_thread(started.wait, 2)
            transfer = getattr(initiator, f"{second_op}_ranges")
            second = asyncio.create_task(transfer(src, region, [(16, 16, 16)]))
            await asyncio.sleep(0)  # Queue the second transfer while the native connect is blocked.
            release.set()
            one, two = await asyncio.gather(first, second, return_exceptions=True)
            assert isinstance(one, RuntimeError)
            assert ("connect raised" if raises else "code=103900") in str(one)
            assert isinstance(two, RuntimeError) and "registration" in str(two)
            assert calls == [peer]
            assert torch.all(slab == 0)
            await initiator.write_ranges(src, region, [(0, 0, 32)])
            assert calls == [peer, peer]
            assert torch.all(slab == 9)

        asyncio.run(exercise())
    finally:
        release.set()
        initiator.close()
        target.close()


def test_hixl_async_failure_keeps_newer_same_port_registration(hixl_env):
    fake, HixlEngine = hixl_env
    target1 = HixlEngine(role="target", host="127.0.0.1")
    target2 = None
    initiator = HixlEngine(role="initiator", host="127.0.0.1")
    try:
        r1 = target1.register(torch.full((32,), 1, dtype=torch.uint8)).remote_region
        dst = initiator.register(torch.zeros(32, dtype=torch.uint8))
        initiator.add_peer(target1.connect_info())

        fake.hang_reads = True

        async def _run():
            nonlocal target2
            old_read = asyncio.create_task(initiator.read_ranges(dst, r1, [(0, 0, 32)]))
            while not initiator._active_handles:
                await asyncio.sleep(0.001)
            old_req = next(iter(initiator._active_handles))

            # Restart target on the exact same ip:port and register the replacement peer before
            # the stale in-flight request reports FAILED.
            target1.close()
            target2 = HixlEngine(role="target", host="127.0.0.1", port=target1.port)
            r2 = target2.register(torch.full((32,), 7, dtype=torch.uint8)).remote_region
            assert r2.peer == r1.peer
            fake.hang_reads = False
            initiator.add_peer(target2.connect_info())
            disconnects_before_fail = len(initiator.engine.disconnect_calls)

            initiator.engine._requests[old_req] = [fake.TransferStatus.FAILED]
            with pytest.raises(RuntimeError, match="status=FAILED"):
                await old_read

            # Stale failure must neither evict nor disconnect the replacement registration.
            assert len(initiator.engine.disconnect_calls) == disconnects_before_fail
            await initiator.read_ranges(dst, r2, [(0, 0, 32)])
            assert torch.all(dst.tensor == 7)

        asyncio.run(_run())
    finally:
        fake.hang_reads = False
        initiator.close()
        target1.close()
        if target2 is not None:
            target2.close()


def test_hixl_ipv6_without_hixl_cs(monkeypatch):
    _fake, HixlEngine = _load_hixl_backend(monkeypatch, support_cs=False)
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
        sys.modules.pop("verl.plugin.platform.p2p.backends.hixl", None)
        P2PBackendRegistry._by_name.pop("hixl", None)


def test_hixl_connect_info_uses_validated_json(hixl_env):
    import json

    _fake, HixlEngine = hixl_env
    target = HixlEngine(role="target", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", host="127.0.0.1")
    try:
        raw = target.connect_info()
        decoded = json.loads(raw.decode("utf-8"))
        assert decoded["endpoint"] == target.endpoint
        assert isinstance(decoded["instance_id"], str) and decoded["instance_id"]
        assert initiator.add_peer(raw) == target.endpoint

        with pytest.raises(TypeError, match="must be bytes"):
            initiator.add_peer("not-bytes")  # type: ignore[arg-type]
        for bad in (
            b"\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00K\x01.",  # pickle bytes
            b"not json",
            b'["127.0.0.1:1234", "id"]',
            b'{"endpoint": "", "instance_id": "id"}',
            b'{"endpoint": 123, "instance_id": "id"}',
            b'{"endpoint": "127.0.0.1:1234", "instance_id": 123}',
        ):
            with pytest.raises(ValueError, match="connect_info"):
                initiator.add_peer(bad)
    finally:
        initiator.close()
        target.close()


def test_hixl_quiesce_preserves_active_transfer_outcome(hixl_env):
    fake, HixlEngine = hixl_env
    target = HixlEngine(role="target", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", host="127.0.0.1")
    try:
        region = target.register(torch.full((64,), 5, dtype=torch.uint8)).remote_region
        dst = initiator.register(torch.zeros(64, dtype=torch.uint8))

        async def _run_case(terminal_status):
            initiator.add_peer(target.connect_info())
            fake.hang_reads = True
            task = asyncio.create_task(initiator.read_ranges(dst, region, [(0, 0, 64)]))
            while not initiator._active_handles:
                await asyncio.sleep(0.001)
            req = next(iter(initiator._active_handles))
            initiator.engine._requests[req] = [terminal_status]
            initiator.quiesce(timeout=0.5)
            fake.hang_reads = False
            await task

        with pytest.raises(RuntimeError, match="status=FAILED"):
            asyncio.run(_run_case(fake.TransferStatus.FAILED))
        with pytest.raises(TimeoutError, match="status=TIMEOUT"):
            asyncio.run(_run_case(fake.TransferStatus.TIMEOUT))
        asyncio.run(_run_case(fake.TransferStatus.COMPLETED))
    finally:
        fake.hang_reads = False
        initiator.close()
        target.close()


def test_hixl_close_preserves_registrations_while_waiting(hixl_env, monkeypatch):
    fake, HixlEngine = hixl_env
    target = HixlEngine(role="target", host="127.0.0.1")
    initiator = HixlEngine(role="initiator", host="127.0.0.1", orphan_drain_timeout=0.01)
    try:
        region = target.register(torch.ones(64, dtype=torch.uint8)).remote_region
        buf_mem = initiator.register(torch.zeros(64, dtype=torch.uint8))
        initiator.add_peer(target.connect_info())

        fake.hang_reads = True

        async def _start_and_cancel():
            task = asyncio.create_task(initiator.read_ranges(buf_mem, region, [(0, 0, 64)]))
            while not initiator._active_handles:
                await asyncio.sleep(0.001)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_start_and_cancel())
        assert len(initiator._orphan_handles) == 1
        req = next(iter(initiator._orphan_handles))

        # Keep the handle WAITING even after disconnect() to simulate in-flight DMA.
        monkeypatch.setattr(initiator.engine, "disconnect", lambda peer, timeout_in_millis=1000: fake.SUCCESS)
        finalize_spy = Mock(wraps=initiator.engine.finalize)
        monkeypatch.setattr(initiator.engine, "finalize", finalize_spy)

        with pytest.raises(RuntimeError, match="still running"):
            initiator.close()
        assert not initiator._closed
        assert buf_mem in initiator.mems and not buf_mem._unregistered
        assert buf_mem.handle in initiator.engine.mems
        assert finalize_spy.call_count == 0

        # Once the transfer leaves WAITING, retrying close() deregisters and finalizes cleanly.
        initiator.engine._requests[req] = [fake.TransferStatus.FAILED]
        initiator.close()
        assert initiator._closed
        assert not initiator.mems and buf_mem._unregistered
        assert buf_mem.handle not in initiator.engine.mems
        assert finalize_spy.call_count == 1
    finally:
        fake.hang_reads = False
        if not initiator._closed:
            initiator._orphan_handles.clear()
            initiator._active_handles.clear()
            initiator.close()
        target.close()


def _fake_acl_lib(
    *,
    phy_by_user: dict[int, int] | None = None,
    logic_by_user: dict[int, int] | None = None,
    phy_by_logic: dict[int, int] | None = None,
):
    def _bind(mapping: dict[int, int]):
        def _fn(dev_id, out_ptr):
            val = mapping.get(int(dev_id.value))
            if val is None:
                return 1
            ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_int32)).contents.value = val
            return 0

        return _fn

    ns = SimpleNamespace(
        aclrtGetLogicDevIdByUserDevId=_bind(logic_by_user or {}),
        aclrtGetPhyDevIdByLogicDevId=_bind(phy_by_logic or {}),
    )
    if phy_by_user is not None:
        ns.aclrtGetPhyDevIdByUserDevId = _bind(phy_by_user)
    return ns


_HIXL_ENV_KEYS = (
    "VERL_P2P_HIXL_OPTIONS",
    "ASCEND_LOCAL_COMM_RES",
    "ASCEND_GLOBAL_RESOURCE_CONFIG",
    "VERL_P2P_HIXL_ROCE_IP",
    "VERL_P2P_HIXL_NIC_TOPO_PATH",
    "VERL_P2P_HIXL_NET_INSTANCE_ID",
)


def test_rdma_device_ipv4_and_npu_roce_affinity(tmp_path, monkeypatch):
    """Sysfs IPv4-mapped GID parsing, rate preference, PCIe proximity, and nic_topo.json lookup."""
    import json

    zero = "0000:0000:0000:0000:0000:0000:0000:0000"
    fe80 = "fe80:0000:0000:0000:0a00:27ff:fe4e:66a1"
    # 28.42.1.1..4 and 9.53.39.1 as IPv4-mapped IPv6 GIDs.
    ib_root = _fake_sysfs(
        tmp_path / "ib",
        {
            "mlx5_0": [zero, fe80, "0000:0000:0000:0000:0000:ffff:0935:2701"],
            "xscale_1": [zero, fe80, "0000:0000:0000:0000:0000:ffff:1c2a:0101"],
            "xscale_2": [zero, fe80, "0000:0000:0000:0000:0000:ffff:1c2a:0102"],
            "xscale_3": [zero, fe80, "0000:0000:0000:0000:0000:ffff:1c2a:0103"],
            "xscale_4": [zero, fe80, "0000:0000:0000:0000:0000:ffff:1c2a:0104"],
            "unconfigured_0": [zero, fe80],
        },
    )
    (Path(ib_root) / "mlx5_0" / "ports" / "1" / "rate").write_text("200 Gb/sec (2X HDR)\n")
    for i in range(1, 5):
        (Path(ib_root) / f"xscale_{i}" / "ports" / "1" / "rate").write_text("400 Gb/sec (4X NDR)\n")

    assert rdma_device_ipv4("mlx5_0:1", root=ib_root) == "9.53.39.1"
    assert rdma_device_ipv4("xscale_2", root=ib_root) == "28.42.1.2"
    assert rdma_device_ipv4("unconfigured_0:1", root=ib_root) is None

    # Build a 4-switch PCIe topology mirroring 950PR Atlas 350 (NPU 0-3 -> xscale_1, ..., 12-15 -> xscale_4).
    pci_root = tmp_path / "pci"
    pci_root.mkdir()
    sys_dev = tmp_path / "devices"
    mgmt_dir = sys_dev / "pci0000:00" / "0000:00:01.0" / "0000:01:00.0"
    mgmt_dir.mkdir(parents=True)
    (mgmt_dir / "numa_node").write_text("0\n")
    (Path(ib_root) / "mlx5_0" / "device").symlink_to(mgmt_dir)

    npu_bdfs = []
    for sw_idx in range(4):
        numa = sw_idx // 2
        bus_base = 0x20 + sw_idx * 0x20
        sw_dir = sys_dev / f"pci0000:{bus_base:02x}" / f"0000:{bus_base:02x}:00.0"
        nic_dir = sw_dir / f"0000:{bus_base + 1:02x}:00.0"
        nic_dir.mkdir(parents=True)
        (nic_dir / "numa_node").write_text(f"{numa}\n")
        (Path(ib_root) / f"xscale_{sw_idx + 1}" / "device").symlink_to(nic_dir)
        for slot in range(4):
            bdf = f"0000:{bus_base + 2 + slot:02x}:00.0"
            ndir = sw_dir / bdf
            ndir.mkdir(parents=True)
            (ndir / "numa_node").write_text(f"{numa}\n")
            (pci_root / bdf).symlink_to(ndir)
            npu_bdfs.append(bdf)

    from verl.plugin.platform.p2p import utils as p2p_utils

    # Stub CANN ACL before synthetic selections so tests do not depend on any host runtime mapping.
    monkeypatch.setattr(p2p_utils, "_load_libascendcl", lambda: None)

    for env_key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES", "LOCAL_RANK"):
        monkeypatch.delenv(env_key, raising=False)

    # PCIe topology maps every NPU in group g to xscale_{g+1} (400GbE), ignoring mlx5_0 (200GbE).
    for npu_idx, bdf in enumerate(npu_bdfs):
        expected_ip = f"28.42.1.{npu_idx // 4 + 1}"
        assert (
            resolve_npu_roce_ip(device_id=npu_idx, root=ib_root, pci_root=str(pci_root), npu_pci_bdf=bdf) == expected_ip
        )

    # Without PCIe BDF, highest-rate 400GbE NICs are preferred over 200GbE mlx5_0.
    ips_no_bdf = [
        resolve_npu_roce_ip(device_id=i, root=ib_root, pci_root=str(tmp_path / "no_pci"), npu_pci_bdf="")
        for i in range(4)
    ]
    assert ips_no_bdf == ["28.42.1.1", "28.42.1.2", "28.42.1.3", "28.42.1.4"]

    # Explicit nic_topo.json follows HIXL's contract (keyed by user_device_id).
    topo_file = tmp_path / "nic_topo.json"
    topo_file.write_text(
        json.dumps({"npu:0": [["xscale_4"], []], "npu:3": [["xscale_1"], []], "npu:7": [["xscale_2"], []]})
    )
    assert resolve_npu_roce_ip(device_id=0, root=ib_root, nic_topo_path=str(topo_file), npu_pci_bdf="") == "28.42.1.4"

    # NPU physical/logic resolution uses CANN ACL APIs (not ASCEND_RT_VISIBLE_DEVICES).
    fake_npu = SimpleNamespace(is_available=lambda: True, current_device=lambda: 0)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "NoDevFiles")
    monkeypatch.setenv("LOCAL_RANK", "2")

    # CANN >= 9.2: aclrtGetPhyDevIdByUserDevId resolves user_id=0 -> phy_id=7 directly.
    # Rate-only fallback indexes by ACL phy_id=7 (7 % 4 == 3 -> xscale_4).
    monkeypatch.setattr(
        p2p_utils,
        "_load_libascendcl",
        lambda: _fake_acl_lib(phy_by_user={0: 7}, logic_by_user={0: 3}, phy_by_logic={3: 7}),
    )
    assert resolve_npu_roce_ip(root=ib_root, pci_root=str(tmp_path / "no_pci"), npu_pci_bdf="") == "28.42.1.4"
    # Even when ACL maps user_id=0 -> phy_id=7, nic_topo.json still honors HIXL's npu:<user_id> key.
    assert resolve_npu_roce_ip(root=ib_root, nic_topo_path=str(topo_file), npu_pci_bdf="") == "28.42.1.4"

    # CANN < 9.2 (no aclrtGetPhyDevIdByUserDevId): falls back to LogicDevId + PhyDevIdByLogicDevId.
    monkeypatch.setattr(
        p2p_utils, "_load_libascendcl", lambda: _fake_acl_lib(logic_by_user={0: 3}, phy_by_logic={3: 7})
    )
    assert resolve_npu_roce_ip(root=ib_root, pci_root=str(tmp_path / "no_pci"), npu_pci_bdf="") == "28.42.1.4"

    # When both direct physical lookup and user->logic lookup fail, do NOT pass user_id=0 as logic_id=0.
    monkeypatch.setattr(p2p_utils, "_load_libascendcl", lambda: _fake_acl_lib(phy_by_logic={0: 7}))
    assert p2p_utils._acl_resolve_npu_ids(0) == (None, None)
    assert resolve_npu_roce_ip(root=ib_root, pci_root=str(tmp_path / "no_pci"), npu_pci_bdf="") == "28.42.1.1"

    # Without libascendcl.so, ASCEND_RT_VISIBLE_DEVICES is NOT consulted.
    monkeypatch.setattr(p2p_utils, "_load_libascendcl", lambda: None)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "7")
    assert (
        resolve_npu_roce_ip(device_id=0, root=ib_root, pci_root=str(tmp_path / "no_pci"), npu_pci_bdf="") == "28.42.1.1"
    )


def test_npu_unresolved_physical_id_never_queries_another_chips_bdf(tmp_path, monkeypatch):
    import json

    from verl.plugin.platform.p2p import utils as p2p_utils

    # Physical row 0 exists, so falling back to user_id=0 when ACL fails would query the wrong chip's BDF.
    monkeypatch.setattr(p2p_utils, "_npu_smi_chip_table", lambda: ("phy", {0: (0, 0, False)}))
    board_query = Mock(side_effect=AssertionError("must not query an unverified physical ID"))
    monkeypatch.setattr(p2p_utils.subprocess, "run", board_query)
    root = _fake_sysfs(
        tmp_path / "ib",
        {f"nic{i}": [f"0000:0000:0000:0000:0000:ffff:1c2a:010{i + 1}"] for i in range(2)},
    )
    topo = tmp_path / "nic_topo.json"
    topo.write_text(json.dumps({"npu:0": [["nic1"], []]}))
    p2p_utils._npu_pci_bdf_for_id.cache_clear()
    try:
        for logic_id in (None, 3):
            monkeypatch.setattr(p2p_utils, "_acl_resolve_npu_ids", lambda _, lid=logic_id: (None, lid))
            assert p2p_utils._resolve_npu_device_ids(0) == (None, 0, logic_id)
            assert resolve_npu_roce_ip(device_id=0, root=root) == "28.42.1.1"
        assert resolve_npu_roce_ip(device_id=0, root=root, nic_topo_path=str(topo)) == "28.42.1.2"
        board_query.assert_not_called()
    finally:
        p2p_utils._npu_pci_bdf_for_id.cache_clear()


def test_hixl_env_options_and_precedence(hixl_env, monkeypatch, tmp_path):
    import json

    _fake, HixlEngine = hixl_env
    for key in _HIXL_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)

    # Invalid JSON in VERL_P2P_HIXL_OPTIONS fails loudly.
    monkeypatch.setenv("VERL_P2P_HIXL_OPTIONS", "{not-json")
    with pytest.raises(ValueError, match="VERL_P2P_HIXL_OPTIONS"):
        HixlEngine(role="initiator", host="127.0.0.1")

    # Precedence: explicit hixl_options > VERL_P2P_HIXL_OPTIONS > ASCEND_*.
    monkeypatch.setenv("ASCEND_LOCAL_COMM_RES", '{"version":"1.3","net_instance_id":"from_ascend"}')
    monkeypatch.setenv("ASCEND_GLOBAL_RESOURCE_CONFIG", '{"comm_resource_config":{"protocol_desc":["roce:host"]}}')
    monkeypatch.setenv(
        "VERL_P2P_HIXL_OPTIONS",
        '{"RdmaTrafficClass":"106","LocalCommRes":{"version":"1.3","net_instance_id":"from_verl_env"}}',
    )
    topo_path = str(tmp_path / "nic_topo.json")
    monkeypatch.setenv("VERL_P2P_HIXL_NIC_TOPO_PATH", topo_path)

    eng = HixlEngine(
        role="initiator",
        host="127.0.0.1",
        hixl_options={"RdmaTrafficClass": "200"},
    )
    try:
        assert eng.engine.options["RdmaTrafficClass"] == "200"
        assert json.loads(eng.engine.options["LocalCommRes"])["net_instance_id"] == "from_verl_env"
        grc = json.loads(eng.engine.options["GlobalResourceConfig"])
        assert grc["comm_resource_config.nic_topo_path"] == topo_path
    finally:
        eng.close()

    # VERL_P2P_HIXL_ROCE_IP constructs Host RoCE LocalCommRes directly.
    monkeypatch.delenv("VERL_P2P_HIXL_OPTIONS")
    monkeypatch.delenv("ASCEND_LOCAL_COMM_RES")
    monkeypatch.delenv("ASCEND_GLOBAL_RESOURCE_CONFIG")
    monkeypatch.delenv("VERL_P2P_HIXL_NIC_TOPO_PATH")
    monkeypatch.setenv("VERL_P2P_HIXL_ROCE_IP", "28.42.1.9")
    monkeypatch.setenv("VERL_P2P_HIXL_NET_INSTANCE_ID", "pod_a")
    eng_roce = HixlEngine(role="initiator", host="9.53.39.1")
    try:
        lcr = json.loads(eng_roce.engine.options["LocalCommRes"])
        assert lcr == {
            "version": "1.3",
            "net_instance_id": "pod_a",
            "endpoint_list": [{"protocol": "roce", "comm_id": "28.42.1.9", "placement": "host"}],
        }
        assert eng_roce._host_roce_only is True
    finally:
        eng_roce.close()


def test_hixl_auto_fallback_to_host_roce_on_param_invalid(hixl_env, monkeypatch):
    import json

    fake, HixlEngine = hixl_env
    hixl_mod = sys.modules["verl.plugin.platform.p2p.backends.hixl"]
    for key in _HIXL_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)

    # Simulate Ascend 950PR mainboard_id=0x6c: bare {"version":"1.3"} fails with PARAM_INVALID (103900),
    # while explicit Host RoCE endpoint_list succeeds.
    orig_init = fake.Hixl.initialize
    seen_opts: list[dict[str, str]] = []
    seen_endpoints: list[str] = []

    def _reject_bare_v13(self, local_engine: str, options: dict[str, str] | None = None) -> int:
        opts = dict(options or {})
        seen_opts.append(opts)
        seen_endpoints.append(local_engine)
        lcr = json.loads(opts.get("LocalCommRes", "{}"))
        if lcr == {"version": "1.3"}:
            return fake.PARAM_INVALID
        return orig_init(self, local_engine, options)

    picked_ports = iter([41001, 41002])
    monkeypatch.setattr(fake.Hixl, "initialize", _reject_bare_v13)
    monkeypatch.setattr(hixl_mod, "_pick_free_port", lambda host: next(picked_ports))
    monkeypatch.setattr(hixl_mod, "_select_npu_roce_nic_and_ip", lambda: ("xscale_2:1", "28.42.1.2"))

    eng = HixlEngine(role="target", device="npu", host="9.53.39.1")
    try:
        assert len(seen_opts) == 2
        assert seen_endpoints == ["9.53.39.1:41001", "9.53.39.1:41002"]
        assert eng.port == 41002
        assert eng.endpoint == "9.53.39.1:41002"
        assert seen_opts[0]["LocalCommRes"] == '{"version":"1.3"}'
        lcr = json.loads(seen_opts[1]["LocalCommRes"])
        assert lcr == {
            "version": "1.3",
            "net_instance_id": "cluster_0",
            "endpoint_list": [{"protocol": "roce", "comm_id": "28.42.1.2", "placement": "host"}],
        }
        assert eng._host_roce_only is True

        # Device HBM registration failure under Host RoCE includes a clear actionable hint.
        fake_npu_tensor = SimpleNamespace(
            is_contiguous=lambda: True,
            data_ptr=lambda: 0x1000,
            numel=lambda: 16,
            element_size=lambda: 1,
            device=SimpleNamespace(type="npu", index=0),
        )
        monkeypatch.setattr(eng.engine, "register_mem", Mock(return_value=(fake.FAILED, 0)))
        with pytest.raises(RuntimeError, match="Host RoCE mode.*alloc_pinned_host"):
            eng.register(fake_npu_tensor)  # type: ignore[arg-type]
    finally:
        eng.close()

    # Explicit user LocalCommRes must NOT silently fall back when initialize fails.
    seen_opts.clear()
    with pytest.raises(RuntimeError, match="HIXL initialize"):
        HixlEngine(role="initiator", host="9.53.39.1", hixl_options={"LocalCommRes": {"version": "1.3"}})
    assert len(seen_opts) == 1


def test_npu_smi_chip_map_parses_950pr_and_a3_headers(monkeypatch):
    """Header-driven parsing handles both 950PR (with Slot ID) and A3 dual-chip (with Mcu/NA) outputs."""
    from verl.plugin.platform.p2p import utils as p2p_utils

    out_950 = (
        "\tNPU ID                         Slot ID                        Chip ID                        "
        "Chip Phy-ID                    Chip Name\n"
        "\t0                              3                              0                              "
        "0                              Ascend950PR\n"
        "\t15                             37                             0                              "
        "15                             Ascend950PR\n"
    )
    p2p_utils._npu_smi_chip_map.cache_clear()
    monkeypatch.setattr(p2p_utils.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=out_950))
    assert p2p_utils._npu_smi_chip_map() == {0: (0, 0, False), 15: (15, 0, False)}

    out_a3 = (
        "NPU ID                         Chip ID                        Chip Logic ID                  Chip Name\n"
        "0                              0                              0                              Ascend 910_93\n"
        "0                              1                              1                              Ascend 910_93\n"
        "0                              2                              NA                             Mcu\n"
    )
    p2p_utils._npu_smi_chip_map.cache_clear()
    p2p_utils._npu_pci_bdf_for_id.cache_clear()
    monkeypatch.setattr(p2p_utils.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=out_a3))
    assert p2p_utils._npu_smi_chip_map() == {0: (0, 0, True), 1: (0, 1, True)}

    # Container-remapped A3: Chip Logic ID=1 maps to (card=0, chip=1) regardless of phy_id (5 or None).
    seen_cmds: list[list[str]] = []

    def _fake_run(cmd, *args, **kwargs):
        seen_cmds.append(list(cmd))
        if cmd[:3] == ["npu-smi", "info", "-m"]:
            return SimpleNamespace(returncode=0, stdout=out_a3)
        return SimpleNamespace(returncode=0, stdout="PCIe Bus Info : 0000:c1:00.0\n")

    monkeypatch.setattr(p2p_utils.subprocess, "run", _fake_run)
    for phy_id in (5, None):
        assert p2p_utils._npu_pci_bdf_for_id(phy_id, 1) == "0000:c1:00.0"
        assert seen_cmds[-1] == ["npu-smi", "info", "-t", "board", "-i", "0", "-c", "1"]

    # Do not cross-lookup phys_npu_id in a Chip Logic ID table when logic_npu_id is unavailable.
    seen_cmds.clear()
    assert p2p_utils._npu_pci_bdf_for_id(1, None) is None
    assert seen_cmds == []
    p2p_utils._npu_smi_chip_map.cache_clear()
    p2p_utils._npu_pci_bdf_for_id.cache_clear()


def test_hixl_isolated_visible_devices_keeps_acl_logical_and_selects_physical_nic(hixl_env, monkeypatch, tmp_path):
    """With ACL user_id=0 -> phy_id=4, HixlEngine keeps logical 0 for ACL context while selecting NPU 4's NIC."""
    import json

    from verl.plugin.platform.p2p import utils as p2p_utils

    fake, HixlEngine = hixl_env
    for key in (*_HIXL_ENV_KEYS, "ASCEND_RT_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "NoDevFiles")
    monkeypatch.setenv("LOCAL_RANK", "0")

    ib_root = _fake_sysfs(
        tmp_path / "ib",
        {f"xscale_{i}": [f"0000:0000:0000:0000:0000:ffff:1c2a:010{i + 1}"] for i in range(5)},
    )
    monkeypatch.setattr(p2p_utils, "_load_libascendcl", lambda: _fake_acl_lib(phy_by_user={0: 4}))

    created_devices: list[str] = []
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(is_available=lambda: True, current_device=lambda: 0, set_device=lambda _: None),
        raising=False,
    )
    orig_zeros = torch.zeros
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda *a, **kw: (created_devices.append(str(kw.get("device"))), orig_zeros(*a))[1]
        if str(kw.get("device", "")).startswith("npu:")
        else orig_zeros(*a, **kw),
    )
    hixl_mod = sys.modules["verl.plugin.platform.p2p.backends.hixl"]
    real_select = p2p_utils._select_npu_roce_nic_and_ip
    monkeypatch.setattr(
        hixl_mod,
        "_select_npu_roce_nic_and_ip",
        lambda *a, **kw: real_select(
            *a, root=ib_root, dev_root=str(tmp_path / "no_dev"), pci_root=str(tmp_path / "no_pci"), npu_pci_bdf="", **kw
        ),
    )
    orig_init = fake.Hixl.initialize
    monkeypatch.setattr(
        fake.Hixl,
        "initialize",
        lambda self, eid, opts: fake.PARAM_INVALID
        if "endpoint_list" not in opts.get("LocalCommRes", "")
        else orig_init(self, eid, opts),
    )

    eng = HixlEngine(role="initiator", device="npu", host="9.53.39.1")
    try:
        assert eng._acl_device == 0
        assert created_devices == ["npu:0"]
        assert json.loads(eng.engine.options["LocalCommRes"])["endpoint_list"] == [
            {"protocol": "roce", "comm_id": "28.42.1.5", "placement": "host"}
        ]
    finally:
        eng.close()


def test_hixl_auto_port_retries_on_503900_port_conflict(hixl_env, monkeypatch):
    """Auto-selected HIXL ports retry 503900 conflicts and fall back to Host RoCE on 103900/503900."""
    fake, HixlEngine = hixl_env
    hixl_mod = sys.modules["verl.plugin.platform.p2p.backends.hixl"]
    monkeypatch.setattr(hixl_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(hixl_mod, "_select_npu_roce_nic_and_ip", lambda: ("xscale_0", "28.42.1.5"))
    orig_init = fake.Hixl.initialize

    def _init_with(ports, fail_pred, **kw):
        seen: list[str] = []
        it = iter(ports)
        monkeypatch.setattr(hixl_mod, "_pick_free_port", lambda _h: next(it))

        def _hook(self, eid, opts):
            seen.append(eid)
            err = fail_pred(seen, opts)
            return err if err is not None else orig_init(self, eid, opts)

        monkeypatch.setattr(fake.Hixl, "initialize", _hook)
        return seen, HixlEngine(role="target", device="cpu", host="127.0.0.1", **kw)

    # 1. Primary auto_port retries 503900 with fresh ephemeral ports.
    seen, eng = _init_with([41001, 41002, 41003], lambda s, _: 503900 if len(s) < 3 else None, port=0)
    try:
        assert seen == ["127.0.0.1:41001", "127.0.0.1:41002", "127.0.0.1:41003"] and eng.port == 41003
    finally:
        eng.close()

    # 2. Explicit port remains single-shot on 503900.
    seen_exp: list[str] = []
    monkeypatch.setattr(fake.Hixl, "initialize", lambda self, eid, opts: (seen_exp.append(eid), 503900)[1])
    with pytest.raises(RuntimeError, match="code=503900"):
        HixlEngine(role="target", device="cpu", host="127.0.0.1", port=42000, comm_mode="comm")
    assert seen_exp == ["127.0.0.1:42000"]

    # 3. Host-RoCE fallback (103900 -> 503900 -> SUCCESS) also retries auto_port.
    seen, eng = _init_with(
        [43001, 43002, 43003],
        lambda s, o: fake.PARAM_INVALID
        if "endpoint_list" not in o.get("LocalCommRes", "")
        else (503900 if len(s) == 2 else None),
        port=0,
    )
    try:
        assert seen == ["127.0.0.1:43001", "127.0.0.1:43002", "127.0.0.1:43003"]
        assert eng._host_roce_only is True and eng.port == 43003
    finally:
        eng.close()

    # 4. CANN 9.2.1 Ascend 950DT returns 503900 on auto LocalCommRes -> exhaust retries then Host-RoCE fallback.
    seen, eng = _init_with(
        range(44001, 44007),
        lambda _s, o: 503900 if "endpoint_list" not in o.get("LocalCommRes", "") else None,
        port=0,
    )
    try:
        assert seen == [f"127.0.0.1:{p}" for p in range(44001, 44007)]
        assert eng._host_roce_only is True and eng.port == 44006
    finally:
        eng.close()
