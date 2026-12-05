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
"""CPU unit tests for ``NixlEngine`` and its container-NIC filtering.

Covers cancel-safe orphan handle quiescing against a fake ``nixl._api`` and the sysfs/uverbs
RoCE NIC filtering that keeps ``nixl_agent()`` from failing in ``uct_iface_open`` on containers
without requiring physical GPUs or RDMA hardware.
"""

import asyncio
import sys
import types

import pytest
import torch

from verl.plugin.platform.p2p import P2PBackendRegistry, RemoteRegion
from verl.plugin.platform.p2p.nic import local_rdma_devices, select_rdma_device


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
    P2PBackendRegistry._by_name.pop("nixl", None)
    P2PBackendRegistry._import_errors.pop("nixl", None)

    try:
        from verl.plugin.platform.p2p.nixl_backend import NixlEngine

        eng = NixlEngine(role="initiator")
        try:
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
        finally:
            eng.close()
    finally:
        P2PBackendRegistry._by_name.pop("nixl", None)
        P2PBackendRegistry._import_errors.pop("nixl", None)
        sys.modules.pop("verl.plugin.platform.p2p.nixl_backend", None)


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
