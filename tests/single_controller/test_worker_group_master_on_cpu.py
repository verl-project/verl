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

import errno
import random
import socket
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from verl.single_controller.ray import base
from verl.single_controller.ray.base import RayResourcePool, RayWorkerGroup


@pytest.fixture
def sysctl(tmp_path, monkeypatch):
    """Use the same Linux port settings on every CI runner."""
    monkeypatch.setattr(base, "_IPV4_SYSCTL", tmp_path)
    (tmp_path / "ip_local_port_range").write_text("32768\t60999\n")
    (tmp_path / "ip_unprivileged_port_start").write_text("1024\n")
    (tmp_path / "ip_local_reserved_ports").write_text("\n")
    return tmp_path


def test_default_master_ports_avoid_ephemeral_range(sysctl):
    """Sample distinct candidates before falling back to kernel allocation."""
    state = random.getstate()
    *ports, fallback = base._master_port_candidates(None)
    assert random.getstate() == state
    assert fallback == 0
    assert len(set(ports)) == len(ports) == 64
    assert all(1024 <= port < 32768 or 60999 < port <= 65535 for port in ports)


def test_default_master_ports_respect_local_boundaries(sysctl):
    """Cover both ends of the inclusive ephemeral range and reserved ports on either side."""
    (sysctl / "ip_local_port_range").write_text("1027 65531")
    (sysctl / "ip_unprivileged_port_start").write_text("1025")
    (sysctl / "ip_local_reserved_ports").write_text("1026,65532-65533\n")
    *ports, fallback = base._master_port_candidates(None)
    assert sorted(ports) == [1025, 65534, 65535]
    assert fallback == 0


@pytest.mark.parametrize("settings", [None, "bad input", "61000 32000", "1024 65535"])
def test_default_master_port_falls_back_to_os(sysctl, settings):
    """Retain bind(0) when there is no usable local range information or candidate."""
    path = sysctl / "ip_local_port_range"
    if settings is None:
        path.unlink()
    else:
        path.write_text(settings)
    assert list(base._master_port_candidates(None)) == [0]
    assert base._find_master_port("127.0.0.1", None) > 0


def test_configured_master_port_range_wraps_once(monkeypatch):
    """A custom range overrides the host policy and retains its exclusive upper bound."""
    monkeypatch.setattr(base, "SystemRandom", lambda: SimpleNamespace(randrange=lambda start, stop: stop - 1))
    assert list(base._master_port_candidates([40000, 40003])) == [40002, 40000, 40001]


@pytest.mark.parametrize("ports", [[0, 100], [5000, 5000], [65535, 65537]])
def test_invalid_master_port_range(ports):
    """An invalid explicit range must never trigger automatic allocation."""
    with pytest.raises(ValueError, match="Invalid master port range"):
        base._find_master_port("127.0.0.1", ports)


@pytest.mark.parametrize("addr", ["127.0.0.1", "::1"])
def test_occupied_master_port(monkeypatch, addr):
    """Exhaust a one-port interval and verify that only automatic selection falls back."""
    if addr == "::1" and not socket.has_ipv6:
        pytest.skip("IPv6 unavailable")
    family = socket.AF_INET6 if addr == "::1" else socket.AF_INET
    with ExitStack() as stack:
        try:
            listener = stack.enter_context(socket.socket(family))
            listener.bind(("", 0))
        except OSError as exc:
            if addr == "::1" and exc.errno in (errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT, errno.EADDRNOTAVAIL):
                pytest.skip(f"IPv6 unavailable: {exc}")
            raise
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(RuntimeError, match="Could not find a free port"):
            base._find_master_port(addr, [port, port + 1])
        monkeypatch.setattr(base, "_master_port_candidates", lambda _: iter([port, 0]))
        assert base._find_master_port(addr, None) not in (port, 0)


@pytest.mark.parametrize(
    "start, nodes, ephemeral",
    [
        (0, ["a", "b", "b", "b"], True),  # PACK split one placement group.
        (1, ["b", "a", "a", "b"], False),  # Only the sub-pool's two bundles matter.
        (1, ["a", "a", "b", "b"], True),  # The sub-pool crosses nodes.
    ],
)
def test_worker_group_uses_its_own_bundle_placement(monkeypatch, sysctl, start, nodes, ephemeral):
    """Only cross-node groups need the legacy bind(0) default on Linux."""
    monkeypatch.delenv(base.MASTER_PORT_RANGE_ENV, raising=False)
    pgs = [MagicMock(bundle_count=2, nodes=dict(enumerate(nodes[i : i + 2]))) for i in (0, 2)]
    pool = base.SubRayResourcePool(pgs, start, 2, process_on_nodes=[2, 2])
    monkeypatch.setattr(base.ray, "get", lambda result: result)
    monkeypatch.setattr(base.ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "a"))
    monkeypatch.setattr(base.ray.util, "get_node_ip_address", lambda: "127.0.0.1")
    monkeypatch.setattr(base, "placement_group_table", lambda pg: {"bundles_to_node_id": pg.nodes})
    monkeypatch.setattr(RayWorkerGroup, "_create_worker", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        base.get_master_addr_port,
        "options",
        lambda **kwargs: SimpleNamespace(remote=base.get_master_addr_port._function),
    )
    listener = MagicMock()
    listener.__enter__.return_value = listener
    listener.getsockname.return_value = ("", 40000)
    monkeypatch.setattr(base.socket, "socket", lambda *args: listener)
    RayWorkerGroup(resource_pool=pool)
    port = listener.bind.call_args.args[0][1]
    if ephemeral:
        assert port == 0
    else:
        assert 1024 <= port < 32768 or 60999 < port <= 65535


def test_worker_group_passes_the_job_range_to_rank_zero(monkeypatch):
    """An explicit group range overrides the job setting before the first probe."""
    pool = RayResourcePool(process_on_nodes=[1, 1])
    pool.pgs = [SimpleNamespace(bundle_count=1), SimpleNamespace(bundle_count=1)]
    monkeypatch.setattr(base, "sort_placement_group_by_node_ip", lambda pgs: pgs)
    monkeypatch.setattr(RayWorkerGroup, "_create_worker", lambda *args, **kwargs: None)
    monkeypatch.setattr(base.ray, "get", lambda ref: ("master", "40000"))
    lookup = MagicMock()
    monkeypatch.setattr(base, "get_master_addr_port", lookup)
    monkeypatch.setenv(base.MASTER_PORT_RANGE_ENV, "40000:40003")
    RayWorkerGroup(resource_pool=pool)
    lookup.options.return_value.remote.assert_called_once_with(master_port_range=[40000, 40003], bundles={})
    monkeypatch.setenv(base.MASTER_PORT_RANGE_ENV, "invalid")
    RayWorkerGroup(resource_pool=pool, master_port_range=[50000, 50010])
    assert lookup.options.return_value.remote.call_args.kwargs["master_port_range"] == [50000, 50010]
    with pytest.raises(ValueError, match="VERL_MASTER_PORT_RANGE"):
        RayWorkerGroup(resource_pool=pool)


def test_worker_group_keeps_the_master_address_and_port_it_is_given(monkeypatch):
    """``WorkerGroup.__init__`` resets both values, so a pair supplied by the
    caller is set again after it and the group's blocking lookup is skipped."""
    lookup = MagicMock()
    monkeypatch.setattr(base, "request_master_addr_port", lookup)
    monkeypatch.setenv(base.MASTER_PORT_RANGE_ENV, "invalid")
    monkeypatch.setattr(
        RayWorkerGroup, "_init_with_resource_pool", lambda self, **kwargs: self._get_master_addr_port(None, [])
    )

    group = RayWorkerGroup(
        resource_pool=RayResourcePool(process_on_nodes=[1]), master_addr="10.0.0.1", master_port=29500
    )

    assert (group._master_addr, group._master_port) == ("10.0.0.1", 29500)
    lookup.assert_not_called()
