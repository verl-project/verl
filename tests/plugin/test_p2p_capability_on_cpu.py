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

What a backend must get right is exercised here against ``loopback`` along with
``P2PBackendRegistry`` and platform hooks; backend-specific CPU unit tests live in
``test_nixl_backend_on_cpu.py`` and ``test_hixl_backend_on_cpu.py``, while
``test_p2p_contract_on_gpu.py`` runs the contract on hardware.
"""

import asyncio
import threading

import pytest
import torch

from verl.plugin.platform.p2p import P2PBackendRegistry, P2PEngine, RemoteRegion
from verl.plugin.platform.p2p.loopback import LoopbackEngine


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
