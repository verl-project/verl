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
"""Hardware contract tests for ``P2PEngine`` on the platform's real P2P backend (e.g. NIXL, HIXL).

Complements the CPU unit tests in ``test_p2p_capability_on_cpu.py`` by exercising real fabric
transfers: one-sided READ (``sharded_pull``) and WRITE (``sharded_p2p``) across host and
accelerator device memory, initiator/target recreation and reconnection, and cross-process
two-device transfers. Skips when no accelerator device or P2P backend is available.
"""

import asyncio
import multiprocessing as mp
import os
import traceback

import pytest
import torch

from verl.plugin.platform import get_platform
from verl.plugin.platform.p2p import P2PBackendRegistry

BOX = 1 << 20
BOXES = 32
_USER_UCX_ENV = {k: os.environ.get(k) for k in ("UCX_NET_DEVICES", "UCX_TLS")}


def _require_platform_and_target():
    platform = get_platform()
    if not platform.is_available():
        pytest.skip(f"no {platform.device_name} device")
    target = platform.new_p2p_engine(role="target")
    if target is None:
        pytest.skip(f"{platform.device_name} has no P2P backend")
    return platform, target


@pytest.fixture
def engines():
    platform, target = _require_platform_and_target()
    initiator = platform.new_p2p_engine(role="initiator")
    try:
        yield platform, target, initiator
    finally:
        initiator.close()
        target.close()


def _slab(platform, nbytes, kind="host"):
    if kind == "host":
        slab = platform.alloc_pinned_host(nbytes)
        slab.copy_(torch.randint(0, 255, (nbytes,), dtype=torch.uint8))
        return slab
    src = torch.randint(0, 255, (nbytes,), dtype=torch.uint8)
    buf = torch.empty(nbytes, dtype=torch.uint8, device=platform.device_name)
    buf.copy_(src)
    platform.synchronize()
    return buf


@pytest.mark.parametrize("destination", ["host", "device"])
def test_batched_read_of_many_boxes(engines, destination):
    platform, target, initiator = engines
    slab = _slab(platform, BOXES * BOX, "host")
    mem = target.register(slab)
    region = mem.remote_region
    initiator.add_peer(target.connect_info())

    if destination == "host":
        dst = platform.alloc_pinned_host(BOXES * BOX)
    else:
        dst = torch.zeros(BOXES * BOX, dtype=torch.uint8, device=platform.device_name)
    dst_mem = initiator.register(dst)
    # every other box, in reverse order: the plan a reader issues is neither sorted nor dense
    ranges = [(i * BOX, (BOXES - 1 - i) * BOX, BOX) for i in range(0, BOXES, 2)]
    asyncio.run(initiator.read_ranges(dst_mem, region, ranges))

    got = dst.cpu()
    for local, remote, nbytes in ranges:
        assert torch.equal(got[local : local + nbytes], slab[remote : remote + nbytes])


@pytest.mark.parametrize("source", ["host", "device"])
@pytest.mark.parametrize("destination", ["host", "device"])
def test_batched_write_of_many_boxes(engines, source, destination):
    platform, target, initiator = engines
    if destination == "host":
        dst = platform.alloc_pinned_host(BOXES * BOX)
        dst.zero_()
    else:
        dst = torch.zeros(BOXES * BOX, dtype=torch.uint8, device=platform.device_name)
        platform.synchronize()
    region = target.register(dst).remote_region
    initiator.add_peer(target.connect_info())

    src = _slab(platform, BOXES * BOX, source)
    src_mem = initiator.register(src)
    ranges = [(i * BOX, (BOXES - 1 - i) * BOX, BOX) for i in range(0, BOXES, 2)]
    asyncio.run(initiator.write_ranges(src_mem, region, ranges))

    got = dst.cpu()
    exp = src.cpu()
    for local, remote, nbytes in ranges:
        assert torch.equal(got[remote : remote + nbytes], exp[local : local + nbytes])


def test_whole_slab_read_and_write(engines):
    platform, target, initiator = engines
    slab = _slab(platform, 1 << 24, "host")
    mem = target.register(slab)
    region = mem.remote_region
    initiator.add_peer(target.connect_info())
    # Register all local buffers before the first transfer triggers connect() (required by HIXL).
    dst = platform.alloc_pinned_host(1 << 24)
    flipped = platform.alloc_pinned_host(1 << 24)
    flipped.copy_(slab ^ 0xA5)
    dst_mem = initiator.register(dst)
    flip_mem = initiator.register(flipped)

    asyncio.run(initiator.read_ranges(dst_mem, region, [(0, 0, 1 << 24)]))
    assert torch.equal(dst, slab)

    asyncio.run(initiator.write_ranges(flip_mem, region, [(0, 0, 1 << 24)]))
    assert torch.equal(slab, flipped)


@pytest.mark.parametrize("destination", ["host", "device"])
def test_recreating_initiator_after_close_reads_cleanly(destination):
    """Closing an initiator and building a fresh one in the same process (as SnapshotPuller._setup
    does when publisher membership changes) must register, reconnect, and read bit-exact."""
    platform, target = _require_platform_and_target()
    slab = _slab(platform, BOX * 4, "host")
    try:
        region = target.register(slab).remote_region
        for _ in range(2):
            initiator = platform.new_p2p_engine(role="initiator")
            try:
                dst = (
                    platform.alloc_pinned_host(BOX * 4)
                    if destination == "host"
                    else torch.zeros(BOX * 4, dtype=torch.uint8, device=platform.device_name)
                )
                dst_mem = initiator.register(dst)
                initiator.add_peer(target.connect_info())
                asyncio.run(initiator.read_ranges(dst_mem, region, [(0, 0, BOX * 4)]))
                assert torch.equal(dst.cpu(), slab)
            finally:
                initiator.close()
    finally:
        target.close()


def test_recreating_target_after_close_reconnects_cleanly():
    """Closing a target and replacing it with a fresh target must let an existing initiator
    invalidate the old peer, connect to the new target, and read bit-exact."""
    platform = get_platform()
    if not platform.is_available():
        pytest.skip(f"no {platform.device_name} device")
    initiator = platform.new_p2p_engine(role="initiator")
    if initiator is None:
        pytest.skip(f"{platform.device_name} has no P2P backend")
    try:
        dst = platform.alloc_pinned_host(BOX * 4)
        dst_mem = initiator.register(dst)
        for seed in (101, 202):
            target = platform.new_p2p_engine(role="target")
            try:
                slab = platform.alloc_pinned_host(BOX * 4)
                slab.copy_(_pattern(BOX * 4, seed))
                region = target.register(slab).remote_region
                initiator.add_peer(target.connect_info())
                asyncio.run(initiator.read_ranges(dst_mem, region, [(0, 0, BOX * 4)]))
                assert torch.equal(dst, slab)
                initiator.invalidate_peer(region.peer)
            finally:
                target.close()
    finally:
        initiator.close()


def _pattern(nbytes: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 255, (nbytes,), dtype=torch.uint8, generator=gen)


def _reset_inherited_ucx_env(user_ucx_env: dict[str, str | None]) -> None:
    """Clear UCX env vars populated by earlier in-process tests so each spawned rank binds its own NIC."""
    for key, val in user_ucx_env.items():
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = val


def _cross_process_target_worker(dev_id: int, nboxes: int, user_ucx_env: dict, info_q, done_q, err_q) -> None:
    target = None
    sent_info = False
    try:
        _reset_inherited_ucx_env(user_ucx_env)
        platform = get_platform()
        platform.set_device(dev_id)
        target = platform.new_p2p_engine(role="target", local_rank=dev_id)
        assert target is not None

        nbytes = nboxes * BOX
        host_slab = platform.alloc_pinned_host(nbytes)
        host_slab.copy_(_pattern(nbytes, 11))

        dev_init = _pattern(nbytes, 22)
        dev_slab = torch.empty(nbytes, dtype=torch.uint8, device=f"{platform.device_name}:{dev_id}")
        dev_slab.copy_(dev_init)
        platform.synchronize(dev_id)

        host_region = target.register(host_slab).remote_region
        dev_region = target.register(dev_slab).remote_region
        info_q.put((target.connect_info(), host_region, dev_region))
        sent_info = True

        ranges = done_q.get(timeout=60)
        if ranges is None:
            return
        platform.synchronize(dev_id)
        got = dev_slab.cpu()
        written = _pattern(nbytes, 33)
        touched = [False] * nboxes
        for local, remote, size in ranges:
            assert torch.equal(got[remote : remote + size], written[local : local + size])
            touched[remote // BOX] = True
        for i, was_touched in enumerate(touched):
            if not was_touched:
                assert torch.equal(got[i * BOX : (i + 1) * BOX], dev_init[i * BOX : (i + 1) * BOX])
        err_q.put(("target", None))
    except BaseException:
        if not sent_info:
            info_q.put(None)
        err_q.put(("target", traceback.format_exc()))
    finally:
        if target is not None:
            target.close()


def _cross_process_initiator_worker(dev_id: int, nboxes: int, user_ucx_env: dict, info_q, done_q, err_q) -> None:
    initiator = None
    sent_done = False
    try:
        _reset_inherited_ucx_env(user_ucx_env)
        platform = get_platform()
        platform.set_device(dev_id)
        initiator = platform.new_p2p_engine(role="initiator", local_rank=dev_id)
        assert initiator is not None

        nbytes = nboxes * BOX
        dst_dev = torch.zeros(nbytes, dtype=torch.uint8, device=f"{platform.device_name}:{dev_id}")
        src_host = _pattern(nbytes, 33)
        src_dev = torch.empty(nbytes, dtype=torch.uint8, device=f"{platform.device_name}:{dev_id}")
        src_dev.copy_(src_host)
        platform.synchronize(dev_id)

        # Register all local buffers before the first transfer triggers connect() (required by HIXL).
        dst_mem = initiator.register(dst_dev)
        src_mem = initiator.register(src_dev)

        payload = info_q.get(timeout=60)
        if payload is None:
            return
        connect_info, host_region, dev_region = payload
        initiator.add_peer(connect_info)

        ranges = [(i * BOX, (nboxes - 1 - i) * BOX, BOX) for i in range(0, nboxes, 2)]
        # Cross-process, cross-device Host -> Device READ (sharded_pull path).
        asyncio.run(initiator.read_ranges(dst_mem, host_region, ranges))
        expected_read = _pattern(nbytes, 11)
        got_read = dst_dev.cpu()
        for local, remote, size in ranges:
            assert torch.equal(got_read[local : local + size], expected_read[remote : remote + size])

        # Cross-process, cross-device Device -> Device WRITE (sharded_p2p path).
        asyncio.run(initiator.write_ranges(src_mem, dev_region, ranges))
        initiator.close()
        initiator = None

        done_q.put(ranges)
        sent_done = True
        err_q.put(("initiator", None))
    except BaseException:
        if not sent_done:
            done_q.put(None)
        err_q.put(("initiator", traceback.format_exc()))
    finally:
        if initiator is not None:
            initiator.close()


def test_cross_process_two_device_read_and_write():
    """Spawned target (device 0) and initiator (device 1) exercise real cross-process,
    cross-device Host->Device READ and Device->Device WRITE over the platform P2P fabric."""
    platform = get_platform()
    if not platform.is_available():
        pytest.skip(f"no {platform.device_name} device")
    if platform.device_count() < 2:
        pytest.skip(f"need >= 2 {platform.device_name} devices, got {platform.device_count()}")
    if P2PBackendRegistry.resolve("auto", vendor=platform.vendor_name, default=platform.default_p2p_backend()) is None:
        pytest.skip(f"{platform.device_name} has no P2P backend")

    ctx = mp.get_context("spawn")
    info_q, done_q, err_q = ctx.Queue(), ctx.Queue(), ctx.Queue()
    nboxes = 8
    t_proc = ctx.Process(target=_cross_process_target_worker, args=(0, nboxes, _USER_UCX_ENV, info_q, done_q, err_q))
    i_proc = ctx.Process(target=_cross_process_initiator_worker, args=(1, nboxes, _USER_UCX_ENV, info_q, done_q, err_q))
    t_proc.start()
    i_proc.start()
    try:
        i_proc.join(timeout=90)
        t_proc.join(timeout=90)
        assert not i_proc.is_alive(), "initiator worker timed out"
        assert not t_proc.is_alive(), "target worker timed out"
    finally:
        for p in (i_proc, t_proc):
            if p.is_alive():
                p.kill()
                p.join(timeout=5)

    results = {}
    while not err_q.empty():
        role, tb = err_q.get_nowait()
        results[role] = tb
    assert results.get("initiator") is None, f"initiator failed:\n{results.get('initiator')}"
    assert results.get("target") is None, f"target failed:\n{results.get('target')}"
    assert i_proc.exitcode == 0 and t_proc.exitcode == 0
