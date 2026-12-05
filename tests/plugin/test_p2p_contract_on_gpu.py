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
"""The same contract tests as ``test_p2p_capability_on_cpu.py``, on the platform's real backend.

Exercises both one-sided READ (``sharded_pull``) and one-sided WRITE (``sharded_p2p``) across
host and accelerator device memory. Run it wherever a fabric exists; it skips where there is no
backend.
"""

import asyncio

import pytest
import torch

from verl.plugin.platform import get_platform

BOX = 1 << 20
BOXES = 32


@pytest.fixture
def engines():
    platform = get_platform()
    if not platform.is_available():
        pytest.skip(f"no {platform.device_name} device")
    target = platform.new_p2p_engine(role="target")
    if target is None:
        pytest.skip(f"{platform.device_name} has no P2P backend")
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
    platform = get_platform()
    if not platform.is_available():
        pytest.skip(f"no {platform.device_name} device")
    target = platform.new_p2p_engine(role="target")
    if target is None:
        pytest.skip(f"{platform.device_name} has no P2P backend")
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
