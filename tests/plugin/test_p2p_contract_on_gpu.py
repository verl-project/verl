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
transfers: one-sided READ and WRITE across host and accelerator device memory, initiator/target
recreation and reconnection, and cross-process two-device transfers. Skips when no accelerator
device or P2P backend is available.
"""

import asyncio
import multiprocessing as mp
import os
import traceback
from contextlib import contextmanager, suppress

import pytest
import torch

from verl.plugin.platform import get_platform
from verl.plugin.platform.p2p import P2PBackendRegistry
from verl.utils.distributed.device import AscendHardwareVersion, get_npu_hardware_version

BOX = 1 << 20
BOXES = 32
_HIXL_TARGET_CLOSE_TIMEOUT = 10
_NPU_PROCESS_EXIT_TIMEOUT = 30
_USER_UCX_ENV = {k: os.environ.get(k) for k in ("UCX_NET_DEVICES", "UCX_TLS")}
_HOST_ROCE_ONLY_CACHE: bool | None = None


@pytest.fixture
def platform():
    platform = get_platform()
    if not platform.is_available():
        pytest.skip(f"no {platform.device_name} device")
    if platform.device_name == "npu" and platform.device_count() < 2:
        pytest.skip("the HIXL contract needs separate target and initiator NPUs")
    if P2PBackendRegistry.resolve("auto", vendor=platform.vendor_name, default=platform.default_p2p_backend()) is None:
        pytest.skip(f"{platform.device_name} has no P2P backend")
    return platform


def _default_hccs_generation(platform):
    if platform.device_name == "npu" and os.getenv("HCCL_INTRA_ROCE_ENABLE") != "1":
        generation = get_npu_hardware_version()
        if generation in (AscendHardwareVersion.A2, AscendHardwareVersion.A3):
            return generation
    return None


def _is_host_roce_only_npu(platform) -> bool:
    """True when an Ascend NPU node runs HIXL in Host-RoCE-only mode without Device HBM support."""
    global _HOST_ROCE_ONLY_CACHE
    if platform.device_name != "npu":
        return False
    if os.getenv("VERL_P2P_HIXL_HOST_ONLY") == "1":
        return True
    if _HOST_ROCE_ONLY_CACHE is not None:
        return _HOST_ROCE_ONLY_CACHE
    generation = get_npu_hardware_version()
    if generation != AscendHardwareVersion.A5 and not (
        os.getenv("VERL_P2P_HIXL_ROCE_IP") or os.getenv("VERL_P2P_HIXL_NIC_TOPO_PATH")
    ):
        _HOST_ROCE_ONLY_CACHE = False
        return False
    host_only = False
    probe_dev = platform.current_device() if platform.device_name == "npu" else None
    with _engine(platform, "initiator", device_id=probe_dev) as probe:
        if getattr(probe, "_host_roce_only", False):
            host_only = True
        else:
            slab = platform.alloc_p2p_device(4096)
            try:
                mem = probe.register(slab)
                probe.unregister(mem)
            except RuntimeError:
                host_only = True
    _HOST_ROCE_ONLY_CACHE = host_only
    return host_only


def _require_local_host(platform, kind):
    if kind == "host" and _default_hccs_generation(platform) == AscendHardwareVersion.A2:
        pytest.skip("A2 HCCS supports device buffers. Set HCCL_INTRA_ROCE_ENABLE=1 for RoCE Host cases.")


def _require_device_mem(platform, *kinds):
    if "device" in kinds and _is_host_roce_only_npu(platform):
        pytest.skip("Ascend Host-RoCE-only node does not support Device HBM registration.")


def _slab(platform, nbytes, kind, seed=None):
    slab = platform.alloc_pinned_host(nbytes) if kind == "host" else platform.alloc_p2p_device(nbytes)
    if seed is None:
        slab.zero_()
    else:
        slab.copy_(_pattern(nbytes, seed))
    if kind == "device":
        platform.synchronize()
    return slab


@contextmanager
def _engine(platform, role, device_id=None):
    original_device = platform.current_device() if platform.device_name == "npu" else None
    try:
        if original_device is not None:
            platform.set_device((0 if role == "target" else 1) if device_id is None else device_id)
        engine = platform.new_p2p_engine(role=role)
        assert engine is not None
        try:
            yield engine
        finally:
            engine.close()
    finally:
        if original_device is not None:
            platform.set_device(original_device)


def _target_slab_worker(conn, nbytes, kind, seed):
    try:
        platform = get_platform()
        with _engine(platform, "target") as target:
            slab = _slab(platform, nbytes, kind, seed)
            region = target.register(slab).remote_region
            conn.send((True, (target.connect_info(), region)))
            for command in iter(conn.recv, "close"):
                assert command == "snapshot"
                platform.synchronize()
                conn.send((True, slab.cpu().numpy().tobytes()))
        conn.send((True, "closed"))
    except (BrokenPipeError, EOFError):
        pass
    except Exception:
        with suppress(BrokenPipeError, EOFError):
            conn.send((False, traceback.format_exc()))
    finally:
        conn.close()


def _receive_target(conn, proc, *, timeout=60, action="respond"):
    if not conn.poll(timeout):
        raise TimeoutError(f"HIXL target process {proc.pid} did not {action} within {timeout}s")
    try:
        ok, payload = conn.recv()
    except EOFError as exc:
        raise RuntimeError(f"HIXL target process {proc.pid} closed the pipe before it could {action}") from exc
    if not ok:
        raise RuntimeError(f"HIXL target process failed:\n{payload}")
    return payload


def _stop_target(conn, proc):
    try:
        conn.send("close")
        ack = _receive_target(conn, proc, timeout=_HIXL_TARGET_CLOSE_TIMEOUT, action="close its engine")
        assert ack == "closed", f"HIXL target returned an unexpected shutdown response: {ack!r}"
        # CANN tears down the NPU context during process exit, after HIXL has closed.
        proc.join(timeout=_NPU_PROCESS_EXIT_TIMEOUT)
        if proc.is_alive():
            raise TimeoutError(f"HIXL target process {proc.pid} did not exit after closing its engine")
        assert proc.exitcode == 0, f"HIXL target exited with {proc.exitcode}"
    finally:
        conn.close()
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)


@contextmanager
def _target_slab(platform, nbytes, kind, seed=None):
    if kind == "host" and _default_hccs_generation(platform) is not None:
        pytest.skip("A2/A3 HCCS cannot expose remote Host memory. Set HCCL_INTRA_ROCE_ENABLE=1 for RoCE Host cases.")
    if platform.device_name != "npu":
        with _engine(platform, "target") as target:
            slab = _slab(platform, nbytes, kind, seed)
            region = target.register(slab).remote_region
            yield target.connect_info(), region, slab.cpu
        return

    # HCCS associates its IPC handle with the peer PID and device. Give the
    # target a distinct process on device 0 and keep the initiator on device 1.
    ctx = mp.get_context("spawn")
    conn, child = ctx.Pipe()
    proc = ctx.Process(target=_target_slab_worker, args=(child, nbytes, kind, seed))
    proc.start()
    child.close()
    try:
        info, region = _receive_target(conn, proc)

        def snapshot():
            conn.send("snapshot")
            return torch.frombuffer(bytearray(_receive_target(conn, proc)), dtype=torch.uint8)

        yield info, region, snapshot
    except BaseException:
        # Keep the original transfer or startup failure when the target has already failed.
        with suppress(Exception):
            _stop_target(conn, proc)
        raise
    else:
        _stop_target(conn, proc)


@pytest.mark.parametrize("source", ["host", "device"])
@pytest.mark.parametrize("destination", ["host", "device"])
def test_batched_read_of_many_boxes(platform, source, destination):
    _require_local_host(platform, destination)
    _require_device_mem(platform, source, destination)
    nbytes = BOXES * BOX
    with _target_slab(platform, nbytes, source, seed=11) as (info, region, _):
        with _engine(platform, "initiator") as initiator:
            dst = _slab(platform, nbytes, destination)
            dst_mem = initiator.register(dst)
            initiator.add_peer(info)
            # Every other box in reverse order, so the ranges are sparse and unsorted.
            ranges = [(i * BOX, (BOXES - 1 - i) * BOX, BOX) for i in range(0, BOXES, 2)]
            asyncio.run(initiator.read_ranges(dst_mem, region, ranges))
            got = dst.cpu()
    expected = _pattern(nbytes, 11)
    for local, remote, length in ranges:
        assert torch.equal(got[local : local + length], expected[remote : remote + length])


@pytest.mark.parametrize("source", ["host", "device"])
@pytest.mark.parametrize("destination", ["host", "device"])
def test_batched_write_of_many_boxes(platform, source, destination):
    _require_local_host(platform, source)
    _require_device_mem(platform, source, destination)
    nbytes = BOXES * BOX
    with _target_slab(platform, nbytes, destination) as (info, region, snapshot):
        with _engine(platform, "initiator") as initiator:
            src = _slab(platform, nbytes, source, seed=22)
            src_mem = initiator.register(src)
            initiator.add_peer(info)
            ranges = [(i * BOX, (BOXES - 1 - i) * BOX, BOX) for i in range(0, BOXES, 2)]
            asyncio.run(initiator.write_ranges(src_mem, region, ranges))
            got = snapshot()
    expected = _pattern(nbytes, 22)
    for local, remote, length in ranges:
        assert torch.equal(got[remote : remote + length], expected[local : local + length])


def test_whole_slab_read_and_write(platform):
    nbytes = 1 << 24
    expected = _pattern(nbytes, 33)
    expected_flipped = expected ^ 0xA5
    kind = "device" if _default_hccs_generation(platform) is not None else "host"
    with _target_slab(platform, nbytes, kind, seed=33) as (info, region, snapshot):
        with _engine(platform, "initiator") as initiator:
            dst = _slab(platform, nbytes, kind)
            flipped = _slab(platform, nbytes, kind)
            flipped.copy_(expected_flipped)
            if kind == "device":
                platform.synchronize()
            dst_mem = initiator.register(dst)
            flip_mem = initiator.register(flipped)
            initiator.add_peer(info)
            asyncio.run(initiator.read_ranges(dst_mem, region, [(0, 0, nbytes)]))
            assert torch.equal(dst.cpu(), expected)
            asyncio.run(initiator.write_ranges(flip_mem, region, [(0, 0, nbytes)]))
            assert torch.equal(snapshot(), expected_flipped)


@pytest.mark.parametrize("destination", ["host", "device"])
def test_recreating_initiator_after_close_reads_cleanly(platform, destination):
    """A fresh initiator must register, reconnect and read bit-exact."""
    nbytes = BOX * 4
    expected = _pattern(nbytes, 44)
    _require_local_host(platform, destination)
    _require_device_mem(platform, destination)
    target_kind = "device" if _default_hccs_generation(platform) is not None else "host"
    with _target_slab(platform, nbytes, target_kind, seed=44) as (info, region, _):
        for _ in range(2):
            with _engine(platform, "initiator") as initiator:
                dst = _slab(platform, nbytes, destination)
                dst_mem = initiator.register(dst)
                initiator.add_peer(info)
                asyncio.run(initiator.read_ranges(dst_mem, region, [(0, 0, nbytes)]))
                assert torch.equal(dst.cpu(), expected)


def test_recreating_target_after_close_reconnects_cleanly(platform):
    """An existing initiator must reconnect to a new target and read bit-exact."""
    nbytes = BOX * 4
    kind = "device" if _default_hccs_generation(platform) is not None else "host"
    with _engine(platform, "initiator") as initiator:
        dst = _slab(platform, nbytes, kind)
        dst_mem = initiator.register(dst)
        for seed in (101, 202):
            with _target_slab(platform, nbytes, kind, seed=seed) as (info, region, _):
                initiator.add_peer(info)
                asyncio.run(initiator.read_ranges(dst_mem, region, [(0, 0, nbytes)]))
                assert torch.equal(dst.cpu(), _pattern(nbytes, seed))
                initiator.invalidate_peer(region.peer)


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


def _cross_process_target_worker(
    dev_id: int, nboxes: int, read_host: bool, use_device: bool, user_ucx_env: dict, info_q, done_q, err_q
):
    target = None
    sent_info = False
    try:
        _reset_inherited_ucx_env(user_ucx_env)
        platform = get_platform()
        platform.set_device(dev_id)
        target = platform.new_p2p_engine(role="target")
        assert target is not None

        nbytes = nboxes * BOX
        write_init = _pattern(nbytes, 22)
        write_slab = platform.alloc_p2p_device(nbytes) if use_device else platform.alloc_pinned_host(nbytes)
        write_slab.copy_(write_init)
        if use_device:
            platform.synchronize(dev_id)

        write_region = target.register(write_slab).remote_region
        read_region = write_region
        if read_host:
            host_slab = platform.alloc_pinned_host(nbytes)
            host_slab.copy_(_pattern(nbytes, 11))
            read_region = target.register(host_slab).remote_region
        info_q.put((target.connect_info(), read_region, write_region))
        sent_info = True

        ranges = done_q.get(timeout=60)
        if ranges is None:
            return
        if use_device:
            platform.synchronize(dev_id)
        got = write_slab.cpu()
        written = _pattern(nbytes, 33)
        touched = [False] * nboxes
        for local, remote, size in ranges:
            assert torch.equal(got[remote : remote + size], written[local : local + size])
            touched[remote // BOX] = True
        for i, was_touched in enumerate(touched):
            if not was_touched:
                assert torch.equal(got[i * BOX : (i + 1) * BOX], write_init[i * BOX : (i + 1) * BOX])
        err_q.put(("target", None))
    except BaseException:
        if not sent_info:
            info_q.put(None)
        err_q.put(("target", traceback.format_exc()))
    finally:
        if target is not None:
            target.close()


def _cross_process_initiator_worker(
    dev_id: int, nboxes: int, use_device: bool, user_ucx_env: dict, info_q, done_q, err_q
) -> None:
    initiator = None
    sent_done = False
    try:
        _reset_inherited_ucx_env(user_ucx_env)
        platform = get_platform()
        platform.set_device(dev_id)
        initiator = platform.new_p2p_engine(role="initiator")
        assert initiator is not None

        nbytes = nboxes * BOX
        dst_buf = (platform.alloc_p2p_device(nbytes) if use_device else platform.alloc_pinned_host(nbytes)).zero_()
        src_host = _pattern(nbytes, 33)
        src_buf = platform.alloc_p2p_device(nbytes) if use_device else platform.alloc_pinned_host(nbytes)
        src_buf.copy_(src_host)
        if use_device:
            platform.synchronize(dev_id)

        # Register all local buffers before the first transfer triggers connect() (required by HIXL).
        dst_mem = initiator.register(dst_buf)
        src_mem = initiator.register(src_buf)

        payload = info_q.get(timeout=60)
        if payload is None:
            return
        connect_info, read_region, write_region = payload
        initiator.add_peer(connect_info)

        ranges = [(i * BOX, (nboxes - 1 - i) * BOX, BOX) for i in range(0, nboxes, 2)]
        # Use Device READ on default A2/A3 HCCS and Host READ on the other transports.
        asyncio.run(initiator.read_ranges(dst_mem, read_region, ranges))
        expected_read = _pattern(nbytes, 11 if read_region.kind == "host" else 22)
        got_read = dst_buf.cpu()
        for local, remote, size in ranges:
            assert torch.equal(got_read[local : local + size], expected_read[remote : remote + size])

        # Cross-process, cross-device WRITE (Device->Device when supported, Host->Host on Host-RoCE-only NPUs).
        asyncio.run(initiator.write_ranges(src_mem, write_region, ranges))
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
    cross-device READ and WRITE over the platform P2P fabric."""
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
    use_device = not _is_host_roce_only_npu(platform)
    read_host = _default_hccs_generation(platform) is None
    t_proc = ctx.Process(
        target=_cross_process_target_worker,
        args=(0, nboxes, read_host, use_device, _USER_UCX_ENV, info_q, done_q, err_q),
    )
    i_proc = ctx.Process(
        target=_cross_process_initiator_worker, args=(1, nboxes, use_device, _USER_UCX_ENV, info_q, done_q, err_q)
    )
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


def _same_device_target_worker(dev_id: int, nboxes: int, rounds: int, user_ucx_env: dict, info_q, cmd_q, ack_q, err_q):
    target = None
    sent_info = False
    try:
        _reset_inherited_ucx_env(user_ucx_env)
        platform = get_platform()
        platform.set_device(dev_id)
        target = platform.new_p2p_engine(role="target")
        assert target is not None

        nbytes = nboxes * BOX
        slab = platform.alloc_p2p_device(nbytes)
        slab.copy_(_pattern(nbytes, 100))
        platform.synchronize(dev_id)
        region = target.register(slab).remote_region
        info_q.put((target.connect_info(), region))
        sent_info = True

        for r in range(rounds):
            msg = cmd_q.get(timeout=60)
            if msg is None:
                return
            write_seed, ranges = msg
            # Verify WRITE visibility immediately while initiator is still open (no close() flush).
            platform.synchronize(dev_id)
            got = slab.cpu()
            written = _pattern(nbytes, write_seed)
            for local, remote, size in ranges:
                assert torch.equal(got[remote : remote + size], written[local : local + size])
            # Update slab with fresh data for next round's READ.
            next_seed = 100 + r + 1
            slab.copy_(_pattern(nbytes, next_seed))
            platform.synchronize(dev_id)
            ack_q.put(next_seed)
        err_q.put(("target", None))
    except BaseException:
        if not sent_info:
            info_q.put(None)
        err_q.put(("target", traceback.format_exc()))
    finally:
        if target is not None:
            target.close()


def _same_device_initiator_worker(
    dev_id: int, nboxes: int, rounds: int, user_ucx_env: dict, info_q, cmd_q, ack_q, err_q
):
    initiator = None
    try:
        _reset_inherited_ucx_env(user_ucx_env)
        platform = get_platform()
        platform.set_device(dev_id)
        initiator = platform.new_p2p_engine(role="initiator")
        assert initiator is not None

        nbytes = nboxes * BOX
        dst_buf = platform.alloc_p2p_device(nbytes).zero_()
        src_buf = platform.alloc_p2p_device(nbytes).zero_()
        platform.synchronize(dev_id)
        dst_mem = initiator.register(dst_buf)
        src_mem = initiator.register(src_buf)

        payload = info_q.get(timeout=60)
        if payload is None:
            return
        connect_info, region = payload
        initiator.add_peer(connect_info)

        ranges = [(i * BOX, (nboxes - 1 - i) * BOX, BOX) for i in range(0, nboxes, 2)]
        read_seed = 100
        for r in range(rounds):
            dst_buf.zero_()
            platform.synchronize(dev_id)
            asyncio.run(initiator.read_ranges(dst_mem, region, ranges))
            expected_read = _pattern(nbytes, read_seed)
            got_read = dst_buf.cpu()
            for local, remote, size in ranges:
                assert torch.equal(got_read[local : local + size], expected_read[remote : remote + size])

            write_seed = 200 + r
            src_buf.copy_(_pattern(nbytes, write_seed))
            platform.synchronize(dev_id)
            asyncio.run(initiator.write_ranges(src_mem, region, ranges))
            cmd_q.put((write_seed, ranges))
            read_seed = ack_q.get(timeout=60)

        if type(initiator).__name__ == "HixlEngine":
            assert not initiator._connected, "same-physical-NPU IPC should not open a HIXL connection"
            reg = initiator._known_peers[region.peer]
            assert list(reg.ipc_views) == [(region.addr, region.nbytes)], "expected exactly one cached IPC view"
        err_q.put(("initiator", None))
    except BaseException:
        with suppress(Exception):
            cmd_q.put(None)
        err_q.put(("initiator", traceback.format_exc()))
    finally:
        if initiator is not None:
            initiator.close()


def test_cross_process_same_device_read_and_write():
    """Spawned target and initiator on the exact same physical device (colocate pattern) exercise
    multi-round cross-process READ and WRITE (routing over cached torch_npu IPC on Ascend HIXL)."""
    platform = get_platform()
    if not platform.is_available():
        pytest.skip(f"no {platform.device_name} device")
    if P2PBackendRegistry.resolve("auto", vendor=platform.vendor_name, default=platform.default_p2p_backend()) is None:
        pytest.skip(f"{platform.device_name} has no P2P backend")
    if _is_host_roce_only_npu(platform):
        pytest.skip("Ascend Host-RoCE-only node does not support Device HBM registration.")

    ctx = mp.get_context("spawn")
    info_q, cmd_q, ack_q, err_q = ctx.Queue(), ctx.Queue(), ctx.Queue(), ctx.Queue()
    nboxes, rounds = 8, 3
    t_proc = ctx.Process(
        target=_same_device_target_worker,
        args=(0, nboxes, rounds, _USER_UCX_ENV, info_q, cmd_q, ack_q, err_q),
    )
    i_proc = ctx.Process(
        target=_same_device_initiator_worker,
        args=(0, nboxes, rounds, _USER_UCX_ENV, info_q, cmd_q, ack_q, err_q),
    )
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
    assert "initiator" in results and "target" in results
    assert i_proc.exitcode == 0 and t_proc.exitcode == 0
