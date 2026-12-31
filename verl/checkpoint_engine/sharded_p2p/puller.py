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
"""Rollout-side one-sided READ puller."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Optional

import torch

from verl.plugin.platform import get_platform

from .flow import StreamInitiatorFlow, gather_fail_fast
from .installer import BoxSource, WeightInstaller
from .layout import (
    DEFAULT_ALIGN,
    ReadBatch,
    SlabLayout,
    StreamWindow,
    _expand_segment_metas,
    assign_stream_duplicates,
    compile_read_batches,
)
from .transport import (
    allocate_buffer,
    create_p2p_engine,
    record_device_event,
    resolve_staging_device,
    wait_device_event_async,
)
from .wire import ShardedP2PTargetMeta

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

__all__ = ["StreamPuller"]


class StreamPuller:
    """Rollout-side initiator driving one-sided ``P2PEngine.read_ranges`` across stream windows."""

    def __init__(
        self,
        *,
        bucket_size: int,
        reader_index: int = 0,
        device: str = "auto",
        p2p_backend: str = "auto",
        recv_buffers: int = 2,
        ephemeral_buffers: bool = False,
        timeout: float = 300.0,
        p2p_options: Optional[dict[str, Any]] = None,
    ) -> None:
        self.bucket_size = int(bucket_size)
        self.reader_index = int(reader_index)
        self._raw_device = device
        self.device = resolve_staging_device(device, publish_mode="stream")
        self.p2p_backend = p2p_backend
        self.recv_buffers = max(int(recv_buffers), 1)
        self.ephemeral_buffers = bool(ephemeral_buffers)
        self.timeout = float(timeout)
        self.p2p_options = dict(p2p_options or {})

        self.peer_id = f"reader-{os.getpid()}-{id(self):x}"
        self._p2p = None
        self._flow: Optional[StreamInitiatorFlow] = None
        self._recv_bufs: list[torch.Tensor] = []
        self._recv_mems: list[Any] = []
        self._recv_buf: Optional[torch.Tensor] = None
        self._recv_mem = None

        self._targets: dict[int, ShardedP2PTargetMeta] = {}
        self._peer_info_by_rank: dict[int, bytes] = {}
        self._window_layouts: list[tuple[int, tuple[SlabLayout, ...]]] = []
        self._plan_key: Optional[tuple[int, int]] = None
        self._plan_id: Optional[str] = None
        self._compiled_batches: Optional[list[list[ReadBatch]]] = None

    def _ensure_engine(self):
        if self._p2p is None:
            self._p2p = create_p2p_engine(
                role="initiator",
                device=self.device,
                p2p_backend=self.p2p_backend,
                **self.p2p_options,
            )
        if self._flow is None:
            self._flow = StreamInitiatorFlow(self.peer_id, timeout=self.timeout)
        return self._p2p

    def _register_recv_once(self, p2p) -> None:
        bufs: list[torch.Tensor] = []
        mems: list[Any] = []
        try:
            for _ in range(self.recv_buffers):
                buf = allocate_buffer(self.bucket_size, self.device)
                bufs.append(buf)
                mems.append(p2p.register(buf))
        except BaseException:
            for mem in mems:
                try:
                    p2p.unregister(mem)
                except Exception:  # noqa: BLE001
                    pass
            bufs.clear()
            mems.clear()
            raise
        self._recv_bufs = bufs
        self._recv_mems = mems
        self._recv_buf = bufs[0]
        self._recv_mem = mems[0]

    def _ensure_recv_buffer(self) -> None:
        p2p = self._ensure_engine()
        if len(self._recv_mems) == self.recv_buffers:
            return
        self._release_recv_buffer()
        try:
            self._register_recv_once(p2p)
        except Exception as exc:  # noqa: BLE001
            if self._raw_device != "auto" or self.device == "cpu":
                raise
            logger.warning(
                "StreamPuller: device=%r P2P recv buffer registration failed (%s: %s); "
                "falling back to pinned host 'cpu'",
                self.device,
                type(exc).__name__,
                exc,
            )
            try:
                p2p.close()
            except Exception:  # noqa: BLE001
                pass
            self._p2p = None
            self._peer_info_by_rank.clear()
            self.device = "cpu"
            p2p = self._ensure_engine()
            self._register_recv_once(p2p)

    def _release_recv_buffer(self) -> None:
        if self._p2p is not None:
            for mem in self._recv_mems:
                self._p2p.unregister(mem)
        self._recv_mems.clear()
        self._recv_bufs.clear()
        self._recv_mem = None
        self._recv_buf = None

    def prepare(self) -> dict[str, Any]:
        """Initialize initiator engine and registered receive buffer (binds zero ports)."""
        self._ensure_engine()
        self._ensure_recv_buffer()
        return {"peer_id": self.peer_id, "reader_index": self.reader_index, "plan_id": self._plan_id}

    def connect_targets(
        self,
        targets: Sequence[ShardedP2PTargetMeta],
        window_layouts: Optional[Sequence[tuple[int, tuple[SlabLayout, ...]]]],
        *,
        reader_index: Optional[int] = None,
        plan_id: Optional[str] = None,
    ) -> bool:
        """Connect to all publishing trainer targets and cache reader-facing window layouts.

        Returns ``True`` when the cached stream plan changed (callers should rebuild any
        cached :class:`BoxSource`).
        """
        # Ensure local receive buffers are registered before peer registration/warmup:
        # HIXL requires local registration before link warmup, and device="auto" fallback to
        # "cpu" recreates `self._p2p` and clears `_peer_info_by_rank`.
        self._ensure_recv_buffer()
        p2p = self._ensure_engine()
        assert self._flow is not None
        if reader_index is not None and int(reader_index) != self.reader_index:
            self.reader_index = int(reader_index)
            self._compiled_batches = None

        old_targets = self._targets
        self._targets = {t.rank: t for t in targets}
        for t in targets:
            prev_info = self._peer_info_by_rank.get(t.rank)
            if prev_info != t.p2p_info:
                if prev_info is not None:
                    old_meta = old_targets.get(t.rank)
                    if old_meta is not None:
                        p2p.invalidate_peer(old_meta.peer_id)
                p2p.add_peer(t.p2p_info)
                self._peer_info_by_rank[t.rank] = t.p2p_info

        zmq_addrs = {t.rank: t.zmq_addr for t in targets if t.zmq_addr}
        if zmq_addrs:
            self._flow.connect(zmq_addrs)

        if targets:
            n = len(targets)
            shift = self.reader_index % n
            ordered = sorted(targets, key=lambda t: (t.rank - shift) % n)
            warmup_regions = [t.regions[0] for t in ordered if t.regions]
            if warmup_regions:
                p2p.warmup_peers(warmup_regions)

        if window_layouts is None:
            if plan_id is None or self._plan_id != plan_id:
                raise RuntimeError(
                    f"StreamPuller(peer={self.peer_id}): init omitted stream_plan for plan_id={plan_id!r}, "
                    f"but cached plan_id is {self._plan_id!r}"
                )
            return False

        new_windows = list(window_layouts)
        new_key = (len(new_windows), sum(len(lay.segments) for _, ls in new_windows for lay in ls))
        plan_changed = (plan_id is not None and self._plan_id != plan_id) or self._plan_key != new_key
        if plan_changed:
            self._window_layouts = new_windows
            self._plan_key = new_key
            self._plan_id = plan_id
            self._compiled_batches = None
        elif plan_id is not None:
            self._plan_id = plan_id
        return plan_changed

    def tensor_metas(self) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
        """Global ``{name: (shape, dtype)}`` derived from cached window layouts (MoE-expanded)."""
        return _expand_segment_metas(layout for _wid, layouts in self._window_layouts for layout in layouts)

    def _compile_batches(
        self,
        box_source: BoxSource,
        *,
        deterministic_order: bool = False,
    ) -> list[list[ReadBatch]]:
        if (
            self._compiled_batches is not None
            and getattr(self, "_compiled_deterministic", False) == deterministic_order
        ):
            return self._compiled_batches
        dummy_windows = [
            StreamWindow(window_id=wid, layouts=layouts, pack_items=tuple(() for _ in layouts))
            for wid, layouts in self._window_layouts
        ]
        plan_reader = 0 if deterministic_order else self.reader_index
        stream_skips = assign_stream_duplicates(dummy_windows, reader=plan_reader)
        boxes = box_source.layout_boxes()
        compiled = [
            compile_read_batches(
                layouts,
                boxes,
                max_batch_bytes=self.bucket_size,
                reader=plan_reader,
                align=DEFAULT_ALIGN,
                skips=stream_skips,
            )
            for _wid, layouts in self._window_layouts
        ]
        self._compiled_batches = compiled
        self._compiled_deterministic = deterministic_order
        return compiled

    def invalidate_compiled_batches(self) -> None:
        self._compiled_batches = None

    def _invalidate_cached_peers(self) -> None:
        if self._p2p is not None:
            for target in self._targets.values():
                try:
                    self._p2p.invalidate_peer(target.peer_id)
                except Exception:  # noqa: BLE001
                    pass
        self._peer_info_by_rank.clear()

    def _ordered_plans(self, plans: Sequence[Any]) -> list[Any]:
        """Ring-shift publisher read order by ``reader_index`` to avoid N:1 RDMA/HCCS fan-in incast."""
        n = len(self._targets)
        if n <= 1 or len(plans) <= 1:
            return list(plans)
        shift = self.reader_index % n
        return sorted(plans, key=lambda p: (p.publisher - shift) % n)

    async def pull_stream(
        self,
        *,
        session_id: int,
        installer: WeightInstaller,
        box_source: BoxSource,
        deterministic_order: bool = False,
        on_batch_installed: Optional[Callable[[], Awaitable[None]]] = None,
    ) -> dict[str, Any]:
        """Pull every stream window via one-sided ``read_ranges`` and install into ``installer``."""
        self._ensure_recv_buffer()
        assert self._p2p is not None and self._flow is not None
        assert self._recv_bufs and self._recv_mems

        t0 = time.perf_counter()
        per_window_batches = self._compile_batches(box_source, deterministic_order=deterministic_order)
        trainer_ranks = sorted(self._targets)

        pulled_bytes = 0
        descriptors = 0
        read_s = 0.0
        n_slots = len(self._recv_bufs)
        pipeline = n_slots >= 2
        slot_events: list[Any] = [None] * n_slots
        batch_seq = 0

        await self._flow.send_join(session_id)
        try:
            for (wid, _layouts), batches in zip(self._window_layouts, per_window_batches, strict=True):
                if not batches:
                    await self._flow.wait_ready(session_id, wid, trainer_ranks)
                    await self._flow.send_consumed(session_id, wid, trainer_ranks)
                    continue
                if len(batches) == 1:
                    # Single-batch window fast path: pipeline READY -> READ -> CONSUMED per peer so
                    # fast trainers start RDMA immediately and receive early CONSUMED ACKs without
                    # waiting on straggler peers' pack or transfer tails.
                    batch = batches[0]
                    slot = batch_seq % n_slots
                    batch_seq += 1
                    if slot_events[slot] is not None:
                        await wait_device_event_async(slot_events[slot])
                        slot_events[slot] = None

                    t_read = time.perf_counter()
                    recv_mem = self._recv_mems[slot]
                    ordered = self._ordered_plans(batch.plans)
                    active_pubs: set[int] = set()
                    coros = []

                    async def _peer_pull(
                        pub: int,
                        region: Any,
                        ranges: Sequence[tuple[int, int, int]],
                        _wid: int = wid,
                        _mem: Any = recv_mem,
                    ) -> None:
                        await self._flow.wait_ready(session_id, _wid, [pub])
                        await self._p2p.read_ranges(_mem, region, ranges)
                        await self._flow.send_consumed(session_id, _wid, [pub])

                    async def _peer_skip(pub: int, _wid: int = wid) -> None:
                        await self._flow.wait_ready(session_id, _wid, [pub])
                        await self._flow.send_consumed(session_id, _wid, [pub])

                    for plan in ordered:
                        if not plan.ranges:
                            continue
                        pub = plan.publisher
                        active_pubs.add(pub)
                        target = self._targets[pub]
                        pub_slot = wid % target.num_buffers
                        region = target.regions[pub_slot]
                        coros.append(_peer_pull(pub, region, plan.ranges))
                        pulled_bytes += plan.nbytes
                        descriptors += len(plan.ranges)
                    for pub in trainer_ranks:
                        if pub not in active_pubs:
                            coros.append(_peer_skip(pub))
                    if coros:
                        try:
                            await gather_fail_fast(coros)
                        except BaseException:
                            self._invalidate_cached_peers()
                            raise
                    read_s += time.perf_counter() - t_read

                    segs = [seg for plan in batch.plans for seg in plan.segments]
                    if segs:
                        installer.install_segments(
                            self._recv_bufs[slot],
                            segs,
                            synchronize=(not pipeline or on_batch_installed is not None),
                        )
                        if pipeline and on_batch_installed is None:
                            ev_dev = (
                                installer.device if installer.device.type != "cpu" else self._recv_bufs[slot].device
                            )
                            slot_events[slot] = record_device_event(ev_dev)
                        if on_batch_installed is not None:
                            await on_batch_installed()
                    continue

                await self._flow.wait_ready(session_id, wid, trainer_ranks)
                last_bi = len(batches) - 1
                for bi, batch in enumerate(batches):
                    slot = batch_seq % n_slots
                    batch_seq += 1
                    if slot_events[slot] is not None:
                        await wait_device_event_async(slot_events[slot])
                        slot_events[slot] = None

                    t_read = time.perf_counter()
                    coros = []
                    recv_mem = self._recv_mems[slot]
                    for plan in self._ordered_plans(batch.plans):
                        if not plan.ranges:
                            continue
                        target = self._targets[plan.publisher]
                        pub_slot = wid % target.num_buffers
                        region = target.regions[pub_slot]
                        coros.append(self._p2p.read_ranges(recv_mem, region, plan.ranges))
                        pulled_bytes += plan.nbytes
                        descriptors += len(plan.ranges)
                    if coros:
                        try:
                            await gather_fail_fast(coros)
                        except BaseException:
                            # Clear cached peers so the next connect_targets() re-establishes fresh
                            # handles instead of reusing a transport connection broken by timeout/error.
                            self._invalidate_cached_peers()
                            raise
                    read_s += time.perf_counter() - t_read

                    # Early CONSUMED ACK: trainer's window buffer is no longer read once RDMA finishes,
                    # so trainer can immediately start packing the next window while we install locally.
                    if bi == last_bi:
                        await self._flow.send_consumed(session_id, wid, trainer_ranks)

                    segs = [seg for plan in batch.plans for seg in plan.segments]
                    if segs:
                        installer.install_segments(
                            self._recv_bufs[slot],
                            segs,
                            synchronize=(not pipeline or on_batch_installed is not None),
                        )
                        if pipeline and on_batch_installed is None:
                            ev_dev = (
                                installer.device if installer.device.type != "cpu" else self._recv_bufs[slot].device
                            )
                            slot_events[slot] = record_device_event(ev_dev)
                        if on_batch_installed is not None:
                            await on_batch_installed()
        finally:
            self._flow.clear_session(session_id)

        metrics = installer.finish()
        metrics.update(
            pulled_bytes=pulled_bytes,
            descriptors=descriptors,
            read_s=read_s,
            receive_s=time.perf_counter() - t0,
        )
        return metrics

    def finalize(self) -> None:
        if self._p2p is not None:
            self._p2p.quiesce()
        if self.ephemeral_buffers:
            if self._recv_bufs or self._recv_mems:
                if self._p2p is not None and not getattr(self._p2p, "supports_reregister", True):
                    if not getattr(self, "_warned_ephemeral_unsupported", False):
                        self._warned_ephemeral_unsupported = True
                        logger.warning(
                            "sharded_p2p: ephemeral_buffers=True is ignored because transport %s does not support "
                            "buffer re-registration across persistent connections; keeping staging buffers allocated.",
                            type(self._p2p).__name__,
                        )
                else:
                    self._release_recv_buffer()
            platform = get_platform()
            if platform.is_available():
                platform.synchronize()
                platform.empty_cache()

    def close(self) -> None:
        try:
            self._release_recv_buffer()
        finally:
            if self._p2p is not None:
                self._p2p.close()
                self._p2p = None
            if self._flow is not None:
                self._flow.close()
                self._flow = None
            self._targets.clear()
            self._peer_info_by_rank.clear()
            self._compiled_batches = None
