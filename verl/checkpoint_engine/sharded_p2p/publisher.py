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
"""Trainer-side one-sided READ publisher."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Sequence
from typing import Any, Optional

import torch

from verl.plugin.platform import get_platform
from verl.plugin.platform.p2p import MemHandle, P2PEngine
from verl.workers.engine.hf_shard import HFShardSource

from .flow import StreamTargetFlow
from .layout import StreamWindow
from .topology import PeerLocality, collect_local_locality
from .transport import (
    allocate_buffer,
    copy_tensor_bytes,
    create_p2p_engine,
    record_device_event,
    resolve_staging_device,
    wait_device_event_async,
)
from .wire import ShardedP2PTargetMeta

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

__all__ = ["StreamPublisher"]


def _slice_tensor(tensor: torch.Tensor, offset: tuple[int, ...], shape: tuple[int, ...]) -> torch.Tensor:
    if not shape:
        return tensor
    if offset == (0,) * len(shape) and tuple(tensor.shape) == shape:
        return tensor
    return tensor[tuple(slice(o, o + s) for o, s in zip(offset, shape, strict=True))]


def _rank_slot(entries: Sequence[Any], rank: int) -> Any:
    """Resolve ``entries[rank]`` for full multi-rank windows or ``entries[0]`` for rank-sliced windows."""
    return entries[0] if len(entries) == 1 else entries[rank]


class StreamPublisher:
    """Trainer-side streaming publisher exposing a bounded registered ring for one-sided READ."""

    def __init__(
        self,
        *,
        bucket_size: int,
        num_buffers: int = 2,
        device: str = "auto",
        p2p_backend: str = "auto",
        ephemeral_buffers: bool = False,
        timeout: float = 300.0,
        p2p_options: Optional[dict[str, Any]] = None,
    ) -> None:
        if num_buffers < 1:
            raise ValueError(f"num_buffers must be >= 1, got {num_buffers}")
        self.bucket_size = int(bucket_size)
        self.num_buffers = int(num_buffers)
        self._raw_device = device
        self.device = resolve_staging_device(device, publish_mode="stream")
        self.p2p_backend = p2p_backend
        self.ephemeral_buffers = bool(ephemeral_buffers)
        self.timeout = float(timeout)
        self.p2p_options = dict(p2p_options or {})

        self._p2p: Optional[P2PEngine] = None
        self._flow: Optional[StreamTargetFlow] = None
        self._buffers: list[torch.Tensor] = []
        self._mems: list[MemHandle] = []
        self._locality: Optional[PeerLocality] = None

    def _ensure_engine(self) -> P2PEngine:
        if self._p2p is None:
            self._p2p = create_p2p_engine(
                role="target",
                device=self.device,
                p2p_backend=self.p2p_backend,
                **self.p2p_options,
            )
        if self._flow is None:
            self._flow = StreamTargetFlow(timeout=self.timeout)
        return self._p2p

    def _register_ring_once(self, p2p: P2PEngine) -> None:
        bufs: list[torch.Tensor] = []
        mems: list[MemHandle] = []
        try:
            for _ in range(self.num_buffers):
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
        self._buffers = bufs
        self._mems = mems

    def _ensure_ring(self) -> None:
        p2p = self._ensure_engine()
        if self._mems:
            return
        try:
            self._register_ring_once(p2p)
        except Exception as exc:  # noqa: BLE001
            if self._raw_device != "auto" or self.device == "cpu":
                raise
            logger.warning(
                "StreamPublisher: device=%r P2P buffer registration failed (%s: %s); falling back to pinned host 'cpu'",
                self.device,
                type(exc).__name__,
                exc,
            )
            try:
                p2p.close()
            except Exception:  # noqa: BLE001
                pass
            self._p2p = None
            self.device = "cpu"
            p2p = self._ensure_engine()
            self._register_ring_once(p2p)

    def _release_ring(self) -> None:
        if self._p2p is not None:
            for mem in self._mems:
                self._p2p.unregister(mem)
        self._mems.clear()
        self._buffers.clear()

    def prepare(self, rank: int) -> ShardedP2PTargetMeta:
        """Ensure P2P target, ZMQ ROUTER, and registered ring exist; return target metadata."""
        self._ensure_ring()
        assert self._p2p is not None and self._flow is not None
        if self._locality is None:
            self._locality = collect_local_locality()
        p2p = self._p2p
        regions = [mem.remote_region for mem in self._mems]
        peer_id = regions[0].peer if regions else f"trainer-{rank}-{id(self):x}"
        return ShardedP2PTargetMeta(
            rank=rank,
            peer_id=peer_id,
            p2p_info=p2p.connect_info(),
            regions=regions,
            zmq_addr=self._flow.addr,
            bucket_size=self.bucket_size,
            num_buffers=self.num_buffers,
            publish_mode="stream",
            locality=self._locality.to_wire_dict() or None,
        )

    @torch.no_grad()
    def _pack_window(
        self,
        window: StreamWindow,
        rank: int,
        group_iter: Any,
        active_shards: dict[tuple[str, tuple[int, ...]], torch.Tensor],
        last_window_for_shard: dict[tuple[str, tuple[int, ...]], int],
    ) -> tuple[int, Any]:
        slot = window.window_id % self.num_buffers
        slot_buf = self._buffers[slot]
        pack_items = _rank_slot(window.pack_items, rank)
        packed_bytes = 0

        # Advance group_iter through every ExportGroup head scheduled for this window — including
        # empty collective groups (e.g. non-contributing ETP ranks) — so all ranks enter collectives
        # in exact window lockstep.
        if window.advance_groups:
            for target_gid in _rank_slot(window.advance_groups, rank):
                try:
                    gid, shards = next(group_iter)
                except StopIteration as exc:
                    raise RuntimeError(
                        f"StreamPublisher(rank={rank}): HFShardSource exhausted before yielding "
                        f"group {target_gid!r} at window {window.window_id}"
                    ) from exc
                if gid != target_gid:
                    raise RuntimeError(
                        f"StreamPublisher(rank={rank}): HFShardSource yielded group {gid!r}, "
                        f"expected {target_gid!r} at window {window.window_id}"
                    )
                for name, tensor, meta in shards:
                    key = (name, tuple(int(x) for x in meta.offset))
                    if last_window_for_shard.get(key, -1) >= window.window_id:
                        active_shards[key] = tensor

        for item in pack_items:
            shard_key = (item.name, item.source_offset)
            raw = active_shards.get(shard_key)
            while raw is None:
                try:
                    _gid, shards = next(group_iter)
                except StopIteration as exc:
                    raise RuntimeError(
                        f"StreamPublisher(rank={rank}): HFShardSource exhausted before yielding "
                        f"{shard_key!r} at window {window.window_id}"
                    ) from exc
                for name, tensor, meta in shards:
                    key = (name, tuple(int(x) for x in meta.offset))
                    if key == shard_key:
                        raw = tensor
                        if last_window_for_shard.get(key, -1) > window.window_id:
                            active_shards[key] = tensor
                    elif last_window_for_shard.get(key, -1) >= window.window_id:
                        active_shards[key] = tensor

            if item.split_gate_up:
                raw = raw.view(2 * raw.shape[0], raw.shape[1] // 2, raw.shape[2])
            sub = _slice_tensor(raw, item.sub_offset, item.sub_shape)
            if item.segment.transposed:
                sub = sub.transpose(-1, -2)
            copy_tensor_bytes(item.segment.view(slot_buf), sub, non_blocking=(self.device != "cpu"))
            packed_bytes += item.segment.nbytes

        # Evict any cached split shards whose final piece was packed in this window.
        for key in list(active_shards):
            if last_window_for_shard.get(key, -1) <= window.window_id:
                active_shards.pop(key, None)

        ev = record_device_event(slot_buf.device) if pack_items else None
        return packed_bytes, ev

    async def publish_stream(
        self,
        *,
        source: HFShardSource,
        windows: Sequence[StreamWindow],
        rank: int,
        session_id: int,
        num_readers: int,
    ) -> dict[str, Any]:
        """Stream all ``windows`` through the bounded registered ring for ``num_readers`` initiators."""
        if self._flow is None or not self._mems:
            raise RuntimeError("StreamPublisher.publish_stream called before prepare()")

        t0 = time.perf_counter()
        if num_readers <= 0:
            # Drain source.iter_groups() so any distributed collectives (e.g. cross-boundary FP8
            # quantization amax reductions or fallback collectives) stay in sync across all trainer ranks.
            for _ in source.iter_groups():
                pass
            return {"windows": len(windows), "bytes_packed": 0, "pack_s": 0.0, "wait_s": 0.0, "sync_s": 0.0}

        # Track the last window that references each yielded shard so split oversized tensors are
        # materialized once and released immediately after their final piece is packed.
        last_window_for_shard: dict[tuple[str, tuple[int, ...]], int] = {}
        for w in windows:
            for item in _rank_slot(w.pack_items, rank):
                last_window_for_shard[(item.name, item.source_offset)] = w.window_id

        wait_s = 0.0
        pack_s = 0.0
        bytes_packed = 0
        group_iter = iter(source.iter_groups())
        active_shards: dict[tuple[str, tuple[int, ...]], torch.Tensor] = {}

        try:
            # Pre-pack window 0 while awaiting reader JOIN so READY(0) fires immediately on join.
            first_ev = None
            if windows:
                t_pack = time.perf_counter()
                nb, first_ev = self._pack_window(windows[0], rank, group_iter, active_shards, last_window_for_shard)
                bytes_packed += nb
                pack_s += time.perf_counter() - t_pack

            t_wait = time.perf_counter()
            if first_ev is not None:
                readers, _ = await asyncio.gather(
                    self._flow.wait_join(session_id, num_readers),
                    wait_device_event_async(first_ev),
                )
            else:
                readers = await self._flow.wait_join(session_id, num_readers)
            wait_s += time.perf_counter() - t_wait

            if windows:
                await self._flow.broadcast_ready(session_id, windows[0].window_id, readers)

            for w in windows[1:]:
                if w.window_id >= self.num_buffers:
                    t_wait = time.perf_counter()
                    await self._flow.wait_consumed(session_id, w.window_id - self.num_buffers, num_readers)
                    wait_s += time.perf_counter() - t_wait

                t_pack = time.perf_counter()
                nb, ev = self._pack_window(w, rank, group_iter, active_shards, last_window_for_shard)
                bytes_packed += nb
                if ev is not None:
                    await wait_device_event_async(ev)
                pack_s += time.perf_counter() - t_pack

                await self._flow.broadcast_ready(session_id, w.window_id, readers)

            # Drain final in-flight windows before returning so finalize() never frees live slabs.
            # All participating collective ExportGroups are already scheduled into advance_groups
            # by compile_stream_windows(); trailing empty non-collective groups need not be iterated
            # and generator cleanup runs via group_iter.close() in the finally block below.
            first_tail = max(0, len(windows) - self.num_buffers)
            t_wait = time.perf_counter()
            for wid in range(first_tail, len(windows)):
                await self._flow.wait_consumed(session_id, wid, num_readers)
            wait_s += time.perf_counter() - t_wait
        finally:
            try:
                close_fn = getattr(group_iter, "close", None)
                if close_fn is not None:
                    close_fn()
            finally:
                active_shards.clear()
                self._flow.clear_session(session_id)

        return {
            "windows": len(windows),
            "bytes_packed": bytes_packed,
            "pack_s": pack_s,
            "wait_s": wait_s,
            "sync_s": time.perf_counter() - t0,
        }

    def finalize(self) -> None:
        if self._p2p is not None:
            self._p2p.quiesce()
        if self.ephemeral_buffers:
            if self._buffers or self._mems:
                if self._p2p is not None and not getattr(self._p2p, "supports_reregister", True):
                    if not getattr(self, "_warned_ephemeral_unsupported", False):
                        self._warned_ephemeral_unsupported = True
                        logger.warning(
                            "sharded_p2p: ephemeral_buffers=True is ignored because transport %s does not support "
                            "buffer re-registration across persistent connections; keeping staging buffers allocated.",
                            type(self._p2p).__name__,
                        )
                else:
                    self._release_ring()
            platform = get_platform()
            if platform.is_available():
                platform.synchronize()
                platform.empty_cache()

    def close(self) -> None:
        try:
            self._release_ring()
        finally:
            if self._p2p is not None:
                self._p2p.close()
                self._p2p = None
            if self._flow is not None:
                self._flow.close()
                self._flow = None
