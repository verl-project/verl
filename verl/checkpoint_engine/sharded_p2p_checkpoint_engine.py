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
"""Unified one-sided READ ``sharded_p2p`` checkpoint engine."""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import AsyncGenerator, Sequence
from typing import Any, Optional

import torch

from verl.workers.engine.hf_shard import ExportGroup

from .base import CheckpointEngine, CheckpointEngineRegistry
from .sharded_p2p.installer import BoxSource, WeightInstaller
from .sharded_p2p.layout import SlabLayout, StreamWindow, compile_stream_windows, slice_windows_for_rank
from .sharded_p2p.publisher import StreamPublisher
from .sharded_p2p.puller import StreamPuller
from .sharded_p2p.transport import PUBLISH_MODES, reject_legacy_write_kwargs, resolve_staging_device
from .sharded_p2p.wire import (
    ShardedP2PTargetMeta,
    compress_stream_plan_wire,
    stream_plan_from_wire,
    stream_plan_to_wire,
)

__all__ = ["ShardedP2PCheckpointEngine"]


@CheckpointEngineRegistry.register("sharded_p2p")
class ShardedP2PCheckpointEngine(CheckpointEngine):
    """Unified one-sided READ ``sharded_p2p`` checkpoint engine.

    Trainers act as P2P targets exposing canonical slabs; rollout workers act as P2P initiators
    issuing ``P2PEngine.read_ranges`` into bounded staging buffers. Controlled by
    ``publish_mode="stream"`` (coupled streaming ring, default). Async host-buffered
    ``publish_mode="snapshot"`` will be added in a follow-up PR.
    """

    send_weights_takes_engine: bool = True

    def __init__(
        self,
        bucket_size: int,
        is_master: bool = False,
        *,
        publish_mode: str = "stream",
        layout_mode: str = "canonical",
        device: str = "auto",
        p2p_backend: str = "auto",
        num_buffers: int = 2,
        recv_buffers: int = 2,
        ephemeral_buffers: bool = False,
        timeout: float = 300.0,
        max_concurrent_reads: int = 0,
        dp_replica_rank: Optional[int] = None,
        box_source: Optional[str] = None,
        **p2p_options: Any,
    ) -> None:
        reject_legacy_write_kwargs(p2p_options)
        if publish_mode not in PUBLISH_MODES:
            raise ValueError(f"Unknown sharded_p2p publish_mode {publish_mode!r}, expected {PUBLISH_MODES}")
        if publish_mode == "snapshot":
            raise NotImplementedError("sharded_p2p publish_mode='snapshot' is not yet implemented")

        self.bucket_size = int(bucket_size)
        self.is_master = bool(is_master)
        self.publish_mode = publish_mode
        self.layout_mode = layout_mode
        self._raw_device = device
        self.device = resolve_staging_device(device, publish_mode=publish_mode)
        self.p2p_backend = p2p_backend
        self.num_buffers = int(num_buffers)
        self.recv_buffers = int(recv_buffers)
        self.ephemeral_buffers = bool(ephemeral_buffers)
        self.timeout = float(timeout)
        self.max_concurrent_reads = max(int(max_concurrent_reads), 0)
        self.dp_replica_rank = None if dp_replica_rank is None else int(dp_replica_rank)
        self.box_source = box_source
        nested_p2p_opts = p2p_options.pop("p2p_options", None)
        self.p2p_options = dict(p2p_options)
        if isinstance(nested_p2p_opts, dict):
            self.p2p_options.update(nested_p2p_opts)

        self._role: str = "trainer"
        self._rank: int = 0
        self._num_readers: int = 0
        self._windows: tuple[StreamWindow, ...] = ()
        self._plan_id: Optional[str] = None
        self._publisher: Optional[StreamPublisher] = None
        self._puller: Optional[StreamPuller] = None
        self._sync_counter: int = 0

    def _ensure_publisher(self) -> StreamPublisher:
        if self._publisher is None:
            self._publisher = StreamPublisher(
                bucket_size=self.bucket_size,
                num_buffers=self.num_buffers,
                device=self._raw_device,
                p2p_backend=self.p2p_backend,
                ephemeral_buffers=self.ephemeral_buffers,
                timeout=self.timeout,
                p2p_options=self.p2p_options,
            )
        return self._publisher

    def _ensure_puller(self) -> StreamPuller:
        if self._puller is None:
            self._puller = StreamPuller(
                bucket_size=self.bucket_size,
                reader_index=self._rank,
                device=self._raw_device,
                p2p_backend=self.p2p_backend,
                recv_buffers=self.recv_buffers,
                ephemeral_buffers=self.ephemeral_buffers,
                timeout=self.timeout,
                max_concurrent_reads=self.max_concurrent_reads,
                p2p_options=self.p2p_options,
            )
        return self._puller

    def prepare(self, rank: Optional[int] = None, role: str = "trainer") -> Any:
        """Prepare trainer target (or rollout initiator for ``CheckpointEngineWorker`` path)."""
        self._role = role
        if rank is not None:
            self._rank = int(rank)
        elif torch.distributed.is_initialized():
            self._rank = int(torch.distributed.get_rank())
        if role == "rollout":
            return self._ensure_puller().prepare()
        meta = self._ensure_publisher().prepare(rank=self._rank)
        return dataclasses.replace(meta, cached_plan_id=self._plan_id, dp_replica_rank=self.dp_replica_rank)

    def init_process_group(
        self,
        *,
        rank: int,
        world_size: int,
        role: str = "trainer",
        num_trainers: int = 1,
        num_readers: int = 0,
        windows: Optional[Sequence[StreamWindow]] = None,
        target_metas: Optional[Sequence[ShardedP2PTargetMeta | dict[str, Any]]] = None,
        stream_plan: Optional[dict[str, Any]] = None,
        plan_id: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self._role = role
        self._rank = int(rank)
        self._num_readers = int(num_readers)
        if role == "trainer":
            if windows is not None:
                self._windows = tuple(windows)
                self._plan_id = plan_id
            elif plan_id is not None:
                if self._plan_id != plan_id:
                    raise RuntimeError(
                        f"ShardedP2PCheckpointEngine(rank={self._rank}): init omitted windows for "
                        f"plan_id={plan_id!r}, but cached plan_id is {self._plan_id!r}"
                    )
        else:
            puller = self._ensure_puller()
            parsed_targets = [
                t if isinstance(t, ShardedP2PTargetMeta) else ShardedP2PTargetMeta.from_wire_dict(t)
                for t in (target_metas or ())
            ]
            resolved_plan_id = plan_id
            if resolved_plan_id is None and isinstance(stream_plan, dict) and "plan_id" in stream_plan:
                resolved_plan_id = str(stream_plan["plan_id"])
            if windows is not None:
                parsed_windows: Optional[list[tuple[int, tuple[SlabLayout, ...]]]] = [
                    (w.window_id, w.layouts) for w in windows
                ]
            elif stream_plan is not None:
                parsed_windows = stream_plan_from_wire(stream_plan)
            elif resolved_plan_id is not None:
                parsed_windows = None
            else:
                parsed_windows = []
            puller.connect_targets(
                parsed_targets,
                parsed_windows,
                reader_index=max(int(rank) - int(num_trainers), 0),
                num_readers=int(num_readers) if int(num_readers) > 0 else None,
                plan_id=resolved_plan_id,
            )

    @classmethod
    def compile_plan(
        cls,
        all_rank_groups: Sequence[Sequence[ExportGroup]],
        *,
        bucket_size: int,
        layout_mode: str = "canonical",
    ) -> tuple[StreamWindow, ...]:
        """Compile global lockstep :class:`StreamWindow`s from all trainers' cold ``ExportGroup``s."""
        return compile_stream_windows(all_rank_groups, bucket_size=int(bucket_size), mode=layout_mode)

    @classmethod
    def build_topology(
        cls,
        trainer_world_size: int,
        rollout_world_size: int,
        metadata: list[Any],
        *,
        windows: Optional[Sequence[StreamWindow]] = None,
    ) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
        """Build actor and rollout ``init_process_group`` kwargs for ``CheckpointEngineWorker`` path."""
        world_size = trainer_world_size + rollout_world_size
        target_metas = list(metadata[:trainer_world_size])
        wire_targets = [m.to_wire_dict() if isinstance(m, ShardedP2PTargetMeta) else m for m in target_metas]
        plan_id, wire_plan = compress_stream_plan_wire(stream_plan_to_wire(windows or ()))
        per_rank_windows = (
            [slice_windows_for_rank(windows, r) for r in range(trainer_world_size)]
            if windows
            else [() for _ in range(trainer_world_size)]
        )
        actor_kwargs: dict[str, list[Any]] = {
            "rank": list(range(trainer_world_size)),
            "world_size": [world_size] * trainer_world_size,
            "role": ["trainer"] * trainer_world_size,
            "num_trainers": [trainer_world_size] * trainer_world_size,
            "num_readers": [rollout_world_size] * trainer_world_size,
            "windows": per_rank_windows,
            "plan_id": [plan_id] * trainer_world_size,
        }
        rollout_kwargs: dict[str, list[Any]] = {
            "rank": list(range(trainer_world_size, world_size)),
            "world_size": [world_size] * rollout_world_size,
            "role": ["rollout"] * rollout_world_size,
            "num_trainers": [trainer_world_size] * rollout_world_size,
            "num_readers": [rollout_world_size] * rollout_world_size,
            "target_metas": [wire_targets] * rollout_world_size,
            "stream_plan": [wire_plan] * rollout_world_size,
            "plan_id": [plan_id] * rollout_world_size,
        }
        return actor_kwargs, rollout_kwargs

    def _next_session_id(self, global_steps: Optional[int]) -> int:
        if global_steps is not None:
            step = int(global_steps)
            self._sync_counter = max(self._sync_counter, step)
            return step
        self._sync_counter += 1
        return self._sync_counter

    async def send_weights(
        self,
        weights: Any,
        global_steps: Optional[int] = None,
    ) -> dict[str, Any]:
        """Stream trainer shards from ``weights.get_hf_shard_source()`` through the bounded ring."""
        source = weights.get_hf_shard_source() if hasattr(weights, "get_hf_shard_source") else weights
        publisher = self._ensure_publisher()
        session_id = self._next_session_id(global_steps)
        return await publisher.publish_stream(
            source=source,
            windows=self._windows,
            rank=self._rank,
            session_id=session_id,
            num_readers=self._num_readers,
        )

    async def receive_weights(
        self,
        global_steps: Optional[int] = None,
    ) -> AsyncGenerator[tuple[str, torch.Tensor], None]:
        """Fallback async generator for ``CheckpointEngineWorker`` (non-direct rollout backends)."""
        puller = self._ensure_puller()
        session_id = self._next_session_id(global_steps)
        queue: asyncio.Queue[Optional[list[tuple[str, torch.Tensor]]]] = asyncio.Queue()
        err: list[BaseException] = []

        def _on_fallback(batch: list[tuple[str, torch.Tensor]]) -> None:
            queue.put_nowait(batch)

        async def _drain_consumer() -> None:
            await queue.join()

        box_source = BoxSource()
        installer = WeightInstaller(box_source, device=self.device, on_fallback=_on_fallback)

        async def _run() -> None:
            try:
                await puller.pull_stream(
                    session_id=session_id,
                    installer=installer,
                    box_source=box_source,
                    deterministic_order=True,
                    on_batch_installed=_drain_consumer,
                )
            except BaseException as exc:  # noqa: BLE001
                err.append(exc)
            finally:
                await queue.put(None)

        task = asyncio.create_task(_run())
        try:
            while True:
                batch = await queue.get()
                if batch is None:
                    queue.task_done()
                    break
                try:
                    for item in batch:
                        yield item
                finally:
                    queue.task_done()
            await task
            if err:
                raise err[0]
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def get_weights(self):
        raise NotImplementedError("Use receive_weights() or ShardedP2PWeightReceiver.apply() instead")

    def finalize(self) -> None:
        if self._publisher is not None:
            self._publisher.finalize()
        if self._puller is not None:
            self._puller.finalize()

    def close(self) -> None:
        if self._publisher is not None:
            self._publisher.close()
            self._publisher = None
        if self._puller is not None:
            self._puller.close()
            self._puller = None
