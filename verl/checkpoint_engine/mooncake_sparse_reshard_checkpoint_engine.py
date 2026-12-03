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
"""Gather-free FSDP sparse publication with Mooncake runtime resharding."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncGenerator, Mapping
from math import prod
from typing import Any

import torch

from verl.checkpoint_engine.base import CheckpointEngine, CheckpointEngineRegistry
from verl.checkpoint_engine.mooncake_sparse_reshard import (
    StructuredSparsePublisher,
    pack_dense_records,
    pack_sparse_records,
)
from verl.checkpoint_engine.mooncake_sparse_reshard.store import create_store_and_transfer

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


@CheckpointEngineRegistry.register("mooncake_sparse_reshard")
class MooncakeSparseReshardCheckpointEngine(CheckpointEngine):
    """Publish one immutable rank-local object and let rollout ranks pull ranges."""

    support_publish_weights = True
    send_weights_takes_engine = True
    wire_format = "mooncake_sparse_control"

    def __init__(
        self,
        bucket_size: int,
        *,
        namespace: str,
        store_options: Mapping[str, Any],
        is_master: bool = False,
        tile_shape: tuple[int, int] | list[int] = (128, 64),
        pre_registered: bool = False,
        transport_staging: str = "cpu",
        sparse_threshold: float = 0.002,
    ) -> None:
        del bucket_size, is_master
        if not namespace:
            raise ValueError("mooncake_sparse_reshard requires a non-empty namespace")
        if len(tile_shape) != 2 or any(int(value) <= 0 for value in tile_shape):
            raise ValueError("tile_shape must contain two positive integers")
        self.namespace = str(namespace)
        self.store_options = dict(store_options)
        self.tile_shape = tuple(int(value) for value in tile_shape)
        self.pre_registered = bool(pre_registered)
        self.transport_staging = str(transport_staging)
        if self.transport_staging != "cpu":
            raise ValueError("transport_staging must be 'cpu'")
        if self.pre_registered:
            raise ValueError("pre_registered is not supported by the public Mooncake structured-object API")
        self.sparse_threshold = float(sparse_threshold)
        if not 0 <= self.sparse_threshold <= 1:
            raise ValueError("sparse_threshold must be between zero and one")
        self.is_trainer = False
        self.writer_rank = -1
        self.writer_world_size = 0
        # Explicit trainer steps are non-negative.  Keep step-less maintenance
        # updates in a disjoint negative namespace so validation/onload calls
        # cannot reuse an active training generation.
        self._fallback_generation = 0
        self._seeded = False
        self._layout_template = None
        self._record_boundary_indices = None
        self._store = None
        self._publisher = None
        self._published: tuple[int, int] | None = None

    def prepare(self) -> dict[str, Any]:
        return {}

    @classmethod
    def build_topology(
        cls,
        actor_wg_world_size: int,
        rollout_world_size: int,
        metadata: list[dict],
    ) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
        del metadata
        return (
            {
                "is_trainer": [True] * actor_wg_world_size,
                "writer_rank": list(range(actor_wg_world_size)),
                "writer_world_size": [actor_wg_world_size] * actor_wg_world_size,
            },
            {
                "is_trainer": [False] * rollout_world_size,
                "writer_rank": [-1] * rollout_world_size,
                "writer_world_size": [actor_wg_world_size] * rollout_world_size,
            },
        )

    def init_process_group(self, *, is_trainer: bool, writer_rank: int, writer_world_size: int) -> None:
        self.is_trainer = bool(is_trainer)
        self.writer_rank = int(writer_rank)
        self.writer_world_size = int(writer_world_size)

    def _generation(self, global_steps: int | None) -> int:
        if global_steps is not None:
            generation = int(global_steps)
            if generation < 0:
                raise ValueError("global_steps must be non-negative")
            return generation
        self._fallback_generation -= 1
        return self._fallback_generation

    def _ensure_publisher(self) -> StructuredSparsePublisher:
        if self._publisher is None:
            self._store, transfer = create_store_and_transfer(self.store_options)
            self._publisher = StructuredSparsePublisher(
                self._store,
                transfer,
                namespace=self.namespace,
                pre_registered=self.pre_registered,
                source_staging=self.transport_staging,
            )
        return self._publisher

    @torch.no_grad()
    async def send_weights(self, model_engine, global_steps: int | None = None) -> dict[str, Any]:
        if not self.is_trainer or self.writer_rank < 0:
            raise RuntimeError("only trainer ranks may publish sparse weight objects")
        if self._published is not None:
            raise RuntimeError("the previous sparse generation has not been finalized")
        total_started = time.perf_counter()
        generation = self._generation(global_steps)
        publisher = self._ensure_publisher()
        encode_started = time.perf_counter()
        is_bootstrap = not self._seeded
        export = (
            model_engine.get_per_tensor_dense_record_shard
            if is_bootstrap
            else model_engine.get_per_tensor_sparse_record_shard
        )
        records, _peft = export()
        owned_records = tuple(records)
        if not owned_records:
            encode_seconds = time.perf_counter() - encode_started
            publish_started = time.perf_counter()
            published = publisher.publish_empty(
                generation=generation,
                writer_rank=self.writer_rank,
                writer_world_size=self.writer_world_size,
            )
            publish_seconds = time.perf_counter() - publish_started
            self._published = (generation, self.writer_rank)
            baseline_started = time.perf_counter()
            try:
                if is_bootstrap:
                    model_engine.prime_sparse_record_snapshots()
                else:
                    model_engine.commit_sparse_record_snapshots(None)
            except Exception:
                publisher.release(generation=generation, writer_rank=self.writer_rank)
                self._published = None
                raise
            else:
                if is_bootstrap:
                    self._seeded = True
            baseline_seconds = time.perf_counter() - baseline_started
            changed_elements = 0
            payload_is_full = True
            sparse_changed_elements = 0
            fallback_to_dense = False
        elif is_bootstrap:
            packed = pack_dense_records(owned_records, rank=self._parallel_rank(), tile_shape=self.tile_shape)
            self._layout_template = (packed.sources, packed.layout)
            encode_seconds = time.perf_counter() - encode_started
            publish_started = time.perf_counter()
            published = publisher.publish(
                packed,
                generation=generation,
                writer_rank=self.writer_rank,
                writer_world_size=self.writer_world_size,
            )
            publish_seconds = time.perf_counter() - publish_started
            self._published = (generation, self.writer_rank)
            baseline_started = time.perf_counter()
            try:
                model_engine.prime_sparse_record_snapshots()
            except Exception:
                publisher.release(generation=generation, writer_rank=self.writer_rank)
                self._published = None
                raise
            else:
                self._seeded = True
            baseline_seconds = time.perf_counter() - baseline_started
            changed_elements = packed.changed_elements
            payload_is_full = bool(getattr(packed, "is_full", False))
            sparse_changed_elements = changed_elements
            fallback_to_dense = False
        else:
            sparse_packed = pack_sparse_records(
                owned_records,
                rank=self._parallel_rank(),
                tile_shape=self.tile_shape,
                layout_template=self._layout_template,
                record_boundary_indices=self._record_boundary_indices,
            )
            self._record_boundary_indices = sparse_packed.record_boundary_indices
            packed = sparse_packed
            sparse_changed_elements = sparse_packed.changed_elements
            owned_elements = sum(prod(source.local_shape) for source in sparse_packed.sources)
            fallback_to_dense = sparse_changed_elements > self.sparse_threshold * owned_elements
            if fallback_to_dense:
                dense_records, _peft = model_engine.get_per_tensor_dense_record_shard()
                packed = pack_dense_records(
                    dense_records,
                    rank=self._parallel_rank(),
                    tile_shape=self.tile_shape,
                    layout_template=self._layout_template,
                )
            encode_seconds = time.perf_counter() - encode_started
            publish_started = time.perf_counter()
            published = publisher.publish(
                packed,
                generation=generation,
                writer_rank=self.writer_rank,
                writer_world_size=self.writer_world_size,
            )
            publish_seconds = time.perf_counter() - publish_started
            self._published = (generation, self.writer_rank)
            baseline_started = time.perf_counter()
            try:
                model_engine.commit_sparse_record_snapshots(sparse_packed)
            except Exception:
                publisher.release(generation=generation, writer_rank=self.writer_rank)
                self._published = None
                raise
            baseline_seconds = time.perf_counter() - baseline_started
            changed_elements = packed.changed_elements
            payload_is_full = bool(getattr(packed, "is_full", False))
        prefix = f"mooncake_sparse_reshard/writer_{self.writer_rank}"
        metrics = {
            "generation": generation,
            "writer_rank": self.writer_rank,
            "changed_elements": changed_elements,
            "payload_bytes": published.payload_bytes,
            "is_full": payload_is_full,
            "sparse_changed_elements": sparse_changed_elements,
            "fallback_to_dense": fallback_to_dense,
            f"{prefix}/encode_seconds": encode_seconds,
            f"{prefix}/publish_seconds": publish_seconds,
            f"{prefix}/baseline_seconds": baseline_seconds,
            f"{prefix}/total_seconds": time.perf_counter() - total_started,
            f"{prefix}/changed_elements": changed_elements,
            f"{prefix}/sparse_changed_elements": sparse_changed_elements,
            f"{prefix}/payload_bytes": published.payload_bytes,
            f"{prefix}/fallback_to_dense": int(fallback_to_dense),
        }
        logger.info("Mooncake sparse publish metrics: %s", metrics)
        return metrics

    def _parallel_rank(self):
        from mooncake.reshard.weight import ParallelRank

        return ParallelRank(dp=self.writer_rank)

    async def receive_weights(self, global_steps: int | None = None) -> AsyncGenerator[dict[str, Any], None]:
        if self.is_trainer:
            raise RuntimeError("trainer ranks may not consume sparse weight objects")
        yield {
            "generation": self._generation(global_steps),
            "writer_world_size": self.writer_world_size,
            "namespace": self.namespace,
            "store_options": self.store_options,
            "destination_staging": self.transport_staging,
        }

    def finalize(self) -> None:
        if self.is_trainer and self._published is not None and self._publisher is not None:
            generation, writer_rank = self._published
            self._publisher.release(generation=generation, writer_rank=writer_rank)
            self._published = None

    def abandon_failed_generation(self) -> None:
        """Release a generation the rollout did not commit and force a full republish."""

        if not self.is_trainer:
            return
        self.finalize()
        self._seeded = False
        self._layout_template = None
        self._record_boundary_indices = None


__all__ = ["MooncakeSparseReshardCheckpointEngine"]
