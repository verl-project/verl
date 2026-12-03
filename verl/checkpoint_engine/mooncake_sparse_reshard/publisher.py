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
"""Publish immutable sparse generations through Mooncake structured objects."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import torch

from .codec import PackedDenseGeneration, PackedSparseGeneration


def _namespace_token(value: str) -> str:
    """Return a collision-resistant key token for the original namespace."""

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sparse_generation_keys(namespace: str, generation: int, writer_rank: int) -> tuple[str, str]:
    suffix = f"{_namespace_token(namespace)}_g{int(generation)}_r{int(writer_rank)}"
    return f"verl_sparse_object_{suffix}", f"verl_sparse_manifest_{suffix}"


def sparse_layout_key(namespace: str, writer_rank: int, digest: str) -> str:
    return f"verl_sparse_layout_{_namespace_token(namespace)}_r{int(writer_rank)}_{digest}"


@dataclass(frozen=True)
class PublishedSparseGeneration:
    generation: int
    writer_rank: int
    manifest_slot: str
    manifest_key: str
    layout_key: str
    layout_digest: str
    payload_bytes: int


def _public_cpu_member(tensor: torch.Tensor) -> tuple[torch.Tensor, Any]:
    """Return a CPU uint8 view with the same bytes as tensor.

    Public structured-object publication encodes a torch.Tensor with a
    serialization header. Range reads address raw member bytes, so the
    published buffer is a contiguous uint8 array. The returned tensor owns
    that storage and must stay alive until put returns.
    """

    cpu = tensor.detach()
    if cpu.device.type != "cpu":
        cpu = cpu.to(device="cpu")
    cpu = cpu.contiguous()
    return cpu, cpu.view(torch.uint8).numpy()


class StructuredSparsePublisher:
    """Publish one writer rank without collectives or destination knowledge."""

    def __init__(
        self,
        store: Any,
        transfer: Any,
        *,
        namespace: str,
        pre_registered: bool = False,
        source_staging: str = "direct",
    ) -> None:
        self.store = store
        self.transfer = transfer
        self.namespace = namespace
        self.pre_registered = bool(pre_registered)
        self.source_staging = str(source_staging)
        if self.source_staging not in {"direct", "cpu"}:
            raise ValueError("source_staging must be either 'direct' or 'cpu'")
        if self.pre_registered:
            raise ValueError("pre_registered source descriptors are not part of the public structured-object API")
        self._published_layouts: set[tuple[int, str]] = set()
        self._layout_encodings: dict[tuple[int, str, int], tuple[Any, str, bytes]] = {}
        self._references: dict[tuple[int, int], Any] = {}

    def _layout_bytes(self, packed: PackedSparseGeneration | PackedDenseGeneration) -> tuple[str, bytes]:
        cache_key = (
            id(packed.layout),
            packed.value_dtype,
            packed.current_values.element_size(),
        )
        cached = self._layout_encodings.get(cache_key)
        if cached is not None:
            return cached[1], cached[2]
        payload = {
            "layout": packed.layout.to_dict(),
            "dtype": packed.value_dtype,
            "itemsize": packed.current_values.element_size(),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        result = hashlib.sha256(encoded).hexdigest(), encoded
        self._layout_encodings[cache_key] = (packed.layout, *result)
        return result

    def _publish_layout(self, writer_rank: int, digest: str, encoded: bytes) -> str:
        key = sparse_layout_key(self.namespace, writer_rank, digest)
        identity = (int(writer_rank), digest)
        if identity in self._published_layouts:
            return key
        exists = getattr(self.store, "is_exist", None)
        if not callable(exists) or exists(key) != 1:
            result = self.store.put(key, encoded)
            if result not in (None, 0):
                raise RuntimeError(f"Mooncake layout publish failed with status {result}")
        self._published_layouts.add(identity)
        return key

    def publish_empty(
        self,
        *,
        generation: int,
        writer_rank: int,
        writer_world_size: int,
    ) -> PublishedSparseGeneration:
        """Publish a no-op generation for a rank that owns no tensors."""

        from mooncake.structured_object_store import StructuredObjectPayload

        identity = (int(generation), int(writer_rank))
        if identity in self._references:
            raise RuntimeError(f"sparse generation {identity} is still published")
        payload = StructuredObjectPayload(
            metadata={
                "generation": int(generation),
                "writer_rank": int(writer_rank),
                "writer_world_size": int(writer_world_size),
                "layout_key": "",
                "layout_digest": "",
                "value_dtype": "uint8",
                "changed_elements": 0,
                "payload_bytes": 0,
                "is_full": True,
                "empty_writer": True,
            },
            buffers={},
        )
        partition, manifest_slot = sparse_generation_keys(self.namespace, generation, writer_rank)
        reference = self.transfer.put_structured_object(payload, partition=partition)
        manifest_key = getattr(reference, "manifest_key", None)
        if not manifest_key:
            self.transfer.remove_bundle(reference)
            raise RuntimeError("Mooncake returned no manifest key for an empty sparse generation")
        try:
            result = self.store.put(manifest_slot, str(manifest_key).encode())
            if result not in (None, 0):
                raise RuntimeError(f"Mooncake manifest publish failed with status {result}")
        except Exception:
            self.store.remove(manifest_slot, True)
            self.transfer.remove_bundle(reference)
            raise
        self._references[identity] = reference
        return PublishedSparseGeneration(
            generation=int(generation),
            writer_rank=int(writer_rank),
            manifest_slot=manifest_slot,
            manifest_key=str(manifest_key),
            layout_key="",
            layout_digest="",
            payload_bytes=0,
        )

    def publish(
        self,
        packed: PackedSparseGeneration | PackedDenseGeneration,
        *,
        generation: int,
        writer_rank: int,
        writer_world_size: int,
    ) -> PublishedSparseGeneration:
        """Fence producer work, publish payload, then publish the manifest slot."""

        from mooncake.structured_object_store import StructuredObjectPayload

        identity = (int(generation), int(writer_rank))
        if identity in self._references:
            raise RuntimeError(f"sparse generation {identity} is still published")
        digest, encoded_layout = self._layout_bytes(packed)
        layout_key = self._publish_layout(writer_rank, digest, encoded_layout)
        members = packed.members()
        for tensor in members.values():
            if tensor.device.type == "cuda":
                torch.cuda.current_stream(tensor.device).synchronize()
        # retained_members keeps the uint8 storage alive until put returns.
        retained_members = []
        buffers = {}
        for name, tensor in members.items():
            owner, raw = _public_cpu_member(tensor)
            retained_members.append(owner)
            buffers[name] = raw
        payload_bytes = sum(int(buffer.nbytes) for buffer in buffers.values())
        payload = StructuredObjectPayload(
            metadata={
                "generation": int(generation),
                "writer_rank": int(writer_rank),
                "writer_world_size": int(writer_world_size),
                "layout_key": layout_key,
                "layout_digest": digest,
                "value_dtype": packed.value_dtype,
                "changed_elements": packed.changed_elements,
                "payload_bytes": payload_bytes,
                "is_full": bool(getattr(packed, "is_full", False)),
            },
            buffers=buffers,
        )
        partition, manifest_slot = sparse_generation_keys(self.namespace, generation, writer_rank)
        reference = self.transfer.put_structured_object(payload, partition=partition)
        manifest_key = getattr(reference, "manifest_key", None)
        if not manifest_key:
            self.transfer.remove_bundle(reference)
            raise RuntimeError("Mooncake returned no manifest key for sparse generation")
        try:
            result = self.store.put(manifest_slot, str(manifest_key).encode())
            if result not in (None, 0):
                raise RuntimeError(f"Mooncake manifest publish failed with status {result}")
        except Exception:
            self.store.remove(manifest_slot, True)
            self.transfer.remove_bundle(reference)
            raise
        self._references[identity] = reference
        return PublishedSparseGeneration(
            generation=int(generation),
            writer_rank=int(writer_rank),
            manifest_slot=manifest_slot,
            manifest_key=str(manifest_key),
            layout_key=layout_key,
            layout_digest=digest,
            payload_bytes=payload_bytes,
        )

    def release(self, *, generation: int, writer_rank: int) -> None:
        """Release one generation after every rollout reader has acknowledged it."""

        identity = (int(generation), int(writer_rank))
        reference = self._references.get(identity)
        _partition, manifest_slot = sparse_generation_keys(self.namespace, *identity)
        status = self.store.remove(manifest_slot, True)
        if status not in (None, 0, -704, -706):
            raise RuntimeError(f"Mooncake manifest cleanup failed with status {status}")
        if reference is not None:
            self.transfer.remove_bundle(reference)
            self._references.pop(identity, None)
