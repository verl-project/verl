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
"""Deduplicated embedding store backends and worker-local LRU cache for Path B-1."""

from abc import ABC, abstractmethod
from collections import OrderedDict
import logging
import threading
from typing import Any

import torch

logger = logging.getLogger(__name__)

DEFAULT_EMBED_STORE_PARTITION = "shared_vision_embeds"
EMBED_FIELD_NAME = "image_embeds"


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def _extract_field_tensors(batch_td: Any, field: str, expected_count: int) -> list[torch.Tensor]:
    """Extract per-key 2D tensors from a TransferQueue TensorDict / NestedTensor / NonTensorStack."""
    col = batch_td[field]
    if isinstance(col, list):
        tensors = col
    elif hasattr(col, "tolist") and not isinstance(col, torch.Tensor):
        tensors = list(col)
    elif isinstance(col, torch.Tensor) and col.is_nested:
        tensors = list(col.unbind(0))
    elif isinstance(col, torch.Tensor):
        if expected_count == 1 and col.ndim == 2:
            tensors = [col]
        else:
            tensors = [col[i] for i in range(col.shape[0])]
    else:
        tensors = list(col)

    if len(tensors) != expected_count:
        raise RuntimeError(
            f"TransferQueueEmbeddingStore expected {expected_count} tensors for field {field!r}, "
            f"got {len(tensors)}"
        )
    return [t if isinstance(t, torch.Tensor) else torch.as_tensor(t) for t in tensors]


class LocalEmbeddingCache:
    """Thread-safe byte-bounded LRU cache living on each training worker process."""

    def __init__(self, max_bytes: int = 4 * 1024**3):
        self.max_bytes = max(0, int(max_bytes))
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, tuple[torch.Tensor, int]] = OrderedDict()
        self._current_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: str) -> torch.Tensor | None:
        if self.max_bytes <= 0:
            self.misses += 1
            return None
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._cache.move_to_end(key)
            self.hits += 1
            return entry[0]

    def put(self, key: str, tensor: torch.Tensor) -> None:
        if self.max_bytes <= 0:
            return
        nbytes = _tensor_nbytes(tensor)
        if nbytes > self.max_bytes:
            return
        with self._lock:
            if key in self._cache:
                _, old_bytes = self._cache.pop(key)
                self._current_bytes -= old_bytes
            while self._cache and self._current_bytes + nbytes > self.max_bytes:
                _, (_, ev_bytes) = self._cache.popitem(last=False)
                self._current_bytes -= ev_bytes
                self.evictions += 1
            self._cache[key] = (tensor, nbytes)
            self._current_bytes += nbytes

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._current_bytes = 0

    @property
    def current_bytes(self) -> int:
        with self._lock:
            return self._current_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)


class EmbeddingStore(ABC):
    @abstractmethod
    async def async_put_if_absent(self, key: str, embeds: torch.Tensor) -> bool: ...

    @abstractmethod
    def put_if_absent(self, key: str, embeds: torch.Tensor) -> bool: ...

    @abstractmethod
    def batch_get(self, keys: list[str]) -> dict[str, torch.Tensor]: ...

    @abstractmethod
    def clear(self, keys: list[str]) -> None: ...


class InMemoryEmbeddingStore(EmbeddingStore):
    """Thread-safe bounded-LRU in-memory EmbeddingStore for unit tests and local runs."""

    def __init__(self, max_bytes: int = 8 * 1024**3):
        self._lock = threading.Lock()
        self.max_bytes = max(1, int(max_bytes))
        self._entries: OrderedDict[str, tuple[torch.Tensor, int]] = OrderedDict()
        self._current_bytes = 0
        self.put_count = 0
        self.dedup_skip_count = 0
        self.get_calls = 0

    def put_if_absent(self, key: str, embeds: torch.Tensor) -> bool:
        cpu_t = embeds.detach().cpu().contiguous()
        nbytes = _tensor_nbytes(cpu_t)
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                self.dedup_skip_count += 1
                return False
            while self._entries and self._current_bytes + nbytes > self.max_bytes:
                _, (_, ev_bytes) = self._entries.popitem(last=False)
                self._current_bytes -= ev_bytes
            self._entries[key] = (cpu_t, nbytes)
            self._current_bytes += nbytes
            self.put_count += 1
            return True

    async def async_put_if_absent(self, key: str, embeds: torch.Tensor) -> bool:
        return self.put_if_absent(key, embeds)

    def batch_get(self, keys: list[str]) -> dict[str, torch.Tensor]:
        unique_keys = list(dict.fromkeys(keys))
        out: dict[str, torch.Tensor] = {}
        with self._lock:
            self.get_calls += 1
            for k in unique_keys:
                entry = self._entries.get(k)
                if entry is not None:
                    self._entries.move_to_end(k)
                    out[k] = entry[0]
        return out

    def clear(self, keys: list[str]) -> None:
        with self._lock:
            for k in keys:
                entry = self._entries.pop(k, None)
                if entry is not None:
                    self._current_bytes -= entry[1]

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


class TransferQueueEmbeddingStore(EmbeddingStore):
    """Deduplicated EmbeddingStore backed by verl V1 TransferQueue (SimpleStorage / MooncakeStore)."""

    def __init__(self, partition_id: str = DEFAULT_EMBED_STORE_PARTITION):
        self.partition_id = partition_id

    async def async_put_if_absent(self, key: str, embeds: torch.Tensor) -> bool:
        import transfer_queue as tq
        from tensordict import TensorDict

        try:
            existing = await tq.async_kv_exists(keys=key, partition_id=self.partition_id)
            if existing and EMBED_FIELD_NAME in (existing.get(key) or []):
                return False
        except Exception:
            pass

        cpu_t = embeds.detach().cpu().contiguous()
        fields = TensorDict({EMBED_FIELD_NAME: cpu_t.unsqueeze(0)}, batch_size=[1])
        try:
            await tq.async_kv_put(key=key, partition_id=self.partition_id, fields=fields)
            return True
        except Exception:
            try:
                existing = await tq.async_kv_exists(keys=key, partition_id=self.partition_id)
                if existing and EMBED_FIELD_NAME in (existing.get(key) or []):
                    return False
            except Exception:
                pass
            raise

    def put_if_absent(self, key: str, embeds: torch.Tensor) -> bool:
        import transfer_queue as tq
        from tensordict import TensorDict

        try:
            existing = tq.kv_exists(keys=key, partition_id=self.partition_id)
            if existing and EMBED_FIELD_NAME in (existing.get(key) or []):
                return False
        except Exception:
            pass

        cpu_t = embeds.detach().cpu().contiguous()
        fields = TensorDict({EMBED_FIELD_NAME: cpu_t.unsqueeze(0)}, batch_size=[1])
        try:
            tq.kv_put(key=key, partition_id=self.partition_id, fields=fields)
            return True
        except Exception:
            try:
                existing = tq.kv_exists(keys=key, partition_id=self.partition_id)
                if existing and EMBED_FIELD_NAME in (existing.get(key) or []):
                    return False
            except Exception:
                pass
            raise

    def batch_get(self, keys: list[str]) -> dict[str, torch.Tensor]:
        import transfer_queue as tq

        unique_keys = list(dict.fromkeys(keys))
        if not unique_keys:
            return {}

        try:
            existing = tq.kv_exists(keys=unique_keys, partition_id=self.partition_id)
            present_keys = [k for k in unique_keys if EMBED_FIELD_NAME in (existing.get(k) or [])]
        except Exception:
            present_keys = unique_keys

        if not present_keys:
            return {}

        td = tq.kv_batch_get(
            keys=present_keys,
            partition_id=self.partition_id,
            select_fields=EMBED_FIELD_NAME,
        )
        tensors = _extract_field_tensors(td, EMBED_FIELD_NAME, expected_count=len(present_keys))
        return dict(zip(present_keys, tensors, strict=True))

    def clear(self, keys: list[str]) -> None:
        import transfer_queue as tq

        unique_keys = list(dict.fromkeys(keys))
        if not unique_keys:
            return
        try:
            tq.kv_clear(keys=unique_keys, partition_id=self.partition_id)
        except Exception as exc:
            logger.debug("Ignored error clearing %d keys from partition %s: %s", len(unique_keys), self.partition_id, exc)
