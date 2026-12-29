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
"""Double-buffered async embedding prefetcher for training workers (Path B-1)."""

from collections import deque
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass
import logging
import time
from typing import Any

from tensordict import NonTensorData
import torch

from verl.utils.distributed.device import get_device_name, get_torch_device, is_device_available

from .store import EmbeddingStore, LocalEmbeddingCache

logger = logging.getLogger(__name__)


def extract_microbatch_mm_embed_keys(micro_batch: Any) -> list[str]:
    """Return ordered ``mm_embed_key`` entries present in ``micro_batch['multi_modal_inputs']``."""
    raw_list = micro_batch.get("multi_modal_inputs", None)
    if raw_list is None:
        return []
    keys: list[str] = []
    for item in raw_list:
        item_dict = item.data if isinstance(item, NonTensorData) else item
        if not isinstance(item_dict, dict):
            continue
        k = item_dict.get("mm_embed_key")
        if k is not None:
            keys.append(str(k))
    return keys


@dataclass
class PrefetchStats:
    total_refs: int = 0
    unique_microbatch_keys: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    store_fetches: int = 0
    fallback_recomputes: int = 0
    bytes_fetched_from_store: int = 0
    h2d_unique_bytes: int = 0
    fetch_time_s: float = 0.0

    @property
    def dedup_ratio(self) -> float:
        return self.total_refs / max(1, self.unique_microbatch_keys)


class _DeviceStreamHelper:
    """Uniform async copy-stream wrapper across supported accelerators and CPU."""

    def __init__(self, device: torch.device):
        self.device = device
        self.kind = device.type
        self._device_mod = None
        self.copy_stream = None
        if self.kind != "cpu" and is_device_available() and self.kind == get_device_name():
            dev_mod = get_torch_device()
            if hasattr(dev_mod, "Stream") and hasattr(dev_mod, "Event"):
                self._device_mod = dev_mod
                self.copy_stream = dev_mod.Stream(device=device)

    def stream_context(self):
        if self.copy_stream is None or self._device_mod is None:
            return nullcontext()
        return self._device_mod.stream(self.copy_stream)

    def record_event(self):
        if self.copy_stream is None or self._device_mod is None:
            return None
        ev = self._device_mod.Event()
        ev.record(self.copy_stream)
        return ev

    def wait_event_on_current_stream(self, event) -> None:
        if event is None or self.copy_stream is None or self._device_mod is None:
            return
        self._device_mod.current_stream(self.device).wait_event(event)

    def record_stream_on_current(self, tensor: torch.Tensor) -> None:
        if self.copy_stream is None or self._device_mod is None or tensor.device.type == "cpu":
            return
        if hasattr(tensor, "record_stream"):
            tensor.record_stream(self._device_mod.current_stream(self.device))


class SharedEmbeddingPrefetcher:
    """Double-buffered micro-batch prefetcher resolving ``mm_embed_key`` from EmbeddingStore."""

    def __init__(
        self,
        micro_batches: list[Any],
        *,
        store: EmbeddingStore,
        local_cache: LocalEmbeddingCache,
        device: torch.device | str,
        prefetch_depth: int = 2,
        miss_fallback_fn: Callable[[list[str]], dict[str, torch.Tensor]] | None = None,
    ):
        self.micro_batches = micro_batches
        self.store = store
        self.local_cache = local_cache
        self.device = torch.device(device)
        self.prefetch_depth = max(1, int(prefetch_depth))
        self.miss_fallback_fn = miss_fallback_fn
        self._stream = _DeviceStreamHelper(self.device)
        self.stats = PrefetchStats()

    def _resolve_cpu_tensors(self, unique_keys: list[str]) -> dict[str, torch.Tensor]:
        resolved: dict[str, torch.Tensor] = {}
        missing: list[str] = []
        for k in unique_keys:
            cached = self.local_cache.get(k)
            if cached is not None:
                resolved[k] = cached
                self.stats.cache_hits += 1
            else:
                missing.append(k)
                self.stats.cache_misses += 1

        if missing:
            t0 = time.perf_counter()
            fetched = self.store.batch_get(missing)
            self.stats.fetch_time_s += time.perf_counter() - t0
            self.stats.store_fetches += 1
            for k, t in fetched.items():
                self.stats.bytes_fetched_from_store += int(t.numel() * t.element_size())
                self.local_cache.put(k, t)
                resolved[k] = t

            still_missing = [k for k in missing if k not in resolved]
            if still_missing:
                if self.miss_fallback_fn is None:
                    raise KeyError(
                        f"SharedEmbeddingPrefetcher cache miss for keys {still_missing} "
                        f"and no miss_fallback_fn configured."
                    )
                t1 = time.perf_counter()
                recovered = self.miss_fallback_fn(still_missing)
                self.stats.fetch_time_s += time.perf_counter() - t1
                self.stats.fallback_recomputes += len(recovered)
                for k, t in recovered.items():
                    self.store.put_if_absent(k, t)
                    self.local_cache.put(k, t)
                    resolved[k] = t
                final_missing = [k for k in still_missing if k not in resolved]
                if final_missing:
                    raise KeyError(f"SharedEmbeddingPrefetcher fallback failed for keys: {final_missing}")

        return resolved

    def _stage_microbatch(self, mb_idx: int) -> tuple[list[str], dict[str, torch.Tensor] | None, Any]:
        mb = self.micro_batches[mb_idx]
        ordered_keys = extract_microbatch_mm_embed_keys(mb)
        if not ordered_keys:
            return [], None, None

        unique_keys = list(dict.fromkeys(ordered_keys))
        self.stats.total_refs += len(ordered_keys)
        self.stats.unique_microbatch_keys += len(unique_keys)

        cpu_tensors = self._resolve_cpu_tensors(unique_keys)

        on_device: dict[str, torch.Tensor] = {}
        with self._stream.stream_context():
            for k in unique_keys:
                t_cpu = cpu_tensors[k]
                self.stats.h2d_unique_bytes += int(t_cpu.numel() * t_cpu.element_size())
                if self.device.type == "cpu":
                    on_device[k] = t_cpu
                else:
                    on_device[k] = t_cpu.to(device=self.device, non_blocking=True)
            event = self._stream.record_event()

        return ordered_keys, on_device, event

    def __iter__(self) -> Iterator[tuple[int, Any, torch.Tensor | None]]:
        n = len(self.micro_batches)
        if n == 0:
            return

        queue: deque[tuple[int, list[str], dict[str, torch.Tensor] | None, Any]] = deque()
        next_to_stage = 0

        while next_to_stage < min(n, self.prefetch_depth):
            ordered_keys, on_device, event = self._stage_microbatch(next_to_stage)
            queue.append((next_to_stage, ordered_keys, on_device, event))
            next_to_stage += 1

        while queue:
            mb_idx, ordered_keys, on_device, event = queue.popleft()
            if event is not None:
                self._stream.wait_event_on_current_stream(event)

            prefetched_embeds: torch.Tensor | None = None
            if ordered_keys and on_device is not None:
                for tensor in on_device.values():
                    self._stream.record_stream_on_current(tensor)
                if len(ordered_keys) == 1:
                    prefetched_embeds = on_device[ordered_keys[0]]
                else:
                    prefetched_embeds = torch.cat([on_device[k] for k in ordered_keys], dim=0)

            if next_to_stage < n:
                n_keys, n_dev, n_ev = self._stage_microbatch(next_to_stage)
                queue.append((next_to_stage, n_keys, n_dev, n_ev))
                next_to_stage += 1

            yield mb_idx, self.micro_batches[mb_idx], prefetched_embeds
            del prefetched_embeds, on_device
