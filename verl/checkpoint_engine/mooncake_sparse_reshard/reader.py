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
"""Placement-aware ranged reads and exact sparse writes for live vLLM weights."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Mapping

import torch

from .codec import COORDINATES_MEMBER, TILE_OFFSETS_MEMBER, VALUES_MEMBER
from .layout import plan_tiled_coo_for_targets, target_box_from_view
from .publisher import sparse_generation_keys
from .vllm_geometry import TargetView, build_target_views


@dataclass(frozen=True)
class SparseReadResult:
    generation: int
    writer_rank: int
    changed_elements: int
    selected_elements: int
    payload_bytes: int
    manifest_seconds: float
    planning_seconds: float
    fetch_seconds: float
    apply_seconds: float
    synchronize_seconds: float
    total_seconds: float


@dataclass(frozen=True)
class SparseReadBatchResult:
    results: tuple[SparseReadResult, ...]
    manifest_seconds: float
    apply_seconds: float
    synchronize_seconds: float
    total_seconds: float


@dataclass
class _FetchedRead:
    generation: int
    writer_rank: int
    changed_elements: int
    payload_bytes: int
    manifest_seconds: float
    planning_seconds: float
    fetch_seconds: float
    total_seconds: float
    plan: Any = None
    targets: Mapping[str, TargetView] | None = None
    device: torch.device | None = None
    is_full: bool = False
    fragments: tuple[Any, ...] = ()
    bound: Any = None
    coordinates: torch.Tensor | None = None
    values: torch.Tensor | None = None


def _torch_dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unsupported sparse value dtype: {name}")
    return dtype


def _decode_key(value: Any, label: str) -> str:
    if isinstance(value, bytes):
        value = value.decode()
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must resolve to a non-empty string")
    return value


def _compact_stream(tensor: torch.Tensor, bound: Any) -> torch.Tensor:
    """Reference helper used by tests and local non-transport callers."""

    parts = [tensor.narrow(0, item.source_entry, item.count) for item in bound.payload_ranges]
    if not parts:
        return tensor.new_empty((0,))
    return torch.cat(parts)


def apply_compact_sparse(
    read_plan: Any,
    bound: Any,
    coordinates: torch.Tensor,
    values: torch.Tensor,
    targets: Mapping[str, TargetView],
) -> int:
    """Apply exact current values selected by a bound tiled-COO read plan.

    Tile runs may include boundary entries outside the exact target box.  The
    reader filters those entries after the ranged read, then writes through the
    live physical target view.  No subtraction, conversion, or reconstruction
    is performed.
    """

    if coordinates.dtype != torch.int32:
        raise ValueError("sparse coordinates must be int32")
    if coordinates.numel() != values.numel() or coordinates.numel() != bound.entry_count:
        raise ValueError("compact sparse streams differ from the bound read plan")

    groups: dict[int, tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]] = {}
    applied = _collect_compact_sparse(read_plan, bound, coordinates, values, targets, groups)
    _apply_sparse_groups(groups)
    return applied


def _collect_compact_sparse(
    read_plan: Any,
    bound: Any,
    coordinates: torch.Tensor,
    values: torch.Tensor,
    targets: Mapping[str, TargetView],
    groups: dict[int, tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]],
) -> int:
    """Decode tile runs and group writes by physical parameter owner."""

    applied = 0
    for run_index, run in enumerate(read_plan.tile_runs):
        count = int(bound.counts[run_index])
        if not count:
            continue
        target_id = str(run.target.placement_fragment_id)
        view = targets.get(target_id)
        if view is None:
            raise KeyError(f"no live target view for placement fragment {target_id}")
        target = view.tensor
        if target.dtype != values.dtype:
            raise ValueError(
                f"{run.record.tensor_id}: target dtype {target.dtype} differs from sparse values {values.dtype}"
            )

        start = int(bound.compact_entries[run_index])
        local = coordinates.narrow(0, start, count).to(torch.int64)
        selected_values = values.narrow(0, start, count)
        columns = int(run.record.local_shape[1])
        source_row = torch.div(local, columns, rounding_mode="floor")
        source_column = local - source_row * columns
        global_row = source_row + int(run.record.global_offset[0])
        global_column = source_column + int(run.record.global_offset[1])
        target_row = global_row - int(run.target.global_offset[0])
        target_column = global_column - int(run.target.global_offset[1])
        mask = (
            (target_row >= 0)
            & (target_row < int(run.target.local_shape[0]))
            & (target_column >= 0)
            & (target_column < int(run.target.local_shape[1]))
        )
        target_row = target_row[mask]
        target_column = target_column[mask]
        selected_values = selected_values[mask]
        owner = view.physical
        if target.dim() == 1:
            valid = (target_column == 0).all()
            if target_column.device.type == "cuda":
                torch._assert_async(valid, "rank-one target received a non-zero normalized column")
            elif not bool(valid):
                raise ValueError("rank-one target received a non-zero normalized column")
            owner_index = target_row + int(view.element_offset)
        elif target.dim() == 2:
            owner_index = target_row * int(target.stride(0)) + target_column + int(view.element_offset)
        else:
            raise ValueError("sparse target view must have rank one or two")
        key = id(owner)
        group = groups.get(key)
        if group is None:
            group = (owner, [], [])
            groups[key] = group
        group[1].append(owner_index)
        group[2].append(selected_values)
        applied += int(selected_values.numel())
    return applied


def _apply_sparse_groups(
    groups: Mapping[int, tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]],
) -> None:
    """Issue one exact index copy per live physical parameter."""

    for owner, index_parts, value_parts in groups.values():
        if not index_parts:
            continue
        indices = index_parts[0] if len(index_parts) == 1 else torch.cat(index_parts)
        values = value_parts[0] if len(value_parts) == 1 else torch.cat(value_parts)
        owner.view(-1).index_copy_(0, indices, values)


def _dense_fragment_fields(fragment):
    """Normalize a public dense fragment or a legacy tuple."""

    if isinstance(fragment, tuple | list):
        return tuple(fragment)
    return (
        fragment.source_byte_offset,
        fragment.source_byte_count,
        fragment.row_count,
        fragment.source_row_elements,
        fragment.target_fragment_id,
        fragment.target_row_offset,
        fragment.target_column_offset,
        fragment.source_column_offset,
        fragment.column_count,
    )


def apply_compact_dense(
    fragments: tuple[Any, ...],
    values: torch.Tensor,
    targets: Mapping[str, TargetView],
) -> int:
    """Apply compact dense bootstrap fragments to live target views."""

    # A dense writer can own the full model. Keep the fetched rows on their
    # staging device and move only a bounded slice to the target at a time.
    copy_budget_bytes = 32 * 1024 * 1024
    pending: list[tuple[torch.Tensor, torch.Tensor]] = []
    offset = 0
    applied = 0

    for fragment in fragments:
        _source_byte, nbytes, rows, columns, target_id, row, column, first, width = _dense_fragment_fields(fragment)
        elements = nbytes // values.element_size()
        source = values.narrow(0, offset, elements).view(rows, columns)
        view = targets.get(str(target_id))
        if view is None:
            raise KeyError(f"no live target view for placement fragment {target_id}")
        target = view.tensor
        if target.dtype != values.dtype:
            raise ValueError(f"dense target dtype {target.dtype} differs from source dtype {values.dtype}")
        patch = source[:, first : first + width]
        if target.dim() == 1:
            if column != 0 or width != 1:
                raise ValueError("rank-one dense target has invalid normalized columns")
            destination = target.narrow(0, row, rows)
            patch = patch.reshape(-1)
        elif target.dim() == 2:
            destination = target.narrow(0, row, rows).narrow(1, column, width)
        else:
            raise ValueError("dense target view must have rank one or two")
        pending.append((destination, patch))
        offset += elements
        applied += int(patch.numel())
    if offset != values.numel():
        raise ValueError("dense staging stream differs from its bound fragments")

    destinations: list[torch.Tensor] = []
    sources: list[torch.Tensor] = []
    pending_bytes = 0

    def flush() -> None:
        nonlocal pending_bytes
        if not destinations:
            return
        torch._foreach_copy_(
            [target.view(torch.uint8) for target in destinations],
            [source.view(torch.uint8) for source in sources],
        )
        destinations.clear()
        sources.clear()
        pending_bytes = 0

    for destination, patch in pending:
        if patch.device != destination.device:
            patch = patch.to(device=destination.device)
        destinations.append(destination)
        sources.append(patch)
        pending_bytes += int(patch.nbytes)
        if pending_bytes >= copy_budget_bytes:
            flush()
    flush()
    return applied


class StructuredSparseReader:
    """Read only this rollout rank's sparse ranges and update its live model."""

    def __init__(
        self,
        store: Any,
        transfer: Any,
        *,
        namespace: str,
        reader_rank: Any,
        destination_staging: str = "direct",
        manifest_timeout: float = 300.0,
        manifest_poll_seconds: float = 0.002,
    ) -> None:
        self.store = store
        self.transfer = transfer
        self.namespace = namespace
        self.reader_rank = reader_rank
        self.destination_staging = str(destination_staging)
        if self.destination_staging not in {"direct", "cpu"}:
            raise ValueError("destination_staging must be either 'direct' or 'cpu'")
        self.manifest_timeout = float(manifest_timeout)
        self.manifest_poll_seconds = float(manifest_poll_seconds)
        if self.manifest_timeout <= 0 or self.manifest_poll_seconds <= 0:
            raise ValueError("sparse manifest polling settings are invalid")
        self._model: torch.nn.Module | None = None
        self._views: dict[str, TargetView] = {}
        self._layouts: dict[str, Any] = {}
        self._plans: dict[tuple[str, tuple[Any, ...]], Any] = {}
        self._bindings: dict[str, tuple[Any, dict[str, TargetView]]] = {}
        self._cache_lock = threading.Lock()
        self._staging_lock = threading.Lock()
        self._staging: dict[str, torch.Tensor] = {}
        self._registered_ptrs: set[int] = set()
        self._prepared_offsets: dict[tuple[int, str], Any] = {}
        self._pool: ThreadPoolExecutor | None = None
        self._pool_size = 0

    def _manifest_key(self, slot: str) -> str:
        deadline = time.monotonic() + self.manifest_timeout
        while True:
            value = self.store.get(slot)
            if value:
                return _decode_key(value, "manifest slot")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"sparse generation manifest was not published: {slot}")
            time.sleep(self.manifest_poll_seconds)

    def _manifest_keys(self, slots: list[str], on_ready) -> None:
        """Poll only missing writer slots, using one batched get when available."""

        batch_get = getattr(self.store, "get_batch", None)
        deadline = time.monotonic() + self.manifest_timeout
        pending = list(range(len(slots)))
        while pending:
            names = [slots[index] for index in pending]
            values = None
            if callable(batch_get):
                try:
                    values = batch_get(names)
                except Exception:
                    values = None
            if values is None or len(values) != len(names):
                values = [self.store.get(name) for name in names]
            missing = []
            for index, value in zip(pending, values, strict=True):
                if value:
                    on_ready(index, _decode_key(value, "manifest slot"))
                else:
                    missing.append(index)
            pending = missing
            if not pending:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"sparse generation manifests were not published: {[slots[index] for index in pending]}"
                )
            time.sleep(self.manifest_poll_seconds)

    def _bind_model(self, model: torch.nn.Module) -> None:
        with self._cache_lock:
            if model is self._model:
                return
            views = build_target_views(model)
            self._model = model
            self._views = views
            self._bindings.clear()

    def _target_name(self, source_name: str) -> str | None:
        if source_name in self._views:
            return source_name
        mapper = getattr(self._model, "hf_to_vllm_mapper", None)
        if mapper is None:
            return None
        apply_list = getattr(mapper, "apply_list", None)
        if callable(apply_list):
            mapped = apply_list([source_name])
            mapped_name = mapped[0] if mapped else None
        else:
            apply = getattr(mapper, "apply", None)
            if not callable(apply):
                return None
            mapped_item = next(iter(apply(((source_name, None),))), None)
            mapped_name = mapped_item[0] if mapped_item is not None else None
        return mapped_name if mapped_name in self._views else None

    def _binding(self, digest: str, layout: Any) -> tuple[Any, dict[str, TargetView]]:
        with self._cache_lock:
            cached = self._bindings.get(digest)
            if cached is not None:
                return cached
            boxes = []
            views = []
            seen = set()
            for record in layout.records:
                source_name = str(record.tensor_id)
                if source_name in seen:
                    continue
                seen.add(source_name)
                target_name = self._target_name(source_name)
                if target_name is None:
                    continue
                view = self._views[target_name]
                boxes.append(target_box_from_view(source_name, view, rank=self.reader_rank))
                views.append(view)
            signature = tuple(
                (
                    box.tensor_id,
                    box.global_shape,
                    box.global_offset,
                    box.local_shape,
                    box.dtype,
                    box.itemsize,
                )
                for box in boxes
            )
            cache_key = (digest, signature)
            plan = self._plans.get(cache_key)
            if plan is None:
                plan = plan_tiled_coo_for_targets(layout, tuple(boxes))
                self._plans[cache_key] = plan
            fragments = tuple(box.to_fragment() for box in boxes)
            targets = {
                str(fragment.placement_fragment_id): view for fragment, view in zip(fragments, views, strict=True)
            }
            binding = (plan, targets)
            self._bindings[digest] = binding
            return binding

    def _layout(self, metadata: Mapping[str, Any]) -> tuple[str, Any, str, int]:
        from mooncake.reshard.weight import TiledCOOLayout

        digest = _decode_key(metadata.get("layout_digest"), "layout_digest")
        value_dtype = _decode_key(metadata.get("value_dtype"), "value_dtype")
        itemsize = _torch_dtype(value_dtype).itemsize
        with self._cache_lock:
            cached = self._layouts.get(digest)
            if cached is not None:
                return digest, cached, value_dtype, itemsize
        layout_key = _decode_key(metadata.get("layout_key"), "layout_key")
        encoded = self.store.get(layout_key)
        if not isinstance(encoded, bytes):
            encoded = bytes(encoded)
        if hashlib.sha256(encoded).hexdigest() != digest:
            raise ValueError("sparse layout digest mismatch")
        payload = json.loads(encoded)
        if payload.get("dtype") != value_dtype or int(payload.get("itemsize", -1)) != itemsize:
            raise ValueError("sparse layout dtype metadata differs from the generation")
        layout = TiledCOOLayout.from_dict(payload["layout"])
        with self._cache_lock:
            layout = self._layouts.setdefault(digest, layout)
            return digest, layout, value_dtype, itemsize

    def _register(self, tensor: torch.Tensor) -> None:
        register = getattr(self.store, "register_buffer", None)
        if not callable(register):
            return
        status = register(tensor.data_ptr(), tensor.numel() * tensor.element_size())
        if status not in (None, 0):
            raise RuntimeError(f"Mooncake register_buffer failed with status {status}")
        self._registered_ptrs.add(tensor.data_ptr())

    def _unregister(self, tensor: torch.Tensor) -> None:
        if tensor.data_ptr() not in self._registered_ptrs:
            return
        unregister = getattr(self.store, "unregister_buffer", None)
        if not callable(unregister):
            raise RuntimeError("Mooncake unregister_buffer is unavailable for a registered staging buffer")
        status = unregister(tensor.data_ptr())
        if status not in (None, 0):
            raise RuntimeError(f"Mooncake unregister_buffer failed with status {status}")
        self._registered_ptrs.remove(tensor.data_ptr())

    def _staging_buffer(
        self,
        key: str,
        elements: int,
        *,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> torch.Tensor:
        """Reuse one registered power-of-two staging window per writer stream."""

        elements = max(int(elements), 1)
        device = torch.device(device)
        with self._staging_lock:
            current = self._staging.get(key)
            if (
                current is not None
                and current.dtype == dtype
                and current.device == device
                and current.numel() >= elements
            ):
                return current
            if current is not None:
                self._unregister(current)
                self._staging.pop(key, None)
            capacity = 1 << (elements - 1).bit_length()
            current = torch.empty(capacity, dtype=dtype, device=device)
            self._register(current)
            self._staging[key] = current
            return current

    def _raw_destination(self, tensor: torch.Tensor):
        from mooncake.structured_object_store import raw_destination

        ptr = tensor.data_ptr()
        nbytes = tensor.numel() * tensor.element_size()
        with self._staging_lock:
            pre_registered = any(
                owner.data_ptr() in self._registered_ptrs
                and owner.data_ptr() <= ptr
                and ptr + nbytes <= owner.data_ptr() + owner.numel() * owner.element_size()
                for owner in self._staging.values()
            )
        return raw_destination(ptr, nbytes, tensor, pre_registered=pre_registered)

    def _read_offsets(
        self,
        spec: Any,
        plan: Any,
        writer_rank: int,
        digest: str,
    ) -> tuple[int, ...]:
        from mooncake.structured_object_store import StructuredMemberRange

        packed = self._staging_buffer(
            f"offsets:{writer_rank}",
            plan.offset_buffer_elements,
            dtype=torch.int32,
            device="cpu",
        ).narrow(0, 0, plan.offset_buffer_elements)
        ranges = tuple(
            StructuredMemberRange(
                member_name=TILE_OFFSETS_MEMBER,
                source_byte_offset=item.source_index * 4,
                byte_length=item.count * 4,
                destination_byte_offset=item.destination_index * 4,
                alignment=4,
            )
            for item in plan.offset_ranges
        )
        selected = spec.select_members((TILE_OFFSETS_MEMBER,))
        destination = self._raw_destination(packed)
        prepare = getattr(self.transfer, "prepare_member_ranges", None)
        materialize_prepared = getattr(self.transfer, "materialize_prepared_ranges_into", None)
        if callable(prepare) and callable(materialize_prepared):
            from mooncake.structured_object_store import PreparedRangeLayoutChanged

            cache_key = (int(writer_rank), digest)
            with self._cache_lock:
                prepared = self._prepared_offsets.get(cache_key)
            if prepared is None:
                prepared = prepare(selected, ranges, destination)
                with self._cache_lock:
                    self._prepared_offsets[cache_key] = prepared
            try:
                materialize_prepared(selected, prepared, destination)
            except PreparedRangeLayoutChanged:
                prepared = prepare(selected, ranges, destination)
                with self._cache_lock:
                    self._prepared_offsets[cache_key] = prepared
                materialize_prepared(selected, prepared, destination)
        else:
            self.transfer.materialize_ranges_into(
                selected,
                ranges,
                {TILE_OFFSETS_MEMBER: destination},
            )
        return tuple(int(packed[index]) for index in plan.offset_gather_indices)

    def _read_payload(
        self,
        spec: Any,
        bound: Any,
        dtype: torch.dtype,
        device: torch.device,
        writer_rank: int,
    ):
        from mooncake.structured_object_store import StructuredMemberRange

        coordinate_bytes = bound.entry_count * torch.int32.itemsize
        value_bytes = bound.entry_count * dtype.itemsize
        alignment = max(8, dtype.itemsize)
        value_offset = (coordinate_bytes + alignment - 1) // alignment * alignment
        staging_device = torch.device("cpu") if self.destination_staging == "cpu" else device
        arena = self._staging_buffer(
            f"stream:{writer_rank}",
            value_offset + value_bytes,
            dtype=torch.uint8,
            device=staging_device,
        )
        coordinates = arena.narrow(0, 0, coordinate_bytes).view(torch.int32)
        values = arena.narrow(0, value_offset, value_bytes).view(dtype)
        coord_ranges = []
        value_ranges = []
        for item in bound.payload_ranges:
            coord_ranges.append(
                StructuredMemberRange(
                    COORDINATES_MEMBER,
                    item.source_entry * 4,
                    item.count * 4,
                    item.destination_entry * 4,
                    4,
                )
            )
            value_ranges.append(
                StructuredMemberRange(
                    VALUES_MEMBER,
                    item.source_entry * dtype.itemsize,
                    item.count * dtype.itemsize,
                    item.destination_entry * dtype.itemsize,
                    dtype.itemsize,
                )
            )
        selected = spec.select_members((COORDINATES_MEMBER, VALUES_MEMBER))
        self.transfer.materialize_ranges_into(
            selected,
            (*coord_ranges, *value_ranges),
            {
                COORDINATES_MEMBER: self._raw_destination(coordinates),
                VALUES_MEMBER: self._raw_destination(values),
            },
        )
        if staging_device != device:
            coordinates = coordinates.to(device=device)
            values = values.to(device=device)
        return coordinates, values

    def _read_dense(
        self,
        spec: Any,
        plan: Any,
        dtype: torch.dtype,
        _device: torch.device,
        writer_rank: int,
    ):
        from mooncake.structured_object_store import StructuredMemberRange

        fragments = plan.bind_dense(None, dtype.itemsize)
        elements = sum(_dense_fragment_fields(fragment)[1] for fragment in fragments) // dtype.itemsize
        staging_device = torch.device("cpu") if self.destination_staging == "cpu" else _device
        values = self._staging_buffer(
            f"dense:{writer_rank}",
            elements,
            dtype=dtype,
            device=staging_device,
        ).narrow(0, 0, elements)
        ranges = []
        destination = 0
        for source_byte, nbytes, *_rest in map(_dense_fragment_fields, fragments):
            ranges.append(
                StructuredMemberRange(
                    VALUES_MEMBER,
                    source_byte,
                    nbytes,
                    destination,
                    dtype.itemsize,
                )
            )
            destination += nbytes
        if ranges:
            self.transfer.materialize_ranges_into(
                spec.select_members((VALUES_MEMBER,)),
                tuple(ranges),
                {VALUES_MEMBER: self._raw_destination(values)},
            )
        return fragments, values

    def _fetch(
        self,
        model: torch.nn.Module,
        *,
        generation: int,
        writer_rank: int,
        writer_world_size: int | None = None,
        manifest_key: str | None = None,
    ) -> _FetchedRead:
        """Fetch one immutable writer object without mutating live weights."""

        total_started = time.perf_counter()
        self._bind_model(model)
        if manifest_key is None:
            _partition, manifest_slot = sparse_generation_keys(self.namespace, generation, writer_rank)
            manifest_key = self._manifest_key(manifest_slot)
        manifest_seconds = time.perf_counter() - total_started
        planning_started = time.perf_counter()
        spec = self.transfer.read_spec({"manifest_key": manifest_key})
        describe = getattr(self.transfer, "describe_concurrent", self.transfer.describe)
        description = describe(spec)
        metadata = description.metadata
        if int(metadata.get("generation", -1)) != int(generation):
            raise ValueError("sparse object generation differs from its manifest slot")
        if int(metadata.get("writer_rank", -1)) != int(writer_rank):
            raise ValueError("sparse object writer rank differs from its manifest slot")
        published_world_size = int(metadata.get("writer_world_size", -1))
        if published_world_size <= 0:
            raise ValueError("sparse object contains an invalid writer world size")
        if writer_world_size is not None and published_world_size != int(writer_world_size):
            raise ValueError("sparse object writer world size differs from the generation control")
        if bool(metadata.get("empty_writer", False)):
            if int(metadata.get("changed_elements", 0)) != 0:
                raise ValueError("empty sparse writer reported changed elements")
            return _FetchedRead(
                generation,
                writer_rank,
                0,
                0,
                manifest_seconds,
                time.perf_counter() - planning_started,
                0.0,
                time.perf_counter() - total_started,
            )
        changed = int(metadata.get("changed_elements", -1))
        payload_bytes = int(metadata.get("payload_bytes", -1))
        if changed < 0 or payload_bytes < 0:
            raise ValueError("sparse object contains invalid counts")

        digest, layout, value_dtype, _itemsize = self._layout(metadata)
        plan, targets = self._binding(digest, layout)
        planning_seconds = time.perf_counter() - planning_started
        is_full = bool(metadata.get("is_full", False))
        if plan.empty or not changed:
            return _FetchedRead(
                generation,
                writer_rank,
                changed,
                payload_bytes,
                manifest_seconds,
                planning_seconds,
                0.0,
                time.perf_counter() - total_started,
            )
        devices = {view.tensor.device for view in targets.values()}
        if len(devices) != 1:
            raise ValueError("one sparse reader requires all target views on one device")
        device = next(iter(devices))
        dtype = _torch_dtype(value_dtype)
        fetch_started = time.perf_counter()
        if is_full:
            fragments, values = self._read_dense(spec, plan, dtype, device, writer_rank)
            bound = coordinates = None
        else:
            bound = plan.bind_offsets(self._read_offsets(spec, plan, writer_rank, digest))
            if not bound.entry_count:
                return _FetchedRead(
                    generation,
                    writer_rank,
                    changed,
                    payload_bytes,
                    manifest_seconds,
                    planning_seconds,
                    time.perf_counter() - fetch_started,
                    time.perf_counter() - total_started,
                )
            coordinates, values = self._read_payload(spec, bound, dtype, device, writer_rank)
            fragments = ()
        return _FetchedRead(
            generation=generation,
            writer_rank=writer_rank,
            changed_elements=changed,
            payload_bytes=payload_bytes,
            manifest_seconds=manifest_seconds,
            planning_seconds=planning_seconds,
            fetch_seconds=time.perf_counter() - fetch_started,
            total_seconds=time.perf_counter() - total_started,
            plan=plan,
            targets=targets,
            device=device,
            is_full=is_full,
            fragments=fragments,
            bound=bound,
            coordinates=coordinates,
            values=values,
        )

    @staticmethod
    def _apply(fetched: _FetchedRead) -> tuple[int, float]:
        if fetched.values is None or fetched.targets is None:
            return 0, 0.0
        apply_started = time.perf_counter()
        if fetched.is_full:
            selected = apply_compact_dense(fetched.fragments, fetched.values, fetched.targets)
        else:
            assert fetched.coordinates is not None and fetched.bound is not None
            selected = apply_compact_sparse(
                fetched.plan,
                fetched.bound,
                fetched.coordinates,
                fetched.values,
                fetched.targets,
            )
        return selected, time.perf_counter() - apply_started

    @staticmethod
    def _apply_many(fetched: list[_FetchedRead]) -> tuple[list[int], float]:
        """Group steady sparse writes from every writer by physical owner."""

        apply_started = time.perf_counter()
        groups: dict[int, tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]] = {}
        selected = []
        for item in fetched:
            if item.values is None or item.targets is None:
                selected.append(0)
            elif item.is_full:
                selected.append(apply_compact_dense(item.fragments, item.values, item.targets))
            else:
                assert item.coordinates is not None and item.bound is not None
                selected.append(
                    _collect_compact_sparse(
                        item.plan,
                        item.bound,
                        item.coordinates,
                        item.values,
                        item.targets,
                        groups,
                    )
                )
        _apply_sparse_groups(groups)
        return selected, time.perf_counter() - apply_started

    @staticmethod
    def _result(
        fetched: _FetchedRead,
        selected: int,
        apply_seconds: float,
        synchronize_seconds: float,
    ) -> SparseReadResult:
        return SparseReadResult(
            fetched.generation,
            fetched.writer_rank,
            fetched.changed_elements,
            selected,
            fetched.payload_bytes,
            fetched.manifest_seconds,
            fetched.planning_seconds,
            fetched.fetch_seconds,
            apply_seconds,
            synchronize_seconds,
            fetched.total_seconds + apply_seconds + synchronize_seconds,
        )

    @staticmethod
    def _synchronize(device: torch.device | None) -> None:
        if device is not None and device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()

    def read_and_apply(
        self,
        model: torch.nn.Module,
        *,
        generation: int,
        writer_rank: int,
        writer_world_size: int | None = None,
    ) -> SparseReadResult:
        """Fetch one immutable writer object; return only after GPU writes finish."""

        fetched = self._fetch(
            model,
            generation=generation,
            writer_rank=writer_rank,
            writer_world_size=writer_world_size,
        )
        try:
            selected, apply_seconds = self._apply(fetched)
        except BaseException:
            self._synchronize(fetched.device)
            raise
        synchronize_started = time.perf_counter()
        self._synchronize(fetched.device)
        synchronize_seconds = time.perf_counter() - synchronize_started
        return self._result(fetched, selected, apply_seconds, synchronize_seconds)

    def read_and_apply_many(
        self,
        model: torch.nn.Module,
        *,
        generation: int,
        writer_world_size: int,
    ) -> SparseReadBatchResult:
        """Fetch writer ranks concurrently, then apply and ACK once.

        Writer shards are disjoint.  Network reads use independent staging
        buffers; target mutation stays on the vLLM worker thread, and a single
        final stream fence covers every target write.
        """

        writer_world_size = int(writer_world_size)
        if writer_world_size <= 0:
            raise ValueError("writer_world_size must be positive")
        total_started = time.perf_counter()
        self._bind_model(model)
        if self._pool is None or self._pool_size != writer_world_size:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
            self._pool = ThreadPoolExecutor(max_workers=writer_world_size)
            self._pool_size = writer_world_size
        futures = {}

        def fetch_ready(writer_rank: int, manifest_key: str) -> None:
            futures[writer_rank] = self._pool.submit(
                self._fetch,
                model,
                generation=int(generation),
                writer_rank=writer_rank,
                writer_world_size=writer_world_size,
                manifest_key=manifest_key,
            )

        try:
            slots = [
                sparse_generation_keys(self.namespace, generation, writer_rank)[1]
                for writer_rank in range(writer_world_size)
            ]
            manifest_started = time.perf_counter()
            self._manifest_keys(slots, fetch_ready)
            manifest_seconds = time.perf_counter() - manifest_started
            fetched = [futures[writer_rank].result() for writer_rank in range(writer_world_size)]
        except BaseException:
            pool, self._pool = self._pool, None
            self._pool_size = 0
            pool.shutdown(wait=True, cancel_futures=True)
            raise

        devices = {item.device for item in fetched if item.device is not None}
        if len(devices) > 1:
            raise ValueError("one sparse reader batch requires one target device")
        device = next(iter(devices), None)
        try:
            selected, apply_seconds = self._apply_many(fetched)
        except BaseException:
            self._synchronize(device)
            raise
        synchronize_started = time.perf_counter()
        self._synchronize(device)
        synchronize_seconds = time.perf_counter() - synchronize_started
        results = tuple(
            self._result(item, item_selected, 0.0, 0.0) for item, item_selected in zip(fetched, selected, strict=True)
        )
        return SparseReadBatchResult(
            results=results,
            manifest_seconds=manifest_seconds,
            apply_seconds=apply_seconds,
            synchronize_seconds=synchronize_seconds,
            total_seconds=time.perf_counter() - total_started,
        )


__all__ = [
    "SparseReadResult",
    "SparseReadBatchResult",
    "StructuredSparseReader",
    "apply_compact_dense",
    "apply_compact_sparse",
]
