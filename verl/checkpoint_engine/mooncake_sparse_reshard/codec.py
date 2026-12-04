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
"""Pack VERL's exact rank-local deltas into Mooncake tiled COO order."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any, Iterable

import torch

from .layout import SparseTensorBox, build_tiled_coo_layout

TILE_OFFSETS_MEMBER = "tile_offsets"
COORDINATES_MEMBER = "local_flat_indices"
VALUES_MEMBER = "current_values"


@dataclass(frozen=True)
class PackedSparseGeneration:
    """One writer rank's target-independent sparse generation."""

    sources: tuple[SparseTensorBox, ...]
    layout: Any
    tile_offsets: torch.Tensor
    local_flat_indices: torch.Tensor
    current_values: torch.Tensor
    record_boundary_indices: torch.Tensor
    value_dtype: str

    @property
    def changed_elements(self) -> int:
        return int(self.local_flat_indices.numel())

    def members(self) -> dict[str, torch.Tensor]:
        members = {TILE_OFFSETS_MEMBER: self.tile_offsets}
        if self.changed_elements:
            members.update(
                {
                    COORDINATES_MEMBER: self.local_flat_indices,
                    VALUES_MEMBER: self.current_values,
                }
            )
        return members


@dataclass(frozen=True)
class PackedDenseGeneration:
    """One writer rank's gather-free full bootstrap generation."""

    sources: tuple[SparseTensorBox, ...]
    layout: Any
    current_values: torch.Tensor
    value_dtype: str

    @property
    def changed_elements(self) -> int:
        return int(self.current_values.numel())

    @property
    def is_full(self) -> bool:
        return True

    def members(self) -> dict[str, torch.Tensor]:
        return {VALUES_MEMBER: self.current_values}


def _record_tile_ids(layout, record, indices: torch.Tensor) -> torch.Tensor:
    columns = int(record.local_shape[1])
    local = indices.to(torch.int64)
    local_row = torch.div(local, columns, rounding_mode="floor")
    local_column = local - local_row * columns
    tile_rows, tile_columns = layout.tile_shape
    tile_row = torch.div(local_row + int(record.global_offset[0]), tile_rows, rounding_mode="floor") - int(
        record.tile_origin[0]
    )
    tile_column = torch.div(local_column + int(record.global_offset[1]), tile_columns, rounding_mode="floor") - int(
        record.tile_origin[1]
    )
    return int(record.tile_base) + tile_row * int(record.tile_grid[1]) + tile_column


def pack_sparse_records(
    records: Iterable[tuple[str, str, Any, torch.Tensor, torch.Tensor]],
    *,
    rank: Any,
    tile_shape: tuple[int, int] | None = None,
    layout_template: tuple[tuple[SparseTensorBox, ...], Any] | None = None,
    record_boundary_indices: torch.Tensor | None = None,
) -> PackedSparseGeneration:
    """Pack writer-local records without changing value representation.

    ``records`` is the output of
    :meth:`BaseEngine.get_per_tensor_sparse_record_shard`.  Values are current
    weight values, never arithmetic deltas.  The only copies here are the
    compact output streams required by the wire format; a later arena-backed
    publisher can provide their destinations directly.
    """

    items = tuple(records)
    if not items:
        raise ValueError("sparse record export produced no owned records")

    sources: list[SparseTensorBox] = []
    dtype = items[0][4].dtype
    device = items[0][4].device
    for name, dtype_name, geometry, indices, values in items:
        if values.dtype != dtype or str(values.dtype).removeprefix("torch.") != dtype_name:
            raise ValueError("one sparse object currently requires one value dtype")
        if values.device != device or indices.device != device:
            raise ValueError("sparse record streams must share one device")
        if indices.dtype != torch.int32 or indices.numel() != values.numel():
            raise ValueError("sparse record coordinates and values differ")
        if indices.numel():
            valid = (indices >= 0).all() & (indices < prod(geometry.local_shape)).all()
            if indices.device.type == "cuda":
                torch._assert_async(valid, f"{name}: sparse coordinate exceeds its local record")
            elif not bool(valid):
                raise ValueError(f"{name}: sparse coordinate exceeds its local record")
        sources.append(
            SparseTensorBox(
                tensor_id=name,
                global_shape=tuple(geometry.global_shape),
                global_offset=tuple(geometry.global_offset),
                local_shape=tuple(geometry.local_shape),
                dtype=dtype_name,
                itemsize=values.element_size(),
                rank=rank,
            )
        )

    current_sources = tuple(sources)
    if layout_template is None:
        layout = build_tiled_coo_layout(current_sources, tile_shape=tile_shape)
    else:
        template_sources, layout = layout_template
        if current_sources != template_sources:
            raise ValueError("sparse record structure differs from the cached model layout")
    coord_parts: list[torch.Tensor] = []
    value_parts: list[torch.Tensor] = []
    tile_parts: list[torch.Tensor] = []
    for item, record in zip(items, layout.records, strict=True):
        indices, values = item[3], item[4]
        if not indices.numel():
            continue
        coord_parts.append(indices)
        value_parts.append(values)
        tile_parts.append(_record_tile_ids(layout, record, indices))

    if coord_parts:
        coordinates = torch.cat(coord_parts)
        values = torch.cat(value_parts)
        tile_ids = torch.cat(tile_parts)
        order = torch.argsort(tile_ids)
        coordinates = coordinates.index_select(0, order)
        values = values.index_select(0, order)
        tile_ids = tile_ids.index_select(0, order)
        counts = torch.bincount(tile_ids, minlength=layout.total_tiles)
    else:
        coordinates = torch.empty(0, dtype=torch.int32, device=device)
        values = torch.empty(0, dtype=dtype, device=device)
        counts = torch.zeros(layout.total_tiles, dtype=torch.int64, device=device)

    offsets64 = torch.empty(layout.total_tiles + 1, dtype=torch.int64, device=device)
    offsets64[0] = 0
    torch.cumsum(counts, dim=0, out=offsets64[1:])
    if coordinates.numel() >= 2**31:
        raise ValueError("sparse generation exceeds int32 tile offsets")
    expected_boundaries = 2 * len(layout.records)
    if record_boundary_indices is None:
        boundaries = []
        for record in layout.records:
            tile_count = int(record.tile_grid[0]) * int(record.tile_grid[1])
            boundaries.extend((int(record.tile_base), int(record.tile_base) + tile_count))
        record_boundary_indices = torch.tensor(boundaries, dtype=torch.int64, device=device)
    elif (
        record_boundary_indices.dtype != torch.int64
        or record_boundary_indices.device != device
        or record_boundary_indices.numel() != expected_boundaries
    ):
        raise ValueError("cached record boundary indices differ from the sparse layout")
    return PackedSparseGeneration(
        sources=current_sources,
        layout=layout,
        tile_offsets=offsets64.to(torch.int32),
        local_flat_indices=coordinates,
        current_values=values,
        record_boundary_indices=record_boundary_indices,
        value_dtype=str(dtype).removeprefix("torch."),
    )


def pack_dense_records(
    records: Iterable[tuple[str, str, Any, torch.Tensor]],
    *,
    rank: Any,
    tile_shape: tuple[int, int] | None = None,
    layout_template: tuple[tuple[SparseTensorBox, ...], Any] | None = None,
) -> PackedDenseGeneration:
    """Pack owned bootstrap records in static directory order without gathering."""

    items = tuple(records)
    if not items:
        raise ValueError("dense record export produced no owned records")
    dtype = items[0][3].dtype
    device = items[0][3].device
    sources = []
    values = []
    for name, dtype_name, geometry, current in items:
        current = current.detach().contiguous().view(-1)
        if current.dtype != dtype or str(current.dtype).removeprefix("torch.") != dtype_name:
            raise ValueError("one dense object currently requires one value dtype")
        if current.device != device or current.numel() != prod(geometry.local_shape):
            raise ValueError(f"{name}: dense record storage differs from its geometry")
        sources.append(
            SparseTensorBox(
                tensor_id=name,
                global_shape=tuple(geometry.global_shape),
                global_offset=tuple(geometry.global_offset),
                local_shape=tuple(geometry.local_shape),
                dtype=dtype_name,
                itemsize=current.element_size(),
                rank=rank,
            )
        )
        values.append(current)
    current_sources = tuple(sources)
    if layout_template is None:
        layout = build_tiled_coo_layout(current_sources, tile_shape=tile_shape)
    else:
        template_sources, layout = layout_template
        if current_sources != template_sources:
            raise ValueError("dense record structure differs from the cached model layout")
    return PackedDenseGeneration(
        sources=current_sources,
        layout=layout,
        current_values=torch.cat(values),
        value_dtype=str(dtype).removeprefix("torch."),
    )
