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
"""Translate VERL-owned shard facts into Mooncake sparse placement geometry.

The source and target are deliberately independent.  Training ranks describe
only the FSDP shards they own.  Rollout ranks describe only the live parameter
views that vLLM actually created.  Mooncake combines the two boxes when it
plans a read; the writer never precomputes a destination shape or emits a
target-major payload.

The sparse wire normalises rank-one tensors to ``(numel, 1)``.  Rank-two
tensors retain their native geometry.  Higher-rank tensors must first be
lowered by the framework's existing HF converter, which is the same boundary
used by VERL's sharded delta exporter.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any, Mapping, Sequence

import torch

from verl.workers.engine.spec import ShardSpec, derive_dtensor_placement, shard_geometry_from_place


def _pair(values: Sequence[int], label: str, *, pad: int) -> tuple[int, int]:
    values = tuple(int(value) for value in values)
    if len(values) == 1:
        return values[0], pad
    if len(values) == 2:
        return values
    raise ValueError(f"{label} must have rank one or two, got {values}")


@dataclass(frozen=True)
class SparseTensorBox:
    """One framework-owned logical tensor box, without a runtime address."""

    tensor_id: str
    global_shape: tuple[int, int]
    global_offset: tuple[int, int]
    local_shape: tuple[int, int]
    dtype: str
    itemsize: int
    rank: Any

    def __post_init__(self) -> None:
        if not self.tensor_id:
            raise ValueError("tensor_id must not be empty")
        global_shape = _pair(self.global_shape, "global_shape", pad=1)
        global_offset = _pair(self.global_offset, "global_offset", pad=0)
        local_shape = _pair(self.local_shape, "local_shape", pad=1)
        if any(extent <= 0 for extent in global_shape + local_shape):
            raise ValueError("tensor extents must be positive")
        if any(offset < 0 for offset in global_offset):
            raise ValueError("tensor offsets must be non-negative")
        if any(
            offset + local > total
            for offset, local, total in zip(global_offset, local_shape, global_shape, strict=True)
        ):
            raise ValueError("local tensor box exceeds its global shape")
        if int(self.itemsize) <= 0:
            raise ValueError("itemsize must be positive")
        object.__setattr__(self, "global_shape", global_shape)
        object.__setattr__(self, "global_offset", global_offset)
        object.__setattr__(self, "local_shape", local_shape)

    @property
    def nbytes(self) -> int:
        return prod(self.local_shape) * self.itemsize

    def to_fragment(self):
        """Create the framework-neutral Mooncake placement fragment lazily."""

        from mooncake.reshard.weight import PlacementFragment

        return PlacementFragment(
            tensor_id=self.tensor_id,
            global_offset=self.global_offset,
            local_shape=self.local_shape,
            nbytes=self.nbytes,
            rank=self.rank,
        )


def source_box_from_shard(
    tensor_id: str,
    local_tensor: torch.Tensor,
    spec: ShardSpec,
    *,
    rank: Any,
) -> SparseTensorBox | None:
    """Build one writer-local box from VERL's existing sharded export.

    ``None`` means this rank is a replica rather than the selected physical
    owner.  No data is gathered and no destination facts are consulted.
    """

    if spec.place is not None:
        place, contributes = spec.place, bool(spec.contributes)
    else:
        place, contributes, _group = derive_dtensor_placement(spec)
    if not contributes:
        return None

    geometry = shard_geometry_from_place(spec, local_tensor.numel(), place)
    return SparseTensorBox(
        tensor_id=tensor_id,
        global_shape=_pair(geometry.global_shape, "full_shape", pad=1),
        global_offset=_pair(geometry.global_offset, "global_offset", pad=0),
        local_shape=_pair(geometry.local_shape, "local_shape", pad=1),
        dtype=str(local_tensor.dtype).removeprefix("torch."),
        itemsize=local_tensor.element_size(),
        rank=rank,
    )


def target_box_from_view(tensor_id: str, view: Any, *, rank: Any) -> SparseTensorBox:
    """Build one reader-local box from a live rollout parameter view."""

    tensor = view.tensor
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("target view tensor must be a torch.Tensor")
    return SparseTensorBox(
        tensor_id=tensor_id,
        global_shape=_pair(tuple(view.global_shape), "global_shape", pad=1),
        global_offset=_pair(tuple(view.global_offset), "global_offset", pad=0),
        local_shape=_pair(tuple(tensor.shape), "local_shape", pad=1),
        dtype=str(getattr(view, "logical_dtype", None) or tensor.dtype).removeprefix("torch."),
        itemsize=tensor.element_size(),
        rank=rank,
    )


def build_tiled_coo_layout(
    sources: Sequence[SparseTensorBox],
    *,
    tile_shape: tuple[int, int] | None = None,
):
    """Build the target-independent sparse directory for one writer rank."""

    from mooncake.reshard.weight import TiledCOOLayout
    from mooncake.reshard.weight.tiled_coo import DEFAULT_TILE_SHAPE

    if not sources:
        raise ValueError("at least one source box is required")
    return TiledCOOLayout.build(
        [source.tensor_id for source in sources],
        [source.local_shape for source in sources],
        [source.global_offset for source in sources],
        tile_shape=DEFAULT_TILE_SHAPE if tile_shape is None else tile_shape,
    )


def plan_tiled_coo_for_targets(layout, targets: Sequence[SparseTensorBox]):
    """Bind a static writer layout to this reader's current live placement."""

    from mooncake.reshard.weight import plan_tiled_coo_read

    return plan_tiled_coo_read(layout, [target.to_fragment() for target in targets])


def target_boxes_from_views(views: Mapping[str, Any], *, rank: Any) -> tuple[SparseTensorBox, ...]:
    """Convert a live framework view inventory without deriving target shapes."""

    return tuple(target_box_from_view(name, view, rank=rank) for name, view in views.items())
