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

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("mooncake.reshard.weight")

from mooncake.reshard.weight import ParallelRank

from verl.checkpoint_engine.mooncake_sparse_reshard.layout import (
    SparseTensorBox,
    build_tiled_coo_layout,
    plan_tiled_coo_for_targets,
    source_box_from_shard,
    target_box_from_view,
)
from verl.workers.engine.spec import BlockPlacement, ShardSpec


def _fsdp_sources(fsdp_size: int) -> tuple[SparseTensorBox, ...]:
    rows, columns = 16, 8
    local_rows = rows // fsdp_size
    return tuple(
        SparseTensorBox(
            tensor_id="model.layers.0.mlp.weight",
            global_shape=(rows, columns),
            global_offset=(rank * local_rows, 0),
            local_shape=(local_rows, columns),
            dtype="bfloat16",
            itemsize=2,
            rank=ParallelRank(dp=rank),
        )
        for rank in range(fsdp_size)
    )


def _tp_target(tp_size: int, tp_rank: int) -> SparseTensorBox:
    rows, columns = 16, 8
    local_columns = columns // tp_size
    return SparseTensorBox(
        tensor_id="model.layers.0.mlp.weight",
        global_shape=(rows, columns),
        global_offset=(0, tp_rank * local_columns),
        local_shape=(rows, local_columns),
        dtype="bfloat16",
        itemsize=2,
        rank=ParallelRank(tp=tp_rank),
    )


@pytest.mark.parametrize(("fsdp_size", "tp_size"), [(4, 8), (8, 4)])
def test_different_fsdp_and_tp_sizes_plan_from_same_generation(fsdp_size, tp_size):
    """Every TP target intersects each FSDP source rank, without a gather."""

    plans = []
    for source in _fsdp_sources(fsdp_size):
        layout = build_tiled_coo_layout((source,), tile_shape=(4, 1))
        plans.append(plan_tiled_coo_for_targets(layout, (_tp_target(tp_size, 0),)))

    assert len(plans) == fsdp_size
    assert all(not plan.empty for plan in plans)
    assert sum(len(plan.tile_runs) for plan in plans) == fsdp_size
    assert all(plan.tile_runs[0].target.local_shape == (16, 8 // tp_size) for plan in plans)


def test_one_source_generation_binds_multiple_target_parallel_layouts():
    """A writer layout is target independent and can serve TP8 and TP4."""

    source = _fsdp_sources(4)[2]
    layout = build_tiled_coo_layout((source,), tile_shape=(4, 1))

    tp8 = plan_tiled_coo_for_targets(layout, (_tp_target(8, 7),))
    tp4 = plan_tiled_coo_for_targets(layout, (_tp_target(4, 3),))

    assert tp8.tile_runs[0].target.global_offset == (0, 7)
    assert tp8.tile_runs[0].target.local_shape == (16, 1)
    assert tp4.tile_runs[0].target.global_offset == (0, 6)
    assert tp4.tile_runs[0].target.local_shape == (16, 2)
    assert layout.records[0].global_offset == source.global_offset
    assert layout.records[0].local_shape == source.local_shape


def test_source_box_uses_verl_shard_spec_and_drops_replica():
    tensor = torch.empty((4, 8), dtype=torch.bfloat16)
    rank = ParallelRank(dp=3)
    spec = ShardSpec(
        full_shape=(16, 8),
        place=BlockPlacement(local_shape=(4, 8), global_offset=(12, 0), full_shape=(16, 8)),
        contributes=True,
    )

    box = source_box_from_shard("weight", tensor, spec, rank=rank)
    assert box is not None
    assert box.global_shape == (16, 8)
    assert box.global_offset == (12, 0)
    assert box.local_shape == (4, 8)
    assert box.rank == rank

    replica = ShardSpec(
        full_shape=(16, 8),
        place=BlockPlacement(local_shape=(4, 8), global_offset=(12, 0), full_shape=(16, 8)),
        contributes=False,
    )
    assert source_box_from_shard("weight", tensor, replica, rank=rank) is None


def test_target_box_uses_live_view_geometry_and_rank_one_is_normalized():
    view = SimpleNamespace(
        tensor=torch.empty(4, dtype=torch.float32),
        global_shape=(16,),
        global_offset=(8,),
        logical_dtype=None,
    )
    box = target_box_from_view("bias", view, rank=ParallelRank(tp=2))
    assert box.global_shape == (16, 1)
    assert box.global_offset == (8, 0)
    assert box.local_shape == (4, 1)
