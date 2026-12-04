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

import pytest
import torch

pytest.importorskip("mooncake.reshard.weight")

from mooncake.reshard.weight import ParallelRank

from verl.checkpoint_engine.mooncake_sparse_reshard.codec import pack_sparse_records
from verl.checkpoint_engine.mooncake_sparse_reshard.layout import SparseTensorBox, plan_tiled_coo_for_targets
from verl.workers.engine.spec import ShardGeometry


def test_codec_reorders_by_tiles_without_changing_value_bits():
    indices = torch.tensor([31, 0, 17, 6], dtype=torch.int32)
    raw = torch.tensor([0x7FA5, 0x8001, 0x3F80, 0x0001], dtype=torch.uint16)
    values = raw.view(torch.bfloat16)
    geometry = ShardGeometry(global_shape=(8, 8), global_offset=(4, 0), local_shape=(4, 8))

    packed = pack_sparse_records(
        (("weight", "bfloat16", geometry, indices, values),),
        rank=ParallelRank(dp=1),
        tile_shape=(2, 2),
    )

    assert packed.changed_elements == 4
    assert packed.tile_offsets.dtype == torch.int32
    assert packed.tile_offsets[-1].item() == 4
    by_coordinate = {
        int(index): int(bits)
        for index, bits in zip(packed.local_flat_indices, packed.current_values.view(torch.uint16), strict=True)
    }
    assert by_coordinate == {31: 0x7FA5, 0: 0x8001, 17: 0x3F80, 6: 0x0001}


def test_codec_output_binds_to_different_runtime_tp_layouts():
    geometry = ShardGeometry(global_shape=(8, 8), global_offset=(4, 0), local_shape=(4, 8))
    packed = pack_sparse_records(
        (
            (
                "weight",
                "bfloat16",
                geometry,
                torch.tensor([0, 1, 6, 7, 16, 17, 22, 23], dtype=torch.int32),
                torch.arange(8, dtype=torch.bfloat16),
            ),
        ),
        rank=ParallelRank(dp=1),
        tile_shape=(2, 2),
    )

    tp4 = SparseTensorBox("weight", (8, 8), (0, 6), (8, 2), "bfloat16", 2, ParallelRank(tp=3))
    tp8 = SparseTensorBox("weight", (8, 8), (0, 7), (8, 1), "bfloat16", 2, ParallelRank(tp=7))
    plan4 = plan_tiled_coo_for_targets(packed.layout, (tp4,))
    plan8 = plan_tiled_coo_for_targets(packed.layout, (tp8,))

    offsets4 = [int(packed.tile_offsets[index]) for index in plan4.offset_indices]
    offsets8 = [int(packed.tile_offsets[index]) for index in plan8.offset_indices]
    bound4 = plan4.bind_offsets(offsets4)
    bound8 = plan8.bind_offsets(offsets8)
    assert bound4.entry_count > 0
    assert bound8.entry_count > 0
    assert packed.layout.records[0].global_offset == (4, 0)


def test_codec_reuses_static_layout_and_record_boundaries():
    geometry = ShardGeometry(global_shape=(8, 8), global_offset=(4, 0), local_shape=(4, 8))
    records = (
        (
            "weight",
            "bfloat16",
            geometry,
            torch.tensor([0, 7], dtype=torch.int32),
            torch.tensor([1, 2], dtype=torch.bfloat16),
        ),
    )
    first = pack_sparse_records(records, rank=ParallelRank(dp=1), tile_shape=(2, 2))
    second = pack_sparse_records(
        records,
        rank=ParallelRank(dp=1),
        tile_shape=(2, 2),
        layout_template=(first.sources, first.layout),
        record_boundary_indices=first.record_boundary_indices,
    )

    assert second.layout is first.layout
    assert second.record_boundary_indices is first.record_boundary_indices
