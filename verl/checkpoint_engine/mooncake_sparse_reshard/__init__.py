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
"""VERL adapters for Mooncake sparse weight resharding.

Mooncake owns framework-neutral placement and tiled-COO planning.  This
package owns the VERL-specific facts needed to feed those contracts: FSDP
source shard geometry and the live rollout target views.
"""

from .codec import PackedDenseGeneration, PackedSparseGeneration, pack_dense_records, pack_sparse_records
from .layout import (
    SparseTensorBox,
    build_tiled_coo_layout,
    plan_tiled_coo_for_targets,
    source_box_from_shard,
    target_box_from_view,
)
from .publisher import PublishedSparseGeneration, StructuredSparsePublisher
from .reader import (
    SparseReadBatchResult,
    SparseReadResult,
    StructuredSparseReader,
    apply_compact_dense,
    apply_compact_sparse,
)
from .vllm_geometry import TargetView, build_target_views

__all__ = [
    "SparseTensorBox",
    "PackedSparseGeneration",
    "PackedDenseGeneration",
    "PublishedSparseGeneration",
    "build_tiled_coo_layout",
    "plan_tiled_coo_for_targets",
    "pack_sparse_records",
    "pack_dense_records",
    "StructuredSparsePublisher",
    "StructuredSparseReader",
    "SparseReadResult",
    "SparseReadBatchResult",
    "apply_compact_sparse",
    "apply_compact_dense",
    "source_box_from_shard",
    "target_box_from_view",
    "TargetView",
    "build_target_views",
]
