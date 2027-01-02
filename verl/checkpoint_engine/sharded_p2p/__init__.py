# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Unified one-sided READ sharded P2P checkpoint engine primitives."""

from .flow import StreamInitiatorFlow, StreamTargetFlow
from .installer import (
    SKIP_ACTION,
    WHOLE_ACTION,
    BoxSource,
    LoadAction,
    RankLocalBakeSource,
    Scatter,
    ScatterTarget,
    Skip,
    WeightInstaller,
    Whole,
)
from .layout import (
    DEFAULT_ALIGN,
    SKIP,
    WHOLE,
    Box,
    PackItem,
    ReadBatch,
    ReadPlan,
    Segment,
    SegmentKey,
    SlabLayout,
    StreamWindow,
    assign_duplicates,
    assign_stream_duplicates,
    box_ranges,
    build_read_plan,
    build_slab_layout,
    coalesce,
    compile_read_batches,
    compile_stream_windows,
    extract_tensor_metas,
    intersect,
    is_column_major,
    slice_windows_for_rank,
    split_box,
    split_meta,
)
from .publisher import StreamPublisher
from .puller import StreamPuller
from .receiver import ShardedP2PWeightReceiver
from .topology import (
    PeerLocality,
    align_readers_to_trainer_domains,
    collect_local_locality,
    extract_trainer_dp_groups,
    local_publisher_sets,
    summarize_domain_alignment,
)
from .transport import (
    PUBLISH_MODES,
    allocate_buffer,
    create_p2p_engine,
    record_device_event,
    reject_legacy_write_kwargs,
    resolve_staging_device,
    wait_device_event_async,
)
from .wire import (
    ShardedP2PTargetMeta,
    compress_stream_plan_wire,
    layout_from_wire,
    layout_to_wire,
    stream_plan_from_wire,
    stream_plan_to_wire,
)

__all__ = [
    "Box",
    "BoxSource",
    "DEFAULT_ALIGN",
    "LoadAction",
    "PUBLISH_MODES",
    "PackItem",
    "PeerLocality",
    "RankLocalBakeSource",
    "ReadBatch",
    "ReadPlan",
    "SKIP",
    "SKIP_ACTION",
    "Scatter",
    "ScatterTarget",
    "Segment",
    "SegmentKey",
    "ShardedP2PTargetMeta",
    "ShardedP2PWeightReceiver",
    "Skip",
    "SlabLayout",
    "StreamInitiatorFlow",
    "StreamPublisher",
    "StreamPuller",
    "StreamTargetFlow",
    "StreamWindow",
    "WHOLE",
    "WHOLE_ACTION",
    "WeightInstaller",
    "Whole",
    "align_readers_to_trainer_domains",
    "allocate_buffer",
    "assign_duplicates",
    "assign_stream_duplicates",
    "box_ranges",
    "build_read_plan",
    "build_slab_layout",
    "coalesce",
    "collect_local_locality",
    "compile_read_batches",
    "compile_stream_windows",
    "compress_stream_plan_wire",
    "create_p2p_engine",
    "extract_tensor_metas",
    "extract_trainer_dp_groups",
    "intersect",
    "is_column_major",
    "layout_from_wire",
    "layout_to_wire",
    "local_publisher_sets",
    "record_device_event",
    "reject_legacy_write_kwargs",
    "resolve_staging_device",
    "slice_windows_for_rank",
    "split_box",
    "split_meta",
    "stream_plan_from_wire",
    "stream_plan_to_wire",
    "summarize_domain_alignment",
    "wait_device_event_async",
]
