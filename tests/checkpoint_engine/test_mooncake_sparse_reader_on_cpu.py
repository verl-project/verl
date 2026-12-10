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

import ctypes
import threading
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("mooncake.reshard.weight")
pytest.importorskip("mooncake.structured_object_store")

from mooncake.reshard.weight import ParallelRank

from verl.checkpoint_engine.mooncake_sparse_reshard.codec import pack_dense_records, pack_sparse_records
from verl.checkpoint_engine.mooncake_sparse_reshard.layout import (
    plan_tiled_coo_for_targets,
    target_box_from_view,
)
from verl.checkpoint_engine.mooncake_sparse_reshard.publisher import StructuredSparsePublisher
from verl.checkpoint_engine.mooncake_sparse_reshard.reader import (
    StructuredSparseReader,
    _compact_stream,
    apply_compact_sparse,
)
from verl.checkpoint_engine.mooncake_sparse_reshard.vllm_geometry import TargetView
from verl.workers.engine.spec import ShardGeometry


class _Store:
    def __init__(self):
        self.values = {}
        self.registered = []
        self.unregistered = []
        self.batch_gets = []

    def is_exist(self, key):
        return int(key in self.values)

    def put(self, key, value):
        self.values[key] = value
        return 0

    def get(self, key):
        return self.values[key]

    def get_batch(self, keys):
        self.batch_gets.append(tuple(keys))
        return [self.values.get(key) for key in keys]

    def register_buffer(self, ptr, nbytes):
        self.registered.append((ptr, nbytes))
        return 0

    def unregister_buffer(self, ptr):
        self.unregistered.append(ptr)
        return 0


class _Spec:
    def __init__(self, ref, names=None):
        self.ref = ref
        self.names = names

    def select_members(self, names):
        return _Spec(self.ref, tuple(names))


class _Transfer:
    def __init__(self):
        self.payloads = {}
        self.range_reads = []
        self.destination_registration = []
        self.prepared_ranges = 0

    def put_structured_object(self, payload, *, partition):
        key = f"manifest-{len(self.payloads) + 1}"
        self.payloads[key] = payload
        return SimpleNamespace(manifest_key=key)

    def read_spec(self, ref):
        return _Spec(ref)

    def describe(self, spec):
        payload = self.payloads[spec.ref["manifest_key"]]
        return SimpleNamespace(metadata=payload.metadata)

    describe_concurrent = describe

    def prepare_member_ranges(self, spec, ranges, destination):
        self.prepared_ranges += 1
        return spec, tuple(ranges), destination

    def materialize_prepared_ranges_into(self, spec, prepared, destination):
        _old_spec, ranges, _old_destination = prepared
        return self.materialize_ranges_into(
            spec,
            ranges,
            {ranges[0].member_name: destination},
        )

    def materialize_ranges_into(self, spec, ranges, destinations):
        payload = self.payloads[spec.ref["manifest_key"]]
        self.range_reads.append(tuple(item.member_name for item in ranges))
        self.destination_registration.extend(destination.pre_registered for destination in destinations.values())
        for item in ranges:
            source = payload.buffers[item.member_name]
            destination = destinations[item.member_name]
            ctypes.memmove(
                destination.ptr + item.destination_byte_offset,
                (getattr(source, "ptr", None) or source.ctypes.data) + item.source_byte_offset,
                item.byte_length,
            )
        return SimpleNamespace(metadata=payload.metadata, objects=destinations)


def _packed(indices, values):
    geometry = ShardGeometry(global_shape=(8, 8), global_offset=(4, 0), local_shape=(4, 8))
    return pack_sparse_records(
        (("weight", "bfloat16", geometry, indices, values),),
        rank=ParallelRank(dp=1),
        tile_shape=(2, 2),
    )


def test_apply_filters_tile_boundaries_and_preserves_bfloat16_bits():
    indices = torch.tensor([0, 1, 6, 7, 16, 17, 22, 23], dtype=torch.int32)
    bits = torch.tensor([1, 2, 0x7FA5, 0x8001, 3, 4, 0x3F80, 0xFFFF], dtype=torch.uint16)
    packed = _packed(indices, bits.view(torch.bfloat16))
    target = torch.zeros((8, 2), dtype=torch.bfloat16)
    view = TargetView(target, (0, 6), (8, 8), owner=target)
    box = target_box_from_view("weight", view, rank=ParallelRank(tp=3))
    plan = plan_tiled_coo_for_targets(packed.layout, (box,))
    offsets = tuple(int(packed.tile_offsets[index]) for index in plan.offset_indices)
    bound = plan.bind_offsets(offsets)
    fragment_id = str(box.to_fragment().placement_fragment_id)

    coordinates = _compact_stream(packed.local_flat_indices, bound)
    values = _compact_stream(packed.current_values, bound)
    applied = apply_compact_sparse(plan, bound, coordinates, values, {fragment_id: view})

    assert applied == 4
    assert target[4].view(torch.uint16).tolist() == [0x7FA5, 0x8001]
    assert target[6].view(torch.uint16).tolist() == [0x3F80, 0xFFFF]
    assert torch.count_nonzero(target[:4]) == 0


def test_structured_reader_uses_metadata_then_exact_payload_ranges():
    store, transfer = _Store(), _Transfer()
    publisher = StructuredSparsePublisher(store, transfer, namespace="job/model")
    packed = _packed(
        torch.tensor([0, 7, 16, 23], dtype=torch.int32),
        torch.tensor([1, 2, 3, 4], dtype=torch.bfloat16),
    )
    publisher.publish(packed, generation=2, writer_rank=1, writer_world_size=4)
    model = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
    model.weight.data.zero_()
    reader = StructuredSparseReader(
        store,
        transfer,
        namespace="job/model",
        reader_rank=ParallelRank(tp=0),
    )

    result = reader.read_and_apply(model, generation=2, writer_rank=1)

    assert result.changed_elements == 4
    assert result.selected_elements == 4
    assert model.weight[4, 0].item() == 1
    assert model.weight[4, 7].item() == 2
    assert model.weight[6, 0].item() == 3
    assert model.weight[6, 7].item() == 4
    assert transfer.range_reads[0] == ("tile_offsets",)
    assert set(transfer.range_reads[1]) == {"local_flat_indices", "current_values"}
    assert transfer.destination_registration == [True, True, True]

    registrations = tuple(store.registered)
    reader.read_and_apply(model, generation=2, writer_rank=1)
    assert tuple(store.registered) == registrations
    assert store.unregistered == []
    assert transfer.prepared_ranges == 1


def test_empty_generation_publishes_directory_and_reads_no_payload():
    store, transfer = _Store(), _Transfer()
    publisher = StructuredSparsePublisher(store, transfer, namespace="job/model")
    packed = _packed(torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.bfloat16))
    publisher.publish(packed, generation=3, writer_rank=1, writer_world_size=4)
    payload = transfer.payloads["manifest-1"]
    assert set(payload.buffers) == {"tile_offsets"}
    model = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
    before = model.weight.detach().clone()
    reader = StructuredSparseReader(
        store,
        transfer,
        namespace="job/model",
        reader_rank=ParallelRank(tp=0),
    )

    result = reader.read_and_apply(model, generation=3, writer_rank=1)

    assert result.changed_elements == result.selected_elements == 0
    assert torch.equal(model.weight, before)
    assert transfer.range_reads == []


def test_dense_bootstrap_reshards_without_gather():
    store, transfer = _Store(), _Transfer()
    publisher = StructuredSparsePublisher(store, transfer, namespace="job/model")
    geometry = ShardGeometry(global_shape=(8, 8), global_offset=(4, 0), local_shape=(4, 8))
    source = torch.arange(32, dtype=torch.bfloat16)
    packed = pack_dense_records(
        (("weight", "bfloat16", geometry, source),),
        rank=ParallelRank(dp=1),
        tile_shape=(2, 2),
    )
    publisher.publish(packed, generation=1, writer_rank=1, writer_world_size=4)
    model = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
    model.weight.data.zero_()
    reader = StructuredSparseReader(
        store,
        transfer,
        namespace="job/model",
        reader_rank=ParallelRank(tp=0),
    )

    result = reader.read_and_apply(model, generation=1, writer_rank=1)

    assert result.changed_elements == 32
    assert result.selected_elements == 32
    assert torch.equal(model.weight[4:].reshape(-1), source)
    assert torch.count_nonzero(model.weight[:4]) == 0
    assert transfer.range_reads == [("current_values",)]


def test_reader_maps_hf_source_name_to_live_vllm_view():
    class _Mapper:
        @staticmethod
        def apply(items):
            return ((name.replace("model.", "wrapped.", 1), value) for name, value in items)

    class _MappedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wrapped = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
            self.hf_to_vllm_mapper = _Mapper()

    store, transfer = _Store(), _Transfer()
    publisher = StructuredSparsePublisher(store, transfer, namespace="job/mapped")
    geometry = ShardGeometry(global_shape=(8, 8), global_offset=(0, 0), local_shape=(8, 8))
    source = torch.arange(64, dtype=torch.bfloat16)
    packed = pack_dense_records(
        (("model.weight", "bfloat16", geometry, source),),
        rank=ParallelRank(dp=0),
        tile_shape=(2, 2),
    )
    publisher.publish(packed, generation=1, writer_rank=0, writer_world_size=1)
    model = _MappedModel()
    model.wrapped.weight.data.zero_()
    reader = StructuredSparseReader(
        store,
        transfer,
        namespace="job/mapped",
        reader_rank=ParallelRank(tp=0),
    )

    result = reader.read_and_apply(
        model,
        generation=1,
        writer_rank=0,
        writer_world_size=1,
    )

    assert result.selected_elements == 64
    assert torch.equal(model.wrapped.weight.reshape(-1), source)


def test_reader_fetches_writer_ranks_concurrently_then_applies_once():
    class _ConcurrentTransfer(_Transfer):
        def __init__(self):
            super().__init__()
            self.describe_barrier = threading.Barrier(2, timeout=2)

        def describe(self, spec):
            self.describe_barrier.wait()
            return super().describe(spec)

        describe_concurrent = describe

    store, transfer = _Store(), _ConcurrentTransfer()
    publisher = StructuredSparsePublisher(store, transfer, namespace="job/concurrent")
    halves = []
    for writer_rank, row_offset in enumerate((0, 4)):
        geometry = ShardGeometry(
            global_shape=(8, 8),
            global_offset=(row_offset, 0),
            local_shape=(4, 8),
        )
        values = torch.arange(row_offset * 8, (row_offset + 4) * 8, dtype=torch.bfloat16)
        packed = pack_dense_records(
            (("weight", "bfloat16", geometry, values),),
            rank=ParallelRank(dp=writer_rank),
            tile_shape=(2, 2),
        )
        publisher.publish(
            packed,
            generation=1,
            writer_rank=writer_rank,
            writer_world_size=2,
        )
        halves.append(values)

    model = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
    model.weight.data.zero_()
    reader = StructuredSparseReader(
        store,
        transfer,
        namespace="job/concurrent",
        reader_rank=ParallelRank(tp=0),
    )

    batch = reader.read_and_apply_many(model, generation=1, writer_world_size=2)

    assert [result.writer_rank for result in batch.results] == [0, 1]
    assert sum(result.selected_elements for result in batch.results) == 64
    assert torch.equal(model.weight.reshape(-1), torch.cat(halves))
    assert len(store.batch_gets) == 1


def test_reader_validates_destination_staging_configuration():
    with pytest.raises(ValueError, match="destination_staging"):
        StructuredSparseReader(
            _Store(),
            _Transfer(),
            namespace="job/invalid",
            reader_rank=ParallelRank(tp=0),
            destination_staging="unknown",
        )


def test_reader_overwrite_matches_reference_including_nonfinite_bits():
    """Sparse apply must match a full overwrite, including non-finite payloads."""

    bits = torch.tensor([0x7F81, 0xFF80, 0x8000, 0x7FC1], dtype=torch.uint16)
    values = bits.view(torch.bfloat16)
    indices = torch.tensor([0, 7, 16, 23], dtype=torch.int32)
    store, transfer = _Store(), _Transfer()
    publisher = StructuredSparsePublisher(store, transfer, namespace="job/model", source_staging="cpu")
    publisher.publish(_packed(indices, values), generation=2, writer_rank=1, writer_world_size=4)
    model = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
    model.weight.data.zero_()
    reference = torch.zeros_like(model.weight)
    reference.view(-1).index_copy_(0, torch.tensor([32, 39, 48, 55]), values)
    reader = StructuredSparseReader(
        store,
        transfer,
        namespace="job/model",
        reader_rank=ParallelRank(tp=0),
        destination_staging="cpu",
    )
    result = reader.read_and_apply(model, generation=2, writer_rank=1)
    assert result.selected_elements == 4
    assert model.weight.view(torch.uint8).tolist() == reference.view(torch.uint8).tolist()
