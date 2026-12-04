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
pytest.importorskip("mooncake.structured_object_store")

from mooncake.reshard.weight import ParallelRank

from verl.checkpoint_engine.mooncake_sparse_reshard.codec import pack_sparse_records
from verl.checkpoint_engine.mooncake_sparse_reshard.publisher import StructuredSparsePublisher
from verl.workers.engine.spec import ShardGeometry


class _Store:
    def __init__(self, *, fail_manifest=False):
        self.values = {}
        self.puts = []
        self.fail_manifest = fail_manifest

    def is_exist(self, key):
        return int(key in self.values)

    def put(self, key, value):
        self.puts.append(key)
        if self.fail_manifest and key.startswith("verl_sparse_manifest_"):
            return -1
        self.values[key] = value
        return 0

    def remove(self, key, force=False):
        del force
        self.values.pop(key, None)
        return 0


class _Transfer:
    def __init__(self):
        self.payloads = []
        self.removed = []

    def put_structured_object(self, payload, *, partition):
        self.payloads.append((partition, payload))
        return SimpleNamespace(manifest_key=f"manifest-{len(self.payloads)}")

    def remove_bundle(self, reference):
        self.removed.append(reference.manifest_key)


def _packed():
    geometry = ShardGeometry(global_shape=(4, 4), global_offset=(2, 0), local_shape=(2, 4))
    return pack_sparse_records(
        (
            (
                "weight",
                "bfloat16",
                geometry,
                torch.tensor([0, 7], dtype=torch.int32),
                torch.tensor([1.0, 2.0], dtype=torch.bfloat16),
            ),
        ),
        rank=ParallelRank(dp=1),
        tile_shape=(2, 2),
    )


def test_publisher_orders_payload_before_generation_manifest_and_reuses_layout():
    store, transfer = _Store(), _Transfer()
    publisher = StructuredSparsePublisher(store, transfer, namespace="job/model")
    packed = _packed()

    first = publisher.publish(packed, generation=2, writer_rank=1, writer_world_size=4)
    second = publisher.publish(packed, generation=3, writer_rank=1, writer_world_size=4)

    assert len(transfer.payloads) == 2
    assert store.puts.count(first.layout_key) == 1
    assert store.values[first.manifest_slot] == b"manifest-1"
    assert store.values[second.manifest_slot] == b"manifest-2"
    assert first.layout_digest == second.layout_digest
    assert len(publisher._layout_encodings) == 1

    _partition, payload = transfer.payloads[0]
    assert payload.metadata["layout_key"] == first.layout_key
    assert payload.metadata["changed_elements"] == 2
    assert set(payload.buffers) == {"tile_offsets", "local_flat_indices", "current_values"}
    for name, tensor in packed.members().items():
        raw = payload.buffers[name]
        expected = tensor.detach().contiguous().view(torch.uint8).numpy()
        assert raw.dtype == expected.dtype
        assert raw.tobytes() == expected.tobytes()

    publisher.release(generation=2, writer_rank=1)
    assert transfer.removed == ["manifest-1"]
    assert first.manifest_slot not in store.values


def test_manifest_failure_removes_the_unpublished_bundle():
    store, transfer = _Store(fail_manifest=True), _Transfer()
    publisher = StructuredSparsePublisher(store, transfer, namespace="job/model")

    with pytest.raises(RuntimeError, match="manifest publish failed"):
        publisher.publish(_packed(), generation=2, writer_rank=1, writer_world_size=4)

    assert transfer.removed == ["manifest-1"]
    assert publisher._references == {}


def test_active_generation_cannot_be_overwritten():
    store, transfer = _Store(), _Transfer()
    publisher = StructuredSparsePublisher(store, transfer, namespace="job/model")
    publisher.publish(_packed(), generation=2, writer_rank=1, writer_world_size=4)

    with pytest.raises(RuntimeError, match="still published"):
        publisher.publish(_packed(), generation=2, writer_rank=1, writer_world_size=4)

    assert len(transfer.payloads) == 1


def test_publisher_validates_source_staging_configuration():
    store, transfer = _Store(), _Transfer()

    with pytest.raises(ValueError, match="source_staging"):
        StructuredSparsePublisher(store, transfer, namespace="job/model", source_staging="unknown")
    with pytest.raises(ValueError, match="pre_registered"):
        StructuredSparsePublisher(
            store,
            transfer,
            namespace="job/model",
            pre_registered=True,
            source_staging="cpu",
        )


def test_cpu_source_staging_publishes_raw_uint8_bytes():
    store, transfer = _Store(), _Transfer()
    publisher = StructuredSparsePublisher(store, transfer, namespace="job/model", source_staging="cpu")
    packed = _packed()
    publisher.publish(packed, generation=2, writer_rank=1, writer_world_size=4)
    _partition, payload = transfer.payloads[0]
    for name, tensor in packed.members().items():
        raw = payload.buffers[name]
        expected = tensor.detach().contiguous().view(torch.uint8).numpy()
        assert raw.dtype == expected.dtype
        assert raw.tobytes() == expected.tobytes()
