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

import asyncio
import copy
import gc
import os
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, sentinel

import pytest
import torch
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorData

from verl.utils.misc import transferqueue_utils as tqu


async def _noop():
    return None


def _open_fd_count() -> int:
    if not os.path.isdir("/proc/self/fd"):
        pytest.skip("requires Linux /proc file descriptor accounting")
    return len(os.listdir("/proc/self/fd"))


def test_temp_event_loop_releases_file_descriptors():
    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()
    tqu._shutdown_async_bridge_runtime()
    try:
        tqu._run_async_in_temp_loop(_noop)
        before = _open_fd_count()
        for _ in range(32):
            tqu._run_async_in_temp_loop(_noop)
        leaked = _open_fd_count() - before
    finally:
        tqu._shutdown_async_bridge_runtime()
        if gc_was_enabled:
            gc.enable()
        gc.collect()

    assert leaked == 0


def test_async_bridge_loop_reused_between_calls():
    tqu._shutdown_async_bridge_runtime()
    try:
        tqu._run_async_in_temp_loop(_noop)
        first_thread = tqu._ASYNC_BRIDGE_THREAD
        first_loop = tqu._ASYNC_BRIDGE_LOOP

        assert first_thread is not None
        assert first_loop is not None
        assert first_thread.is_alive()
        assert not first_loop.is_closed()

        tqu._run_async_in_temp_loop(_noop)
        assert tqu._ASYNC_BRIDGE_THREAD is first_thread
        assert tqu._ASYNC_BRIDGE_LOOP is first_loop
    finally:
        tqu._shutdown_async_bridge_runtime()


@dataclass
class _BatchMeta:
    global_indexes: list[int]
    partition_ids: list[str]
    field_schema: dict
    extra_info: dict = field(default_factory=dict)

    @property
    def size(self):
        return len(self.global_indexes)

    @property
    def field_names(self):
        return sorted(self.field_schema)

    def copy(self):
        return copy.deepcopy(self)

    def select_fields(self, fields):
        return replace(
            self,
            global_indexes=self.global_indexes.copy(),
            partition_ids=self.partition_ids.copy(),
            field_schema={name: self.field_schema[name] for name in fields},
        )

    def add_fields(self, data):
        self.field_schema.update({name: {} for name in data.keys()})
        return self


@dataclass
class _KVBatchMeta:
    keys: list[str]
    tags: list[dict]
    partition_id: str
    fields: list[str] | None
    extra_info: dict


class _TransferQueueClient:
    def __init__(self):
        self.data = TensorDict({"input": torch.tensor([[2], [4]]), "unused": torch.tensor([[3], [5]])}, batch_size=[2])
        self.metadata = tqu.BatchMeta(
            global_indexes=[11, 31],
            partition_ids=["train"] * 2,
            field_schema={name: {} for name in self.data.keys()},
        )
        self.async_kv_retrieve_meta = AsyncMock(return_value=self.metadata)
        self.async_kv_retrieve_keys = AsyncMock(return_value=["new-first", "new-second"])
        self.async_get_data = AsyncMock(side_effect=self._get_data)
        self.async_put = AsyncMock(side_effect=self._put)

    def _get_data(self, metadata):
        return self.data.select(*metadata.field_names).clone()

    def _put(self, data, metadata):
        return metadata.add_fields(data)


@pytest.fixture
def tq_client(monkeypatch):
    if tqu.BatchMeta.__module__ == tqu.__name__:
        monkeypatch.setattr(tqu, "BatchMeta", _BatchMeta)
        monkeypatch.setattr(tqu, "KVBatchMeta", _KVBatchMeta)
    client = _TransferQueueClient()
    monkeypatch.setattr(tqu, "tq", SimpleNamespace(init=Mock(), get_client=lambda: client))
    monkeypatch.setattr(tqu, "TQ_INITIALIZED", False)
    return client


@pytest.fixture
def kv_meta(tq_client):
    return tqu.KVBatchMeta(
        keys=["first", "second"],
        tags=[{"row": 1}, {"row": 2}],
        partition_id=tq_client.metadata.partition_ids[0],
        fields=["input"],
        extra_info={"stage": "input"},
    )


@pytest.fixture(params=["sync", "async"])
def bridge_mode(request):
    return request.param


def _call_bridge(bridge_mode, func, *args, dispatch_mode=None, **kwargs):
    decorate = tqu.tqbridge(dispatch_mode)
    if bridge_mode == "sync":
        return decorate(func)(*args, **kwargs)

    @decorate
    async def async_func(*args, **kwargs):
        return func(*args, **kwargs)

    return asyncio.run(async_func(*args, **kwargs))


def _process(data):
    return TensorDict({"result": data["input"] + 1, "stage": NonTensorData("updated")}, batch_size=data.batch_size)


@pytest.mark.parametrize("as_keyword", [False, True], ids=["positional", "keyword"])
def test_tqbridge_reuses_kv_metadata(tq_client, kv_meta, bridge_mode, as_keyword, monkeypatch):
    run_async = Mock(wraps=tqu._run_async_in_temp_loop)
    monkeypatch.setattr(tqu, "_run_async_in_temp_loop", run_async)

    def process(data):
        assert set(data.keys()) == {"input", "stage"}
        assert data.get_non_tensor("stage") == "input"
        return _process(data)

    if as_keyword:
        output = _call_bridge(bridge_mode, process, data=kv_meta)
    else:
        output = _call_bridge(bridge_mode, process, kv_meta)

    tq_client.async_kv_retrieve_meta.assert_awaited_once_with(
        keys=["first", "second"], partition_id="train", create=False
    )
    tq_client.async_kv_retrieve_keys.assert_not_awaited()
    assert tq_client.async_get_data.await_count == 1
    assert tq_client.async_put.await_count == 1
    put_data = tq_client.async_put.await_args.kwargs["data"]
    assert list(put_data.keys()) == ["result"]
    torch.testing.assert_close(put_data["result"], torch.tensor([[3], [5]]))
    assert isinstance(output, tqu.KVBatchMeta)
    assert output.keys == kv_meta.keys == ["first", "second"]
    assert output.tags == kv_meta.tags == [{"row": 1}, {"row": 2}]
    assert output.partition_id == kv_meta.partition_id == "train"
    assert output.fields == ["input", "result"]
    assert output.extra_info == {"stage": "updated"}
    assert kv_meta.extra_info == {"stage": "input"}
    assert run_async.call_count <= (2 if bridge_mode == "sync" else 0)


def test_tqbridge_preserves_input_keys_and_tags_when_callback_mutates_them(tq_client, kv_meta, bridge_mode):
    def process(data):
        kv_meta.keys.reverse()
        kv_meta.tags[0]["row"] = 99
        return _process(data)

    output = _call_bridge(bridge_mode, process, kv_meta)

    assert isinstance(output, tqu.KVBatchMeta)
    assert output.keys == ["first", "second"]
    assert output.tags == [{"row": 1}, {"row": 2}]
    tq_client.async_kv_retrieve_meta.assert_awaited_once_with(
        keys=["first", "second"], partition_id="train", create=False
    )
    tq_client.async_kv_retrieve_keys.assert_not_awaited()


@pytest.mark.parametrize("meta_inputs", ["primary_kv", "secondary_kv", "distinct_kv"])
def test_tqbridge_resolves_kv_metadata_by_identity(tq_client, kv_meta, bridge_mode, meta_inputs):
    def process(first, second, *, third):
        assert all(isinstance(data, TensorDict) for data in (first, second, third))
        assert second is not third
        second["input"].add_(1)
        torch.testing.assert_close(third["input"], torch.tensor([[2], [4]]))
        return sentinel.processed

    first = kv_meta if meta_inputs == "primary_kv" else tq_client.metadata
    third = copy.deepcopy(kv_meta) if meta_inputs == "distinct_kv" else kv_meta
    assert _call_bridge(bridge_mode, process, first, kv_meta, third=third) is sentinel.processed
    assert tq_client.async_kv_retrieve_meta.await_count == (2 if meta_inputs == "distinct_kv" else 1)
    assert tq_client.async_get_data.await_count == 3
    tq_client.async_put.assert_not_awaited()
    tq_client.async_kv_retrieve_keys.assert_not_awaited()


def test_tqbridge_isolates_extra_info_when_lookup_returns_shared_metadata(tq_client, kv_meta, bridge_mode):
    kv_meta.fields = None
    other_kv_meta = copy.deepcopy(kv_meta)
    other_kv_meta.extra_info = {"stage": "other"}

    def process(first, second, *, repeated):
        assert first.get_non_tensor("stage") == "input"
        assert second.get_non_tensor("stage") == "other"
        assert repeated.get_non_tensor("stage") == "input"
        return sentinel.processed

    assert _call_bridge(bridge_mode, process, kv_meta, other_kv_meta, repeated=kv_meta) is sentinel.processed
    assert tq_client.async_kv_retrieve_meta.await_count == 2
    assert tq_client.metadata.extra_info == {}


@pytest.mark.parametrize(
    ("indexes", "partition_id"),
    [([31, 11], "train"), ([11, 31], "validation")],
    ids=["changed-index-order", "changed-partition"],
)
def test_tqbridge_retrieves_keys_when_batch_identity_changes(tq_client, kv_meta, bridge_mode, indexes, partition_id):
    def put(data, metadata):
        metadata.global_indexes[:] = indexes
        metadata.partition_ids[:] = [partition_id] * metadata.size
        return metadata.add_fields(data)

    tq_client.async_put.side_effect = put
    output = _call_bridge(bridge_mode, _process, kv_meta)

    assert tq_client.async_kv_retrieve_meta.await_count == 1
    tq_client.async_kv_retrieve_keys.assert_awaited_once_with(global_indexes=indexes, partition_id=partition_id)
    assert isinstance(output, tqu.KVBatchMeta)
    assert output.keys == ["new-first", "new-second"]
    assert output.tags == kv_meta.tags == [{"row": 1}, {"row": 2}]
    assert output.partition_id == partition_id
    assert output.fields == ["input", "result"]
    assert output.extra_info == {"stage": "updated"}


@pytest.mark.parametrize(("indexes", "keys"), [([31], ["new-second"]), ([], [])], ids=["smaller", "empty"])
def test_tqbridge_handles_smaller_write_metadata(tq_client, kv_meta, bridge_mode, indexes, keys):
    def put(data, metadata):
        metadata.add_fields(data)
        return tqu.BatchMeta(
            global_indexes=list(indexes),
            partition_ids=[kv_meta.partition_id] * len(indexes),
            field_schema=copy.deepcopy(metadata.field_schema),
        )

    tq_client.async_put.side_effect = put
    tq_client.async_kv_retrieve_keys.return_value = keys
    output = _call_bridge(bridge_mode, _process, kv_meta)

    assert isinstance(output, tqu.KVBatchMeta)
    assert output.keys == keys
    assert len(output.tags) == len(keys)
    assert output.partition_id == kv_meta.partition_id
    assert output.fields == ["input", "result"]
    assert output.extra_info == {"stage": "updated"}
    tq_client.async_put.assert_awaited_once()
    if indexes:
        tq_client.async_kv_retrieve_keys.assert_awaited_once_with(
            global_indexes=indexes, partition_id=kv_meta.partition_id
        )
    else:
        tq_client.async_kv_retrieve_keys.assert_not_awaited()


def test_tqbridge_batch_meta_uses_no_kv_rpcs(tq_client, bridge_mode):
    output = _call_bridge(bridge_mode, _process, tq_client.metadata)

    assert tq_client.async_get_data.await_count == 1
    assert tq_client.async_put.await_count == 1
    tq_client.async_kv_retrieve_meta.assert_not_awaited()
    tq_client.async_kv_retrieve_keys.assert_not_awaited()
    assert isinstance(output, tqu.BatchMeta)
    assert output.global_indexes == [11, 31]
    assert output.partition_ids == ["train", "train"]
    assert output.field_names == ["input", "result", "unused"]
    assert output.extra_info == {"stage": "updated"}


def test_tqbridge_delegates_postprocess_when_not_collecting(tq_client, kv_meta, bridge_mode, monkeypatch):
    from verl.single_controller.base.decorator import Dispatch

    monkeypatch.setattr(tqu, "_compute_need_collect", Mock(return_value=False))
    postprocess = Mock(return_value=sentinel.postprocessed)
    monkeypatch.setattr(tqu, "_postprocess_common", postprocess)
    output = _process(tq_client.data)

    def process(data):
        assert isinstance(data, TensorDict)
        return output

    assert _call_bridge(bridge_mode, process, kv_meta, dispatch_mode=Dispatch.ONE_TO_ALL) is sentinel.postprocessed

    assert postprocess.call_count == 1
    processed, put_data, need_collect = postprocess.call_args.args
    assert processed is output
    assert put_data is True
    assert need_collect is False
    assert tq_client.async_kv_retrieve_meta.await_count == 1
    assert tq_client.async_get_data.await_count == 1
    tq_client.async_put.assert_not_awaited()
    tq_client.async_kv_retrieve_keys.assert_not_awaited()
