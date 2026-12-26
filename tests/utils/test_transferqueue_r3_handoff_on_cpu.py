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

import pytest
import torch
from tensordict import TensorDict

from verl.utils.misc import transferqueue_utils as tqu

tq_client = pytest.importorskip("transfer_queue.client")


class _Actor:
    @tqu.tqbridge()
    def compute_log_prob(self, data):
        assert tqu._R3_HANDOFF_KEY not in data.keys()
        return data.to_dict()

    @tqu.tqbridge()
    def update_actor(self, data):
        assert tqu._R3_HANDOFF_KEY not in data.keys()
        return data.to_dict()


class _Storage:
    def __init__(self):
        self.calls = []
        self.version = 0

    async def async_kv_retrieve_meta(self, *, keys, partition_id, create):
        assert not create
        return tqu.BatchMeta(
            global_indexes=[int(key) for key in keys],
            partition_ids=[partition_id] * len(keys),
            field_schema={"routed_experts": {}, "old_log_probs": {}},
        )

    async def get_data(self, meta):
        fields = tuple(meta.field_names)
        self.calls.append((tuple(meta.global_indexes), fields))
        n = meta.size
        data = TensorDict({}, batch_size=[n])
        if "routed_experts" in fields:
            rows = [torch.full((key + 1,), self.version + key, dtype=torch.int16) for key in meta.global_indexes]
            data["routed_experts"] = torch.nested.nested_tensor(rows, layout=torch.jagged)
        if "old_log_probs" in fields:
            data["old_log_probs"] = torch.full((n,), self.version)
        return data


@pytest.fixture
def storage(monkeypatch):
    result = _Storage()
    monkeypatch.setattr(tqu, "TQ_INITIALIZED", True)
    client = object.__new__(tq_client.AsyncTransferQueueClient)
    client.client_id = "cpu-handoff-test"
    client.storage_manager = result
    monkeypatch.setattr(client, "async_kv_retrieve_meta", result.async_kv_retrieve_meta)
    monkeypatch.setattr(tqu.tq, "get_client", lambda: client)
    yield result
    tqu._shutdown_async_bridge_runtime()


def _call(phase, token="rollout-1", limit=1024, rows=("1", "2"), partition="train", fields=None, extra_info=None):
    meta = tqu.KVBatchMeta(
        keys=list(rows), tags=[{} for _ in rows], partition_id=partition, fields=fields, extra_info=extra_info or {}
    )
    handoff = (token, limit) if token else None
    with tqu.routed_experts_handoff(meta, handoff):
        result = phase(data=meta)
    assert tqu._R3_HANDOFF_KEY not in meta.extra_info
    return result


def test_handoff_skips_only_routes_and_protects_against_mutation(storage):
    actor = _Actor()
    original = _call(actor.compute_log_prob)
    expected = original["routed_experts"].values().clone()
    original["routed_experts"].values().fill_(127)
    storage.version = 20
    updated = _call(actor.update_actor)
    torch.testing.assert_close(updated["routed_experts"].values(), expected)
    assert updated["old_log_probs"].tolist() == [20, 20]
    assert len(storage.calls) == 2
    assert set(storage.calls[0][1]) == {"routed_experts", "old_log_probs"}
    assert storage.calls[1] == ((1, 2), ("old_log_probs",))


@pytest.mark.parametrize("update_token", ["rollout-1", "new-rollout"])
def test_reference_call_preserves_routes_without_reusing_them(storage, update_token):
    actor = _Actor()
    original = _call(actor.compute_log_prob)["routed_experts"].values().clone()
    cached = getattr(actor, tqu._R3_CACHE_ATTR)
    storage.version = 20

    # The colocated reference policy reads its own rows without a handoff.
    reference = _call(actor.compute_log_prob, token=None, rows=("2", "1"), extra_info={"no_lora_adapter": True})
    assert reference["routed_experts"].values().min().item() == 21
    assert storage.calls[-1][0] == (2, 1)
    assert getattr(actor, tqu._R3_CACHE_ATTR) is cached

    updated = _call(actor.update_actor, token=update_token)
    assert updated["old_log_probs"].tolist() == [20, 20]
    assert len(storage.calls) == 3
    if update_token == "rollout-1":
        torch.testing.assert_close(updated["routed_experts"].values(), original)
        assert storage.calls[-1] == ((1, 2), ("old_log_probs",))
    else:
        assert updated["routed_experts"].values().min().item() == 21
        assert "routed_experts" in storage.calls[-1][1]
    assert getattr(actor, tqu._R3_CACHE_ATTR) is None


def test_untagged_actor_anchor_still_discards_old_handoff(storage):
    actor = _Actor()
    _call(actor.compute_log_prob)
    _call(actor.compute_log_prob, token=None)
    assert getattr(actor, tqu._R3_CACHE_ATTR) is None
    _call(actor.update_actor)
    assert "routed_experts" in storage.calls[-1][1]


def test_failed_reference_call_discards_handoff(storage, monkeypatch):
    actor = _Actor()
    _call(actor.compute_log_prob)

    def fail_conversion(_data):
        raise RuntimeError("reference conversion failed")

    with monkeypatch.context() as patch:
        patch.setattr(tqu, "_normalize_tq_position_ids", fail_conversion)
        with pytest.raises(RuntimeError, match="reference conversion failed"):
            _call(actor.compute_log_prob, token=None, extra_info={"no_lora_adapter": True})

    assert getattr(actor, tqu._R3_CACHE_ATTR) is None
    _call(actor.update_actor)
    assert "routed_experts" in storage.calls[-1][1]


@pytest.mark.parametrize(
    "change",
    [
        {"token": "new-rollout-same-rows"},
        {"rows": ("2", "1")},
        {"partition": "other-partition"},
        {"token": None},
    ],
)
def test_mismatched_handoff_reads_current_routes(storage, change):
    actor = _Actor()
    _call(actor.compute_log_prob)
    storage.version = 20
    data = _call(actor.update_actor, **change)
    assert data["routed_experts"].values().min().item() == 21
    assert "routed_experts" in storage.calls[-1][1]


def test_budget_cap_counts_jagged_metadata(storage):
    actor = _Actor()
    # Values use 10 bytes; the offsets also count toward the per-worker budget.
    _call(actor.compute_log_prob, limit=10)
    _call(actor.update_actor, limit=10)
    assert "routed_experts" in storage.calls[-1][1]


def test_update_consumes_handoff_and_handles_routes_only(storage):
    actor = _Actor()
    _call(actor.compute_log_prob)
    _call(actor.update_actor, fields=["routed_experts"])
    assert len(storage.calls) == 1
    _call(actor.update_actor)
    assert len(storage.calls) == 2 and "routed_experts" in storage.calls[-1][1]


def test_no_handoff_default_reads_both_phases(storage):
    actor = _Actor()
    _call(actor.compute_log_prob, token=None)
    _call(actor.update_actor, token=None)
    assert len(storage.calls) == 2
    assert all("routed_experts" in fields for _, fields in storage.calls)


def test_separate_workers_do_not_share_handoffs(storage):
    _call(_Actor().compute_log_prob)
    _call(_Actor().update_actor)
    assert len(storage.calls) == 2
    assert all("routed_experts" in fields for _, fields in storage.calls)


def test_failed_anchor_does_not_leave_a_handoff(storage):
    class FailingActor(_Actor):
        @tqu.tqbridge()
        def compute_log_prob(self, data):
            raise RuntimeError("anchor failed")

    actor = FailingActor()
    with pytest.raises(RuntimeError, match="anchor failed"):
        _call(actor.compute_log_prob)
    _call(actor.update_actor)
    assert len(storage.calls) == 2 and "routed_experts" in storage.calls[-1][1]


def test_conversion_failure_drops_cached_routes(storage, monkeypatch):
    actor = _Actor()

    def fail_conversion(_data):
        assert getattr(actor, tqu._R3_CACHE_ATTR) is not None
        raise RuntimeError("conversion failed")

    with monkeypatch.context() as patch:
        patch.setattr(tqu, "_normalize_tq_position_ids", fail_conversion)
        with pytest.raises(RuntimeError, match="conversion failed"):
            _call(actor.compute_log_prob)

    assert getattr(actor, tqu._R3_CACHE_ATTR, None) is None
    _call(actor.update_actor)
    assert "routed_experts" in storage.calls[-1][1]


def test_publication_failure_drops_cached_routes(storage, monkeypatch):
    class PublishingActor(_Actor):
        @tqu.tqbridge()
        def compute_log_prob(self, data):
            return data.select("old_log_probs")

    actor = PublishingActor()

    async def fail_put(**_kwargs):
        assert getattr(actor, tqu._R3_CACHE_ATTR) is not None
        raise RuntimeError("publication failed")

    monkeypatch.setattr(tqu.tq.get_client(), "async_put", fail_put)
    with pytest.raises(RuntimeError, match="publication failed"):
        _call(actor.compute_log_prob)

    assert getattr(actor, tqu._R3_CACHE_ATTR, None) is None
    _call(actor.update_actor)
    assert "routed_experts" in storage.calls[-1][1]
