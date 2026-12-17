# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Individual Contributor
"""Check the shared actor stream and the request envelopes used for offline vLLM tests."""

from unittest.mock import Mock, call

import pytest
import torch

from tests.workers.rollout.rollout_vllm.weight_transfer.checkpoint import (
    CheckpointActor,
    iter_weights,
    write_checkpoint,
)
from tests.workers.rollout.rollout_vllm.weight_transfer.reference import (
    OfflineWeightSyncClient,
    Reference,
    WeightInspector,
    check_update,
    weight_snapshot,
)


def test_update_detects_stale_expert_on_second_rank():
    experts = torch.zeros(8, 4, 2, dtype=torch.bfloat16).transpose(1, 2)
    worker = Mock(rank=1)
    worker.get_model.return_value.state_dict.return_value = {"experts.w13_weight": experts}
    llm = Mock()
    llm.collective_rpc.side_effect = lambda method: [WeightInspector.weight_digests(worker), (0, {"w": "unchanged"})]
    reference = Reference([], weight_snapshot(llm, 2))

    # A single changed value in an unrouted expert must fail before generation.
    experts[-1, -1, -1] = 1
    with pytest.raises(AssertionError, match="Update 3, TP rank 1: experts.w13_weight"):
        check_update(llm, reference, 3)
    llm.generate.assert_not_called()


@pytest.mark.parametrize("ranks", [[0], [0, 0], [0, 2]])
def test_snapshot_requires_all_tp_ranks(ranks):
    llm = Mock()
    llm.collective_rpc.return_value = [(rank, {"w": "unchanged"}) for rank in ranks]
    with pytest.raises(AssertionError, match="TP ranks"):
        weight_snapshot(llm, 2)


def test_checkpoint_actor_replays_weight_stream(tmp_path):
    shapes = {"model.norm.weight": (64,), "lm_head.weight": (32, 64)}
    write_checkpoint(tmp_path, shapes)
    first = dict(iter_weights(tmp_path, torch.device("cpu")))
    assert first.keys() == shapes.keys()
    for name, tensor in first.items():
        assert tensor.shape == shapes[name]
        assert tensor.dtype == torch.bfloat16
    assert first["model.norm.weight"].min() > 0.8
    assert 0 < first["lm_head.weight"].abs().max() < 0.03
    write_checkpoint(tmp_path, shapes)
    actor = CheckpointActor(tmp_path, torch.device("cpu"))
    weights, adapter = actor.get_per_tensor_param(layered_summon=False, base_sync_done=True)
    assert adapter is None
    second = dict(weights)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    write_checkpoint(tmp_path, shapes, seed=42)
    changed = dict(iter_weights(tmp_path, torch.device("cpu")))
    assert not torch.equal(changed["lm_head.weight"], first["lm_head.weight"])


def test_offline_client_forwards_native_requests():
    llm = Mock()
    client = OfflineWeightSyncClient(llm, total_workers=1)
    client.init_weight_transfer_engine({"packed": True})
    client.start_weight_update()
    client.update_weights({"names": ["lm_head.weight"]})
    client.finish_weight_update()
    client.shutdown_weight_transfer_engine()
    assert llm.mock_calls == [
        call.init_weight_transfer_engine({"init_info": {"packed": True}}),
        call.start_weight_update(),
        call.update_weights({"update_info": {"names": ["lm_head.weight"]}}),
        call.finish_weight_update(None),
        call.shutdown_weight_transfer_engine(),
    ]
