# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Individual Contributor
"""Check the shared actor stream and the request envelopes used for offline vLLM tests."""

from unittest.mock import Mock, call

import torch

from tests.workers.rollout.rollout_vllm.weight_transfer.checkpoint import (
    CheckpointActor,
    iter_weights,
    write_checkpoint,
)
from tests.workers.rollout.rollout_vllm.weight_transfer.reference import OfflineWeightSyncClient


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
