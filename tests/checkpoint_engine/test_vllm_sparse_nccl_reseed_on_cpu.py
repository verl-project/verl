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
"""Exercise sparse vLLM target changes with in-memory rollout weights."""

import asyncio
import sys
from types import SimpleNamespace

import pytest
import torch

from verl.checkpoint_engine import CheckpointEngineRegistry
from verl.checkpoint_engine import vllm_weight_transfer as wt


class _Actor:
    def __init__(self):
        self.w = torch.tensor([[10, 20], [30, 40]], dtype=torch.bfloat16)

    def get_per_tensor_param(self, **kwargs):
        return [("w", self.w)], None

    def prime_delta_snapshots(self):
        self.snapshot = self.w.clone()

    def get_per_tensor_param_delta_shard(self):
        indices = (self.w != self.snapshot).flatten().nonzero().flatten()
        self.prime_delta_snapshots()
        counts = torch.tensor([indices.numel()])
        return [([("w", self.w.shape)], "bfloat16", counts, indices.int(), self.w.flatten()[indices], None)], None


def _replica(actor_id):
    return SimpleNamespace(_ray_actor_id=actor_id, w=torch.zeros(2, 2, dtype=torch.bfloat16))


@pytest.fixture(autouse=True)
def _fake_transport(monkeypatch):
    def trainer_init(*, client, **kwargs):
        def send_weight_chunk(patches):
            for replica in client.server_handles:
                for patch in patches:
                    replica.w.view(-1)[patch.indices.long()] = patch.values

        return SimpleNamespace(send_weight_chunk=send_weight_chunk, shutdown=lambda: None)

    module = "vllm.distributed.weight_transfer"
    factory = SimpleNamespace(trainer_init=trainer_init)
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(WeightTransferTrainerFactory=factory))
    sparse = SimpleNamespace(SparseNCCLTrainerInitInfo=SimpleNamespace, SparseWeightPatch=SimpleNamespace)
    monkeypatch.setitem(sys.modules, f"{module}.sparse_nccl_engine", sparse)
    monkeypatch.setattr(wt, "_broadcast_rendezvous_endpoint", lambda rank: ("127.0.0.1", 29501))
    monkeypatch.setattr(wt.VerlRayVLLMWeightSyncClient, "_fanout", lambda *args: None)


@pytest.fixture(params=[False, True], ids=["seed", "skip_seed"])
def seeded(request):
    actor, s0 = _Actor(), _replica(b"s0")
    ce = CheckpointEngineRegistry.new("vllm_sparse_nccl", bucket_size=1024, is_master=True, skip_seed=request.param)
    if request.param:
        s0.w.copy_(actor.w)
    ce.configure_targets([s0], [2])
    metrics = asyncio.run(ce.send_weights(actor, global_steps=0))
    if request.param:
        assert metrics is None
    else:
        assert metrics["checkpoint_engine/changed_elems"] == 4.0
    assert torch.equal(s0.w, actor.w)
    return ce, actor, s0


def test_scale_up_seeds_current_weights_then_resumes_deltas(seeded):
    ce, actor, s0 = seeded
    s1 = _replica(b"s1")
    actor.w[0, 1] = 99
    ce.configure_targets([s0, s1], [2, 2])
    metrics = asyncio.run(ce.send_weights(actor, global_steps=1))
    assert metrics["checkpoint_engine/changed_elems"] == 4.0
    assert torch.equal(s1.w, actor.w)

    actor.w[1, 0] = 77
    ce.configure_targets([s1, s0], [2, 2])  # Reordering seeded targets still uses the fresh snapshot.
    metrics = asyncio.run(ce.send_weights(actor, global_steps=2))
    assert metrics["checkpoint_engine/changed_elems"] == 1.0
    assert torch.equal(s1.w, actor.w)


@pytest.mark.parametrize("resize", [False, True], ids=["replace", "resize"])
def test_new_target_needs_seed_even_without_changes(seeded, resize):
    ce, actor, s0 = seeded
    target = s0 if resize else _replica(b"s0_new")
    target.w.zero_()
    ce.configure_targets([target], [4 if resize else 2])
    metrics = asyncio.run(ce.send_weights(actor, global_steps=1))
    assert metrics["checkpoint_engine/changed_elems"] == 4.0
    assert torch.equal(target.w, actor.w)


def test_unchanged_targets_keep_delta(seeded):
    ce, actor, s0 = seeded
    actor.w[0, 1] = 99
    ce.configure_targets([s0], [2])
    assert asyncio.run(ce.send_weights(actor, global_steps=1))["checkpoint_engine/changed_elems"] == 1.0
    assert torch.equal(s0.w, actor.w)


def test_scale_down_keeps_delta_but_rejoin_needs_seed(seeded):
    ce, actor, s0 = seeded
    s1 = _replica(b"s1")
    ce.configure_targets([s0, s1], [2, 2])
    asyncio.run(ce.send_weights(actor, global_steps=1))

    actor.w[0, 1] = 99
    ce.configure_targets([s0], [2])
    assert asyncio.run(ce.send_weights(actor, global_steps=2))["checkpoint_engine/changed_elems"] == 1.0
    assert torch.equal(s0.w, actor.w)

    ce.configure_targets([s0, s1], [2, 2])
    assert asyncio.run(ce.send_weights(actor, global_steps=3))["checkpoint_engine/changed_elems"] == 4.0
    assert torch.equal(s1.w, actor.w)


def test_reconfiguration_preserves_initial_skip_and_pending_reseed():
    ce = CheckpointEngineRegistry.new("vllm_sparse_nccl", bucket_size=1024, is_master=True, skip_seed=True)
    actor, s0, s1 = _Actor(), _replica(b"s0"), _replica(b"s1")
    ce.configure_targets([s1], [2])
    ce.configure_targets([s0], [2])
    s0.w.copy_(actor.w)
    assert asyncio.run(ce.send_weights(actor, global_steps=0)) is None

    ce.configure_targets([s0, s1], [2, 2])
    ce.configure_targets([s0], [2])
    s0.w.zero_()
    assert asyncio.run(ce.send_weights(actor, global_steps=1))["checkpoint_engine/changed_elems"] == 4.0
    assert torch.equal(s0.w, actor.w)


def test_failed_reseed_is_retried(seeded, monkeypatch):
    ce, actor, s0 = seeded
    s1 = _replica(b"s1")
    actor.w[0, 1] = 99
    ce.configure_targets([s0, s1], [2, 2])

    def fail(patches):
        raise RuntimeError("failed to send last chunk")

    with monkeypatch.context() as mp:
        mp.setattr(ce._ensure_trainer_engine(actor), "send_weight_chunk", fail)
        with pytest.raises(RuntimeError, match="failed to send last chunk"):
            asyncio.run(ce.send_weights(actor, global_steps=1))

    metrics = asyncio.run(ce.send_weights(actor, global_steps=1))
    assert metrics["checkpoint_engine/changed_elems"] == 4.0
    assert torch.equal(s1.w, actor.w)
