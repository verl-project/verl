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

"""IS normalization must only involve ranks that participate in the policy loss."""

import math
from dataclasses import replace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict

from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.trainer.ppo.core_algos import POLICY_LOSS_REGISTRY
from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_weights
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.torch_functional import distributed_masked_mean
from verl.workers.config.actor import ActorConfig, PolicyLossConfig
from verl.workers.utils.losses import ppo_loss


def _inputs(length, raw_weight, is_level, loss_type, dp_size, batch_num_tokens):
    log_ratio = math.log(raw_weight)
    if is_level == "sequence":
        log_ratio /= length
    config = ActorConfig(
        strategy="megatron",
        rollout_n=1,
        policy_loss=PolicyLossConfig(
            loss_mode="bypass_mode",
            rollout_correction=RolloutCorrectionConfig(
                bypass_mode=True,
                loss_type=loss_type,
                rollout_is=is_level,
                rollout_is_threshold=4.0,
                rollout_is_batch_normalize=True,
            ),
        ),
        loss_agg_mode="token-mean",
        entropy_coeff=0.0,
        use_kl_loss=False,
    )
    data = TensorDict(
        {
            "prompts": torch.tensor([[1]]),
            "responses": torch.arange(2, length + 2).unsqueeze(0),
            "attention_mask": torch.ones(1, length + 1, dtype=torch.int64),
            "response_mask": torch.ones(1, length, dtype=torch.int64),
            "old_log_probs": torch.full((1, length), -2.0 - log_ratio),
            "advantages": torch.ones(1, length),
        },
        batch_size=[1],
    )
    tu.assign_non_tensor(data, dp_size=dp_size, batch_num_tokens=batch_num_tokens, global_batch_size=dp_size)
    log_probs = torch.full((length + 1,), -2.0, requires_grad=True)
    return config, log_probs, data


def _check_loss(length, raw_weight, is_level, loss_type, mean_weight, dp_size, batch_num_tokens, dp_group=None):
    config, log_probs, data = _inputs(length, raw_weight, is_level, loss_type, dp_size, batch_num_tokens)
    loss, metrics = ppo_loss(config, {"log_probs": log_probs}, data, dp_group=dp_group)
    loss.backward()

    scale = dp_size / batch_num_tokens
    if loss_type == "reinforce":
        normalized_weight = raw_weight / mean_weight
        expected_loss = 2.0 * normalized_weight * length * scale
        expected_gradient = torch.full_like(log_probs, -normalized_weight * scale)
    else:
        token_ratio = raw_weight if is_level == "token" else raw_weight ** (1.0 / length)
        clipped_ratio = min(token_ratio, 1.0 + config.clip_ratio)
        expected_loss = -clipped_ratio * length * scale
        expected_gradient = torch.full_like(log_probs, -token_ratio * scale if token_ratio == clipped_ratio else 0.0)
    expected_gradient[-1] = 0.0  # The final model position does not predict a response token.

    torch.testing.assert_close(loss.detach(), torch.tensor(expected_loss), rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(log_probs.grad, expected_gradient, rtol=2e-6, atol=2e-6)
    assert metrics["rollout_corr/rollout_is_batch_norm_factor"].aggregate() == pytest.approx(mean_weight, rel=2e-6)
    return loss.detach()


def _pipeline_worker(rank, rendezvous_file):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=15)
    dist.init_process_group("gloo", rank=rank, world_size=4, init_method=f"file://{rendezvous_file}", timeout=timeout)
    try:
        dp_group = dist.new_group(ranks=[2, 3], timeout=timeout)

        # Omitting the optional group must still reduce across WORLD.
        world_mean = distributed_masked_mean(torch.tensor([rank + 1.0, 99.0]), torch.tensor([1.0, 0.0]))
        torch.testing.assert_close(world_mean, torch.tensor(2.5))
        # Direct callers without a logical DP size retain default WORLD normalization.
        for is_level in ("token", "sequence"):
            weights, metrics = compute_rollout_correction_weights(
                torch.tensor([[math.log(rank + 1.0)]]),
                torch.ones(1, 1),
                rollout_is=is_level,
                rollout_is_threshold=4.0,
                rollout_is_batch_normalize=True,
            )
            torch.testing.assert_close(weights, torch.tensor([[(rank + 1.0) / 2.5]]))
            assert metrics["rollout_is_batch_norm_factor"] == pytest.approx(2.5)

        for is_level in ("token", "sequence"):
            for loss_type in ("reinforce", "ppo_clip"):
                if rank < 2:
                    # Earlier PP stages wait for backward data instead of entering the loss.
                    dist.recv(torch.empty(1), src=rank + 2)
                else:
                    length = 2 if rank == 2 else 3
                    raw_weight = 1.0 if rank == 2 else 3.0
                    # Unequal lengths distinguish the token mean from the sequence mean.
                    mean_weight = 11.0 / 5.0 if is_level == "token" else 2.0
                    loss = _check_loss(length, raw_weight, is_level, loss_type, mean_weight, 2, 5, dp_group)
                    dist.send(loss.reshape(1), dst=rank - 2)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo is required")
def test_bypass_loss_normalization_uses_dp_group(tmp_path):
    mp.spawn(_pipeline_worker, args=(str(tmp_path / "pipeline_rendezvous"),), nprocs=4, join=True)


def _singleton_pipeline_worker(rank, rendezvous_file, group_kind):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=f"file://{rendezvous_file}", timeout=timedelta(seconds=15)
    )
    try:
        group = None if group_kind == "none" else dist.group.WORLD
        for is_level in ("token", "sequence"):
            for loss_type in ("reinforce", "ppo_clip"):
                if rank == 0:
                    # Pure PP: the earlier stage never enters the loss collective.
                    dist.recv(torch.empty(1), src=1)
                else:
                    loss = _check_loss(3, 3.0, is_level, loss_type, 3.0, 1, 3, group)
                    dist.send(loss.reshape(1), dst=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo is required")
@pytest.mark.parametrize("group_kind", ["none", "world"])
def test_singleton_dp_normalization_does_not_join_world(tmp_path, group_kind):
    mp.spawn(
        _singleton_pipeline_worker,
        args=(str(tmp_path / "singleton_rendezvous"), group_kind),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("is_level", ["token", "sequence"])
@pytest.mark.parametrize("initialize_distributed", [False, True])
def test_bypass_loss_normalization_with_default_group(is_level, initialize_distributed, tmp_path):
    if initialize_distributed and (not dist.is_available() or not dist.is_gloo_available()):
        pytest.skip("Gloo is required")
    assert not dist.is_initialized()
    if initialize_distributed:
        dist.init_process_group(
            "gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'single_rank_rendezvous'}"
        )
    try:
        _check_loss(3, 3.0, is_level, "reinforce", 3.0, 1, 3)
    finally:
        if initialize_distributed:
            dist.destroy_process_group()


def test_ppo_loss_preserves_custom_policy_signature(monkeypatch):
    def custom_policy(old_log_prob, log_prob, advantages, response_mask, loss_agg_mode, config, rollout_is_weights):
        return -(log_prob * response_mask).sum(), {}

    monkeypatch.setitem(POLICY_LOSS_REGISTRY, "custom_without_dp_group", custom_policy)
    config, log_probs, data = _inputs(3, 1.0, "token", "reinforce", 1, 3)
    config = replace(config, policy_loss=replace(config.policy_loss, loss_mode="custom_without_dp_group"))
    loss, _ = ppo_loss(config, {"log_probs": log_probs}, data)
    torch.testing.assert_close(loss.detach(), torch.tensor(6.0))
