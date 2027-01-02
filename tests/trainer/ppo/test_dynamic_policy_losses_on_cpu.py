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

"""CPU coverage for dynamically selected policy losses."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from verl.trainer.ppo.core_algos import (
    compute_policy_loss_dppo_kl,
    compute_policy_loss_dro,
    compute_policy_loss_vanilla,
)
from verl.workers.config.actor import ActorConfig, PolicyLossConfig


def _actor_config(*, loss_mode: str, dro_beta=None) -> ActorConfig:
    return ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio=0.2,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        loss_agg_mode="token-mean",
        policy_loss=PolicyLossConfig(loss_mode=loss_mode, dro_beta=dro_beta),
    )


@pytest.mark.parametrize(
    "dtype,old,current",
    [(torch.bfloat16, -0.01, -0.001), (torch.float16, -0.006, -0.0001), (torch.float32, -0.0043, -2.5e-8)],
)
def test_dppo_kl_clipping_near_probability_one(dtype, old, current):
    config = ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio_low=0.05,
        clip_ratio_high=0.05,
        policy_loss=PolicyLossConfig(loss_mode="dppo_kl"),
    )
    # The first two changes are inside the KL threshold. The last two are outside,
    # but only the positive advantage should be clipped when probability increases.
    old_log_prob = torch.tensor([[old, -0.001, -0.02, -0.02]], dtype=dtype)
    log_prob = torch.tensor([[current, -0.053, -0.00001, -0.00001]], dtype=dtype, requires_grad=True)
    advantages = torch.tensor([[1.0, -1.0, 1.0, -1.0]])
    loss, metrics = compute_policy_loss_dppo_kl(
        old_log_prob, log_prob, advantages, torch.ones_like(advantages), config=config
    )
    loss.backward()

    assert metrics["actor/pg_clipfrac"] == pytest.approx(0.25)
    ratio = (log_prob.detach() - old_log_prob).exp()
    expected_grad = -advantages * ratio * torch.tensor([[1, 1, 0, 1]]) / 4
    torch.testing.assert_close(log_prob.grad, expected_grad.to(dtype))


def test_dro_matches_direct_formula_and_requires_positive_beta():
    old_log_prob = torch.tensor([[-1.0, -0.7, -0.2]])
    log_prob = torch.tensor([[-0.8, -0.9, -0.1]], requires_grad=True)
    advantages = torch.tensor([[2.0, -1.5, 9.0]])
    response_mask = torch.tensor([[1.0, 1.0, 0.0]])
    beta = 0.05
    config = _actor_config(loss_mode="dro", dro_beta=beta)

    loss, _ = compute_policy_loss_dro(old_log_prob, log_prob, advantages, response_mask, "token-mean", config)
    log_ratio = log_prob - old_log_prob
    expected = (-(log_prob * advantages - 0.5 * beta * log_ratio.square()) * response_mask).sum()
    expected = expected / response_mask.sum()
    torch.testing.assert_close(loss, expected)

    with pytest.raises(ValueError, match="dro_beta"):
        compute_policy_loss_dro(
            old_log_prob,
            log_prob,
            advantages,
            response_mask,
            "token-mean",
            _actor_config(loss_mode="dro"),
        )


def test_vanilla_metrics_as_tensors_matches_floats_and_traces():
    old_log_prob = torch.tensor([[-1.0, -0.7, -0.2, -2.0]])
    log_prob = torch.tensor([[-0.5, -1.4, -0.1, -0.4]])
    advantages = torch.tensor([[2.0, -1.5, 0.5, -3.0]])
    response_mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    config = _actor_config(loss_mode="vanilla")

    loss, metrics = compute_policy_loss_vanilla(old_log_prob, log_prob, advantages, response_mask, config=config)
    loss_t, metrics_t = compute_policy_loss_vanilla(
        old_log_prob, log_prob, advantages, response_mask, config=config, metrics_as_tensors=True
    )
    torch.testing.assert_close(loss_t, loss)
    assert all(isinstance(value, float) for value in metrics.values())
    for key, value in metrics_t.items():
        assert isinstance(value, torch.Tensor) and value.dim() == 0
        assert value.item() == pytest.approx(metrics[key])

    # Traceable: no .item() in the graph, and the token count stays an input instead of a frozen constant.
    def step(batch_num_tokens):
        config.global_batch_info["batch_num_tokens"] = batch_num_tokens
        loss, metrics = compute_policy_loss_vanilla(
            old_log_prob, log_prob, advantages, response_mask, config=config, metrics_as_tensors=True
        )
        return loss, metrics["actor/ppo_kl"]

    gm = make_fx(step)(torch.tensor(3.0))
    assert not any("_local_scalar_dense" in str(node.target) for node in gm.graph.nodes)
    for count in (3.0, 6.0):
        for got, expected in zip(gm(torch.tensor(count)), step(torch.tensor(count)), strict=True):
            torch.testing.assert_close(got, expected)
