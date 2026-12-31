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
from omegaconf import OmegaConf
from torch.fx.experimental.proxy_tensor import make_fx

from verl.trainer.main_ppo import run_ppo
from verl.trainer.ppo.core_algos import (
    compute_policy_loss_dro,
    compute_policy_loss_vanilla,
    get_policy_loss_fn,
)
from verl.trainer.utils.config import _validate_repo_r_config
from verl.workers.config.actor import ActorConfig, PolicyLossConfig


@pytest.mark.parametrize("algorithm_bypass,actor_bypass", [(True, False), (False, True), (False, False)])
def test_repo_r_requires_non_bypass_rollout_correction(algorithm_bypass, actor_bypass):
    config = OmegaConf.create(
        {
            "algorithm": {"rollout_correction": {"bypass_mode": algorithm_bypass}},
            "actor_rollout_ref": {
                "actor": {"policy_loss": {"loss_mode": "repo_r", "rollout_correction": {"bypass_mode": actor_bypass}}}
            },
        }
    )
    if algorithm_bypass or actor_bypass:
        with pytest.raises(ValueError, match="REPO-R requires rollout_correction.bypass_mode=False"):
            _validate_repo_r_config(config)
        # Recipe callers may invoke run_ppo directly without CLI validation.
        with pytest.raises(ValueError, match="REPO-R requires rollout_correction.bypass_mode=False"):
            run_ppo(config, task_runner_class=None)
    else:
        _validate_repo_r_config(config)


def _actor_config(*, loss_mode: str, dro_beta=None, repo_r_zeta=0.01) -> ActorConfig:
    return ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio=0.2,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        loss_agg_mode="token-mean",
        policy_loss=PolicyLossConfig(loss_mode=loss_mode, dro_beta=dro_beta, repo_r_zeta=repo_r_zeta),
    )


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


@pytest.mark.parametrize("zeta", [0.0, 0.025, -0.025])
def test_repo_r_matches_rescaled_ppo_loss_and_gradient(zeta):
    old_logp = torch.tensor([[-4.0, -4.0, -50.0, -2.0]])
    logp = torch.tensor([[-3.9, -4.1, -50.0, -2.0]], requires_grad=True)
    advantages = torch.tensor([[1.0, -1.0, -1.0, 19.0]])
    mask = torch.tensor([[True, True, True, False]])
    rollout_weights = torch.tensor([[0.5, 1.2, 1.0, 0.0]])
    config = _actor_config(loss_mode="repo_r", repo_r_zeta=zeta)

    actual, actual_metrics = get_policy_loss_fn("repo_r")(
        old_logp, logp, advantages, mask, config=config, rollout_is_weights=rollout_weights, metrics_as_tensors=True
    )
    expected_advantages = torch.tensor([[1 + 3.9 * zeta, -1 + 4.1 * zeta, min(0.0, -1 + 50 * zeta), 0.0]])
    expected, expected_metrics = compute_policy_loss_vanilla(
        old_logp,
        logp,
        expected_advantages,
        mask,
        config=config,
        rollout_is_weights=rollout_weights,
        metrics_as_tensors=True,
    )

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_metrics, expected_metrics)
    torch.testing.assert_close(torch.autograd.grad(actual, logp)[0], torch.autograd.grad(expected, logp)[0])


@pytest.mark.parametrize("zeta", [float("nan"), float("inf"), -0.06, 0.06])
def test_repo_r_rejects_invalid_coefficient(zeta):
    with pytest.raises(ValueError, match="repo_r_zeta"):
        PolicyLossConfig(loss_mode="repo_r", repo_r_zeta=zeta)
