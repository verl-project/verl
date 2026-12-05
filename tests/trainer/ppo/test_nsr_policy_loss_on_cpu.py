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

"""CPU tests for Near-boundary Stochastic Rescue policy losses."""

import pytest
import torch

from verl.trainer.ppo.core_algos import compute_policy_loss_gspo, compute_policy_loss_vanilla
from verl.workers.config.actor import ActorConfig, PolicyLossConfig


def _actor_config(
    *,
    loss_mode: str,
    nsr_delta: float | None,
    clip_ratio_low: float = 0.2,
    clip_ratio_high: float = 0.2,
) -> ActorConfig:
    return ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio=0.2,
        clip_ratio_low=clip_ratio_low,
        clip_ratio_high=clip_ratio_high,
        loss_agg_mode="token-mean",
        policy_loss=PolicyLossConfig(loss_mode=loss_mode, nsr_delta=nsr_delta),
    )


def _fixed_rand(values: list[float], seen_shapes: list[tuple[int, ...]] | None = None):
    def rand(shape, *, dtype=None, device=None):
        shape = tuple(shape)
        if seen_shapes is not None:
            seen_shapes.append(shape)
        return torch.tensor(values, dtype=dtype, device=device).reshape(shape)

    return rand


def test_nsr_rescues_only_near_boundary_ratios(monkeypatch):
    ratios = torch.tensor([[1.25, 0.75, 1.1, 2.0]])
    advantages = torch.tensor([[1.0, -1.0, 1.0, 1.0]])
    response_mask = torch.ones_like(advantages)
    old_log_prob = torch.zeros_like(ratios)

    baseline_log_prob = ratios.log().requires_grad_()
    baseline_loss, baseline_metrics = compute_policy_loss_vanilla(
        old_log_prob,
        baseline_log_prob,
        advantages,
        response_mask,
        config=_actor_config(loss_mode="vanilla", nsr_delta=None),
    )
    baseline_loss.backward()

    monkeypatch.setattr(torch, "rand", _fixed_rand([0.0, 1.0, 0.0, 0.0]))
    nsr_log_prob = ratios.log().requires_grad_()
    nsr_loss, nsr_metrics = compute_policy_loss_vanilla(
        old_log_prob,
        nsr_log_prob,
        advantages,
        response_mask,
        config=_actor_config(loss_mode="vanilla", nsr_delta=0.1),
    )
    nsr_loss.backward()

    expected_baseline_grad = torch.tensor([[0.0, 0.0, -1.1, 0.0]]) / 4
    expected_nsr_grad = torch.tensor([[-1.25 * 0.9, 0.75 * 1.1, -1.1, 0.0]]) / 4
    torch.testing.assert_close(baseline_log_prob.grad, expected_baseline_grad)
    torch.testing.assert_close(nsr_log_prob.grad, expected_nsr_grad)
    assert "actor/nsr_rescuefrac" not in baseline_metrics
    assert nsr_metrics["actor/nsr_rescuefrac"] == pytest.approx(0.5)


def test_nsr_samples_per_token_for_gspo(monkeypatch):
    ratios = torch.tensor([[1.00045] * 3, [0.99965] * 3])
    advantages = torch.tensor([[1.0] * 3, [-1.0] * 3])
    response_mask = torch.ones_like(advantages)
    old_log_prob = torch.zeros_like(ratios)
    seen_shapes = []
    # z = 0.999 pulls the first sequence back in and z = 1.001 the second one.
    monkeypatch.setattr(torch, "rand", _fixed_rand([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], seen_shapes))

    log_prob = ratios.log().requires_grad_()
    loss, metrics = compute_policy_loss_gspo(
        old_log_prob,
        log_prob,
        advantages,
        response_mask,
        "seq-mean-token-mean",
        _actor_config(
            loss_mode="gspo",
            nsr_delta=0.001,
            clip_ratio_low=3e-4,
            clip_ratio_high=4e-4,
        ),
    )
    loss.backward()

    assert seen_shapes == [(2, 3)]
    assert torch.all(log_prob.grad[0, [0, 2]] < 0)
    assert torch.all(log_prob.grad[1, [0, 2]] > 0)
    torch.testing.assert_close(log_prob.grad[:, 1], torch.zeros(2))
    assert metrics["actor/nsr_rescuefrac"] == pytest.approx(4 / 6)


@pytest.mark.parametrize("nsr_delta", [-0.1, 0.0, 1.0, 1.1])
def test_nsr_rejects_invalid_delta(nsr_delta):
    values = torch.zeros((1, 1))
    with pytest.raises(ValueError, match="nsr_delta"):
        compute_policy_loss_vanilla(
            values,
            values,
            torch.ones_like(values),
            torch.ones_like(values),
            config=_actor_config(loss_mode="vanilla", nsr_delta=nsr_delta),
        )


def test_disabled_nsr_does_not_sample(monkeypatch):
    def fail_rand(*args, **kwargs):
        raise AssertionError("disabled NSR must not sample noise")

    monkeypatch.setattr(torch, "rand", fail_rand)
    values = torch.zeros((1, 2))
    compute_policy_loss_vanilla(
        values,
        values,
        torch.ones_like(values),
        torch.ones_like(values),
        config=_actor_config(loss_mode="vanilla", nsr_delta=None),
    )


def test_vanilla_loss_runs_with_distillation_config():
    """On-policy distillation passes a DistillationLossConfig, which has no ``policy_loss``; NSR stays off."""
    from verl.workers.config.distillation import DistillationLossConfig

    config = DistillationLossConfig(loss_mode="k1", topk=None, use_policy_gradient=True)
    log_prob = torch.tensor([[0.3, -0.3]])
    _, metrics = compute_policy_loss_vanilla(
        old_log_prob=torch.zeros_like(log_prob),
        log_prob=log_prob,
        advantages=torch.tensor([[1.0, -1.0]]),
        response_mask=torch.ones_like(log_prob),
        loss_agg_mode="token-mean",
        config=config,
    )

    assert "actor/nsr_rescuefrac" not in metrics
