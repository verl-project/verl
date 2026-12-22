# Copyright 2026 Individual Contributor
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

"""Accumulate actual partial losses, without compensating for micro-batch sizes."""

from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import (
    agg_loss,
    compute_entropy_loss,
    compute_policy_loss,
    compute_policy_loss_geo_mean,
)
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.utils import reduce_global_batch_counts
from verl.workers.utils.losses import get_loss_scale_factor

MODES = ["token-mean", "token-sum", "seq-mean-token-mean", "seq-mean-token-sum", "seq-mean-token-sum-norm"]
MASK = torch.arange(7)[None, :] < torch.tensor([7, 1, 4, 0, 2, 6])[:, None]
PARTITIONS = [[list(range(6))], [[0], [3, 2, 5], [4, 1]], [[3], [5], [1], [4], [0], [2]]]


def _run(mode, partitions, *, geo=False, empty=False):
    mask = torch.zeros_like(MASK) if empty else MASK
    leaf = torch.linspace(-0.1, 0.1, 42, dtype=torch.float64).reshape(6, 7).requires_grad_()
    theta = torch.nn.Parameter(torch.tensor(0.2, dtype=torch.float64))
    optimizer = torch.optim.AdamW([theta], lr=0.01)
    logp = leaf + theta * torch.linspace(0.1, 1.0, 42, dtype=torch.float64).reshape(6, 7)
    info = dict(dp_size=1, batch_num_tokens=mask.sum(), global_batch_size=mask.any(-1).sum(), loss_scale_factor=16)
    contributions = []
    for indices in partitions:
        width = max(int(mask[indices].sum(-1).max()), 1)
        part = logp[indices, :width]
        part_mask = mask[indices, :width]
        if geo:
            cfg = SimpleNamespace(clip_ratio=0.4, clip_ratio_low=None, clip_ratio_high=None, global_batch_info=info)
            loss, _ = compute_policy_loss_geo_mean(
                torch.zeros_like(part), part, torch.ones_like(part), part_mask, config=cfg
            )
        else:
            loss = agg_loss(part.square(), part_mask, mode, **info)
        contributions.append(loss)
    total = torch.stack(contributions).sum()
    total.backward()
    gradient, token_gradient = theta.grad.clone(), leaf.grad.clone()
    optimizer.step()
    return total.detach(), gradient, token_gradient, theta.detach()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("partitions", PARTITIONS[1:])
@pytest.mark.parametrize("empty", [False, True])
def test_loss_gradient_and_optimizer_step_match_window(mode, partitions, empty):
    expected = _run(mode, PARTITIONS[0], empty=empty)
    actual = _run(mode, partitions, empty=empty)
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("partitions", PARTITIONS[1:])
@pytest.mark.parametrize("empty", [False, True])
def test_gmpo_loss_gradient_and_optimizer_step_match_window(partitions, empty):
    for actual, expected in zip(
        _run("", partitions, geo=True, empty=empty), _run("", PARTITIONS[0], geo=True, empty=empty), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("nested", [False, True])
def test_global_counts_exclude_padding_rows(nested):
    mask = MASK
    if nested:
        mask = torch.nested.as_nested_tensor([row for row in mask], layout=torch.jagged)
    assert reduce_global_batch_counts(mask, device="cpu", all_reduce=False) == (20, 5)


@pytest.mark.parametrize("batch_info", [{}, {"batch_num_tokens": 20, "global_batch_size": 5}])
def test_drgrpo_requires_fixed_horizon(batch_info):
    with pytest.raises(ValueError, match="loss_scale_factor"):
        agg_loss(MASK.double(), MASK, "seq-mean-token-sum-norm", **batch_info)


def test_window_sequence_mean_requires_global_sequence_count():
    with pytest.raises(ValueError, match="global_batch_size"):
        agg_loss(MASK.double(), MASK, "seq-mean-token-mean", batch_num_tokens=20)


def test_drgrpo_uses_trainer_horizon_and_explicit_override():
    config = SimpleNamespace(loss_agg_mode="seq-mean-token-sum-norm", loss_scale_factor=None)
    data = TensorDict({}, batch_size=1)
    with pytest.raises(ValueError, match="rollout_response_length"):
        get_loss_scale_factor(config, data)
    tu.assign_non_tensor(data, rollout_response_length=256)
    assert get_loss_scale_factor(config, data) == 256
    config.loss_scale_factor = 19
    assert get_loss_scale_factor(config, data) == 19


def test_entropy_helper_accepts_fixed_horizon_and_preserves_token_mean():
    logits = torch.zeros((2, 3, 4), dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[1, 1, 1], [1, 0, 0]], dtype=torch.bool)
    loss = compute_entropy_loss(logits, mask, "seq-mean-token-sum-norm", loss_scale_factor=16)
    expected = 4 * torch.log(torch.tensor(4.0, dtype=torch.float64)) / (2 * 16)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(compute_entropy_loss(logits, mask), torch.log(logits.new_tensor(4)))
    loss.backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("horizon", [None, 0, -1])
def test_entropy_helper_rejects_invalid_fixed_horizon(horizon):
    with pytest.raises(ValueError, match="positive loss_scale_factor"):
        compute_entropy_loss(torch.zeros((1, 3, 4)), torch.ones((1, 3)), "seq-mean-token-sum-norm", horizon)


@pytest.mark.parametrize("width", [3, 8])
@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-sum-norm"])
def test_legacy_policy_loss_fixed_horizon_and_positional_compatibility(width, mode):
    logp = torch.zeros((3, width), dtype=torch.float64)
    logp[:2, :2] = torch.tensor([[1.1, 0.9], [1.05, 1.0]], dtype=logp.dtype).log()
    logp.requires_grad_()
    mask = torch.zeros_like(logp, dtype=torch.bool)
    mask[0, :2] = True
    mask[1, 0] = True
    advantages = torch.full_like(logp, 99.0)
    advantages[0, :2] = torch.tensor([1.0, 2.0], dtype=logp.dtype)
    advantages[1, 0] = -3.0

    # Existing positional callers need no new argument outside Dr.GRPO.
    kwargs = {"loss_scale_factor": 16} if mode == "seq-mean-token-sum-norm" else {}
    result = compute_policy_loss(torch.zeros_like(logp), logp, advantages, mask, 0.2, None, None, 3.0, mode, **kwargs)
    assert len(result) == 4
    loss = result[0]
    denominator = 2 * 16 if mode == "seq-mean-token-sum-norm" else 3
    expected_gradient = -advantages * logp.detach().exp() * mask / denominator
    torch.testing.assert_close(loss, expected_gradient.sum(), rtol=1e-12, atol=1e-12)
    loss.backward()
    torch.testing.assert_close(logp.grad, expected_gradient, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("horizon", [None, 0, -1])
def test_legacy_policy_loss_rejects_missing_or_invalid_horizon(horizon):
    logp = torch.zeros((1, 3))
    kwargs = {} if horizon is None else {"loss_scale_factor": horizon}
    with pytest.raises(ValueError, match="positive loss_scale_factor"):
        compute_policy_loss(
            logp,
            logp,
            torch.ones_like(logp),
            torch.ones_like(logp),
            cliprange=0.2,
            loss_agg_mode="seq-mean-token-sum-norm",
            **kwargs,
        )
