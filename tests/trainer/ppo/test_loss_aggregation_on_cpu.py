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

"""CPU coverage for loss aggregation modes."""

import warnings

import pytest
import torch

from verl.trainer.ppo.core_algos import (
    agg_loss,
    compute_entropy_loss,
    compute_policy_loss_gspo,
    compute_policy_loss_sapo,
    compute_policy_loss_vanilla,
    compute_value_loss,
)
from verl.workers.config.actor import ActorConfig


def test_token_sum_masks_tokens_and_scales_for_dp():
    loss_mat = torch.tensor([[1.0, 2.0, 30.0], [4.0, 50.0, 6.0]])
    loss_mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])

    loss = agg_loss(loss_mat, loss_mask, loss_agg_mode="token-sum", dp_size=4)

    assert loss.item() == pytest.approx((1.0 + 2.0 + 4.0 + 6.0) * 4)


@pytest.mark.parametrize("num_micro_batches", [1, 2, 4])
def test_token_sum_is_microbatch_invariant(num_micro_batches):
    loss_mat = torch.arange(1, 25, dtype=torch.float32).reshape(8, 3)
    loss_mask = torch.tensor([[1.0, 1.0, 0.0]] * 8)
    step = loss_mat.shape[0] // num_micro_batches

    accumulated = sum(
        agg_loss(loss_mat[i : i + step], loss_mask[i : i + step], loss_agg_mode="token-sum")
        for i in range(0, loss_mat.shape[0], step)
    )
    whole = agg_loss(loss_mat, loss_mask, loss_agg_mode="token-sum")

    torch.testing.assert_close(accumulated, whole)


@pytest.mark.parametrize("dp_size", [2, 4])
def test_token_sum_matches_global_sum_after_fsdp_mean_reduction(dp_size):
    loss_mat = torch.arange(1, 25, dtype=torch.float32).reshape(8, 3)
    loss_mask = torch.tensor([[1.0, 1.0, 0.0]] * 8)
    rank_step = loss_mat.shape[0] // dp_size

    rank_losses = [
        agg_loss(
            loss_mat[i : i + rank_step],
            loss_mask[i : i + rank_step],
            loss_agg_mode="token-sum",
            dp_size=dp_size,
        )
        for i in range(0, loss_mat.shape[0], rank_step)
    ]
    fsdp_reduced = torch.stack(rank_losses).mean()
    global_sum = agg_loss(loss_mat, loss_mask, loss_agg_mode="token-sum")

    torch.testing.assert_close(fsdp_reduced, global_sum)


def test_token_mean_divides_by_kept_tokens():
    loss_mat = torch.tensor([[1.0, 3.0], [5.0, 7.0]])
    loss_mask = torch.tensor([[1.0, 1.0], [0.0, 0.0]])

    # the engines pass the global kept-token count; without it the count comes from the mask itself
    assert agg_loss(loss_mat, loss_mask, loss_agg_mode="token-mean", batch_num_tokens=2).item() == pytest.approx(2.0)
    assert agg_loss(loss_mat, loss_mask, loss_agg_mode="token-mean").item() == pytest.approx(2.0)


@pytest.mark.parametrize("pass_batch_num_tokens", [True, False])
def test_token_mean_fully_masked_batch_is_zero_not_nan(pass_batch_num_tokens):
    loss_mat = torch.tensor([[1.0, 3.0], [5.0, 7.0]], requires_grad=True)
    loss_mask = torch.zeros(2, 2)
    kwargs = {"batch_num_tokens": 0} if pass_batch_num_tokens else {}

    loss = agg_loss(loss_mat, loss_mask, loss_agg_mode="token-mean", **kwargs)
    loss.backward()

    assert loss.item() == 0.0
    assert torch.isfinite(loss_mat.grad).all()


@pytest.mark.parametrize("loss_agg_mode", ["seq-mean-token-sum", "seq-mean-token-sum-norm", "seq-mean-token-mean"])
@pytest.mark.parametrize("global_batch_size", [None, 0, torch.tensor(0), torch.tensor(0.0)])
@pytest.mark.parametrize("mask_dtype", [torch.float32, torch.bool])
def test_seq_mean_fully_masked_batch_is_zero_not_nan(loss_agg_mode, global_batch_size, mask_dtype):
    loss_mat = torch.tensor([[1.0, 3.0], [5.0, 7.0]], requires_grad=True)
    loss_mask = torch.zeros(2, 2, dtype=mask_dtype)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Anomaly Detection has been enabled", category=UserWarning)
        with torch.autograd.detect_anomaly():
            loss = agg_loss(loss_mat, loss_mask, loss_agg_mode=loss_agg_mode, global_batch_size=global_batch_size)
            loss.backward()

    assert loss.item() == 0.0
    assert torch.equal(loss_mat.grad, torch.zeros_like(loss_mat))


@pytest.mark.parametrize("loss_agg_mode", ["seq-mean-token-sum", "seq-mean-token-sum-norm", "seq-mean-token-mean"])
def test_seq_mean_dp_zero_and_missing_global_batch_size(loss_agg_mode):
    loss_mat = torch.tensor([[1.0, 3.0], [5.0, 7.0]], requires_grad=True)
    loss_mask = torch.zeros(2, 2)

    with pytest.raises(ValueError, match="global_batch_size is required when dp_size > 1"):
        agg_loss(loss_mat, loss_mask, loss_agg_mode=loss_agg_mode, dp_size=2)

    loss = agg_loss(loss_mat, loss_mask, loss_agg_mode=loss_agg_mode, dp_size=2, global_batch_size=0)
    loss.backward()
    assert loss.item() == 0.0
    assert torch.equal(loss_mat.grad, torch.zeros_like(loss_mat))


@pytest.mark.parametrize("loss_scale_factor", [None, 10])
def test_seq_mean_token_sum_norm_zero_horizon_is_zero_not_nan(loss_scale_factor):
    loss_mat = torch.empty((2, 0), requires_grad=True)
    loss_mask = torch.empty((2, 0))

    loss = agg_loss(
        loss_mat,
        loss_mask,
        loss_agg_mode="seq-mean-token-sum-norm",
        loss_scale_factor=loss_scale_factor,
    )
    loss.backward()

    assert loss.item() == 0.0
    assert loss_mat.grad.shape == (2, 0)


def test_seq_mean_modes_partial_mask_values_unchanged():
    loss_mat = torch.tensor([[1.0, 3.0], [5.0, 7.0]])
    loss_mask = torch.tensor([[1.0, 1.0], [0.0, 0.0]])

    assert agg_loss(loss_mat, loss_mask, loss_agg_mode="seq-mean-token-sum").item() == pytest.approx(4.0)
    assert agg_loss(
        loss_mat, loss_mask, loss_agg_mode="seq-mean-token-sum", dp_size=2, global_batch_size=4
    ).item() == pytest.approx(2.0)
    assert agg_loss(loss_mat, loss_mask, loss_agg_mode="seq-mean-token-sum-norm").item() == pytest.approx(2.0)
    assert agg_loss(
        loss_mat, loss_mask, loss_agg_mode="seq-mean-token-sum-norm", loss_scale_factor=8
    ).item() == pytest.approx(0.5)
    assert agg_loss(loss_mat, loss_mask, loss_agg_mode="seq-mean-token-mean").item() == pytest.approx(2.0)


@pytest.mark.parametrize(
    "loss_fn, loss_agg_mode",
    [
        (compute_policy_loss_vanilla, "seq-mean-token-sum"),
        (compute_policy_loss_vanilla, "seq-mean-token-sum-norm"),
        (compute_policy_loss_vanilla, "seq-mean-token-mean"),
        (compute_policy_loss_gspo, "seq-mean-token-mean"),
        (compute_policy_loss_sapo, "seq-mean-token-mean"),
    ],
)
def test_policy_losses_fully_masked_seq_mean_are_zero_not_nan(loss_fn, loss_agg_mode):
    cfg = ActorConfig(strategy="fsdp", rollout_n=1)
    log_prob = torch.tensor([[-1.0, -2.0], [-1.5, -0.5]], requires_grad=True)
    old_log_prob = log_prob.detach().clone()
    advantages = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
    response_mask = torch.zeros(2, 2)

    pg_loss, _ = loss_fn(old_log_prob, log_prob, advantages, response_mask, loss_agg_mode=loss_agg_mode, config=cfg)
    pg_loss.backward()

    assert pg_loss.item() == 0.0
    assert torch.equal(log_prob.grad, torch.zeros_like(log_prob))


@pytest.mark.parametrize("loss_agg_mode", ["seq-mean-token-sum", "seq-mean-token-sum-norm", "seq-mean-token-mean"])
def test_entropy_and_value_loss_fully_masked_seq_mean_are_zero_not_nan(loss_agg_mode):
    response_mask = torch.zeros(2, 2)

    entropy = torch.tensor([[0.5, 0.6], [0.7, 0.8]], requires_grad=True)
    entropy_loss = compute_entropy_loss(entropy, response_mask, loss_agg_mode=loss_agg_mode)
    entropy_loss.backward()
    assert entropy_loss.item() == 0.0
    assert torch.equal(entropy.grad, torch.zeros_like(entropy))

    vpreds = torch.tensor([[0.1, 0.2], [0.3, 0.4]], requires_grad=True)
    vf_loss, _ = compute_value_loss(
        vpreds=vpreds,
        returns=torch.zeros(2, 2),
        values=vpreds.detach(),
        response_mask=response_mask,
        cliprange_value=0.2,
        loss_agg_mode=loss_agg_mode,
    )
    vf_loss.backward()
    assert vf_loss.item() == 0.0
    assert torch.equal(vpreds.grad, torch.zeros_like(vpreds))
