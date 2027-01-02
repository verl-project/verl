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

import pytest
import torch

from verl.trainer.ppo.core_algos import agg_loss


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
@pytest.mark.parametrize("pass_global_batch_size", [True, False])
def test_seq_mean_fully_masked_batch_is_zero_not_nan(loss_agg_mode, pass_global_batch_size):
    loss_mat = torch.tensor([[1.0, 3.0], [5.0, 7.0]], requires_grad=True)
    loss_mask = torch.zeros(2, 2)
    kwargs = {"global_batch_size": 0} if pass_global_batch_size else {}

    loss = agg_loss(loss_mat, loss_mask, loss_agg_mode=loss_agg_mode, **kwargs)
    loss.backward()

    assert loss.item() == 0.0
    assert torch.isfinite(loss_mat.grad).all()


@pytest.mark.parametrize(
    "loss_agg_mode,expected",
    [
        ("seq-mean-token-sum", 3.0),
        ("seq-mean-token-sum-norm", 1.5),
        ("seq-mean-token-mean", 1.75),
    ],
)
def test_seq_mean_ignores_nan_at_masked_positions(loss_agg_mode, expected):
    loss_mat = torch.tensor([[1.0, float("nan")], [2.0, 3.0]], requires_grad=True)
    loss_mask = torch.tensor([[1.0, 0.0], [1.0, 1.0]])

    loss = agg_loss(loss_mat, loss_mask, loss_agg_mode=loss_agg_mode)
    loss.backward()

    assert loss.item() == pytest.approx(expected)
    assert torch.isfinite(loss_mat.grad).all()
    assert loss_mat.grad[0, 1].item() == 0.0
