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

"""Shared loss denominators with the retained micro-batch Cov/IS approximations."""

from dataclasses import replace
from datetime import timedelta

import pytest
import torch
from tensordict import TensorDict

from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_rejection_mask
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config.actor import ActorConfig, PolicyLossConfig
from verl.workers.engine.utils import reduce_global_batch_counts
from verl.workers.utils.losses import get_loss_scale_factor, get_ppo_batch_prepare_fn, ppo_loss

LENGTHS = [7, 1, 4, 1, 2, 6]
MASK = torch.arange(7)[None, :] < torch.tensor([7, 1, 4, 0, 2, 6])[:, None]
MASK[0, 2] = False  # An observation inside an agentic response.
MODES = ["clip_cov", "kl_cov", "is_token", "is_sequence"]
AGGREGATIONS = ["token-mean", "seq-mean-token-mean", "seq-mean-token-sum-norm"]
PARTITIONS = [[list(range(6))], [[0], [3, 2, 5], [4, 1]], [[3], [5], [1], [4], [0], [2]]]


def _config(mode, aggregation="token-mean", normalize=True):
    correction = (
        dict(
            loss_type="reinforce",
            rollout_is=mode.removeprefix("is_"),
            rollout_is_threshold=100.0,
            rollout_is_batch_normalize=normalize,
        )
        if mode.startswith("is_")
        else None
    )
    return ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio=3.0,
        clip_ratio_low=3.0,
        clip_ratio_high=3.0,
        loss_agg_mode=aggregation,
        policy_loss=PolicyLossConfig(
            loss_mode="bypass_mode" if correction else mode,
            rollout_correction=correction,
            clip_cov_ratio=0.25,
            kl_cov_ratio=0.25,
            clip_cov_lb=-10.0,
            clip_cov_ub=10.0,
        ),
    )


def _data(old, advantages, mask, lengths, indices):
    def nested(tensor):
        return torch.nested.as_nested_tensor([tensor[i, : lengths[i]] for i in indices], layout=torch.jagged)

    return TensorDict(
        {
            "response_mask": nested(mask),
            "old_log_probs": nested(old),
            "advantages": nested(advantages),
            "prompts": torch.nested.as_nested_tensor(
                [torch.zeros(3, dtype=torch.long) for _ in indices], layout=torch.jagged
            ),
            "responses": nested(torch.zeros_like(old, dtype=torch.long)),
        },
        batch_size=len(indices),
    )


def _evaluate(config, logp, old, advantages, mask, lengths, partitions):
    torch.manual_seed(0)
    logp = logp.clone().requires_grad_()
    indices = [i for part in partitions for i in part]
    data = _data(old, advantages, mask, lengths, indices)
    tokens, sequences = reduce_global_batch_counts(data["response_mask"], "cpu", all_reduce=False)
    tu.assign_non_tensor(
        data, dp_size=1, batch_num_tokens=tokens, global_batch_size=sequences, rollout_response_length=16
    )
    losses, start = [], 0
    for part in partitions:
        micro = tu.index_select_tensor_dict(data, list(range(start, start + len(part))))
        output = {
            "log_probs": torch.nested.as_nested_tensor(
                [torch.cat([logp.new_zeros(2), logp[i, : lengths[i]], logp.new_zeros(1)]) for i in part],
                layout=torch.jagged,
            )
        }
        loss, _ = ppo_loss(config, output, micro)
        losses.append(loss)
        start += len(part)
    total = torch.stack(losses).sum()
    total.backward()
    return total.detach(), logp.grad


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("aggregation", AGGREGATIONS)
def test_local_statistics_can_change_accumulated_loss_and_gradient(mode, aggregation):
    logp = torch.tensor([[0.1, 0.2], [0.4, 0.8]], dtype=torch.float64)
    inputs = (logp, torch.zeros_like(logp), torch.arange(1, 5).reshape(2, 2).double(), torch.ones_like(logp), [2, 2])
    config = _config(mode, aggregation)
    assert get_ppo_batch_prepare_fn(config) is None
    full_loss, full_gradient = _evaluate(config, *inputs, [[0, 1]])
    split_loss, split_gradient = _evaluate(config, *inputs, [[0], [1]])
    assert not torch.isclose(full_loss, split_loss, rtol=1e-10, atol=1e-10)
    assert not torch.allclose(full_gradient, split_gradient, rtol=1e-10, atol=1e-10)
    assert torch.isfinite(split_gradient).all()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("aggregation", AGGREGATIONS)
@pytest.mark.parametrize("empty", [False, True])
def test_local_statistics_support_ragged_and_empty_micro_batches(mode, aggregation, empty):
    old = torch.linspace(-1.2, -0.8, 42, dtype=torch.float64).reshape(6, 7)
    logp = old + torch.linspace(-0.1, 0.2, 42, dtype=torch.float64).reshape(6, 7)
    mask = torch.zeros_like(MASK) if empty else MASK
    loss, gradient = _evaluate(
        _config(mode, aggregation), logp, old, torch.ones_like(old), mask, LENGTHS, PARTITIONS[2]
    )
    assert torch.isfinite(loss) and torch.isfinite(gradient).all()
    assert not gradient[~mask].any()
    if empty:
        assert loss == 0


@pytest.mark.parametrize("mode", ["is_token", "is_sequence"])
@pytest.mark.parametrize("aggregation", AGGREGATIONS)
@pytest.mark.parametrize("partitions", PARTITIONS[1:])
def test_unnormalized_is_retains_shared_denominator_invariance(mode, aggregation, partitions):
    old = torch.linspace(-1.2, -0.8, 42, dtype=torch.float64).reshape(6, 7)
    logp = old + 0.1
    inputs = (logp, old, torch.ones_like(old), MASK, LENGTHS)
    config = _config(mode, aggregation, normalize=False)
    for actual, expected in zip(
        _evaluate(config, *inputs, partitions), _evaluate(config, *inputs, PARTITIONS[0]), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("level", ["token", "sequence"])
def test_is_normalizer_uses_original_micro_batch_before_rejection(level):
    ratios = torch.tensor([[1.0, 2.0], [2.0, 4.0]], dtype=torch.float64)
    mask = torch.ones_like(ratios)
    kwargs = dict(
        old_log_prob=ratios.log(),
        rollout_log_prob=torch.zeros_like(ratios),
        response_mask=mask,
        rollout_is=level,
        rollout_is_threshold=100.0,
        rollout_is_batch_normalize=True,
    )
    original, _, metrics = compute_rollout_correction_and_rejection_mask(**kwargs)
    rejected, effective_mask, rejected_metrics = compute_rollout_correction_and_rejection_mask(
        **kwargs, rollout_rs="token_k1", rollout_rs_threshold="0.5_2.5"
    )
    expected = ratios.mean() if level == "token" else ratios.prod(-1).mean()
    assert metrics["rollout_corr/rollout_is_batch_norm_factor"] == pytest.approx(expected.item())
    assert rejected_metrics["rollout_corr/rollout_is_batch_norm_factor"] == pytest.approx(expected.item())
    torch.testing.assert_close(original.batch["rollout_is_weights"], rejected.batch["rollout_is_weights"])
    assert effective_mask.sum() < mask.sum()


@pytest.mark.parametrize("mode", ["vanilla", *MODES])
def test_policy_losses_keep_original_preparation_hooks(mode):
    assert get_ppo_batch_prepare_fn(_config(mode)) is None
    assert get_ppo_batch_prepare_fn(_config("triage")) is not None


def test_drgrpo_uses_trainer_horizon_and_explicit_override():
    config = _config("vanilla", "seq-mean-token-sum-norm")
    data = TensorDict({}, batch_size=1)
    with pytest.raises(ValueError, match="rollout_response_length"):
        get_loss_scale_factor(config, data)
    tu.assign_non_tensor(data, rollout_response_length=256)
    assert get_loss_scale_factor(config, data) == 256
    assert get_loss_scale_factor(replace(config, loss_scale_factor=19), data) == 19


def _distributed_worker(rank, path):
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{path}", rank=rank, world_size=4, timeout=timedelta(seconds=45)
    )
    try:
        groups = [torch.distributed.new_group([0, 1]), torch.distributed.new_group([2, 3])]
        group = groups[rank // 2]
        ratios = torch.tensor([[1.0, 2.0]], dtype=torch.float64) * (rank // 2 + 1)
        mask = torch.full_like(ratios, rank % 2)
        for level in ("token", "sequence"):
            weights, _, metrics = compute_rollout_correction_and_rejection_mask(
                old_log_prob=ratios.log(),
                rollout_log_prob=torch.zeros_like(ratios),
                response_mask=mask,
                rollout_is=level,
                rollout_is_threshold=100.0,
                rollout_is_batch_normalize=True,
                dp_group=group,
            )
            factor = ratios.mean() if level == "token" else ratios.prod(-1).mean()
            assert metrics["rollout_corr/rollout_is_batch_norm_factor"] == pytest.approx(factor.item())
            raw = ratios if level == "token" else ratios.prod(-1, keepdim=True).expand_as(ratios)
            torch.testing.assert_close(weights.batch["rollout_is_weights"], raw * mask / factor)
    finally:
        torch.distributed.destroy_process_group()


def test_real_gloo_is_normalization_is_scoped_to_dp_group_with_empty_rank(tmp_path):
    torch.multiprocessing.spawn(_distributed_worker, args=(str(tmp_path / "gloo_init"),), nprocs=4, join=True)
