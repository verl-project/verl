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

"""Check multi-turn optimal token baselines against hand-computed action steps."""

import numpy as np
import pytest
import torch

from verl.trainer.ppo.core_algos import compute_multi_turn_optimal_token_baseline_advantage


def _compute(rewards, mask, groups, **kwargs):
    # A uniform binary policy contributes 1 - 2 * 0.5 + 0.5 = 0.5 per action before IS.
    probs = torch.full_like(rewards, 0.5)
    return compute_multi_turn_optimal_token_baseline_advantage(
        token_level_rewards=rewards,
        response_mask=mask,
        index=np.asarray(groups),
        old_log_probs=probs.log(),
        sum_pi_squared=probs,
        **kwargs,
    )


@pytest.mark.parametrize("handle_zero_tail", [True, False])
@pytest.mark.parametrize("use_is", [True, False])
def test_baselines_align_by_action_across_tool_spans(handle_zero_tail, use_is):
    mask = torch.tensor([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]], dtype=torch.bool)
    rewards = torch.tensor([[2.0, 99, 5, 99, 1], [99, 1, 99, 3, 99]])
    weights = torch.tensor([[2.0, 9, 1, 9, 1], [9, 1, 9, 1, 9]]) if use_is else None
    advantages, returns = _compute(
        rewards, mask, ["q", "q"], rollout_is_weights=weights, handle_zero_tail=handle_zero_tail
    )

    # Returns span observations, whereas only assistant actions receive advantages.
    torch.testing.assert_close(returns, torch.tensor([[8.0, 6, 6, 1, 1], [4, 4, 3, 3, 0]]))
    # With squared IS weights the cumulative path weights are (2, 0.5), then (2.5, 1).
    first, second = (7.2, 36 / 7) if use_is else (6.0, 4.5)
    tail = 1.0 if handle_zero_tail else 0.0
    expected = torch.tensor([[8 - first, 0, 6 - second, 0, tail], [0, 4 - first, 0, 3 - second, 0]])
    torch.testing.assert_close(advantages, expected)


@pytest.mark.parametrize("handle_zero_tail", [True, False])
def test_tied_longest_trajectories_and_empty_peers(handle_zero_tail):
    # Group -7 has lengths 2, 2, 1. Group 9001 has only one nonempty trajectory.
    groups = [-7, 9001, -7, 9001, -7, 42]
    mask = torch.tensor([[1, 0, 1], [0, 1, 1], [0, 1, 1], [0, 0, 0], [1, 0, 0], [0, 0, 0]])
    rewards = torch.tensor([[0, 0, 2], [0, 1, 7], [0, 0, 6], [0, 0, 9], [1, 0, 0], [1, 2, 3]], dtype=torch.float64)

    advantages, returns = _compute(rewards, mask, groups, handle_zero_tail=handle_zero_tail)

    # Both tied trajectories use the second baseline, even when zero-tail handling is enabled.
    expected_adv = [[-1, 0, -2], [0, 8, 7], [0, 3, 2], [0, 0, 0], [-2, 0, 0], [0, 0, 0]]
    expected_returns = [[2, 2, 2], [8, 8, 7], [6, 6, 6], [0, 0, 0], [1, 0, 0], [0, 0, 0]]
    torch.testing.assert_close(advantages, rewards.new_tensor(expected_adv))
    torch.testing.assert_close(returns, rewards.new_tensor(expected_returns))


def test_zero_is_weights_preserve_returns_until_first_nonzero_weight():
    mask = torch.ones(2, 2)
    rewards = torch.tensor([[1.0, 3.0], [2.0, 1.0]])
    weights = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
    advantages, returns = _compute(rewards, mask, ["a", "a"], rollout_is_weights=weights)

    # Both trajectories reach step two, even though just one contributes to its baseline.
    torch.testing.assert_close(advantages, torch.tensor([[4.0, 0.0], [3.0, -2.0]]))
    torch.testing.assert_close(returns, torch.tensor([[4.0, 3.0], [3.0, 1.0]]))


def test_empty_trajectory_does_not_contaminate_group():
    mask = torch.tensor([[1, 0], [1, 0], [0, 0]])
    rewards = torch.tensor([[1.0, 0.0], [3.0, 0.0], [float("nan"), 0.0]])
    advantages, _ = _compute(rewards, mask, ["a", "a", "a"])
    torch.testing.assert_close(advantages, torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, 0.0]]))


def test_shared_padding_suffix_preserves_shape_and_action_alignment():
    mask = torch.tensor([[1, 0, 1, 0, 0], [1, 1, 0, 0, 0]])
    rewards = torch.tensor([[0.0, 0, 1, 9, 9], [0.0, 3, 0, 9, 9]])
    advantages, returns = _compute(rewards, mask, ["q", "q"])
    torch.testing.assert_close(advantages, torch.tensor([[-1.0, 0, -1, 0, 0], [1.0, 1, 0, 0, 0]]))
    torch.testing.assert_close(returns, torch.tensor([[1.0, 1, 1, 0, 0], [3.0, 3, 0, 0, 0]]))


@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.int64])
@pytest.mark.parametrize("policy_dtype", [torch.float16, torch.bfloat16])
def test_fp32_rewards_with_low_precision_policy_statistics(mask_dtype, policy_dtype):
    rewards = torch.tensor([[0, 0, 1], [0, 3, 0]], dtype=torch.float32)
    mask = torch.tensor([[1, 0, 1], [1, 1, 0]], dtype=mask_dtype)
    probs = torch.full_like(rewards, 0.5, dtype=policy_dtype)
    advantages, returns = compute_multi_turn_optimal_token_baseline_advantage(
        token_level_rewards=rewards,
        response_mask=mask,
        index=np.array(["q", "q"]),
        old_log_probs=probs.log(),
        sum_pi_squared=probs,
    )

    # Both trajectories have equal weight at each action, so the baseline is (1 + 3) / 2.
    torch.testing.assert_close(advantages, rewards.new_tensor([[-1, 0, -1], [1, 1, 0]]))
    torch.testing.assert_close(returns, rewards.new_tensor([[1, 1, 1], [3, 3, 0]]))


def test_fp16_baseline_preserves_epsilon_and_fp32_reward_differences():
    rewards = torch.tensor([[1.0], [3.0], [2048.0], [2049.0]], dtype=torch.float32)
    probs = torch.tensor([[1.0], [1.0], [0.5], [0.5]], dtype=torch.float16)
    advantages, returns = compute_multi_turn_optimal_token_baseline_advantage(
        token_level_rewards=rewards,
        response_mask=torch.ones_like(rewards, dtype=torch.bool),
        index=np.array(["a", "a", "b", "b"]),
        old_log_probs=probs.log(),
        sum_pi_squared=probs,
    )

    # Group a has zero weight. Group b has equal weights but 2049 rounds to 2048 in FP16.
    torch.testing.assert_close(advantages, rewards.new_tensor([[1.0], [3.0], [-0.5], [0.5]]))
    torch.testing.assert_close(returns, rewards)


@pytest.mark.parametrize("shape", [(3, 4), (2, 0), (0, 3)])
def test_no_valid_actions(shape):
    rewards = torch.ones(shape)
    mask = torch.zeros_like(rewards)
    advantages, returns = _compute(rewards, mask, ["q"] * shape[0])

    torch.testing.assert_close(advantages, torch.zeros_like(rewards))
    torch.testing.assert_close(returns, torch.zeros_like(rewards))
