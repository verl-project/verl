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

"""Tests for ReMax advantage computation on masked observation and padding tokens."""

import torch

from verl.trainer.ppo.core_algos import compute_remax_outcome_advantage


class TestReMaxMasking:
    """Ensure masked tokens (response_mask=0) always receive zero returns and advantages."""

    def test_single_turn_right_padding_unchanged(self):
        mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]])
        rewards = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]])
        baseline = torch.tensor([0.6])

        advantages, returns = compute_remax_outcome_advantage(rewards, baseline, mask)

        torch.testing.assert_close(returns, torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]]))
        torch.testing.assert_close(advantages, torch.tensor([[0.4, 0.4, 0.4, 0.0, 0.0]]))

    def test_multiturn_observation_span_is_masked(self):
        mask = torch.tensor([[1.0, 1.0, 0.0, 0.0, 1.0, 1.0]])
        rewards = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
        baseline = torch.tensor([0.6])

        advantages, returns = compute_remax_outcome_advantage(rewards, baseline, mask)

        torch.testing.assert_close(returns, torch.tensor([[1.0, 1.0, 0.0, 0.0, 1.0, 1.0]]))
        torch.testing.assert_close(advantages, torch.tensor([[0.4, 0.4, 0.0, 0.0, 0.4, 0.4]]))

    def test_multiturn_per_turn_rewards_ignore_masked_rewards(self):
        mask = torch.tensor([[1.0, 1.0, 0.0, 0.0, 1.0, 1.0]])
        rewards = torch.tensor([[0.0, 0.5, 99.0, 0.0, 0.0, 1.0]])
        baseline = torch.tensor([0.6])

        advantages, returns = compute_remax_outcome_advantage(rewards, baseline, mask)

        torch.testing.assert_close(returns, torch.tensor([[1.5, 1.5, 0.0, 0.0, 1.0, 1.0]]))
        torch.testing.assert_close(advantages, torch.tensor([[0.9, 0.9, 0.0, 0.0, 0.4, 0.4]]))

    def test_leading_padding_and_all_masked_rows_stay_zero(self):
        mask = torch.tensor(
            [
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        )
        rewards = torch.tensor(
            [
                [0.0, 0.0, 0.0, 1.0],
                [5.0, 5.0, 5.0, 5.0],
            ]
        )
        baseline = torch.tensor([0.6, 0.2])

        advantages, returns = compute_remax_outcome_advantage(rewards, baseline, mask)

        torch.testing.assert_close(
            returns,
            torch.tensor(
                [
                    [0.0, 0.0, 1.0, 1.0],
                    [0.0, 0.0, 0.0, 0.0],
                ]
            ),
        )
        torch.testing.assert_close(
            advantages,
            torch.tensor(
                [
                    [0.0, 0.0, 0.4, 0.4],
                    [0.0, 0.0, 0.0, 0.0],
                ]
            ),
        )

    def test_nonfinite_values_do_not_leak_to_masked_positions(self):
        # Case A: non-finite rewards on masked tokens are ignored completely
        mask = torch.tensor([[1.0, 1.0, 0.0, 0.0, 1.0]])
        rewards = torch.tensor([[0.0, 0.0, float("nan"), float("inf"), 1.0]])
        baseline = torch.tensor([0.6])

        advantages, returns = compute_remax_outcome_advantage(rewards, baseline, mask)

        torch.testing.assert_close(returns, torch.tensor([[1.0, 1.0, 0.0, 0.0, 1.0]]))
        torch.testing.assert_close(advantages, torch.tensor([[0.4, 0.4, 0.0, 0.0, 0.4]]))

        # Case B: non-finite reward/baseline on valid tokens do not leak NaN/inf into masked positions
        mask2 = torch.tensor([[1.0, 0.0, 1.0]])
        rewards2 = torch.tensor([[0.0, 0.0, float("nan")]])
        baseline2 = torch.tensor([float("inf")])

        advantages2, returns2 = compute_remax_outcome_advantage(rewards2, baseline2, mask2)

        assert returns2[0, 1].item() == 0.0
        assert advantages2[0, 1].item() == 0.0
        assert torch.isnan(returns2[0, 0]) and torch.isnan(returns2[0, 2])
        assert torch.isnan(advantages2[0, 0]) and torch.isnan(advantages2[0, 2])
