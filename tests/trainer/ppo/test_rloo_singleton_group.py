# Copyright 2025 The verl Authors. All rights reserved.
#
# Regression test: the vectorized and non-vectorized RLOO advantage estimators
# must agree on singleton groups (a group with exactly one sample). The existing
# equivalence test deliberately builds groups with >=2 samples, so this case was
# never covered.

import unittest

import numpy as np
import torch

from verl.trainer.ppo.core_algos import (
    compute_rloo_outcome_advantage,
    compute_rloo_vectorized_outcome_advantage,
)


def _token_rewards(values):
    """Put each sample's scalar reward in the first token of a (bs, L) tensor."""
    out = torch.zeros(len(values), 4)
    for i, v in enumerate(values):
        out[i, 0] = v
    return out


class TestRLOOSingletonGroup(unittest.TestCase):
    def test_singleton_group_matches_non_vectorized(self):
        # group 0 has a single sample; groups 1 and 2 have two each
        index = np.array([0, 1, 1, 2, 2])
        token_level_rewards = _token_rewards([0.5, 1.0, 2.0, 3.0, 1.0])
        response_mask = torch.ones(5, 4)

        non_vec, _ = compute_rloo_outcome_advantage(
            token_level_rewards, response_mask, index=index
        )
        vec, _ = compute_rloo_vectorized_outcome_advantage(
            token_level_rewards, response_mask, index=index
        )
        torch.testing.assert_close(vec, non_vec, rtol=1e-5, atol=1e-6)

    def test_singleton_keeps_original_reward(self):
        index = np.array([0, 1, 1])
        rewards = _token_rewards([0.5, 1.0, 2.0])
        mask = torch.ones(3, 4)
        adv, _ = compute_rloo_vectorized_outcome_advantage(rewards, mask, index=index)
        # singleton group's advantage must equal its raw reward, not 0
        self.assertAlmostEqual(adv[0, 0].item(), 0.5, places=5)


if __name__ == "__main__":
    unittest.main()
