# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

import random
import unittest

import numpy as np
import pytest
import torch

import verl.trainer.ppo.core_algos
from verl.trainer.ppo.core_algos import (
    agg_loss,
    compute_gae_advantage_return,
    compute_grpo_outcome_advantage,
    compute_grpo_passk_outcome_advantage,
    compute_grpo_vectorized_outcome_advantage,
    compute_opo_outcome_advantage,
    compute_optimal_token_baseline_advantage,
    compute_rloo_outcome_advantage,
    compute_rloo_vectorized_outcome_advantage,
    get_adv_estimator_fn,
    kl_penalty,
    register_adv_est,
)


def mock_test_fn():
    pass


class TestRegisterAdvEst(unittest.TestCase):
    def setUp(self):
        """Clear the registry before each test"""
        verl.trainer.ppo.core_algos.ADV_ESTIMATOR_REGISTRY.clear()
        verl.trainer.ppo.core_algos.ADV_ESTIMATOR_REGISTRY = {
            "gae": lambda x: x * 2,
            "vtrace": lambda x: x + 1,
        }
        self.ADV_ESTIMATOR_REGISTRY = verl.trainer.ppo.core_algos.ADV_ESTIMATOR_REGISTRY

    def tearDown(self) -> None:
        verl.trainer.ppo.core_algos.ADV_ESTIMATOR_REGISTRY.clear()
        return super().tearDown()

    def test_register_new_function(self):
        """Test registering a new function with a string name"""

        @register_adv_est("test_estimator")
        def test_fn():
            pass

        self.assertIn("test_estimator", self.ADV_ESTIMATOR_REGISTRY)
        self.assertEqual(self.ADV_ESTIMATOR_REGISTRY["test_estimator"], test_fn)

    def test_register_with_enum(self):
        """Test registering with an enum value (assuming AdvantageEstimator exists)"""
        from enum import Enum

        class AdvantageEstimator(Enum):
            TEST = "test_enum_estimator"

        @register_adv_est(AdvantageEstimator.TEST)
        def test_fn():
            pass

        self.assertIn("test_enum_estimator", self.ADV_ESTIMATOR_REGISTRY)
        self.assertEqual(self.ADV_ESTIMATOR_REGISTRY["test_enum_estimator"], test_fn)

    def test_duplicate_registration_same_function(self):
        """Test that registering the same function twice doesn't raise an error"""
        register_adv_est("duplicate_test")(mock_test_fn)
        register_adv_est("duplicate_test")(mock_test_fn)

        self.assertEqual(self.ADV_ESTIMATOR_REGISTRY["duplicate_test"], mock_test_fn)

    def test_duplicate_registration_different_function(self):
        """Test that registering different functions with same name raises ValueError"""

        @register_adv_est("conflict_test")
        def test_fn1():
            pass

        with self.assertRaises(ValueError):

            @register_adv_est("conflict_test")
            def test_fn2():
                pass

    def test_decorator_preserves_function(self):
        """Test that the decorator returns the original function"""

        def test_fn():
            return "original"

        decorated = register_adv_est("preserve_test")(test_fn)
        self.assertEqual(decorated(), "original")

    def test_multiple_registrations(self):
        """Test registering multiple different functions"""
        init_adv_count = len(self.ADV_ESTIMATOR_REGISTRY)

        @register_adv_est("estimator1")
        def fn1():
            pass

        @register_adv_est("estimator2")
        def fn2():
            pass

        self.assertEqual(len(self.ADV_ESTIMATOR_REGISTRY), 2 + init_adv_count)
        self.assertEqual(self.ADV_ESTIMATOR_REGISTRY["estimator1"], fn1)
        self.assertEqual(self.ADV_ESTIMATOR_REGISTRY["estimator2"], fn2)

    def test_get_adv_estimator_fn_valid_names(self):
        """Test that valid names return the correct function from registry."""
        # Test GAE
        gae_fn = get_adv_estimator_fn("gae")
        assert gae_fn(5) == 10  # 5 * 2 = 10

        # Test Vtrace
        vtrace_fn = get_adv_estimator_fn("vtrace")
        assert vtrace_fn(5) == 6  # 5 + 1 = 6

    def test_get_adv_estimator_fn_invalid_name(self):
        """Test that invalid names raise ValueError."""
        with pytest.raises(ValueError) as excinfo:
            get_adv_estimator_fn("invalid_name")
        assert "Unknown advantage estimator simply: invalid_name" in str(excinfo.value)

    def test_get_adv_estimator_fn_case_sensitive(self):
        """Test that name lookup is case-sensitive."""
        with pytest.raises(ValueError):
            get_adv_estimator_fn("GAE")  # Different case


def test_multi_turn_compute_gae_advantage_return():
    """Test multi-turn GAE skip observation tokens."""
    gamma = random.uniform(0.0, 1.0)
    lam = random.uniform(0.0, 1.0)

    rewards = torch.tensor([[0.0, 0.0, 0.1, 0.1, 0.1, 0.0, 0.0, 0.1, 1.0, 0.0, 0.0]], dtype=torch.float)

    values1 = torch.tensor(
        [
            [
                random.uniform(-100.0, 100.0),
                random.random(),
                4.0,
                5.0,
                6.0,
                random.uniform(-100.0, 0),
                random.random(),
                7.0,
                9.0,
                0.0,
                0.0,
            ]
        ],
        dtype=torch.float,
    )

    values2 = torch.tensor(
        [
            [
                random.random(),
                random.uniform(-100.0, 100.0),
                4.0,
                5.0,
                6.0,
                random.random(),
                random.uniform(0.0, 100.0),
                7.0,
                9.0,
                0.0,
                0.0,
            ]
        ],
        dtype=torch.float,
    )

    response_mask = torch.tensor([[0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0]], dtype=torch.float)

    adv1, ret1 = compute_gae_advantage_return(rewards, values1, response_mask, gamma, lam)
    adv2, ret2 = compute_gae_advantage_return(rewards, values2, response_mask, gamma, lam)

    ret1 *= response_mask
    ret2 *= response_mask
    assert torch.equal(adv1, adv2), f"{adv1=}, {adv2=}"
    assert torch.equal(ret1, ret2), f"{ret1=}, {ret2=}"
    print(f" [CORRECT] \n\n{adv1=}, \n\n{ret1=}")


def _make_group_index(batch_size: int, num_groups: int) -> np.ndarray:
    """Create a numpy index array ensuring each group has at least 2 samples."""
    assert num_groups * 2 <= batch_size, "batch_size must allow >=2 samples per group"
    counts: list[int] = [2] * num_groups
    remaining = batch_size - 2 * num_groups
    for _ in range(remaining):
        counts[random.randrange(num_groups)] += 1
    index = []
    for gid, c in enumerate(counts):
        index.extend([gid] * c)
    random.shuffle(index)
    return np.asarray(index, dtype=np.int64)


def _rand_mask(batch_size: int, seq_len: int) -> torch.Tensor:
    mask = torch.randint(0, 2, (batch_size, seq_len), dtype=torch.int64).float()
    rows_without_one = (mask.sum(dim=-1) == 0).nonzero(as_tuple=True)[0]
    if len(rows_without_one) > 0:
        mask[rows_without_one, -1] = 1.0
    return mask


@pytest.mark.parametrize(
    "batch_size,seq_len,num_groups,seed",
    [
        (64, 128, 5, 0),
        (128, 256, 8, 1),
        (512, 512, 10, 2),
    ],
)
def test_rloo_and_vectorized_equivalence(batch_size: int, seq_len: int, num_groups: int, seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    index = _make_group_index(batch_size, num_groups)
    response_mask = _rand_mask(batch_size, seq_len)
    base_rewards = torch.randn(batch_size, seq_len, dtype=torch.float32)
    token_level_rewards = base_rewards * response_mask
    adv1, ret1 = compute_rloo_outcome_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=index,
    )
    adv2, ret2 = compute_rloo_vectorized_outcome_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=index,
    )
    # Print concise diagnostics for visibility during test runs
    adv_max_diff = (adv1 - adv2).abs().max().item()
    ret_max_diff = (ret1 - ret2).abs().max().item()
    total_mask_tokens = int(response_mask.sum().item())
    print(
        f"[RLOO] seed={seed} groups={num_groups} shape={adv1.shape} "
        f"mask_tokens={total_mask_tokens} adv_max_diff={adv_max_diff:.3e} ret_max_diff={ret_max_diff:.3e}"
    )
    assert adv1.shape == adv2.shape == (batch_size, seq_len)
    assert ret1.shape == ret2.shape == (batch_size, seq_len)
    assert torch.allclose(adv1, adv2, rtol=1e-5, atol=1e-6)
    assert torch.allclose(ret1, ret2, rtol=1e-5, atol=1e-6)


def test_grpo_vectorized_matches_original_for_low_variance_rewards():
    token_level_rewards = torch.tensor([[1.0], [1.00001], [2.0], [2.00001]], dtype=torch.float32)
    response_mask = torch.ones_like(token_level_rewards)
    index = np.array(["prompt-a", "prompt-a", "prompt-b", "prompt-b"], dtype=object)

    adv1, ret1 = compute_grpo_outcome_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=index,
    )
    adv2, ret2 = compute_grpo_vectorized_outcome_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=index,
    )

    assert torch.allclose(adv1, adv2, rtol=1e-5, atol=1e-6)
    assert torch.allclose(ret1, ret2, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "batch_size,seq_len,num_groups,seed",
    [
        (64, 128, 5, 0),
        (128, 256, 8, 1),
        (512, 512, 10, 2),
    ],
)
def test_grpo_and_vectorized_equivalence(batch_size: int, seq_len: int, num_groups: int, seed: int):
    # Set seeds for reproducibility
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    # Generate group indices (numpy array of shape [batch_size])
    index = _make_group_index(batch_size, num_groups)

    # Generate binary response mask (at least one valid token per row)
    response_mask = _rand_mask(batch_size, seq_len)

    # Generate token-level rewards and apply mask
    base_rewards = torch.randn(batch_size, seq_len, dtype=torch.float32)
    token_level_rewards = base_rewards * response_mask

    # Compute GRPO outcome advantage (original implementation)
    adv1, ret1 = compute_grpo_outcome_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=index,
    )

    # Compute GRPO outcome advantage (vectorized implementation)
    adv2, ret2 = compute_grpo_vectorized_outcome_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=index,
    )

    # Diagnostic info for visibility (same style as RLOO test)
    adv_max_diff = (adv1 - adv2).abs().max().item()
    ret_max_diff = (ret1 - ret2).abs().max().item()
    total_mask_tokens = int(response_mask.sum().item())
    print(
        f"[GRPO] seed={seed} groups={num_groups} shape={adv1.shape} "
        f"mask_tokens={total_mask_tokens} adv_max_diff={adv_max_diff:.3e} ret_max_diff={ret_max_diff:.3e}"
    )

    # Assert shape and numerical equivalence
    assert adv1.shape == adv2.shape == (batch_size, seq_len)
    assert ret1.shape == ret2.shape == (batch_size, seq_len)
    assert torch.allclose(adv1, adv2, rtol=1e-5, atol=1e-6)
    assert torch.allclose(ret1, ret2, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "name,base",
    [
        ("k1+", "k1"),
        ("kl+", "kl"),
        ("abs+", "abs"),
        ("k3+", "k3"),
        ("low_var_kl+", "low_var_kl"),
    ],
)
def test_kl_penalty_straight_through_value_matches_base(name, base):
    """The ``+`` suffix is a straight-through trick that swaps in the k2
    gradient while keeping the base estimator's value. Therefore the forward
    value of e.g. ``k3+`` must match the value of plain ``k3``.

    Regression test for the bug where ``kl_penalty(..., "k3+")`` raised
    ``NotImplementedError`` because the wrapper forwarded the ``+`` suffix to
    ``kl_penalty_forward`` without stripping it.
    """
    torch.manual_seed(0)
    logprob = torch.randn(4, 8, requires_grad=True)
    ref_logprob = torch.randn(4, 8)

    plus_value = kl_penalty(logprob, ref_logprob, name)
    base_value = kl_penalty(logprob, ref_logprob, base)
    assert torch.allclose(plus_value, base_value)


def test_kl_penalty_k3_plus_uses_k2_gradient():
    """With ``k3+`` the gradient w.r.t. ``logprob`` should equal the gradient
    obtained from the ``k2`` (``0.5 * log_ratio**2``) estimator, since the
    straight-through trick routes the backward pass through ``k2``.
    """
    torch.manual_seed(0)
    logprob = torch.randn(4, 8, requires_grad=True)
    ref_logprob = torch.randn(4, 8)

    out_plus = kl_penalty(logprob, ref_logprob, "k3+").sum()
    (grad_plus,) = torch.autograd.grad(out_plus, logprob)

    logprob_k2 = logprob.detach().clone().requires_grad_(True)
    out_k2 = kl_penalty(logprob_k2, ref_logprob, "k2").sum()
    (grad_k2,) = torch.autograd.grad(out_k2, logprob_k2)

    assert torch.allclose(grad_plus, grad_k2)


@pytest.mark.parametrize("loss_agg_mode", ["token-mean", "seq-mean-token-sum", "seq-mean-token-mean"])
@pytest.mark.parametrize("pad_rows", [1, 2, 4])
def test_opo_zero_mask_padding_invariance_and_finite_backward_grad(loss_agg_mode: str, pad_rows: int):
    """Regression test: zero-mask synthetic padding or fully rejected groups must not
    produce 0/0 NaN baselines in OPO or poison policy-loss backward gradients.
    """
    real_mask = torch.tensor([[1.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 0.0]])
    real_rewards = torch.tensor([[0.0, 1.0], [0.2, 0.0], [0.0, -1.0], [0.5, 0.0]])
    real_index = np.array(["g0", "g0", "g1", "g1"], dtype=object)

    adv_unpadded, ret_unpadded = compute_opo_outcome_advantage(
        token_level_rewards=real_rewards.clone(),
        response_mask=real_mask,
        index=real_index,
    )

    pad_mask = torch.zeros((pad_rows, 2), dtype=torch.float32)
    pad_rewards = torch.zeros((pad_rows, 2), dtype=torch.float32)
    padded_mask = torch.cat([real_mask, pad_mask], dim=0)
    padded_rewards = torch.cat([real_rewards, pad_rewards], dim=0)
    padded_index = np.array(["g0", "g0", "g1", "g1"] + ["pad_uid"] * pad_rows, dtype=object)

    adv_padded, ret_padded = compute_opo_outcome_advantage(
        token_level_rewards=padded_rewards,
        response_mask=padded_mask,
        index=padded_index,
    )

    assert not torch.isnan(adv_padded).any()
    assert not torch.isnan(ret_padded).any()
    assert torch.allclose(adv_padded[:4], adv_unpadded)
    assert torch.allclose(ret_padded[:4], ret_unpadded)
    assert torch.equal(adv_padded[4:], torch.zeros_like(adv_padded[4:]))

    log_prob_unpadded = torch.zeros_like(real_mask, requires_grad=True)
    loss_unpadded = agg_loss(-adv_unpadded * torch.exp(log_prob_unpadded), real_mask, loss_agg_mode)
    loss_unpadded.backward()

    log_prob_padded = torch.zeros_like(padded_mask, requires_grad=True)
    loss_padded = agg_loss(-adv_padded * torch.exp(log_prob_padded), padded_mask, loss_agg_mode)
    loss_padded.backward()

    assert torch.allclose(loss_padded, loss_unpadded)
    assert log_prob_padded.grad is not None
    assert not torch.isnan(log_prob_padded.grad).any()
    assert torch.allclose(log_prob_padded.grad[:4], log_prob_unpadded.grad)
    assert torch.equal(log_prob_padded.grad[4:], torch.zeros_like(log_prob_padded.grad[4:]))


def test_opo_single_active_trajectory_with_zero_mask_siblings():
    """When k - 1 trajectories in a group have zero response_mask (e.g. rejected by
    rollout_rs or aborted), the sole active trajectory must retain the single-trajectory
    zero baseline instead of self-canceling to zero.
    """
    mask = torch.tensor([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    # Rejected rows may still hold non-zero raw token_level_rewards before masking
    rewards = torch.tensor([[0.0, 1.5], [0.0, 9.0], [0.0, -4.0]])
    index = np.array(["g0", "g0", "g0"], dtype=object)

    adv, ret = compute_opo_outcome_advantage(
        token_level_rewards=rewards,
        response_mask=mask,
        index=index,
    )
    adv_single, ret_single = compute_opo_outcome_advantage(
        token_level_rewards=rewards[:1],
        response_mask=mask[:1],
        index=index[:1],
    )

    assert torch.allclose(adv[:1], adv_single)
    assert torch.allclose(ret[:1], ret_single)
    assert torch.equal(adv[1:], torch.zeros_like(adv[1:]))


@pytest.mark.parametrize("handle_zero_tail", [True, False])
def test_optimal_token_baseline_skips_zero_mask_rows(handle_zero_tail: bool):
    """OTB must ignore zero-mask padding/rejected rows both when appended as a
    synthetic padding group and when sibling trajectories in a group are masked out.
    """
    mask_single = torch.tensor([[1.0, 1.0]])
    rew_single = torch.tensor([[0.0, 1.5]])
    old_lp_single = torch.full((1, 2), -1.0)
    sum_pi2_single = torch.full((1, 2), 0.5)
    idx_single = np.array(["g0"], dtype=object)

    adv_expected, _ = compute_optimal_token_baseline_advantage(
        token_level_rewards=rew_single,
        response_mask=mask_single,
        index=idx_single,
        old_log_probs=old_lp_single,
        sum_pi_squared=sum_pi2_single,
        handle_zero_tail=handle_zero_tail,
    )

    # Add two zero-mask siblings in g0 plus two zero-mask synthetic padding rows in pad_uid
    mask = torch.tensor([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    rewards = torch.tensor([[0.0, 1.5], [0.0, 5.0], [0.0, -2.0], [0.0, 0.0], [0.0, 0.0]])
    old_lp = torch.full((5, 2), -1.0)
    sum_pi2 = torch.full((5, 2), 0.5)
    index = np.array(["g0", "g0", "g0", "pad_uid", "pad_uid"], dtype=object)

    adv, _ = compute_optimal_token_baseline_advantage(
        token_level_rewards=rewards,
        response_mask=mask,
        index=index,
        old_log_probs=old_lp,
        sum_pi_squared=sum_pi2,
        handle_zero_tail=handle_zero_tail,
    )

    assert torch.allclose(adv[:1], adv_expected)
    assert torch.equal(adv[1:], torch.zeros_like(adv[1:]))


def test_grpo_passk_skips_zero_mask_padding_and_validates_real_singletons():
    """Pass@k must ignore zero-mask synthetic padding rows (including pad_size=1) and
    zero-mask rejected siblings, while still raising ValueError on real singleton groups.
    """
    cfg = {"norm_adv_by_std_in_grpo": True}
    real_mask = torch.tensor([[1.0], [1.0], [1.0], [1.0]])
    real_rewards = torch.tensor([[1.0], [0.0], [2.0], [0.5]])
    real_index = np.array(["g0", "g0", "g1", "g1"], dtype=object)

    adv_unpadded, _ = compute_grpo_passk_outcome_advantage(
        token_level_rewards=real_rewards,
        response_mask=real_mask,
        index=real_index,
        config=cfg,
    )

    # 1. Appending a single zero-mask synthetic padding row (pad_size=1) must not raise ValueError
    padded_mask = torch.cat([real_mask, torch.zeros((1, 1))], dim=0)
    padded_rewards = torch.cat([real_rewards, torch.zeros((1, 1))], dim=0)
    padded_index = np.array(["g0", "g0", "g1", "g1", "pad_uid"], dtype=object)
    adv_padded, _ = compute_grpo_passk_outcome_advantage(
        token_level_rewards=padded_rewards,
        response_mask=padded_mask,
        index=padded_index,
        config=cfg,
    )
    assert torch.allclose(adv_padded[:4], adv_unpadded)
    assert adv_padded[4, 0].item() == 0.0

    # 2. A zero-mask rejected sibling with high raw reward must not steal i_max
    rs_mask = torch.tensor([[1.0], [1.0], [0.0]])
    rs_rewards = torch.tensor([[1.0], [0.2], [100.0]])
    rs_index = np.array(["g0", "g0", "g0"], dtype=object)
    adv_rs, _ = compute_grpo_passk_outcome_advantage(
        token_level_rewards=rs_rewards,
        response_mask=rs_mask,
        index=rs_index,
        config=cfg,
    )
    assert adv_rs[0, 0].item() > 0.0
    assert adv_rs[1, 0].item() == 0.0
    assert adv_rs[2, 0].item() == 0.0

    # 3. When a configured group has >= 2 rows (e.g. rollout.n=2) and runtime masking leaves
    #    only 1 active trajectory, it must receive 0.0 advantage rather than crashing mid-run
    one_surviving_mask = torch.tensor([[1.0], [0.0]])
    one_surviving_rewards = torch.tensor([[1.0], [0.0]])
    one_surviving_index = np.array(["g0", "g0"], dtype=object)
    adv_one_surviving, _ = compute_grpo_passk_outcome_advantage(
        token_level_rewards=one_surviving_rewards,
        response_mask=one_surviving_mask,
        index=one_surviving_index,
        config=cfg,
    )
    assert torch.equal(adv_one_surviving, torch.zeros_like(adv_one_surviving))

    # 4. A real group with only 1 configured sample (e.g. rollout.n=1) must still raise ValueError
    with pytest.raises(ValueError, match="Pass@k requires at least 2 samples per group"):
        compute_grpo_passk_outcome_advantage(
            token_level_rewards=torch.tensor([[1.0]]),
            response_mask=torch.tensor([[1.0]]),
            index=np.array(["singleton"], dtype=object),
            config=cfg,
        )


if __name__ == "__main__":
    unittest.main()
