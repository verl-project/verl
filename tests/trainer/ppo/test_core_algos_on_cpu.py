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

import math
import random
import unittest

import numpy as np
import pytest
import torch

import verl.trainer.ppo.core_algos
from verl.trainer.ppo.core_algos import (
    compute_gae_advantage_return,
    compute_grpo_outcome_advantage,
    compute_grpo_vectorized_outcome_advantage,
    compute_rloo_outcome_advantage,
    compute_rloo_vectorized_outcome_advantage,
    get_adv_estimator_fn,
    kl_penalty,
    register_adv_est,
)
from verl.trainer.ppo.rollout_corr_helper import compute_offpolicy_metrics, compute_rollout_rejection_mask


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


def _small_k3_reference(log_ratio):
    """Evaluate exp(x) - 1 - x near zero without subtracting nearly equal values."""
    x = log_ratio.double()
    return sum(x**power / math.factorial(power) for power in range(2, 12))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("name", ["k3", "low_var_kl", "k3+", "low_var_kl+"])
def test_k3_penalty_small_log_ratios(dtype, name):
    ref_logprob = torch.full((7,), -2.0, dtype=dtype)
    delta = torch.tensor([-1e-3, -1e-4, -1e-5, 0.0, 1e-5, 1e-4, 1e-3], dtype=dtype)
    logprob = ref_logprob - delta
    expected = _small_k3_reference(ref_logprob - logprob)

    actual = kl_penalty(logprob, ref_logprob, name)

    assert actual.dtype == dtype
    assert (actual >= 0).all()
    torch.testing.assert_close(actual.double(), expected, rtol=5e-3, atol=0)


@pytest.mark.parametrize(
    "mode,threshold",
    [("token_k3", 1e-8), ("seq_mean_k3", 1e-8), ("seq_max_k3", 1e-8), ("seq_sum_k3", 2.5e-8)],
)
def test_k3_rejection_agrees_with_reference_near_zero(mode, threshold):
    log_ratio = torch.tensor([[1e-4, -1e-4, 0.5], [2e-4, -2e-4, -0.5]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    expected_k3 = _small_k3_reference(log_ratio[:, :2])
    if mode == "token_k3":
        expected_keep = expected_k3 <= threshold
    else:
        if mode == "seq_sum_k3":
            statistic = expected_k3.sum(dim=-1)
        elif mode == "seq_mean_k3":
            statistic = expected_k3.mean(dim=-1)
        else:
            statistic = expected_k3.max(dim=-1).values
        expected_keep = (statistic <= threshold).unsqueeze(-1).expand(-1, 2)

    keep, metrics = compute_rollout_rejection_mask(log_ratio, mask, mode, threshold)

    torch.testing.assert_close(keep[:, :2].bool(), expected_keep)
    assert metrics[f"rollout_rs_{mode}_min"] >= 0


def test_k3_rejection_accumulates_small_divergences_on_long_sequences():
    log_ratio = torch.full((1, 32768), -1e-4)
    mask = torch.ones_like(log_ratio)
    threshold = 1e-4
    expected_sum = _small_k3_reference(log_ratio).sum().item()
    assert expected_sum > threshold

    keep, metrics = compute_rollout_rejection_mask(log_ratio, mask, "seq_sum_k3", threshold)

    assert not keep.any()
    assert metrics["rollout_rs_seq_sum_k3_mean"] == pytest.approx(expected_sum, rel=5e-3)


def test_offpolicy_k3_metric_preserves_small_divergences():
    rollout_log_prob = torch.full((2, 3), -2.0)
    old_log_prob = rollout_log_prob + torch.tensor([[-1e-4, 1e-4, 0.5], [-1e-3, 1e-3, -0.5]])
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    expected = _small_k3_reference((old_log_prob - rollout_log_prob)[:, :2]).mean().item()

    metrics = compute_offpolicy_metrics(old_log_prob, rollout_log_prob, mask)

    assert metrics["k3_kl"] == pytest.approx(expected, rel=5e-3, abs=0)


@pytest.mark.parametrize("name", ["k3", "low_var_kl", "k3+", "low_var_kl+"])
def test_k3_penalty_preserves_gradients_and_clipping(name):
    delta = torch.tensor([-30.0, -2.0, -1e-3, 0.0, 1e-3, 1.0, 30.0], dtype=torch.float64)
    ref_logprob = torch.full_like(delta, -40.0)
    logprob = (ref_logprob - delta).requires_grad_()

    loss = kl_penalty(logprob, ref_logprob, name).sum()
    (gradient,) = torch.autograd.grad(loss, logprob)

    if name.endswith("+"):
        expected = -delta
    else:
        expected = 1 - delta.exp()
        expected[delta.abs() > 20] = 0
    torch.testing.assert_close(gradient, expected)
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_k3_penalty_preserves_values_away_from_zero(dtype):
    delta = torch.tensor([-100.0, -20.0, -2.0, 0.0, 1.0, 3.0, 20.0, 100.0], dtype=dtype)
    ref_logprob = torch.full_like(delta, -200.0)
    expected_delta = delta.double().clamp(-20, 20)
    expected = (expected_delta.exp() - expected_delta - 1).clamp(-10, 10)

    actual = kl_penalty(ref_logprob - delta, ref_logprob, "k3")

    torch.testing.assert_close(actual.double(), expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("name", ["k3", "low_var_kl", "k3+", "low_var_kl+"])
def test_k3_penalty_low_precision_inputs(dtype, name):
    ref_logprob = torch.zeros(4, dtype=dtype)
    delta = torch.tensor([-(2.0**-10), 2.0**-10, -1e-3, 1e-3], dtype=dtype)
    logprob = ref_logprob - delta
    expected = _small_k3_reference((ref_logprob - logprob).double())

    actual = kl_penalty(logprob, ref_logprob, name)

    assert actual.dtype == dtype
    assert (actual > 0).all()
    # The float64 reference rounded to the output dtype is the closest representable result.
    torch.testing.assert_close(actual, expected.to(dtype), rtol=0, atol=0)


def test_k3_rejection_low_precision_long_sequence():
    log_ratio = torch.full((1, 32768), -(2.0**-10), dtype=torch.bfloat16)
    mask = torch.ones_like(log_ratio, dtype=torch.float32)
    threshold = 1e-2
    expected_sum = _small_k3_reference(log_ratio.double()).sum().item()
    assert expected_sum > threshold

    keep, metrics = compute_rollout_rejection_mask(log_ratio, mask, "seq_sum_k3", threshold)

    assert not keep.any()
    assert metrics["rollout_rs_seq_sum_k3_mean"] == pytest.approx(expected_sum, rel=5e-3)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_offpolicy_k3_metric_low_precision_inputs(dtype):
    rollout_log_prob = torch.zeros((2, 3), dtype=dtype)
    old_log_prob = rollout_log_prob + torch.tensor([[-(2.0**-10), 2.0**-10, 0.5], [-1e-3, 1e-3, -0.5]], dtype=dtype)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    log_ratio = (old_log_prob - rollout_log_prob)[:, :2]
    expected = _small_k3_reference(log_ratio.double()).mean().item()

    metrics = compute_offpolicy_metrics(old_log_prob, rollout_log_prob, mask)

    assert metrics["k3_kl"] == pytest.approx(expected, rel=1e-2, abs=0)


def test_k3_seq_mean_rejection_with_long_float16_mask():
    # 65,536 tokens exceed the float16 maximum (65,504), so the token count must not be summed in float16.
    log_ratio = torch.full((1, 65536), 2.0, dtype=torch.float16)
    mask = torch.ones_like(log_ratio)
    expected_mean = math.expm1(2.0) - 2.0

    keep, metrics = compute_rollout_rejection_mask(log_ratio, mask, "seq_mean_k3", 1.0)

    assert not keep.any()
    assert metrics["rollout_rs_seq_mean_k3_mean"] == pytest.approx(expected_mean, rel=1e-3)


def test_offpolicy_k3_metric_with_long_float16_mask():
    rollout_log_prob = torch.zeros((2, 40000), dtype=torch.float16)
    old_log_prob = rollout_log_prob + 0.5
    mask = torch.ones_like(rollout_log_prob)

    metrics = compute_offpolicy_metrics(old_log_prob, rollout_log_prob, mask)

    assert metrics["k3_kl"] == pytest.approx(math.expm1(0.5) - 0.5, rel=1e-3)


if __name__ == "__main__":
    unittest.main()
