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
from verl.trainer.config import AlgoConfig
from verl.trainer.ppo.core_algos import (
    compute_gae_advantage_return,
    compute_gdpo_outcome_advantage,
    compute_gpg_outcome_advantage,
    compute_grpo_outcome_advantage,
    compute_grpo_passk_outcome_advantage,
    compute_grpo_vectorized_outcome_advantage,
    compute_multi_turn_optimal_token_baseline_advantage,
    compute_opo_outcome_advantage,
    compute_optimal_token_baseline_advantage,
    compute_reinforce_plus_plus_baseline_outcome_advantage,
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


OUTCOME_GROUP_ESTIMATORS = [
    ("grpo", compute_grpo_outcome_advantage),
    ("grpo_vectorized", compute_grpo_vectorized_outcome_advantage),
    ("gdpo", compute_gdpo_outcome_advantage),
    ("grpo_passk", compute_grpo_passk_outcome_advantage),
    ("reinforce_plus_plus_baseline", compute_reinforce_plus_plus_baseline_outcome_advantage),
    ("rloo", compute_rloo_outcome_advantage),
    ("rloo_vectorized", compute_rloo_vectorized_outcome_advantage),
    ("opo", compute_opo_outcome_advantage),
    ("gpg", compute_gpg_outcome_advantage),
]

OTB_GROUP_ESTIMATORS = [
    ("optimal_token_baseline", compute_optimal_token_baseline_advantage),
    ("tir_optimal_token_baseline", compute_multi_turn_optimal_token_baseline_advantage),
]


def _build_index_variants() -> tuple[np.ndarray, dict[str, object]]:
    ref_index = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)
    non_contig = torch.tensor([0, 99, 0, 99, 1, 99, 1, 99, 0, 99, 1, 99], dtype=torch.int64)[::2]
    assert not non_contig.is_contiguous()
    variants: dict[str, object] = {
        "np_str": np.array(["g0", "g0", "g1", "g1", "g0", "g1"], dtype=object),
        "list_int": [0, 0, 1, 1, 0, 1],
        "tensor_int64": torch.tensor([0, 0, 1, 1, 0, 1], dtype=torch.int64),
        "tensor_int32": torch.tensor([0, 0, 1, 1, 0, 1], dtype=torch.int32),
        "tensor_non_contig": non_contig,
        "tensor_2d_col": torch.tensor([[0], [0], [1], [1], [0], [1]], dtype=torch.int64),
    }
    return ref_index, variants


@pytest.mark.parametrize("name,estimator_fn", OUTCOME_GROUP_ESTIMATORS)
def test_outcome_advantage_estimators_tensor_index_parity(name: str, estimator_fn):
    """All outcome group advantage estimators must produce identical results across
    numpy, Python list, and torch.Tensor group index representations.
    """
    response_mask = torch.tensor(
        [
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    # Non-zero group means and distinct rewards per group so RLOO baseline subtraction
    # and Pass@k top-2 selection are non-trivial.
    token_level_rewards = torch.tensor(
        [
            [0.0, 1.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 3.5],
            [0.0, 0.0, 2.0, 0.0],
            [5.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0],
            [0.0, 8.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    raw_unbaselined = token_level_rewards.sum(dim=-1, keepdim=True) * response_mask
    config = AlgoConfig()

    ref_index, variants = _build_index_variants()
    if name in ("grpo", "rloo_vectorized"):
        variants["tensor_bfloat16"] = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 1.0], dtype=torch.bfloat16)

    adv_ref, ret_ref = estimator_fn(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=ref_index,
        config=config,
    )
    if name == "rloo":
        assert not torch.allclose(adv_ref, raw_unbaselined)

    for variant_name, idx in variants.items():
        adv, ret = estimator_fn(
            token_level_rewards=token_level_rewards,
            response_mask=response_mask,
            index=idx,
            config=config,
        )
        if name == "rloo":
            assert not torch.allclose(adv, raw_unbaselined), (
                f"RLOO silently skipped baseline subtraction for index variant {variant_name}"
            )
        assert torch.allclose(adv, adv_ref, rtol=1e-5, atol=1e-6), f"{name} adv mismatch for {variant_name}"
        assert torch.allclose(ret, ret_ref, rtol=1e-5, atol=1e-6), f"{name} ret mismatch for {variant_name}"


@pytest.mark.parametrize("name,estimator_fn", OTB_GROUP_ESTIMATORS)
def test_optimal_token_baseline_estimators_tensor_index_parity(name: str, estimator_fn):
    """OTB and multi-turn TIR-OTB estimators must subtract group baselines and match
    reference outputs when given torch.Tensor group indices.
    """
    torch.manual_seed(42)
    bsz, seq_len, vocab_size = 6, 6, 16
    response_mask = torch.tensor(
        [
            [1.0, 1.0, 0.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    token_level_rewards = (torch.rand(bsz, seq_len, dtype=torch.float32) + 0.5) * response_mask
    logits = torch.randn(bsz, seq_len, vocab_size, dtype=torch.float32)
    probs = torch.softmax(logits, dim=-1)
    actions = torch.randint(0, vocab_size, (bsz, seq_len))
    old_log_probs = probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1).log()
    sum_pi_squared = (probs**2).sum(dim=-1)

    ref_index, variants = _build_index_variants()
    adv_ref, ret_ref = estimator_fn(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=ref_index,
        old_log_probs=old_log_probs,
        sum_pi_squared=sum_pi_squared,
    )
    assert not torch.allclose(adv_ref, ret_ref * response_mask)

    for variant_name, idx in variants.items():
        adv, ret = estimator_fn(
            token_level_rewards=token_level_rewards,
            response_mask=response_mask,
            index=idx,
            old_log_probs=old_log_probs,
            sum_pi_squared=sum_pi_squared,
        )
        assert not torch.allclose(adv, ret * response_mask), (
            f"{name} silently skipped baseline subtraction for index variant {variant_name}"
        )
        assert torch.allclose(adv, adv_ref, rtol=1e-5, atol=1e-6), f"{name} adv mismatch for {variant_name}"
        assert torch.allclose(ret, ret_ref, rtol=1e-5, atol=1e-6), f"{name} ret mismatch for {variant_name}"


@pytest.mark.parametrize("name,estimator_fn", OUTCOME_GROUP_ESTIMATORS + OTB_GROUP_ESTIMATORS)
def test_group_advantage_mixed_range_uint64_index_parity(name: str, estimator_fn):
    """Mixed-range uint64 labels [0, 0, 2**63, 2**63, 2**63 + 1, 2**63 + 1] must keep
    2**63 and 2**63 + 1 as distinct groups rather than collapsing them via float64 coercion.
    """
    torch.manual_seed(42)
    response_mask = torch.tensor(
        [
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    token_level_rewards = torch.tensor(
        [
            [0.0, 1.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 3.5],
            [0.0, 0.0, 2.0, 0.0],
            [5.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0],
            [0.0, 8.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    kwargs: dict[str, object] = {
        "token_level_rewards": token_level_rewards,
        "response_mask": response_mask,
        "config": AlgoConfig(),
    }
    if name in ("optimal_token_baseline", "tir_optimal_token_baseline"):
        bsz, seq_len = token_level_rewards.shape
        vocab_size = 16
        probs = torch.softmax(torch.randn(bsz, seq_len, vocab_size, dtype=torch.float32), dim=-1)
        actions = torch.randint(0, vocab_size, (bsz, seq_len))
        kwargs["old_log_probs"] = probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1).log()
        kwargs["sum_pi_squared"] = (probs**2).sum(dim=-1)

    high = 2**63
    distinct_index = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    collapsed_index = np.array([0, 0, 1, 1, 1, 1], dtype=np.int64)

    adv_distinct, ret_distinct = estimator_fn(index=distinct_index, **kwargs)
    adv_collapsed, _ = estimator_fn(index=collapsed_index, **kwargs)
    assert not torch.allclose(adv_distinct, adv_collapsed, rtol=1e-5, atol=1e-6), (
        f"{name} test setup failed to distinguish 3 groups from collapsed 2 groups"
    )

    non_contig_u64 = torch.tensor(
        [0, 7, 0, 7, high, 7, high, 7, high + 1, 7, high + 1, 7],
        dtype=torch.uint64,
    )[::2]
    assert not non_contig_u64.is_contiguous()

    uint64_variants: dict[str, object] = {
        "tensor_uint64": torch.tensor([0, 0, high, high, high + 1, high + 1], dtype=torch.uint64),
        "tensor_uint64_non_contig": non_contig_u64,
        "tensor_uint64_2d_col": torch.tensor([[0], [0], [high], [high], [high + 1], [high + 1]], dtype=torch.uint64),
    }
    if name != "grpo_vectorized":
        # groupwise.as_torch_index casts np.uint64 directly to np.int64 without factorizing.
        uint64_variants["np_uint64"] = np.array([0, 0, high, high, high + 1, high + 1], dtype=np.uint64)
        uint64_variants["list_uint64"] = [0, 0, high, high, high + 1, high + 1]

    for variant_name, idx in uint64_variants.items():
        adv, ret = estimator_fn(index=idx, **kwargs)
        assert torch.allclose(adv, adv_distinct, rtol=1e-5, atol=1e-6), f"{name} adv mismatch for {variant_name}"
        assert torch.allclose(ret, ret_distinct, rtol=1e-5, atol=1e-6), f"{name} ret mismatch for {variant_name}"


@pytest.mark.parametrize(
    "invalid_index",
    [
        pytest.param(torch.zeros((4, 2), dtype=torch.int64), id="2d_non_singleton"),
        pytest.param(torch.tensor(0, dtype=torch.int64), id="0d_scalar"),
    ],
)
@pytest.mark.parametrize("name,estimator_fn", OUTCOME_GROUP_ESTIMATORS + OTB_GROUP_ESTIMATORS)
def test_group_advantage_rejects_invalid_tensor_index_shape(name: str, estimator_fn, invalid_index: torch.Tensor):
    """Non-1D tensor group indices (except trailing singleton dims) must raise ValueError."""
    bsz, seq_len = 4, 3
    response_mask = torch.ones((bsz, seq_len), dtype=torch.float32)
    token_level_rewards = torch.ones((bsz, seq_len), dtype=torch.float32)
    kwargs: dict[str, object] = {
        "token_level_rewards": token_level_rewards,
        "response_mask": response_mask,
        "index": invalid_index,
        "config": AlgoConfig(),
    }
    if name in ("optimal_token_baseline", "tir_optimal_token_baseline"):
        kwargs["old_log_probs"] = torch.full((bsz, seq_len), -1.0, dtype=torch.float32)
        kwargs["sum_pi_squared"] = torch.full((bsz, seq_len), 0.25, dtype=torch.float32)

    with pytest.raises(ValueError, match="Expected 1D group index tensor"):
        estimator_fn(**kwargs)


if __name__ == "__main__":
    unittest.main()
