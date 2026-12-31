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

import pytest
import torch

from verl.trainer.ppo.core_algos import compute_gae_advantage_return


def test_gae_ignores_non_finite_values_on_masked_tokens():
    """NaN/inf in masked-out rewards or values must not poison valid tokens or masked outputs."""
    rewards = torch.tensor(
        [
            [0.0, 1.0, float("nan"), 2.0, float("inf")],
            [1.0, float("-inf"), 0.5, 1.5, 0.0],
        ],
        dtype=torch.float32,
    )
    values = torch.tensor(
        [
            [0.5, 0.25, float("nan"), 0.5, float("-inf")],
            [0.2, float("nan"), 0.3, 0.4, float("inf")],
        ],
        dtype=torch.float32,
    )
    response_mask = torch.tensor(
        [
            [1, 1, 0, 1, 0],
            [1, 0, 1, 1, 0],
        ],
        dtype=torch.float32,
    )

    adv, ret = compute_gae_advantage_return(rewards, values, response_mask, gamma=0.99, lam=0.95)

    assert torch.isfinite(adv).all()
    assert torch.isfinite(ret).all()
    assert torch.equal(adv[~response_mask.bool()], torch.zeros(4, dtype=torch.float32))
    assert torch.equal(ret[~response_mask.bool()], torch.zeros(4, dtype=torch.float32))

    # Verify valid-token returns match exact closed-form GAE when masked tokens are replaced by finite zeros.
    clean_rewards = torch.where(response_mask.bool(), rewards, 0.0)
    clean_values = torch.where(response_mask.bool(), values, 0.0)
    adv_clean, ret_clean = compute_gae_advantage_return(
        clean_rewards, clean_values, response_mask, gamma=0.99, lam=0.95
    )
    assert torch.allclose(adv[response_mask.bool()], adv_clean[response_mask.bool()], atol=1e-6)
    assert torch.allclose(ret[response_mask.bool()], ret_clean[response_mask.bool()], atol=1e-6)


def test_gae_zeros_returns_and_advantages_on_masked_positions():
    """Large sentinel values on observation/padding positions must not leak into returns or advantages."""
    rewards = torch.tensor([[1.0, 0.0, 2.0, 0.0]], dtype=torch.float32)
    values = torch.tensor([[0.5, 999.0, 0.25, -500.0]], dtype=torch.float32)
    response_mask = torch.tensor([[1.0, 0.0, 1.0, 0.0]], dtype=torch.float32)

    adv, ret = compute_gae_advantage_return(rewards, values, response_mask, gamma=1.0, lam=1.0)

    assert torch.equal(adv[response_mask == 0], torch.zeros(2, dtype=torch.float32))
    assert torch.equal(ret[response_mask == 0], torch.zeros(2, dtype=torch.float32))
    # Valid returns: t=2 -> 2.0, t=0 -> 1.0 + 1.0 * 0.25 + (2.0 - 0.25) = 3.0
    assert torch.allclose(ret[response_mask == 1], torch.tensor([3.0, 2.0]), atol=1e-6)


@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.int64, torch.int32, torch.float32, torch.bfloat16])
def test_gae_accepts_bool_and_numeric_response_masks(mask_dtype):
    """Boolean and numeric response masks must produce identical finite GAE results."""
    rewards = torch.tensor([[0.0, 0.5, 0.0, 1.0, 0.0]], dtype=torch.float32)
    values = torch.tensor([[0.2, 0.4, 0.1, 0.6, 0.3]], dtype=torch.float32)
    base_mask = torch.tensor([[0, 1, 0, 1, 0]], dtype=torch.bool)

    adv_bool, ret_bool = compute_gae_advantage_return(rewards, values, base_mask, gamma=0.99, lam=0.95)
    adv_typed, ret_typed = compute_gae_advantage_return(
        rewards, values, base_mask.to(dtype=mask_dtype), gamma=0.99, lam=0.95
    )

    assert torch.equal(adv_bool, adv_typed)
    assert torch.equal(ret_bool, ret_typed)


def test_gae_handles_zero_length_response():
    """Empty (bs, 0) response sequences should return empty tensors instead of crashing torch.stack."""
    rewards = torch.empty((2, 0), dtype=torch.float32)
    values = torch.empty((2, 0), dtype=torch.float32)
    response_mask = torch.empty((2, 0), dtype=torch.bool)

    adv, ret = compute_gae_advantage_return(rewards, values, response_mask, gamma=1.0, lam=1.0)

    assert adv.shape == (2, 0)
    assert ret.shape == (2, 0)
    assert adv.dtype == torch.float32
    assert ret.dtype == torch.float32


def test_gae_preserves_float64_and_all_zero_mask():
    """Preserve floating dtype and return zeros when response_mask is all False."""
    rewards = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    values = torch.tensor([[0.5, 0.25]], dtype=torch.float64)
    mask = torch.zeros((1, 2), dtype=torch.bool)

    adv, ret = compute_gae_advantage_return(rewards, values, mask, gamma=1.0, lam=1.0)

    assert adv.dtype == torch.float64
    assert ret.dtype == torch.float64
    assert torch.equal(adv, torch.zeros_like(rewards))
    assert torch.equal(ret, torch.zeros_like(rewards))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gae_low_precision_and_mixed_empty_shapes(dtype):
    rewards = torch.tensor([[0.0, 1.0, float("nan"), 2.0]], dtype=dtype)
    values = torch.tensor([[0.5, 0.25, float("inf"), 0.5]], dtype=dtype)
    mask = torch.tensor([[1, 1, 0, 1]], dtype=torch.bool)

    adv, ret = compute_gae_advantage_return(rewards, values, mask, gamma=0.99, lam=0.95)
    assert adv.dtype == dtype
    assert ret.dtype == dtype
    assert torch.isfinite(adv).all()
    assert torch.isfinite(ret).all()

    # T=0 with mixed dtypes promotes consistently with non-empty path
    adv0, ret0 = compute_gae_advantage_return(
        torch.empty((2, 0), dtype=torch.bfloat16),
        torch.empty((2, 0), dtype=torch.float32),
        torch.empty((2, 0), dtype=torch.bool),
        gamma=0.99,
        lam=0.95,
    )
    assert adv0.shape == (2, 0) and adv0.dtype == torch.float32
    assert ret0.shape == (2, 0) and ret0.dtype == torch.float32

    # B=0 with T>0
    adv_b0, ret_b0 = compute_gae_advantage_return(
        torch.empty((0, 4), dtype=dtype),
        torch.empty((0, 4), dtype=dtype),
        torch.empty((0, 4), dtype=torch.bool),
        gamma=0.99,
        lam=0.95,
    )
    assert adv_b0.shape == (0, 4) and adv_b0.dtype == dtype
    assert ret_b0.shape == (0, 4) and ret_b0.dtype == dtype
