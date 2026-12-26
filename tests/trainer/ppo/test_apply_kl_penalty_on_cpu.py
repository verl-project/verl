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
"""CPU regression tests for reward KL calculation with synthetic padding rows."""

import pytest
import torch

from verl import DataProto
from verl.trainer.ppo.core_algos import AdaptiveKLController
from verl.trainer.ppo.trainer_utils import apply_kl_penalty


def _make_kl_batch(num_real: int, num_padding: int, seed: int = 0) -> DataProto:
    gen = torch.Generator().manual_seed(seed)
    real_mask = torch.ones((num_real, 1), dtype=torch.long)
    pad_mask = torch.zeros((num_padding, 1), dtype=torch.long)
    mask = torch.cat([real_mask, pad_mask], dim=0)
    old_log_probs = torch.cat(
        [
            torch.full((num_real, 1), -0.89, dtype=torch.float32),
            -2.0 * torch.rand((num_padding, 1), generator=gen),
        ],
        dim=0,
    )
    ref_log_prob = torch.cat(
        [
            torch.full((num_real, 1), -1.0, dtype=torch.float32),
            -2.0 * torch.rand((num_padding, 1), generator=gen),
        ],
        dim=0,
    )
    return DataProto.from_dict(
        tensors={
            "response_mask": mask,
            "token_level_scores": torch.zeros_like(mask, dtype=torch.float32),
            "old_log_probs": old_log_probs,
            "ref_log_prob": ref_log_prob,
        }
    )


@pytest.mark.parametrize("num_padding", [0, 6, 30])
def test_apply_kl_penalty_ignores_zero_mask_padding_rows(num_padding: int):
    """Zero-token synthetic padding rows must not dilute KL or alter controller updates."""
    ctrl = AdaptiveKLController(init_kl_coef=1.0, target_kl=0.1, horizon=100)
    data, metrics = apply_kl_penalty(_make_kl_batch(num_real=10, num_padding=num_padding), ctrl, kl_penalty="kl")

    assert metrics["actor/reward_kl_penalty"] == pytest.approx(0.11, rel=1e-5)
    assert metrics["actor/reward_kl_penalty_coeff"] == pytest.approx(1.0)
    assert ctrl.value == pytest.approx(1.01, rel=1e-5)
    assert torch.count_nonzero(data.batch["token_level_rewards"][10:]) == 0


def test_apply_kl_penalty_all_padding_batch_skips_controller_update():
    """All-zero response masks produce zero KL without altering controller state."""
    ctrl = AdaptiveKLController(init_kl_coef=1.0, target_kl=0.1, horizon=100)
    data, metrics = apply_kl_penalty(_make_kl_batch(num_real=0, num_padding=4), ctrl, kl_penalty="kl")

    assert metrics["actor/reward_kl_penalty"] == 0.0
    assert metrics["actor/reward_kl_penalty_coeff"] == pytest.approx(1.0)
    assert ctrl.value == pytest.approx(1.0)
    assert torch.equal(data.batch["token_level_rewards"], torch.zeros((4, 1), dtype=torch.float32))
