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

import pytest
import torch

from verl import DataProto
from verl.trainer.ppo.core_algos import AdaptiveKLController, FixedKLController
from verl.trainer.ppo.trainer_utils import apply_kl_penalty


def _make_batch(mask):
    return DataProto.from_dict(
        tensors={
            "response_mask": mask,
            "token_level_scores": torch.zeros_like(mask, dtype=torch.float32),
            "old_log_probs": -0.89 * mask,
            "ref_log_prob": -1.0 * mask,
        }
    )


@pytest.mark.parametrize("padding", [0, 1, 6])
def test_reward_kl_ignores_padding(padding):
    # Ten responses contribute fifteen tokens. The controller counts responses.
    mask = torch.tensor([[1, 0], [1, 1]] * 5 + [[0, 0]] * padding)
    data = _make_batch(mask)
    ctrl = AdaptiveKLController(init_kl_coef=1.0, target_kl=0.1, horizon=100)

    data, metrics = apply_kl_penalty(data, ctrl)

    assert metrics["actor/reward_kl_penalty"] == pytest.approx(0.11)
    assert metrics["actor/reward_kl_penalty_coeff"] == 1.0
    assert ctrl.value == pytest.approx(1.01)
    torch.testing.assert_close(data.batch["token_level_rewards"], -0.11 * mask)


def test_fully_masked_batch_leaves_controller_unchanged():
    data = _make_batch(torch.zeros(3, 2, dtype=torch.long))
    data.batch["token_level_scores"].fill_(1.0)
    ctrl = AdaptiveKLController(init_kl_coef=0.5, target_kl=0.1, horizon=100)

    data, metrics = apply_kl_penalty(data, ctrl)

    assert metrics["actor/reward_kl_penalty"] == 0.0
    assert ctrl.value == 0.5
    torch.testing.assert_close(data.batch["token_level_rewards"], torch.ones(3, 2))


def test_reward_kl_weights_responses_equally_across_lengths():
    mask = torch.tensor([[1, 0], [0, 0], [1, 1]], dtype=torch.bool)
    data = _make_batch(mask)
    data.batch["old_log_probs"] = torch.tensor([[-1.0, -0.5], [-0.5, -0.5], [-0.8, -0.6]])
    ctrl = FixedKLController(kl_coef=0.5)

    data, metrics = apply_kl_penalty(data, ctrl)

    # The first response has a valid zero KL. The last has mean KL 0.3.
    assert metrics["actor/reward_kl_penalty"] == pytest.approx(0.15)
    torch.testing.assert_close(data.batch["token_level_rewards"], torch.tensor([[0.0, 0.0], [0.0, 0.0], [-0.1, -0.2]]))
