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
from verl.trainer.config import AlgoConfig
from verl.trainer.ppo.trainer_utils import compute_advantage
from verl.utils.tensor.torch_functional import masked_var, masked_whiten


@pytest.mark.parametrize("estimator", ["gae", "reinforce_plus_plus"])
@pytest.mark.parametrize("valid_tokens", [1, 2])
def test_advantage_whitening_accepts_single_remaining_token(estimator, valid_tokens):
    mask = torch.tensor([[1, 0], [valid_tokens == 2, 0]])
    rewards = torch.tensor([[2.0, 0.0], [4.0, 0.0]]) * mask
    data = DataProto.from_dict(tensors={"token_level_rewards": rewards, "response_mask": mask, "values": 0.5 * mask})

    result = compute_advantage(data, adv_estimator=estimator, config=AlgoConfig(gamma=1.0))

    torch.testing.assert_close(result.batch["returns"], rewards)
    if valid_tokens == 1:
        torch.testing.assert_close(result.batch["advantages"], torch.zeros_like(rewards))
    else:
        expected = torch.tensor([-1.0, 1.0]) / 2**0.5
        torch.testing.assert_close(result.batch["advantages"][mask.bool()], expected)


def test_singleton_whitening_preserves_mean_when_requested():
    values = torch.tensor([2.0, float("nan")])
    mask = torch.tensor([True, False])

    torch.testing.assert_close(masked_whiten(values, mask, shift_mean=False), torch.tensor([2.0, 0.0]))


def test_whitening_still_rejects_empty_masks():
    with pytest.raises(ValueError, match="At least one element"):
        masked_whiten(torch.ones(2), torch.zeros(2))


def test_sample_variance_still_rejects_singleton_masks():
    with pytest.raises(ValueError, match="sum of the mask is one"):
        masked_var(torch.tensor([2.0, 0.0]), torch.tensor([1, 0]))
