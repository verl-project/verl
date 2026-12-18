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

from types import SimpleNamespace

import torch

from verl.trainer.ppo.core_algos import (
    compute_gae_advantage_return,
    compute_reinforce_plus_plus_outcome_advantage,
)


def test_gae_accepts_bool_response_mask():
    rewards = torch.tensor([[1.0, 2.0, 3.0], [0.5, 0.0, 0.0]])
    values = torch.tensor([[0.2, 0.3, 0.1], [0.4, 0.1, 0.0]])
    mask_bool = torch.tensor([[True, True, False], [True, False, False]])

    adv_bool, ret_bool = compute_gae_advantage_return(rewards, values, mask_bool, 1.0, 1.0)
    adv_float, ret_float = compute_gae_advantage_return(rewards, values, mask_bool.float(), 1.0, 1.0)

    torch.testing.assert_close(adv_bool, adv_float)
    torch.testing.assert_close(ret_bool, ret_float)


def test_reinforce_plus_plus_accepts_bool_response_mask():
    rewards = torch.tensor([[1.0, 2.0, 3.0], [0.5, 1.0, 0.0]])
    mask_bool = torch.tensor([[True, True, False], [True, False, False]])
    config = SimpleNamespace(gamma=0.9)

    adv_bool, ret_bool = compute_reinforce_plus_plus_outcome_advantage(rewards, mask_bool, config=config)
    adv_float, ret_float = compute_reinforce_plus_plus_outcome_advantage(rewards, mask_bool.float(), config=config)

    torch.testing.assert_close(adv_bool, adv_float)
    torch.testing.assert_close(ret_bool, ret_float)
