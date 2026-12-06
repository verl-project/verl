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
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_module
from hydra.utils import instantiate
from omegaconf import OmegaConf

from verl.protocol import DataProto
from verl.trainer.ppo.core_algos import AdvantageEstimator
from verl.trainer.ppo.v1.utils import compute_advantage, compute_advantage_for_multi_trajectories


@pytest.mark.parametrize(
    ("lam", "lam_critic", "actor_gae", "returns"),
    [
        (0.0, 1.0, [-3.0, 5.0, 4.0], [2.5, 5.0, 8.0]),
        (1.0, 0.0, [0.5, 7.0, 4.0], [-1.0, 3.0, 8.0]),
        (0.5, 0.5, [-1.5, 6.0, 4.0], [0.5, 4.0, 8.0]),
        (0.5, None, [-1.5, 6.0, 4.0], [0.5, 4.0, 8.0]),
    ],
)
def test_gae_actor_and_critic_lambdas(lam, lam_critic, actor_gae, returns):
    # Valid tokens have TD residuals [-3, 5, 4]. Skip the observation and right padding.
    mask = torch.tensor([[1, 0, 1, 1, 0]])
    data = DataProto.from_dict(
        tensors={
            "token_level_rewards": torch.tensor([[0.0, 99.0, 1.0, 8.0, 99.0]]),
            "values": torch.tensor([[2.0, 99.0, -2.0, 4.0, 99.0]]),
            "response_mask": mask,
        }
    )
    config = OmegaConf.create({} if lam_critic is None else {"lam_critic": lam_critic})
    result = compute_advantage_for_multi_trajectories(
        data, ["prompt_0_0"], AdvantageEstimator.GAE, gamma=0.5, lam=lam, config=config
    )

    actor_gae = torch.tensor(actor_gae)
    expected_advantages = (actor_gae - actor_gae.mean()) / actor_gae.std()
    torch.testing.assert_close(result.batch["advantages"][mask.bool()], expected_advantages)
    torch.testing.assert_close(result.batch["returns"][mask.bool()], torch.tensor(returns))


@pytest.fixture
def batch_data() -> DataProto:
    tensors = {
        "token_level_rewards": torch.tensor(
            [
                [100, 0, 0, 0],
                [1, 2, 3, 4],
                [200, 200, 0, 0],
                [150, 0, 0, 150],
                [4, 5, 6, 7],
                [8, 9, 10, 11],
            ],
            dtype=torch.float32,
        ),
        "response_mask": torch.tensor(
            [
                [1, 0, 0, 0],
                [1, 1, 1, 1],
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [1, 1, 0, 1],
                [0, 0, 0, 0],
            ],
            dtype=torch.long,
        ),
    }
    non_tensors = {
        "uid": np.array(["prompt_a"] * 6, dtype=object),
    }
    return DataProto.from_dict(tensors=tensors, non_tensors=non_tensors)


def test_critic_lambda_override_leaves_grpo_unchanged(batch_data: DataProto):
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        grpo = ["algorithm.adv_estimator=grpo"]
        default = instantiate(compose(config_name="ppo_trainer", overrides=grpo).algorithm)
        override = instantiate(
            compose(config_name="ppo_trainer", overrides=[*grpo, "algorithm.lam_critic=0"]).algorithm
        )
    assert default.lam_critic is None
    assert override.lam_critic == 0

    keys = [f"prompt_a_{i}_0" for i in range(len(batch_data))]
    expected = compute_advantage_for_multi_trajectories(batch_data, keys, default.adv_estimator, config=default)
    expected_fields = expected.batch.select("advantages", "returns").clone()
    actual = compute_advantage_for_multi_trajectories(batch_data, keys, override.adv_estimator, config=override)
    for field in expected_fields.keys():
        torch.testing.assert_close(actual.batch[field], expected_fields[field])


def test_compute_advantage_for_single_trajectory(batch_data: DataProto):
    result = compute_advantage_for_multi_trajectories(
        data=batch_data,
        batch_keys=[f"prompt_a_{i}_0" for i in range(len(batch_data))],
        adv_estimator=AdvantageEstimator.GRPO,
    )
    expected = compute_advantage(
        batch_data,
        adv_estimator=AdvantageEstimator.GRPO,
    )
    assert torch.equal(result.batch["advantages"], expected.batch["advantages"])
    assert torch.equal(result.batch["returns"], expected.batch["returns"])


def test_compute_advantage_for_multi_trajectories(batch_data: DataProto):
    result = compute_advantage_for_multi_trajectories(
        data=batch_data,
        batch_keys=["prompt_a_0_0", "prompt_a_0_1", "prompt_a_2_0", "prompt_a_2_1", "prompt_a_3_0", "prompt_a_4_0"],
        adv_estimator=AdvantageEstimator.GRPO,
    )
    expected = compute_advantage(
        batch_data.select_idxs([1, 3, 4, 5]),
        adv_estimator=AdvantageEstimator.GRPO,
    )
    gather_row_indices = [0, 0, 1, 1, 2, 3]
    gather_col_indices = [0, 0, 1, 1, 0, 0]
    adv_expected = (
        expected.batch["advantages"][gather_row_indices, gather_col_indices].unsqueeze(-1)
        * result.batch["response_mask"]
    )
    assert torch.equal(result.batch["advantages"], adv_expected)
    assert torch.equal(result.batch["returns"], adv_expected)
