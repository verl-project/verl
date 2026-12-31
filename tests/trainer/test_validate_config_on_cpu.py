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

from contextlib import nullcontext

import pytest
from hydra import compose, initialize_config_module

from verl.trainer.utils.config import validate_config


@pytest.mark.parametrize(
    "do_sample, train_temperature, val_temperature, valid",
    [
        (True, 1.0, 0.7, True),
        (True, 0.0, 0.7, True),
        (True, 1.0, 0.0, False),
        (True, 1.0, -0.1, False),
        (False, 1.0, 0.0, True),
        (False, 1.0, 0.7, True),
    ],
)
def test_validation_sampling_temperature(do_sample, train_temperature, val_temperature, valid):
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        config = compose(
            config_name="ppo_trainer",
            overrides=[
                "algorithm.adv_estimator=grpo",
                "actor_rollout_ref.rollout.name=vllm",
                "actor_rollout_ref.rollout.n=4",
                f"actor_rollout_ref.rollout.temperature={train_temperature}",
                f"actor_rollout_ref.rollout.val_kwargs.do_sample={do_sample}",
                f"actor_rollout_ref.rollout.val_kwargs.temperature={val_temperature}",
            ],
        )

    expected = nullcontext() if valid else pytest.raises(AssertionError, match=r"val_kwargs\.temperature")
    with expected:
        validate_config(config, use_reference_policy=False, use_critic=False)
