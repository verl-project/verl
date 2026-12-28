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

import asyncio

import pytest
from hydra import compose, initialize_config_module

from verl.trainer import main_generation_server
from verl.workers.rollout.replica import RolloutReplica


@pytest.fixture
def config():
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        return compose(
            config_name="ppo_trainer",
            overrides=[
                "trainer.nnodes=1",
                "trainer.n_gpus_per_node=4",
                "actor_rollout_ref.rollout.name=vllm",
                "actor_rollout_ref.rollout.load_format=auto",
                "actor_rollout_ref.rollout.tensor_model_parallel_size=2",
            ],
        )


@pytest.fixture
def replica_sizes(monkeypatch):
    sizes = []

    class RecordingReplica(RolloutReplica):
        async def init_standalone(self):
            sizes.append(self.world_size)

        async def launch_servers(self):
            pytest.fail("unexpected GPU launch")

    monkeypatch.setattr(main_generation_server, "get_rollout_replica_class", lambda name: RecordingReplica)
    return sizes


@pytest.mark.parametrize(("gpus", "dp", "expected_sizes"), [(4, 1, [2, 2]), (5, 1, [2, 2]), (4, 2, [4])])
def test_start_server_replica_sizes(config, replica_sizes, gpus, dp, expected_sizes):
    config.trainer.n_gpus_per_node = gpus
    config.actor_rollout_ref.rollout.data_parallel_size = dp
    asyncio.run(main_generation_server.start_server(config))
    assert replica_sizes == expected_sizes


def test_start_server_requires_one_replica(config, replica_sizes):
    config.actor_rollout_ref.rollout.data_parallel_size = 4
    with pytest.raises(ValueError, match="8 GPUs.*4"):
        asyncio.run(main_generation_server.start_server(config))
    assert not replica_sizes
