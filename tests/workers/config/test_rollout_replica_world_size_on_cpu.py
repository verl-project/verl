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
"""A vLLM replica's GPU count includes pipeline stages and prefill context-parallel ranks."""

from types import SimpleNamespace

import pytest

from verl.workers.config.rollout import RolloutConfig, rollout_context_parallel_size, rollout_replica_world_size


def _config(tp=1, dp=1, pp=1, engine_kwargs=None):
    return SimpleNamespace(
        tensor_model_parallel_size=tp,
        data_parallel_size=dp,
        pipeline_model_parallel_size=pp,
        engine_kwargs=engine_kwargs or {},
    )


def test_world_size_without_context_parallelism():
    assert rollout_context_parallel_size(_config()) == 1
    assert rollout_replica_world_size(_config(tp=2, dp=2, pp=2)) == 8


def test_prefill_context_parallel_ranks_occupy_gpus():
    config = _config(tp=1, pp=2, engine_kwargs={"vllm": {"prefill_context_parallel_size": 2}})
    assert rollout_context_parallel_size(config) == 2
    assert rollout_replica_world_size(config) == 4


def test_decode_context_parallelism_adds_no_gpus():
    config = _config(tp=2, engine_kwargs={"vllm": {"decode_context_parallel_size": 2}})
    assert rollout_replica_world_size(config) == 2


@pytest.mark.parametrize("value", [-1, 1.5])
def test_invalid_prefill_context_parallel_size(value):
    with pytest.raises(ValueError, match="prefill_context_parallel_size"):
        rollout_context_parallel_size(_config(engine_kwargs={"vllm": {"prefill_context_parallel_size": value}}))


def test_vllm_accepts_pipeline_parallelism():
    assert RolloutConfig(name="vllm", pipeline_model_parallel_size=2).pipeline_model_parallel_size == 2
    with pytest.raises(NotImplementedError):
        RolloutConfig(name="sglang", pipeline_model_parallel_size=2)
