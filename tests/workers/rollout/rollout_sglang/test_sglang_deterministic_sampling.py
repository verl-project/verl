# Copyright 2026 Individual Contributor: Zhibo Zhang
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
"""GPU test: SGLang deterministic rollout keeps GRPO samples distinct and replayable.

With SGLang deterministic inference on, a request without its own sampling seed uses
SGLang's default seed, so the n samples of one prompt decode identical tokens. verl
now derives a per-request seed from (rollout.seed, request_id). This test checks:

1. rollout.full_determinism turns on SGLang deterministic inference;
2. the n samples of one prompt (det-{priority} ids) are not all identical;
3. replaying a request id reproduces its tokens and log-probs bitwise.

Usage (one GPU; the default fa3 backend needs Hopper):
  pytest tests/workers/rollout/rollout_sglang/test_sglang_deterministic_sampling.py -v -s

Environment overrides:
  DETERMINISTIC_SAMPLING_TEST_MODEL_PATH - model (default ~/models/Qwen/Qwen2.5-0.5B-Instruct)
  DETERMINISTIC_SAMPLING_TEST_ATTENTION_BACKEND - SGLang attention backend (default fa3; use
    triton on GPUs without fa3, it also keeps the radix cache in deterministic mode)
"""

import asyncio
import os

import ray
from hydra import compose, initialize_config_dir

from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.rollout.replica import get_rollout_replica_class

MODEL_PATH = os.path.expanduser(
    os.getenv("DETERMINISTIC_SAMPLING_TEST_MODEL_PATH", "~/models/Qwen/Qwen2.5-0.5B-Instruct")
)
ATTENTION_BACKEND = os.getenv("DETERMINISTIC_SAMPLING_TEST_ATTENTION_BACKEND", "fa3")
CONFIG_DIR = os.path.join(os.path.dirname(__file__), "../../../../verl/trainer/config")
GROUP_SIZE = 4


def _make_config():
    with initialize_config_dir(config_dir=os.path.abspath(CONFIG_DIR), version_base=None):
        config = compose(config_name="ppo_trainer")
    rollout = config.actor_rollout_ref.rollout
    config.actor_rollout_ref.model.path = MODEL_PATH
    rollout.name = "sglang"
    rollout.full_determinism = True
    rollout.seed = 42
    rollout.tensor_model_parallel_size = 1
    rollout.prompt_length = 256
    rollout.response_length = 64
    rollout.max_model_len = 1024
    rollout.max_num_seqs = 8
    rollout.gpu_memory_utilization = 0.4
    rollout.load_format = "auto"
    rollout.calculate_log_probs = True
    rollout.engine_kwargs.sglang = {"attention_backend": ATTENTION_BACKEND}
    return config


def _generate(handle, prompt_ids, request_id):
    return ray.get(
        handle.generate.remote(
            prompt_ids=prompt_ids,
            sampling_params={"temperature": 1.0, "top_k": -1, "top_p": 1.0, "max_tokens": 48, "logprobs": True},
            request_id=request_id,
        )
    )


def test_sglang_deterministic_rollout_keeps_group_samples_distinct_and_replayable():
    ray.init(ignore_reinit_error=True, runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "false"}})
    try:
        config = _make_config()
        model_config = omega_conf_to_dataclass(config.actor_rollout_ref.model)
        # An open-ended prompt so different seeds give different continuations.
        prompt_ids = model_config.tokenizer.encode("Write a short story about a robot.", add_special_tokens=False)
        replica = get_rollout_replica_class("sglang")(
            replica_rank=0,
            config=config.actor_rollout_ref.rollout,
            model_config=config.actor_rollout_ref.model,
            gpus_per_node=1,
        )
        asyncio.run(replica.init_standalone())
        handle = replica._server_handle

        group = [_generate(handle, prompt_ids, f"det-{priority}") for priority in range(GROUP_SIZE)]
        for output in group:
            assert output.token_ids and len(output.log_probs) == len(output.token_ids)
        distinct = {tuple(output.token_ids) for output in group}
        assert len(distinct) > 1, "all n samples of one prompt are identical: GRPO group would collapse"

        replay = _generate(handle, prompt_ids, "det-0")
        assert replay.token_ids == group[0].token_ids
        assert replay.log_probs == group[0].log_probs
    finally:
        ray.shutdown()
