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
"""GPU test for SGLang's untruncated and finite-top-k score centering paths.

Usage (one GPU):
  pytest tests/workers/rollout/rollout_sglang/test_sglang_score_centering.py -v -s

Environment overrides:
  SCORE_CENTERING_TEST_MODEL_PATH - model (default ~/models/Qwen/Qwen2.5-0.5B-Instruct)
"""

import asyncio
import os

import numpy as np
import pytest
import ray
import torch
from hydra import compose, initialize_config_dir
from tensordict import TensorDict

from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput
from verl.trainer.ppo.score_centering import score_centering_ppo_loss
from verl.trainer.utils.config import _validate_score_centering_config
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.rollout.replica import get_rollout_replica_class

MODEL_PATH = os.path.expanduser(os.getenv("SCORE_CENTERING_TEST_MODEL_PATH", "~/models/Qwen/Qwen2.5-0.5B-Instruct"))
CONFIG_DIR = os.path.join(os.path.dirname(__file__), "../../../../verl/trainer/config")


def _make_config():
    with initialize_config_dir(config_dir=os.path.abspath(CONFIG_DIR), version_base=None):
        config = compose(
            config_name="ppo_trainer",
            overrides=[
                "algorithm.rollout_correction.bypass_mode=true",
                "algorithm.rollout_correction.loss_type=reinforce",
                "algorithm.rollout_correction.score_centering=true",
                "actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode",
                "+actor_rollout_ref.actor.policy_loss.rollout_correction=${algorithm.rollout_correction}",
            ],
        )
    rollout = config.actor_rollout_ref.rollout
    config.actor_rollout_ref.model.path = MODEL_PATH
    rollout.name = "sglang"
    rollout.tensor_model_parallel_size = 1
    rollout.prompt_length = 256
    rollout.response_length = 32
    rollout.max_model_len = 1024
    rollout.max_num_seqs = 8
    rollout.gpu_memory_utilization = 0.4
    rollout.load_format = "auto"
    rollout.calculate_log_probs = True
    rollout.topk_log_probs = 32
    _validate_score_centering_config(config)
    return config


def _assert_trainer_loss(actor_config, prompt_ids, output, vocab_size, complete):
    response_length = len(output.token_ids)
    trajectory = AgentLoopOutput(
        prompt_ids=prompt_ids,
        response_ids=output.token_ids,
        response_logprobs=output.log_probs,
        response_mask=[1] * response_length,
        metrics=AgentLoopMetrics(generate_sequences=0.0, tool_calls=0.0, compute_score=0.0),
        extra_fields=output.extra_fields,
    ).as_dict()
    input_ids = torch.cat((trajectory["prompts"], trajectory["responses"]))
    offsets = torch.tensor([0, input_ids.numel()])
    data = TensorDict(
        {
            "prompts": torch.nested.as_nested_tensor([trajectory["prompts"]], layout=torch.jagged),
            "responses": torch.nested.as_nested_tensor([trajectory["responses"]], layout=torch.jagged),
            "old_log_probs": trajectory["rollout_log_probs"].unsqueeze(0),
            "response_mask": trajectory["response_mask"].unsqueeze(0),
            "advantages": torch.ones(1, response_length),
        },
        batch_size=[1],
    )
    for key in ("rollout_topk_ids", "rollout_topk_log_probs", "rollout_support_complete"):
        data[key] = torch.nested.nested_tensor_from_jagged(trajectory[key], offsets)
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=response_length, global_batch_size=1)

    # Exercise the actor contract without loading a second model. Give the real next tokens
    # finite trainer log-probs, including when score centering renormalizes over the support.
    next_ids = input_ids.roll(-1)
    logits = torch.zeros(input_ids.numel(), vocab_size)
    logits[torch.arange(input_ids.numel()), next_ids] = 1.0
    log_probs = logits.log_softmax(dim=-1).gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
    hook = score_centering_ppo_loss(actor_config, student_logits=logits.unsqueeze(0), data=data)
    hook["log_probs"] = log_probs.unsqueeze(0)
    model_output = {
        key: torch.nested.nested_tensor_from_jagged(value.squeeze(0), offsets) for key, value in hook.items()
    }
    loss, metrics = score_centering_ppo_loss(actor_config, model_output=model_output, data=data)

    assert loss.ndim == 0 and torch.isfinite(loss)
    assert metrics["actor/sc_support_aligned"].aggregate() == float(complete)
    head_mass = np.exp(output.extra_fields["response_topk_log_probs"]).sum(axis=-1)
    assert metrics["actor/sc_sampler_head_mass"].aggregate() == pytest.approx(head_mass.mean(), abs=1e-4)
    assert metrics["actor/sc_sampler_tail_mass"].aggregate() == pytest.approx(
        np.maximum(1.0 - head_mass, 0.0).mean(), abs=1e-4
    )


def test_sglang_score_centering_rollout_paths():
    ray.init(ignore_reinit_error=True, runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "false"}})
    try:
        config = _make_config()
        model_config = omega_conf_to_dataclass(config.actor_rollout_ref.model)
        actor_config = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
        vocab_size = model_config.hf_config.vocab_size
        # A predictable continuation keeps the untruncated sample in the recorded head.
        prompt = "1 2 3 4 5 6 7 8 9 10\n" * 6 + "1 2 3 4"
        prompt_ids = model_config.tokenizer.encode(prompt, add_special_tokens=False)
        replica = get_rollout_replica_class("sglang")(
            replica_rank=0,
            config=config.actor_rollout_ref.rollout,
            model_config=config.actor_rollout_ref.model,
            gpus_per_node=1,
        )
        asyncio.run(replica.init_standalone())
        handle = replica._server_handle

        for case, temperature, top_k, top_p, k, complete in (
            ("untruncated", 0.8, -1, 1.0, 32, False),
            ("complete-support", 0.8, 16, 0.9, 32, True),
            ("truncated-support", 1.0, 32, 1.0, 8, False),
        ):
            output = ray.get(
                handle.generate.remote(
                    prompt_ids=prompt_ids,
                    sampling_params={
                        "temperature": temperature,
                        "top_k": top_k,
                        "top_p": top_p,
                        "min_p": 0.0,
                        "max_tokens": 8,
                        "logprobs": True,
                        "topk_log_probs": k,
                    },
                    request_id=case,
                )
            )
            assert output.token_ids, case
            response_length = len(output.token_ids)
            assert len(output.log_probs) == response_length, case
            head = output.extra_fields["response_topk_log_probs"]
            head_ids = output.extra_fields["response_topk_ids"]
            coverage = output.extra_fields["response_support_complete"]
            assert head.shape == head_ids.shape == (response_length, k), case
            assert coverage.shape == (response_length,) and coverage.dtype == np.bool_, case
            np.testing.assert_array_equal(coverage, complete, err_msg=case)
            assert np.all(head <= 0) and np.all(head[:, :-1] + 1e-6 >= head[:, 1:]), case
            mass = np.exp(head).sum(axis=-1)
            assert np.all((mass > 0) & (mass <= 1.0 + 1e-4)), case

            if complete:
                finite = np.isfinite(head)
                assert np.all(np.isneginf(head[~finite])) and np.all((~finite).any(axis=-1))
                np.testing.assert_allclose(mass, 1.0, rtol=0, atol=1e-4)
                assert np.issubdtype(head_ids.dtype, np.integer)
                assert np.all((head_ids >= 0) & (head_ids < vocab_size))
                assert all(np.unique(row).size == k for row in head_ids)
            else:
                assert np.isfinite(head).all(), case

            sampled = head_ids == np.asarray(output.token_ids)[:, None]
            output_logprobs = np.asarray(output.log_probs, dtype=np.float64)
            in_head = sampled.any(axis=-1)
            if complete:
                assert np.all(sampled.sum(axis=-1) == 1), case
            else:
                assert np.all(sampled.sum(axis=-1) <= 1), case
                if np.any(~in_head):
                    assert np.all(output_logprobs[~in_head] <= head[~in_head, -1] + 1e-4), case
            if np.any(in_head):
                np.testing.assert_allclose(head[sampled], output_logprobs[in_head], rtol=0, atol=1e-4, err_msg=case)
            if case != "truncated-support":
                _assert_trainer_loss(actor_config, prompt_ids, output, vocab_size, complete)
    finally:
        ray.shutdown()
