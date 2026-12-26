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
"""Exercise V1 validation through the built-in loop without a model or inference server."""

import asyncio
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import verl.experimental.agent_loop.agent_loop as loops
from verl.trainer.ppo.v1 import agent_loop_tq, streaming_dataloader
from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config.rollout import RolloutConfig, SamplingConfig
from verl.workers.rollout.replica import TokenOutput


@pytest.mark.parametrize("limit", [0, -1, 4, 4.5, True])
def test_validation_context_must_leave_room_for_a_response(limit):
    with pytest.raises(ValueError, match="max_context_length"):
        RolloutConfig(
            name="vllm", prompt_length=4, max_model_len=16, val_kwargs=SamplingConfig(max_context_length=limit)
        )


@pytest.mark.parametrize("name,capacity", [("trtllm", 16), ("vllm", None), ("vllm", 9), ("sglang", 10)])
def test_validation_context_requires_sufficient_shared_engine_capacity(name, capacity):
    with pytest.raises(ValueError, match="max_context_length"):
        RolloutConfig(
            name=name, prompt_length=4, max_model_len=capacity, val_kwargs=SamplingConfig(max_context_length=10)
        )


@pytest.mark.parametrize(
    "name,key,override",
    [
        ("vllm", "max_model_len", 8192),
        ("vllm", "max-model-len", 8192),
        ("sglang", "context_length", 8192),
        ("sglang", "context_length", 32768),
        ("sglang", "context_length", None),
    ],
)
def test_validation_rejects_insufficient_backend_override(name, key, override):
    with pytest.raises(ValueError, match=rf"engine_kwargs\.{name}\.{key}"):
        RolloutConfig(
            name=name,
            max_model_len=65536,
            val_kwargs=SamplingConfig(max_context_length=32768),
            engine_kwargs={name: {key: override}},
        )


@pytest.mark.parametrize(
    "name,key,override",
    [("vllm", "max_model_len", 32768), ("vllm", "max_model_len", None), ("sglang", "context_length", 32769)],
)
def test_validation_accepts_compatible_backend_overrides(name, key, override):
    kwargs = {"vllm": {"max_model_len": 1}, "sglang": {"context_length": 1}}
    kwargs[name] = {key: override}
    RolloutConfig(
        name=name, max_model_len=65536, val_kwargs=SamplingConfig(max_context_length=32768), engine_kwargs=kwargs
    )
    RolloutConfig(name=name, max_model_len=65536, engine_kwargs={name: {key: 8192}})


@pytest.mark.parametrize("name,capacity", [("vllm", 32768), ("sglang", 32769)])
def test_hydra_validation_context_leaves_train_lengths_unchanged(name, capacity):
    config_dir = Path(__file__).resolve().parents[4] / "verl/trainer/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(
            config_name="ppo_trainer",
            overrides=[
                "data.max_prompt_length=2048",
                "data.max_response_length=6144",
                f"actor_rollout_ref.rollout.name={name}",
                f"actor_rollout_ref.rollout.max_model_len={capacity}",
                "actor_rollout_ref.rollout.val_kwargs.max_context_length=32768",
            ],
        )
    rollout = omega_conf_to_dataclass(config.actor_rollout_ref.rollout)
    assert rollout.val_kwargs.max_context_length == 32768
    assert (rollout.prompt_length, rollout.response_length) == (2048, 6144)


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return [1] * int(messages[0]["content"])


def make_worker(limit):
    worker = object.__new__(agent_loop_tq.AgentLoopWorkerTQ.__ray_metadata__.modified_class)
    worker.config = OmegaConf.create(
        {
            "data": {},
            "actor_rollout_ref": {
                "rollout": {
                    "name": "vllm",
                    "prompt_length": 4,
                    "response_length": 4,
                    "max_model_len": 16,
                    "temperature": 1.0,
                    "top_k": -1,
                    "top_p": 1.0,
                    "calculate_log_probs": True,
                    "topk_log_probs": 0,
                    "n": 1,
                    "agent": {"default_agent_loop": "single_turn_agent"},
                    "val_kwargs": {"temperature": 0, "top_k": -1, "top_p": 1.0, "n": 1, "max_context_length": limit},
                }
            },
        }
    )
    worker.background_tasks = set()
    worker.tokenizer = Tokenizer()
    worker.processor = worker.hf_model_type = worker.reward_loop_worker_handles = None
    worker.dataset_cls = RLHFDataset
    worker.tools = []
    worker.distillation_enabled = False
    return worker


def prompts(validate):
    return tu.get_tensordict(
        {
            "index": torch.arange(2),
            "uid": ["short", "long"],
            "raw_prompt": [[{"role": "user", "content": str(size)}] for size in (2, 4)],
        },
        {"global_steps": 1, "validate": validate},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [None, 6, 16])
async def test_concurrent_train_and_validation_keep_prompt_specific_budgets(monkeypatch, limit):
    worker = make_worker(limit)
    worker.config.actor_rollout_ref.rollout.val_kwargs.n = 2
    requests = []
    stored = {}

    async def score(data):
        response = data.batch["responses"][0]
        # The answer must reach the scorer, not just the server's output buffer.
        return {"reward_score": float(response[-1] == 99), "reward_extra_info": {"length": len(response)}}

    worker.reward_loop_worker_handles = [SimpleNamespace(compute_score=SimpleNamespace(remote=score))]

    async def generate(*, prompt_ids, sampling_params, **kwargs):
        await asyncio.sleep(0)
        requests.append((sampling_params["temperature"], len(prompt_ids), sampling_params.get("max_tokens")))
        assert "_val_context_length" not in sampling_params
        n = sampling_params.get("max_tokens", 4)
        return TokenOutput(
            token_ids=[7] * (n - 1) + [99],
            log_probs=[-0.1] * n,
            routed_experts=np.zeros((len(prompt_ids) + n, 1, 1), dtype=np.int32),
        )

    async def put(**kwargs):
        pass

    async def put_batch(*, keys, fields, partition_id, **kwargs):
        stored[partition_id, keys[0]] = fields

    worker.llm_client = SimpleNamespace(generate=generate)
    monkeypatch.setattr(loops, "rollout_trace_attr", lambda **kwargs: nullcontext())
    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_put", put)
    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_batch_put", put_batch)
    await asyncio.gather(worker.generate_sequences(prompts(True)), worker.generate_sequences(prompts(False)))
    await asyncio.gather(*worker.background_tasks)
    assert len(requests) == len(stored) == 6
    for uid, prompt_size in [("short", 2), ("long", 4)]:
        for partition, sessions in [("train", 1), ("val", 2)]:
            override = limit - prompt_size if limit is not None and partition == "val" else None
            n = override if override is not None else 4
            assert requests.count((int(partition == "train"), prompt_size, override)) == sessions
            for session in range(sessions):
                row = stored[partition, f"{uid}_{session}_0"]
                assert row["responses"][0, -1].item() == 99
                assert row["rm_scores"][0, -1].item() == 1.0
                assert row["extra_fields"][0]["reward_extra_info"]["length"] == n
                assert row["responses"].shape == row["response_mask"].shape == row["rollout_log_probs"].shape == (1, n)
                assert row["routed_experts"].size(1) == row["input_ids"].size(1) == prompt_size + n
    assert worker.config.actor_rollout_ref.rollout.response_length == 4


@pytest.mark.parametrize("unsupported", ["mixed", "default", "custom_config"])
def test_manager_rejects_whole_validation_batch_before_worker_fanout(monkeypatch, unsupported):
    manager = object.__new__(agent_loop_tq.AgentLoopManagerTQ)
    manager.rollout_config = make_worker(16).config.actor_rollout_ref.rollout
    manager._next_worker = 0
    manager.agent_loop_workers = [Mock(), Mock()]
    monkeypatch.setattr(agent_loop_tq.ray, "get", Mock())
    batch = prompts(True)
    if unsupported == "mixed":
        tu.assign_non_tensor_stack(batch, "agent_name", ["single_turn_agent", "tool_agent"])
    elif unsupported == "default":
        manager.rollout_config.agent.default_agent_loop = "tool_agent"
    else:
        manager.rollout_config.agent.agent_loop_config_path = "custom.yaml"
    with pytest.raises(ValueError, match="single_turn_agent"):
        manager.generate_sequences(batch)
    for worker in manager.agent_loop_workers:
        worker.generate_sequences.remote.assert_not_called()


@pytest.mark.parametrize("validate,limit", [(False, 16), (True, None)])
def test_manager_allows_mixed_agents_outside_budgeted_validation(monkeypatch, validate, limit):
    manager = object.__new__(agent_loop_tq.AgentLoopManagerTQ)
    manager.rollout_config = make_worker(limit).config.actor_rollout_ref.rollout
    manager._next_worker = 0
    manager.agent_loop_workers = [Mock(), Mock()]
    monkeypatch.setattr(agent_loop_tq.ray, "get", Mock())
    batch = prompts(validate)
    tu.assign_non_tensor_stack(batch, "agent_name", ["single_turn_agent", "tool_agent"])
    manager.generate_sequences(batch)
    for worker in manager.agent_loop_workers:
        worker.generate_sequences.remote.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "loader_cls", [streaming_dataloader.StreamingDataloader, streaming_dataloader.StreamingDataloaderAsync]
)
async def test_invalid_validation_batch_does_not_register_or_pause_refill(loader_cls):
    loader = object.__new__(loader_cls)
    loader.config = make_worker(16).config
    loader._validation_active = False
    loader._pending_sample = None
    loader._ensure_coordinator = Mock()
    loader._register_prompts = Mock()
    loader.agent_loop_manager = Mock()
    loader.agent_loop_manager.generate_sequences.side_effect = AssertionError("unexpected dispatch")
    batch = prompts(True)
    tu.assign_non_tensor_stack(batch, "agent_name", ["single_turn_agent", "tool_agent"])
    with pytest.raises(ValueError, match="single_turn_agent"):
        await loader.sample(global_steps=1, batch_size=2, partition_id="val", prompts=batch)
    loader._register_prompts.assert_not_called()
    loader.agent_loop_manager.generate_sequences.assert_not_called()
    assert not loader._validation_active and loader._pending_sample is None


@pytest.mark.asyncio
async def test_validation_rejects_mixed_agents_before_dispatch():
    worker = make_worker(16)
    batch = prompts(True)
    tu.assign_non_tensor_stack(batch, "agent_name", ["single_turn_agent", "tool_agent"])
    with pytest.raises(ValueError, match="single_turn_agent"):
        await worker.generate_sequences(batch)
    assert not worker.background_tasks
