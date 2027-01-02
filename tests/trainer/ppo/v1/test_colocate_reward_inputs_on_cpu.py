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

import asyncio
import json
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta

from verl.experimental.reward_loop import reward_loop
from verl.experimental.reward_loop.reward_loop import RewardLoopManager, RewardLoopWorker
from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager
from verl.trainer.ppo.v1 import trainer_base
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils.tensor.tensordict_utils import get_tensordict


@pytest.fixture
def colocate(monkeypatch):
    def setup(*, compute_score=None, **metadata):
        batch = KVBatchMeta(keys=["a_0_0", "b_0_0"], tags=[{}, {}], partition_id="train")
        raw_prompts = [
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "a"}]}],
            [{"role": "user", "content": "b"}],
        ]
        stored = get_tensordict(
            {
                "prompts": torch.nested.as_nested_tensor(
                    [torch.tensor([1]), torch.tensor([1, 2])], layout=torch.jagged
                ),
                "responses": torch.nested.as_nested_tensor(
                    [torch.tensor([3, 4]), torch.tensor([5])], layout=torch.jagged
                ),
                "raw_prompt": raw_prompts,
                **metadata,
            }
        )
        reads, writes = [], []

        def batch_get(*, keys, partition_id, select_fields):
            if keys != batch.keys or partition_id != batch.partition_id:
                raise ValueError("The requested keys or partition were not found")
            reads.append(select_fields)
            # TQ 0.1.12 omits projected fields that are absent from its batch metadata.
            return stored.select(*select_fields, strict=False)

        def batch_put(*, keys, partition_id, fields):
            assert keys == batch.keys and partition_id == batch.partition_id
            writes.append(fields)

        monkeypatch.setattr(trainer_base.tq, "kv_batch_get", batch_get)
        monkeypatch.setattr(trainer_base.tq, "kv_batch_put", batch_put)
        monkeypatch.setattr(reward_loop.ray, "get", lambda refs: refs)

        config = OmegaConf.create(
            {
                "reward": {
                    "custom_reward_function": {"path": "custom_reward.py" if compute_score else None},
                    "reward_model": {
                        "enable": True,
                        "enable_resource_pool": False,
                        "model_path": "rm",
                        "rollout": {"name": "vllm"},
                    },
                }
            }
        )
        tokenizer = SimpleNamespace(
            pad_token_id=0, eos_token="</s>", decode=lambda ids, **kwargs: " ".join(map(str, ids.tolist()))
        )
        worker = RewardLoopWorker.__new__(RewardLoopWorker)
        worker.config = config
        worker.input_tokenizer = tokenizer

        async def run_score_batch(data):
            if compute_score is not None:
                worker.reward_manager = NaiveRewardManager(config, tokenizer, compute_score)
            return await worker.compute_score_batch(data)

        def compute_score_batch(data):
            for values in data.non_tensor_batch.values():
                assert values.shape == (len(data),) and values.dtype == object
            return asyncio.run(run_score_batch(data))

        manager = RewardLoopManager.__new__(RewardLoopManager)
        manager.reward_model_manager = None
        manager.reward_manager_cls = NaiveRewardManager
        manager.reward_loop_workers = [SimpleNamespace(compute_score_batch=SimpleNamespace(remote=compute_score_batch))]

        trainer = PPOTrainerSync.__new__(PPOTrainerSync)
        trainer.config = config
        trainer.tokenizer = tokenizer
        trainer.reward_loop_manager = manager
        return trainer, batch, worker, reads, writes, raw_prompts

    return setup


@pytest.mark.parametrize("extra_info_mode", ["present", "absent", "none"])
def test_colocate_custom_reward_receives_per_sample_metadata(colocate, extra_info_mode):
    extra_info = [{"question": "first"}, {"question": "second"}]
    questions = ["first", "second"] if extra_info_mode == "present" else [None, None]
    observed = {}

    async def compute_score(data_source, solution_str, ground_truth, extra_info):
        i = {"source-a": 0, "source-b": 1}[data_source]
        assert solution_str == ["3 4", "5"][i]
        assert ground_truth == ["answer-a", "answer-b"][i]
        assert extra_info.get("question") == questions[i]
        assert extra_info["num_turns"] == [2, 4][i]
        assert extra_info["tool_result"] == ["tool-a", "tool-b"][i]
        assert extra_info["rollout_reward_scores"] == {"tool": i}
        extra_info["scored_by"] = data_source
        await asyncio.sleep(0)
        assert extra_info["scored_by"] == data_source
        observed[data_source] = extra_info
        return {"score": i + 1.0, "scored_by": data_source}

    trainer, batch, _, _, writes, _ = colocate(
        compute_score=compute_score,
        data_source=["source-a", "source-b"],
        reward_model=[{"ground_truth": "answer-a"}, {"ground_truth": "answer-b"}],
        num_turns=[2, 4],
        extra_fields=[{"tool_result": "tool-a"}, {"tool_result": "tool-b"}],
        reward_scores=[{"tool": 0}, {"tool": 1}],
        **({"extra_info": extra_info} if extra_info_mode == "present" else {}),
        **({"extra_info": [None, None]} if extra_info_mode == "none" else {}),
    )

    assert trainer._compute_reward_colocate(batch) is batch
    assert observed["source-a"] is not observed["source-b"]
    assert extra_info == [{"question": "first"}, {"question": "second"}]
    (written,) = writes
    assert [row.tolist() for row in written["rm_scores"].unbind()] == [[0.0, 1.0], [2.0]]
    assert list(written["scored_by"]) == ["source-a", "source-b"]


def test_colocate_disrm_only_accepts_batch_without_custom_reward_fields(colocate):
    trainer, batch, worker, reads, writes, raw_prompts = colocate()
    worker.reward_model_tokenizer = SimpleNamespace(
        bos_token=None, apply_chat_template=lambda chat, **kw: json.dumps(chat)
    )
    scores = {"3 4": 0.25, "5": 0.75}

    async def post_request(payload, endpoint):
        assert endpoint == "classify"
        chat = json.loads(payload["input"])
        response = chat[-1]["content"]
        assert chat[:-1] == raw_prompts[0 if response == "3 4" else 1]
        assert chat[-1]["role"] == "assistant"
        return {"data": [{"probs": [scores[response]]}]}

    worker._post_request = post_request
    assert trainer._compute_reward_colocate(batch) is batch
    assert reads == [["prompts", "responses", "raw_prompt"]]
    (written,) = writes
    assert [row.tolist() for row in written["rm_scores"].unbind()] == [[0.0, 0.25], [0.75]]
