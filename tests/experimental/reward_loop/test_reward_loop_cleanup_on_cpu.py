# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import numpy as np
import pytest
import torch

from verl.experimental.reward_loop import reward_loop as reward_loop_module
from verl.experimental.reward_loop.reward_loop import RewardLoopManager, RewardLoopWorker
from verl.protocol import DataProto


class _FakeRemoteMethod:
    def __init__(self, idx: int):
        self.idx = idx

    def remote(self, chunk):
        return (self.idx, chunk)


class _FakeWorkerHandle:
    def __init__(self, idx: int):
        self.compute_score_batch = _FakeRemoteMethod(idx)


class _FakeRewardManagerCls:
    @staticmethod
    def assemble_rm_scores(data: DataProto, scores: list[float]) -> torch.Tensor:
        return torch.tensor([[s] for s in scores], dtype=torch.float32)


class _FakeRewardModelManager:
    def __init__(self, fail_on_sleep: bool = False):
        self.events: list[str] = []
        self.fail_on_sleep = fail_on_sleep

    def wake_up(self):
        self.events.append("wake_up")

    def sleep(self):
        self.events.append("sleep")
        if self.fail_on_sleep:
            raise RuntimeError("sleep failed")


def _make_dummy_dataproto(n: int = 2) -> DataProto:
    return DataProto.from_single_dict(
        {
            "responses": torch.ones((n, 2), dtype=torch.long),
            "attention_mask": torch.ones((n, 4), dtype=torch.long),
            "raw_prompt": np.array(
                [[{"role": "user", "content": f"q{i}"}] for i in range(n)],
                dtype=object,
            ),
        }
    )


def _make_manager(rm_manager: _FakeRewardModelManager) -> RewardLoopManager:
    manager = RewardLoopManager.__new__(RewardLoopManager)
    manager.reward_model_manager = rm_manager
    manager.reward_loop_workers = [_FakeWorkerHandle(0), _FakeWorkerHandle(1)]
    manager.reward_manager_cls = _FakeRewardManagerCls
    return manager


def test_compute_rm_score_sleeps_reward_model_on_worker_error(monkeypatch):
    rm_manager = _FakeRewardModelManager()
    manager = _make_manager(rm_manager)

    def _failing_ray_get(_refs):
        raise RuntimeError("worker failure")

    monkeypatch.setattr(reward_loop_module.ray, "get", _failing_ray_get)

    with pytest.raises(RuntimeError, match="worker failure"):
        manager.compute_rm_score(_make_dummy_dataproto(2))

    assert rm_manager.events == ["wake_up", "sleep"]


def test_compute_rm_score_preserves_original_error_when_sleep_fails(monkeypatch):
    rm_manager = _FakeRewardModelManager(fail_on_sleep=True)
    manager = _make_manager(rm_manager)

    def _failing_ray_get(_refs):
        raise RuntimeError("worker failure")

    monkeypatch.setattr(reward_loop_module.ray, "get", _failing_ray_get)

    with pytest.raises(RuntimeError, match="worker failure"):
        manager.compute_rm_score(_make_dummy_dataproto(2))

    assert rm_manager.events == ["wake_up", "sleep"]


def test_compute_rm_score_propagates_sleep_error_on_success(monkeypatch):
    rm_manager = _FakeRewardModelManager(fail_on_sleep=True)
    manager = _make_manager(rm_manager)

    def _ok_ray_get(refs):
        return [[{"reward_score": 1.0}] for _ in refs]

    monkeypatch.setattr(reward_loop_module.ray, "get", _ok_ray_get)

    with pytest.raises(RuntimeError, match="sleep failed"):
        manager.compute_rm_score(_make_dummy_dataproto(2))

    assert rm_manager.events == ["wake_up", "sleep"]


def test_compute_score_batch_cancels_pending_tasks_on_failure():
    async def _run():
        worker = RewardLoopWorker.__new__(RewardLoopWorker)
        started = asyncio.Event()
        cancelled_count = 0
        block = asyncio.Event()

        async def _fake_compute_score(item: DataProto):
            nonlocal cancelled_count
            content = item[0].non_tensor_batch["raw_prompt"][0]["content"]
            if content == "q0":
                await started.wait()
                raise ValueError("bad item")
            started.set()
            try:
                await block.wait()
            except asyncio.CancelledError:
                cancelled_count += 1
                raise

        worker.compute_score = _fake_compute_score

        with pytest.raises(ValueError, match="bad item"):
            await worker.compute_score_batch(_make_dummy_dataproto(3))

        assert cancelled_count == 2

    asyncio.run(_run())


def test_compute_score_batch_cancels_tasks_on_external_cancellation():
    async def _run():
        worker = RewardLoopWorker.__new__(RewardLoopWorker)
        started = 0
        all_started = asyncio.Event()
        cancelled_count = 0
        block = asyncio.Event()

        async def _fake_compute_score(_item: DataProto):
            nonlocal started, cancelled_count
            started += 1
            if started == 2:
                all_started.set()
            try:
                await block.wait()
            except asyncio.CancelledError:
                cancelled_count += 1
                raise

        worker.compute_score = _fake_compute_score

        batch_task = asyncio.create_task(worker.compute_score_batch(_make_dummy_dataproto(2)))
        await all_started.wait()
        batch_task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await batch_task

        assert cancelled_count == 2

    asyncio.run(_run())


def test_preprocess_reward_inputs_handles_none_and_string_eos_token():
    class _StubInputTokenizer:
        def __init__(self, eos_token):
            self.eos_token = eos_token

        def decode(self, _ids):
            return "hello<|eos|>"

    class _StubRMTokenizer:
        bos_token = "<|bos|>"

        def apply_chat_template(self, chat, add_generation_prompt=False, tokenize=False):
            assert add_generation_prompt is False
            assert tokenize is False
            return f"{self.bos_token}{chat[-1]['content']}"

    async def _run():
        data = _make_dummy_dataproto(1)

        worker_none_eos = RewardLoopWorker.__new__(RewardLoopWorker)
        worker_none_eos.input_tokenizer = _StubInputTokenizer(eos_token=None)
        worker_none_eos.reward_model_tokenizer = _StubRMTokenizer()
        assert await worker_none_eos._preprocess_reward_inputs(data) == "hello<|eos|>"

        worker_str_eos = RewardLoopWorker.__new__(RewardLoopWorker)
        worker_str_eos.input_tokenizer = _StubInputTokenizer(eos_token="<|eos|>")
        worker_str_eos.reward_model_tokenizer = _StubRMTokenizer()
        assert await worker_str_eos._preprocess_reward_inputs(data) == "hello"

    asyncio.run(_run())
