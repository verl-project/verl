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
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

import verl.trainer.ppo.v1.agent_loop_tq as agent_loop_tq
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, AgentLoopWorker
from verl.trainer.ppo.v1.agent_loop_tq import (
    AgentLoopManagerTQ,
    AgentLoopWorkerTQ,
    _settle_session_tasks,
    apply_greedy_sampling_params,
)
from verl.trainer.ppo.v1.streaming_dataloader import StreamingDataloaderAsync
from verl.workers.rollout import llm_server
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient, RolloutAbortedError
from verl.workers.rollout.replica import TokenOutput


def _recording_worker(worker_id, dispatched):
    def remote(chunk):
        dispatched.append((worker_id, chunk["index"].tolist()))

    return SimpleNamespace(generate_sequences=SimpleNamespace(remote=remote))


def test_manager_rotates_workers_across_small_refills(monkeypatch):
    dispatched = []
    manager = object.__new__(AgentLoopManagerTQ)
    manager.agent_loop_workers = [_recording_worker(i, dispatched) for i in range(3)]
    manager._next_worker = 0
    monkeypatch.setattr(agent_loop_tq.ray, "get", lambda refs: refs)

    for start in range(4):
        manager.generate_sequences(TensorDict({"index": torch.tensor([start])}, batch_size=[1]))
    manager.generate_sequences(TensorDict({"index": torch.tensor([10, 11, 12])}, batch_size=[3]))

    assert dispatched == [(0, [0]), (1, [1]), (2, [2]), (0, [3]), (1, [10]), (2, [11]), (0, [12])]


def test_settle_session_tasks_waits_for_siblings_after_failure():
    async def run():
        settled = asyncio.Event()

        async def fail():
            raise RuntimeError("session failed")

        async def finish_later():
            await asyncio.sleep(0.01)
            settled.set()

        tasks = [asyncio.create_task(fail()), asyncio.create_task(finish_later())]
        errors = await _settle_session_tasks(tasks)

        assert settled.is_set()
        assert all(task.done() for task in tasks)
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)

    asyncio.run(run())


def test_failed_session_writes_terminal_marker(monkeypatch):
    async def run():
        worker_cls = AgentLoopWorkerTQ.__ray_metadata__.modified_class
        worker = object.__new__(worker_cls)

        async def fail(*_args, **_kwargs):
            raise RuntimeError("session failed")

        puts = []

        async def put(**kwargs):
            puts.append(kwargs)

        worker._run_agent_loop = fail
        monkeypatch.setattr(agent_loop_tq.tq, "async_kv_put", put)

        with pytest.raises(RuntimeError, match="session failed"):
            await worker._run_session(
                uid="prompt",
                session_id=2,
                partition_id="train",
                sampling_params={},
                trajectory={},
                trace=False,
                prompt={},
            )

        assert puts == [
            {
                "key": "prompt_2",
                "partition_id": "train",
                "tag": {"is_session": True, "status": "running", "session_id": 2},
            },
            {
                "key": "prompt_2",
                "partition_id": "train",
                "tag": {"is_session": True, "status": "failure", "session_id": 2},
            },
        ]

    asyncio.run(run())


def test_successful_session_writes_metadata_after_trajectories(monkeypatch):
    async def run():
        worker_cls = AgentLoopWorkerTQ.__ray_metadata__.modified_class
        worker = object.__new__(worker_cls)
        order = []

        async def succeed(*_args, **_kwargs):
            order.append("trajectory")

        async def put(**kwargs):
            order.append(kwargs)

        worker._run_agent_loop = succeed
        monkeypatch.setattr(agent_loop_tq.tq, "async_kv_put", put)

        await worker._run_session(
            uid="prompt",
            session_id=1,
            partition_id="train",
            sampling_params={},
            trajectory={},
            trace=False,
            prompt={},
        )

        assert order == [
            {
                "key": "prompt_1",
                "partition_id": "train",
                "tag": {"is_session": True, "status": "running", "session_id": 1},
            },
            "trajectory",
            {
                "key": "prompt_1",
                "partition_id": "train",
                "tag": {"is_session": True, "status": "finished", "session_id": 1},
            },
        ]

    asyncio.run(run())


_WorkerTQ = AgentLoopWorkerTQ.__ray_metadata__.modified_class


class _DummyWorker:
    _compute_multi_modal_inputs = AgentLoopWorker._compute_multi_modal_inputs
    _compute_position_ids = AgentLoopWorker._compute_position_ids
    _compute_score = AgentLoopWorker._compute_score
    _compute_teacher_logprobs = AgentLoopWorker._compute_teacher_logprobs
    distillation_enabled = False

    def __init__(self, topk_log_probs: int):
        self.rollout_config = OmegaConf.create({"topk_log_probs": topk_log_probs})
        self.processor = None
        self.reward_loop_worker_handles = None


def _output(extra_fields: dict) -> AgentLoopOutput:
    return AgentLoopOutput(
        prompt_ids=[101, 102, 103],
        response_ids=[11, 12],
        response_mask=[1, 1],
        num_turns=2,
        metrics=AgentLoopMetrics(),
        extra_fields=extra_fields,
    )


async def _postprocess(monkeypatch, worker: _DummyWorker, output: AgentLoopOutput, validate: bool):
    captured = {}

    async def async_kv_batch_put(*, keys, fields, tags, partition_id):
        captured["fields"] = fields

    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_batch_put", async_kv_batch_put)
    await _WorkerTQ._agent_loop_postprocess(
        worker, output, validate, uid="u0", session_id=0, global_steps=1, raw_prompt=[{"role": "user", "content": "hi"}]
    )
    return captured["fields"]


@pytest.mark.asyncio
async def test_agent_loop_tq_postprocess_stores_unpadded_rollout_topk(monkeypatch):
    output = _output(
        {"response_topk_ids": [[11, 13], [12, 14]], "response_topk_log_probs": [[-0.1, -2.0], [-0.2, -1.5]]}
    )

    fields = await _postprocess(monkeypatch, _DummyWorker(topk_log_probs=2), output, validate=False)

    ids, log_probs = fields["rollout_topk_ids"][0], fields["rollout_topk_log_probs"][0]
    assert ids.shape == (5, 2) and ids.dtype == torch.int32
    assert log_probs.shape == (5, 2) and log_probs.dtype == torch.float32
    assert ids[2].tolist() == [11, 13] and ids[3].tolist() == [12, 14]
    assert log_probs[2].tolist() == pytest.approx([-0.1, -2.0]) and log_probs[3].tolist() == pytest.approx([-0.2, -1.5])
    assert ids[0].tolist() == [0, 1] and ids[4].tolist() == [0, 1]
    assert "response_topk_ids" not in fields["extra_fields"][0]
    assert fields["rollout_support_complete"][0].tolist() == [True, True, False, False, True]


@pytest.mark.asyncio
async def test_agent_loop_tq_postprocess_stores_nested_provider_coverage(monkeypatch):
    output = _output(
        {
            "response_topk_ids": [[11, 13], [12, 14]],
            "response_topk_log_probs": [[0.0, float("-inf")], [-0.2, -1.5]],
            "response_support_complete": [True, False],
        }
    )
    short_output = AgentLoopOutput(
        prompt_ids=[101, 102],
        response_ids=[11],
        response_mask=[1],
        num_turns=2,
        metrics=AgentLoopMetrics(),
        extra_fields={
            "response_topk_ids": [[11, 13]],
            "response_topk_log_probs": [[-0.1, -2.0]],
            "response_support_complete": [False],
        },
    )
    fields = await _postprocess(monkeypatch, _DummyWorker(topk_log_probs=2), [output, short_output], validate=False)
    complete = fields["rollout_support_complete"]
    assert complete.is_nested and complete.dtype == torch.bool
    assert complete[0].tolist() == [True, True, True, False, True]
    assert complete[1].tolist() == [True, False, True]


def test_greedy_reward_baseline_does_not_request_score_centering_heads():
    params = {"top_p": 0.9, "top_k": 64, "temperature": 1.0, "topk_log_probs": 128, "logprobs": True}
    apply_greedy_sampling_params(params)
    assert params == {"top_p": 1.0, "top_k": -1, "temperature": 0, "logprobs": True}


@pytest.mark.asyncio
async def test_agent_loop_tq_postprocess_skips_rollout_topk_on_validate(monkeypatch):
    fields = await _postprocess(monkeypatch, _DummyWorker(topk_log_probs=2), _output({}), validate=True)

    assert "rollout_topk_ids" not in fields.keys()
    assert "rollout_topk_log_probs" not in fields.keys()


def test_successful_prompt_writes_terminal_status_after_all_sessions_and_applies_greedy_params(monkeypatch):
    async def run():
        worker_cls = AgentLoopWorkerTQ.__ray_metadata__.modified_class
        worker = object.__new__(worker_cls)
        worker.config = SimpleNamespace(
            actor_rollout_ref=SimpleNamespace(
                rollout=SimpleNamespace(n=8, val_kwargs=SimpleNamespace(n=1)),
            )
        )
        puts = []
        sessions = []

        async def put(**kwargs):
            puts.append(kwargs)

        async def run_session(**kwargs):
            sessions.append(kwargs)

        worker._run_session = run_session
        monkeypatch.setattr(agent_loop_tq.tq, "async_kv_put", put)

        await worker._run_prompt(
            prompt={"uid": "prompt", "__rollout_n__": 2, "__do_sample__": False},
            sampling_params={"temperature": 0.8, "top_p": 0.9, "top_k": 20},
            trajectory={"validate": False},
        )

        assert [session["session_id"] for session in sessions] == [0, 1]
        assert all(session["sampling_params"] == {"temperature": 0, "top_p": 1.0, "top_k": -1} for session in sessions)
        assert puts == [
            {"key": "prompt", "partition_id": "train", "tag": {"status": "running"}},
            {"key": "prompt", "partition_id": "train", "tag": {"status": "finished"}},
        ]

    asyncio.run(run())


def test_prompt_waits_for_all_sessions_before_writing_failure(monkeypatch):
    async def run():
        worker_cls = AgentLoopWorkerTQ.__ray_metadata__.modified_class
        worker = object.__new__(worker_cls)
        worker.config = SimpleNamespace(
            actor_rollout_ref=SimpleNamespace(
                rollout=SimpleNamespace(n=2, val_kwargs=SimpleNamespace(n=1)),
            )
        )
        events = []

        async def put(**kwargs):
            events.append(("put", kwargs))

        async def run_session(**kwargs):
            if kwargs["session_id"] == 0:
                raise RuntimeError("session failed")
            await asyncio.sleep(0.01)
            events.append(("session_finished", kwargs["session_id"]))

        worker._run_session = run_session
        monkeypatch.setattr(agent_loop_tq.tq, "async_kv_put", put)

        await worker._run_prompt(
            prompt={"uid": "prompt"},
            sampling_params={},
            trajectory={"validate": False},
        )

        assert events[-2:] == [
            ("session_finished", 1),
            ("put", {"key": "prompt", "partition_id": "train", "tag": {"status": "failure"}}),
        ]

    asyncio.run(run())


def test_prompt_outer_exception_writes_failure_status(monkeypatch):
    async def run():
        worker_cls = AgentLoopWorkerTQ.__ray_metadata__.modified_class
        worker = object.__new__(worker_cls)
        worker.config = SimpleNamespace(
            actor_rollout_ref=SimpleNamespace(
                rollout=SimpleNamespace(n=1, val_kwargs=SimpleNamespace(n=1)),
            )
        )
        puts = []

        async def put(**kwargs):
            puts.append(kwargs)

        monkeypatch.setattr(agent_loop_tq.tq, "async_kv_put", put)

        await worker._run_prompt(
            prompt={"uid": "prompt", "__rollout_n__": "not-an-int"},
            sampling_params={},
            trajectory={"validate": False},
        )

        assert puts == [
            {"key": "prompt", "partition_id": "train", "tag": {"status": "running"}},
            {"key": "prompt", "partition_id": "train", "tag": {"status": "failure"}},
        ]

    asyncio.run(run())


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["abort", "aborted"])
@pytest.mark.parametrize("validate", [True, False])
async def test_custom_aborted_agent_output_can_be_scored_and_stored(monkeypatch, stop_reason, validate):
    worker = _DummyWorker(topk_log_probs=0)
    output = _output({"stop_reason": stop_reason})
    scored = []

    async def compute_score(outputs, **kwargs):
        scored.extend(outputs)
        for item in outputs:
            item.reward_score = 1.0

    worker._compute_score = compute_score
    fields = await _postprocess(monkeypatch, worker, output, validate)
    assert scored == [output]
    assert fields["extra_fields"][0]["stop_reason"] == stop_reason
    assert fields["rm_scores"][0].sum().item() == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("token_ids", [[], [11]])
async def test_abort_discards_whole_group_after_siblings_settle(monkeypatch, token_ids):
    # Exercise the real client, prompt lifecycle and streaming-dataloader cleanup;
    # only the backend response and TransferQueue transport are replaced.
    metadata = {"train": {"u0": {"is_prompt": True, "status": "pending", "global_steps": 7}}}
    scored_sessions, cleared = [], []
    aborted, two_scored, release_last = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def put(*, key, partition_id, tag):
        metadata[partition_id].setdefault(key, {}).update(tag)

    async def put_batch(*, keys, fields, tags, partition_id):
        for key, tag in zip(keys, tags, strict=True):
            metadata[partition_id][key] = tag

    def clear(*, keys, partition_id):
        cleared.append(set(keys))
        for key in keys:
            metadata[partition_id].pop(key, None)

    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_put", put)
    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_batch_put", put_batch)
    monkeypatch.setattr(agent_loop_tq.tq, "kv_list", lambda: metadata)
    monkeypatch.setattr(agent_loop_tq.tq, "kv_clear", clear)

    async def generate(self, request_id, **kwargs):
        if request_id == "0":
            return TokenOutput(token_ids=token_ids, stop_reason="aborted")
        if request_id == "3":
            await release_last.wait()
        return TokenOutput(token_ids=[11, 12], stop_reason="completed", extra_fields={"global_steps": 7})

    monkeypatch.setattr(llm_server.LLMServerClient, "generate", generate)

    class Worker(_DummyWorker):
        _run_session = _WorkerTQ._run_session

        def __init__(self):
            super().__init__(topk_log_probs=0)
            self.config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"n": 4}}})
            self.client = FullyAsyncLLMServerClient(
                config=SimpleNamespace(async_training=SimpleNamespace(partial_rollout=False, drop_aborted=True)),
            )

        async def _compute_score(self, outputs, kwargs):
            scored_sessions.append(kwargs["session_id"])
            for output in outputs:
                output.reward_score = 1.0
            if len(scored_sessions) == 2:
                two_scored.set()

        async def _run_agent_loop(self, sampling_params, *, trajectory, trace, session_id, **prompt):
            try:
                output = await self.client.generate(
                    request_id=str(session_id), prompt_ids=[101], sampling_params=sampling_params
                )
                await _WorkerTQ._agent_loop_postprocess(
                    self, _output({"stop_reason": output.stop_reason}), False, session_id=session_id, **prompt
                )
            except RolloutAbortedError:
                aborted.set()
                raise

    task = asyncio.create_task(
        _WorkerTQ._run_prompt(Worker(), {"uid": "u0", "global_steps": 7}, {}, {"validate": False})
    )
    try:
        await asyncio.wait_for(aborted.wait(), timeout=2)
        await asyncio.wait_for(two_scored.wait(), timeout=2)
        assert metadata["train"]["u0"]["status"] == "running"
        assert "u0_0_0" not in metadata["train"]
        assert not task.done(), "The failed group must remain running while a sibling can still write"
    finally:
        release_last.set()
        await asyncio.wait_for(task, timeout=2)

    assert metadata["train"]["u0"]["status"] == "failure"
    assert set(scored_sessions) == {1, 2, 3}
    session_keys = {f"u0_{session}" for session in range(4)}
    assert set(metadata["train"]) == {"u0", "u0_1_0", "u0_2_0", "u0_3_0"} | session_keys
    assert metadata["train"]["u0_0"]["status"] == "failure"

    actor = object.__new__(StreamingDataloaderAsync)
    actor.trainer_mode = "separate_async"
    actor.global_steps = 8
    actor._init_replay_state(
        max_off_policy_threshold=8, max_off_policy_strategy="drop", sampler_kwargs={}, poll_interval=0.1
    )
    sampleable, metrics, ready = actor.poll_once(global_steps=8, partition_id="train", target_count=1)
    assert not sampleable and not ready
    assert cleared[0] == {"u0", "u0_1_0", "u0_2_0", "u0_3_0"} | session_keys
    assert metrics["training/rollout_failure/evicted_samples"] == 1
    assert not any(key.startswith("u0") for key in metadata["train"])
