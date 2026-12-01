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
from unittest.mock import AsyncMock, Mock, call

import pytest
import torch
from omegaconf import OmegaConf

import verl.trainer.ppo.v1.agent_loop_tq as agent_loop_tq_module
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, AgentLoopWorker
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ, _settle_session_tasks, apply_greedy_sampling_params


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

    monkeypatch.setattr(agent_loop_tq_module.tq, "async_kv_batch_put", async_kv_batch_put)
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


class _PromptWorker(_DummyWorker):
    _run_prompt = _WorkerTQ._run_prompt
    _agent_loop_postprocess = _WorkerTQ._agent_loop_postprocess

    def __init__(self, run_session):
        super().__init__(topk_log_probs=0)
        self.config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"n": 4, "val_kwargs": {"n": 4}}}})
        self.run_session = run_session

    async def _run_agent_loop(self, sampling_params, *, trajectory, trace, uid, session_id, global_steps):
        output = await self.run_session(uid, session_id)
        await self._agent_loop_postprocess(
            output, trajectory["validate"], uid=uid, session_id=session_id, global_steps=global_steps
        )

    async def run_prompt(self, uid, *, validate=False):
        await self._run_prompt({"uid": uid, "global_steps": 1}, sampling_params={}, trajectory={"validate": validate})


@pytest.fixture
def tq_calls(monkeypatch):
    calls = Mock()
    calls.attach_mock(AsyncMock(), "put")
    calls.attach_mock(AsyncMock(), "batch_put")
    monkeypatch.setattr(agent_loop_tq_module.tq, "async_kv_put", calls.put)
    monkeypatch.setattr(agent_loop_tq_module.tq, "async_kv_batch_put", calls.batch_put)
    return calls


@pytest.mark.asyncio
async def test_run_prompt_batches_ragged_multi_output_sessions_before_finishing(tq_calls):
    session_responses = [[[10]], [[20, 21], [22]], [[30, 31, 32]], [[40, 41, 42, 43]]]
    completion_order = []

    async def run_session(uid, session_id):
        if session_id == 0:
            await asyncio.sleep(0)
        completion_order.append(session_id)
        return [
            AgentLoopOutput(
                prompt_ids=[101, 102, 103],
                response_ids=response,
                response_mask=[1] * len(response),
                metrics=AgentLoopMetrics(),
            )
            for response in session_responses[session_id]
        ]

    await _PromptWorker(run_session).run_prompt("u0")

    assert completion_order == [1, 2, 3, 0]
    assert [entry[0] for entry in tq_calls.mock_calls] == ["put", "batch_put", "put"]
    assert tq_calls.put.await_args_list == [
        call(key="u0", partition_id="train", tag={"status": "running"}),
        call(key="u0", partition_id="train", tag={"status": "finished"}),
    ]
    tq_calls.batch_put.assert_awaited_once()
    batch = tq_calls.batch_put.await_args.kwargs
    assert batch["keys"] == ["u0_0_0", "u0_1_0", "u0_1_1", "u0_2_0", "u0_3_0"]
    assert batch["partition_id"] == "train"
    responses = [response for session in session_responses for response in session]
    fields = batch["fields"]
    assert fields.batch_size == (5,)
    assert fields["responses"].is_nested
    assert fields["input_ids"].is_nested
    assert [row.tolist() for row in fields["responses"].unbind()] == responses
    assert [row.tolist() for row in fields["input_ids"].unbind()] == [[101, 102, 103] + row for row in responses]
    assert batch["tags"] == [
        {
            "status": "success",
            "prompt_len": 3,
            "response_len": len(response),
            "seq_len": 3 + len(response),
            "global_steps": 1,
            "min_global_steps": None,
            "max_global_steps": None,
        }
        for response in responses
    ]


@pytest.mark.asyncio
async def test_run_prompt_discards_rows_when_a_sibling_fails(tq_calls):
    completed = []

    async def run_session(uid, session_id):
        if session_id == 3:
            await asyncio.sleep(0)
            raise RuntimeError("session failed")
        completed.append(session_id)
        return _output({})

    worker = _PromptWorker(run_session)
    await worker.run_prompt("u0")

    assert completed == [0, 1, 2]
    tq_calls.batch_put.assert_not_called()
    assert tq_calls.put.await_args_list == [
        call(key="u0", partition_id="train", tag={"status": "running"}),
        call(key="u0", partition_id="train", tag={"status": "failure"}),
    ]

    # A standalone postprocess in the same task still writes immediately.
    await worker._agent_loop_postprocess(_output({}), False, uid="standalone", session_id=0, global_steps=1)
    tq_calls.batch_put.assert_awaited_once()
    assert tq_calls.batch_put.await_args.kwargs["keys"] == ["standalone_0_0"]


@pytest.mark.asyncio
async def test_concurrent_run_prompts_batch_their_own_sessions(tq_calls):
    start_tokens = {"u0": 100, "u1": 200}
    started = {uid: asyncio.Event() for uid in start_tokens}

    async def run_session(uid, session_id):
        if session_id == 0:
            started[uid].set()
            await asyncio.gather(*(event.wait() for event in started.values()))
        output = _output({})
        token = start_tokens[uid] + session_id
        output.response_ids = [token, token + 1]
        return output

    worker = _PromptWorker(run_session)
    await asyncio.wait_for(asyncio.gather(*(worker.run_prompt(uid) for uid in started)), timeout=5)

    assert tq_calls.batch_put.await_count == 2
    assert tq_calls.put.await_count == 4
    batches = {entry.kwargs["keys"][0]: entry.kwargs for entry in tq_calls.batch_put.await_args_list}
    assert set(batches) == {"u0_0_0", "u1_0_0"}
    for uid, start_token in start_tokens.items():
        batch = batches[f"{uid}_0_0"]
        assert batch["partition_id"] == "train"
        assert batch["keys"] == [f"{uid}_{session_id}_0" for session_id in range(4)]
        expected_responses = [[token, token + 1] for token in range(start_token, start_token + 4)]
        assert batch["fields"]["responses"].tolist() == expected_responses
        assert [entry for entry in tq_calls.put.await_args_list if entry.kwargs["key"] == uid] == [
            call(key=uid, partition_id="train", tag={"status": "running"}),
            call(key=uid, partition_id="train", tag={"status": "finished"}),
        ]


@pytest.mark.asyncio
async def test_run_prompt_splits_batches_by_field_keys(tq_calls):
    async def run_session(uid, session_id):
        output = _output({})
        if session_id in (0, 2):
            output.response_logprobs = [-0.25, -0.5]
        if session_id == 0:
            return [output, _output({})]
        return output

    await _PromptWorker(run_session).run_prompt("u0", validate=True)

    assert [entry[0] for entry in tq_calls.mock_calls] == ["put", "batch_put", "batch_put", "put"]
    assert tq_calls.put.await_args_list == [
        call(key="u0", partition_id="val", tag={"status": "running"}),
        call(key="u0", partition_id="val", tag={"status": "finished"}),
    ]
    with_logprobs, without_logprobs = (entry.kwargs for entry in tq_calls.batch_put.await_args_list)
    assert with_logprobs["keys"] == ["u0_0_0", "u0_2_0"]
    assert without_logprobs["keys"] == ["u0_0_1", "u0_1_0", "u0_3_0"]
    assert with_logprobs["partition_id"] == without_logprobs["partition_id"] == "val"
    assert with_logprobs["fields"]["rollout_log_probs"].tolist() == [[-0.25, -0.5], [-0.25, -0.5]]
    assert "rollout_log_probs" not in without_logprobs["fields"].keys()
