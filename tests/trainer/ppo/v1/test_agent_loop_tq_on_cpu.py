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
from unittest.mock import AsyncMock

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


async def _postprocess(
    monkeypatch, worker: _DummyWorker, output: AgentLoopOutput | list[AgentLoopOutput], validate: bool, **prompt_fields
):
    captured = {}

    async def async_kv_batch_put(*, keys, fields, tags, partition_id):
        captured["fields"] = fields
        captured["tags"] = tags

    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_batch_put", async_kv_batch_put)
    await _WorkerTQ._agent_loop_postprocess(
        worker,
        output,
        validate,
        uid="u0",
        session_id=0,
        global_steps=1,
        raw_prompt=[{"role": "user", "content": "hi"}],
        **prompt_fields,
    )
    return captured["fields"], captured["tags"]


async def _assert_rejected_before_write(monkeypatch, outputs, match, **prompt_fields):
    put = AsyncMock()
    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_batch_put", put)
    with pytest.raises(ValueError, match=match):
        await _WorkerTQ._agent_loop_postprocess(
            _DummyWorker(topk_log_probs=0),
            outputs,
            validate=False,
            uid="u0",
            session_id=0,
            global_steps=10,
            **prompt_fields,
        )
    put.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("validate", [False, True], ids=["train", "val"])
async def test_agent_loop_tq_preserves_tool_feedback_mask(monkeypatch, validate):
    output = AgentLoopOutput(
        prompt_ids=[11],
        response_ids=[12, 13, 14],
        response_mask=[1, 0, 1],  # Token 13 is a tool observation.
        num_turns=4,
        metrics=AgentLoopMetrics(),
    )

    fields, _ = await _postprocess(
        monkeypatch, _DummyWorker(topk_log_probs=0), output, validate, response_mask=torch.ones(3, dtype=torch.long)
    )

    assert fields["response_mask"][0].tolist() == [1, 0, 1]
    assert fields["loss_mask"][0].tolist() == [1, 0, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field, tokens",
    [
        pytest.param("prompts", [41, 42], id="different-prompt-length"),
        pytest.param("responses", [25, 26], id="same-response-length"),
    ],
)
async def test_agent_loop_tq_preserves_agent_tokens_and_lengths(monkeypatch, field, tokens):
    output = _output({})

    fields, tags = await _postprocess(
        monkeypatch, _DummyWorker(topk_log_probs=0), output, validate=False, **{field: torch.tensor(tokens)}
    )

    assert fields["prompts"][0].tolist() == output.prompt_ids
    assert fields["responses"][0].tolist() == output.response_ids
    assert fields["input_ids"][0].tolist() == output.prompt_ids + output.response_ids
    assert tags[0]["prompt_len"] == len(output.prompt_ids)
    assert tags[0]["response_len"] == len(output.response_ids)
    assert tags[0]["seq_len"] == fields["input_ids"][0].numel()


@pytest.mark.asyncio
async def test_agent_loop_tq_preserves_custom_prompt_fields(monkeypatch):
    cached_prompts = torch.tensor([41, 42])
    source_mask = torch.tensor([0, 1])
    fields, _ = await _postprocess(
        monkeypatch,
        _DummyWorker(topk_log_probs=0),
        _output({}),
        validate=False,
        cached_prompts=cached_prompts,
        source_mask=source_mask,
        extra_info={"task_id": 7},
    )

    torch.testing.assert_close(fields["cached_prompts"][0], cached_prompts)
    torch.testing.assert_close(fields["source_mask"][0], source_mask)
    assert fields["extra_info"][0] == {"task_id": 7}


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_key", ["rollout_log_probs", "cached_log_probs"])
@pytest.mark.parametrize("log_probs", [[-1.0, -2.0], None], ids=["generated", "absent"])
async def test_agent_loop_tq_uses_only_agent_rollout_log_probs(monkeypatch, prompt_key, log_probs):
    output = _output({})
    output.response_logprobs = log_probs
    cached = torch.tensor([-7.0, -8.0])

    fields, _ = await _postprocess(
        monkeypatch, _DummyWorker(topk_log_probs=0), output, validate=False, **{prompt_key: cached}
    )

    if log_probs is None:
        assert "rollout_log_probs" not in fields.keys()
    else:
        torch.testing.assert_close(fields["rollout_log_probs"][0], torch.tensor(log_probs))
    if prompt_key == "cached_log_probs":
        torch.testing.assert_close(fields[prompt_key][0], cached)


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [0, 1], ids=["missing-first", "missing-last"])
@pytest.mark.parametrize("cached", [False, True], ids=["no-cache", "loader-collision"])
async def test_agent_loop_tq_rejects_mixed_rollout_log_probs(monkeypatch, missing, cached):
    outputs = [_output({}), _output({})]
    outputs[1 - missing].response_logprobs = [-1.0, -2.0]
    prompt = {"rollout_log_probs": torch.tensor([-7.0, -8.0])} if cached else {}

    await _assert_rejected_before_write(monkeypatch, outputs, "rollout_log_probs", **prompt)


@pytest.mark.asyncio
@pytest.mark.parametrize("generated", [False, True], ids=["all-absent", "all-present"])
async def test_agent_loop_tq_preserves_uniform_rollout_log_probs(monkeypatch, generated):
    outputs = [_output({}), _output({})]
    if generated:
        outputs[0].response_logprobs = [-1.0, -2.0]
        outputs[1].response_logprobs = [-3.0, -4.0]

    fields, _ = await _postprocess(
        monkeypatch, _DummyWorker(0), outputs, validate=False, rollout_log_probs=torch.tensor([-7.0, -8.0])
    )

    if generated:
        torch.testing.assert_close(fields["rollout_log_probs"], torch.tensor([[-1.0, -2.0], [-3.0, -4.0]]))
    else:
        assert "rollout_log_probs" not in fields.keys()


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_key", ["rm_scores", "cached_scores"])
@pytest.mark.parametrize("score", [1.0, 0.0, None], ids=["positive", "zero", "absent"])
async def test_agent_loop_tq_uses_only_trajectory_rewards(monkeypatch, prompt_key, score):
    output = _output({})
    output.reward_score = score
    cached = torch.tensor([0.0, 9.0])

    fields, _ = await _postprocess(
        monkeypatch, _DummyWorker(topk_log_probs=0), output, validate=False, **{prompt_key: cached}
    )

    if score is None:
        assert "rm_scores" not in fields.keys()
    else:
        torch.testing.assert_close(fields["rm_scores"][0], torch.tensor([0.0, score]))
    if prompt_key == "cached_scores":
        torch.testing.assert_close(fields[prompt_key][0], cached)


@pytest.mark.asyncio
async def test_agent_loop_tq_preserves_generated_turn_count(monkeypatch):
    fields, _ = await _postprocess(
        monkeypatch, _DummyWorker(topk_log_probs=0), _output({}), validate=False, num_turns=99
    )

    assert fields["num_turns"][0] == 2


@pytest.mark.asyncio
async def test_agent_loop_tq_keeps_prompt_metadata_when_agent_extras_are_empty(monkeypatch):
    fields, _ = await _postprocess(
        monkeypatch, _DummyWorker(topk_log_probs=0), _output({}), validate=False, extra_fields={"task_id": 7}
    )

    assert fields["extra_fields"][0] == {"task_id": 7}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "agent_extra, expected",
    [
        pytest.param({}, (2, 5), id="prompt-only"),
        pytest.param({"min_global_steps": None, "max_global_steps": None}, (2, 5), id="unknown-agent"),
        pytest.param({"min_global_steps": 0, "max_global_steps": 0}, (0, 0), id="agent-step-zero"),
        pytest.param({"min_global_steps": 6, "max_global_steps": 8}, (6, 8), id="agent-pair"),
    ],
)
async def test_agent_loop_tq_uses_one_source_for_version_tags(monkeypatch, agent_extra, expected):
    fields, tags = await _postprocess(
        monkeypatch,
        _DummyWorker(topk_log_probs=0),
        _output(agent_extra),
        validate=False,
        extra_fields={"min_global_steps": 2, "max_global_steps": 5, "task_id": 7},
    )

    assert fields["extra_fields"][0] == {"min_global_steps": expected[0], "max_global_steps": expected[1], "task_id": 7}
    assert (tags[0]["min_global_steps"], tags[0]["max_global_steps"]) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "agent_extra",
    [
        pytest.param({"min_global_steps": 8}, id="start-after-loader-end"),
        pytest.param({"max_global_steps": 1}, id="end-before-loader-start"),
        pytest.param({"min_global_steps": 0}, id="ordered-but-mixed"),
        pytest.param({"min_global_steps": None, "max_global_steps": 8}, id="null-start"),
        pytest.param({"min_global_steps": 8, "max_global_steps": 5}, id="reversed-agent"),
        pytest.param({"min_global_steps": 1.5, "max_global_steps": 2}, id="non-integer"),
        pytest.param({"min_global_steps": False, "max_global_steps": 1}, id="boolean-start"),
    ],
)
async def test_agent_loop_tq_rejects_invalid_agent_versions(monkeypatch, agent_extra):
    await _assert_rejected_before_write(
        monkeypatch,
        [_output({"min_global_steps": 1, "max_global_steps": 2}), _output(agent_extra)],
        "min_global_steps.*max_global_steps",
        extra_fields={"min_global_steps": 2, "max_global_steps": 5},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_extra", [{"max_global_steps": 5}, {"min_global_steps": 5, "max_global_steps": 2}])
async def test_agent_loop_tq_rejects_invalid_prompt_version_fallback(monkeypatch, prompt_extra):
    await _assert_rejected_before_write(
        monkeypatch, _output({}), "min_global_steps.*max_global_steps", extra_fields=prompt_extra
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("overlap", [False, True], ids=["disjoint", "overlap"])
async def test_agent_loop_tq_merges_extra_fields_per_output(monkeypatch, overlap):
    prompt_extra = {"task_id": 7}
    if overlap:
        prompt_extra["min_global_steps"] = 99
    original_prompt_extra = prompt_extra.copy()
    agent_extras = [
        {"min_global_steps": 2, "max_global_steps": 3, "tool_rewards": [1.0]},
        {"min_global_steps": 4, "max_global_steps": 5},
    ]
    outputs = [_output(extra.copy()) for extra in agent_extras]

    fields, tags = await _postprocess(
        monkeypatch, _DummyWorker(topk_log_probs=0), outputs, validate=False, extra_fields=prompt_extra
    )

    assert prompt_extra == original_prompt_extra
    for i, extra in enumerate(agent_extras):
        assert outputs[i].extra_fields == extra
        assert fields["extra_fields"][i] == {"task_id": 7, **extra}
        assert tags[i]["min_global_steps"] == extra["min_global_steps"]
        assert tags[i]["max_global_steps"] == extra["max_global_steps"]


@pytest.mark.asyncio
async def test_agent_loop_tq_postprocess_stores_unpadded_rollout_topk(monkeypatch):
    output = _output(
        {"response_topk_ids": [[11, 13], [12, 14]], "response_topk_log_probs": [[-0.1, -2.0], [-0.2, -1.5]]}
    )

    fields, _ = await _postprocess(monkeypatch, _DummyWorker(topk_log_probs=2), output, validate=False)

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
    fields, _ = await _postprocess(monkeypatch, _DummyWorker(topk_log_probs=2), [output, short_output], validate=False)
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
    fields, _ = await _postprocess(monkeypatch, _DummyWorker(topk_log_probs=2), _output({}), validate=True)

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
async def test_deterministic_sessions_are_stable_across_uids_and_distinct_across_samples(monkeypatch):
    worker = object.__new__(_WorkerTQ)
    config = SimpleNamespace(name="vllm", full_determinism=True, seed=42, n=5, val_kwargs=SimpleNamespace(n=1))
    worker.config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=config))
    requests = []

    async def put(**kwargs):
        pass

    async def record(*, prompt, sampling_params, **kwargs):
        assert prompt["priority"] == 7
        requests.append((prompt["__request_id__"], sampling_params["seed"]))

    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_put", put)
    worker._run_session = record
    params = {"temperature": 1.0}

    async def dispatch(uid, index, step=1, validate=False):
        requests.clear()
        await worker._run_prompt(
            prompt={"uid": uid, "priority": 7, "__dispatch_index__": index},
            sampling_params=params,
            trajectory={"step": step, "validate": validate},
        )
        return list(requests)

    first = await dispatch("uid1", 0)
    assert len(first) == 5 and first == await dispatch("uid2", 0)
    others = await dispatch("uid3", 1) + await dispatch("uid4", 0, step=2) + await dispatch("uid5", 0, validate=True)
    ids, seeds = zip(*(first + others), strict=True)
    assert len(set(ids)) == len(set(seeds)) == 16
    assert params == {"temperature": 1.0}
