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
    monkeypatch, worker: _DummyWorker, output: AgentLoopOutput | list[AgentLoopOutput], validate: bool, **extra_kwargs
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
        **extra_kwargs,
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


@pytest.mark.asyncio
async def test_agent_loop_tq_postprocess_preserves_agent_fields_over_dataloader_collisions(monkeypatch):
    output = AgentLoopOutput(
        prompt_ids=[11],
        response_ids=[12, 13, 14],
        response_mask=[1, 0, 1],
        response_logprobs=[-1.0, -2.0, -3.0],
        reward_score=0.0,
        num_turns=4,
        metrics=AgentLoopMetrics(),
        extra_fields={"min_global_steps": 1, "max_global_steps": 2},
    )

    fields = await _postprocess(
        monkeypatch,
        _DummyWorker(topk_log_probs=0),
        output,
        validate=False,
        prompts=torch.tensor([999], dtype=torch.long),
        responses=torch.tensor([999, 999, 999], dtype=torch.long),
        response_mask=torch.ones(3, dtype=torch.long),
        loss_mask=torch.ones(3, dtype=torch.long),
        rollout_log_probs=torch.tensor([-7.0, -8.0, -9.0], dtype=torch.float32),
        rm_scores=torch.tensor([0.0, 0.0, 9.0], dtype=torch.float32),
        num_turns=99,
        extra_fields="not-a-dict",
        source_mask=torch.ones(3, dtype=torch.long),
        cached_log_probs=torch.tensor([-7.0, -8.0, -9.0], dtype=torch.float32),
        data_source="custom_source",
    )

    assert fields["prompts"][0].tolist() == [11]
    assert fields["responses"][0].tolist() == [12, 13, 14]
    assert fields["response_mask"][0].tolist() == [1, 0, 1]
    assert fields["loss_mask"][0].tolist() == [1, 0, 1]
    assert fields["rollout_log_probs"][0].tolist() == pytest.approx([-1.0, -2.0, -3.0])
    assert fields["rm_scores"][0].tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert int(fields["num_turns"][0]) == 4
    assert fields["extra_fields"][0] == {"min_global_steps": 1, "max_global_steps": 2}
    # Unrelated custom dataloader metadata must still be preserved.
    assert fields["source_mask"][0].tolist() == [1, 1, 1]
    assert fields["cached_log_probs"][0].tolist() == pytest.approx([-7.0, -8.0, -9.0])
    assert fields["data_source"][0] == "custom_source"


@pytest.mark.asyncio
async def test_agent_loop_tq_postprocess_drops_reserved_optional_loader_fields_when_unset(monkeypatch):
    output = AgentLoopOutput(
        prompt_ids=[11],
        response_ids=[12, 13, 14],
        response_mask=[1, 0, 1],
        num_turns=4,
        metrics=AgentLoopMetrics(),
        extra_fields={},
    )

    fields = await _postprocess(
        monkeypatch,
        _DummyWorker(topk_log_probs=0),
        output,
        validate=False,
        rollout_log_probs=torch.tensor([-7.0, -8.0, -9.0], dtype=torch.float32),
        rm_scores=torch.tensor([0.0, 0.0, 9.0], dtype=torch.float32),
        routed_experts=torch.zeros((4, 1, 1), dtype=torch.int16),
        teacher_ids=torch.tensor([1, 2, 3], dtype=torch.long),
        teacher_logprobs=torch.tensor([-0.5, -0.5, -0.5], dtype=torch.float32),
        rollout_topk_ids=torch.zeros((4, 2), dtype=torch.int32),
        rollout_topk_log_probs=torch.zeros((4, 2), dtype=torch.float32),
        rollout_support_complete=torch.ones(4, dtype=torch.bool),
        old_log_probs=torch.tensor([-5.0, -6.0, -7.0], dtype=torch.float32),
        ref_log_prob=torch.tensor([-5.0, -6.0, -7.0], dtype=torch.float32),
        entropy=torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32),
        values=torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32),
        advantages=torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
        returns=torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
        token_level_scores=torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32),
        token_level_rewards=torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32),
        rollout_is_weights=torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
        multi_modal_data={"image": ["raw"]},
        cached_log_probs=torch.tensor([-7.0, -8.0, -9.0], dtype=torch.float32),
        cached_scores=torch.tensor([0.0, 0.0, 9.0], dtype=torch.float32),
    )

    reserved_absent = (
        "rollout_log_probs",
        "rm_scores",
        "routed_experts",
        "teacher_ids",
        "teacher_logprobs",
        "rollout_topk_ids",
        "rollout_topk_log_probs",
        "rollout_support_complete",
        "old_log_probs",
        "ref_log_prob",
        "entropy",
        "values",
        "advantages",
        "returns",
        "token_level_scores",
        "token_level_rewards",
        "rollout_is_weights",
        "multi_modal_data",
    )
    for key in reserved_absent:
        assert key not in fields.keys(), f"loader field {key!r} should not leak into trajectory"

    assert fields["response_mask"][0].tolist() == [1, 0, 1]
    assert fields["loss_mask"][0].tolist() == [1, 0, 1]
    assert fields["cached_log_probs"][0].tolist() == pytest.approx([-7.0, -8.0, -9.0])
    assert fields["cached_scores"][0].tolist() == pytest.approx([0.0, 0.0, 9.0])


@pytest.mark.asyncio
async def test_agent_loop_tq_postprocess_preserves_masks_across_multi_output_trajectory(monkeypatch):
    outputs = [
        AgentLoopOutput(
            prompt_ids=[11],
            response_ids=[12, 13],
            response_mask=[1, 0],
            num_turns=2,
            metrics=AgentLoopMetrics(),
            extra_fields={},
        ),
        AgentLoopOutput(
            prompt_ids=[11, 12, 13],
            response_ids=[14, 15, 16],
            response_mask=[1, 0, 1],
            num_turns=4,
            metrics=AgentLoopMetrics(),
            extra_fields={},
        ),
    ]

    fields = await _postprocess(
        monkeypatch,
        _DummyWorker(topk_log_probs=0),
        outputs,
        validate=False,
        response_mask=torch.ones(3, dtype=torch.long),
        source_mask=torch.tensor([1, 1, 1], dtype=torch.long),
    )

    assert fields["response_mask"][0].tolist() == [1, 0]
    assert fields["loss_mask"][0].tolist() == [1, 0]
    assert fields["response_mask"][1].tolist() == [1, 0, 1]
    assert fields["loss_mask"][1].tolist() == [1, 0, 1]
    assert fields["source_mask"][0].tolist() == [1, 1, 1]
    assert fields["source_mask"][1].tolist() == [1, 1, 1]
