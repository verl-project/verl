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
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import NonTensorData, NonTensorStack, TensorDict

import verl.trainer.ppo.v1.agent_loop_tq as agent_loop_tq
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, AgentLoopWorker
from verl.trainer.ppo.v1.agent_loop_tq import (
    AgentLoopManagerTQ,
    AgentLoopWorkerTQ,
    _settle_session_tasks,
    apply_greedy_sampling_params,
)
from verl.utils.logger.rollout_trace import RolloutTraceConfig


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


def _make_trace_worker():
    worker_cls = AgentLoopWorkerTQ.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker.config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            rollout=SimpleNamespace(
                temperature=0.8,
                top_p=0.9,
                top_k=20,
                calculate_log_probs=False,
                topk_log_probs=0,
                n=2,
                val_kwargs=SimpleNamespace(top_p=1.0, top_k=-1, temperature=0.0, n=1),
                agent=SimpleNamespace(default_agent_loop="single_turn_agent"),
            )
        )
    )
    worker.background_tasks = set()
    worker._traced_samples_by_mode = {False: OrderedDict(), True: OrderedDict()}
    return worker


def _make_generation_batch(
    *,
    uids: list[str],
    indices: list[int],
    global_steps: int,
    validate: bool | None = None,
) -> TensorDict:
    data = {
        "uid": NonTensorStack(*[NonTensorData(uid) for uid in uids]),
        "index": torch.tensor(indices, dtype=torch.int64),
        "global_steps": NonTensorData(global_steps),
    }
    if validate is not None:
        data["validate"] = NonTensorData(validate)
    return TensorDict(data, batch_size=[len(uids)])


def _configure_trace_budget(backend: str | None, max_samples: int | None) -> None:
    RolloutTraceConfig.reset()
    cfg = RolloutTraceConfig.get_instance()
    cfg.backend = backend
    cfg.max_samples_per_step_per_worker = max_samples
    cfg._initialized = backend is not None


@pytest.mark.asyncio
async def test_generate_sequences_trace_budget_modes_and_refills():
    """Verify online trace sampling across backend=None, max_samples=None/0/K, refills, steps, and validate."""
    try:
        # 1. backend=None -> always False, no budget buckets allocated.
        _configure_trace_budget(backend=None, max_samples=2)
        worker = _make_trace_worker()
        recorded = []

        async def record_prompt(prompt, sampling_params, trajectory, trace=False):
            recorded.append((prompt["uid"], trajectory["step"], trajectory["validate"], trace))

        worker._run_prompt = record_prompt
        await worker.generate_sequences(_make_generation_batch(uids=["u0", "u1"], indices=[0, 1], global_steps=1))
        await asyncio.gather(*list(worker.background_tasks))
        assert recorded == [("u0", 1, False, False), ("u1", 1, False, False)]
        assert len(worker._traced_samples_by_mode[False]) == 0
        assert len(worker._traced_samples_by_mode[True]) == 0

        # 2. backend set, max_samples=None -> trace all samples.
        _configure_trace_budget(backend="weave", max_samples=None)
        recorded.clear()
        await worker.generate_sequences(_make_generation_batch(uids=["u0", "u1"], indices=[0, 1], global_steps=1))
        await worker.generate_sequences(_make_generation_batch(uids=["u2"], indices=[2], global_steps=1))
        await asyncio.gather(*list(worker.background_tasks))
        assert [row[3] for row in recorded] == [True, True, True]

        # 3. backend set, max_samples=0 -> trace no samples.
        _configure_trace_budget(backend="weave", max_samples=0)
        recorded.clear()
        await worker.generate_sequences(_make_generation_batch(uids=["u0", "u1"], indices=[0, 1], global_steps=1))
        await asyncio.gather(*list(worker.background_tasks))
        assert [row[3] for row in recorded] == [False, False]

        # 4. backend set, max_samples=2 -> budget shared across refills of same (step, validate),
        #    re-admits already selected uid without extra budget, refreshes on next step,
        #    and isolates train vs validate budgets on the same step.
        _configure_trace_budget(backend="weave", max_samples=2)
        worker = _make_trace_worker()
        recorded.clear()
        worker._run_prompt = record_prompt

        # Step 1 train refill #1: 1 sample -> admitted (1/2)
        await worker.generate_sequences(_make_generation_batch(uids=["s1_a"], indices=[0], global_steps=1))
        # Step 1 train refill #2: 2 new samples + 1 already-admitted uid
        await worker.generate_sequences(
            _make_generation_batch(uids=["s1_b", "s1_c", "s1_a"], indices=[1, 2, 0], global_steps=1)
        )
        # Step 1 validate: independent budget of 2
        await worker.generate_sequences(
            _make_generation_batch(uids=["v1_a", "v1_b", "v1_c"], indices=[10, 11, 12], global_steps=1, validate=True)
        )
        # Step 2 train: fresh budget of 2
        await worker.generate_sequences(
            _make_generation_batch(uids=["s2_a", "s2_b", "s2_c"], indices=[20, 21, 22], global_steps=2)
        )
        await asyncio.gather(*list(worker.background_tasks))

        assert recorded == [
            ("s1_a", 1, False, True),
            ("s1_b", 1, False, True),
            ("s1_c", 1, False, False),
            ("s1_a", 1, False, True),
            ("v1_a", 1, True, True),
            ("v1_b", 1, True, True),
            ("v1_c", 1, True, False),
            ("s2_a", 2, False, True),
            ("s2_b", 2, False, True),
            ("s2_c", 2, False, False),
        ]
    finally:
        RolloutTraceConfig.reset()


@pytest.mark.asyncio
async def test_generate_sequences_evicts_old_trace_step_buckets():
    """Old (step, validate) buckets are evicted once the bounded window is exceeded."""
    try:
        _configure_trace_budget(backend="weave", max_samples=1)
        worker = _make_trace_worker()

        async def noop_prompt(*_args, **_kwargs):
            return None

        worker._run_prompt = noop_prompt

        total_steps = worker._MAX_TRACE_STEP_BUCKETS + 4
        for step in range(total_steps):
            await worker.generate_sequences(
                _make_generation_batch(uids=[f"u_{step}"], indices=[step], global_steps=step)
            )
        await asyncio.gather(*list(worker.background_tasks))

        assert len(worker._traced_samples_by_mode[False]) == worker._MAX_TRACE_STEP_BUCKETS
        expected_keys = list(range(total_steps - worker._MAX_TRACE_STEP_BUCKETS, total_steps))
        assert list(worker._traced_samples_by_mode[False].keys()) == expected_keys
        assert len(worker._traced_samples_by_mode[True]) == 0
    finally:
        RolloutTraceConfig.reset()


@pytest.mark.asyncio
async def test_train_step_eviction_does_not_evict_active_validate_budget():
    """Ten interleaved train steps must not evict an active validate step bucket."""
    try:
        _configure_trace_budget(backend="weave", max_samples=2)
        worker = _make_trace_worker()
        recorded = []

        async def record_prompt(prompt, _sampling_params, trajectory, trace=False):
            recorded.append((prompt["uid"], trajectory["step"], trajectory["validate"], trace))

        worker._run_prompt = record_prompt

        # Fill validation step=1 budget (2/2).
        await worker.generate_sequences(
            _make_generation_batch(uids=["v1_a", "v1_b"], indices=[100, 101], global_steps=1, validate=True)
        )
        # Run 10 consecutive train steps (> _MAX_TRACE_STEP_BUCKETS=8).
        for step in range(1, 11):
            await worker.generate_sequences(
                _make_generation_batch(uids=[f"t_{step}"], indices=[step], global_steps=step)
            )
        # Refill validation step=1: budget must still be full for new prompt, True for already-admitted.
        await worker.generate_sequences(
            _make_generation_batch(uids=["v1_c", "v1_a"], indices=[102, 100], global_steps=1, validate=True)
        )
        await asyncio.gather(*list(worker.background_tasks))

        assert len(worker._traced_samples_by_mode[False]) == worker._MAX_TRACE_STEP_BUCKETS
        assert list(worker._traced_samples_by_mode[True].keys()) == [1]
        val_records = [row for row in recorded if row[2] is True]
        assert val_records == [
            ("v1_a", 1, True, True),
            ("v1_b", 1, True, True),
            ("v1_c", 1, True, False),
            ("v1_a", 1, True, True),
        ]
    finally:
        RolloutTraceConfig.reset()


@pytest.mark.asyncio
async def test_generate_sequences_normalizes_scalar_nontensor_string_and_1d_tensor_fields():
    """Verify NonTensorData(17), string index/uid (no char slicing), and 1D Tensor global_steps."""
    try:
        _configure_trace_budget(backend="weave", max_samples=2)
        worker = _make_trace_worker()
        recorded = []

        async def record_prompt(prompt, _sampling_params, trajectory, trace=False):
            recorded.append((prompt["uid"], trajectory["step"], trajectory["sample_index"], trace))

        worker._run_prompt = record_prompt

        # Case 1: index is NonTensorData(17), global_steps is 1D tensor([5, 6])
        batch_scalar_index = TensorDict(
            {
                "uid": NonTensorStack(NonTensorData("uid-alpha"), NonTensorData("uid-beta")),
                "index": NonTensorData(17),
                "global_steps": torch.tensor([5, 6], dtype=torch.int64),
            },
            batch_size=[2],
        )
        await worker.generate_sequences(batch_scalar_index)

        # Case 2: index and uid are string NonTensorData (must NOT be sliced into 's', 'a', 'u', 'i')
        batch_string_fields = TensorDict(
            {
                "uid": NonTensorData("uid-shared"),
                "index": NonTensorData("sample-abc"),
                "global_steps": torch.tensor([7, 7], dtype=torch.int64),
            },
            batch_size=[2],
        )
        await worker.generate_sequences(batch_string_fields)
        await asyncio.gather(*list(worker.background_tasks))

        assert recorded == [
            ("uid-alpha", 5, 17, True),
            ("uid-beta", 6, 17, True),
            ("uid-shared", 7, "sample-abc", True),
            ("uid-shared", 7, "sample-abc", True),
        ]
        assert set(worker._traced_samples_by_mode[False].keys()) == {5, 6, 7}
        assert worker._traced_samples_by_mode[False][5] == {"uid-alpha"}
        assert worker._traced_samples_by_mode[False][6] == {"uid-beta"}
        assert worker._traced_samples_by_mode[False][7] == {"uid-shared"}
    finally:
        RolloutTraceConfig.reset()


@pytest.mark.asyncio
async def test_generate_sequences_skips_trace_helper_when_backend_disabled():
    """When tracing backend is None, generate_sequences must skip per-sample _should_trace_sample calls."""
    try:
        _configure_trace_budget(backend=None, max_samples=2)
        worker = _make_trace_worker()
        traces = []

        def fail_if_called(**_kwargs):
            raise AssertionError("_should_trace_sample should not be called when backend is None")

        async def record_prompt(_prompt, _sampling_params, trajectory, trace=False):
            del trajectory
            traces.append(trace)

        worker._should_trace_sample = fail_if_called
        worker._run_prompt = record_prompt

        await worker.generate_sequences(_make_generation_batch(uids=["u0", "u1"], indices=[0, 1], global_steps=1))
        await asyncio.gather(*list(worker.background_tasks))
        assert traces == [False, False]
    finally:
        RolloutTraceConfig.reset()


@pytest.mark.asyncio
async def test_generate_sequences_writes_back_per_row_uid_from_nontensordata_list(monkeypatch):
    """NonTensorData(['a', 'b']) must populate per-row uid/index/global_steps for _run_prompt TQ keys."""
    try:
        _configure_trace_budget(backend="weave", max_samples=1)
        worker = _make_trace_worker()
        worker.config.actor_rollout_ref.rollout.n = 1
        tq_puts = []
        session_calls = []

        async def fake_put(**kwargs):
            tq_puts.append(kwargs)

        async def fake_run_session(**kwargs):
            session_calls.append(kwargs)

        worker._run_session = fake_run_session
        monkeypatch.setattr(agent_loop_tq.tq, "async_kv_put", fake_put)

        batch = TensorDict(
            {
                "uid": NonTensorData(["a", "b"]),
                "index": NonTensorData([10, 11]),
                "global_steps": NonTensorData([3, 4]),
            },
            batch_size=[2],
        )
        await worker.generate_sequences(batch)
        await asyncio.gather(*list(worker.background_tasks))

        prompt_keys = [put["key"] for put in tq_puts if put["tag"] == {"status": "running"}]
        assert sorted(prompt_keys) == ["a", "b"]
        by_uid = {call["uid"]: call for call in session_calls}
        assert set(by_uid.keys()) == {"a", "b"}
        assert by_uid["a"]["prompt"]["uid"] == "a"
        assert by_uid["a"]["prompt"]["index"] == 10
        assert by_uid["a"]["prompt"]["global_steps"] == 3
        assert by_uid["a"]["trajectory"]["step"] == 3
        assert by_uid["a"]["trajectory"]["sample_index"] == 10
        assert by_uid["a"]["trace"] is True
        assert by_uid["b"]["prompt"]["uid"] == "b"
        assert by_uid["b"]["prompt"]["index"] == 11
        assert by_uid["b"]["prompt"]["global_steps"] == 4
        assert by_uid["b"]["trajectory"]["step"] == 4
        assert by_uid["b"]["trajectory"]["sample_index"] == 11
        assert by_uid["b"]["trace"] is True
    finally:
        RolloutTraceConfig.reset()


@pytest.mark.asyncio
async def test_run_prompt_isolates_trajectory_rollout_n_and_propagates_trace(monkeypatch):
    """Concurrent sessions for a single prompt receive distinct trajectory dicts with rollout_n == session_id."""
    worker = _make_trace_worker()
    worker.config.actor_rollout_ref.rollout.n = 4
    captured_calls = []

    async def fake_run_agent_loop(sampling_params, *, trajectory, trace, session_id, **prompt):
        # Mutate trajectory inside one session to verify siblings do not share dict state.
        trajectory["session_marker"] = session_id
        await asyncio.sleep(0.005 * (4 - session_id))
        captured_calls.append(
            {
                "session_id": session_id,
                "trace": trace,
                "trajectory": trajectory,
                "trajectory_id": id(trajectory),
                "uid": prompt["uid"],
            }
        )

    async def fake_put(**_kwargs):
        return None

    worker._run_agent_loop = fake_run_agent_loop
    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_put", fake_put)

    original_trajectory = {"step": 7, "sample_index": 42, "rollout_n": 0, "validate": False}
    await worker._run_prompt(
        prompt={"uid": "prompt-grpo", "agent_name": "single_turn_agent"},
        sampling_params={"temperature": 0.8},
        trajectory=original_trajectory,
        trace=True,
    )

    assert len(captured_calls) == 4
    assert len({call["trajectory_id"] for call in captured_calls}) == 4
    by_session = {call["session_id"]: call for call in captured_calls}
    for sid in range(4):
        assert by_session[sid]["trace"] is True
        assert by_session[sid]["trajectory"]["rollout_n"] == sid
        assert by_session[sid]["trajectory"]["step"] == 7
        assert by_session[sid]["trajectory"]["sample_index"] == 42
        assert by_session[sid]["trajectory"]["validate"] is False
        assert by_session[sid]["trajectory"]["session_marker"] == sid

    # Original trajectory passed into _run_prompt must remain untouched.
    assert original_trajectory == {"step": 7, "sample_index": 42, "rollout_n": 0, "validate": False}
