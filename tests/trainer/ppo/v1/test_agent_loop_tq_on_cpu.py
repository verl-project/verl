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
import json
from importlib.util import find_spec
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_module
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
from verl.trainer.ppo.v1.tq_aux_output import configure_aux_object_store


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
        self.rollout_uses_object_store = False
        self.teacher_uses_object_store = False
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


@pytest.fixture
def aux_config(monkeypatch):
    # The pinned CPU dependency predates AuxRef. Keep testing veRL's span boundaries there.
    if find_spec("transfer_queue.aux_output") is None:

        def from_spans(spans, seq_len):
            return SimpleNamespace(seq_len=seq_len, to_spans=lambda: spans)

        monkeypatch.setattr(agent_loop_tq.tq, "AUX_SLOT", "__aux__", raising=False)
        monkeypatch.setattr(agent_loop_tq.tq, "AUX_TEACHER_SLOT", "__aux_teacher__", raising=False)
        monkeypatch.setattr(agent_loop_tq.tq, "AuxRef", SimpleNamespace(from_spans=from_spans), raising=False)
        monkeypatch.setattr(agent_loop_tq.tq, "get_aux_store", object(), raising=False)

    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        return compose(
            config_name="ppo_trainer",
            overrides=[
                "actor_rollout_ref.rollout.name=vllm",
                "actor_rollout_ref.rollout.enable_rollout_routing_replay=true",
                "distillation.nnodes=1",
                "distillation.n_gpus_per_node=4",
                "distillation.distillation_loss.loss_mode=forward_kl_topk",
                "distillation.teacher_models.teacher_model.model_path=m",
                "aux_output.teacher.use_object_store=true",
                "+aux_output.object_store_extra_config.hard_pin=${transfer_queue.backend.MooncakeStore.hard_pin}",
            ],
        )


@pytest.mark.parametrize("role", ["rollout", "teacher"])
def test_aux_output_single_writer(aux_config, role):
    # Both roles opt in, but only one has an output to store.
    rollout = aux_config.actor_rollout_ref.rollout
    teacher = aux_config.distillation.teacher_models.teacher_model.inference
    rollout.enable_rollout_routing_replay = role == "rollout"
    if role == "rollout":
        rollout.external_kv_cache_invalidation = "salt"
    aux_config.distillation.enabled = True
    aux_config.distillation.distillation_loss.loss_mode = "forward_kl_topk" if role == "teacher" else "k3"
    aux_config.aux_output.rollout.use_object_store = True

    state = configure_aux_object_store(aux_config)

    assert state is not None
    assert state.rollout_uses_object_store == (role == "rollout")
    assert state.teacher_uses_object_store == (role == "teacher")
    active, inactive = (rollout, teacher) if role == "rollout" else (teacher, rollout)
    store = aux_config.transfer_queue.aux_object_store
    assert store.enable
    assert "aux_output_config" not in inactive.engine_kwargs.get("vllm", {})
    writer = json.loads(active.engine_kwargs.vllm.aux_output_config)
    assert writer["object_store"] == store.object_store == "mooncake"
    assert writer["object_store_extra_config"] == store.object_store_extra_config == {"hard_pin": True}
    assert ("return_topk_logprobs" in writer) == (role == "teacher")


def test_aux_output_config_for_active_teachers(aux_config, monkeypatch):
    aux_output = aux_config.aux_output
    assert "aux_object_store" not in aux_config.transfer_queue
    assert configure_aux_object_store(aux_config) is None
    assert not aux_config.transfer_queue.aux_object_store.enable
    assert aux_output.teacher.use_object_store

    aux_config.distillation.enabled = True
    with monkeypatch.context() as patch:
        patch.delattr(agent_loop_tq.tq, "get_aux_store")
        with pytest.raises(ImportError, match="get_aux_store"):
            configure_aux_object_store(aux_config)

    teachers = aux_config.distillation.teacher_models
    for name, key in (("math", "math/model"), ("code", "math_model")):
        teacher = {"key": key, "model_path": "m", "num_replicas": 1, "inference": {"name": "vllm"}}
        OmegaConf.update(teachers, name, teacher, force_add=True)
    with pytest.raises(ValueError, match="Duplicate AuxOutput"):
        configure_aux_object_store(aux_config)

    teachers.code.key = "code_model"
    teachers.teacher_model.inference.name = "sglang"  # Inactive template.
    aux_output.rollout.use_object_store = True
    rollout = aux_config.actor_rollout_ref.rollout
    rollout.name = "sglang"
    with pytest.raises(ValueError, match="rollout.name='vllm'"):
        configure_aux_object_store(aux_config)
    rollout.name = "vllm"
    with pytest.raises(ValueError, match="salt"):
        configure_aux_object_store(aux_config)
    rollout.external_kv_cache_invalidation = "salt"

    OmegaConf.update(rollout, "engine_kwargs.vllm.aux-output-config", {"compact_layers": True}, force_add=True)
    with pytest.raises(ValueError, match="aux_output_config"):
        configure_aux_object_store(aux_config)
    rollout.engine_kwargs.vllm["aux-output-config"] = None

    aux_output.object_store = "pkg.CustomStore"
    aux_output.object_store_extra_config = {"bucket": "aux-test"}
    aux_state = configure_aux_object_store(aux_config)
    assert aux_state is not None
    namespace = aux_state.namespace
    assert rollout.prefix_cache_namespace == namespace
    assert rollout.aux_output_role == "rollout"
    assert teachers.math.inference.aux_output_role == teachers.code.inference.aux_output_role == "teacher"
    assert "aux_output_config" not in teachers.teacher_model.inference.engine_kwargs.get("vllm", {})
    student_prefix, math_prefix, code_prefix = aux_state.object_key_prefixes
    assert student_prefix == f"verl-{namespace}"
    assert math_prefix == f"verl-opd-math_model-{namespace}"
    assert code_prefix == f"verl-opd-code_model-{namespace}"
    shared = {"object_store": "pkg.CustomStore", "object_store_extra_config": {"bucket": "aux-test"}}
    assert aux_config.transfer_queue.aux_object_store == {
        **shared,
        "enable": True,
        "restore_key_prefix": aux_state.restore_key_prefix,
    }
    assert json.loads(rollout.engine_kwargs.vllm.aux_output_config) == {**shared, "object_key_prefix": student_prefix}
    for teacher, prefix in ((teachers.math, math_prefix), (teachers.code, code_prefix)):
        assert json.loads(teacher.inference.engine_kwargs.vllm.aux_output_config) == {
            **shared,
            "object_key_prefix": prefix,
            "return_topk_logprobs": aux_config.distillation.distillation_loss.topk,
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("rollout_store,teacher_store", [(True, True), (True, False), (False, True)])
async def test_agent_loop_tq_packs_aux_refs(monkeypatch, aux_config, rollout_store, teacher_store):
    from verl.experimental.teacher_loop.teacher_manager import AsyncTeacherLLMServerManager

    aux_config.distillation.enabled = True
    aux_config.distillation.distillation_loss.topk = 2
    aux_config.aux_output.rollout.use_object_store = rollout_store
    aux_config.aux_output.teacher.use_object_store = teacher_store
    aux_config.actor_rollout_ref.rollout.external_kv_cache_invalidation = "salt"
    aux_state = configure_aux_object_store(aux_config)
    assert aux_state is not None

    extra_image_tokens = 0

    async def generate(*, prompt_ids, sampling_params, **kwargs):
        if not teacher_store:
            assert sampling_params["prompt_logprobs"] == 2
            assert "cache_salt" not in sampling_params
            return SimpleNamespace(
                extra_fields={
                    "prompt_ids": [[1, 2]] * len(prompt_ids),
                    "prompt_logprobs": [[-0.1, -2.0]] * len(prompt_ids),
                }
            )
        assert sampling_params["prompt_logprobs"] is None
        assert sampling_params["cache_salt"] == f"{aux_state.namespace}:0"
        end = len(prompt_ids) + extra_image_tokens
        return SimpleNamespace(aux_objects=[("teacher/aa", 0, 3), ("teacher/tail-1", 3, end)])

    worker = _DummyWorker(topk_log_probs=0)
    worker.config = aux_config
    worker.rollout_uses_object_store = aux_state.rollout_uses_object_store
    worker.teacher_uses_object_store = aux_state.teacher_uses_object_store
    worker.distillation_enabled = True
    worker.teacher_key = aux_config.distillation.teacher_key
    worker.teacher_server_manager = AsyncTeacherLLMServerManager(
        config=aux_config, teacher_client={"default": SimpleNamespace(generate=generate)}
    )
    output = _output({"teacher_aux_objects": "custom field"})
    if rollout_store:
        output.aux_objects = [("student/aa", 0, 3), ("student/tail-1", 3, 8)]
    else:
        output.routed_experts = [[[1, 2]]] * 4
    fields = await _postprocess(monkeypatch, worker, output, validate=False)
    assert "aux_objects" not in fields.keys() and "teacher_aux_objects" not in fields.keys()
    assert fields["extra_fields"][0]["teacher_aux_objects"] == "custom field"
    if rollout_store:
        assert fields["__aux__"][0].to_spans() == [("student/aa", 0, 3), ("student/tail-1", 3, 5)]
        with pytest.raises(AssertionError, match="__aux__"):
            await _postprocess(monkeypatch, worker, _output({}), validate=False)
    else:
        assert "__aux__" not in fields.keys()
        assert fields["routed_experts"][0][0].tolist() == [[1, 2]]

    if teacher_store:
        assert "teacher_ids" not in fields.keys() and "teacher_logprobs" not in fields.keys()
        teacher_ref = fields["__aux_teacher__"][0]
        assert teacher_ref.seq_len == 5
        assert teacher_ref.to_spans() == [("teacher/aa", 2, 3), ("teacher/tail-1", 3, 4)]
        extra_image_tokens = 2
        with pytest.raises(AssertionError, match="AuxOutput covers"):
            await _postprocess(monkeypatch, worker, output, validate=False)
    else:
        assert "__aux_teacher__" not in fields.keys()
        assert fields["teacher_ids"][0].shape == fields["teacher_logprobs"][0].shape == (5, 2)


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
    worker = _DummyWorker(topk_log_probs=2)
    worker.rollout_uses_object_store = True
    worker.teacher_uses_object_store = True
    worker.distillation_enabled = True
    fields = await _postprocess(monkeypatch, worker, _output({}), validate=True)

    assert "rollout_topk_ids" not in fields.keys()
    assert "rollout_topk_log_probs" not in fields.keys()
    assert "__aux__" not in fields.keys() and "__aux_teacher__" not in fields.keys()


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
