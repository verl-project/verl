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

import json
import sys
import types
import uuid
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.parse import quote

import pytest
import torch
import transfer_queue as tq
from hydra import compose, initialize_config_module

from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput
from verl.experimental.teacher_loop.teacher_manager import AsyncTeacherLLMServerManager
from verl.trainer.ppo.padding_utils import SYNTHETIC_PADDING_SEQ_LEN, append_padding_samples
from verl.trainer.ppo.v1 import tq_schema
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ
from verl.trainer.ppo.v1.streaming_dataloader import StreamingDataloaderAsync
from verl.trainer.ppo.v1.tq_aux_output import (
    ROLLOUT_AUX_SLOT,
    TEACHER_AUX_SLOT,
    AuxTrainerState,
    configure_aux_object_store,
)
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.utils.aux_output import stitch_aux_spans
from verl.utils.misc.transferqueue_utils import _meta_to_realdata


@pytest.fixture
def aux_config(monkeypatch):
    # Keep verl's config and span-boundary tests runnable when the pinned CPU wheel predates AuxRef.
    if find_spec("transfer_queue.aux_output") is None:

        def from_spans(spans, seq_len):
            return SimpleNamespace(seq_len=seq_len, to_spans=lambda: spans)

        monkeypatch.setattr(tq, "AuxRef", SimpleNamespace(from_spans=from_spans), raising=False)
        monkeypatch.setattr(tq, "get_aux_store", object(), raising=False)
        monkeypatch.setattr(tq, "resolve_aux_fields", lambda data, *, fields=None: data, raising=False)

    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        return compose(
            config_name="ppo_trainer",
            overrides=[
                "actor_rollout_ref.rollout.name=vllm",
                "actor_rollout_ref.rollout.enable_rollout_routing_replay=true",
                "distillation.nnodes=1",
                "distillation.n_gpus_per_node=4",
                "distillation.distillation_loss.loss_mode=forward_kl_topk",
                "distillation.teacher_models.teacher_model.model_path=teacher-model",
                "aux_output.teacher.use_object_store=true",
                "+aux_output.object_store_extra_config.hard_pin=${transfer_queue.backend.MooncakeStore.hard_pin}",
            ],
        )


@pytest.mark.parametrize("role", ["rollout", "teacher"])
def test_configure_aux_object_store(aux_config, role, monkeypatch):
    rollout = aux_config.actor_rollout_ref.rollout
    teacher = aux_config.distillation.teacher_models.teacher_model.inference
    if role == "rollout":
        aux_config.aux_output.rollout.use_object_store = True
        with pytest.raises(ValueError, match="salt"):
            configure_aux_object_store(aux_config)
        rollout.external_kv_cache_invalidation = "salt"
        rollout.moe_load_balance_metrics_interval = 1
        with monkeypatch.context() as patch:
            patch.setattr(tq, "resolve_aux_fields", lambda data: data)
            with pytest.raises(RuntimeError, match="support 'fields'"):
                configure_aux_object_store(aux_config)
        active, inactive = rollout, teacher
    else:
        with monkeypatch.context() as patch:
            patch.delattr(tq, "resolve_aux_fields")
            # Opting into teacher storage alone must not enable distillation or require AuxOutput APIs.
            assert configure_aux_object_store(aux_config) is None
            assert "aux_object_store" not in aux_config.transfer_queue
            aux_config.distillation.enabled = True
            with pytest.raises(RuntimeError, match="resolve_aux_fields"):
                configure_aux_object_store(aux_config)
        active, inactive = teacher, rollout

    state = configure_aux_object_store(aux_config)
    store = aux_config.transfer_queue.aux_object_store
    assert store.enable and store.restore_key_prefix == state.restore_key_prefix
    assert active.enable_aux_object_store
    assert "aux_output_config" not in inactive.engine_kwargs.get("vllm", {})
    writer = json.loads(active.engine_kwargs.vllm.aux_output_config)
    assert writer["object_store"] == store.object_store == "mooncake"
    assert writer["object_store_extra_config"] == store.object_store_extra_config == {"hard_pin": True}
    assert writer["object_key_prefix"].endswith(state.namespace)
    expected_topk = aux_config.distillation.distillation_loss.topk if role == "teacher" else None
    assert writer.get("return_topk_logprobs") == expected_topk


@pytest.mark.asyncio
@pytest.mark.parametrize("rollout_uses_object_store", [False, True])
async def test_aux_spans_and_agent_loop_packing(monkeypatch, aux_config, rollout_uses_object_store):
    aux_config.distillation.enabled = True
    aux_config.aux_output.rollout.use_object_store = rollout_uses_object_store
    aux_config.actor_rollout_ref.rollout.external_kv_cache_invalidation = "salt"
    aux_state = configure_aux_object_store(aux_config)

    async def generate(*, prompt_ids, sampling_params, teacher_cache_salt, **_kwargs):
        assert sampling_params["prompt_logprobs"] is None
        assert "cache_salt" not in sampling_params
        assert teacher_cache_salt == f"{aux_state.namespace}:0"
        return SimpleNamespace(aux_objects=[("teacher/a", 0, 3), ("teacher/b", 3, len(prompt_ids))])

    worker = object.__new__(AgentLoopWorkerTQ.__ray_metadata__.modified_class)
    worker.rollout_config = SimpleNamespace(enable_aux_object_store=aux_state.rollout_uses_object_store)
    worker.distillation_enabled = aux_config.distillation.enabled
    worker.teacher_key = aux_config.distillation.teacher_key
    worker.processor = None
    worker.reward_loop_worker_handles = None
    worker.teacher_server_manager = AsyncTeacherLLMServerManager(
        config=aux_config, teacher_client={"default": SimpleNamespace(generate=generate)}
    )
    put = AsyncMock()
    monkeypatch.setattr(tq, "async_kv_batch_put", put)
    output = AgentLoopOutput(
        prompt_ids=[101, 102, 103],
        response_ids=[11, 12],
        response_mask=[1, 1],
        num_turns=1,
        metrics=AgentLoopMetrics(),
    )
    if rollout_uses_object_store:
        output.aux_objects = stitch_aux_spans([("v7/a", 0, 3)], [("v8/b", 0, 6)])
    await worker._agent_loop_postprocess(output, validate=False, uid="u0", session_id=0, global_steps=1)

    fields = put.await_args.kwargs["fields"]
    assert "aux_objects" not in fields.keys() and "teacher_ids" not in fields.keys()
    assert (ROLLOUT_AUX_SLOT in fields.keys()) == rollout_uses_object_store
    if rollout_uses_object_store:
        student_ref = fields[ROLLOUT_AUX_SLOT][0]
        assert student_ref.seq_len == 5
        assert student_ref.to_spans() == [("v7/a", 0, 3), ("v8/b", 3, 5)]
    # Response tokens [3, 5) are predicted by teacher input rows [2, 4).
    teacher_ref = fields[TEACHER_AUX_SLOT][0]
    assert teacher_ref.seq_len == 5
    assert teacher_ref.to_spans() == [("teacher/a", 2, 3), ("teacher/b", 3, 4)]


def test_aux_refs_preserved_and_resolved(aux_config, monkeypatch):
    pytest.importorskip("transfer_queue.aux_output")
    experts = torch.tensor([1, 2, 3], dtype=torch.uint16).view(3, 1, 1)
    topk_ids = torch.arange(6, dtype=torch.int32).reshape(3, 2)
    payload = {"routed_experts": experts, "topk_token_ids": topk_ids, "topk_logprobs": -topk_ids.float()}

    def read_aux_fields_batch(_store, spans_list, fields, *, out=None):
        rows = []
        for row_index, spans in enumerate(spans_list):
            row = {field: torch.cat([payload[field][start:end] for _, start, end in spans]) for field in fields}
            if out is not None and out[row_index] is not None:
                for field, target in out[row_index].items():
                    target.copy_(row[field])
            rows.append((row, None, None))
        return rows

    store = SimpleNamespace(close=lambda: None)
    create_store = Mock(return_value=store)
    object_store_module = SimpleNamespace(
        create_aux_object_store=create_store,
        read_aux_fields_batch=read_aux_fields_batch,
    )
    for name, module in (
        ("vllm", types.ModuleType("vllm")),
        ("vllm.distributed", types.ModuleType("vllm.distributed")),
        ("vllm.distributed.aux_output_connector", types.ModuleType("vllm.distributed.aux_output_connector")),
        ("vllm.distributed.aux_output_connector.object_store", object_store_module),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    # Neither session repacking nor synthetic padding may open the external store.
    aux_config.aux_output.object_store = "pkg.MockStore"
    aux_config.aux_output.rollout.use_object_store = True
    aux_config.actor_rollout_ref.rollout.topk_log_probs = 2
    aux_config.actor_rollout_ref.rollout.moe_load_balance_metrics_interval = 1
    aux_config.actor_rollout_ref.rollout.external_kv_cache_invalidation = "salt"
    aux_config.transfer_queue.backend.SimpleStorage.num_data_storage_units = 2
    aux_state = configure_aux_object_store(aux_config)
    partition_id = f"test-{uuid.uuid4().hex}"
    uid = "u0"
    aux_ref = tq.AuxRef.from_spans([("student/a", 0, 3)], seq_len=3)
    tq.init(aux_config.transfer_queue)
    try:
        tq.kv_put(uid, partition_id, fields={"uid": uid}, tag=tq_schema.prompt_tag("running", global_steps=4))
        tq.kv_put(
            key=f"{uid}_0_0",
            partition_id=partition_id,
            fields={
                "session_id": 0,
                "prompts": torch.tensor([11, 12], dtype=torch.int64),
                "responses": torch.tensor([13], dtype=torch.int64),
                "response_mask": torch.tensor([1], dtype=torch.int64),
                "advantages": torch.tensor([0.5], dtype=torch.float32),
                "returns": torch.tensor([1.0], dtype=torch.float32),
                "rm_scores": torch.tensor([1.0], dtype=torch.float32),
                "num_turns": 1,
                ROLLOUT_AUX_SLOT: aux_ref,
            },
            tag={"status": "success", "global_steps": 4},
        )
        tq.kv_put(key=f"{uid}_0", partition_id=partition_id, tag=tq_schema.session_tag("finished", session_id=0))

        dataloader = object.__new__(StreamingDataloaderAsync)
        dataloader.global_steps = 5
        dataloader.default_rollout_n = 2
        dataloader.agent_loop_manager = SimpleNamespace(generate_sequences=lambda _batch: None)

        assert dataloader._reissue_inflight_prompts(partition_id) == 1

        batch = tq.KVBatchMeta(keys=[f"{uid}_1_0"], tags=[{"seq_len": 3}], partition_id=partition_id)
        padded_batch = append_padding_samples(batch, pad_size=1, eos_token_id=2)
        stored_refs = tq.kv_batch_get(
            keys=padded_batch.keys, partition_id=partition_id, select_fields=[ROLLOUT_AUX_SLOT]
        ).get(ROLLOUT_AUX_SLOT)
        create_store.assert_not_called()
        assert stored_refs.tolist() == [aux_ref, aux_ref.zero_like(SYNTHETIC_PADDING_SEQ_LEN)]

        metric_trainer = SimpleNamespace(
            config=aux_config,
            use_critic=False,
            aux_state=aux_state,
            global_steps=5,
            _rollout_moe_lb_metrics_accumulator=None,
        )
        metric_data = PPOTrainer._fetch_metric_data(metric_trainer, padded_batch)["data"]
        assert ROLLOUT_AUX_SLOT not in metric_data.keys() and "rollout_topk_ids" not in metric_data.keys()
        assert metric_data.to_padded_tensor()["routed_experts"].shape == (2, SYNTHETIC_PADDING_SEQ_LEN, 1, 1)

        resolved = _meta_to_realdata(padded_batch)
        assert ROLLOUT_AUX_SLOT not in resolved.keys()
        assert resolved["routed_experts"].values()[:3].flatten().tolist() == [1, 2, 3]
        assert not resolved["routed_experts"].values()[3:].any()
        assert resolved["rollout_topk_ids"].values()[:3].equal(topk_ids)
        assert not resolved["rollout_topk_ids"].values()[3:].any()
    finally:
        existing_keys = list((tq.kv_list(partition_id=partition_id) or {}).get(partition_id, {}).keys())
        if existing_keys:
            tq.kv_clear(keys=existing_keys, partition_id=partition_id)
        tq.close()


def test_aux_reclaim_watermark_and_cleanup(monkeypatch):
    object_store_module = SimpleNamespace(aux_salt_prefix=lambda root, salt: f"{root}/{quote(salt, safe='')}/")
    monkeypatch.setitem(sys.modules, "vllm.distributed.aux_output_connector.object_store", object_store_module)

    events = []
    monkeypatch.setattr(tq, "get_aux_store", lambda: SimpleNamespace(remove_prefix=events.append), raising=False)
    # A prompt dispatched at step 3 can still reference version 2.
    live_rows = {"u0": tq_schema.prompt_tag("pending", global_steps=3)}
    monkeypatch.setattr(tq, "kv_list", lambda partition_id: {partition_id: live_rows})

    checkpoint_manager = SimpleNamespace(
        backend_cls=SimpleNamespace(support_publish_weights=False),
        wait_for_weight_update=lambda: events.append("wait_weights"),
        abort_replicas=lambda reject_request=False: events.append(("rollout_abort", reject_request)),
    )
    trainer = SimpleNamespace(
        trainer_mode="separate_async",
        global_steps=4,
        hybrid_rollout_config=SimpleNamespace(enable_switch=False),
        standalone_checkpoint_manager=checkpoint_manager,
        checkpoint_manager=None,
        actor_rollout_wg=SimpleNamespace(execute_func_rank_zero=lambda function, prefixes: function(prefixes)),
        llm_server_manager=SimpleNamespace(
            get_all_servers=SimpleNamespace(remote=lambda: ["server-0"]),
            remove_servers=SimpleNamespace(remote=lambda _servers: events.append("remove_servers")),
        ),
        teacher_model_manager=SimpleNamespace(
            abort_replicas=lambda reject_request, reset_prefix_cache: events.append(
                ("teacher_abort", reject_request, reset_prefix_cache)
            )
        ),
    )
    monkeypatch.setattr("verl.trainer.ppo.v1.tq_aux_output.ray.get", lambda value: value)

    aux_state = AuxTrainerState(
        rollout_uses_object_store=True,
        teacher_uses_object_store=True,
        namespace="ns",
        object_key_prefixes=["student", "teacher"],
        restore_key_prefix="restore/",
    )
    aux_state.maybe_reclaim(trainer)
    assert sorted(events) == ["student/ns%3A0/", "student/ns%3A1/", "teacher/ns%3A0/", "teacher/ns%3A1/"]

    # Restored checkpoint objects must stay alive until all pre-resume trajectories drain.
    events.clear()
    trainer.global_steps = 7
    aux_state.on_load_checkpoint(6)
    live_rows = {"u1_0_0": {"status": "success", "global_steps": 6}}
    aux_state.maybe_reclaim(trainer)
    assert events == []

    live_rows.clear()
    aux_state.maybe_reclaim(trainer)
    assert events == ["restore/"]

    events.clear()
    aux_state.cleanup(trainer)
    # Both producers must drain before either prefix is reclaimed.
    assert set(events[:-2]) == {
        "wait_weights",
        "remove_servers",
        ("rollout_abort", True),
        ("teacher_abort", True, False),
    }
    assert set(events[-2:]) == {"student/ns%3A", "teacher/ns%3A"}

    # Teacher-only AuxOutput must not touch rollout servers during shutdown.
    events.clear()
    AuxTrainerState(
        rollout_uses_object_store=False,
        teacher_uses_object_store=True,
        namespace="ns",
        object_key_prefixes=["teacher"],
        restore_key_prefix="restore/",
    ).cleanup(trainer)
    assert events == [("teacher_abort", True, False), "teacher/ns%3A"]
