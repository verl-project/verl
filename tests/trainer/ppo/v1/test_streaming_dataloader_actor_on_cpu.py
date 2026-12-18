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
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

import verl.trainer.ppo.v1.streaming_dataloader as streaming_module
from verl.trainer.ppo.v1.streaming_dataloader import StreamingDataloader, StreamingDataloaderAsync


def _sync_stub():
    return object.__new__(StreamingDataloader)


def _stub_methods(actor, **methods):
    for name, value in methods.items():
        setattr(actor, name, value)


def _async_stub():
    actor = object.__new__(StreamingDataloaderAsync)
    actor._validation_active = False
    return actor


async def _advance_and_maintain_watermark(actor):
    actor._coordinator_step()


def _replay_state(*, pending=(), running=(), finished=(), failure=()):
    replay = SimpleNamespace(
        pending_keys=defaultdict(set),
        running_keys=defaultdict(set),
        finished_keys=defaultdict(set),
        failure_keys=defaultdict(set),
    )
    replay.pending_keys["train"].update(pending)
    replay.running_keys["train"].update(running)
    replay.finished_keys["train"].update(finished)
    replay.failure_keys["train"].update(failure)
    return replay


def _sampler_config(trainer_mode, custom_sampler=None):
    return OmegaConf.create(
        {"trainer": {"v1": {"trainer_mode": trainer_mode, "sampler": {"custom_sampler": custom_sampler}}}}
    )


@pytest.mark.parametrize(
    ("trainer_mode", "expected_cls"),
    [("sync", StreamingDataloader), ("colocate_async", StreamingDataloaderAsync)],
)
def test_default_dataloader_class_matches_trainer_mode(trainer_mode, expected_cls):
    assert streaming_module.resolve_streaming_dataloader_cls(_sampler_config(trainer_mode)) is expected_cls


def test_custom_sampler_subclasses_mode_dataloader(monkeypatch):
    class CustomAsyncDataloader(StreamingDataloaderAsync):
        pass

    monkeypatch.setattr(streaming_module, "load_extern_type", lambda *_args: CustomAsyncDataloader)
    config = _sampler_config("separate_async", {"path": "custom.py", "name": "CustomAsyncDataloader"})

    assert streaming_module.resolve_streaming_dataloader_cls(config) is CustomAsyncDataloader


@pytest.mark.parametrize(
    ("trainer_mode", "custom_cls"),
    [("sync", StreamingDataloaderAsync), ("colocate_async", StreamingDataloader), ("sync", object)],
)
def test_custom_sampler_rejects_classes_for_other_modes(monkeypatch, trainer_mode, custom_cls):
    monkeypatch.setattr(streaming_module, "load_extern_type", lambda *_args: custom_cls)
    config = _sampler_config(trainer_mode, {"path": "custom.py", "name": "Custom"})

    with pytest.raises(TypeError, match="must subclass"):
        streaming_module.resolve_streaming_dataloader_cls(config)


def _prompt_chunk(uid: str, rollout_n=None, *, index: int = 0):
    from tensordict import TensorDict
    from tensordict.tensorclass import NonTensorData, NonTensorStack

    data = {
        "uid": NonTensorStack(uid),
        "raw_prompt": NonTensorStack(f"prompt-{uid}"),
        "index": torch.tensor([index]),
    }
    td = TensorDict(data, batch_size=[1])
    if rollout_n is not None:
        if isinstance(rollout_n, NonTensorData | NonTensorStack | torch.Tensor):
            td["__rollout_n__"] = rollout_n
        else:
            td["__rollout_n__"] = NonTensorStack(rollout_n)
    return td


def test_session_watermark_refills_complete_prompt_groups():
    actor = _async_stub()
    actor.global_steps = 1
    actor.watermark_sessions = 5
    actor.default_rollout_n = 2
    actor.gen_batch_size = 1
    actor.max_outstanding_groups = None
    _stub_methods(actor, unfinished_session_count=lambda *_args: 1)
    chunks = iter([_prompt_chunk(f"p{i}", index=i) for i in range(4)])
    actor._fetch_one_gen_batch = lambda: next(chunks)
    submitted = []
    actor._submit_batch_to_rollout = lambda batch, partition_id: submitted.append((partition_id, batch)) or len(batch)

    assert actor._refill_to_watermark() == 2

    assert len(submitted) == 1
    assert submitted[0][0] == "train"
    assert list(submitted[0][1]["uid"]) == ["p0", "p1"]
    assert list(actor._staged_prompts) == []


@pytest.mark.parametrize(("max_outstanding_groups", "expected"), [(5, 1), (4, 0), (None, 3)])
def test_outstanding_cap_limits_watermark_refill(max_outstanding_groups, expected):
    actor = _async_stub()
    actor.global_steps = 1
    actor.watermark_sessions = 8
    actor.default_rollout_n = 2
    actor.max_outstanding_groups = max_outstanding_groups
    replay = _replay_state(running={"r0"}, finished={"f0", "f1", "f2"})
    chunks = iter([_prompt_chunk(f"p{i}", index=i) for i in range(6)])
    _stub_methods(
        actor,
        pending_keys=replay.pending_keys,
        running_keys=replay.running_keys,
        finished_keys=replay.finished_keys,
        failure_keys=replay.failure_keys,
        unfinished_session_count=lambda *_args: 2,
        _fetch_one_gen_batch=lambda: next(chunks),
    )
    submitted = []
    actor._submit_batch_to_rollout = lambda batch, partition_id: submitted.append(len(batch)) or len(batch)

    assert actor.outstanding_group_count("train") == 4
    assert actor._refill_to_watermark() == expected
    assert submitted == ([expected] if expected else [])


@pytest.mark.parametrize(
    ("watermark_batches", "train_batch_size", "rollout_n"),
    [
        (0.5, 1, 1),  # rounds to 0 sessions (< rollout.n=1)
        (0.1, 2, 4),  # rounds to 1 session (< rollout.n=4), would deadlock refill
    ],
)
def test_session_watermark_rejects_value_smaller_than_one_group(watermark_batches, train_batch_size, rollout_n):
    actor = _async_stub()
    actor.trainer_mode = "colocate_async"
    actor.max_off_policy_strategy = "drop"
    actor.max_off_policy_threshold = 8
    actor.config = OmegaConf.create(
        {
            "trainer": {"v1": {"colocate_async": {"watermark_batches": watermark_batches}}},
            "data": {"train_batch_size": train_batch_size},
            "actor_rollout_ref": {"rollout": {"n": rollout_n}},
        }
    )

    with pytest.raises(ValueError, match="fewer than one prompt group"):
        actor._init_refill_policy()


@pytest.mark.parametrize(("threshold", "rejected"), [(1, True), (2, False)])
def test_async_wait_strategy_requires_threshold_above_one(threshold, rejected):
    actor = _async_stub()
    actor.trainer_mode = "colocate_async"
    actor.max_off_policy_strategy = "wait"
    actor.max_off_policy_threshold = threshold
    actor.config = OmegaConf.create(
        {
            "trainer": {"v1": {"colocate_async": {"watermark_batches": 1}}},
            "data": {"train_batch_size": 2},
            "actor_rollout_ref": {"rollout": {"n": 2}},
        }
    )

    if rejected:
        with pytest.raises(ValueError, match="requires max_off_policy_threshold >= 2"):
            actor._init_refill_policy()
    else:
        actor._init_refill_policy()
        assert actor.watermark_sessions == 4


def _refill_policy_stub(*, watermark_batches=2, max_outstanding_batches=4, threshold=8, trainer_mode="separate_async"):
    actor = _async_stub()
    actor.trainer_mode = trainer_mode
    actor.max_off_policy_strategy = "drop"
    actor.max_off_policy_threshold = threshold
    actor.config = OmegaConf.create(
        {
            "trainer": {
                "v1": {
                    trainer_mode: {
                        "watermark_batches": watermark_batches,
                        "max_outstanding_batches": max_outstanding_batches,
                    }
                }
            },
            "data": {"train_batch_size": 8},
            "actor_rollout_ref": {"rollout": {"n": 2}},
        }
    )
    return actor


@pytest.mark.parametrize(("max_outstanding_batches", "expected"), [(4, 32), (2.5, 20), (None, None)])
def test_outstanding_cap_resolves_to_prompt_groups(max_outstanding_batches, expected):
    actor = _refill_policy_stub(max_outstanding_batches=max_outstanding_batches)
    actor._init_refill_policy()
    assert actor.max_outstanding_groups == expected


def test_colocate_async_has_no_outstanding_cap():
    actor = _refill_policy_stub(trainer_mode="colocate_async", watermark_batches=3, max_outstanding_batches=2)
    actor._init_refill_policy()
    assert actor.max_outstanding_groups is None


def test_outstanding_cap_must_cover_watermark():
    actor = _refill_policy_stub(watermark_batches=3, max_outstanding_batches=2)
    with pytest.raises(ValueError, match="must be >= watermark_batches"):
        actor._init_refill_policy()


def _gen_batch_config(trainer_mode, gen_batch_size, *, dapo=False, refill_failed=False):
    return OmegaConf.create(
        {
            "data": {"train_batch_size": 4, "gen_batch_size": gen_batch_size},
            "algorithm": {"filter_groups": {"enable": dapo}},
            "trainer": {"v1": {"trainer_mode": trainer_mode, "sampler": {"sync_refill_failed_groups": refill_failed}}},
        }
    )


@pytest.mark.parametrize(
    ("trainer_mode", "configured", "dapo", "refill_failed", "expected"),
    [
        ("sync", None, False, False, 4),
        ("sync", 1, False, False, 1),
        ("sync", 4, False, False, 4),
        ("sync", None, True, False, 1),
        ("sync", None, False, True, 1),
        ("sync", 2, True, False, 1),
        ("sync", 2, False, True, 1),
        ("colocate_async", None, False, False, 1),
        ("separate_async", 1, False, False, 1),
        ("separate_async", 2, False, False, 1),
    ],
)
def test_resolve_gen_batch_size(trainer_mode, configured, dapo, refill_failed, expected):
    config = _gen_batch_config(trainer_mode, configured, dapo=dapo, refill_failed=refill_failed)
    assert streaming_module.resolve_gen_batch_size(config) == expected


def test_resolve_gen_batch_size_rejects_sync_value_between_one_and_train_batch():
    with pytest.raises(ValueError, match="gen_batch_size to be 1 or train_batch_size"):
        streaming_module.resolve_gen_batch_size(_gen_batch_config("sync", 2))


def _sync_sample_stub():
    actor = _sync_stub()
    actor.global_steps = 0
    actor.train_batch_size = 2
    actor.gen_batch_size = 1
    actor.max_inflight_gen_batches = 1
    actor.sync_refill_failed_groups = False
    actor._init_replay_state(
        max_off_policy_threshold=8, max_off_policy_strategy="drop", sampler_kwargs={}, poll_interval=0.01
    )
    return actor


def test_sync_sample_submits_batch_and_polls_directly():
    async def run():
        actor = _sync_sample_stub()
        events = []
        actor._refill_exact = lambda count: events.append(("refill", count)) or count

        def poll_and_evict(global_steps, partition_id):
            events.append(("poll", global_steps, partition_id))
            return {"p0", "p1"}, {"sample": 1}, 0, 0

        actor._poll_and_evict = poll_and_evict
        actor._select_prompt_uids = lambda _pid, keys, n: (
            sorted(keys)[:n],
            {"p0_0_0": {}, "p1_0_0": {}},
            {"p0": 3, "p1": 3},
        )
        actor._materialize_batch = lambda _pid, uids, _snap: uids

        result = await asyncio.wait_for(actor.sample(global_steps=3, batch_size=2), timeout=1)

        assert result == (["p0", "p1"], {"sample": 1}, 2)
        assert events == [("refill", 2), ("poll", 3, "train")]
        assert getattr(actor, "_coordinator_task", None) is None

    asyncio.run(run())


def test_sync_request_failure_propagates_and_next_sample_succeeds():
    async def run():
        actor = _sync_sample_stub()
        actor._refill_exact = lambda count: count

        def fail(_global_steps, _partition_id):
            raise RuntimeError("no materializable trajectories")

        actor._poll_and_evict = fail
        with pytest.raises(RuntimeError, match="no materializable"):
            await asyncio.wait_for(actor.sample(global_steps=1, batch_size=1), timeout=1)

        actor._poll_and_evict = lambda _g, _p: ({"retry"}, {}, 0, 0)
        actor._select_prompt_uids = lambda _pid, keys, n: (sorted(keys)[:n], {"retry_0_0": {}}, {"retry": 2})
        actor._materialize_batch = lambda _pid, uids, _snap: uids
        assert await asyncio.wait_for(actor.sample(global_steps=2, batch_size=1), timeout=1) == (["retry"], {}, 1)

    asyncio.run(run())


def test_coordinator_failure_fails_pending_sample_before_terminating_actor(monkeypatch):
    async def run():
        actor = _async_stub()
        actor._coordinator_exit_delay_s = 0.01
        future = asyncio.get_running_loop().create_future()
        actor._pending_sample = streaming_module._SampleRequest(
            kind=streaming_module._RequestKind.SAMPLE,
            global_steps=1,
            batch_size=1,
            partition_id="train",
            future=future,
        )
        actor._coordinator_task = None
        actor._coordinator_error = None
        actor._coordinator_exit_handle = None

        async def fail():
            raise RuntimeError("coordinator failed")

        actor._coordinator_loop = fail
        exits = []
        monkeypatch.setattr(streaming_module.ray.actor, "exit_actor", lambda: exits.append(True))

        actor._ensure_coordinator()
        with pytest.raises(RuntimeError, match="coordinator failed"):
            await actor._coordinator_task
        await asyncio.sleep(0)

        # The awaiting caller gets the real exception before exit_actor() tears the actor down.
        assert exits == []
        with pytest.raises(RuntimeError, match="coordinator failed"):
            await future
        with pytest.raises(RuntimeError, match="coordinator failed"):
            actor._ensure_coordinator()

        await asyncio.sleep(0.03)
        assert exits == [True]

    asyncio.run(run())


def test_shutdown_cancels_running_coordinator_task():
    async def run():
        actor = _async_stub()
        actor._coordinator_task = None
        actor._coordinator_error = None
        actor._coordinator_exit_handle = None
        actor.train_dataloader = []
        actor.train_dataloader_it = None
        actor.config = OmegaConf.create({"data": {}})
        future = asyncio.get_running_loop().create_future()
        actor._pending_sample = streaming_module._SampleRequest(
            kind=streaming_module._RequestKind.SAMPLE,
            global_steps=1,
            batch_size=1,
            partition_id="train",
            future=future,
        )

        async def idle():
            await asyncio.sleep(60)

        actor._coordinator_loop = idle
        actor._ensure_coordinator()
        task = actor._coordinator_task
        assert not task.done()

        actor.shutdown()
        await asyncio.sleep(0)

        assert task.cancelled()
        assert future.cancelled()
        assert actor._pending_sample is None
        assert actor._coordinator_task is None

    asyncio.run(run())


def test_two_phase_init_reports_dataset_info_and_attaches_agent_loop_manager(monkeypatch):
    config = OmegaConf.create(
        {
            "trainer": {
                "total_training_steps": None,
                "v1": {
                    "trainer_mode": "sync",
                    "sync": {},
                    "sampler": {
                        "max_off_policy_threshold": 1,
                        "max_off_policy_strategy": "drop",
                        "sampler_kwargs": {},
                        "poll_interval": 0.1,
                    },
                },
            },
            "data": {
                "train_files": ["train.parquet"],
                "train_batch_size": 4,
                "gen_batch_size": 4,
                "dataloader_num_workers": 0,
            },
            "algorithm": {"filter_groups": {"enable": False}},
            "actor_rollout_ref": {"rollout": {"n": 2}},
        }
    )
    created_managers = []

    class _FakeManager:
        @classmethod
        def create(cls, **kwargs):
            created_managers.append(kwargs)
            return cls()

    monkeypatch.setattr(streaming_module.tq, "init", lambda *_a, **_k: None)
    monkeypatch.setattr(streaming_module.SkipManager, "init", lambda *_a, **_k: None)
    monkeypatch.setattr(streaming_module, "create_rl_dataset", lambda *_a, **_k: list(range(14)))
    monkeypatch.setattr(streaming_module, "create_rl_sampler", lambda *_a, **_k: None)
    monkeypatch.setattr(streaming_module, "StatefulDataLoader", lambda **kwargs: kwargs)
    monkeypatch.setattr(streaming_module, "AgentLoopManagerTQ", _FakeManager)

    actor = StreamingDataloader(config=config, tokenizer="tok", processor="proc")
    assert actor.agent_loop_manager is None
    assert actor.get_train_dataloader_info() == {"train_dataset_size": 14, "steps_per_epoch": 3}

    info = actor.init_agent_loop_manager(
        llm_client="llm",
        teacher_client="teacher",
        reward_loop_worker_handles=["rw"],
    )
    assert info == {"train_dataset_size": 14, "steps_per_epoch": 3}
    assert isinstance(actor.agent_loop_manager, _FakeManager)
    assert created_managers == [
        {
            "config": config,
            "llm_client": "llm",
            "teacher_client": "teacher",
            "reward_loop_worker_handles": ["rw"],
        }
    ]


def test_train_request_uses_one_poll_for_maintenance_and_fulfillment():
    async def run():
        actor = _async_stub()
        actor.global_steps = 3
        actor._pending_sample = None
        actor._pending_metrics = {}
        actor._train_state_ready = True
        polls = []
        refills = []

        eviction = {"training/filter_groups/evicted_samples": 1}

        def poll_once(global_steps, partition_id, target_count):
            polls.append((global_steps, partition_id, target_count))
            return {"uid-0", "uid-1"}, eviction, True

        _stub_methods(
            actor,
            poll_once=poll_once,
            materialize_sampleable=lambda *_args: ["trajectory-0", "trajectory-1"],
        )
        actor._refill_to_watermark = lambda: refills.append("after") or 0
        future = asyncio.get_running_loop().create_future()
        actor._pending_sample = streaming_module._SampleRequest(
            kind=streaming_module._RequestKind.SAMPLE,
            global_steps=3,
            batch_size=2,
            partition_id="train",
            future=future,
        )

        await _advance_and_maintain_watermark(actor)

        assert polls == [(3, "train", 2)]
        assert await future == (["trajectory-0", "trajectory-1"], eviction, 2)
        assert refills == ["after"]
        assert actor._pending_sample is None

    asyncio.run(run())


def test_train_eviction_refills_without_fulfilling_unready_request():
    async def run():
        actor = _async_stub()
        actor.global_steps = 3
        actor._pending_metrics = {}
        actor._train_state_ready = True
        polls = []
        refills = []

        def poll_once(global_steps, partition_id, target_count):
            polls.append((global_steps, partition_id, target_count))
            return {"uid-0"}, {"training/filter_groups/evicted_samples": 1}, False

        _stub_methods(
            actor,
            poll_once=poll_once,
            materialize_sampleable=lambda *_args: pytest.fail("unready pass must not materialize"),
        )
        actor._refill_to_watermark = lambda: refills.append(True) or 1
        future = asyncio.get_running_loop().create_future()
        request = streaming_module._SampleRequest(
            kind=streaming_module._RequestKind.SAMPLE,
            global_steps=3,
            batch_size=1,
            partition_id="train",
            future=future,
        )
        actor._pending_sample = request

        await _advance_and_maintain_watermark(actor)

        assert polls == [(3, "train", 1)]
        assert refills == [True]
        assert actor._pending_sample is request
        assert not future.done()
        assert actor._pending_metrics == {"training/filter_groups/evicted_samples": 1}
        future.cancel()

    asyncio.run(run())


def test_validation_request_pauses_train_inventory_maintenance():
    async def run():
        actor = _async_stub()
        actor.global_steps = 5
        actor._pending_metrics = {}
        actor._train_state_ready = True
        polls = []
        refills = []

        def poll_once(global_steps, partition_id, target_count):
            polls.append((global_steps, partition_id, target_count))
            return ({"val-uid"} if partition_id == "val" else set()), {}, True

        _stub_methods(
            actor,
            poll_once=poll_once,
            materialize_sampleable=lambda *_args: ["validation-trajectory"],
        )
        actor._refill_to_watermark = lambda: refills.append(True) or 0
        future = asyncio.get_running_loop().create_future()
        actor._pending_sample = streaming_module._SampleRequest(
            kind=streaming_module._RequestKind.SAMPLE,
            global_steps=5,
            batch_size=1,
            partition_id="val",
            future=future,
        )

        await _advance_and_maintain_watermark(actor)

        assert polls == [(5, "val", 1)]
        assert refills == []
        assert await future == (["validation-trajectory"], {}, 1)

    asyncio.run(run())


def test_validation_before_load_does_not_maintain_train_inventory():
    async def run():
        actor = _async_stub()
        actor.global_steps = 0
        actor._pending_metrics = {}
        actor._train_state_ready = False
        polls = []

        def poll_once(global_steps, partition_id, target_count):
            polls.append((global_steps, partition_id, target_count))
            return {"val-uid"}, {}, True

        _stub_methods(
            actor,
            poll_once=poll_once,
            materialize_sampleable=lambda *_args: ["validation-trajectory"],
        )
        actor._refill_to_watermark = lambda: pytest.fail("train refill must remain gated before load")
        future = asyncio.get_running_loop().create_future()
        actor._pending_sample = streaming_module._SampleRequest(
            kind=streaming_module._RequestKind.SAMPLE,
            global_steps=0,
            batch_size=1,
            partition_id="val",
            future=future,
        )

        await _advance_and_maintain_watermark(actor)

        assert polls == [(0, "val", 1)]
        assert await future == (["validation-trajectory"], {}, 1)

    asyncio.run(run())


def test_materialize_failure_completes_sample_future_with_exception():
    async def run():
        actor = _async_stub()
        actor._pending_sample = None
        actor._pending_metrics = {}
        actor._train_state_ready = True
        _stub_methods(
            actor,
            poll_once=lambda *_args, **_kwargs: ({"uid"}, {}, True),
            materialize_sampleable=lambda *_args: (_ for _ in ()).throw(RuntimeError("materialize failed")),
        )
        actor._refill_to_watermark = lambda: 0
        future = asyncio.get_running_loop().create_future()
        actor._pending_sample = streaming_module._SampleRequest(
            kind=streaming_module._RequestKind.SAMPLE,
            global_steps=1,
            batch_size=1,
            partition_id="train",
            future=future,
        )

        await _advance_and_maintain_watermark(actor)

        with pytest.raises(RuntimeError, match="materialize failed"):
            await future
        assert actor._pending_sample is None

    asyncio.run(run())


def test_non_consuming_count_request_uses_watermark_coordinator():
    async def run():
        actor = _async_stub()
        actor._pending_metrics = {}
        actor._train_state_ready = True
        targets = []
        refills = []

        def poll_once(_step, _partition, target):
            targets.append(target)
            return {"uid-0", "uid-1"}, {}, False

        _stub_methods(actor, poll_once=poll_once)
        actor._refill_to_watermark = lambda: refills.append("after") or 0
        future = asyncio.get_running_loop().create_future()
        actor._pending_sample = streaming_module._SampleRequest(
            kind=streaming_module._RequestKind.COUNT,
            global_steps=1,
            batch_size=0,
            partition_id="train",
            future=future,
        )

        await _advance_and_maintain_watermark(actor)

        assert targets == [0]
        assert await future == (None, {}, 2)
        assert refills == ["after"]

    asyncio.run(run())


def test_non_consuming_wait_request_refills_while_below_target():
    async def run():
        actor = _async_stub()
        actor._pending_metrics = {}
        actor._train_state_ready = True
        targets = []
        refills = []

        def poll_once(_step, _partition, target):
            targets.append(target)
            return {"uid-0"}, {}, False

        _stub_methods(actor, poll_once=poll_once)
        actor._refill_to_watermark = lambda: refills.append(True) or 0
        future = asyncio.get_running_loop().create_future()
        actor._pending_sample = streaming_module._SampleRequest(
            kind=streaming_module._RequestKind.WAIT,
            global_steps=1,
            target_count=2,
            partition_id="train",
            future=future,
        )

        await _advance_and_maintain_watermark(actor)

        assert targets == [2]
        assert refills == [True]
        assert not future.done()
        future.cancel()

    asyncio.run(run())


def _async_rpc_stub(poll_once):
    actor = _async_stub()
    actor.global_steps = 0
    actor._pending_sample = None
    actor._coordinator_task = None
    # Keep idle coordinator passes from consuming scripted polls between requests.
    actor._train_state_ready = False
    actor._pending_metrics = {}
    actor.poll_interval = 0.01
    actor.poll_once = poll_once
    actor._refill_to_watermark = lambda: 0
    return actor


def test_count_sampleable_keeps_eviction_metrics_for_next_request():
    async def run():
        eviction = {"training/rollout_failure/evicted_samples": 1}
        polls = iter([({"uid-0"}, eviction, True), ({"uid-0", "uid-1"}, {}, True)])
        actor = _async_rpc_stub(lambda *_args: next(polls))

        assert await asyncio.wait_for(actor.count_sampleable(3), timeout=1) == 1
        assert actor._pending_metrics == eviction
        assert await asyncio.wait_for(actor.wait_sampleable(3, target_count=2), timeout=1) == eviction
        assert actor._pending_metrics == {}
        actor._coordinator_task.cancel()

    asyncio.run(run())


def test_sync_checkpoint_contains_only_dataloader(monkeypatch, tmp_path):
    actor = _sync_stub()
    actor.train_dataloader = SimpleNamespace(state_dict=lambda: {"cursor": 7})
    tq_saves = []
    monkeypatch.setattr(
        streaming_module.tq,
        "save_checkpoint",
        lambda path, metadata: tq_saves.append((path, metadata)),
        raising=False,
    )

    actor.save_checkpoint(str(tmp_path), global_steps=7)

    assert torch.load(tmp_path / "data.pt", weights_only=False) == {"cursor": 7}
    assert tq_saves == []


def test_async_checkpoint_saves_dataloader_and_transfer_queue(monkeypatch, tmp_path):
    actor = _async_stub()
    actor.train_dataloader = SimpleNamespace(state_dict=lambda: {"cursor": 7})
    tq_saves = []
    monkeypatch.setattr(
        streaming_module.tq,
        "save_checkpoint",
        lambda path, metadata: tq_saves.append((path, metadata)),
    )

    actor.save_checkpoint(str(tmp_path), global_steps=7)

    assert torch.load(tmp_path / "data.pt", weights_only=False) == {"cursor": 7}
    assert tq_saves == [(str(tmp_path / "transfer_queue"), {"global_steps": 7})]


def test_async_restore_loads_dataloader_and_transfer_queue(monkeypatch, tmp_path):
    actor = _async_stub()
    loaded_states = []
    tq_loads = []
    actor.train_dataloader = SimpleNamespace(load_state_dict=loaded_states.append)
    monkeypatch.setattr(streaming_module.tq, "load_checkpoint", tq_loads.append)
    actor._reissue_inflight_prompts = lambda: 0
    actor._refill_to_watermark = lambda: pytest.fail("restore must leave watermark refill to the coordinator")
    actor._ensure_coordinator = lambda: None
    actor._wakeup = SimpleNamespace(set=lambda: None)
    torch.save({"cursor": 5}, tmp_path / "data.pt")
    (tmp_path / "transfer_queue").mkdir()

    metrics = actor.load_checkpoint(str(tmp_path), global_steps=5)

    assert loaded_states == [{"cursor": 5}]
    assert tq_loads == [str(tmp_path / "transfer_queue")]
    assert actor.global_steps == 5
    assert actor._train_state_ready is True
    assert metrics == {"streaming_dataloader/reissued_groups": 0.0}


def test_async_restore_skips_missing_transfer_queue_snapshot(monkeypatch, tmp_path):
    actor = _async_stub()
    actor.train_dataloader = SimpleNamespace(load_state_dict=lambda _state: None)
    monkeypatch.setattr(
        streaming_module.tq,
        "load_checkpoint",
        lambda _path: pytest.fail("missing snapshot must not load"),
    )
    actor._reissue_inflight_prompts = lambda: 0
    actor._ensure_coordinator = lambda: None
    actor._wakeup = SimpleNamespace(set=lambda: None)
    torch.save({"cursor": 5}, tmp_path / "data.pt")

    actor.load_checkpoint(str(tmp_path), global_steps=5)


def test_async_restore_requires_dataloader_state(monkeypatch, tmp_path):
    actor = _async_stub()
    monkeypatch.setattr(
        streaming_module.tq,
        "load_checkpoint",
        lambda _path: pytest.fail("must not restore TQ alone"),
    )

    with pytest.raises(RuntimeError, match="data.pt"):
        actor.load_checkpoint(str(tmp_path), global_steps=5)


def test_submission_registers_prompts_before_dispatch():
    actor = _sync_stub()
    actor.global_steps = 4
    events = []
    actor._register_prompts = lambda batch, partition_id: events.append(("register", partition_id))
    actor.agent_loop_manager = SimpleNamespace(generate_sequences=lambda batch: events.append(("dispatch",)))

    assert actor._submit_batch_to_rollout(["prompt-a", "prompt-b"], "val") == 2
    assert events == [("register", "val"), ("dispatch",)]


def test_outstanding_cap_must_allow_full_training_batch():
    actor = _refill_policy_stub(watermark_batches=0.5, max_outstanding_batches=0.5)
    with pytest.raises(ValueError, match="must be >= 1"):
        actor._init_refill_policy()


def test_restored_pending_groups_count_only_unfinished_sessions():
    actor = _async_stub()
    actor.pending_keys = {"train": {"p"}}
    actor.running_keys = {"train": {"q"}}
    actor.finished_session_keys = {"train": {"p_1", "p_4", "p_7", "q_0"}}
    actor.failure_session_keys = {"train": set()}
    assert actor.unfinished_session_count("train", 8) == 12


def test_recovery_196_partial_groups_dispatches_1022_sessions(monkeypatch):
    from tensordict import TensorDict

    from verl.trainer.ppo.v1 import tq_schema
    from verl.utils.tensor import tensordict_utils as tu

    actor = _async_stub()
    actor.default_rollout_n = 8
    actor.watermark_sessions = 1024
    actor.global_steps = 2
    items = {}
    for index in range(196):
        uid = f"p{index}"
        items[uid] = tq_schema.prompt_tag("running", 1)
        # 154*3 + 42*2 = 546 completed sessions, all in partial groups.
        for sid in range(3 if index < 154 else 2):
            items[f"{uid}_{sid}"] = tq_schema.session_tag("finished", sid)
            items[f"{uid}_{sid}_0"] = {"global_steps": 1}
    batches = []
    actor.agent_loop_manager = SimpleNamespace(generate_sequences=batches.append)
    monkeypatch.setattr(streaming_module.tq, "kv_list", lambda *_a, **_k: {"train": items})

    def get(keys, **kwargs):
        batch = TensorDict({"index": torch.arange(len(keys))}, batch_size=[len(keys)])
        tu.assign_non_tensor_stack(batch, "uid", keys)
        return batch

    def put(keys, tags, **kwargs):
        items.update(zip(keys, tags, strict=True))

    monkeypatch.setattr(streaming_module.tq, "kv_batch_get", get)
    monkeypatch.setattr(streaming_module.tq, "kv_batch_put", put)
    monkeypatch.setattr(streaming_module.tq, "kv_clear", lambda **_k: pytest.fail("no unfinished payload to clear"))
    packed = []
    actor._pack_finished_sessions = lambda *args: packed.append(args)
    assert actor._reissue_inflight_prompts() == 196
    assert len(packed) == 196
    assert sum(batches[0]["__rollout_n__"]) == 1022
    actor.pending_keys = {"train": {f"p{i}" for i in range(196)}}
    actor.running_keys = {"train": set()}
    actor.finished_session_keys = {"train": {k for k, v in items.items() if v.get("is_session")}}
    actor.failure_session_keys = {"train": set()}
    assert actor.unfinished_session_count("train", 8) == 1022


def test_async_checkpoint_resolves_relative_path_for_transfer_queue(monkeypatch, tmp_path):
    actor = _async_stub()
    actor.train_dataloader = SimpleNamespace(state_dict=lambda: {"cursor": 3})
    tq_saves = []
    monkeypatch.setattr(
        streaming_module.tq,
        "save_checkpoint",
        lambda path, metadata: tq_saves.append((path, metadata)),
    )
    monkeypatch.chdir(tmp_path)

    actor.save_checkpoint("rel_ckpt/global_step_3", global_steps=3)

    expected_dir = tmp_path / "rel_ckpt" / "global_step_3"
    assert torch.load(expected_dir / "data.pt", weights_only=False) == {"cursor": 3}
    assert tq_saves == [(str(expected_dir / "transfer_queue"), {"global_steps": 3})]


def test_async_checkpoint_skips_transfer_queue_for_nonresumable_custom_loader(monkeypatch, tmp_path):
    actor = _async_stub()
    actor.config = OmegaConf.create({"data": {"custom_dataloader": {"_target_": "dummy"}}})
    actor.train_dataloader = SimpleNamespace()
    monkeypatch.setattr(
        streaming_module.tq,
        "save_checkpoint",
        lambda *_a, **_k: pytest.fail("must not save TQ when custom dataloader has no state_dict"),
    )

    actor.save_checkpoint(str(tmp_path), global_steps=2)

    assert not (tmp_path / "data.pt").exists()


def test_load_checkpoint_clears_cached_replay_state(monkeypatch):
    actor = _async_stub()
    actor._init_replay_state(
        max_off_policy_threshold=8, max_off_policy_strategy="drop", sampler_kwargs={}, poll_interval=0.01
    )
    actor.input_exhausted = True
    actor._dapo_classification_cache["train"]["old"] = 0.0
    actor._pending_metrics["training/off_policy/evicted_samples"] = 3
    actor._reissue_inflight_prompts = lambda: 0
    actor._ensure_coordinator = lambda: None
    actor._wakeup = SimpleNamespace(set=lambda: None)

    actor.load_checkpoint(None, global_steps=1)

    assert actor.input_exhausted is False
    assert actor._dapo_classification_cache == {}
    assert actor._pending_metrics == {}


def test_reissue_rejects_completed_sessions_exceeding_rollout_n(monkeypatch):
    from verl.trainer.ppo.v1 import tq_schema

    actor = _async_stub()
    actor.default_rollout_n = 2
    actor.global_steps = 4
    actor.agent_loop_manager = SimpleNamespace(generate_sequences=lambda _b: None)
    items = {
        "p0": tq_schema.prompt_tag("running", 1),
        "p0_0": tq_schema.session_tag("finished", 0),
        "p0_1": tq_schema.session_tag("finished", 1),
        "p0_2": tq_schema.session_tag("finished", 2),
    }
    monkeypatch.setattr(streaming_module.tq, "kv_list", lambda *_a, **_k: {"train": items})

    with pytest.raises(ValueError, match="exceeding actor_rollout_ref.rollout.n=2"):
        actor._reissue_inflight_prompts()


def test_variable_rollout_n_watermark_admission_no_overflow_and_no_deadlock():
    actor = _async_stub()
    actor.global_steps = 1
    actor.watermark_sessions = 6
    actor.default_rollout_n = 2
    actor.max_outstanding_groups = None
    # Mix n_i in {1, 2, 3, 4, 8} including n_i=8 > watermark_sessions=6.
    prompts = [
        _prompt_chunk("p0", rollout_n=4, index=0),
        _prompt_chunk("p1", rollout_n=2, index=1),
        _prompt_chunk("p2", rollout_n=8, index=2),
        _prompt_chunk("p3", rollout_n=1, index=3),
        _prompt_chunk("p4", rollout_n=2, index=4),
        _prompt_chunk("p5", rollout_n=3, index=5),
    ]
    fetched_count = 0

    def fetch():
        nonlocal fetched_count
        chunk = prompts[fetched_count]
        fetched_count += 1
        return chunk

    unfinished = 0
    submitted = []
    actor._fetch_one_gen_batch = fetch
    actor.unfinished_session_count = lambda *_args: unfinished
    actor._submit_batch_to_rollout = lambda batch, _pid: submitted.append(batch) or len(batch)

    # Pass 1 (idle): admits p0 (4) + p1 (2) == 6 in one coalesced submission; does not over-fetch p2.
    assert actor._refill_to_watermark() == 2
    assert len(submitted) == 1
    assert list(submitted[-1]["uid"]) == ["p0", "p1"]
    assert list(submitted[-1]["__rollout_n__"]) == [4, 2]
    assert fetched_count == 2
    assert len(actor._staged_prompts) == 0

    # Pass 2 (4 free slots): peeks p2 (8 > 4), stages it without overflowing or skipping ahead to p3.
    unfinished = 2
    assert actor._refill_to_watermark() == 0
    assert fetched_count == 3
    assert [list(item["uid"])[0] for item in actor._staged_prompts] == ["p2"]

    # Pass 3 (5 free slots): inspects staged p2 without advancing the dataloader again.
    unfinished = 1
    assert actor._refill_to_watermark() == 0
    assert fetched_count == 3

    # Pass 4 (pipeline idle, 6 free slots): admits oversized p2 (8 > 6) alone to prevent head-of-line deadlock.
    unfinished = 0
    assert actor._refill_to_watermark() == 1
    assert list(submitted[-1]["uid"]) == ["p2"]
    assert list(submitted[-1]["__rollout_n__"]) == [8]
    assert len(actor._staged_prompts) == 0
    assert fetched_count == 3

    # Pass 5 (p2 has 3 sessions left -> 3 free slots): admits p3 (1) + p4 (2) == 3 in one batch.
    unfinished = 3
    assert actor._refill_to_watermark() == 2
    assert list(submitted[-1]["uid"]) == ["p3", "p4"]
    assert list(submitted[-1]["__rollout_n__"]) == [1, 2]
    assert fetched_count == 5

    # Pass 6 (3 free slots): admits p5 (3).
    unfinished = 3
    assert actor._refill_to_watermark() == 1
    assert list(submitted[-1]["uid"]) == ["p5"]
    assert list(submitted[-1]["__rollout_n__"]) == [3]


def test_variable_rollout_n_coalesces_mixed_explicit_and_default_chunks():
    from tensordict.tensorclass import NonTensorData, NonTensorStack

    actor = _async_stub()
    actor.global_steps = 4
    actor.watermark_sessions = 10
    actor.default_rollout_n = 4
    actor.max_outstanding_groups = None
    chunks = iter(
        [
            _prompt_chunk("p0", rollout_n=torch.tensor([2]), index=0),
            _prompt_chunk("p1", rollout_n=None, index=1),  # omitted -> falls back to default_rollout_n=4
            _prompt_chunk("p2", rollout_n=NonTensorData(1), index=2),
            _prompt_chunk("p3", rollout_n=NonTensorStack(3), index=3),
        ]
    )
    submitted = []
    actor._fetch_one_gen_batch = lambda: next(chunks)
    actor.unfinished_session_count = lambda *_args: 0
    actor._submit_batch_to_rollout = lambda batch, _pid, *, explicit_rollout_ns=None: (
        submitted.append((batch, explicit_rollout_ns)) or len(batch)
    )

    assert actor._refill_to_watermark() == 4
    assert len(submitted) == 1
    batch, explicit_rollout_ns = submitted[0]
    assert list(batch["uid"]) == ["p0", "p1", "p2", "p3"]
    assert list(batch["__rollout_n__"]) == [2, 4, 1, 3]
    assert explicit_rollout_ns == [2, None, 1, 3]
    assert int(batch["global_steps"]) == 4


def test_mixed_coalesced_registration_preserves_legacy_tag_for_omitted_rows(monkeypatch):
    actor = _async_stub()
    actor._init_replay_state(
        max_off_policy_threshold=8, max_off_policy_strategy="drop", sampler_kwargs={}, poll_interval=0.01
    )
    actor.global_steps = 4
    actor.watermark_sessions = 6
    actor.default_rollout_n = 4
    actor.max_outstanding_groups = None
    chunks = iter(
        [
            _prompt_chunk("pdefault", rollout_n=None, index=0),
            _prompt_chunk("pexplicit", rollout_n=torch.tensor([[2]]), index=1),
        ]
    )
    actor._fetch_one_gen_batch = lambda: next(chunks)
    dispatched = []
    actor.agent_loop_manager = SimpleNamespace(generate_sequences=dispatched.append)

    tq_store: dict[str, dict] = {}
    puts = []

    def fake_kv_batch_put(*, keys, partition_id, tags, fields=None):
        puts.append({"keys": list(keys), "partition_id": partition_id, "tags": list(tags), "fields": fields})
        for key, tag in zip(keys, tags, strict=True):
            tq_store[key] = dict(tag)

    def fake_kv_clear(*, partition_id, keys):
        del partition_id
        for key in keys:
            tq_store.pop(key, None)

    monkeypatch.setattr(streaming_module.tq, "kv_batch_put", fake_kv_batch_put)
    monkeypatch.setattr(streaming_module.tq, "kv_list", lambda *_a, **_k: {"train": dict(tq_store)})
    monkeypatch.setattr(streaming_module.tq, "kv_clear", fake_kv_clear)

    assert actor._refill_to_watermark() == 2

    # Dispatched worker batch carries resolved [4, 2] so AgentLoopWorkerTQ spawns the right session counts.
    assert len(dispatched) == 1
    assert list(dispatched[0]["uid"]) == ["pdefault", "pexplicit"]
    assert list(dispatched[0]["__rollout_n__"]) == [4, 2]

    # TQ prompt tags keep the legacy schema (no rollout_n key) for omitted rows and persist rollout_n only for
    # rows that explicitly specified __rollout_n__.
    assert len(puts) == 1
    assert puts[0]["keys"] == ["pdefault", "pexplicit"]
    assert puts[0]["tags"] == [
        {"is_prompt": True, "status": "pending", "global_steps": 4},
        {"is_prompt": True, "status": "pending", "global_steps": 4, "rollout_n": 2},
    ]
    assert "rollout_n" not in puts[0]["tags"][0]
    assert "__rollout_n__" not in puts[0]["fields"].keys()
    assert actor.prompt_rollout_n["train"] == {"pexplicit": 2}

    # Metadata sync, unfinished_session_count fallback, and group cleanup all handle mixed tags cleanly.
    actor._sync_metadata_from_transfer_queue()
    assert actor.prompt_rollout_n["train"] == {"pexplicit": 2}
    assert actor.unfinished_session_count("train") == 6
    assert actor.unfinished_session_count("train", default_rollout_n=6) == 8

    actor._clear_groups("train", {"pdefault", "pexplicit"})
    assert actor.prompt_rollout_n["train"] == {}
    assert tq_store == {}

    # Sync _refill_exact also preserves the legacy tag for omitted rows when coalescing mixed chunks.
    sync_actor = _sync_stub()
    sync_actor._init_replay_state(
        max_off_policy_threshold=8, max_off_policy_strategy="drop", sampler_kwargs={}, poll_interval=0.01
    )
    sync_actor.trainer_mode = "sync"
    sync_actor.gen_batch_size = 1
    sync_actor.global_steps = 2
    sync_actor.config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"n": 4}}})
    sync_chunks = iter(
        [
            _prompt_chunk("sdefault", rollout_n=None, index=0),
            _prompt_chunk("sexplicit", rollout_n=2, index=1),
        ]
    )
    sync_actor._fetch_one_gen_batch = lambda: next(sync_chunks)
    sync_dispatched = []
    sync_actor.agent_loop_manager = SimpleNamespace(generate_sequences=sync_dispatched.append)

    assert sync_actor._refill_exact(2) == 2
    assert list(sync_dispatched[0]["__rollout_n__"]) == [4, 2]
    assert puts[-1]["tags"] == [
        {"is_prompt": True, "status": "pending", "global_steps": 2},
        {"is_prompt": True, "status": "pending", "global_steps": 2, "rollout_n": 2},
    ]
    assert sync_actor.prompt_rollout_n["train"] == {"sexplicit": 2}


def test_head_of_line_oversized_prompt_still_respects_max_outstanding_groups():
    actor = _async_stub()
    actor.global_steps = 1
    actor.watermark_sessions = 4
    actor.default_rollout_n = 2
    actor.max_outstanding_groups = 2
    replay = _replay_state(finished={"f0", "f1"})
    chunks = iter([_prompt_chunk("big", rollout_n=8, index=0)])
    submitted = []
    _stub_methods(
        actor,
        pending_keys=replay.pending_keys,
        running_keys=replay.running_keys,
        finished_keys=replay.finished_keys,
        failure_keys=replay.failure_keys,
        unfinished_session_count=lambda *_args: 0,
        _fetch_one_gen_batch=lambda: next(chunks),
        _submit_batch_to_rollout=lambda batch, _pid: submitted.append(batch) or len(batch),
    )

    # Pipeline is idle (unfinished=0), but outstanding cap (2/2) is full -> admit nothing without fetching.
    assert actor._refill_to_watermark() == 0
    assert submitted == []

    # Once a finished group is consumed (1/2), idle pipeline admits the oversized prompt (8 > 4).
    replay.finished_keys["train"].remove("f0")
    assert actor._refill_to_watermark() == 1
    assert list(submitted[0]["uid"]) == ["big"]
    assert list(submitted[0]["__rollout_n__"]) == [8]


@pytest.mark.parametrize(
    "bad_rollout_n",
    [
        0,
        -2,
        True,
        1.5,
        "bad",
        torch.tensor([0]),
        torch.tensor([True]),
        torch.tensor([2.0]),
    ],
)
def test_variable_rollout_n_rejects_invalid_values(bad_rollout_n):
    actor = _async_stub()
    actor.global_steps = 1
    actor.watermark_sessions = 8
    actor.default_rollout_n = 2
    actor.max_outstanding_groups = None
    actor.unfinished_session_count = lambda *_args: 0
    actor._fetch_one_gen_batch = lambda: _prompt_chunk("bad", rollout_n=bad_rollout_n, index=0)
    actor._submit_batch_to_rollout = lambda *_args: pytest.fail("invalid prompt must not be submitted")

    with pytest.raises(ValueError, match="rollout_n must be"):
        actor._refill_to_watermark()


def test_async_state_dict_and_checkpoint_persist_staged_prompts(monkeypatch, tmp_path):
    actor = _async_stub()
    actor._init_replay_state(
        max_off_policy_threshold=8, max_off_policy_strategy="drop", sampler_kwargs={}, poll_interval=0.01
    )
    actor.global_steps = 3
    actor.watermark_sessions = 4
    actor.default_rollout_n = 2
    actor.max_outstanding_groups = None
    actor.train_dataloader = SimpleNamespace(state_dict=lambda: {"cursor": 1})
    actor.unfinished_session_count = lambda *_args: 2  # 2 free slots
    actor._fetch_one_gen_batch = lambda: _prompt_chunk("staged-uid", rollout_n=6, index=0)
    actor._submit_batch_to_rollout = lambda *_args: pytest.fail("must stage prompt that does not fit")
    # In-flight prompt_rollout_n is owned by TransferQueue tags, NOT duplicated in sidecar state.
    actor.prompt_rollout_n["train"]["inflight-uid"] = 4

    assert actor._refill_to_watermark() == 0
    assert len(actor._staged_prompts) == 1

    # Direct state_dict / load_state_dict round-trip stores only staged lookahead prompts.
    saved_state = actor.state_dict()
    assert set(saved_state.keys()) == {"staged_prompts"}
    assert [list(item["uid"])[0] for item in saved_state["staged_prompts"]] == ["staged-uid"]

    # Full save_checkpoint / load_checkpoint round-trip preserves raw data.pt and restores staged prompt.
    tq_saves = []
    tq_loads = []
    monkeypatch.setattr(
        streaming_module.tq, "save_checkpoint", lambda path, metadata: tq_saves.append((path, metadata))
    )
    monkeypatch.setattr(streaming_module.tq, "load_checkpoint", tq_loads.append)
    (tmp_path / "transfer_queue").mkdir()
    actor.save_checkpoint(str(tmp_path), global_steps=3)

    # data.pt remains the raw dataloader state for full backward compatibility.
    assert torch.load(tmp_path / "data.pt", weights_only=False) == {"cursor": 1}
    assert (tmp_path / streaming_module._STREAMING_STATE_FILENAME).exists()

    restored = _async_stub()
    restored._init_replay_state(
        max_off_policy_threshold=8, max_off_policy_strategy="drop", sampler_kwargs={}, poll_interval=0.01
    )
    loaded_dl_states = []
    restored.train_dataloader = SimpleNamespace(load_state_dict=loaded_dl_states.append)
    restored._reissue_inflight_prompts = lambda: 0
    restored._ensure_coordinator = lambda: None
    restored._wakeup = SimpleNamespace(set=lambda: None)

    restored.load_checkpoint(str(tmp_path), global_steps=4)

    assert loaded_dl_states == [{"cursor": 1}]
    assert tq_loads == [str(tmp_path / "transfer_queue")]
    assert [list(item["uid"])[0] for item in restored._staged_prompts] == ["staged-uid"]
    # Without TQ entries, prompt_rollout_n stays empty (TQ tags are the single source of truth).
    assert dict(restored.prompt_rollout_n) == {}

    # On resume, staged prompt is admitted first with the resumed global_steps before advancing dataloader.
    restored.watermark_sessions = 4
    restored.default_rollout_n = 2
    restored.max_outstanding_groups = None
    restored.unfinished_session_count = lambda *_args: 0
    restored._fetch_one_gen_batch = lambda: pytest.fail("must drain staged prompt before fetching new prompts")
    dispatched = []
    restored._submit_batch_to_rollout = lambda batch, _pid: dispatched.append(batch) or len(batch)

    assert restored._refill_to_watermark() == 1
    assert list(dispatched[0]["uid"]) == ["staged-uid"]
    assert list(dispatched[0]["__rollout_n__"]) == [6]
    assert int(dispatched[0]["global_steps"]) == 4

    # Saving again with empty _staged_prompts cleans up the sidecar file.
    restored.train_dataloader = SimpleNamespace(state_dict=lambda: {"cursor": 1})
    restored.save_checkpoint(str(tmp_path), global_steps=4)
    assert not (tmp_path / streaming_module._STREAMING_STATE_FILENAME).exists()


def test_load_checkpoint_rejects_skip_replay_with_staged_prompts(monkeypatch, tmp_path):
    actor = _async_stub()
    actor._init_replay_state(
        max_off_policy_threshold=8, max_off_policy_strategy="drop", sampler_kwargs={}, poll_interval=0.01
    )
    actor.train_dataloader = SimpleNamespace(load_state_dict=lambda _state: None)
    torch.save({"cursor": 1}, tmp_path / "data.pt")
    torch.save(
        {"staged_prompts": [_prompt_chunk("staged-uid", rollout_n=4)]},
        tmp_path / streaming_module._STREAMING_STATE_FILENAME,
    )

    fake_skip = SimpleNamespace(is_enabled=lambda: True, configure_async_run=lambda _gs: "replay")
    monkeypatch.setitem(streaming_module.SkipManager.skip_instances, "rollout_tq", fake_skip)
    monkeypatch.setattr(streaming_module.tq, "kv_list", lambda **_k: {"train": {}})

    with pytest.raises(ValueError, match="no staged prompts"):
        actor.load_checkpoint(str(tmp_path), global_steps=1)


def test_variable_rollout_n_splits_multi_row_fetched_batch_and_enforces_caps():
    from tensordict import TensorDict
    from tensordict.tensorclass import NonTensorData, NonTensorStack

    actor = _async_stub()
    actor.global_steps = 2
    actor.watermark_sessions = 5
    actor.default_rollout_n = 2
    actor.max_outstanding_groups = None
    multi_row = TensorDict(
        {
            "uid": NonTensorStack("p0", "p1", "p2", "p3"),
            "raw_prompt": NonTensorStack("q0", "q1", "q2", "q3"),
            "index": torch.tensor([0, 1, 2, 3]),
            "__rollout_n__": torch.tensor([2, 3, 6, 1]),
        },
        batch_size=[4],
    )
    multi_row["tag_meta"] = NonTensorData("shared-meta")
    fetched = [multi_row]
    unfinished = 0
    submitted = []
    actor._fetch_one_gen_batch = lambda: fetched.pop(0)
    actor.unfinished_session_count = lambda *_args: unfinished
    actor._submit_batch_to_rollout = lambda batch, _pid: submitted.append(batch) or len(batch)

    # Pass 1 (5 free slots): splits 4-row batch, admits [p0 (2), p1 (3)] == 5, stages [p2 (6), p3 (1)] in FIFO order.
    assert actor._refill_to_watermark() == 2
    assert list(submitted[-1]["uid"]) == ["p0", "p1"]
    assert list(submitted[-1]["__rollout_n__"]) == [2, 3]
    assert [list(item["uid"])[0] for item in actor._staged_prompts] == ["p2", "p3"]

    # Pass 2 (3 free slots): p2 (6 > 3) does not fit -> admits 0, keeps [p2, p3] staged.
    unfinished = 2
    assert actor._refill_to_watermark() == 0
    assert [list(item["uid"])[0] for item in actor._staged_prompts] == ["p2", "p3"]

    # Pass 3 (idle, max_outstanding_groups=3 with 2 outstanding -> max_groups=1): admits only p2 (6), keeps p3 staged.
    unfinished = 0
    replay = _replay_state(finished={"p0", "p1"})
    actor.pending_keys = replay.pending_keys
    actor.running_keys = replay.running_keys
    actor.finished_keys = replay.finished_keys
    actor.failure_keys = replay.failure_keys
    actor.max_outstanding_groups = 3
    assert actor._refill_to_watermark() == 1
    assert list(submitted[-1]["uid"]) == ["p2"]
    assert list(submitted[-1]["__rollout_n__"]) == [6]
    assert [list(item["uid"])[0] for item in actor._staged_prompts] == ["p3"]

    # Pass 4 (1 free slot, cap lifted): drains final staged prompt p3 (1).
    actor.max_outstanding_groups = None
    unfinished = 4
    assert actor._refill_to_watermark() == 1
    assert list(submitted[-1]["uid"]) == ["p3"]
    assert list(submitted[-1]["__rollout_n__"]) == [1]
    assert len(actor._staged_prompts) == 0


def test_refill_and_load_state_dict_validate_chunk_shapes_and_split_multi_row_staged():
    import numpy as np
    from tensordict import TensorDict
    from tensordict.tensorclass import NonTensorStack

    actor = _async_stub()
    actor._init_replay_state(
        max_off_policy_threshold=8, max_off_policy_strategy="drop", sampler_kwargs={}, poll_interval=0.01
    )
    actor.global_steps = 1
    actor.watermark_sessions = 6
    actor.default_rollout_n = 2
    actor.max_outstanding_groups = None
    actor.unfinished_session_count = lambda *_args: 0

    empty_batch = TensorDict({"index": torch.empty(0, dtype=torch.int64)}, batch_size=[0])
    actor._fetch_one_gen_batch = lambda: empty_batch
    with pytest.raises(ValueError, match="non-empty"):
        actor._refill_to_watermark()

    with pytest.raises(ValueError, match="non-empty"):
        actor.load_state_dict({"staged_prompts": [empty_batch]})

    # Restoring a multi-row staged chunk splits it into single-prompt chunks.
    two_row = TensorDict(
        {
            "uid": NonTensorStack("s0", "s1"),
            "raw_prompt": NonTensorStack("r0", "r1"),
            "index": torch.tensor([0, 1]),
            "__rollout_n__": torch.tensor([2, 4]),
        },
        batch_size=[2],
    )
    actor.load_state_dict({"staged_prompts": [two_row]})
    assert len(actor._staged_prompts) == 2
    assert [list(item["uid"])[0] for item in actor._staged_prompts] == ["s0", "s1"]

    # One-element rows like shape [B, 1] (and [B, 1, 1]) are accepted for numpy arrays and tensors.
    for valid_arr in (
        np.array([[2], [4]]),
        torch.tensor([[2], [4]]),
        torch.tensor([[[2]], [[4]]]),
    ):
        assert streaming_module._extract_batch_rollout_ns({"uid": ["u0", "u1"], "__rollout_n__": valid_arr}) == [2, 4]
    assert streaming_module._extract_batch_rollout_ns(_prompt_chunk("s0", rollout_n=torch.tensor([[2]]))) == [2]

    # 0-D scalars and multi-element rows like shape [2, 2] are rejected with ValueError.
    for bad_arr in (
        np.array(4),
        torch.tensor(4),
        np.array([[2, 3], [4, 5]]),
        torch.tensor([[2, 3], [4, 5]]),
    ):
        with pytest.raises(ValueError, match="must be 1D"):
            streaming_module._extract_batch_rollout_ns({"uid": ["u0", "u1"], "__rollout_n__": bad_arr})

    # Invalid element values inside [B, 1] rows (bools, floats, <= 0) are still rejected.
    for bad_values in (
        np.array([[True], [False]]),
        torch.tensor([[True], [False]]),
        np.array([[2.0], [4.0]]),
        torch.tensor([[2.0], [4.0]]),
        torch.tensor([[0], [4]]),
        torch.tensor([[-1], [4]]),
    ):
        with pytest.raises(ValueError, match="rollout_n must be"):
            streaming_module._extract_batch_rollout_ns({"uid": ["u0", "u1"], "__rollout_n__": bad_values})


def test_eof_with_staged_prompt_drains_staged_before_raising_exhausted():
    async def run():
        actor = _async_stub()
        actor._init_replay_state(
            max_off_policy_threshold=8, max_off_policy_strategy="drop", sampler_kwargs={}, poll_interval=0.01
        )
        actor.global_steps = 2
        actor.watermark_sessions = 4
        actor.default_rollout_n = 2
        actor.max_outstanding_groups = None
        actor.input_exhausted = True
        actor._staged_prompts.append(_prompt_chunk("last-staged", rollout_n=6, index=0))

        # _serve_request must NOT raise DataLoaderExhausted while a prompt is still staged.
        actor.poll_once = lambda *_args: (set(), {}, False)
        future = asyncio.get_running_loop().create_future()
        request = streaming_module._SampleRequest(
            kind=streaming_module._RequestKind.SAMPLE,
            global_steps=2,
            batch_size=1,
            partition_id="train",
            future=future,
        )
        actor._pending_sample = request
        actor._serve_request(request)
        assert not future.done()

        # _refill_to_watermark still drains _staged_prompts even after input_exhausted=True.
        dispatched = []
        actor._submit_batch_to_rollout = lambda batch, _pid: dispatched.append(batch) or len(batch)
        assert actor._refill_to_watermark() == 1
        assert list(dispatched[0]["uid"]) == ["last-staged"]
        assert list(dispatched[0]["__rollout_n__"]) == [6]
        assert len(actor._staged_prompts) == 0
        future.cancel()

    asyncio.run(run())


def test_unfinished_session_count_uses_per_prompt_rollout_n_and_legacy_fallback():
    actor = _async_stub()
    actor._init_replay_state(
        max_off_policy_threshold=8, max_off_policy_strategy="drop", sampler_kwargs={}, poll_interval=0.01
    )
    actor.default_rollout_n = 4
    actor.pending_keys["train"] = {"p8"}
    actor.running_keys["train"] = {"p2", "plegacy"}
    actor.finished_keys["train"] = {"pdone"}
    actor.prompt_rollout_n["train"] = {"p8": 8, "p2": 2, "pdone": 6}
    actor.finished_session_keys["train"] = {"p2_0", "plegacy_0", "plegacy_1", "pdone_0"}
    actor.failure_session_keys["train"] = {"plegacy_2"}

    # p8: 8 - 0 = 8; p2: 2 - 1 = 1; plegacy (default 4): 4 - 3 = 1; pdone (finished): 0 -> total 10.
    assert actor.unfinished_session_count("train") == 10
    assert actor.unfinished_session_count("train", 4) == 10

    # Exceeding a prompt's own rollout_n (2) raises even though default_rollout_n is 4.
    actor.finished_session_keys["train"].update({"p2_1", "p2_2"})
    with pytest.raises(RuntimeError, match="rollout_n=2, completed=3"):
        actor.unfinished_session_count("train", 4)


def test_reissue_heterogeneous_rollout_n_packs_and_skips_completed_groups(monkeypatch):
    from tensordict import TensorDict

    from verl.trainer.ppo.v1 import tq_schema
    from verl.utils.tensor import tensordict_utils as tu

    actor = _async_stub()
    actor._init_replay_state(
        max_off_policy_threshold=8, max_off_policy_strategy="drop", sampler_kwargs={}, poll_interval=0.01
    )
    actor.default_rollout_n = 4
    actor.global_steps = 5
    items = {
        # n=6, 2 completed -> pack with n=6, reissue 4, keep global_steps=2 & rollout_n=6
        "p6": tq_schema.prompt_tag("running", 2, rollout_n=6),
        "p6_0": tq_schema.session_tag("finished", 0),
        "p6_3": tq_schema.session_tag("finished", 3),
        # n=2, 2 completed -> mark finished, do NOT reissue 0 sessions
        "p2done": tq_schema.prompt_tag("running", 2, rollout_n=2),
        "p2done_0": tq_schema.session_tag("finished", 0),
        "p2done_1": tq_schema.session_tag("finished", 1),
        # n=8, 0 completed -> reissue 8, restamp global_steps=5, preserve rollout_n=8
        "p8empty": tq_schema.prompt_tag("pending", 1, rollout_n=8),
        # legacy tag without rollout_n -> fallback to default_rollout_n=4, 1 completed -> reissue 3
        "plegacy": tq_schema.prompt_tag("running", 3),
        "plegacy_1": tq_schema.session_tag("finished", 1),
    }
    batches = []
    actor.agent_loop_manager = SimpleNamespace(generate_sequences=batches.append)
    monkeypatch.setattr(streaming_module.tq, "kv_list", lambda *_a, **_k: {"train": items})

    def get(keys, **kwargs):
        batch = TensorDict({"index": torch.arange(len(keys))}, batch_size=[len(keys)])
        tu.assign_non_tensor_stack(batch, "uid", keys)
        return batch

    def put(keys, tags, **kwargs):
        items.update(zip(keys, tags, strict=True))

    monkeypatch.setattr(streaming_module.tq, "kv_batch_get", get)
    monkeypatch.setattr(streaming_module.tq, "kv_batch_put", put)
    packed = []
    actor._pack_finished_sessions = lambda pid, uid, completed, rollout_n, *_rest: packed.append(
        (uid, completed, rollout_n)
    )

    assert actor._reissue_inflight_prompts() == 3
    assert packed == [("p6", [0, 3], 6), ("p8empty", [], 8), ("plegacy", [1], 4)]
    assert len(batches) == 1
    assert list(batches[0]["uid"]) == ["p6", "p8empty", "plegacy"]
    assert list(batches[0]["__rollout_n__"]) == [4, 8, 3]
    assert items["p6"] == {"is_prompt": True, "status": "pending", "global_steps": 2, "rollout_n": 6}
    assert items["p2done"] == {"is_prompt": True, "status": "finished", "global_steps": 2, "rollout_n": 2}
    assert items["p8empty"] == {"is_prompt": True, "status": "pending", "global_steps": 5, "rollout_n": 8}
    assert items["plegacy"] == {"is_prompt": True, "status": "pending", "global_steps": 3}
    assert actor.prompt_rollout_n["train"] == {"p6": 6, "p2done": 2, "p8empty": 8}


def test_reissue_rejects_completed_sessions_exceeding_per_prompt_rollout_n(monkeypatch):
    from verl.trainer.ppo.v1 import tq_schema

    actor = _async_stub()
    actor.default_rollout_n = 8
    actor.global_steps = 4
    actor.agent_loop_manager = SimpleNamespace(generate_sequences=lambda _b: None)
    items = {
        "p0": tq_schema.prompt_tag("running", 1, rollout_n=2),
        "p0_0": tq_schema.session_tag("finished", 0),
        "p0_1": tq_schema.session_tag("finished", 1),
        "p0_2": tq_schema.session_tag("finished", 2),
    }
    monkeypatch.setattr(streaming_module.tq, "kv_list", lambda *_a, **_k: {"train": items})

    with pytest.raises(ValueError, match="exceeding prompt rollout_n=2"):
        actor._reissue_inflight_prompts()
