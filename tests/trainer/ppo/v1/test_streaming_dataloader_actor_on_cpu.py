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
    actor._pending_sample = None
    actor._abandoned_prompt_uids = defaultdict(set)
    return actor


def _mock_partition(monkeypatch, partition, tags):
    def clear(partition_id, keys):
        assert partition_id == partition
        for key in keys:
            del tags[key]

    monkeypatch.setattr(streaming_module.tq, "kv_list", lambda partition_id=None: {partition: tags})
    monkeypatch.setattr(streaming_module.tq, "kv_clear", clear)


async def _start_request(actor, call):
    # Drive polling explicitly so the test controls when the waiting task can resume.
    actor._ensure_coordinator = lambda: None
    actor._wakeup = asyncio.Event()
    task = asyncio.create_task(call)
    await asyncio.wait_for(actor._wakeup.wait(), timeout=1)
    return task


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


def test_session_watermark_refills_complete_prompt_groups():
    actor = _async_stub()
    actor.watermark_sessions = 5
    actor.default_rollout_n = 2
    actor.gen_batch_size = 1
    actor.max_outstanding_groups = None
    _stub_methods(actor, unfinished_session_count=lambda *_args: 1)
    requested = []
    actor._refill_exact = lambda count: requested.append(count) or count

    assert actor._refill_to_watermark() == 2

    assert requested == [2]


@pytest.mark.parametrize(("max_outstanding_groups", "expected"), [(5, 1), (4, 0), (None, 3)])
def test_outstanding_cap_limits_watermark_refill(max_outstanding_groups, expected):
    actor = _async_stub()
    actor.watermark_sessions = 8
    actor.default_rollout_n = 2
    actor.max_outstanding_groups = max_outstanding_groups
    replay = _replay_state(running={"r0"}, finished={"f0", "f1", "f2"})
    _stub_methods(
        actor,
        pending_keys=replay.pending_keys,
        running_keys=replay.running_keys,
        finished_keys=replay.finished_keys,
        failure_keys=replay.failure_keys,
        unfinished_session_count=lambda *_args: 2,
    )
    requested = []
    actor._refill_exact = lambda count: requested.append(count) or count

    assert actor.outstanding_group_count("train") == 4
    assert actor._refill_to_watermark() == expected
    assert requested == ([expected] if expected else [])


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
        task = await _start_request(actor, actor.sample(3, 2))

        actor._coordinator_step()

        assert polls == [(3, "train", 2)]
        assert await task == (["trajectory-0", "trajectory-1"], eviction, 2)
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

        actor._coordinator_step()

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
        task = await _start_request(actor, actor.sample(5, 1, "val"))

        actor._coordinator_step()

        assert polls == [(5, "val", 1)]
        assert refills == []
        assert await task == (["validation-trajectory"], {}, 1)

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
        task = await _start_request(actor, actor.sample(0, 1, "val"))

        actor._coordinator_step()

        assert polls == [(0, "val", 1)]
        assert await task == (["validation-trajectory"], {}, 1)

    asyncio.run(run())


def test_materialize_failure_reaches_sample_caller():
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
        task = await _start_request(actor, actor.sample(1, 1))

        actor._coordinator_step()

        with pytest.raises(RuntimeError, match="materialize failed"):
            await task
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
        task = await _start_request(actor, actor._submit_request(streaming_module._RequestKind.COUNT, 1, "train"))

        actor._coordinator_step()

        assert targets == [0]
        assert await task == (None, {}, 2)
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

        actor._coordinator_step()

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


@pytest.mark.parametrize("partition", ["train", "val"])
def test_cancel_after_readiness_before_sample_resumes(monkeypatch, partition):
    async def run():
        actor = _async_stub()
        actor._init_replay_state(
            max_off_policy_threshold=None, max_off_policy_strategy="drop", sampler_kwargs={}, poll_interval=60
        )
        eviction = {"training/off_policy/evicted_samples": 1}
        actor._pending_metrics.update(eviction)
        actor._submit_batch_to_rollout = lambda *_: 1
        tags = {
            "A": streaming_module.tq_schema.prompt_tag("finished", 4),
            "A_0": streaming_module.tq_schema.session_tag("finished", 0),
            "A_0_0": {"status": "success"},
        }
        _mock_partition(monkeypatch, partition, tags)
        prompts = {"uid": ["A"]} if partition == "val" else None
        task = await _start_request(actor, actor.sample(4, 1, partition, prompts))
        ready = actor._pending_sample.future
        actor._coordinator_step()
        assert ready.done() and not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert actor._pending_metrics == eviction
        if partition == "train":
            assert set(tags) == {"A", "A_0", "A_0_0"}
            retry = await _start_request(actor, actor.sample(4, 1))
            actor._coordinator_step()
            batch, metrics, count = await retry
            assert list(batch.keys) == ["A_0_0"] and count == 1
            assert metrics == eviction and not actor._pending_metrics
            assert set(tags) == {"A_0_0"}
        else:
            actor._coordinator_step()
            assert not tags and not actor._abandoned_prompt_uids

    asyncio.run(run())


@pytest.mark.parametrize("poll_before_retry", [False, True])
def test_cancelled_sample_keeps_group_for_retry(poll_before_retry):
    async def run():
        polled = asyncio.Event()
        ready = set()

        def poll(_step, _partition, target):
            polled.set()
            return ready, {}, len(ready) >= target

        actor = _async_rpc_stub(poll)
        actor.input_exhausted = False
        actor.poll_interval = 60
        actor.materialize_sampleable = lambda *_: [ready.pop()]
        try:
            pending = asyncio.create_task(actor.sample(global_steps=1, batch_size=1))
            await asyncio.wait_for(polled.wait(), timeout=1)
            with pytest.raises(RuntimeError, match="Concurrent sample requests"):
                await asyncio.wait_for(actor.sample(global_steps=1, batch_size=1), timeout=1)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending

            ready.add("prompt")
            if poll_before_retry:
                actor._coordinator_step()
            assert ready == {"prompt"}
            batch, _, _ = await asyncio.wait_for(actor.sample(global_steps=1, batch_size=1), timeout=1)
            assert batch == ["prompt"]
        finally:
            actor.shutdown()

    asyncio.run(run())


def test_cancelled_sample_respects_outstanding_group_cap(monkeypatch):
    async def run():
        actor = _async_stub()
        actor._init_replay_state(
            max_off_policy_threshold=None, max_off_policy_strategy="drop", sampler_kwargs={}, poll_interval=60
        )
        actor._train_state_ready = True
        actor.default_rollout_n = 1
        actor.watermark_sessions = actor.max_outstanding_groups = 2
        prompts = {}
        monkeypatch.setattr(streaming_module.tq, "kv_list", lambda: {"train": prompts})
        submitted = asyncio.Event()

        def refill(count):
            for _ in range(count):
                prompts[f"p{len(prompts)}"] = streaming_module.tq_schema.prompt_tag("pending", 1)
            submitted.set()
            return count

        actor._refill_exact = refill
        pending = asyncio.create_task(actor.sample(global_steps=1, batch_size=1))
        try:
            await asyncio.wait_for(submitted.wait(), timeout=1)
            assert len(prompts) == actor.max_outstanding_groups
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            actor._coordinator_step()
            assert len(prompts) == actor.max_outstanding_groups
        finally:
            actor.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("poll_before_retry", [False, True])
def test_cancelled_validation_sample_drops_leftovers_and_waits_for_new_uids(poll_before_retry):
    async def run():
        polled = asyncio.Event()
        ready = set()
        cleared = []
        dispatched = []

        def poll(_step, _partition, target):
            polled.set()
            return set(ready), {}, len(ready) >= target

        actor = _async_rpc_stub(poll)
        actor.input_exhausted = False
        actor.poll_interval = 60
        actor._submit_batch_to_rollout = lambda batch, pid: dispatched.append((pid, list(batch["uid"]))) or len(batch)

        def clear_groups(pid, uids):
            cleared.append((pid, set(uids)))
            ready.difference_update(uids)

        actor._clear_groups = clear_groups

        def materialize(_step, _pid, sampleable, batch_size):
            selected = sorted(sampleable)[:batch_size]
            ready.difference_update(selected)
            return selected

        actor.materialize_sampleable = materialize
        try:
            first = asyncio.create_task(
                actor.sample(global_steps=4, batch_size=1, partition_id="val", prompts={"uid": ["A"]})
            )
            await asyncio.wait_for(polled.wait(), timeout=1)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first

            ready.add("A")
            if poll_before_retry:
                actor._coordinator_step()

            second = asyncio.create_task(
                actor.sample(global_steps=4, batch_size=1, partition_id="val", prompts={"uid": ["B"]})
            )
            await asyncio.sleep(0)
            actor._coordinator_step()
            assert cleared == [("val", {"A"})]
            assert not second.done()

            ready.add("B")
            actor._coordinator_step()
            batch, _, count = await asyncio.wait_for(second, timeout=1)
            assert batch == ["B"]
            assert count == 1
            assert dispatched == [("val", ["A"]), ("val", ["B"])]
        finally:
            actor.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("poll_before_retry", [False, True])
@pytest.mark.parametrize("retry_uids", [["A"], ["A", "B"]])
def test_cancelled_validation_rejects_overlapping_uids(poll_before_retry, retry_uids):
    async def run():
        polled = asyncio.Event()

        def poll(*_):
            polled.set()
            return set(), {}, False

        actor = _async_rpc_stub(poll)
        actor.poll_interval = 60
        dispatched = []
        actor._submit_batch_to_rollout = lambda batch, pid: dispatched.extend(batch["uid"])
        try:
            first = asyncio.create_task(actor.sample(4, 1, "val", prompts={"uid": ["A"]}))
            await asyncio.wait_for(polled.wait(), timeout=1)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            if poll_before_retry:
                actor._coordinator_step()

            with pytest.raises(RuntimeError, match="fresh UIDs"):
                await asyncio.wait_for(actor.sample(5, len(retry_uids), "val", prompts={"uid": retry_uids}), timeout=1)
            assert dispatched == ["A"]
            assert actor._abandoned_prompt_uids == {"val": {"A"}}
            assert actor._pending_sample is None
            assert actor.global_steps == 4
        finally:
            actor.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("size,uids", [(1, ["A", "B"]), (2, ["A"]), (2, ["A", "A"]), (1, ["A", "A"]), (0, [])])
def test_validation_requires_one_distinct_uid_per_group(size, uids):
    async def run():
        actor = _async_rpc_stub(lambda *_: pytest.fail("invalid validation batch was polled"))
        actor._submit_batch_to_rollout = lambda *_: pytest.fail("invalid validation batch was dispatched")
        try:
            with pytest.raises(ValueError, match="batch_size.*distinct UIDs"):
                await actor.sample(4, size, "val", prompts={"uid": uids})
            assert actor._pending_sample is None
            assert not actor._validation_active
            assert actor.global_steps == 0
        finally:
            actor.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("train_ready", [False, True])
def test_idle_validation_cleans_late_groups_without_train_refill(monkeypatch, train_ready):
    actor = _async_stub()
    actor._init_replay_state(
        max_off_policy_threshold=None, max_off_policy_strategy="drop", sampler_kwargs={}, poll_interval=60
    )
    actor._train_state_ready = train_ready
    actor._validation_active = True
    actor._abandoned_prompt_uids["val"].update({"A", "B"})
    actor._refill_to_watermark = lambda: pytest.fail("validation must not refill train")
    tags = {
        "A": streaming_module.tq_schema.prompt_tag("finished", 4),
        "A_0": streaming_module.tq_schema.session_tag("finished", 0),
        "A_0_0": {"status": "success"},
        "B": streaming_module.tq_schema.prompt_tag("running", 4),
    }
    _mock_partition(monkeypatch, "val", tags)
    actor._coordinator_step()
    assert set(tags) == {"B"}
    tags["B"] = streaming_module.tq_schema.prompt_tag("failure", 4)
    actor._coordinator_step()
    assert not tags
    assert not actor._abandoned_prompt_uids


def test_wait_strategy_ignores_only_abandoned_inflight_prompts():
    actor = _async_stub()
    actor._init_replay_state(
        max_off_policy_threshold=2, max_off_policy_strategy="wait", sampler_kwargs={}, poll_interval=60
    )
    actor.running_keys["val"].add("old")
    actor.prompt_global_steps["val"]["old"] = 4
    assert not actor._has_enough_samples(6, "val", 1, {"fresh"})
    actor._abandoned_prompt_uids["val"].add("old")
    assert actor._has_enough_samples(6, "val", 1, {"fresh"})


@pytest.mark.parametrize("kind", [streaming_module._RequestKind.SAMPLE, streaming_module._RequestKind.WAIT])
def test_abandoned_group_cannot_satisfy_train_request(kind):
    async def run():
        ready = {"abandoned"}
        actor = _async_rpc_stub(lambda *_: (ready.copy(), {}, True))
        actor._abandoned_prompt_uids["train"].add("abandoned")
        actor._clear_groups = lambda _pid, uids: ready.difference_update(uids)
        actor.materialize_sampleable = lambda _step, _pid, uids, _size: list(uids)
        task = await _start_request(actor, actor._submit_request(kind, 4, "train", batch_size=1, target_count=1))

        actor._coordinator_step()
        assert not ready
        assert not task.done()
        ready.add("fresh")
        actor._coordinator_step()
        assert await task == (["fresh"] if kind is streaming_module._RequestKind.SAMPLE else None, {}, 1)

    asyncio.run(run())


def test_explicit_train_request_accepts_replacement_after_eviction():
    async def run():
        eviction = {"training/filter_groups/evicted_samples": 1}
        polls = iter([(set(), eviction, False), ({"replacement"}, {}, True)])
        actor = _async_rpc_stub(lambda *_: next(polls))
        actor._submit_batch_to_rollout = lambda batch, _pid: len(batch["uid"])
        actor.materialize_sampleable = lambda _step, _pid, uids, _size: list(uids)
        try:
            result = await asyncio.wait_for(actor.sample(4, 1, prompts={"uid": ["filtered"]}), timeout=1)
            assert result == (["replacement"], eviction, 1)
        finally:
            actor.shutdown()

    asyncio.run(run())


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
    actor._abandoned_prompt_uids["val"].add("old")
    loaded_states = []
    tq_loads = []
    actor.train_dataloader = SimpleNamespace(load_state_dict=loaded_states.append)
    monkeypatch.setattr(streaming_module.tq, "load_checkpoint", tq_loads.append)
    monkeypatch.setattr(streaming_module.tq, "kv_list", lambda partition_id: {})
    actor._reissue_inflight_prompts = lambda: 0
    actor._refill_to_watermark = lambda: pytest.fail("restore must leave watermark refill to the coordinator")
    actor._ensure_coordinator = lambda: None
    actor._wakeup = SimpleNamespace(set=lambda: None)
    torch.save({"cursor": 5}, tmp_path / "data.pt")
    (tmp_path / "transfer_queue").mkdir()

    metrics = actor.load_checkpoint(str(tmp_path), global_steps=5)

    assert loaded_states == [{"cursor": 5}]
    assert tq_loads == [str(tmp_path / "transfer_queue")]
    assert not actor._abandoned_prompt_uids
    assert actor.global_steps == 5
    assert actor._train_state_ready is True
    assert metrics == {"streaming_dataloader/reissued_groups": 0.0}


def test_restored_validation_groups_do_not_block_wait(monkeypatch, tmp_path):
    actor = _async_stub()
    actor._init_replay_state(
        max_off_policy_threshold=2, max_off_policy_strategy="wait", sampler_kwargs={}, poll_interval=60
    )
    actor._load_dataloader_state = lambda *_a, **_kw: None
    actor._ensure_coordinator = lambda: None
    actor._reissue_inflight_prompts = lambda: 0
    (tmp_path / "transfer_queue").mkdir()
    tags = {}

    def restore(_path):
        tags.update(
            {
                "A": streaming_module.tq_schema.prompt_tag("running", 4),
                "A_0": streaming_module.tq_schema.session_tag("running", 0),
                "A_0_0": {"status": "success"},
                "B": streaming_module.tq_schema.prompt_tag("pending", 4),
                "consumed_0_0": {"status": "success"},
            }
        )

    monkeypatch.setattr(streaming_module.tq, "load_checkpoint", restore)
    _mock_partition(monkeypatch, "val", tags)
    actor.load_checkpoint(str(tmp_path), global_steps=6)
    tags["C"] = streaming_module.tq_schema.prompt_tag("finished", 6)
    sampleable, _, ready = actor.poll_once(6, "val", 1)
    assert ready and sampleable == {"C"}
    assert set(tags) == {"consumed_0_0", "C"}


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
    actor._abandoned_prompt_uids["val"].add("pending")
    actor._reissue_inflight_prompts = lambda: 0
    actor._ensure_coordinator = lambda: None
    actor._wakeup = SimpleNamespace(set=lambda: None)

    actor.load_checkpoint(None, global_steps=1)

    assert actor.input_exhausted is False
    assert actor._dapo_classification_cache == {}
    assert actor._pending_metrics == {}
    assert actor._abandoned_prompt_uids == {"val": {"pending"}}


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
