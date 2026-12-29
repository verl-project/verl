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
"""CPU tests for slack-ordered refill (``refill_order=slack``) in the V1 separate_async sampler."""

import asyncio
import math
from collections import Counter

import numpy as np
import pytest
from omegaconf import OmegaConf

from verl.trainer.ppo.v1.streaming_dataloader import (
    DataLoaderExhausted,
    StreamingDataloader,
    StreamingDataloaderAsync,
    _RequestKind,
    _SampleRequest,
    _SlackScheduler,
)
from verl.utils.tensor import tensordict_utils as tu

NOTHING = set()


def _scheduler(**kwargs) -> _SlackScheduler:
    """Scheduler that has seen 30 s steps whose batch is taken 20 s after the step starts."""
    scheduler = _SlackScheduler(threshold=4, **kwargs)
    scheduler.observe(1, 0.0, NOTHING, NOTHING, NOTHING)
    scheduler.trained([], 20.0)
    scheduler.observe(2, 30.0, NOTHING, NOTHING, NOTHING)
    scheduler.trained([], 50.0)
    scheduler.observe(3, 60.0, NOTHING, NOTHING, NOTHING)
    return scheduler


def _add(scheduler, *candidates) -> None:
    """Buffer ``(uid, task)`` pairs; the uid doubles as the prompt."""
    for uid, task in candidates:
        scheduler.add(uid, task, uid)


def _took(scheduler, task: str, *durations: float) -> None:
    """Record groups of ``task`` that took ``durations`` seconds from dispatch to completion."""
    for index, seconds in enumerate(durations):
        uid = f"{task}-done-{len(scheduler.needs[task])}-{index}"
        scheduler.running[uid] = (task, scheduler.tick - seconds)
        scheduler.observe(scheduler.step, scheduler.tick, {uid}, NOTHING, NOTHING)


def test_without_history_refill_is_first_in_first_out():
    scheduler = _SlackScheduler(threshold=4)
    _add(scheduler, ("a", "long"), ("b", "long"), ("c", "long"))
    assert scheduler.budget(1.0) == math.inf
    assert scheduler.choose(2, 1.0) == ["a", "b"]
    assert scheduler.fitting == {}
    assert scheduler.choose(2, 1.0) == ["c"]


def test_budget_is_time_left_until_the_last_trainable_batch_is_taken():
    scheduler = _scheduler()
    assert scheduler.budget(60.0) == 3 * 30.0 + 20.0
    assert scheduler.budget(75.0) == 3 * 30.0 + 20.0 - 15.0


def test_only_the_first_batch_of_a_step_is_timed():
    scheduler = _scheduler()
    scheduler.trained([], 70.0)
    scheduler.trained([], 85.0)
    assert list(scheduler.gather_seconds) == [20.0, 20.0, 10.0]


def test_need_is_a_quantile_of_how_long_recent_groups_of_the_task_took():
    scheduler = _scheduler(quantile=0.5, window=3)
    _took(scheduler, "short", 1000.0, 10.0, 20.0, 30.0)
    assert scheduler.need("short") == 20.0
    assert scheduler.need("unseen") == 0.0


def test_dispatched_group_is_timed_until_it_finishes():
    scheduler = _scheduler()
    _add(scheduler, ("a", "long"))
    assert scheduler.choose(1, 62.0) == ["a"]
    scheduler.observe(3, 80.0, NOTHING, NOTHING, NOTHING)
    scheduler.observe(4, 95.0, {"a", "not dispatched here"}, NOTHING, NOTHING)
    assert list(scheduler.needs["long"]) == [33.0]
    assert scheduler.running == {}


def test_least_slack_goes_first_when_everything_fits():
    scheduler = _scheduler()
    _took(scheduler, "long", 100.0)
    _took(scheduler, "short", 10.0)
    _add(scheduler, ("s1", "short"), ("l1", "long"), ("s2", "short"))
    assert scheduler.choose(2, 60.0) == ["l1", "s1"]
    assert scheduler.fitting == {"l1": "long", "s1": "short"}


def test_group_that_no_longer_fits_waits_and_keeps_a_slot_free():
    scheduler = _scheduler()
    _took(scheduler, "long", 100.0)
    _took(scheduler, "short", 10.0)
    _add(scheduler, ("l1", "long"), ("s1", "short"), ("s2", "short"))
    # 15 s into the step the budget is 95 s, less than the long task needs.
    assert scheduler.choose(2, 75.0) == ["s1"]
    assert scheduler.choose(1, 75.0) == []


def test_waiting_group_is_dispatched_first_right_after_the_next_step_starts():
    scheduler = _scheduler()
    _took(scheduler, "long", 130.0)
    _took(scheduler, "short", 10.0)
    _add(scheduler, ("l1", "long"))
    assert scheduler.choose(1, 75.0) == []
    scheduler.observe(4, 90.0, NOTHING, NOTHING, NOTHING)
    _add(scheduler, ("s1", "short"))
    # The long task needs more than a full budget, so it never fits; it still goes at the step start.
    assert scheduler.choose(2, 91.0) == ["l1", "s1"]
    assert scheduler.fitting == {"s1": "short"}


def test_waiting_group_that_missed_the_step_start_waits_for_the_next_one():
    scheduler = _scheduler(tick_fraction=1 / 6)
    _took(scheduler, "long", 130.0)
    _add(scheduler, ("l1", "long"))
    scheduler.observe(4, 90.0, NOTHING, NOTHING, NOTHING)
    assert scheduler.choose(1, 96.0) == []
    scheduler.observe(5, 120.0, NOTHING, NOTHING, NOTHING)
    assert scheduler.choose(1, 121.0) == ["l1"]


def test_group_buffered_in_the_current_step_is_not_forced_out_at_its_start():
    scheduler = _scheduler()
    _took(scheduler, "long", 130.0)
    _add(scheduler, ("l1", "long"))
    assert scheduler.choose(1, 61.0) == []


def test_task_margin_grows_on_a_miss_and_shrinks_on_hits_towards_the_target_miss_rate():
    scheduler = _scheduler(miss_target=0.1, margin_fraction=9.0 / 110.0)
    scheduler.fitting = {f"g{index}": "code" for index in range(11)}
    scheduler.observe(3, 61.0, NOTHING, {"g0", "not fitting"}, NOTHING)
    assert scheduler.margins["code"] == pytest.approx(9.0)
    scheduler.trained([f"g{index}" for index in range(1, 10)], 62.0)
    assert scheduler.margins["code"] == pytest.approx(0.0, abs=1e-9)
    scheduler.trained(["g10", "not fitting"], 63.0)
    assert scheduler.margins["code"] == 0.0
    assert scheduler.fitting == {}


def test_task_margin_counts_against_fitting():
    scheduler = _scheduler(margin_fraction=5.0 / 110.0)
    _took(scheduler, "code", 100.0)
    scheduler.fitting = {"m1": "code", "m2": "code", "m3": "code"}
    scheduler.observe(3, 60.0, NOTHING, {"m1", "m2", "m3"}, NOTHING)
    _add(scheduler, ("c1", "code"))
    # budget 110, need 100, margin 15
    assert scheduler.choose(1, 60.0) == []


def test_groups_that_leave_without_being_trained_or_stale_are_forgotten():
    scheduler = _scheduler()
    scheduler.running = {"failed": ("code", 0.0)}
    scheduler.fitting = {"failed": "code", "filtered": "code"}
    scheduler.observe(3, 61.0, NOTHING, NOTHING, {"failed", "filtered", "unknown"})
    assert scheduler.running == {} and scheduler.fitting == {}
    assert scheduler.margins["code"] == 0.0 and not scheduler.needs["code"]


def _prompt(index: int, **extra):
    fields = {"raw_prompt": [[{"role": "user", "content": "q"}]], "uid": [f"u{index}"], **extra}
    return tu.get_tensordict({key: np.array(value, dtype=object) for key, value in fields.items()})


def _buffered(sampler) -> list[str]:
    return [uid for uid, _, _, _ in sampler._slack_scheduler.candidates]


def _sampler(prompts=10, lookahead=3, exhaust=False) -> StreamingDataloaderAsync:
    """Async sampler with slack refill whose source yields ``prompts`` prompts and records submissions."""
    sampler = object.__new__(StreamingDataloaderAsync)
    sampler.trainer_mode = "separate_async"
    sampler.global_steps = 1
    sampler._init_replay_state(
        max_off_policy_threshold=4,
        max_off_policy_strategy="drop",
        sampler_kwargs={},
        filter_groups_metric=None,
        poll_interval=0.05,
    )
    sampler._slack_scheduler = _SlackScheduler(threshold=4)
    sampler.refill_lookahead = lookahead
    source = iter(_prompt(index, data_source=["short"]) for index in range(prompts))

    def fetch():
        try:
            return next(source)
        except StopIteration:
            assert exhaust, "the test source ran dry"
            sampler.input_exhausted = True
            raise DataLoaderExhausted from None

    sampler._fetch_one_gen_batch = fetch
    sampler.submitted = []
    sampler._submit_batch_to_rollout = lambda batch, partition_id: sampler.submitted.append(batch) or len(batch)
    return sampler


def test_sampler_submits_the_chosen_prompts_and_keeps_the_rest_buffered():
    sampler = _sampler()
    assert sampler._refill_exact(2) == 2
    assert list(sampler.submitted[0]["uid"]) == ["u0", "u1"]
    assert sampler.submitted[0]["global_steps"] == 1
    assert _buffered(sampler) == ["u2"]
    assert set(sampler._slack_scheduler.running) == {"u0", "u1"}

    sampler.global_steps = 2
    assert sampler._refill_exact(1) == 1
    assert list(sampler.submitted[1]["uid"]) == ["u2"]
    assert sampler.submitted[1]["global_steps"] == 2
    assert _buffered(sampler) == ["u3", "u4"]


def test_sampler_schedules_by_data_source_and_treats_its_absence_as_one_task():
    sampler = _sampler(prompts=0)
    sampler._buffer_prompt(_prompt(0, data_source=["math"]))
    sampler._buffer_prompt(_prompt(1))
    assert [(uid, task) for uid, task, _, _ in sampler._slack_scheduler.candidates] == [("u0", "math"), ("u1", "")]


def test_sampler_without_slack_refill_keeps_the_default_refill(monkeypatch):
    sampler = _sampler()
    sampler._slack_scheduler = None
    monkeypatch.setattr(StreamingDataloader, "_refill_exact", lambda self, num_prompts: ("default", num_prompts))
    assert sampler._refill_exact(2) == ("default", 2)
    assert not sampler._has_buffered_prompts()


def test_sampler_dispatches_buffered_prompts_after_the_source_is_exhausted():
    sampler = _sampler(prompts=3, lookahead=3, exhaust=True)
    sampler.watermark_sessions, sampler.default_rollout_n, sampler.max_outstanding_groups = 8, 1, None
    assert sampler._refill_exact(1) == 1
    assert _buffered(sampler) == ["u1", "u2"]
    # Topping the buffer up drains the source; the two buffered prompts still have to go out.
    assert sampler._refill_to_watermark() == 2
    assert sampler.input_exhausted
    assert not sampler._has_buffered_prompts()
    assert sampler._refill_to_watermark() == 0
    with pytest.raises(DataLoaderExhausted):
        sampler._refill_exact(1)


@pytest.mark.parametrize("buffered", [True, False])
def test_drained_source_ends_training_only_once_the_buffer_is_empty(monkeypatch, buffered):
    sampler = _sampler(prompts=0)
    if buffered:
        sampler._buffer_prompt(_prompt(9))
    sampler.input_exhausted = True
    monkeypatch.setattr(StreamingDataloaderAsync, "poll_once", lambda *args: (set(), {}, False))
    monkeypatch.setattr(StreamingDataloaderAsync, "_clear_groups", lambda *args: None)
    loop = asyncio.new_event_loop()
    request = _SampleRequest(
        kind=_RequestKind.SAMPLE, global_steps=1, partition_id="train", future=loop.create_future(), batch_size=1
    )
    sampler._pending_sample = request

    sampler._serve_request(request)
    if buffered:
        assert not request.future.done()
    else:
        assert isinstance(request.future.exception(), DataLoaderExhausted)
    loop.close()


def test_sampler_feeds_polls_and_trained_batches_to_the_scheduler(monkeypatch):
    monkeypatch.setattr(StreamingDataloader, "_evict_terminal_groups", lambda *args: (set(), 0, 0, {}))
    monkeypatch.setattr(
        StreamingDataloader, "_select_prompt_uids", lambda self, partition, keys, n: (sorted(keys)[:n], {}, {"a": 3})
    )
    monkeypatch.setattr(StreamingDataloader, "_materialize_batch", lambda self, partition, uids, snapshot: uids)
    sampler = _sampler()
    scheduler = sampler._slack_scheduler = _scheduler(margin_fraction=9.0 / 110.0, miss_target=0.1)
    scheduler.fitting = {"a": "code", "b": "code", "c": "code"}
    scheduler.running = {"d": ("code", 0.0), "e": ("code", 0.0)}
    sampler.finished_keys["train"] = {"d"}
    sampler.failure_keys["train"] = {"e"}

    sampler._evict_terminal_groups(4, "train", ({"b"}, {"c"}, set(), Counter()))
    assert scheduler.step == 4
    assert scheduler.margins["code"] == pytest.approx(9.0)
    assert len(scheduler.needs["code"]) == 1
    assert scheduler.running == {}
    assert scheduler.fitting == {"a": "code"}

    sampler._evict_terminal_groups(9, "val", (set(), set(), set(), Counter()))
    assert scheduler.step == 4

    assert sampler.materialize_sampleable(4, "train", {"a"}, 1) == ["a"]
    assert scheduler.margins["code"] == pytest.approx(8.0)
    assert scheduler.fitting == {}
    assert len(scheduler.gather_seconds) == 3


def test_refill_buffer_survives_a_checkpoint(tmp_path):
    sampler = _sampler()
    sampler._refill_exact(1)
    assert _buffered(sampler) == ["u1", "u2"]
    sampler._save_refill_buffer(str(tmp_path))

    restored = _sampler(prompts=0, exhaust=True)
    restored._load_refill_buffer(str(tmp_path))
    assert _buffered(restored) == ["u1", "u2"]
    assert restored._refill_exact(2) == 2
    assert list(restored.submitted[0]["uid"]) == ["u1", "u2"]
    assert list(restored.submitted[0]["data_source"]) == ["short", "short"]


def test_loading_a_checkpoint_replaces_what_was_buffered(tmp_path):
    sampler = _sampler(prompts=0)
    sampler._buffer_prompt(_prompt(99))
    sampler._load_refill_buffer(None)
    assert not sampler._has_buffered_prompts()

    sampler._buffer_prompt(_prompt(99))
    # A checkpoint written with refill_order=fifo has no buffer file.
    sampler._load_refill_buffer(str(tmp_path))
    assert not sampler._has_buffered_prompts()


def _policy_sampler(mode_cfg: dict, *, threshold=4, strategy="drop", trainer_mode="separate_async"):
    sampler = object.__new__(StreamingDataloaderAsync)
    sampler.trainer_mode = trainer_mode
    sampler._init_replay_state(
        max_off_policy_threshold=threshold,
        max_off_policy_strategy=strategy,
        sampler_kwargs={},
        filter_groups_metric=None,
        poll_interval=0.05,
    )
    sampler.config = OmegaConf.create(
        {
            "trainer": {"v1": {trainer_mode: {"watermark_batches": 2, **mode_cfg}}},
            "data": {"train_batch_size": 8},
            "actor_rollout_ref": {"rollout": {"n": 4}},
        }
    )
    return sampler


def test_refill_order_defaults_to_fifo():
    sampler = _policy_sampler({})
    sampler._init_refill_policy()
    assert sampler._slack_scheduler is None


def test_slack_refill_order_builds_a_scheduler_with_a_lookahead_in_prompts():
    sampler = _policy_sampler({"refill_order": "slack", "refill_lookahead_batches": 1.5})
    sampler._init_refill_policy()
    assert isinstance(sampler._slack_scheduler, _SlackScheduler)
    assert sampler._slack_scheduler.threshold == 4
    assert sampler.refill_lookahead == 12


@pytest.mark.parametrize("overrides", [{"threshold": None}, {"strategy": "wait"}])
def test_slack_refill_order_requires_a_threshold_and_the_drop_strategy(overrides):
    sampler = _policy_sampler({"refill_order": "slack"}, **overrides)
    with pytest.raises(ValueError, match="requires max_off_policy_threshold and max_off_policy_strategy=drop"):
        sampler._init_refill_policy()


def test_unknown_refill_order_is_rejected():
    sampler = _policy_sampler({"refill_order": "random"})
    with pytest.raises(ValueError, match="refill_order must be"):
        sampler._init_refill_policy()


def test_refill_order_applies_to_separate_async_only():
    sampler = _policy_sampler({"refill_order": "slack"}, trainer_mode="colocate_async")
    sampler._init_refill_policy()
    assert sampler._slack_scheduler is None
