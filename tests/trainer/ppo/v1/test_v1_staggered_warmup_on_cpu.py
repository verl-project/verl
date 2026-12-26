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
"""CPU tests for the opt-in staggered initial warm-up dispatch in StreamingDataloaderAsync.

``VERL_INITIAL_DISPATCH_FIRST_STAGGER_S`` / ``VERL_INITIAL_DISPATCH_STAGGER_S`` pace the initial
watermark fill one training batch at a time before steady-state refill takes over. Both default to 0
(disabled) and must leave the dispatch path untouched when unset.
"""

import asyncio
from collections import defaultdict

import pytest
from omegaconf import OmegaConf

import verl.trainer.ppo.v1.streaming_dataloader as streaming_module
from verl.trainer.ppo.v1.streaming_dataloader import (
    StreamingDataloaderAsync,
    _RequestKind,
    _SampleRequest,
)
from verl.utils.dataset.dataloader import DataLoaderExhausted

_ENV_KNOBS = ("VERL_INITIAL_DISPATCH_FIRST_STAGGER_S", "VERL_INITIAL_DISPATCH_STAGGER_S")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in _ENV_KNOBS:
        monkeypatch.delenv(name, raising=False)


class FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr(streaming_module.time, "monotonic", fake.monotonic)
    return fake


def _async_actor(
    *,
    train_batch_size: int = 4,
    watermark_batches: float = 3.0,
    rollout_n: int = 2,
    gen_batch_size: int = 1,
    poll_interval: float = 2.0,
    initial_inflight_groups: int = 0,
):
    actor = object.__new__(StreamingDataloaderAsync)
    actor.config = OmegaConf.create(
        {
            "data": {"train_batch_size": train_batch_size},
            "actor_rollout_ref": {"rollout": {"n": rollout_n}},
            "trainer": {"v1": {"trainer_mode": "separate_async"}},
        }
    )
    actor.trainer_mode = "separate_async"
    actor.global_steps = 1
    actor.train_batch_size = train_batch_size
    actor.gen_batch_size = gen_batch_size
    actor.default_rollout_n = rollout_n
    actor.watermark_sessions = round(watermark_batches * train_batch_size * rollout_n)
    actor.max_outstanding_groups = None
    actor.poll_interval = poll_interval
    actor.input_exhausted = False
    actor._train_state_ready = True
    actor._validation_active = False
    actor._pending_metrics = {}
    actor._pending_sample = None
    actor._wakeup = asyncio.Event()
    actor.pending_keys = defaultdict(set)
    actor.running_keys = defaultdict(set)
    actor.finished_keys = defaultdict(set)
    actor.failure_keys = defaultdict(set)
    actor.running_session_keys = defaultdict(set)
    actor.finished_session_keys = defaultdict(set)
    actor.failure_session_keys = defaultdict(set)

    actor.inflight_groups = initial_inflight_groups
    actor.submitted = []

    def refill_exact(count: int) -> int:
        actor.submitted.append((count, streaming_module.time.monotonic()))
        actor.inflight_groups += count
        return count

    actor._refill_exact = refill_exact
    actor.unfinished_session_count = lambda _pid, n: actor.inflight_groups * n
    actor._reset_initial_dispatch_stagger()
    return actor


def test_no_stagger_submits_whole_watermark_in_one_call(clock):
    actor = _async_actor(train_batch_size=4, watermark_batches=3)
    assert actor._initial_stagger_active is False
    assert actor._next_poll_timeout() == pytest.approx(2.0)

    assert actor._refill_to_watermark() == 12
    assert actor.submitted == [(12, 1000.0)]
    assert actor._initial_stagger_next_time is None


def test_stagger_releases_one_batch_at_a_time(monkeypatch, clock):
    monkeypatch.setenv("VERL_INITIAL_DISPATCH_FIRST_STAGGER_S", "175")
    monkeypatch.setenv("VERL_INITIAL_DISPATCH_STAGGER_S", "75")
    actor = _async_actor(train_batch_size=4, watermark_batches=4)

    # Batch 1 goes out immediately.
    assert actor._refill_to_watermark() == 4
    assert actor._initial_stagger_active is True

    # Held before first_stagger elapses.
    clock.advance(100.0)
    assert actor._refill_to_watermark() == 0
    clock.advance(74.0)
    assert actor._refill_to_watermark() == 0

    # Batch 2 releases at t=175s.
    clock.advance(1.0)
    assert actor._refill_to_watermark() == 4

    # Batch 3 releases at t=250s.
    clock.advance(74.0)
    assert actor._refill_to_watermark() == 0
    clock.advance(1.0)
    assert actor._refill_to_watermark() == 4

    # Batch 4 releases at t=325s and completes initial stagger once watermark is reached.
    clock.advance(75.0)
    assert actor._refill_to_watermark() == 4
    assert actor._initial_stagger_active is False
    assert actor._initial_stagger_next_time is None

    assert [n for n, _ in actor.submitted] == [4, 4, 4, 4]
    assert [t - 1000.0 for _, t in actor.submitted] == [0.0, 175.0, 250.0, 325.0]


def test_first_stagger_defaults_to_stagger(monkeypatch, clock):
    monkeypatch.setenv("VERL_INITIAL_DISPATCH_STAGGER_S", "30")
    actor = _async_actor(train_batch_size=4, watermark_batches=3)

    assert actor._refill_to_watermark() == 4
    clock.advance(30.0)
    assert actor._refill_to_watermark() == 4
    clock.advance(30.0)
    assert actor._refill_to_watermark() == 4
    assert actor._initial_stagger_active is False

    assert [n for n, _ in actor.submitted] == [4, 4, 4]
    assert [t - 1000.0 for _, t in actor.submitted] == [0.0, 30.0, 60.0]


def test_first_stagger_only_releases_rest_together(monkeypatch, clock):
    monkeypatch.setenv("VERL_INITIAL_DISPATCH_FIRST_STAGGER_S", "100")
    actor = _async_actor(train_batch_size=4, watermark_batches=3)

    assert actor._refill_to_watermark() == 4
    clock.advance(50.0)
    assert actor._refill_to_watermark() == 0

    # At t=100s, stagger=0 so all remaining warmup batches release together.
    clock.advance(50.0)
    assert actor._refill_to_watermark() == 8
    assert actor._initial_stagger_active is False
    assert actor._initial_stagger_next_time is None
    assert [(n, t - 1000.0) for n, t in actor.submitted] == [(4, 0.0), (8, 100.0)]


def test_stagger_ends_once_first_batch_is_sampleable(monkeypatch, clock):
    monkeypatch.setenv("VERL_INITIAL_DISPATCH_FIRST_STAGGER_S", "175")
    monkeypatch.setenv("VERL_INITIAL_DISPATCH_STAGGER_S", "75")
    actor = _async_actor(train_batch_size=4, watermark_batches=3)

    assert actor._refill_to_watermark() == 4
    clock.advance(10.0)
    # Only 2 groups finished -> still held.
    actor.finished_keys["train"].update({"g0", "g1"})
    assert actor._refill_to_watermark() == 0

    # All 4 groups of the first training batch are now sampleable -> release the rest immediately.
    actor.finished_keys["train"].update({"g2", "g3"})
    assert actor._refill_to_watermark() == 8
    assert actor._initial_stagger_active is False
    assert [(n, t - 1000.0) for n, t in actor.submitted] == [(4, 0.0), (8, 10.0)]


def test_consuming_first_train_batch_disables_stagger(monkeypatch, clock):
    monkeypatch.setenv("VERL_INITIAL_DISPATCH_FIRST_STAGGER_S", "175")
    monkeypatch.setenv("VERL_INITIAL_DISPATCH_STAGGER_S", "75")
    actor = _async_actor(train_batch_size=4, watermark_batches=3)

    assert actor._refill_to_watermark() == 4
    clock.advance(10.0)

    # Simulate the trainer consuming the first batch (draining finished_keys back to empty).
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        actor._pending_sample = _SampleRequest(
            kind=_RequestKind.SAMPLE,
            global_steps=1,
            partition_id="train",
            future=future,
            batch_size=4,
        )
        actor.poll_once = lambda *_args: ({"g0", "g1", "g2", "g3"}, {}, True)
        actor.materialize_sampleable = lambda *_args: ["g0", "g1", "g2", "g3"]
        actor.inflight_groups = 0

        actor._coordinator_step()

        assert future.done()
        assert actor._initial_stagger_active is False
        # Remaining watermark fills immediately without waiting for the 175s timer.
        assert [(n, t - 1000.0) for n, t in actor.submitted] == [(4, 0.0), (12, 10.0)]
    finally:
        loop.close()


def test_stagger_handles_fractional_watermark(monkeypatch, clock):
    monkeypatch.setenv("VERL_INITIAL_DISPATCH_STAGGER_S", "10")
    actor = _async_actor(train_batch_size=4, watermark_batches=1.5)

    assert actor._refill_to_watermark() == 4
    clock.advance(10.0)
    assert actor._refill_to_watermark() == 2
    assert actor._initial_stagger_active is False
    assert [(n, t - 1000.0) for n, t in actor.submitted] == [(4, 0.0), (2, 10.0)]


def test_stagger_tops_up_after_restore(monkeypatch, clock):
    monkeypatch.setenv("VERL_INITIAL_DISPATCH_STAGGER_S", "10")
    actor = _async_actor(train_batch_size=4, watermark_batches=3, initial_inflight_groups=4)

    assert actor._refill_to_watermark() == 4
    clock.advance(10.0)
    assert actor._refill_to_watermark() == 4
    assert actor._initial_stagger_active is False
    assert [(n, t - 1000.0) for n, t in actor.submitted] == [(4, 0.0), (4, 10.0)]


def test_stagger_ends_when_source_is_exhausted(monkeypatch, clock):
    monkeypatch.setenv("VERL_INITIAL_DISPATCH_STAGGER_S", "10")
    actor = _async_actor(train_batch_size=4, watermark_batches=3)

    assert actor._refill_to_watermark() == 4
    clock.advance(10.0)

    def exhausted(_count: int) -> int:
        raise DataLoaderExhausted

    actor._refill_exact = exhausted
    assert actor._refill_to_watermark() == 0
    assert actor._initial_stagger_active is False
    assert actor._wakeup.is_set()


def test_next_poll_timeout_clamps_to_stagger_deadline(monkeypatch, clock):
    monkeypatch.setenv("VERL_INITIAL_DISPATCH_STAGGER_S", "5")
    actor = _async_actor(train_batch_size=4, watermark_batches=3, poll_interval=2.0)

    actor._refill_to_watermark()
    # 5s remaining > 2s poll_interval -> keeps poll_interval so early readiness is still detected.
    assert actor._next_poll_timeout() == pytest.approx(2.0)
    # 0.5s remaining < 2s poll_interval -> clamps so the next batch fires on time.
    clock.advance(4.5)
    assert actor._next_poll_timeout() == pytest.approx(0.5)


@pytest.mark.parametrize("value", ["abc", "-5", "0", "nan", "inf", "-inf"])
def test_invalid_stagger_values_disable_stagger(monkeypatch, value):
    monkeypatch.setenv("VERL_INITIAL_DISPATCH_STAGGER_S", value)
    assert streaming_module._initial_dispatch_staggers() == (0.0, 0.0)
