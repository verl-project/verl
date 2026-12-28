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
"""CPU tests for StreamingDataloader replay sampling against a real TransferQueue instance.

Producers write every trajectory before marking its prompt terminal. Consumers run in a separate
thread when a test needs to observe blocking behavior. Off-policy staleness is measured in model
versions as ``global_steps - prompt_global_steps + 1``; ``drop`` and ``wait`` apply only to async
trainers.
"""

import asyncio
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta

from verl.trainer.ppo.v1 import tq_schema
from verl.trainer.ppo.v1.streaming_dataloader import StreamingDataloader, StreamingDataloaderAsync
from verl.utils.tensor import tensordict_utils as tu

# Small poll interval so the blocking consumer reacts to producer writes quickly.
POLL_INTERVAL = 0.05


@pytest.fixture(scope="module")
def tq_init():
    tq.init()
    yield
    tq.close()


@pytest.fixture
def partition_id():
    """A unique partition per test to isolate TransferQueue state across tests."""
    return f"test-{uuid.uuid4().hex}"


def _make_rb(
    *,
    max_off_policy_threshold: int = 8,
    max_off_policy_strategy: str = "drop",
    poll_interval: float = POLL_INTERVAL,
    refill_fn=None,
    trainer_mode: str = "sync",
    filter_groups_metric: str | None = None,
    train_batch_size: int = 2,
    gen_batch_size: int = 1,
    max_inflight_gen_batches: int = 1,
    sync_refill_failed_groups: bool = False,
) -> StreamingDataloader:
    """Build a dataloader actor implementation whose prompt source is ``refill_fn``."""
    actor_cls = StreamingDataloader if trainer_mode == "sync" else StreamingDataloaderAsync
    actor = object.__new__(actor_cls)
    actor.trainer_mode = trainer_mode
    actor.global_steps = 0
    actor.gen_batch_size = gen_batch_size
    actor._refill_exact = refill_fn or (lambda num_prompts: pytest.fail(f"unexpected refill of {num_prompts}"))
    actor._init_replay_state(
        max_off_policy_threshold=max_off_policy_threshold,
        max_off_policy_strategy=max_off_policy_strategy,
        sampler_kwargs={},
        filter_groups_metric=filter_groups_metric,
        poll_interval=poll_interval,
    )
    if trainer_mode == "sync":
        actor.train_batch_size = train_batch_size
        actor.max_inflight_gen_batches = max_inflight_gen_batches
        actor.sync_refill_failed_groups = sync_refill_failed_groups
    else:
        assert refill_fn is None
        assert sync_refill_failed_groups is False
        # These tests drive poll_once/materialize_sampleable directly; watermark refill stays off.
        actor._train_state_ready = False
        actor._validation_active = False
        actor._pending_metrics = {}
    return actor


def _run_sample(rb: StreamingDataloader, *, global_steps: int, partition_id: str, batch_size: int):
    """Drive one ``sample`` request and return ``(batch, metrics)``."""

    async def run():
        try:
            return await rb.sample(global_steps, batch_size, partition_id)
        finally:
            task = getattr(rb, "_coordinator_task", None)
            if task is not None:
                task.cancel()

    batch, metrics, _count = asyncio.run(run())
    return batch, metrics


class FakeRefiller:
    """Produce fresh terminal prompts when the replay buffer requests replacements."""

    def __init__(self, partition_id: str, global_steps: int, sessions: int = 1, rewards: list[float] | None = None):
        self.partition_id = partition_id
        self.global_steps = global_steps
        self.sessions = sessions
        # When set, refilled groups carry these per-session rewards so they survive zero-variance filtering.
        self.rewards = rewards
        self.calls: list[int] = []
        self.produced_uids: list[str] = []

    def __call__(self, num_prompts: int) -> int:
        self.calls.append(num_prompts)
        specs = [
            PromptSpec(
                uid=_uid(),
                status="finished",
                sessions=self.sessions,
                global_steps=self.global_steps,
                rewards=self.rewards,
            )
            for _ in range(num_prompts)
        ]
        # Synchronous produce (already-terminal) so the sample loop sees them on its next poll.
        _produce(self.partition_id, specs).join_and_check()
        self.produced_uids.extend(spec.uid for spec in specs)
        return num_prompts


def _sample(rb: StreamingDataloader, partition_id: str, batch_size: int, global_steps: int = 0) -> KVBatchMeta:
    """Call ``sample`` and return just the batch (dropping the metrics dict)."""
    batch, _metrics = _run_sample(rb, global_steps=global_steps, partition_id=partition_id, batch_size=batch_size)
    return batch


def _uid() -> str:
    # uid must not contain "_" because tq_schema.uid_of derives it via key.split("_", 1)[0].
    return uuid.uuid4().hex


def _trajectory_key(uid: str, session_id: int = 0, index: int = 0) -> str:
    return f"{uid}_{session_id}_{index}"


def _set_prompt_status(partition_id: str, uid: str, status: str, global_steps: int) -> None:
    """Transition an existing prompt to a new status (e.g. running -> finished).

    Mirrors the rollout side flipping a GRPO group's status once it terminates.
    The prompt tag is updated in place; its trajectory values are untouched.
    """
    tq.kv_put(
        key=uid,
        partition_id=partition_id,
        tag={"is_prompt": True, "status": status, "global_steps": global_steps},
    )


@dataclass
class PromptSpec:
    """A prompt group and the trajectories that precede its status update."""

    uid: str
    status: str
    sessions: int = 1
    global_steps: int = 0
    rewards: list[float] | None = None
    canonical_rewards: list[float | list[float]] | None = None
    trajectory_keys: list[str] = field(default_factory=list)


class RolloutProducer(threading.Thread):
    """Write complete trajectory groups before publishing their prompt status."""

    def __init__(self, partition_id: str, specs: list[PromptSpec]):
        super().__init__(daemon=True)
        self.partition_id = partition_id
        self.specs = specs
        self.error: Exception | None = None

    def run(self) -> None:
        try:
            for spec in self.specs:
                for session_id in range(spec.sessions):
                    key = _trajectory_key(spec.uid, session_id)
                    fields = {"input_ids": torch.tensor([1, 2, 3])}
                    tag = {"is_prompt": False, "seq_len": 3, "global_steps": spec.global_steps}
                    if spec.rewards is not None:
                        fields["extra_fields"] = {"reward_extra_info": {"acc": float(spec.rewards[session_id])}}
                    if spec.canonical_rewards is not None:
                        reward = spec.canonical_rewards[session_id]
                        fields["rm_scores"] = torch.tensor(
                            reward if isinstance(reward, list) else [reward], dtype=torch.float32
                        )
                    tq.kv_put(
                        key=key,
                        partition_id=self.partition_id,
                        fields=fields,
                        tag=tag,
                    )
                    spec.trajectory_keys.append(key)
                tq.kv_put(
                    key=spec.uid,
                    partition_id=self.partition_id,
                    tag={"is_prompt": True, "status": spec.status, "global_steps": spec.global_steps},
                )
        except Exception as e:  # surfaced to the test via join_and_check()
            self.error = e

    def join_and_check(self, timeout: float = 10.0) -> None:
        self.join(timeout)
        assert not self.is_alive(), "RolloutProducer thread did not finish in time"
        if self.error is not None:
            raise self.error


class SampleConsumer(threading.Thread):
    """Runs a blocking sync ``sample`` in a background thread so the test
    can assert that it stays blocked until the producer supplies enough data."""

    def __init__(self, rb: StreamingDataloader, partition_id: str, batch_size: int, global_steps: int = 0):
        super().__init__(daemon=True)
        self.rb = rb
        self.partition_id = partition_id
        self.batch_size = batch_size
        self.global_steps = global_steps
        self.result: KVBatchMeta | None = None
        self.metrics: dict | None = None
        self.error: Exception | None = None

    def run(self) -> None:
        try:
            self.result, self.metrics = _run_sample(
                self.rb,
                global_steps=self.global_steps,
                partition_id=self.partition_id,
                batch_size=self.batch_size,
            )
        except Exception as e:
            self.error = e

    def result_or_raise(self, timeout: float = 10.0) -> KVBatchMeta:
        self.join(timeout)
        assert not self.is_alive(), "SampleConsumer thread did not finish in time"
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result


def _produce(partition_id: str, specs: list[PromptSpec]) -> RolloutProducer:
    producer = RolloutProducer(partition_id, specs)
    producer.start()
    return producer


def _clear_partition(partition_id: str) -> None:
    """Best-effort cleanup of every key written into a partition."""
    keys = list(tq.kv_list(partition_id=partition_id).get(partition_id, {}).keys())
    if keys:
        tq.kv_clear(keys=keys, partition_id=partition_id)


def _uids_of(keys: list[str]) -> set[str]:
    return {key.split("_")[0] for key in keys}


# --------------------------------------------------------------------------- #
# __init__: configuration validation.
# --------------------------------------------------------------------------- #


def test_init_rejects_non_positive_sync_dapo_inflight_limit():
    actor = object.__new__(StreamingDataloader)
    actor.filter_groups_metric = "acc"
    actor.config = OmegaConf.create(
        {
            "trainer": {"v1": {"sampler": {"sync_refill_failed_groups": False}}},
            "algorithm": {"filter_groups": {"max_inflight_gen_batches": 0}},
            "data": {"train_batch_size": 2},
        }
    )

    with pytest.raises(ValueError, match="max_inflight_gen_batches"):
        actor._init_refill_policy()


# --------------------------------------------------------------------------- #
# _sync_metadata_from_transfer_queue: classification of polled metadata.
# --------------------------------------------------------------------------- #


def test_sync_metadata_classifies_keys(tq_init, partition_id):
    """The poll splits prompts by status and collects trajectory tags."""
    pending = PromptSpec(uid=_uid(), status="pending", sessions=0)
    running = PromptSpec(uid=_uid(), status="running", sessions=1)
    finished = PromptSpec(uid=_uid(), status="finished", sessions=2)
    failure = PromptSpec(uid=_uid(), status="failure", sessions=1)
    _produce(partition_id, [pending, running, finished, failure]).join_and_check()

    rb = _make_rb()
    try:
        rb._sync_metadata_from_transfer_queue()

        assert rb.pending_keys[partition_id] == {pending.uid}
        assert rb.running_keys[partition_id] == {running.uid}
        assert rb.finished_keys[partition_id] == {finished.uid}
        assert rb.failure_keys[partition_id] == {failure.uid}

        # All trajectory keys (and only those) land in the partition value map.
        expected_traj = set(running.trajectory_keys) | set(finished.trajectory_keys) | set(failure.trajectory_keys)
        assert set(rb.partitions[partition_id].keys()) == expected_traj
        for key in expected_traj:
            assert rb.partitions[partition_id][key] == {"is_prompt": False, "seq_len": 3, "global_steps": 0}
    finally:
        _clear_partition(partition_id)


def test_sync_metadata_unknown_status_raises(tq_init, partition_id):
    """An unrecognized prompt status is a hard error during the poll."""
    _produce(partition_id, [PromptSpec(uid=_uid(), status="bogus", sessions=0)]).join_and_check()

    rb = _make_rb()
    try:
        with pytest.raises(ValueError, match="Unknown status"):
            rb._sync_metadata_from_transfer_queue()
    finally:
        # The bogus prompt must be removed: every poll lists *all* partitions, so
        # leaving it behind would break unrelated tests.
        _clear_partition(partition_id)


def test_async_unfinished_session_count_uses_prompt_progress():
    rb = _make_rb(trainer_mode="colocate_async")
    partition_id = "train"
    rb.pending_keys[partition_id] = {"pending"}
    rb.running_keys[partition_id] = {"running"}
    rb.partitions[partition_id] = {
        "running_0_0": {"status": "success"},
        "running_1_0": {"status": "success"},
    }
    rb.finished_session_keys[partition_id] = {"running_0", "running_1"}
    rb.failure_session_keys[partition_id] = {"running_2"}

    assert rb.unfinished_session_count(partition_id, default_rollout_n=4) == 5


def test_async_unfinished_session_count_rejects_excess_progress():
    rb = _make_rb(trainer_mode="colocate_async")
    partition_id = "train"
    rb.running_keys[partition_id] = {"running"}
    rb.finished_session_keys[partition_id] = {"running_0", "running_1"}

    with pytest.raises(RuntimeError, match="inconsistent session progress"):
        rb.unfinished_session_count(partition_id, default_rollout_n=1)


@pytest.mark.parametrize("trainer_mode", ["sync", "colocate_async"])
def test_sampling_consumes_session_markers_with_prompt(tq_init, partition_id, trainer_mode):
    """Only trajectory keys outlive sampling; the trainer clears them after training."""
    sampled = PromptSpec(uid=_uid(), status="finished", sessions=2)
    _produce(partition_id, [sampled]).join_and_check()
    session_keys = [tq_schema.session_key(sampled.uid, session_id) for session_id in range(2)]
    for session_id, key in enumerate(session_keys):
        tq.kv_put(
            key=key,
            partition_id=partition_id,
            tag=tq_schema.session_tag(tq_schema.SESSION_FINISHED, session_id),
        )

    rb = _make_rb(trainer_mode=trainer_mode)
    try:
        if trainer_mode == "sync":
            batch = _sample(rb, partition_id, batch_size=1)
        else:
            sampleable, _metrics, ready = rb.poll_once(0, partition_id, 1)
            assert ready
            batch = rb.materialize_sampleable(0, partition_id, sampleable, 1)

        assert set(batch.keys) == set(sampled.trajectory_keys)
        remaining = tq.kv_list(partition_id=partition_id).get(partition_id, {})
        assert set(remaining) == set(sampled.trajectory_keys)
        assert not rb.finished_session_keys[partition_id]
    finally:
        _clear_partition(partition_id)


def test_clear_groups_updates_active_snapshot(monkeypatch):
    rb = _make_rb()
    pid, dropped_uid, kept_uid = "p", "drop", "keep"
    dropped_trajectory = _trajectory_key(dropped_uid)
    kept_trajectory = _trajectory_key(kept_uid)
    rb.partitions[pid] = {dropped_trajectory: {}, kept_trajectory: {}}
    for status_keys in (rb.pending_keys, rb.running_keys, rb.finished_keys, rb.failure_keys):
        status_keys[pid] |= {dropped_uid, kept_uid}
    rb.prompt_global_steps[pid] = {dropped_uid: 1, kept_uid: 2}
    rb._dapo_classification_cache[pid] = {dropped_uid: 0.0, kept_uid: None}

    cleared: list[set[str]] = []
    monkeypatch.setattr(tq, "kv_clear", lambda *, keys, partition_id: cleared.append(set(keys)))

    rb._clear_groups(pid, {dropped_uid})

    assert cleared == [{dropped_uid, dropped_trajectory}]
    assert rb.partitions[pid] == {kept_trajectory: {}}
    for status_keys in (rb.pending_keys, rb.running_keys, rb.finished_keys, rb.failure_keys):
        assert status_keys[pid] == {kept_uid}
    assert rb.prompt_global_steps[pid] == {kept_uid: 2}
    assert rb._dapo_classification_cache[pid] == {kept_uid: None}


# --------------------------------------------------------------------------- #
# sample: end-to-end against a real TransferQueue.
# --------------------------------------------------------------------------- #


def test_sample_returns_finished_and_failure_trajectories(tq_init, partition_id):
    """sample picks trajectories belonging to finished/failure prompts and clears
    the sampled prompt keys from TransferQueue."""
    finished = PromptSpec(uid=_uid(), status="finished", sessions=2)
    failure = PromptSpec(uid=_uid(), status="failure", sessions=1)
    # Running prompt's trajectory must NOT be sampled.
    running = PromptSpec(uid=_uid(), status="running", sessions=1)

    _produce(partition_id, [finished, failure, running]).join_and_check()
    expected_keys = set(finished.trajectory_keys) | set(failure.trajectory_keys)

    rb = _make_rb()
    try:
        batch = _sample(rb, partition_id, batch_size=2)

        assert batch.partition_id == partition_id
        assert set(batch.keys) == expected_keys
        assert len(batch.tags) == len(batch.keys)

        # The two sampled prompt keys are consumed from TransferQueue; the running
        # prompt and all trajectory values remain.
        remaining = tq.kv_list(partition_id=partition_id).get(partition_id, {})
        assert finished.uid not in remaining
        assert failure.uid not in remaining
        assert running.uid in remaining
    finally:
        _clear_partition(partition_id)


def test_sync_failure_without_trajectories_uses_padding_path_by_default(tq_init, partition_id):
    finished = PromptSpec(uid=_uid(), status="finished", sessions=1)
    empty_failure = PromptSpec(uid=_uid(), status="failure", sessions=0)
    _produce(partition_id, [finished, empty_failure]).join_and_check()

    rb = _make_rb()
    try:
        batch, metrics = _run_sample(rb, global_steps=0, partition_id=partition_id, batch_size=2)

        assert _uids_of(batch.keys) == {finished.uid}
        assert metrics == {}
    finally:
        _clear_partition(partition_id)


def test_sync_all_empty_failures_raise_without_refill(tq_init, partition_id):
    failures = [PromptSpec(uid=_uid(), status="failure", sessions=0) for _ in range(2)]
    _produce(partition_id, failures).join_and_check()

    rb = _make_rb()
    try:
        with pytest.raises(RuntimeError, match="sync_refill_failed_groups"):
            _run_sample(rb, global_steps=0, partition_id=partition_id, batch_size=2)
    finally:
        _clear_partition(partition_id)


def test_sample_prioritizes_smallest_global_steps(tq_init, partition_id):
    """When more prompts are ready than ``batch_size``, sample must hand out the
    oldest ones first (smallest ``global_steps``), leaving the newer surplus."""
    # Produced out of step order on purpose; selection must follow global_steps.
    oldest = PromptSpec(uid=_uid(), status="finished", sessions=1, global_steps=1)
    middle = PromptSpec(uid=_uid(), status="finished", sessions=1, global_steps=2)
    newest = PromptSpec(uid=_uid(), status="finished", sessions=1, global_steps=5)
    _produce(partition_id, [newest, oldest, middle]).join_and_check()

    rb = _make_rb()
    try:
        batch = _sample(rb, partition_id, batch_size=2)

        # The two smallest-step prompts are picked; the newest is left behind.
        assert _uids_of(batch.keys) == {oldest.uid, middle.uid}

        remaining = tq.kv_list(partition_id=partition_id).get(partition_id, {})
        assert oldest.uid not in remaining
        assert middle.uid not in remaining
        assert newest.uid in remaining
    finally:
        _clear_partition(partition_id)


def test_sample_blocks_until_enough_then_unblocks(tq_init, partition_id):
    """sample stays blocked while fewer than batch_size prompts are ready and
    returns once the producer thread supplies the missing group."""
    # One group ready up front -> not enough for batch_size=2.
    _produce(partition_id, [PromptSpec(uid=_uid(), status="finished", sessions=1)]).join_and_check()

    rb = _make_rb()
    consumer = SampleConsumer(rb, partition_id, batch_size=2)
    try:
        consumer.start()

        # Give the consumer time to poll a few times; it must still be blocked.
        time.sleep(POLL_INTERVAL * 5)
        assert consumer.is_alive(), "sample returned before batch_size prompts were ready"

        # The producer thread supplies a second group; sample can now complete.
        _produce(partition_id, [PromptSpec(uid=_uid(), status="finished", sessions=1)]).join_and_check()

        batch = consumer.result_or_raise()
        assert len(batch.keys) == 2
    finally:
        consumer.join(timeout=10.0)
        _clear_partition(partition_id)


def test_async_overproduction_drains_in_batches_without_duplicates(tq_init, partition_id):
    """An async rollouter over-produces; sequential samples drain the surplus
    batch_size complete groups at a time without ever re-selecting a prompt.

    ``sample`` only re-polls TransferQueue while it is under-filled, and it clears
    just the sampled *prompt* keys (trajectory values stay). The real trainer
    re-polls metadata in the gap between two ``sample`` calls; we reproduce that
    gap deterministically by re-syncing so a follow-up ``sample`` cannot re-select
    consumed prompts.
    """
    n_prompts = 5
    n_sessions = 2
    batch_size = 2
    specs = [PromptSpec(uid=_uid(), status="finished", sessions=n_sessions) for _ in range(n_prompts)]
    _produce(partition_id, specs).join_and_check()
    all_uids = {spec.uid for spec in specs}

    rb = _make_rb()
    try:
        collected_keys: list[str] = []
        consumed_uids: set[str] = set()

        # Drain 2 + 2 + 1 prompts across three samples.
        for bs in (batch_size, batch_size, n_prompts - 2 * batch_size):
            batch = _sample(rb, partition_id, batch_size=bs)

            sampled_uids = _uids_of(batch.keys)
            assert len(sampled_uids) == bs
            assert len(batch.keys) == bs * n_sessions
            assert not (sampled_uids & consumed_uids), "a prompt was handed out twice"

            collected_keys.extend(batch.keys)
            consumed_uids |= sampled_uids
            # Mimic the trainer's metadata refresh between two sample() calls.
            rb._sync_metadata_from_transfer_queue()

        # The whole surplus was drained exactly once.
        assert consumed_uids == all_uids
        assert len(collected_keys) == n_prompts * n_sessions
        assert len(set(collected_keys)) == len(collected_keys)
    finally:
        _clear_partition(partition_id)


# --------------------------------------------------------------------------- #
# sample: off-policy "drop" strategy.
# --------------------------------------------------------------------------- #


def test_drop_poll_evicts_stale_groups_and_reports_metrics(tq_init, partition_id):
    """A drop poll evicts stale terminal groups without owning replacement dispatch."""
    # staleness = (global_steps - prompt_global_steps + 1); drop when staleness > threshold(=2).
    # At global_steps=5:
    #   stale    gs=0 -> 6 > 2 -> dropped (and refilled)
    #   boundary gs=4 -> 2 not > 2 -> kept (boundary is inclusive on the keep side)
    #   fresh    gs=5 -> 1 -> kept
    stale = PromptSpec(uid=_uid(), status="finished", sessions=1, global_steps=0)
    boundary = PromptSpec(uid=_uid(), status="finished", sessions=1, global_steps=4)
    fresh = PromptSpec(uid=_uid(), status="finished", sessions=1, global_steps=5)
    inflight = PromptSpec(uid=_uid(), status="running", sessions=1, global_steps=0)
    _produce(partition_id, [stale, boundary, fresh, inflight]).join_and_check()

    rb = _make_rb(
        trainer_mode="colocate_async",
        max_off_policy_strategy="drop",
        max_off_policy_threshold=2,
    )
    try:
        sampleable, metrics, ready = rb.poll_once(
            global_steps=5,
            partition_id=partition_id,
            target_count=3,
        )

        assert sampleable == {boundary.uid, fresh.uid}
        assert ready is False

        # The dropped group's prompt and trajectory keys are gone from TransferQueue.
        remaining = tq.kv_list(partition_id=partition_id).get(partition_id, {})
        assert stale.uid not in remaining
        assert stale.trajectory_keys[0] not in remaining

        # partition_id is a random test id (not "train") -> "validation" prefix.
        assert metrics["validation/off_policy/evicted_samples"] == 1
        assert metrics["validation/off_policy/evicted_samples_staleness/mean"] == 6
        assert metrics["validation/off_policy/evicted_samples_staleness/max"] == 6
        assert metrics["validation/off_policy/evicted_samples_staleness/min"] == 6
    finally:
        _clear_partition(partition_id)


def test_drop_uses_one_snapshot_per_poll_iteration(tq_init, partition_id):
    """A stale running prompt that finishes between polls is dropped on the next snapshot."""
    stale_finished = PromptSpec(uid=_uid(), status="finished", sessions=1, global_steps=0)
    stale_running = PromptSpec(uid=_uid(), status="running", sessions=1, global_steps=0)
    _produce(partition_id, [stale_finished, stale_running]).join_and_check()

    rb = _make_rb(
        trainer_mode="colocate_async",
        max_off_policy_strategy="drop",
        max_off_policy_threshold=1,
    )
    try:
        sampleable, first_metrics, ready = rb.poll_once(5, partition_id, 1)
        assert sampleable == set()
        assert ready is False
        assert first_metrics["validation/off_policy/evicted_samples"] == 1

        _set_prompt_status(partition_id, stale_running.uid, "finished", global_steps=0)
        sampleable, second_metrics, ready = rb.poll_once(5, partition_id, 1)
        assert sampleable == set()
        assert ready is False
        assert second_metrics["validation/off_policy/evicted_samples"] == 1
    finally:
        _clear_partition(partition_id)


# --------------------------------------------------------------------------- #
# sample: off-policy "wait" (dropless) strategy.
# --------------------------------------------------------------------------- #


def test_wait_poll_is_not_ready_until_stale_inflight_finishes(tq_init, partition_id):
    """wait holds back a full batch while a stale in-flight prompt exists."""
    threshold, g = 2, 5
    fresh = [PromptSpec(uid=_uid(), status="finished", sessions=1, global_steps=g) for _ in range(2)]
    # In-flight prompt: staleness (5 - 0 + 1) = 6 >= 2 -> blocks sampling.
    stale = PromptSpec(uid=_uid(), status="running", sessions=1, global_steps=0)
    _produce(partition_id, fresh + [stale]).join_and_check()

    rb = _make_rb(trainer_mode="colocate_async", max_off_policy_strategy="wait", max_off_policy_threshold=threshold)
    try:
        sampleable, metrics, ready = rb.poll_once(g, partition_id, 2)
        assert len(sampleable) == 2
        assert metrics == {}
        assert ready is False

        _set_prompt_status(partition_id, stale.uid, "finished", global_steps=0)
        sampleable, metrics, ready = rb.poll_once(g, partition_id, 2)
        assert ready is True
        assert metrics == {}
        batch = rb.materialize_sampleable(g, partition_id, sampleable, 2)
        assert len(_uids_of(batch.keys)) == 2
    finally:
        _clear_partition(partition_id)


def test_wait_keeps_stale_terminal_trajectories(tq_init, partition_id):
    """wait is dropless: a finished-but-very-stale group that ``drop`` would
    discard is still returned, with no drop metrics."""
    # staleness (100 - 0 + 1) = 101, far above threshold=2; "drop" would
    # remove it, "wait" keeps it. No in-flight prompts, so sampling never blocks.
    stale = PromptSpec(uid=_uid(), status="finished", sessions=1, global_steps=0)
    _produce(partition_id, [stale]).join_and_check()

    rb = _make_rb(trainer_mode="colocate_async", max_off_policy_strategy="wait", max_off_policy_threshold=2)
    try:
        sampleable, metrics, ready = rb.poll_once(100, partition_id, 1)
        assert ready is True
        assert metrics == {}
        batch = rb.materialize_sampleable(100, partition_id, sampleable, 1)

        assert set(batch.keys) == set(stale.trajectory_keys)
        assert metrics == {}
    finally:
        _clear_partition(partition_id)


# --------------------------------------------------------------------------- #
# mode matrix: stale drop, DAPO, and rollout failure.
# --------------------------------------------------------------------------- #


def test_materialize_removes_sampled_groups_from_poll_snapshot(tq_init, partition_id):
    """Async refill runs on the same poll after sampling, so consumed groups must not count as outstanding."""
    finished = [PromptSpec(uid=_uid(), status="finished", sessions=1, global_steps=1) for _ in range(3)]
    _produce(partition_id, finished).join_and_check()

    rb = _make_rb(trainer_mode="colocate_async")
    try:
        sampleable, _metrics, ready = rb.poll_once(1, partition_id, 2)
        assert ready is True
        batch = rb.materialize_sampleable(1, partition_id, sampleable, 2)

        sampled = _uids_of(batch.keys)
        assert len(sampled) == 2
        assert not sampled & rb.finished_keys[partition_id]
        assert rb.outstanding_group_count(partition_id) == 1
    finally:
        _clear_partition(partition_id)


def test_validation_never_drops_terminal_groups(tq_init):
    partition_id = "val"
    _clear_partition(partition_id)
    stale_dapo = PromptSpec(uid=_uid(), status="finished", sessions=2, global_steps=0, rewards=[1.0, 1.0])
    stale_failure = PromptSpec(uid=_uid(), status="failure", global_steps=0)
    _produce(partition_id, [stale_dapo, stale_failure]).join_and_check()

    rb = _make_rb(
        trainer_mode="colocate_async",
        max_off_policy_strategy="drop",
        max_off_policy_threshold=1,
        filter_groups_metric="acc",
    )
    try:
        sampleable, metrics, ready = rb.poll_once(5, partition_id, 2)
        assert ready is True
        assert metrics == {}
        batch = rb.materialize_sampleable(5, partition_id, sampleable, 2)
        assert _uids_of(batch.keys) == {stale_dapo.uid, stale_failure.uid}
        assert metrics == {}
    finally:
        _clear_partition(partition_id)


def test_validation_ignores_sync_failure_refill(tq_init):
    partition_id = "val"
    _clear_partition(partition_id)
    finished = PromptSpec(uid=_uid(), status="finished")
    empty_failure = PromptSpec(uid=_uid(), status="failure", sessions=0)
    _produce(partition_id, [finished, empty_failure]).join_and_check()

    refiller = FakeRefiller(partition_id, global_steps=1)
    rb = _make_rb(sync_refill_failed_groups=True, refill_fn=refiller)
    try:
        batch, metrics = _run_sample(rb, global_steps=1, partition_id=partition_id, batch_size=2)

        assert _uids_of(batch.keys) == {finished.uid}
        assert refiller.calls == []
        assert metrics == {}
    finally:
        _clear_partition(partition_id)


@pytest.mark.parametrize("strategy", ["drop", "wait"])
def test_sync_ignores_off_policy_strategy(tq_init, partition_id, strategy):
    stale = PromptSpec(uid=_uid(), status="finished", global_steps=0)
    fresh = PromptSpec(uid=_uid(), status="finished", global_steps=5)
    _produce(partition_id, [stale, fresh]).join_and_check()

    rb = _make_rb(max_off_policy_strategy=strategy, max_off_policy_threshold=1)
    try:
        batch, metrics = _run_sample(rb, global_steps=5, partition_id=partition_id, batch_size=2)
        assert _uids_of(batch.keys) == {stale.uid, fresh.uid}
        assert metrics == {}
    finally:
        _clear_partition(partition_id)


def test_async_failure_poll_evicts_without_refilling(tq_init, partition_id):
    finished = PromptSpec(uid=_uid(), status="finished")
    failure = PromptSpec(uid=_uid(), status="failure")
    _produce(partition_id, [finished, failure]).join_and_check()

    rb = _make_rb(trainer_mode="colocate_async")
    try:
        sampleable, metrics, ready = rb.poll_once(1, partition_id, 2)
        assert sampleable == {finished.uid}
        assert ready is False
        assert metrics["validation/rollout_failure/evicted_samples"] == 1
    finally:
        _clear_partition(partition_id)


def test_sync_failure_refill_replaces_empty_failed_groups(tq_init, partition_id):
    finished = PromptSpec(uid=_uid(), status="finished")
    failure = PromptSpec(uid=_uid(), status="failure", sessions=0)
    _produce(partition_id, [finished, failure]).join_and_check()

    refiller = FakeRefiller(partition_id, global_steps=1)
    rb = _make_rb(sync_refill_failed_groups=True, refill_fn=refiller)
    try:
        batch, metrics = _run_sample(rb, global_steps=1, partition_id=partition_id, batch_size=2)
        sampled_uids = _uids_of(batch.keys)

        assert len(sampled_uids) == 2
        assert finished.uid in sampled_uids
        assert failure.uid not in sampled_uids
        assert refiller.calls == [1]
        assert metrics["validation/rollout_failure/evicted_samples"] == 1
    finally:
        _clear_partition(partition_id)


def test_sync_failure_refill_keeps_materializable_failed_groups(tq_init, partition_id):
    finished = PromptSpec(uid=_uid(), status="finished")
    failure = PromptSpec(uid=_uid(), status="failure", sessions=1)
    _produce(partition_id, [finished, failure]).join_and_check()

    refiller = FakeRefiller(partition_id, global_steps=1)
    rb = _make_rb(sync_refill_failed_groups=True, refill_fn=refiller)
    try:
        batch, metrics = _run_sample(rb, global_steps=1, partition_id=partition_id, batch_size=2)

        assert _uids_of(batch.keys) == {finished.uid, failure.uid}
        assert refiller.calls == []
        assert metrics == {}
    finally:
        _clear_partition(partition_id)


def test_sync_failure_refill_does_not_drain_unrelated_inflight(tq_init, partition_id):
    finished = PromptSpec(uid=_uid(), status="finished")
    empty_failure = PromptSpec(uid=_uid(), status="failure", sessions=0)
    running = PromptSpec(uid=_uid(), status="running", sessions=0)
    _produce(partition_id, [finished, empty_failure, running]).join_and_check()

    refiller = FakeRefiller(partition_id, global_steps=1)
    rb = _make_rb(sync_refill_failed_groups=True, refill_fn=refiller)
    consumer = SampleConsumer(rb, partition_id, batch_size=1, global_steps=1)
    try:
        consumer.start()
        batch = consumer.result_or_raise(timeout=2)

        assert _uids_of(batch.keys) == {finished.uid}
        assert refiller.calls == []
        assert consumer.metrics is not None
        assert consumer.metrics["validation/rollout_failure/evicted_samples"] == 1
        remaining = tq.kv_list(partition_id=partition_id).get(partition_id, {})
        assert running.uid in remaining
    finally:
        if consumer.is_alive():
            _set_prompt_status(partition_id, running.uid, "finished", global_steps=1)
            consumer.join(timeout=2)
        _clear_partition(partition_id)


def test_async_dapo_poll_evicts_without_refilling(tq_init, partition_id):
    all_same = PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[1.0, 1.0])
    mixed = PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[0.0, 1.0])
    _produce(partition_id, [all_same, mixed]).join_and_check()

    rb = _make_rb(
        trainer_mode="colocate_async",
        filter_groups_metric="acc",
    )
    try:
        sampleable, metrics, ready = rb.poll_once(1, partition_id, 2)
        assert sampleable == {mixed.uid}
        assert ready is False
        assert metrics["validation/filter_groups/evicted_samples"] == 1
    finally:
        _clear_partition(partition_id)


def test_async_request_is_served_while_every_poll_evicts(tq_init, partition_id):
    mixed = [PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[0.0, 1.0]) for _ in range(2)]
    _produce(partition_id, mixed).join_and_check()

    rb = _make_rb(trainer_mode="colocate_async", filter_groups_metric="acc")
    rb._train_state_ready = True
    rb._refill_to_watermark = lambda: 0
    poll_once = rb.poll_once
    evictions_per_poll = []

    def poll_after_new_uniform_group(global_steps, poll_partition_id, target_count):
        # A continuously running rollout finishes a fresh no-signal group before every pass.
        uniform = PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[0.0, 0.0])
        _produce(partition_id, [uniform]).join_and_check()
        result = poll_once(global_steps, poll_partition_id, target_count)
        evictions_per_poll.append(result[1].get("validation/filter_groups/evicted_samples", 0))
        return result

    rb.poll_once = poll_after_new_uniform_group

    async def run():
        try:
            return await asyncio.wait_for(rb.sample(1, 2, partition_id), timeout=5)
        finally:
            rb._coordinator_task.cancel()

    try:
        batch, metrics, _count = asyncio.run(run())
        assert _uids_of(batch.keys) == {spec.uid for spec in mixed}
        assert evictions_per_poll == [1]
        assert metrics["validation/filter_groups/evicted_samples"] == 1
    finally:
        _clear_partition(partition_id)


def test_dapo_reward_metric_uses_canonical_rm_scores(tq_init, partition_id):
    same_reward = PromptSpec(
        uid=_uid(),
        status="finished",
        sessions=2,
        rewards=[0.0, 1.0],
        canonical_rewards=[[0.25, 0.75], [1.0]],
    )
    different_reward = PromptSpec(
        uid=_uid(),
        status="finished",
        sessions=2,
        rewards=[1.0, 1.0],
        canonical_rewards=[0.0, 1.0],
    )
    _produce(partition_id, [same_reward, different_reward]).join_and_check()

    rb = _make_rb(filter_groups_metric="reward", refill_fn=lambda _n: None)
    try:
        rb._sync_metadata_from_transfer_queue()
        filtered_uids, filtered_counts = rb._dapo_filtered_keys(partition_id)

        assert filtered_uids == {same_reward.uid}
        assert dict(filtered_counts) == {1.0: 1}
    finally:
        _clear_partition(partition_id)


def test_accumulate_eviction_metrics_weights_staleness_by_stale_count():
    from verl.trainer.ppo.v1.streaming_dataloader import _accumulate_eviction_metrics

    acc: dict = {}
    _accumulate_eviction_metrics(
        acc,
        {
            "training/off_policy/evicted_samples": 1,
            "training/off_policy/evicted_samples_staleness/mean": 10.0,
            "training/off_policy/evicted_samples_staleness/max": 10.0,
            "training/off_policy/evicted_samples_staleness/min": 10.0,
        },
    )
    _accumulate_eviction_metrics(acc, {"training/filter_groups/evicted_samples": 2})
    _accumulate_eviction_metrics(
        acc,
        {
            "training/off_policy/evicted_samples": 3,
            "training/off_policy/evicted_samples_staleness/mean": 2.0,
            "training/off_policy/evicted_samples_staleness/max": 3.0,
            "training/off_policy/evicted_samples_staleness/min": 1.0,
        },
    )

    assert acc["training/off_policy/evicted_samples"] == 4
    assert acc["training/off_policy/evicted_samples_staleness/mean"] == pytest.approx(4.0)
    assert acc["training/off_policy/evicted_samples_staleness/max"] == 10.0
    assert acc["training/off_policy/evicted_samples_staleness/min"] == 1.0
    assert acc["training/filter_groups/evicted_samples"] == 2


def test_dapo_reports_filtered_reward_value_breakdown(tq_init, partition_id):
    """The DAPO diagnostic maps each no-signal group's shared metric value to a count."""
    from verl.trainer.ppo.v1.streaming_dataloader import DAPO_FILTERED_REWARD_COUNTS_KEY

    # Two groups collapse to acc=0.0, one to acc=1.0; one mixed group survives filtering.
    all_zero_a = PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[0.0, 0.0])
    all_zero_b = PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[0.0, 0.0])
    all_one = PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[1.0, 1.0])
    mixed = PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[0.0, 1.0])
    _produce(partition_id, [all_zero_a, all_zero_b, all_one, mixed]).join_and_check()

    rb = _make_rb(trainer_mode="colocate_async", filter_groups_metric="acc")
    try:
        sampleable, metrics, ready = rb.poll_once(1, partition_id, 1)
        assert sampleable == {mixed.uid}
        assert ready is True
        assert metrics["validation/filter_groups/evicted_samples"] == 3
        assert metrics[DAPO_FILTERED_REWARD_COUNTS_KEY] == {0.0: 2, 1.0: 1}
    finally:
        _clear_partition(partition_id)


def test_sync_dapo_refills_twice_and_clears_surplus(tq_init, partition_id):
    all_same = PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[0.0, 0.0])
    mixed = PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[0.0, 1.0])
    _produce(partition_id, [all_same, mixed]).join_and_check()

    refiller = FakeRefiller(partition_id, global_steps=1, sessions=2, rewards=[0.0, 1.0])
    rb = _make_rb(refill_fn=refiller, filter_groups_metric="acc")
    try:
        batch, metrics = _run_sample(rb, global_steps=1, partition_id=partition_id, batch_size=2)
        sampled_uids = _uids_of(batch.keys)
        refill_uids = set(refiller.produced_uids)

        assert all_same.uid not in sampled_uids
        assert mixed.uid in sampled_uids
        assert refiller.calls == [2]
        assert len(sampled_uids & refill_uids) == 1
        assert metrics["validation/filter_groups/evicted_samples"] == 1
        assert metrics["validation/filter_groups/discarded_surplus_samples"] == 1

        surplus_uid = (refill_uids - sampled_uids).pop()
        remaining = tq.kv_list(partition_id=partition_id).get(partition_id, {})
        assert surplus_uid not in remaining
        assert _trajectory_key(surplus_uid, 0) not in remaining
        assert _trajectory_key(surplus_uid, 1) not in remaining
    finally:
        _clear_partition(partition_id)


def test_sync_dapo_and_failure_refill_credits_are_combined(tq_init, partition_id):
    all_same = PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[0.0, 0.0])
    empty_failure = PromptSpec(uid=_uid(), status="failure", sessions=0)
    mixed = PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[0.0, 1.0])
    _produce(partition_id, [all_same, empty_failure, mixed]).join_and_check()

    refiller = FakeRefiller(partition_id, global_steps=1, sessions=2, rewards=[0.0, 1.0])
    rb = _make_rb(
        refill_fn=refiller,
        filter_groups_metric="acc",
        sync_refill_failed_groups=True,
        train_batch_size=3,
    )
    try:
        batch, metrics = _run_sample(rb, global_steps=1, partition_id=partition_id, batch_size=3)
        sampled_uids = _uids_of(batch.keys)

        assert len(sampled_uids) == 3
        assert mixed.uid in sampled_uids
        assert all_same.uid not in sampled_uids
        assert empty_failure.uid not in sampled_uids
        assert refiller.calls == [3]
        assert metrics["validation/filter_groups/evicted_samples"] == 1
        assert metrics["validation/rollout_failure/evicted_samples"] == 1
        assert metrics["validation/filter_groups/discarded_surplus_samples"] == 1
    finally:
        _clear_partition(partition_id)


@pytest.mark.parametrize("sync_refill_failed_groups", [False, True])
def test_sync_dapo_filters_zero_variance_and_singleton_partial_failures(
    tq_init, partition_id, sync_refill_failed_groups
):
    from verl.trainer.ppo.v1.streaming_dataloader import DAPO_FILTERED_REWARD_COUNTS_KEY

    # Non-power-of-2 surviving count (3) with 0.1 also guards against float64 np.std rounding drift.
    zero_var_partial = PromptSpec(uid=_uid(), status="failure", sessions=3, rewards=[0.1, 0.1, 0.1])
    singleton_partial = PromptSpec(uid=_uid(), status="failure", sessions=1, rewards=[1.0])
    mixed_partial = PromptSpec(uid=_uid(), status="failure", sessions=2, rewards=[0.0, 1.0])
    singleton_finished = PromptSpec(uid=_uid(), status="finished", sessions=1, rewards=[1.0])
    _produce(partition_id, [zero_var_partial, singleton_partial, mixed_partial, singleton_finished]).join_and_check()

    refiller = FakeRefiller(partition_id, global_steps=1, sessions=2, rewards=[0.0, 1.0])
    rb = _make_rb(
        refill_fn=refiller,
        filter_groups_metric="acc",
        sync_refill_failed_groups=sync_refill_failed_groups,
        train_batch_size=4,
    )
    try:
        batch, metrics = _run_sample(rb, global_steps=1, partition_id=partition_id, batch_size=4)
        sampled_uids = _uids_of(batch.keys)

        assert len(sampled_uids) == 4
        assert mixed_partial.uid in sampled_uids
        assert singleton_finished.uid in sampled_uids
        assert zero_var_partial.uid not in sampled_uids
        assert singleton_partial.uid not in sampled_uids
        assert refiller.calls == [4]
        assert metrics["validation/filter_groups/evicted_samples"] == 2
        assert metrics[DAPO_FILTERED_REWARD_COUNTS_KEY] == {0.1: 1, 1.0: 1}
        assert "validation/rollout_failure/evicted_samples" not in metrics
        assert metrics["validation/filter_groups/discarded_surplus_samples"] == 2

        remaining = tq.kv_list(partition_id=partition_id).get(partition_id, {})
        assert not any(tq_schema.uid_of(k) in {zero_var_partial.uid, singleton_partial.uid} for k in remaining)
    finally:
        _clear_partition(partition_id)


def test_sync_dapo_reward_metric_handles_partial_and_empty_failures(tq_init, partition_id):
    zero_var_partial = PromptSpec(uid=_uid(), status="failure", sessions=2, canonical_rewards=[0.5, 0.5])
    singleton_partial = PromptSpec(uid=_uid(), status="failure", sessions=1, canonical_rewards=[1.0])
    mixed_partial = PromptSpec(uid=_uid(), status="failure", sessions=2, canonical_rewards=[0.0, 1.0])
    empty_failure = PromptSpec(uid=_uid(), status="failure", sessions=0)
    _produce(partition_id, [zero_var_partial, singleton_partial, mixed_partial, empty_failure]).join_and_check()

    rb = _make_rb(filter_groups_metric="reward", refill_fn=lambda _n: None)
    try:
        rb._sync_metadata_from_transfer_queue()
        filtered_uids, filtered_counts = rb._dapo_filtered_keys(partition_id)

        assert filtered_uids == {zero_var_partial.uid, singleton_partial.uid}
        assert dict(filtered_counts) == {0.5: 1, 1.0: 1}
    finally:
        _clear_partition(partition_id)


def test_async_dapo_does_not_double_evict_partial_failures(tq_init, partition_id):
    from verl.trainer.ppo.v1.streaming_dataloader import DAPO_FILTERED_REWARD_COUNTS_KEY

    partial_failure = PromptSpec(uid=_uid(), status="failure", sessions=2, rewards=[0.0, 0.0])
    partial_failure_no_metric = PromptSpec(uid=_uid(), status="failure", sessions=1)
    mixed_finished = PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[0.0, 1.0])
    _produce(partition_id, [partial_failure, partial_failure_no_metric, mixed_finished]).join_and_check()

    rb = _make_rb(trainer_mode="colocate_async", filter_groups_metric="acc")
    try:
        sampleable, metrics, ready = rb.poll_once(1, partition_id, 2)

        assert sampleable == {mixed_finished.uid}
        assert ready is False
        assert metrics["validation/rollout_failure/evicted_samples"] == 2
        assert "validation/filter_groups/evicted_samples" not in metrics
        assert DAPO_FILTERED_REWARD_COUNTS_KEY not in metrics
    finally:
        _clear_partition(partition_id)


def test_sync_dapo_does_not_refill_when_filtered_surplus_leaves_a_full_batch(tq_init, partition_id):
    all_same = PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[0.0, 0.0])
    mixed = [PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[0.0, 1.0]) for _ in range(2)]
    _produce(partition_id, [all_same, *mixed]).join_and_check()

    refiller = FakeRefiller(partition_id, global_steps=1, sessions=2, rewards=[0.0, 1.0])
    rb = _make_rb(
        refill_fn=refiller,
        filter_groups_metric="acc",
        train_batch_size=3,
    )
    try:
        batch, metrics = _run_sample(rb, global_steps=1, partition_id=partition_id, batch_size=2)

        assert _uids_of(batch.keys) == {spec.uid for spec in mixed}
        assert refiller.calls == []
        assert metrics["validation/filter_groups/evicted_samples"] == 1
    finally:
        _clear_partition(partition_id)


@pytest.mark.parametrize("early_uid", ["A", "C", "D"])
def test_sync_deterministic_dapo_preserves_next_step_prompts(tq_init, partition_id, early_uid):
    rb = _make_rb(filter_groups_metric="acc")
    rb._dispatch_order = defaultdict(dict)
    source = iter("ABCDEFG")
    dispatched = []
    pending = []

    def take(n):
        return tu.get_tensordict({"uid": [next(source) for _ in range(n)], "index": torch.arange(n)})

    def generate(batch):
        dispatched.append("".join(batch["uid"]))
        pending.extend(batch["uid"])

    rb.agent_loop_manager = SimpleNamespace(generate_sequences=generate)
    rb._refill_exact = lambda n: rb._submit_batch_to_rollout(take(n), partition_id)
    poll = rb._poll_and_evict

    def poll_with_completions(step, partition):
        # Finish one prompt a poll early. A's credit must survive until B finishes,
        # while C's credit must not consume E before D finishes.
        assert pending, "sampler stalled without any outstanding prompts"
        ready = [early_uid] if early_uid in pending else pending.copy()
        specs = []
        for uid in ready:
            pending.remove(uid)
            rewards = [1.0, 1.0] if uid in ("A", "C") else [0.0, 1.0]
            specs.append(PromptSpec(uid, "finished", sessions=2, global_steps=step, rewards=rewards))
        _produce(partition, specs).join_and_check()
        return poll(step, partition)

    rb._poll_and_evict = poll_with_completions
    try:
        for step, expected in [(1, "BD"), (2, "EF")]:
            batch, _, _ = asyncio.run(rb.sample(step, 2, partition_id, prompts=take(2)))
            assert batch.keys == [_trajectory_key(uid, i) for uid in expected for i in range(2)]
        assert dispatched == ["AB", "CD", "EF"]
    finally:
        _clear_partition(partition_id)


def test_sync_dapo_streams_refill_credit_with_bounded_inflight(tq_init, partition_id):
    all_same = PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[0.0, 0.0])
    slow_valid = PromptSpec(uid=_uid(), status="running", sessions=2, rewards=[0.0, 1.0])
    _produce(partition_id, [all_same, slow_valid]).join_and_check()

    refiller = FakeRefiller(partition_id, global_steps=1, sessions=2, rewards=[0.0, 1.0])
    # Sync DAPO is on-policy, so max_off_policy_strategy is irrelevant here; the default (drop) is a NO-OP.
    rb = _make_rb(
        refill_fn=refiller,
        filter_groups_metric="acc",
        train_batch_size=2,
        gen_batch_size=1,
        max_inflight_gen_batches=1,
    )
    consumer = SampleConsumer(rb, partition_id, batch_size=2, global_steps=1)
    try:
        consumer.start()
        deadline = time.time() + 5
        while len(refiller.calls) < 2 and consumer.is_alive() and time.time() < deadline:
            time.sleep(POLL_INTERVAL)

        # One original prompt remains in flight, so the 2x credit is dispatched one slot at a time.
        assert refiller.calls == [1, 1]
        assert consumer.is_alive()

        _set_prompt_status(partition_id, slow_valid.uid, "finished", global_steps=0)
        batch = consumer.result_or_raise()

        assert len(_uids_of(batch.keys)) == 2
        assert all_same.uid not in _uids_of(batch.keys)
        assert consumer.metrics is not None
        assert consumer.metrics["validation/filter_groups/evicted_samples"] == 1
        assert consumer.metrics["validation/filter_groups/discarded_surplus_samples"] == 1
    finally:
        _clear_partition(partition_id)


def test_sync_dapo_refills_a_whole_gen_batch_when_credit_is_smaller(tq_init, partition_id):
    all_same = PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[1.0, 1.0])
    mixed = [PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[0.0, 1.0]) for _ in range(3)]
    _produce(partition_id, [all_same, *mixed]).join_and_check()

    refiller = FakeRefiller(partition_id, global_steps=1, sessions=2, rewards=[0.0, 1.0])
    rb = _make_rb(refill_fn=refiller, filter_groups_metric="acc", train_batch_size=4, gen_batch_size=4)
    consumer = SampleConsumer(rb, partition_id, batch_size=4, global_steps=1)
    try:
        consumer.start()
        batch = consumer.result_or_raise(timeout=5)

        # One eviction earns 2 credits, which still dispatches one whole gen batch of 4.
        assert refiller.calls == [4]
        assert len(_uids_of(batch.keys)) == 4
        assert all_same.uid not in _uids_of(batch.keys)
        assert consumer.metrics is not None
        assert consumer.metrics["validation/filter_groups/evicted_samples"] == 1
        assert consumer.metrics["validation/filter_groups/discarded_surplus_samples"] == 3
    finally:
        _clear_partition(partition_id)


def test_sync_dapo_discards_unsent_credit_when_batch_fills(tq_init, partition_id):
    all_same = PromptSpec(uid=_uid(), status="finished", sessions=2, rewards=[0.0, 0.0])
    slow_valid = PromptSpec(uid=_uid(), status="running", sessions=2, rewards=[0.0, 1.0])
    _produce(partition_id, [all_same, slow_valid]).join_and_check()

    refiller = FakeRefiller(partition_id, global_steps=1, sessions=2, rewards=[0.0, 1.0])

    def refill_and_finish_original(num_prompts: int) -> int:
        result = refiller(num_prompts)
        _set_prompt_status(partition_id, slow_valid.uid, "finished", global_steps=0)
        return result

    rb = _make_rb(
        refill_fn=refill_and_finish_original,
        filter_groups_metric="acc",
        train_batch_size=2,
        gen_batch_size=1,
        max_inflight_gen_batches=1,
    )
    try:
        batch, metrics = _run_sample(rb, global_steps=1, partition_id=partition_id, batch_size=2)

        assert len(_uids_of(batch.keys)) == 2
        assert all_same.uid not in _uids_of(batch.keys)
        assert refiller.calls == [1]
        assert metrics["validation/filter_groups/evicted_samples"] == 1
        assert "validation/filter_groups/discarded_surplus_samples" not in metrics
    finally:
        _clear_partition(partition_id)


def test_overlapping_async_eviction_reasons_evict_once(tq_init, partition_id):
    stale_dapo = PromptSpec(uid=_uid(), status="finished", sessions=2, global_steps=0, rewards=[1.0, 1.0])
    _produce(partition_id, [stale_dapo]).join_and_check()

    rb = _make_rb(
        trainer_mode="colocate_async",
        max_off_policy_strategy="drop",
        max_off_policy_threshold=1,
        filter_groups_metric="acc",
    )
    try:
        sampleable, metrics, ready = rb.poll_once(5, partition_id, 1)
        assert sampleable == set()
        assert ready is False
        assert metrics["validation/off_policy/evicted_samples"] == 1
        assert metrics["validation/filter_groups/evicted_samples"] == 1
    finally:
        _clear_partition(partition_id)


# --------------------------------------------------------------------------- #
# Non-consuming async polls used by separate_async switching.
# --------------------------------------------------------------------------- #


def test_count_poll_evicts_stale_groups_without_consuming_fresh_groups(tq_init, partition_id):
    fresh = PromptSpec(uid=_uid(), status="finished", sessions=1, global_steps=5)
    stale = PromptSpec(uid=_uid(), status="finished", sessions=1, global_steps=0)
    _produce(partition_id, [fresh, stale]).join_and_check()

    rb = _make_rb(
        trainer_mode="colocate_async",
        max_off_policy_strategy="drop",
        max_off_policy_threshold=1,
    )
    try:
        sampleable, metrics, ready = rb.poll_once(5, partition_id, 0)
        assert sampleable == {fresh.uid}
        assert ready is True
        assert metrics["validation/off_policy/evicted_samples"] == 1
        remaining = tq.kv_list(partition_id=partition_id)[partition_id]
        assert fresh.uid in remaining
        assert stale.uid not in remaining
    finally:
        _clear_partition(partition_id)


@pytest.mark.parametrize(
    ("trainer_mode", "persists_fields"),
    [("sync", False), ("colocate_async", True)],
)
def test_register_prompts_marks_pending_groups(tq_init, trainer_mode, persists_fields):
    # Prompt fields are only persisted for the train partition.
    rb = _make_rb(trainer_mode=trainer_mode)
    rb.global_steps = 3
    uids = [_uid(), _uid()]
    batch = tu.get_tensordict({"uid": uids, "index": torch.tensor([0, 1])})
    try:
        rb._register_prompts(batch, "train")
        tags = tq.kv_list(partition_id="train").get("train", {})
        for uid in uids:
            assert tags[uid] == {"is_prompt": True, "status": "pending", "global_steps": 3}
        if persists_fields:
            stored = tq.kv_batch_get(keys=uids, partition_id="train")
            assert list(stored["index"]) == [0, 1]
    finally:
        tq.kv_clear(keys=uids, partition_id="train")


def test_sync_deterministic_refills_materialize_in_dispatch_order(tq_init, partition_id):
    rb = _make_rb()
    rb._dispatch_order = defaultdict(dict)
    dispatched = []
    rb.agent_loop_manager = SimpleNamespace(generate_sequences=dispatched.append)
    prompts = [PromptSpec(uid=_uid(), status="finished", sessions=n) for n in (12, 1, 2)]
    try:
        for chunk in (prompts[:2], prompts[2:]):
            batch = tu.get_tensordict({"uid": [spec.uid for spec in chunk], "index": torch.zeros(len(chunk))})
            rb._submit_batch_to_rollout(batch, partition_id)
        assert [b["__dispatch_index__"].tolist() for b in dispatched] == [[0, 1], [2]]
        _produce(partition_id, list(reversed(prompts))).join_and_check()
        batch = _sample(rb, partition_id, batch_size=3)
        assert batch.keys == [key for spec in prompts for key in spec.trajectory_keys]
    finally:
        _clear_partition(partition_id)


@pytest.mark.parametrize(
    "mode, deterministic", [("sync", False), ("sync", True), ("colocate_async", False), ("separate_async", False)]
)
@pytest.mark.parametrize("colocated", [False, True])
def test_validation_window_crosses_batches_and_counts_terminal_groups(tq_init, mode, deterministic, colocated):
    from unittest.mock import MagicMock

    import ray

    from verl.trainer.ppo.v1 import PPOTrainerSync

    actor = _make_rb(trainer_mode=mode)
    if deterministic:
        actor._dispatch_order = defaultdict(dict)
    trainer = object.__new__(PPOTrainerSync)
    trainer.config = OmegaConf.create(
        {
            "trainer": {"v1": {"max_inflight_val_prompts": 2}},
            "actor_rollout_ref": {"rollout": {"val_kwargs": {"n": 2}}},
            "data": {},
        }
    )
    trainer.global_steps = 5
    trainer.streaming_dataloader = MagicMock()
    trainer.reward_loop_manager = MagicMock()
    trainer.reward_loop_manager.reward_loop_worker_handles = None if colocated else []
    trainer.checkpoint_manager = MagicMock()
    trainer.val_dataloader = [
        {"raw_prompt": ["slow"], "__rollout_n__": [1]},
        {"raw_prompt": ["failed", "fast", "last"]},
    ]
    events = []
    uids = {}

    def generate(chunk):
        assert chunk["validate"] and chunk["global_steps"] == 5
        if deterministic:
            assert chunk["__dispatch_index__"].tolist() == list(range(len(events), len(events) + len(chunk)))
        for name, uid in zip(chunk["raw_prompt"], chunk["uid"], strict=True):
            events.append(name)
            uids[name] = uid
            # Hold the first prompt open until the final prompt has been admitted.
            if name == "slow":
                continue
            if name == "failed":
                _set_prompt_status("val", uid, "failure", 5)
                continue
            specs = [PromptSpec(uid, "finished", sessions=2)]
            if name == "last":
                specs.append(PromptSpec(uids["slow"], "finished"))
            _produce("val", specs).join_and_check()

    def step(global_steps, chunks, active):
        async def poll():
            return await asyncio.wait_for(actor.sample_validation(global_steps, chunks, active), timeout=5)

        assert len(active) == 2
        return ray.put(asyncio.run(poll()))

    actor.agent_loop_manager = MagicMock()
    actor.agent_loop_manager.generate_sequences.side_effect = generate
    trainer.streaming_dataloader.sample_validation.remote.side_effect = step
    trainer.checkpoint_manager.sleep_replicas.side_effect = lambda: events.append("sleep")
    trainer._compute_reward_colocate = lambda batch: batch
    counts = {}
    _clear_partition("val")
    try:
        batches = list(trainer._validation_batches(counts))
        assert events == ["slow", "failed", "fast", "last"] + (["sleep"] if colocated else [])
        assert list(counts.values()) == [1, 2, 2, 2]
        assert [len(batch) for batch in batches] == [2, 3]
        assert _uids_of(batches[0].keys) == {uids["fast"]}
        assert _uids_of(batches[1].keys) == {uids["slow"], uids["last"]}
        if deterministic:
            assert batches[1].keys == [
                _trajectory_key(uids["slow"], 0),
                _trajectory_key(uids["last"], 0),
                _trajectory_key(uids["last"], 1),
            ]
        if colocated:
            trainer.checkpoint_manager.update_weights.assert_called_once_with(global_steps=5)
        if mode != "sync":
            assert actor._validation_active
    finally:
        _clear_partition("val")


def test_validation_rejects_all_failed_window(tq_init):
    from unittest.mock import MagicMock

    import ray

    from verl.trainer.ppo.v1 import PPOTrainerSync

    actor = _make_rb()
    trainer = object.__new__(PPOTrainerSync)
    trainer.config = OmegaConf.create(
        {
            "trainer": {"v1": {"max_inflight_val_prompts": 2}, "log_val_generations": 0},
            "actor_rollout_ref": {"rollout": {"val_kwargs": {"n": 1}}},
            "data": {},
        }
    )
    trainer.global_steps = 5
    trainer.streaming_dataloader = MagicMock()
    trainer.reward_loop_manager = MagicMock()
    trainer.reward_loop_manager.reward_loop_worker_handles = []
    trainer.val_dataloader = [{"raw_prompt": ["a", "b", "c"]}]

    def fail_every_prompt(chunk):
        for uid in chunk["uid"]:
            _set_prompt_status("val", uid, "failure", 5)

    def step(global_steps, chunks, active):
        async def poll():
            return await asyncio.wait_for(actor.sample_validation(global_steps, chunks, active), timeout=5)

        return ray.put(asyncio.run(poll()))

    actor.agent_loop_manager = MagicMock()
    actor.agent_loop_manager.generate_sequences.side_effect = fail_every_prompt
    trainer.streaming_dataloader.sample_validation.remote.side_effect = step
    _clear_partition("val")
    try:
        with pytest.raises(RuntimeError, match="no completed sessions for 3 prompts"):
            trainer._validate()
    finally:
        _clear_partition("val")


def _sync_window_actor(limit, *, filter_groups=False, replace_failed=False):
    actor = _make_rb(train_batch_size=4, gen_batch_size=4, filter_groups_metric="acc" if filter_groups else None)
    actor.config = OmegaConf.create(
        {
            "trainer": {
                "v1": {
                    "sync": {"max_inflight_sessions": limit},
                    "sampler": {"sync_refill_failed_groups": replace_failed},
                }
            },
            "actor_rollout_ref": {"rollout": {"n": 2}},
            "algorithm": {"filter_groups": {"enable": filter_groups}},
            "data": {"train_batch_size": 4},
        }
    )
    actor._init_refill_policy()
    return actor


@pytest.mark.parametrize("limit", [False, 0, -1, 1, 2.5, "4"])
def test_sync_session_limit_requires_positive_whole_group_capacity(limit):
    with pytest.raises(ValueError, match="max_inflight_sessions"):
        _sync_window_actor(limit)


@pytest.mark.parametrize("option", ["filter_groups", "replace_failed"])
def test_sync_session_limit_rejects_replacement_modes(option):
    assert _sync_window_actor(None, **{option: True}).sync_session_limit is None
    with pytest.raises(ValueError, match="max_inflight_sessions"):
        _sync_window_actor(4, **{option: True})


def test_sync_session_limit_rejects_prompt_overrides_before_dispatch():
    actor = _sync_window_actor(4)
    actor._next_train_batch = lambda size: {"__rollout_n__": [1, 2, 2, 1]}
    with pytest.raises(ValueError, match="fixed rollout.n"):
        _run_sample(actor, global_steps=3, partition_id="train", batch_size=4)


def test_sync_window_rejects_wrong_batch_size_before_dispatch():
    actor = _sync_window_actor(4)
    with pytest.raises(ValueError, match="Expected 4 sync train prompts"):
        asyncio.run(actor.sample(3, 4, "train", tu.get_tensordict({"index": torch.arange(3)})))


@pytest.mark.parametrize("limit, expected", [(2, [1, 1, 1, 1]), (4, [2, 1, 1]), (5, [2, 1, 1]), (8, [4]), (12, [4])])
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("deterministic", [False, True])
def test_sync_window_refills_from_partial_sessions_in_one_training_batch(
    tq_init, limit, expected, explicit, deterministic
):
    from unittest.mock import MagicMock

    actor = _sync_window_actor(limit)
    if deterministic:
        actor._dispatch_order = defaultdict(dict)
    uids = [_uid() for _ in range(4)]
    batch = tu.get_tensordict({"uid": uids, "index": torch.arange(4)})
    tu.assign_non_tensor_data(batch, "global_steps", 3)
    actor._next_train_batch = MagicMock(return_value=batch)
    actor.agent_loop_manager = MagicMock()
    sent = []
    sizes = []

    def generate(chunk):
        assert chunk["global_steps"] == 3
        new = list(chunk["uid"])
        if deterministic:
            assert chunk["__dispatch_index__"].tolist() == list(range(len(sent), len(sent) + len(new)))
        sizes.append(len(new))
        sent.extend(new)
        assert sent == uids[: len(sent)]
        if limit in (4, 5) and len(sent) == 2:
            # Neither prompt is terminal. One settled session in each frees a whole group.
            for uid in new:
                _set_prompt_status("train", uid, "running", 3)
                tq.kv_put(
                    key=tq_schema.session_key(uid, 0), partition_id="train", tag=tq_schema.session_tag("finished", 0)
                )
            return
        if limit in (4, 5) and len(sent) == 4:
            new += uids[:2]
        _produce("train", [PromptSpec(uid, "finished", sessions=2, global_steps=3) for uid in new]).join_and_check()

    actor.agent_loop_manager.generate_sequences.side_effect = generate
    _clear_partition("train")
    try:
        request = actor.sample(3, 4, "train", batch if explicit else None)
        result, _, _ = asyncio.run(asyncio.wait_for(request, timeout=10))
        if explicit:
            actor._next_train_batch.assert_not_called()
        else:
            actor._next_train_batch.assert_called_once_with(4)
        assert sizes == expected
        assert sent == uids
        expected_keys = [_trajectory_key(uid, j) for uid in uids for j in range(2)]
        if deterministic:
            assert result.keys == expected_keys
        else:
            assert set(result.keys) == set(expected_keys)
        assert len(result.keys) == 8
        assert {tag["global_steps"] for tag in result.tags} == {3}
    finally:
        _clear_partition("train")
