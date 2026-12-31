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
"""colocate_async + session watermark + ``max_off_policy_strategy=wait``: finished-group backlog and staleness.

A toy rollout drives the real refill / readiness / selection code of ``StreamingDataloaderAsync``:
every 4th prompt runs for ``LONG`` coordinator ticks, the others finish in one tick. Rollout only
progresses while the trainer is waiting in ``sample`` (colocated engines sleep during training), and
the watermark refill keeps running on every tick, as in ``_coordinator_step``.
"""

from collections import defaultdict

import pytest
from omegaconf import OmegaConf

from verl.trainer.ppo.v1.streaming_dataloader import StreamingDataloaderAsync

BATCH, LONG, THRESHOLD, STEPS = 2, 8, 2, 30


def _actor(trainer_mode, strategy):
    actor = object.__new__(StreamingDataloaderAsync)
    actor._validation_active = False
    actor.trainer_mode = trainer_mode
    actor.max_off_policy_strategy = strategy
    actor.max_off_policy_threshold = THRESHOLD
    actor.config = OmegaConf.create(
        {
            "trainer": {"v1": {trainer_mode: {"watermark_batches": 2, "max_outstanding_batches": 2}}},
            "data": {"train_batch_size": BATCH},
            "actor_rollout_ref": {"rollout": {"n": 1}},
        }
    )
    actor._init_refill_policy()
    for name in ("pending_keys", "running_keys", "finished_keys", "failure_keys"):
        setattr(actor, name, defaultdict(set))
    for name in ("running_session_keys", "finished_session_keys", "failure_session_keys"):
        setattr(actor, name, defaultdict(set))
    actor.prompt_global_steps = defaultdict(dict)
    actor.partitions = defaultdict(dict)
    actor.input_exhausted = False
    actor.global_steps = 0
    return actor


def _run(trainer_mode, strategy):
    actor = _actor(trainer_mode, strategy)
    remaining, counter = {}, [0]

    def refill_exact(num_prompts):
        for _ in range(num_prompts):
            uid = f"p{counter[0]}"
            remaining[uid] = LONG if counter[0] % 4 == 0 else 1
            counter[0] += 1
            actor.running_keys["train"].add(uid)
            actor.prompt_global_steps["train"][uid] = actor.global_steps
        return num_prompts

    actor._refill_exact = refill_exact
    spans, backlog = [], []
    for step in range(1, STEPS + 1):
        actor.global_steps = step
        while True:
            sampleable = set(actor.finished_keys["train"])
            if strategy == "drop":
                stale = actor._stale_terminal_keys(step, "train")
                actor.finished_keys["train"] -= stale
                sampleable -= stale
            if actor._has_enough_samples(step, "train", BATCH, sampleable):
                break
            actor._refill_to_watermark()
            for uid in list(actor.running_keys["train"]):
                remaining[uid] -= 1
                if remaining[uid] == 0:
                    actor.running_keys["train"].discard(uid)
                    actor.finished_keys["train"].add(uid)
        backlog.append(len(actor.finished_keys["train"]))
        selected, _, prompt_steps = actor._select_prompt_uids("train", sampleable, BATCH)
        spans += [step - prompt_steps[uid] + 1 for uid in selected]
        actor.finished_keys["train"] -= set(selected)
        actor._refill_to_watermark()  # the coordinator keeps refilling while the trainer trains
    return spans, backlog


@pytest.mark.parametrize(
    ("trainer_mode", "strategy"),
    [("colocate_async", "wait"), ("colocate_async", "drop"), ("separate_async", "wait")],
)
def test_finished_backlog_and_staleness_stay_bounded(trainer_mode, strategy):
    """Without an outstanding cap, colocate_async + wait kept refilling while sampling was blocked on an overdue
    group: the finished backlog grew every step (251 groups after 30 steps) and sampled spans reached 24."""
    spans, backlog = _run(trainer_mode, strategy)
    assert max(backlog) <= 2 * BATCH, backlog
    assert max(spans) <= THRESHOLD + 1, spans
