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
"""trainer.deterministic_batch_order: a training batch's order does not depend on rollout completion order."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta

from verl.trainer.ppo.v1 import tq_schema
from verl.trainer.ppo.v1.trainer_base import PPOTrainer


def _config(order=False, full_determinism=False, n=2, mini_batch=4):
    return OmegaConf.create(
        {
            "trainer": {"deterministic_batch_order": order, "critic_warmup": 0},
            "actor_rollout_ref": {
                "rollout": {"full_determinism": full_determinism, "n": n},
                "actor": {"ppo_mini_batch_size": mini_batch},
            },
        }
    )


@pytest.mark.parametrize(
    "order,full_determinism,expected", [(False, False, False), (True, False, True), (False, True, True)]
)
def test_flag_and_full_determinism_enable_it(order, full_determinism, expected):
    assert tq_schema.deterministic_batch_order(_config(order, full_determinism)) is expected


def test_isoexec_enables_it():
    config = _config()
    config.isoexec = {"enable": True}
    assert tq_schema.deterministic_batch_order(config) is True


def test_flag_absent_is_off():
    assert tq_schema.deterministic_batch_order(OmegaConf.create({})) is False


def test_sequential_uid_is_a_valid_key_prefix():
    uid = tq_schema.sequential_prompt_uid(12)
    assert "_" not in uid
    assert tq_schema.parse_trajectory_key(tq_schema.trajectory_key(uid, 3, 0)) == (uid, 3, 0)
    # Lexicographic order of uids is the prompt sequence order.
    assert sorted(tq_schema.sequential_prompt_uid(i) for i in (10, 2, 100)) == [
        tq_schema.sequential_prompt_uid(i) for i in (2, 10, 100)
    ]


def test_order_key_is_numeric_in_session_and_index():
    uid = tq_schema.sequential_prompt_uid(0)
    keys = [tq_schema.trajectory_key(uid, s, i) for s, i in [(10, 0), (2, 1), (2, 0)]] + ["other"]
    assert sorted(keys, key=tq_schema.trajectory_order_key) == [
        tq_schema.trajectory_key(uid, 2, 0),
        tq_schema.trajectory_key(uid, 2, 1),
        tq_schema.trajectory_key(uid, 10, 0),
        "other",
    ]


def _trainer(config, dp_size=2):
    infos = [SimpleNamespace(dp_rank=r) for r in range(dp_size)]
    wg = SimpleNamespace(_dispatch_info={"actor": infos})
    return SimpleNamespace(
        config=config,
        actor_rollout_wg=wg,
        tokenizer=SimpleNamespace(eos_token_id=0),
        use_critic=False,
        global_steps=1,
        _get_required_batch_multiple=lambda dp: PPOTrainer._get_required_batch_multiple(
            SimpleNamespace(config=config, use_critic=False, global_steps=1), dp
        ),
    )


def _batch(order):
    rows = [(p, s) for p in range(4) for s in range(2)]
    seq_len = {row: 100 + 7 * (i % 3) for i, row in enumerate(rows)}  # ties across rows on purpose
    rows = [rows[i] for i in order]
    keys = [tq_schema.trajectory_key(tq_schema.sequential_prompt_uid(p), s, 0) for p, s in rows]
    tags = [{"seq_len": seq_len[row]} for row in rows]
    return KVBatchMeta(keys=keys, tags=tags, partition_id="train")


def test_balanced_order_ignores_arrival_order():
    trainer = _trainer(_config(order=True))
    results = set()
    for seed in range(5):
        order = list(range(8))
        random.Random(seed).shuffle(order)
        batch = PPOTrainer._balance_batch(trainer, _batch(order), metrics={})
        results.add(tuple(batch.keys))
    assert len(results) == 1


def test_without_the_flag_arrival_order_still_matters():
    trainer = _trainer(_config(order=False))
    results = {
        tuple(PPOTrainer._balance_batch(trainer, _batch(order), metrics={}).keys)
        for order in (list(range(8)), list(reversed(range(8))))
    }
    assert len(results) == 2


def test_dataloader_names_prompts_by_sequence():
    from verl.trainer.ppo.v1.streaming_dataloader import StreamingDataloader

    loader = object.__new__(StreamingDataloader)
    loader.config = _config(order=True)
    loader._prompt_sequence = 0
    loader.train_dataloader = [{"raw_prompt": np.array(["a", "b"], dtype=object)}] * 2
    loader.train_dataloader_it = None
    loader.input_exhausted = False
    loader._is_custom_dataloader = lambda: False
    first = loader._fetch_one_gen_batch()["uid"]
    second = loader._fetch_one_gen_batch()["uid"]
    assert list(first) + list(second) == [tq_schema.sequential_prompt_uid(i) for i in range(4)]


def test_request_ids_and_seeds_are_stable_and_distinct_per_sample():
    pytest.importorskip("vllm")
    from verl.experimental.agent_loop.agent_loop import deterministic_request_id
    from verl.workers.rollout.vllm.vllm_async_server import deterministic_request_seed

    uid = tq_schema.sequential_prompt_uid(0)
    ids = [deterministic_request_id(0, uid, s) for s in range(4)]
    assert len(set(ids)) == 4
    assert deterministic_request_id(7) == "det-7"
    seeds = [deterministic_request_seed(i, 42) for i in ids]
    assert len(set(seeds)) == 4
    assert seeds == [deterministic_request_seed(i, 42) for i in ids]
    assert all(0 <= s < 2**31 for s in seeds)


def test_sample_key_is_stable_per_sample_step_and_phase():
    from verl.experimental.agent_loop.agent_loop import stable_sample_key

    uid = tq_schema.sequential_prompt_uid(3)
    train = {"step": 5, "sample_index": 0, "validate": False}
    keys = [stable_sample_key(train, uid, s) for s in range(4)]
    assert len(set(keys)) == 4
    assert keys == [stable_sample_key(dict(train), uid, s) for s in range(4)]
    assert keys[0] == f"train:5:{uid}:0"
    # another step or validation never reuses a key
    assert stable_sample_key({**train, "step": 6}, uid, 0) != keys[0]
    assert stable_sample_key({**train, "validate": True}, uid, 0) != keys[0]
    # without a session index (legacy agent loop path) the trajectory's sample index names the sample
    assert stable_sample_key({**train, "sample_index": 9}, uid, None) == f"train:5:{uid}:9"
