# Copyright 2026 Individual Contributor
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

"""CPU checks for V1 group replay and history-anchored GRPO."""

import uuid
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import transfer_queue as tq
from hydra import compose, initialize_config_module
from transfer_queue import KVBatchMeta

from verl.trainer.ppo import core_algos
from verl.trainer.ppo.v1 import PPOTrainerColocateAsync, PPOTrainerSeparateAsync, PPOTrainerSync
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict


@pytest.fixture(scope="module")
def queue():
    tq.init()
    yield
    tq.close()


def _trainer(cls=PPOTrainerSync, *overrides):
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        config = compose(
            config_name="ppo_trainer",
            overrides=[
                "algorithm.adv_estimator=grpo",
                "critic.enable=false",
                "actor_rollout_ref.rollout.name=vllm",
                "actor_rollout_ref.rollout.n=2",
                *overrides,
            ],
        )
    config.algorithm.rollout_correction = None
    trainer = cls.__new__(cls)
    PPOTrainer.__init__(trainer, config)
    return trainer


def _put_group(uid, scores, *, prompt=42, version=0, partition=None):
    keys, tags, rows = [], [], []
    for session, reward in enumerate(scores):
        length = session + 2
        keys.append(f"{uid}_{session}_0")
        tags.append({"seq_len": length + 1, "min_global_steps": version, "max_global_steps": version})
        rows.append(
            {
                "uid": uid,
                "prompts": torch.tensor([prompt]),
                "responses": torch.arange(length),
                "response_mask": torch.ones(length, dtype=torch.long),
                "rm_scores": torch.tensor([0.0] * (length - 1) + [float(reward)]),
                "rollout_log_probs": torch.full((length,), -float(prompt)),
            }
        )
    batch = KVBatchMeta(keys=keys, tags=tags, partition_id=partition or uuid.uuid4().hex)
    tq.kv_batch_put(keys=keys, partition_id=batch.partition_id, fields=list_of_dict_to_tensordict(rows), tags=tags)
    return batch


def _step(trainer, batch, version):
    """Exercise the shared step and real queue, with no rollout servers or model workers."""
    trainer.config.algorithm.rollout_correction = {"bypass_mode": True}
    trainer.on_sample_begin = lambda: None
    trainer.on_sample_end = lambda: None
    trainer.reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=[])
    trainer._update_actor = lambda batch, metrics: batch
    trainer.global_steps = version + 1
    trainer._sample_replay = lambda **kwargs: (batch, {}, 0)
    metrics = {}
    result = trainer._step_once(metrics, {}, sample_batch_size=1)
    return result, metrics


@pytest.mark.parametrize("normalize", [False, True])
def test_default_off_grpo_bytes(normalize):
    rewards = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    mask = torch.tensor([[1, 0], [1, 1], [1, 0], [1, 1]])
    result = core_algos.compute_grpo_outcome_advantage(
        rewards, mask, np.array(["a", "a", "b", "b"]), norm_adv_by_std_in_grpo=normalize
    )
    expected = torch.tensor([-0.5, 0.5, 0.0, 0.0])
    if normalize:
        expected[:2] /= torch.sqrt(torch.tensor(0.5)) + 1e-6
    expected = expected[:, None] * mask
    for tensor in result:
        assert tensor.numpy().tobytes() == expected.numpy().tobytes()


@pytest.mark.parametrize("cls", [PPOTrainerSync, PPOTrainerColocateAsync, PPOTrainerSeparateAsync])
def test_default_off_v1_bytes(queue, cls):
    trainer = _trainer(cls)
    for name in ("popo", "hadw"):
        assert not trainer.config.trainer.v1.get(name, {}).get("enable", False)
    batch, metrics = _step(trainer, _put_group("a", [0, 1]), 0)
    assert batch.keys == ["a_0_0", "a_1_0"]
    result = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id)
    expected = torch.tensor([-0.5, -0.5, 0.5, 0.5, 0.5]) / (torch.sqrt(torch.tensor(0.5)) + 1e-6)
    for name in ("advantages", "returns"):
        assert result[name].offsets().tolist() == [0, 2, 5]
        assert result[name].values().numpy().tobytes() == expected.numpy().tobytes()
    assert metrics == {}


def test_popo_priority_and_deterministic_whole_groups():
    from verl.trainer.ppo.popo_buffer import POPOBuffer

    buffer = POPOBuffer(capacity=5, max_staleness=4)
    for uid, rewards, step in [
        ("fail", [0, 0], 5),
        ("pass", [1, 1], 5),
        ("high", [0, 1], 5),
        ("low", [0, 0.2], 5),
        ("old", [0, 1], 1),
    ]:
        buffer.add_group(uid, [uid, uid], rewards, step)

    def draws(seed):
        rng = np.random.default_rng(seed)
        return [buffer.sample_groups(1, 5, rng)[0].prompt_uid for _ in range(500)]

    observed = draws(123)
    assert observed == draws(123)
    assert observed.count("high") > observed.count("low") > observed.count("fail") == 0
    assert observed.count("high") > observed.count("old") > observed.count("pass") == 0
    groups = buffer.sample_groups(10, 5, np.random.default_rng(7))
    assert len(groups) == len({group.prompt_uid for group in groups}) == 3
    assert all(group.trajectories == [group.prompt_uid] * 2 for group in groups)
    priorities = {group.prompt_uid: group.priority_score for group in groups}
    assert priorities == pytest.approx({"high": 0.5, "low": 0.1, "old": 0.1})
    assert buffer.stats(5) == {"buffer_size": 5, "mean_staleness": 0.8, "effective_group_ratio": 0.6}


def test_popo_fifo_and_out_of_order_staleness():
    from verl.trainer.ppo.popo_buffer import POPOBuffer

    buffer = POPOBuffer(capacity=2, max_staleness=2)
    rng = np.random.default_rng(7)
    for uid, step in [("evicted", 5), ("new", 5), ("old", 3)]:
        buffer.add_group(uid, [uid], [0, 1], step)
        assert len(buffer) <= 2
    assert {group.prompt_uid for group in buffer.sample_groups(3, 5, rng)} == {"new", "old"}
    assert [group.prompt_uid for group in buffer.sample_groups(3, 6, rng)] == ["new"]
    assert len(buffer) == 1
    assert buffer.sample_groups(3, 8, rng) == []
    assert buffer.stats(8) == {"buffer_size": 0, "mean_staleness": 0, "effective_group_ratio": 0}


def test_hadw_direction_clipping_ema_and_mask():
    prior, current = torch.tensor([0.0, 1.0]), torch.tensor([1.0, 0.0])
    advantage = torch.tensor([[1.0, -1.0, 8.0], [1.0, -1.0, -9.0]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 0]])
    for step in range(6):
        result, updated = core_algos.apply_hadw_reweighting(
            advantage, mask, prior, current, alpha=0.75, w_min=0.8, w_max=1.2
        )
        weights = result[:, :2] / advantage[:, :2]
        assert torch.all((weights >= 0.8) & (weights <= 1.2))
        if step == 0:
            torch.testing.assert_close(weights, torch.tensor([[0.8, 1.2], [1.2, 0.8]]))
        assert result[:, -1].numpy().tobytes() == bytes(8)
        assert torch.isfinite(result).all()
        torch.testing.assert_close(updated, 0.75 * prior + 0.25 * current)
        assert torch.all((updated - current).abs() < (prior - current).abs())
        prior = updated


@pytest.mark.parametrize("rate", [0.0, 1.0])
def test_hadw_singleton_sequence(rate):
    advantage = torch.tensor([2.0])
    result, updated = core_algos.apply_hadw_reweighting(
        advantage, torch.ones(1), torch.tensor([rate]), torch.tensor([rate])
    )
    assert torch.equal(result, advantage)
    assert updated.item() == rate


@pytest.mark.parametrize("kwargs", [{"alpha": -0.1}, {"w_min": 2, "w_max": 1}, {"w_max": float("inf")}])
def test_hadw_invalid_settings(kwargs):
    vector = torch.ones(1)
    with pytest.raises(ValueError, match="HA-DW"):
        core_algos.apply_hadw_reweighting(vector, vector, vector, vector, **kwargs)


def test_v1_history_survives_uid_changes_and_preserves_returns(queue):
    trainer = _trainer(PPOTrainerSync, "trainer.v1.hadw.enable=true", "trainer.v1.hadw.alpha=0.5")
    trainer._compute_advantage(_put_group("first", [0, 0]), {})
    assert list(trainer.hadw_history.values()) == [0.25]
    batch = _put_group("second", [1, 0])
    trainer._compute_advantage(batch, {})
    assert list(trainer.hadw_history.values()) == [0.375]
    result = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id)
    returns = result["returns"].values()
    assert returns[0].item() == pytest.approx(0.5 / (np.sqrt(0.5) + 1e-6))
    torch.testing.assert_close(result["advantages"].values(), returns * torch.exp(-0.25 * returns.sign()))


def test_v1_replay_survives_queue_cleanup_and_rescores_complete_groups(queue):
    trainer = _trainer(PPOTrainerSync, "trainer.v1.popo.enable=true", "trainer.v1.hadw.enable=true")
    source = _put_group("first", [1, 0, 0], prompt=17)
    batch, metrics = _step(trainer, source, 0)
    assert metrics["popo/replayed_groups"] == 0
    assert metrics["popo/buffer_size"] == 1
    before = trainer.hadw_history.copy()
    tq.kv_clear(keys=batch.keys, partition_id=batch.partition_id)
    target = _put_group("second", [0, 0], prompt=23, version=1, partition=source.partition_id)
    batch, metrics = _step(trainer, target, 1)
    assert metrics["popo/replayed_groups"] == 1
    assert metrics["popo/batch_effective_group_ratio"] == 1
    assert trainer.hadw_history == before
    assert len(batch) == 3
    assert all(tag["min_global_steps"] == 0 and tag["popo_replay"] for tag in batch.tags)
    assert not set(target.keys).intersection(tq.kv_list()[batch.partition_id])
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id)
    assert list(data["uid"]) == [key.split("_")[0] for key in batch.keys]
    assert data["old_log_probs"].values().tolist() == [-17.0] * 9
    assert data["advantages"].offsets().tolist() == [0, 2, 5, 9]
    assert torch.isfinite(data["advantages"].values()).all()

    stale = _put_group("third", [1, 1], version=3)
    batch, metrics = _step(trainer, stale, 3)
    assert batch.keys == stale.keys
    assert metrics["popo/buffer_size"] == metrics["popo/replayed_groups"] == 0
    assert metrics["popo/batch_effective_group_ratio"] == 0


def test_v1_popo_uses_only_final_session_rewards(queue):
    trainer = _trainer(PPOTrainerSync, "trainer.v1.popo.enable=true")
    source = _put_group("multi", [1, 0, 0])
    fields = tq.kv_batch_get(keys=source.keys, partition_id=source.partition_id)
    tq.kv_clear(keys=source.keys, partition_id=source.partition_id)
    source.keys = ["multi_0_0", "multi_1_0", "multi_0_1"]
    tq.kv_batch_put(keys=source.keys, partition_id=source.partition_id, fields=fields, tags=source.tags)
    batch, metrics = _step(trainer, source, 0)
    assert metrics["popo/buffer_size"] == 0
    assert batch.keys == source.keys
    assert trainer.hadw_history is None


def test_popo_zero_signal_and_refresh():
    from verl.trainer.ppo.popo_buffer import POPOBuffer

    buffer = POPOBuffer(capacity=1, max_staleness=0)
    rng = np.random.default_rng(0)
    buffer.add_group("a", ["old"], [0.1, 0.1, 0.1], 4)
    assert buffer.sample_groups(1, 4, rng) == []
    buffer.add_group("a", ["new"], [0, 1], 5)
    assert buffer.sample_groups(1, 5, rng)[0].trajectories == ["new"]
    assert buffer.sample_groups(1, 6, rng) == []
