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

from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

# Preserve the trainer module's native backend initialization order.
from verl.trainer.ppo.v1.trainer_base import KVBatchMeta, PPOTrainer


class Trainer(PPOTrainer):
    def on_step_end(self):
        pass

    def on_sample_end(self):
        pass


class StoredBatch(dict):
    def to_padded_tensor(self):
        return TensorDict(
            {key: torch.stack(value.unbind()) if value.is_nested else value for key, value in self.items()},
            batch_size=[2],
        )


def nested(rows):
    return torch.nested.as_nested_tensor([torch.tensor(row, dtype=torch.float32) for row in rows], layout=torch.jagged)


def setup_batch(use_critic, use_reference, rollout_log_probs, use_kl=False):
    trainer = Trainer.__new__(Trainer)
    trainer.use_critic = use_critic
    trainer.use_reference_policy = use_reference
    trainer._rollout_moe_lb_metrics_accumulator = {}
    trainer._get_n_gpus_for_throughput = lambda: 8
    trainer.config = OmegaConf.create(
        {
            "algorithm": {
                "adv_estimator": "gae" if use_critic else "grpo",
                "gamma": 1.0,
                "lam": 1.0,
                "use_kl_in_reward": use_kl,
                "rollout_correction": None,
            },
            "actor_rollout_ref": {"rollout": {"calculate_log_probs": rollout_log_probs, "n": 2}, "model": {}},
        }
    )
    meta = KVBatchMeta(
        partition_id="train",
        keys=["7_0_0", "7_1_0"],
        tags=[{"min_global_steps": 0, "max_global_steps": 0}] * 2,
    )
    fields = {
        "uid": torch.tensor([7, 7]),
        "response_mask": nested([[1, 1], [1, 1]]),
        "rm_scores": nested([[0, 1], [0, 3]]),
        "old_log_probs": nested([[0, 0], [0, 0]]),
    }
    if use_critic:
        fields["values"] = nested([[0, 0], [0, 0]])
    if use_reference:
        fields["ref_log_prob"] = nested([[0, 0], [0, 0]])
    if rollout_log_probs:
        fields["rollout_log_probs"] = nested([[0, 0], [0, 0]])
    return trainer, meta, fields


def strict_get(fields):
    def get(*, keys, partition_id, select_fields, **kwargs):
        missing = set(select_fields) - fields.keys()
        if missing:
            raise ValueError(f"Fields not ready: {missing}")
        return StoredBatch({name: fields[name] for name in select_fields})

    return get


@pytest.mark.parametrize("use_critic", [False, True])
@pytest.mark.parametrize("use_reference", [False, True])
@pytest.mark.parametrize("rollout_log_probs", [False, True])
def test_advantage_reads_only_enabled_fields(use_critic, use_reference, rollout_log_probs):
    trainer, meta, fields = setup_batch(use_critic, use_reference, rollout_log_probs)
    written = {}

    def put(*, fields, **kwargs):
        written.update(fields)
        return meta

    with (
        patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_get", side_effect=strict_get(fields)),
        patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_put", side_effect=put),
    ):
        assert trainer._compute_advantage(meta, {}) is meta
    advantages = torch.stack(written["advantages"].unbind())
    returns = torch.stack(written["returns"].unbind())
    assert torch.isfinite(advantages).all() and torch.isfinite(returns).all()
    if not use_critic:
        assert (advantages[0] < 0).all() and (advantages[1] > 0).all()
        torch.testing.assert_close(returns, advantages)
    else:
        torch.testing.assert_close(returns, torch.tensor([[1.0, 1.0], [3.0, 3.0]]))


@pytest.mark.parametrize("use_critic", [False, True])
@pytest.mark.parametrize("use_kl", [False, True])
def test_metrics_reads_only_produced_critic_and_kl_fields(use_critic, use_kl):
    trainer, meta, fields = setup_batch(use_critic, True, True, use_kl)
    fields.update(
        prompts=nested([[1, 2], [1, 2]]),
        responses=nested([[3, 4], [5, 6]]),
        advantages=nested([[-1, -1], [1, 1]]),
        returns=nested([[1, 1], [3, 3]]),
        num_turns=torch.tensor([1, 1]),
    )
    if use_kl:
        fields["token_level_rewards"] = nested([[0, 0.5], [0, 2.5]])
    metrics = {}
    with patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_get", side_effect=strict_get(fields)):
        trainer._compute_metrics(meta, metrics, {"step": 1.0}, global_steps=1, epoch=0)
    assert metrics["training/global_step"] == 1
    assert metrics["critic/score/mean"] == 2.0
    assert metrics["critic/rewards/mean"] == (1.5 if use_kl else 2.0)
