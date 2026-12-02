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

import math
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import NonTensorStack, TensorDict
from transfer_queue import KVBatchMeta

from verl.trainer.ppo.core_algos import PROMPT_LOSS_AGG_MODES
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer, ReplayBufferAsync
from verl.trainer.ppo.v1.trainer_base import PPOTrainer, apply_greedy_sampling_params
from verl.utils import tensordict_utils as tu
from verl.workers.engine_workers import TrainingWorker


def test_greedy_reward_baseline_does_not_request_score_centering_heads():
    params = {"top_p": 0.9, "top_k": 64, "temperature": 1.0, "topk_log_probs": 128, "logprobs": True}
    apply_greedy_sampling_params(params)
    assert params == {"top_p": 1.0, "top_k": -1, "temperature": 0, "logprobs": True}


class _StubTrainer(PPOTrainer):
    def on_step_end(self):
        pass

    def on_sample_end(self):
        pass


class _CustomSampler:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _trainer_with_filter_groups(filter_groups: dict, trainer_mode: str = "sync") -> _StubTrainer:
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.trainer_mode = trainer_mode
    trainer.config = OmegaConf.create(
        {
            "algorithm": {"filter_groups": filter_groups},
            "data": {"train_batch_size": 64, "gen_batch_size": 8},
            "reward": {"reward_model": {"enable": False, "enable_resource_pool": False}},
            "trainer": {
                "v1": {
                    trainer_mode: {},
                    "sampler": {
                        "custom_sampler": None,
                        "max_off_policy_threshold": 1,
                        "max_off_policy_strategy": "drop",
                        "sampler_kwargs": {},
                    },
                }
            },
        }
    )
    return trainer


def test_builtin_sampler_class_follows_trainer_mode():
    sync_sampler = _trainer_with_filter_groups({"enable": False}, trainer_mode="sync")._build_replay_buffer()
    async_samplers = [
        _trainer_with_filter_groups({"enable": True, "metric": "acc"}, trainer_mode=mode)._build_replay_buffer()
        for mode in ("colocate_async", "separate_async")
    ]

    assert type(sync_sampler) is ReplayBuffer
    assert all(type(sampler) is ReplayBufferAsync for sampler in async_samplers)
    assert all(sampler.filter_groups_metric == "acc" for sampler in async_samplers)
    assert all(sampler.train_batch_size is None for sampler in async_samplers)
    assert all(sampler.gen_batch_size is None for sampler in async_samplers)


def test_custom_sampler_skips_builtin_filter_groups_validation():
    trainer = _trainer_with_filter_groups({"enable": True, "metric": "acc"})
    trainer.config.trainer.v1.sampler.custom_sampler = {"path": "custom.py", "name": "CustomSampler"}

    with (
        patch("verl.trainer.ppo.v1.trainer_base.load_extern_type", return_value=_CustomSampler),
        patch.object(trainer, "_resolve_filter_groups_metric") as resolve_filter_groups_metric,
    ):
        sampler = trainer._build_replay_buffer()

    resolve_filter_groups_metric.assert_not_called()
    assert isinstance(sampler, _CustomSampler)
    assert "filter_groups_metric" not in sampler.kwargs
    assert "train_batch_size" not in sampler.kwargs
    assert "gen_batch_size" not in sampler.kwargs
    assert "max_inflight_gen_batches" not in sampler.kwargs
    assert "sync_refill_failed_groups" not in sampler.kwargs


@pytest.mark.parametrize("trainer_mode", ["sync", "colocate_async", "separate_async"])
def test_builtin_sampler_poll_interval_defaults_to_two_seconds(trainer_mode):
    sampler = _trainer_with_filter_groups({"enable": False}, trainer_mode=trainer_mode)._build_replay_buffer()

    assert sampler.poll_interval == 2.0


@pytest.mark.parametrize("trainer_mode", ["sync", "colocate_async", "separate_async"])
def test_builtin_sampler_uses_configured_poll_interval(trainer_mode):
    trainer = _trainer_with_filter_groups({"enable": False}, trainer_mode=trainer_mode)
    trainer.config.trainer.v1.sampler.poll_interval = 0.1

    assert trainer._build_replay_buffer().poll_interval == 0.1


@pytest.mark.parametrize("trainer_mode", ["sync", "separate_async"])
@pytest.mark.parametrize(
    "poll_interval", [0, 0.0, -1.0, -math.inf, math.inf, math.nan, "inf", "nan"], ids=lambda v: f"{v!r}"
)
def test_builtin_sampler_rejects_invalid_poll_interval(poll_interval, trainer_mode):
    """0, negative, infinite and nan intervals fail before the replay buffer is constructed."""
    trainer = _trainer_with_filter_groups({"enable": False}, trainer_mode=trainer_mode)
    trainer.config.trainer.v1.sampler.poll_interval = poll_interval
    buffer_cls = "ReplayBuffer" if trainer_mode == "sync" else "ReplayBufferAsync"

    with (
        patch(f"verl.trainer.ppo.v1.trainer_base.{buffer_cls}") as constructor,
        pytest.raises(ValueError, match=r"poll_interval must be a finite number of seconds > 0"),
    ):
        trainer._build_replay_buffer()

    constructor.assert_not_called()


@pytest.mark.parametrize("poll_interval", [1e-3, 0.5, 30, "0.25"], ids=lambda v: f"{v!r}")
def test_builtin_sampler_accepts_finite_positive_poll_interval(poll_interval):
    trainer = _trainer_with_filter_groups({"enable": False}, trainer_mode="separate_async")
    trainer.config.trainer.v1.sampler.poll_interval = poll_interval

    sampler = trainer._build_replay_buffer()

    assert type(sampler) is ReplayBufferAsync
    assert sampler.poll_interval == float(poll_interval)
    assert isinstance(sampler.poll_interval, float)


def test_custom_sampler_does_not_receive_poll_interval():
    trainer = _trainer_with_filter_groups({"enable": False})
    trainer.config.trainer.v1.sampler.custom_sampler = {"path": "custom.py", "name": "CustomSampler"}
    trainer.config.trainer.v1.sampler.poll_interval = 0.1

    with patch("verl.trainer.ppo.v1.trainer_base.load_extern_type", return_value=_CustomSampler):
        sampler = trainer._build_replay_buffer()

    assert "poll_interval" not in sampler.kwargs


def test_configured_poll_interval_matches_a_custom_subclass_that_sets_it():
    """poll_interval=0.1 builds the same async replay buffer as a ReplayBufferAsync subclass passing 0.1."""

    class _FastPollReplayBufferAsync(ReplayBufferAsync):
        def __init__(self, *args, poll_interval: float = 0.1, **kwargs):
            super().__init__(*args, poll_interval=poll_interval, **kwargs)

    configured = _trainer_with_filter_groups({"enable": False}, trainer_mode="separate_async")
    configured.config.trainer.v1.sampler.poll_interval = 0.1
    custom = _trainer_with_filter_groups({"enable": False}, trainer_mode="separate_async")
    custom.config.trainer.v1.sampler.custom_sampler = {"path": "custom.py", "name": "FastPoll"}

    built_in = configured._build_replay_buffer()
    with patch("verl.trainer.ppo.v1.trainer_base.load_extern_type", return_value=_FastPollReplayBufferAsync):
        subclass = custom._build_replay_buffer()

    assert type(built_in) is ReplayBufferAsync
    assert built_in.poll_interval == subclass.poll_interval == 0.1
    state = {k: v for k, v in vars(built_in).items() if k != "refill_fn"}
    assert state == {k: v for k, v in vars(subclass).items() if k != "refill_fn"}


def test_builtin_filter_groups_uses_default_inflight_limit():
    trainer = _trainer_with_filter_groups({"enable": True, "metric": "acc"})

    sampler = trainer._build_replay_buffer()

    assert sampler.filter_groups_metric == "acc"
    assert sampler.train_batch_size == 64
    assert sampler.gen_batch_size == 1
    assert sampler.max_inflight_gen_batches == 1


def test_builtin_filter_groups_forwards_configured_inflight_limit():
    trainer = _trainer_with_filter_groups({"enable": True, "metric": "acc", "max_inflight_gen_batches": 3})

    sampler = trainer._build_replay_buffer()

    assert sampler.max_inflight_gen_batches == 3


def test_builtin_sync_failure_refill_forces_single_prompt_generation():
    trainer = _trainer_with_filter_groups({"enable": False})
    trainer.config.trainer.v1.sampler.sync_refill_failed_groups = True

    sampler = trainer._build_replay_buffer()

    assert sampler.sync_refill_failed_groups is True
    assert sampler.gen_batch_size == 1


def test_sync_failure_refill_overrides_dataloader_generation_batch_size():
    trainer = _trainer_with_filter_groups({"enable": False})
    trainer.config.trainer.v1.sampler.sync_refill_failed_groups = True
    trainer.config.data.update(
        {
            "train_files": [],
            "val_files": [],
            "train_max_samples": -1,
            "val_max_samples": -1,
            "dataloader_num_workers": 0,
            "val_batch_size": 1,
            "validation_shuffle": False,
        }
    )
    trainer.config.trainer.total_epochs = 1
    trainer.config.trainer.total_training_steps = None
    trainer.parameter_sync_step = 1
    trainer.tokenizer = None
    trainer.processor = None

    with (
        patch("verl.trainer.ppo.v1.trainer_base.create_rl_dataset", side_effect=[[{}, {}], [{}]]),
        patch("verl.trainer.ppo.v1.trainer_base.create_rl_sampler", return_value=None),
        patch("verl.trainer.ppo.v1.trainer_base.StatefulDataLoader") as dataloader,
        patch("verl.utils.dataset.dataloader.logger.warning") as warning,
    ):
        trainer._init_dataloader()

    assert trainer.config.data.gen_batch_size == 1
    assert dataloader.call_args_list[0].kwargs["batch_size"] == 1
    warning.assert_any_call("data.gen_batch_size=8 is overridden to 1.")


def test_builtin_filter_groups_warns_when_total_generation_limit_is_configured():
    trainer = _trainer_with_filter_groups({"enable": True, "metric": "acc", "max_num_gen_batches": 10})

    with patch("verl.trainer.ppo.v1.trainer_base.logger.warning") as warning:
        trainer._build_replay_buffer()

    warning.assert_called_once_with(
        "algorithm.filter_groups.max_num_gen_batches=%s is ignored by the built-in V1 ReplayBuffer; "
        "use max_inflight_gen_batches to bound concurrent Sync DAPO generation.",
        10,
    )


@pytest.mark.parametrize("score_centering", [True, False])
def test_update_actor_passes_score_centering_flag(score_centering):
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "actor": {
                    "ppo_mini_batch_size": 2,
                    "calculate_entropy": False,
                    "entropy_coeff": 0.0,
                    "ppo_epochs": 1,
                    "data_loader_seed": 1,
                    "shuffle": False,
                    "policy_loss": {"rollout_correction": {"score_centering": score_centering}},
                },
                "rollout": {"n": 4, "temperature": 1.0},
            }
        }
    )
    trainer.actor_rollout_wg = MagicMock()
    trainer.actor_rollout_wg.update_actor.return_value = {"metrics": {"mfu": 0.0}}
    batch = SimpleNamespace(extra_info={})

    trainer._update_actor(batch, {})

    assert batch.extra_info["score_centering"] is score_centering


@pytest.mark.parametrize("mode", PROMPT_LOSS_AGG_MODES)
def test_compute_advantage_writes_prompt_row_loss_weights_to_tq(mode):
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.use_critic = False
    trainer.config = OmegaConf.create(
        {
            "algorithm": {
                "adv_estimator": "grpo",
                "use_kl_in_reward": False,
                "gamma": 1.0,
                "lam": 1.0,
                "norm_adv_by_std_in_grpo": False,
            },
            "actor_rollout_ref": {
                "actor": {"loss_agg_mode": mode},
                "rollout": {"n": 2},
            },
        }
    )

    keys = ["uid0_0_0", "uid0_0_1", "uid0_1_0", "uid1_0_0"]
    batch_meta = KVBatchMeta(partition_id="train", keys=keys, tags=[{} for _ in keys])
    nested_masks = torch.nested.as_nested_tensor(
        [
            torch.tensor([1], dtype=torch.long),
            torch.tensor([1, 1, 1], dtype=torch.long),
            torch.tensor([1, 1], dtype=torch.long),
            torch.tensor([1, 1], dtype=torch.long),
        ],
        layout=torch.jagged,
    )
    nested_scores = torch.nested.as_nested_tensor(
        [
            torch.tensor([1.0]),
            torch.tensor([0.0, 0.0, 1.0]),
            torch.tensor([0.0, 0.0]),
            torch.tensor([0.0, 2.0]),
        ],
        layout=torch.jagged,
    )
    tq_data = TensorDict(
        {
            "uid": NonTensorStack("uid0", "uid0", "uid0", "uid1"),
            "response_mask": nested_masks,
            "rm_scores": nested_scores,
        },
        batch_size=[4],
    )

    with (
        patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_get", return_value=tq_data),
        patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_put") as kv_put,
    ):
        trainer._compute_advantage(batch_meta, {})

    written_fields = kv_put.call_args.kwargs["fields"]
    assert "row_loss_weights" in written_fields
    weights = written_fields["row_loss_weights"]
    token_counts = torch.tensor([1.0, 3.0, 2.0, 2.0], dtype=torch.float64)
    assert float((weights * token_counts).sum().item()) == pytest.approx(1.0)


def test_compute_advantage_leaves_tq_schema_unchanged_for_default_modes():
    """Existing modes (and minimal stub configs omitting actor.loss_agg_mode) do not emit row_loss_weights."""
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.use_critic = False
    trainer.config = OmegaConf.create(
        {
            "algorithm": {
                "adv_estimator": "grpo",
                "use_kl_in_reward": False,
                "gamma": 1.0,
                "lam": 1.0,
            },
            "actor_rollout_ref": {
                "rollout": {"n": 2},
            },
        }
    )

    keys = ["uid0_0_0", "uid0_1_0"]
    batch_meta = KVBatchMeta(partition_id="train", keys=keys, tags=[{} for _ in keys])
    tq_data = TensorDict(
        {
            "uid": NonTensorStack("uid0", "uid0"),
            "response_mask": torch.nested.as_nested_tensor(
                [torch.tensor([1, 1], dtype=torch.long), torch.tensor([1], dtype=torch.long)],
                layout=torch.jagged,
            ),
            "rm_scores": torch.nested.as_nested_tensor(
                [torch.tensor([0.0, 1.0]), torch.tensor([0.0])],
                layout=torch.jagged,
            ),
        },
        batch_size=[2],
    )

    with (
        patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_get", return_value=tq_data),
        patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_put") as kv_put,
    ):
        trainer._compute_advantage(batch_meta, {})

    written_fields = kv_put.call_args.kwargs["fields"]
    assert set(written_fields.keys()) == {"advantages", "returns"}


def test_train_mini_batch_scales_row_loss_weights_without_compounding_across_epochs():
    worker = TrainingWorker.__new__(TrainingWorker)
    worker.engine = MagicMock()
    worker.engine.get_data_parallel_size.return_value = 1
    worker.engine.get_data_parallel_rank.return_value = 0
    worker.engine.is_mp_src_rank_with_outputs.return_value = False
    worker.engine.train_mode.return_value = nullcontext()
    worker.profiler = MagicMock()

    seen_weights = []

    def _fake_train_batch(mini_batch_td):
        seen_weights.append(mini_batch_td["row_loss_weights"].clone())
        return None

    worker.train_batch = _fake_train_batch

    base_weights = torch.tensor([0.125, 0.125, 0.25, 0.5], dtype=torch.float64)
    data = TensorDict({"row_loss_weights": base_weights}, batch_size=[4])
    tu.assign_non_tensor(
        data,
        mini_batch_size=2,
        epochs=2,
        seed=0,
        dataloader_kwargs={"shuffle": False},
    )

    worker.train_mini_batch(data)

    # 4 rows / mini_batch_size 2 => num_mini_batches = 2 across 2 epochs (4 calls total).
    assert len(seen_weights) == 4
    torch.testing.assert_close(seen_weights[0], base_weights[:2] * 2)
    torch.testing.assert_close(seen_weights[1], base_weights[2:] * 2)
    # Epoch 2 must see the exact same 2x weights (no compounding to 4x).
    torch.testing.assert_close(seen_weights[2], base_weights[:2] * 2)
    torch.testing.assert_close(seen_weights[3], base_weights[2:] * 2)
