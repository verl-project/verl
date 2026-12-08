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
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta

import verl.trainer.ppo.v1.trainer_base as trainer_module
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput
from verl.trainer.ppo.metric_utils import RolloutMoELoadBalanceMetricsAccumulator
from verl.trainer.ppo.v1.trainer_base import PPOTrainer, apply_greedy_sampling_params
from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict


def test_greedy_reward_baseline_does_not_request_score_centering_heads():
    params = {"top_p": 0.9, "top_k": 64, "temperature": 1.0, "topk_log_probs": 128, "logprobs": True}
    apply_greedy_sampling_params(params)
    assert params == {"top_p": 1.0, "top_k": -1, "temperature": 0, "logprobs": True}


class _StubTrainer(PPOTrainer):
    def on_step_end(self):
        pass

    def on_sample_end(self):
        pass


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
                    "trainer_mode": trainer_mode,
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


@pytest.mark.parametrize(
    "poll_interval", [0, 0.0, -1.0, -math.inf, math.inf, math.nan, "inf", "nan"], ids=lambda v: f"{v!r}"
)
def test_trainer_rejects_invalid_poll_interval(poll_interval):
    config = _trainer_with_filter_groups({"enable": False}).config
    config.trainer.v1.sampler.poll_interval = poll_interval
    config.actor_rollout_ref = {"actor": {"use_kl_loss": False}, "model": {}, "ref": {}}
    config.algorithm.use_kl_in_reward = False
    config.algorithm.kl_ctrl = {}
    config.critic = {"enable": False}
    config.reward = {"reward_model": {"enable": False, "enable_resource_pool": False}}
    config.distillation = {"enabled": False}

    with pytest.raises(ValueError, match=r"poll_interval must be a finite number of seconds > 0"):
        _StubTrainer(config)


def test_builtin_filter_groups_warns_when_total_generation_limit_is_configured():
    trainer = _trainer_with_filter_groups({"enable": True, "metric": "acc", "max_num_gen_batches": 10})

    with patch("verl.trainer.ppo.v1.trainer_base.logger.warning") as warning:
        assert trainer._resolve_filter_groups_metric() == "acc"

    warning.assert_called_once_with(
        "algorithm.filter_groups.max_num_gen_batches=%s is ignored by the built-in V1 dataloader; "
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


def test_fit_loads_actor_then_clears_trained_batch_before_checkpoint(monkeypatch):
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.trainer_mode = "sync"
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "project_name": "test",
                "experiment_name": "fit-order",
                "logger": [],
                "val_before_train": False,
                "total_epochs": 1,
                "save_freq": 1,
                "test_freq": -1,
                "rollout_data_dir": None,
            },
            "global_profiler": {"steps": None},
        }
    )
    trainer.global_steps = 0
    trainer.steps_per_epoch = 1
    trainer.total_training_steps = 1
    trainer._resume_checkpoint_dir = "/resume/global_step_0"
    events = []

    class _RemoteLoad:
        def remote(self, folder, global_steps):
            events.append(("load", folder, global_steps))
            return "load-ref"

    trainer.streaming_dataloader = SimpleNamespace(load_checkpoint=_RemoteLoad())
    trainer.on_train_begin = lambda: events.append(("train_begin",))
    trainer.on_step_begin = lambda: events.append(("step_begin",))
    trainer._start_profiling = lambda: None
    trainer._stop_profiling = lambda: None
    batch = KVBatchMeta(partition_id="train", keys=["prompt_0_0"], tags=[{}])
    trainer.step = lambda _metrics, _timing: events.append(("step",)) or batch
    trainer._fetch_metric_data = lambda value: events.append(("fetch_metrics", value.keys)) or {}
    trainer._save_checkpoint = lambda: events.append(("save",))
    trainer.on_step_end = lambda: events.append(("step_end",))
    trainer._consume_sync_metrics = lambda: {}
    trainer._compute_metrics = lambda *_args, **_kwargs: None
    trainer._shutdown_dump_executor = lambda: events.append(("shutdown",))

    logger = SimpleNamespace(log=lambda **_kwargs: None)
    monkeypatch.setattr(trainer_module, "Tracking", lambda **_kwargs: logger)
    monkeypatch.setattr(trainer_module, "ValidationGenerationsLogger", lambda **_kwargs: SimpleNamespace())
    monkeypatch.setattr(
        trainer_module, "DapoFilteredRewardTableLogger", lambda **_kwargs: SimpleNamespace(log=lambda *_a: None)
    )
    monkeypatch.setattr(trainer_module.ray, "get", lambda value: events.append(("ray_get", value)) or value)
    monkeypatch.setattr(trainer_module.SkipManager, "init", lambda _config: None)
    monkeypatch.setattr(trainer_module.SkipManager, "set_step", lambda _step: None)
    monkeypatch.setattr(
        trainer_module.tq,
        "kv_clear",
        lambda *, keys, partition_id: events.append(("clear", keys, partition_id)),
    )
    monkeypatch.setattr(trainer_module, "pprint", lambda *_args, **_kwargs: None)

    trainer.fit(streaming_dataloader=trainer.streaming_dataloader)

    assert events.index(("load", "/resume/global_step_0", 1)) < events.index(("step",))
    assert events.index(("fetch_metrics", ["prompt_0_0"])) < events.index(("clear", ["prompt_0_0"], "train"))
    assert events.index(("clear", ["prompt_0_0"], "train")) < events.index(("save",))


def test_fit_logs_reissued_groups_on_first_resumed_step(monkeypatch):
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.trainer_mode = "colocate_async"
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "project_name": "test",
                "experiment_name": "resume-metrics",
                "logger": [],
                "val_before_train": False,
                "total_epochs": 1,
                "save_freq": -1,
                "test_freq": -1,
                "rollout_data_dir": None,
            },
            "global_profiler": {"steps": None},
        }
    )
    trainer.global_steps = 2
    trainer.steps_per_epoch = 4
    trainer.total_training_steps = 4
    trainer._resume_checkpoint_dir = "/resume/global_step_2"

    class _RemoteLoad:
        def remote(self, _folder, _global_steps):
            return {"streaming_dataloader/reissued_groups": 3}

    trainer.streaming_dataloader = SimpleNamespace(load_checkpoint=_RemoteLoad())
    trainer.on_train_begin = lambda: None
    trainer.on_step_begin = lambda: None
    trainer._start_profiling = lambda: None
    trainer._stop_profiling = lambda: None
    batch = KVBatchMeta(partition_id="train", keys=["prompt_0_0"], tags=[{}])
    trainer.step = lambda _metrics, _timing: batch
    trainer._fetch_metric_data = lambda _value: {}
    trainer.on_step_end = lambda: None
    trainer._consume_sync_metrics = lambda: {}
    trainer._compute_metrics = lambda *_args, **_kwargs: None
    trainer._shutdown_dump_executor = lambda: None

    logged = []
    logger = SimpleNamespace(log=lambda *, data, step: logged.append((step, dict(data))))
    monkeypatch.setattr(trainer_module, "Tracking", lambda **_kwargs: logger)
    monkeypatch.setattr(trainer_module, "ValidationGenerationsLogger", lambda **_kwargs: SimpleNamespace())
    monkeypatch.setattr(
        trainer_module, "DapoFilteredRewardTableLogger", lambda **_kwargs: SimpleNamespace(log=lambda *_a: None)
    )
    monkeypatch.setattr(trainer_module.ray, "get", lambda value: value)
    monkeypatch.setattr(trainer_module.SkipManager, "init", lambda _config: None)
    monkeypatch.setattr(trainer_module.SkipManager, "set_step", lambda _step: None)
    monkeypatch.setattr(trainer_module.tq, "kv_clear", lambda **_kwargs: None)
    monkeypatch.setattr(trainer_module, "pprint", lambda *_args, **_kwargs: None)

    trainer.fit(streaming_dataloader=trainer.streaming_dataloader)

    assert logged == [
        (3, {"streaming_dataloader/reissued_groups": 3}),
        (4, {}),
    ]


def test_init_attaches_streaming_dataloader_clients_and_syncs_steps_per_epoch(monkeypatch):
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.trainer_mode = "sync"
    trainer.parameter_sync_step = 2
    trainer.config = OmegaConf.create(
        {
            "trainer": {"total_epochs": 3, "total_training_steps": None},
            "actor_rollout_ref": {"actor": {"optim": {"total_training_steps": -1}}},
            "critic": {"optim": {"total_training_steps": -1}},
        }
    )
    trainer.total_training_steps = None
    trainer.steps_per_epoch = None
    events = []

    class _RemoteInitManager:
        def remote(self, **kwargs):
            events.append(("init_agent_loop_manager", kwargs))
            return {"train_dataset_size": 40, "steps_per_epoch": 5}

    actor = SimpleNamespace(init_agent_loop_manager=_RemoteInitManager())
    trainer._setup = lambda: events.append(("setup",))
    trainer.on_init_end = lambda: events.append(("on_init_end",))
    trainer.get_llm_client = lambda: "llm-client"
    trainer.get_teacher_client = lambda: "teacher-client"
    trainer.get_reward_handles = lambda: ["reward-worker"]
    monkeypatch.setattr(trainer_module.ray, "get", lambda value: value)

    trainer.init(streaming_dataloader=actor)

    assert events == [
        ("setup",),
        ("on_init_end",),
        (
            "init_agent_loop_manager",
            {
                "llm_client": "llm-client",
                "teacher_client": "teacher-client",
                "reward_loop_worker_handles": ["reward-worker"],
            },
        ),
    ]
    assert trainer.steps_per_epoch == 5
    assert trainer.total_training_steps == 15
    assert trainer.config.actor_rollout_ref.actor.optim.total_training_steps == 30
    assert trainer.config.critic.optim.total_training_steps == 30


def test_compute_metrics_counts_response_routes_after_filtering_padding_rows():
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.global_steps = 1
    trainer.config = OmegaConf.create(
        {
            "algorithm": {"use_kl_in_reward": False},
            "actor_rollout_ref": {"model": {}, "rollout": {"moe_load_balance_metrics_interval": 2}},
        }
    )
    trainer.use_critic = False
    trainer.resource_pool_manager = SimpleNamespace(get_n_gpus=lambda: 1)
    trainer._rollout_moe_lb_metrics_accumulator = RolloutMoELoadBalanceMetricsAccumulator(
        model_config={"num_experts": 10}
    )

    samples = []
    for prompt_length, mask, expert_ids in (
        (4, [1, 1], [9, 8, 7, 6, 4]),
        (1, [1, 0, 1], [5, 3, 7]),
    ):
        sample = AgentLoopOutput(
            prompt_ids=list(range(prompt_length)),
            response_ids=list(range(len(mask))),
            response_mask=mask,
            routed_experts=[[[expert_id]] for expert_id in expert_ids],
            reward_score=0.0,
            num_turns=1,
            metrics=AgentLoopMetrics(),
        ).as_dict()
        sample["advantages"] = torch.zeros(len(mask))
        sample["returns"] = torch.zeros(len(mask))
        samples.append(sample)

    # The middle row duplicates the first sample to pad the training batch.
    data = list_of_dict_to_tensordict([samples[0], samples[0], samples[1]])
    batch = KVBatchMeta(
        keys=["first", "padding", "second"],
        partition_id="train",
        tags=[
            {"is_padding": is_padding, "min_global_steps": 0, "max_global_steps": 0}
            for is_padding in (False, True, False)
        ],
    )
    with patch(
        "verl.trainer.ppo.v1.trainer_base.tq.kv_batch_get",
        side_effect=lambda **kwargs: data.select(*kwargs["select_fields"]),
    ):
        metric_data = trainer._fetch_metric_data(batch)
    trainer._compute_metrics(batch, metric_data, {}, {"step": 1.0}, global_steps=trainer.global_steps, epoch=0)

    expected_counts = torch.tensor([[0, 0, 0, 1, 1, 0, 0, 0, 0, 0]])
    torch.testing.assert_close(trainer._rollout_moe_lb_metrics_accumulator.load_counts, expected_counts)
