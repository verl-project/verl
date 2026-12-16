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
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta

import verl.trainer.ppo.v1.trainer_base as trainer_module
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.v1 import PPOTrainerColocateAsync, PPOTrainerSeparateAsync, PPOTrainerSync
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


@pytest.fixture(scope="module")
def tq_init():
    tq.init()
    yield
    tq.close()


@pytest.fixture
def partition_id():
    """A unique partition per test to isolate TransferQueue state across tests."""
    return f"test-{uuid.uuid4().hex}"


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


def _rollout_sample(old_log_probs: list[float], rm_scores: list[float]) -> dict:
    """One two-token sample as the rollout writer leaves it: loss_mask starts as a copy of response_mask."""
    return {
        "uid": "a",
        "response_mask": torch.tensor([1, 1], dtype=torch.int64),
        "loss_mask": torch.tensor([1, 1], dtype=torch.int64),
        "rollout_log_probs": torch.tensor([-4.0, -4.0]),
        "old_log_probs": torch.tensor(old_log_probs),
        "rm_scores": torch.tensor(rm_scores),
    }


def test_compute_advantage_keeps_loss_mask_in_sync_with_rejection_sampling(tq_init, partition_id):
    """Decoupled rejection sampling filters response_mask. loss_mask, which the engines count for the
    token-mean denominator, must carry the same filter with the sequence offsets unchanged (#9005)."""
    keys = ["a_0_0", "a_1_0"]
    fields = list_of_dict_to_tensordict(
        [_rollout_sample([-4.0, -4.0], [1.0, 1.0]), _rollout_sample([-1.0, -1.0], [0.0, 0.0])]
    )
    tq.kv_batch_put(keys=keys, partition_id=partition_id, fields=fields)

    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.config = OmegaConf.create(
        {
            "algorithm": {
                "adv_estimator": "grpo",
                "gamma": 1.0,
                "lam": 1.0,
                "use_kl_in_reward": False,
                "rollout_correction": {"bypass_mode": False, "rollout_rs": "token_k1", "rollout_rs_threshold": "0.5_2"},
            },
            "actor_rollout_ref": {"rollout": {"n": 1}},
        }
    )
    trainer.use_critic = False
    batch = KVBatchMeta(keys=keys, partition_id=partition_id, tags=[{}, {}])

    trainer._compute_advantage(batch, {})

    data = tq.kv_batch_get(keys=keys, partition_id=partition_id, select_fields=["response_mask", "loss_mask"])
    response_mask, loss_mask = data["response_mask"], data["loss_mask"]
    # token_k1 keeps the on-policy sequence and rejects the other one; the sequence structure is intact
    assert response_mask.values().tolist() == [1, 1, 0, 0]
    assert response_mask.offsets().tolist() == [0, 2, 4]
    assert loss_mask.values().tolist() == [1, 1, 0, 0]
    assert loss_mask.offsets().tolist() == [0, 2, 4]

    # The engines count the token-mean denominator from loss_mask: 2 kept tokens turn a token loss of
    # [[1., 3.], [5., 7.]] into 2.0 instead of 1.0.
    loss = agg_loss(
        torch.tensor([[1.0, 3.0], [5.0, 7.0]]),
        response_mask.to_padded_tensor(0),
        loss_agg_mode="token-mean",
        batch_num_tokens=loss_mask.values().sum().item(),
    )
    assert loss.item() == pytest.approx(2.0)


@pytest.mark.parametrize("trainer_cls", [PPOTrainerSync, PPOTrainerColocateAsync, PPOTrainerSeparateAsync])
@pytest.mark.parametrize("layout", ["nested_metadata", "top_level_components"])
def test_custom_advantage_reads_extra_fields_in_queue_order(tq_init, partition_id, monkeypatch, trainer_cls, layout):
    """Two prompts with four siblings retain component, session and token alignment after reordering."""
    keys = [f"prompt{prompt}_{session}_0" for prompt in range(2) for session in range(4)]
    samples = []
    for i in range(8):
        length = 2 + i % 2
        components = [float(i % 4), float((i % 4) ** 2)]
        sample = {
            "uid": f"prompt{i // 4}",
            "session_id": i % 4,
            "response_mask": torch.tensor([1] * (length - 1) + [0]),
            "rm_scores": torch.zeros(length),
            "rollout_log_probs": torch.zeros(length),
            "old_log_probs": torch.zeros(length),
            "ref_log_prob": torch.zeros(length),
            "token_feature": torch.arange(length),
        }
        if layout == "nested_metadata":
            sample["extra_fields"] = {"reward_extra_info": {"group_scores": components}}
        else:
            sample["group_A"], sample["group_B"] = components
        samples.append(sample)
    tq.kv_batch_put(keys=keys, partition_id=partition_id, fields=list_of_dict_to_tensordict(samples))

    def estimator(token_level_rewards, response_mask, config, index, *, batch, non_tensor_batch):
        assert token_level_rewards.count_nonzero() == 0  # Components cannot be recovered from rm_scores.
        if layout == "nested_metadata":
            components = np.stack(
                [item["reward_extra_info"]["group_scores"] for item in non_tensor_batch["extra_fields"]]
            )
        else:
            components = np.stack([non_tensor_batch["group_A"], non_tensor_batch["group_B"]], axis=-1).astype(float)
        sessions = np.asarray(non_tensor_batch["session_id"], dtype=int)
        np.testing.assert_array_equal(components[:, 0], sessions)
        np.testing.assert_array_equal(components[:, 1], sessions**2)
        assert batch["token_feature"].shape == response_mask.shape
        advantages = torch.zeros_like(response_mask, dtype=torch.float)
        for uid in set(index):
            rows = np.flatnonzero(index == uid)
            scores = torch.tensor(components[rows], dtype=torch.float)
            centered = (scores - scores.mean(dim=0)).sum(dim=-1)
            advantages[rows] = centered.unsqueeze(-1) * response_mask[rows]
        return advantages, advantages

    monkeypatch.setitem(core_algos.ADV_ESTIMATOR_REGISTRY, "test_components", estimator)
    trainer = trainer_cls.__new__(trainer_cls)
    extra_fields = (
        ["session_id", "token_feature", "extra_fields"]
        if layout == "nested_metadata"
        else ["session_id", "token_feature", "group_A", "group_B"]
    )
    trainer.config = OmegaConf.create(
        {
            "algorithm": {
                "adv_estimator": "test_components",
                "adv_extra_fields": extra_fields + ["uid", "session_id"],
                "gamma": 1.0,
                "lam": 1.0,
                "use_kl_in_reward": False,
                "rollout_correction": None,
            },
            "actor_rollout_ref": {"rollout": {"n": 4}},
        }
    )
    trainer.use_critic = False
    order = [6, 0, 3, 5, 1, 7, 2, 4]
    ordered_keys = [keys[i] for i in order]
    batch = KVBatchMeta(keys=ordered_keys, partition_id=partition_id, tags=[{} for _ in keys])
    trainer._compute_advantage(batch, {})
    output = tq.kv_batch_get(keys=ordered_keys, partition_id=partition_id, select_fields=["advantages", "returns"])
    expected = [torch.tensor([float((i % 4) + (i % 4) ** 2 - 5)] * (1 + i % 2) + [0.0]) for i in order]
    torch.testing.assert_close(output["advantages"].values(), torch.cat(expected))
    torch.testing.assert_close(output["returns"].values(), output["advantages"].values())
    assert output["advantages"].offsets().tolist() == [0, *np.cumsum([len(row) for row in expected]).tolist()]


def test_advantage_extra_fields_default_does_not_expand_queue_reads(tq_init, partition_id, monkeypatch):
    """An existing fixed-signature estimator works with the original field selection."""
    keys = ["a_0_0"]
    sample = _rollout_sample([-4.0, -4.0], [1.0, 0.0])
    sample["ref_log_prob"] = torch.zeros(2)
    tq.kv_batch_put(keys=keys, partition_id=partition_id, fields=list_of_dict_to_tensordict([sample]))
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.config = OmegaConf.create(
        {
            "algorithm": {"adv_estimator": "test_fixed", "gamma": 1.0, "lam": 1.0, "use_kl_in_reward": False},
            "actor_rollout_ref": {"rollout": {"n": 1}},
        }
    )
    trainer.use_critic = False

    def estimator(token_level_rewards, response_mask, config, index):
        return token_level_rewards * response_mask, token_level_rewards * response_mask

    monkeypatch.setitem(core_algos.ADV_ESTIMATOR_REGISTRY, "test_fixed", estimator)
    fetch = MagicMock(wraps=trainer_module.tq.kv_batch_get)
    monkeypatch.setattr(trainer_module.tq, "kv_batch_get", fetch)
    trainer._compute_advantage(KVBatchMeta(keys=keys, partition_id=partition_id, tags=[{}]), {})
    assert fetch.call_args.kwargs["select_fields"] == [
        "uid",
        "response_mask",
        "rm_scores",
        "rollout_log_probs",
        "old_log_probs",
        "ref_log_prob",
    ]


def test_fully_rejected_batch_keeps_token_mean_loss_finite(tq_init, partition_id):
    """When rejection sampling drops every token, the synced loss_mask leaves the engines a zero token count.
    The token-mean loss must then be a finite zero, as it was before loss_mask was narrowed (#9005)."""
    keys = ["a_0_0", "a_1_0"]
    # both sequences are far off-policy (old_log_probs -1 against rollout_log_probs -4), so token_k1 rejects both
    fields = list_of_dict_to_tensordict(
        [_rollout_sample([-1.0, -1.0], [1.0, 0.0]), _rollout_sample([-1.0, -1.0], [0.0, 1.0])]
    )
    tq.kv_batch_put(keys=keys, partition_id=partition_id, fields=fields)

    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.config = OmegaConf.create(
        {
            "algorithm": {
                "adv_estimator": "grpo",
                "gamma": 1.0,
                "lam": 1.0,
                "use_kl_in_reward": False,
                "rollout_correction": {"bypass_mode": False, "rollout_rs": "token_k1", "rollout_rs_threshold": "0.5_2"},
            },
            "actor_rollout_ref": {"rollout": {"n": 1}},
        }
    )
    trainer.use_critic = False
    batch = KVBatchMeta(keys=keys, partition_id=partition_id, tags=[{}, {}])

    trainer._compute_advantage(batch, {})

    data = tq.kv_batch_get(keys=keys, partition_id=partition_id, select_fields=["response_mask", "loss_mask"])
    response_mask, loss_mask = data["response_mask"], data["loss_mask"]
    assert response_mask.values().tolist() == [0, 0, 0, 0]
    assert loss_mask.values().tolist() == [0, 0, 0, 0]
    assert loss_mask.offsets().tolist() == [0, 2, 4]

    token_loss = torch.tensor([[1.0, 3.0], [5.0, 7.0]], requires_grad=True)
    loss = agg_loss(
        token_loss,
        response_mask.to_padded_tensor(0),
        loss_agg_mode="token-mean",
        batch_num_tokens=loss_mask.values().sum().item(),
    )
    assert loss.item() == 0.0
    loss.backward()
    assert torch.equal(token_loss.grad, torch.zeros_like(token_loss))


class _RecordingPool:
    """Stands in for a RayResourcePool: records the placement-group reservations made on it."""

    def __init__(self, name: str, reservations: list[str]):
        self.name = name
        self.reservations = reservations

    def get_placement_groups(self, **kwargs):
        self.reservations.append(self.name)


def _trainer_with_pools(*, reward_model: bool, teacher: bool, global_has_workers: bool = True):
    from verl.trainer.ppo.utils import Role

    reservations: list[str] = []
    pools = {name: _RecordingPool(name, reservations) for name in ("global_pool", "reward_pool", "teacher_pool")}
    mapping = {Role.RewardModel: "reward_pool", Role.TeacherModel: "teacher_pool"}
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.config = OmegaConf.create(
        {"trainer": {"device": "cpu"}, "reward": {"reward_model": {"enable": reward_model}}}
    )
    trainer.use_teacher_policy = teacher
    trainer.resource_pool_manager = SimpleNamespace(
        resource_pool_dict=pools, get_resource_pool=lambda role: pools[mapping[role]]
    )
    trainer.resource_pool_to_cls = {pool: {} for pool in pools.values()}
    if global_has_workers:
        trainer.resource_pool_to_cls[pools["global_pool"]]["actor"] = object()
    return trainer, reservations


@pytest.mark.parametrize(
    "reward_model, teacher, expected",
    [
        (False, False, ["global_pool"]),
        (True, False, ["global_pool", "reward_pool"]),
        (False, True, ["global_pool", "teacher_pool"]),
        (True, True, ["global_pool", "reward_pool", "teacher_pool"]),
    ],
)
def test_reserve_resource_pools_reserves_every_pool_setup_uses(reward_model, teacher, expected):
    # Worker-group pools always; the reward model's and teachers' pools only when enabled (an unused pool must not
    # hold devices). Order follows the resource pool manager, so on TPU the trainer's pool still claims its slice first.
    trainer, reservations = _trainer_with_pools(reward_model=reward_model, teacher=teacher)

    trainer._reserve_resource_pools()

    assert reservations == expected


def test_reserve_resource_pools_reserves_a_shared_pool_once():
    # A reward model colocated on the trainer's pool maps to global_pool: reserve it once.
    from verl.trainer.ppo.utils import Role

    trainer, reservations = _trainer_with_pools(reward_model=True, teacher=False)
    pools = trainer.resource_pool_manager.resource_pool_dict
    trainer.resource_pool_manager.get_resource_pool = lambda role: (
        pools["global_pool"] if role == Role.RewardModel else None
    )

    trainer._reserve_resource_pools()

    assert reservations == ["global_pool"]


@pytest.mark.parametrize("adv_estimator", ["grpo", "grpo_vectorized", "rloo", "rloo_vectorized"])
def test_variable_rollout_n_balance_batch_and_advantages_with_padding(tq_init, partition_id, adv_estimator):
    """Heterogeneous per-prompt rollout_n (1, 2, 3, 4 -> T=10) pads cleanly to lcm(dp, mini_batch)
    and computes exact per-uid advantages without cross-group or padding contamination."""
    # Four prompts with distinct group sizes: n_i = [1, 2, 3, 4], total T = 10 trajectories.
    group_rewards = {
        "u1": [1.5],
        "u2": [0.0, 2.0],
        "u3": [1.0, 2.0, 3.0],
        "u4": [0.0, 0.0, 1.0, 3.0],
    }
    keys = []
    tags = []
    samples = []
    for uid, rewards in group_rewards.items():
        for sid, reward in enumerate(rewards):
            seq_len = 4 + (sid % 2)
            keys.append(f"{uid}_{sid}_0")
            tags.append({"seq_len": seq_len, "global_steps": 1, "min_global_steps": 1, "max_global_steps": 1})
            samples.append(
                {
                    "uid": uid,
                    "session_id": sid,
                    "prompts": torch.ones(2, dtype=torch.int64),
                    "responses": torch.ones(seq_len - 2, dtype=torch.int64),
                    "input_ids": torch.ones(seq_len, dtype=torch.int64),
                    "attention_mask": torch.ones(seq_len, dtype=torch.int64),
                    "position_ids": torch.arange(seq_len, dtype=torch.int64),
                    "num_turns": 1,
                    "response_mask": torch.ones(seq_len - 2, dtype=torch.int64),
                    "loss_mask": torch.ones(seq_len - 2, dtype=torch.int64),
                    "rm_scores": torch.tensor([0.0] * (seq_len - 3) + [reward], dtype=torch.float32),
                    "rollout_log_probs": torch.zeros(seq_len - 2, dtype=torch.float32),
                    "old_log_probs": torch.zeros(seq_len - 2, dtype=torch.float32),
                    "ref_log_prob": torch.zeros(seq_len - 2, dtype=torch.float32),
                }
            )
    tq.kv_batch_put(keys=keys, partition_id=partition_id, fields=list_of_dict_to_tensordict(samples), tags=tags)
    try:
        trainer = _StubTrainer.__new__(_StubTrainer)
        trainer.use_critic = False
        trainer.global_steps = 1
        trainer.tokenizer = SimpleNamespace(eos_token_id=2)
        trainer.config = OmegaConf.create(
            {
                "trainer": {"critic_warmup": 0},
                "actor_rollout_ref": {
                    "actor": {"ppo_mini_batch_size": 2},
                    "rollout": {"n": 4},
                },
                "algorithm": {
                    "adv_estimator": adv_estimator,
                    "gamma": 1.0,
                    "lam": 1.0,
                    "use_kl_in_reward": False,
                    "norm_adv_by_std_in_grpo": True,
                    "rollout_correction": None,
                },
            }
        )
        trainer.actor_rollout_wg = SimpleNamespace(
            _dispatch_info={"actor": [SimpleNamespace(dp_rank=r) for r in range(4)]}
        )

        # dp_size=4, actor_global_mini_batch_size=2*4=8 -> batch_multiple=8; T=10 upsamples to 16 (+6 padding).
        batch = KVBatchMeta(keys=keys, partition_id=partition_id, tags=tags)
        metrics = {}
        balanced = trainer._balance_batch(batch, metrics=metrics)
        assert len(balanced) == 16
        assert sum(not tag.get("is_padding", False) for tag in balanced.tags) == 10
        assert sum(bool(tag.get("is_padding", False)) for tag in balanced.tags) == 6

        trainer._compute_advantage(balanced, metrics=metrics)
        output = tq.kv_batch_get(
            keys=balanced.keys, partition_id=partition_id, select_fields=["advantages", "returns", "response_mask"]
        )
        adv_rows = output["advantages"].unbind(0)
        ret_rows = output["returns"].unbind(0)
        for key, tag, adv, ret in zip(balanced.keys, balanced.tags, adv_rows, ret_rows, strict=True):
            assert torch.isfinite(adv).all()
            assert torch.isfinite(ret).all()
            if tag.get("is_padding", False):
                assert torch.equal(adv, torch.zeros_like(adv))
                assert torch.equal(ret, torch.zeros_like(ret))
            else:
                uid, sid, _ = trainer_module.tq_schema.parse_trajectory_key(key)
                rewards = torch.tensor(group_rewards[uid], dtype=torch.float32)
                r = rewards[sid]
                if adv_estimator in ("grpo", "grpo_vectorized"):
                    if len(rewards) == 1:
                        expected = r / (1.0 + 1e-6)
                    else:
                        expected = (r - rewards.mean()) / (rewards.std() + 1e-6)
                elif len(rewards) == 1:
                    expected = r if adv_estimator == "rloo" else torch.tensor(0.0)
                else:
                    k = len(rewards)
                    expected = (r - rewards.mean()) * k / (k - 1)
                torch.testing.assert_close(adv, torch.full_like(adv, expected.item()), atol=1e-4, rtol=1e-4)
    finally:
        remaining_keys = list((tq.kv_list(partition_id=partition_id) or {}).get(partition_id, {}).keys())
        if remaining_keys:
            tq.kv_clear(keys=remaining_keys, partition_id=partition_id)


def test_compute_metrics_reports_variable_rollout_n_stats_excluding_padding(monkeypatch):
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.use_critic = False
    trainer.config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"moe_load_balance_metrics_interval": 0}}})
    trainer._rollout_moe_lb_metrics_accumulator = None
    trainer._get_n_gpus_for_throughput = lambda: 1

    # Prompt rollout counts: p1=1, p2=2 (session 0 has 2 multi-turn segments -> still 2 sessions!), p3=4, p4=8.
    # Plus 2 synthetic padding trajectories that must be excluded.
    keys = [
        "p1_0_0",
        "p2_0_0",
        "p2_0_1",
        "p2_1_0",
        "p3_0_0",
        "p3_1_0",
        "p3_2_0",
        "p3_3_0",
        *[f"p4_{sid}_0" for sid in range(8)],
        "pad0_0_0",
        "pad0_1_0",
    ]
    from tensordict import NonTensorStack, TensorDict

    n_total = len(keys)
    tags = [{"min_global_steps": 1, "max_global_steps": 1, "is_padding": key.startswith("pad")} for key in keys]
    batch = KVBatchMeta(partition_id="train", keys=keys, tags=tags)
    data = TensorDict(
        {
            "prompts": torch.nested.as_nested_tensor(
                [torch.ones(2, dtype=torch.int64) for _ in keys], layout=torch.jagged
            ),
            "responses": torch.nested.as_nested_tensor(
                [torch.ones(2, dtype=torch.int64) for _ in keys], layout=torch.jagged
            ),
            "response_mask": torch.nested.as_nested_tensor(
                [
                    torch.zeros(2, dtype=torch.int64) if key.startswith("pad") else torch.ones(2, dtype=torch.int64)
                    for key in keys
                ],
                layout=torch.jagged,
            ),
            "advantages": torch.nested.as_nested_tensor(
                [torch.zeros(2, dtype=torch.float32) for _ in keys], layout=torch.jagged
            ),
            "returns": torch.nested.as_nested_tensor(
                [torch.zeros(2, dtype=torch.float32) for _ in keys], layout=torch.jagged
            ),
            "rm_scores": torch.nested.as_nested_tensor(
                [torch.zeros(2, dtype=torch.float32) for _ in keys], layout=torch.jagged
            ),
            "num_turns": NonTensorStack(*[0 if key.startswith("pad") else 1 for key in keys]),
        },
        batch_size=[n_total],
    )
    assert len(data) == n_total
    metric_data = {"data": data, "spec_decode": (None, None, None)}

    monkeypatch.setattr(trainer_module, "compute_moe_lb_metrics", lambda **_k: {})
    monkeypatch.setattr(trainer_module, "compute_data_metrics", lambda **_k: {})
    monkeypatch.setattr(trainer_module, "compute_timing_metrics", lambda **_k: {})
    monkeypatch.setattr(trainer_module, "compute_throughout_metrics", lambda **_k: {})
    monkeypatch.setattr(trainer_module, "compute_variance_proxy_metrics", lambda **_k: {})
    monkeypatch.setattr(trainer_module, "compute_spec_decode_metrics", lambda *_a: {})

    metrics = {}
    trainer._compute_metrics(batch, metric_data, metrics, timing_raw={}, global_steps=2, epoch=0)

    assert metrics["training/rollout_n/mean"] == pytest.approx(3.75)
    assert metrics["training/rollout_n/max"] == pytest.approx(8.0)
    assert metrics["training/rollout_n/min"] == pytest.approx(1.0)
