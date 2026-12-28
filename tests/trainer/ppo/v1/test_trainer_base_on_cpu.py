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
from verl.single_controller.base.worker import DispatchInfo
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.v1 import PPOTrainerColocateAsync, PPOTrainerSeparateAsync, PPOTrainerSync
from verl.trainer.ppo.v1.trainer_base import PPOTrainer, apply_greedy_sampling_params
from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict


def test_greedy_reward_baseline_does_not_request_score_centering_heads():
    params = {"top_p": 0.9, "top_k": 64, "temperature": 1.0, "topk_log_probs": 128, "logprobs": True}
    apply_greedy_sampling_params(params)
    assert params == {"top_p": 1.0, "top_k": -1, "temperature": 0, "logprobs": True}


@pytest.mark.parametrize("step", [0, 17])
def test_validate_preserves_salt_version_after_colocated_reward(step, monkeypatch):
    trainer = PPOTrainerSync.__new__(PPOTrainerSync)
    trainer.global_steps = step
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {"rollout": {"val_kwargs": {"n": 1}}},
            "trainer": {"log_val_generations": 0},
            "data": {},
        }
    )
    trainer.val_dataloader = [{"raw_prompt": ["hello"]}]
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)
    trainer.reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=None)
    trainer.checkpoint_manager = MagicMock()
    trainer._sample_replay = MagicMock(return_value=(SimpleNamespace(keys=[], partition_id="val"), {}, 0))
    trainer._compute_reward_colocate = lambda batch: batch
    trainer._val_metrics_update = MagicMock(return_value={})
    monkeypatch.setattr(trainer_module, "tq", MagicMock())
    trainer._validate()
    trainer.checkpoint_manager.update_weights.assert_called_once_with(global_steps=step)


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
                    "use_dynamic_bsz": True,
                    "calculate_entropy": False,
                    "entropy_coeff": 0.0,
                    "ppo_epochs": 1,
                    "data_loader_seed": 1,
                    "shuffle": False,
                    "policy_loss": {"rollout_correction": {"score_centering": score_centering}},
                },
                "rollout": {"n": 4, "temperature": 1.0},
            },
            "trainer": {"v1": {}},
        }
    )
    trainer.actor_rollout_wg = MagicMock()
    trainer.actor_rollout_wg.update_actor.return_value = {"metrics": {"mfu": 0.0}}
    trainer.actor_rollout_wg._dispatch_info = {"actor": [DispatchInfo(dp_rank=0, is_mp_src=True)]}
    batch = KVBatchMeta(keys=[str(i) for i in range(8)], tags=[{"seq_len": 4}] * 8)

    trainer._update_actor(batch, {})

    dispatched = trainer.actor_rollout_wg.update_actor.call_args.args[0]
    assert dispatched.extra_info["score_centering"] is score_centering
    assert batch.extra_info == {}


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


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("fixed_trajectory", [[1, 3], [1, 4], [1, 5]]),
        ("fixed_sample", [[1, 1, 1, 3], [4, 5]]),
    ],
)
def test_pf_ppo_resamples_whole_trajectories_for_both_updates(tq_init, partition_id, monkeypatch, mode, expected):
    """Each update must see the selected trajectories and their own training targets."""
    keys = [f"{uid}_0_0" for uid in "abcdef"]
    samples = []
    for i, length in enumerate([2, 4, 1, 6, 5, 3]):
        mask = torch.ones(length, dtype=torch.long)
        samples.append(
            {
                "uid": keys[i].split("_")[0],
                "responses": mask * (i + 10),
                "response_mask": mask,
                "loss_mask": mask,
                "values": mask.float() * 0.25,
                "old_log_probs": mask.float() * (-i - 1),
                "rollout_log_probs": mask.float() * (-i - 1),
                "rm_scores": torch.tensor([0.0] * (length - 1) + [float(i)]),
            }
        )
    batch = tq.kv_batch_put(
        keys=keys,
        partition_id=partition_id,
        fields=list_of_dict_to_tensordict(samples),
        tags=[{"seq_len": len(s["responses"]) + 1} for s in samples],
    )
    role = dict(ppo_mini_batch_size=2, use_dynamic_bsz=True, shuffle=False, ppo_epochs=1)
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.use_critic = True
    trainer.config = OmegaConf.create(
        {
            "algorithm": {
                "adv_estimator": "gae",
                "gamma": 1.0,
                "lam": 1.0,
                "use_kl_in_reward": False,
                "use_pf_ppo": True,
                "pf_ppo": {"reweight_method": "pow", "weight_pow": 2.0},
                "rollout_correction": {"bypass_mode": False},
            },
            "actor_rollout_ref": {"actor": role, "rollout": {"n": 1}},
            "critic": role,
            "trainer": {"v1": {"mini_batch_mode": mode}},
        }
    )
    # One UID occurs in three trajectory windows but only one sample window.
    draw = [1, 3, 4, 1, 5, 1]

    def fixed_draw(input, num_samples, replacement=False, **_):
        assert num_samples == len(draw)
        assert replacement
        torch.testing.assert_close(input, torch.tensor([1e-8, 1.0, 4.0, 9.0, 16.0, 25.0]))
        return torch.tensor(draw)

    sample = MagicMock(side_effect=fixed_draw)
    monkeypatch.setattr(torch, "multinomial", sample)
    result = trainer._compute_advantage(batch, {})
    assert result.keys == keys
    original = tq.kv_batch_get(keys=keys, partition_id=partition_id, select_fields=["returns", "advantages"])
    for i, row in enumerate(original["returns"].unbind()):
        torch.testing.assert_close(row, torch.full_like(samples[i]["rm_scores"], float(i)))

    dp_size = 2
    sizes = [len(window) for window in expected]
    for mesh, config in (("actor", trainer.config.actor_rollout_ref.actor), ("train", trainer.config.critic)):
        worker = SimpleNamespace(_dispatch_info={mesh: [SimpleNamespace(dp_rank=i) for i in range(dp_size)]})
        (view,) = trainer._balanced_batches(
            result, worker_group=worker, mesh_name=mesh, extra_info={}, model_config=config
        )
        assert view.extra_info["global_mini_batch_sizes"] == sizes
        actual = [[] for _ in expected]
        for shard in view.chunk(chunks=dp_size):
            td = tq.get_client().get_data(shard)
            sources = []
            for i, response in enumerate(td["responses"].unbind()):
                source = int(response[0]) - 10
                sources.append(source)
                for field in ("responses", "response_mask", "loss_mask", "old_log_probs", "values"):
                    torch.testing.assert_close(td[field][i], samples[source][field])
                for field in ("advantages", "returns"):
                    torch.testing.assert_close(td[field][i], original[field][source])

            # Reassemble each global step. Balancing may permute rows within a step, never across steps.
            offset = 0
            for window, size in zip(actual, sizes, strict=True):
                end = offset + size // dp_size
                window.extend(sources[offset:end])
                offset = end
            assert offset == len(sources)
        assert [sorted(window) for window in actual] == expected
    sample.assert_called_once()


@pytest.mark.parametrize("mode", ["fixed_trajectory", "fixed_sample"])
def test_pf_ppo_shuffled_epochs_preserve_draw_and_clear_padding(tq_init, partition_id, mode):
    """Five sampled rows need one temporary row to split evenly across two ranks."""
    keys = [f"{uid}_0_0" for uid in "abcde"]
    samples = [
        {"uid": uid, "responses": torch.tensor([i]), "loss_mask": torch.ones(1, dtype=torch.long)}
        for i, uid in enumerate("abcde")
    ]
    batch = tq.kv_batch_put(
        keys=keys,
        partition_id=partition_id,
        fields=list_of_dict_to_tensordict(samples),
        tags=[{"seq_len": 2}] * len(keys),
    )
    draw = [1, 3, 1, 2, 4]
    batch.extra_info = {"pf_ppo_indices": draw}
    role = dict(ppo_mini_batch_size=2, use_dynamic_bsz=True, shuffle=True, ppo_epochs=2, data_loader_seed=42)
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.config = OmegaConf.create(
        {"actor_rollout_ref": {"actor": role, "rollout": {"n": 1}}, "trainer": {"v1": {"mini_batch_mode": mode}}}
    )
    trainer.tokenizer = SimpleNamespace(eos_token_id=7)
    trainer.global_steps = trainer.local_trigger_step = 1
    worker = SimpleNamespace(_dispatch_info={"actor": [SimpleNamespace(dp_rank=i) for i in range(2)]})
    batches = trainer._balanced_batches(
        batch,
        worker_group=worker,
        mesh_name="actor",
        extra_info={},
        model_config=trainer.config.actor_rollout_ref.actor,
    )
    previous_padding = set()
    epoch_windows = []
    for epoch, view in zip(range(2), batches, strict=True):
        assert view.extra_info["epochs"] == 1
        assert view.extra_info["is_last_epoch_dispatch"] == (epoch == 1)
        padding_keys = set(tq.kv_list(partition_id)[partition_id]) - set(keys)
        assert len(padding_keys) == 1
        assert previous_padding.isdisjoint(padding_keys)
        previous_padding = padding_keys
        sizes = view.extra_info["global_mini_batch_sizes"]
        padding = view.extra_info["global_mini_batch_padding_counts"]
        assert sum(sizes) == len(draw) + 1
        assert sum(padding) == 1
        shards = [tq.get_client().get_data(shard) for shard in view.chunk(chunks=2)]
        windows = []
        offset = 0
        for size, pad in zip(sizes, padding, strict=True):
            end = offset + size // 2
            rows = [int(td["responses"][i][0]) for td in shards for i in range(offset, end) if td["loss_mask"][i][0]]
            assert size - len(rows) == pad
            if mode == "fixed_sample":
                assert len(set(rows)) == 2
            windows.append(sorted(rows))
            offset = end
        assert sorted(i for window in windows for i in window) == sorted(draw)
        epoch_windows.append(windows)
    # Seed 42 changes window membership in both modes, independent of rank order within each window.
    assert epoch_windows[0] != epoch_windows[1]
    assert set(tq.kv_list(partition_id)[partition_id]) == set(keys)
