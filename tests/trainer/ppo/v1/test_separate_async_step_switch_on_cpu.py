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

"""CPU-only unit tests for ``separate_async``'s once-per-global-step hybrid engine switching.

The hybrid engine shares GPUs with training, so every round trip costs a weight restore on the way
out and an abort plus sleep on the way back. These tests pin the round trip to one per global step:
the engine is lent to generation at the weight sync and reclaimed once the replay buffer is deep
enough, with the remaining mini-batches served by the standalone pool alone.
"""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

import verl.trainer.ppo.v1.trainer_base as base_module
import verl.trainer.ppo.v1.trainer_separate_async as trainer_module
from verl.trainer.config import HybridRolloutSwitchConfig
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.trainer.ppo.v1.trainer_colocate_async import PPOTrainerColocateAsync
from verl.trainer.ppo.v1.trainer_separate_async import HybridEngineMode, PPOTrainerSeparateAsync
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.rollout.llm_server import LLMServerManager


@pytest.fixture(autouse=True)
def _ray_get_passes_plain_values_through(monkeypatch):
    """No Ray runtime here: the manager stubs return plain values from ``remote()``."""
    monkeypatch.setattr(trainer_module.ray, "get", lambda ref: ref)


class _RecordingCheckpointManager:
    def __init__(self, name: str, events: list[str]):
        self.name = name
        self.events = events
        self.update_calls: list[int] = []
        self.resume_calls = 0
        self.abort_calls = 0
        self.abort_reject_requests: list[bool] = []
        self.sleep_calls = 0
        self.backend_cls = SimpleNamespace(support_publish_weights=False)

    def update_weights(self, global_steps: int):
        self.events.append(f"{self.name}_update")
        self.update_calls.append(global_steps)
        return {}

    def wait_for_weight_update(self):
        self.events.append(f"{self.name}_wait")

    def resume_generation_replicas(self):
        self.events.append(f"{self.name}_resume")
        self.resume_calls += 1

    def abort_replicas(self, reject_request: bool = False):
        self.events.append(f"{self.name}_abort")
        self.abort_calls += 1
        self.abort_reject_requests.append(reject_request)

    def sleep_replicas(self):
        self.events.append(f"{self.name}_sleep")
        self.sleep_calls += 1


class _RecordingSampleSource:
    poll_interval = 1.0

    def __init__(self, eviction_metrics: dict | None = None, sampleable_count: int = 0):
        self.wait_calls: list[int] = []
        self.count_calls = 0
        self.eviction_metrics = eviction_metrics or {}
        self.sampleable_count = sampleable_count

    def count_sampleable(self, global_steps):
        del global_steps
        self.count_calls += 1
        return self.sampleable_count

    def wait_sampleable(self, global_steps, target_count):
        del global_steps
        self.wait_calls.append(target_count)
        return dict(self.eviction_metrics)


def _trainer(
    *,
    enable_switch: bool = True,
    switch_threshold_ratio: float = 0.25,
    adaptive_switch_threshold: bool = False,
    train_batch_size: int = 64,
    parameter_sync_step: int = 4,
    global_steps: int = 1,
    total_training_steps: int = 3,
    eviction_metrics: dict | None = None,
    sampleable_count: int = 0,
) -> PPOTrainerSeparateAsync:
    trainer = object.__new__(PPOTrainerSeparateAsync)
    trainer.config = OmegaConf.create(
        {
            "data": {"train_batch_size": train_batch_size},
            "trainer": {"nnodes": 2, "n_gpus_per_node": 8},
            "actor_rollout_ref": {
                "rollout": {
                    "nnodes": 2,
                    "n_gpus_per_node": 8,
                    "disaggregation": {"enabled": False},
                }
            },
        }
    )
    trainer.parameter_sync_step = parameter_sync_step
    trainer.global_steps = global_steps
    trainer.total_training_steps = total_training_steps
    trainer.prev_step_profile = False
    trainer.curr_step_profile = False
    trainer.next_step_profile = False
    trainer.timing_raw = {}
    trainer.current_mode = HybridEngineMode.ROLLOUT
    trainer.sample_source = _RecordingSampleSource(eviction_metrics, sampleable_count)
    trainer.replay_poll_interval = trainer.sample_source.poll_interval
    trainer._get_sampleable_count = trainer.sample_source.count_sampleable
    trainer._wait_for_sampleable = trainer.sample_source.wait_sampleable
    trainer.events: list[str] = []
    trainer.checkpoint_manager = _RecordingCheckpointManager("hybrid", trainer.events)
    trainer.standalone_checkpoint_manager = _RecordingCheckpointManager("standalone", trainer.events)
    trainer.pool_calls: list[str] = []

    def enable_pool(name, clear_sticky_cache=False):
        assert name == LLMServerManager.HYBRID_POOL
        trainer.pool_calls.append("enable+clear" if clear_sticky_cache else "enable")
        trainer.events.append("add")
        if clear_sticky_cache:
            trainer.events.append("clear")

    def disable_pool(name):
        assert name == LLMServerManager.HYBRID_POOL
        trainer.pool_calls.append("disable")
        trainer.events.append("remove")

    trainer.llm_server_manager = SimpleNamespace(
        enable_pool=SimpleNamespace(remote=enable_pool),
        disable_pool=SimpleNamespace(remote=disable_pool),
    )
    trainer.hybrid_rollout_config = HybridRolloutSwitchConfig(
        enable_switch=enable_switch,
        switch_threshold_ratio=switch_threshold_ratio,
        adaptive_switch_threshold=adaptive_switch_threshold,
        switch_threshold_step_up=0.05,
        switch_threshold_step_down=0.025,
        switch_threshold_release_steps=2,
        switch_cost_window_size=3,
    )
    if enable_switch:
        trainer._init_hybrid_rollout_state()
    return trainer


def _construct_trainer(
    monkeypatch,
    *,
    enable_switch: bool = True,
    disaggregation: bool = False,
):
    config = OmegaConf.create(
        {
            "data": {"train_batch_size": 64},
            "actor_rollout_ref": {
                "actor": {"ppo_mini_batch_size": 16},
                "rollout": {
                    "nnodes": 1,
                    "n_gpus_per_node": 8,
                    "checkpoint_engine": {"backend": "nccl"},
                    "disaggregation": {"enabled": disaggregation},
                },
            },
            "trainer": {
                "nnodes": 1,
                "n_gpus_per_node": 8,
                "v1": {
                    "separate_async": {
                        "parameter_sync_step": 4,
                        "hybrid_rollout": {
                            "_target_": "verl.trainer.config.HybridRolloutSwitchConfig",
                            "enable_switch": enable_switch,
                        },
                    }
                },
            },
            "reward": {"reward_model": {"enable": False}},
        }
    )

    def mock_base_init(trainer, trainer_config):
        trainer.config = trainer_config

    monkeypatch.setattr(trainer_module.PPOTrainer, "__init__", mock_base_init)
    return PPOTrainerSeparateAsync(config)


def _run_step(trainer: PPOTrainerSeparateAsync, *, sample_wait_seconds: float) -> None:
    """Drive one global step's hooks, with the mini-batches blocked for the given total."""
    trainer.on_step_begin()
    trainer._wait_for_sampleable_and_switch()
    trainer._step_sample_wait_seconds = sample_wait_seconds
    trainer.on_step_end()


def test_hybrid_rollout_switch_config_target_instantiates_dataclass():
    config = OmegaConf.create(
        {
            "_target_": "verl.trainer.config.HybridRolloutSwitchConfig",
            "switch_threshold_ratio": 0.25,
        }
    )

    switch_config = omega_conf_to_dataclass(config)

    assert isinstance(switch_config, HybridRolloutSwitchConfig)
    assert switch_config.switch_threshold_ratio == 0.25


@pytest.mark.parametrize("window_size", [0, -1])
def test_hybrid_rollout_switch_config_rejects_nonpositive_cost_window(window_size):
    with pytest.raises(ValueError, match="switch_cost_window_size must be positive"):
        HybridRolloutSwitchConfig(switch_cost_window_size=window_size)


def test_step_lends_the_engine_out_and_reclaims_it_exactly_once():
    trainer = _trainer()
    trainer.current_mode = HybridEngineMode.TRAINER

    # Weight sync ends the previous step by lending the engine to the next one's generation.
    trainer.on_step_end()
    assert trainer.current_mode == HybridEngineMode.ROLLOUT
    assert trainer.standalone_checkpoint_manager.update_calls == [1]
    assert trainer.checkpoint_manager.update_calls == [1]
    assert trainer.checkpoint_manager.resume_calls == 1
    assert trainer.pool_calls == ["enable+clear"]
    assert trainer.events[:5] == ["add", "clear", "standalone_update", "hybrid_update", "hybrid_resume"]
    assert trainer.timing_raw["switch_to_rollout"] >= 0.0
    assert len(trainer._to_rollout_costs) == 1
    # No wait history yet, so both halves of the benefit model are unavailable and their
    # metrics stay absent; the decision falls back to "lend whenever anything is missing".
    assert "separate_async/decision/per_sample_time_seconds" not in trainer._pending_sync_metrics
    assert "separate_async/decision/effective_switch_cost_seconds" not in trainer._pending_sync_metrics

    trainer.on_step_begin()
    trainer._wait_for_sampleable_and_switch()
    assert trainer.current_mode == HybridEngineMode.TRAINER
    assert trainer.sample_source.wait_calls == [16]
    assert trainer.pool_calls == ["enable+clear", "disable"]
    assert trainer.timing_raw["switch_to_trainer"] >= 0.0
    assert len(trainer._to_trainer_costs) == 1

    # Later mini-batches run through the sample hooks, which must not switch again.
    for _ in range(3):
        trainer.on_sample_begin()
        trainer.on_sample_end()
    assert trainer.checkpoint_manager.sleep_calls == 0
    assert trainer.pool_calls == ["enable+clear", "disable"]


def test_switch_to_rollout_timing_accumulates_prepare_and_wake(monkeypatch):
    @contextmanager
    def recording_timer(name, timing_raw, **_kwargs):
        yield
        timing_raw[name] = timing_raw.get(name, 0.0) + 1.0

    monkeypatch.setattr(trainer_module, "marked_timer", recording_timer)
    trainer = _trainer()
    trainer.current_mode = HybridEngineMode.TRAINER

    trainer.on_step_end()

    assert trainer.timing_raw["switch_to_rollout"] == 2.0
    assert trainer.timing_raw["update_weights"] == 1.0


def test_step_begin_reclaims_hybrid_before_submission_when_inventory_is_ready():
    trainer = _trainer(sampleable_count=16)

    trainer.on_step_begin()

    assert trainer.current_mode == HybridEngineMode.TRAINER
    assert trainer.sample_source.count_calls == 1
    assert trainer.sample_source.wait_calls == []
    assert trainer.pool_calls == ["disable"]
    assert trainer.timing_raw["switch_wait"] == 0.0
    assert trainer.timing_raw["switch_to_trainer"] >= 0.0
    assert trainer._wait_for_sampleable_and_switch() == {}


def test_wait_for_sampleable_is_a_noop_once_the_engine_is_training():
    trainer = _trainer()
    trainer.current_mode = HybridEngineMode.TRAINER

    assert trainer._wait_for_sampleable_and_switch() == {}
    assert trainer.sample_source.wait_calls == []
    assert trainer.pool_calls == []


def test_eviction_metrics_from_the_wait_reach_the_step():
    metrics = {"training/off_policy/evicted_samples": 3}
    trainer = _trainer(eviction_metrics=metrics)
    trainer._add_batch_to_generate = lambda: None

    trainer.on_step_begin()
    assert trainer.prepare_step() == metrics


def test_disabled_switching_reclaims_the_engine_without_waiting():
    trainer = _trainer(enable_switch=False)

    trainer.on_step_begin()
    assert trainer._wait_for_sampleable_and_switch() == {}
    assert trainer.current_mode == HybridEngineMode.TRAINER
    assert trainer.sample_source.wait_calls == []
    assert trainer.pool_calls == ["disable"]

    trainer.on_step_end()
    assert trainer.current_mode == HybridEngineMode.TRAINER
    assert trainer.checkpoint_manager.update_calls == []


def test_last_step_does_not_lend_the_engine_out():
    trainer = _trainer(global_steps=3, total_training_steps=3)
    trainer.current_mode = HybridEngineMode.TRAINER

    trainer.on_step_end()

    assert trainer.current_mode == HybridEngineMode.TRAINER
    assert trainer.standalone_checkpoint_manager.update_calls == [3]
    assert trainer.checkpoint_manager.update_calls == []
    assert trainer.sample_source.count_calls == 0
    assert trainer._pending_sync_metrics["separate_async/decision/sampleable_count"] == 0.0
    assert trainer._pending_sync_metrics["separate_async/decision/remaining"] == 0.0
    assert trainer._pending_sync_metrics["separate_async/decision/should_switch_to_rollout"] == 0.0


def test_inventory_gate_skips_lending_when_the_target_is_already_buffered():
    trainer = _trainer(sampleable_count=16)
    trainer.current_mode = HybridEngineMode.TRAINER

    trainer.on_step_begin()
    trainer.on_step_end()

    assert trainer.checkpoint_manager.update_calls == []
    assert trainer.pool_calls == []
    assert trainer.timing_raw["switch_wait"] == 0.0
    assert trainer._pending_sync_metrics["separate_async/decision/remaining"] == 0.0
    assert trainer._pending_sync_metrics["separate_async/decision/should_switch_to_rollout"] == 0.0


def test_cost_gate_skips_lending_when_the_remaining_work_is_cheaper_to_fill_on_standalone():
    trainer = _trainer(sampleable_count=15)
    trainer.current_mode = HybridEngineMode.TRAINER
    trainer._wait_seconds = 2.0
    trainer._wait_samples = 1
    trainer._to_rollout_costs.append(3.0)
    trainer._to_trainer_costs.append(4.0)

    trainer.on_step_end()

    assert trainer.checkpoint_manager.update_calls == []
    assert trainer._scaling_factor == 2.0
    assert trainer._pending_sync_metrics["separate_async/decision/remaining"] == 1.0
    assert trainer._pending_sync_metrics["separate_async/decision/per_sample_time_seconds"] == 2.0
    assert trainer._pending_sync_metrics["separate_async/decision/effective_switch_cost_seconds"] == 7.0
    # benefit = remaining * per_sample_time * (1 - 1/scaling_factor) = 1 * 2.0 * 0.5 = 1.0 < 7.0
    assert trainer._pending_sync_metrics["separate_async/decision/should_switch_to_rollout"] == 0.0


def test_cost_gate_lends_when_the_remaining_work_is_more_expensive_than_the_switch():
    trainer = _trainer(sampleable_count=15)
    trainer.current_mode = HybridEngineMode.TRAINER
    trainer._wait_seconds = 16.0
    trainer._wait_samples = 1
    trainer._to_rollout_costs.append(3.0)
    trainer._to_trainer_costs.append(4.0)

    trainer.on_step_end()

    assert trainer.checkpoint_manager.update_calls == [1]
    assert trainer._pending_sync_metrics["separate_async/decision/should_switch_to_rollout"] == 1.0


def test_switch_cost_window_forgets_cold_start():
    trainer = _trainer()
    trainer._to_rollout_costs.extend([100.0, 2.0, 4.0, 6.0])
    trainer._to_trainer_costs.extend([50.0, 1.0, 3.0, 5.0])

    assert trainer._effective_switch_cost() == pytest.approx(7.0)


@pytest.mark.parametrize(
    ("ratio", "parameter_sync_step", "expected"),
    [
        (0.5, 4, 32),
        (1.0, 4, 64),
        # Below one mini-batch the trainer would reclaim the GPUs with nothing to train on.
        (0.01, 4, 16),
        # A single local update per step leaves no mini-batch to overlap generation, so the floor
        # is the whole batch whatever the ratio says.
        (0.25, 1, 64),
    ],
)
def test_threshold_is_clamped_to_between_one_mini_batch_and_the_batch(ratio, parameter_sync_step, expected):
    trainer = _trainer(switch_threshold_ratio=ratio, parameter_sync_step=parameter_sync_step)

    assert trainer._switch_threshold() == expected


@pytest.mark.parametrize("ratio", [0.0, -0.1, 1.5])
def test_switching_rejects_a_ratio_outside_the_unit_interval(ratio):
    with pytest.raises(ValueError, match="switch_threshold_ratio"):
        _trainer(switch_threshold_ratio=ratio)


def test_switching_rejects_rollout_disaggregation(monkeypatch):
    with pytest.raises(ValueError, match="does not support rollout disaggregation"):
        _construct_trainer(monkeypatch, disaggregation=True)


def test_disabled_switching_does_not_create_hybrid_replicas(monkeypatch):
    trainer = _construct_trainer(monkeypatch, enable_switch=False)

    assert trainer.hybrid_rollout_config.enable_switch is False
    # No colocated replicas are created on the training GPUs without switching:
    # PPOTrainer._setup() sees this flag and creates the manager without a hybrid pool.
    assert trainer._enable_hybrid_replicas is False


def test_pool_switches_wait_for_the_manager_to_finish(monkeypatch):
    """Enabling and disabling the hybrid pool are calls on the manager actor: the trainer
    waits for the actor to finish before it changes mode or moves on."""
    awaited = []
    monkeypatch.setattr(trainer_module.ray, "get", awaited.append)
    trainer = _trainer()
    trainer.llm_server_manager = SimpleNamespace(
        enable_pool=SimpleNamespace(remote=lambda *args: ("enable", *args)),
        disable_pool=SimpleNamespace(remote=lambda *args: ("disable", *args)),
    )

    trainer.switch_to_trainer()
    assert awaited == [("disable", "hybrid")]
    assert trainer.current_mode is HybridEngineMode.TRAINER

    trainer.switch_to_rollout()
    assert awaited == [("disable", "hybrid"), ("enable", "hybrid")]
    assert trainer.current_mode is HybridEngineMode.ROLLOUT

    # The pool is already routed here: it is not enabled a second time.
    trainer.switch_to_rollout(already_registered=True)
    assert len(awaited) == 2


def test_enable_switch_creates_hybrid_replicas(monkeypatch):
    trainer = _construct_trainer(monkeypatch, enable_switch=True)

    assert trainer._enable_hybrid_replicas is True


def test_adaptive_threshold_increases_after_trainer_idle():
    trainer = _trainer(adaptive_switch_threshold=True, switch_threshold_ratio=0.5)

    ratios = []
    for _ in range(3):
        _run_step(trainer, sample_wait_seconds=2.0)
        ratios.append(trainer._switch_threshold_ratio)

    assert ratios == pytest.approx([0.5, 0.55, 0.6])


def test_adaptive_threshold_decreases_after_calm_release_interval():
    trainer = _trainer(adaptive_switch_threshold=True, switch_threshold_ratio=0.5)

    ratios = []
    for _ in range(4):
        _run_step(trainer, sample_wait_seconds=0.0)
        ratios.append(trainer._switch_threshold_ratio)

    assert ratios == pytest.approx([0.5, 0.475, 0.45, 0.425])


def test_threshold_direction_change_resets_hysteresis():
    trainer = _trainer(adaptive_switch_threshold=True, switch_threshold_ratio=0.5)

    for _ in range(3):
        _run_step(trainer, sample_wait_seconds=0.0)
    _run_step(trainer, sample_wait_seconds=2.0)
    _run_step(trainer, sample_wait_seconds=0.0)

    assert trainer._switch_threshold_ratio == pytest.approx(0.45)


def test_alternating_idle_and_calm_does_not_move_threshold():
    trainer = _trainer(adaptive_switch_threshold=True, switch_threshold_ratio=0.5)

    for sample_wait_seconds in [2.0, 0.0] * 4:
        _run_step(trainer, sample_wait_seconds=sample_wait_seconds)

    assert trainer._switch_threshold_ratio == pytest.approx(0.5)


def test_trainer_idle_is_reported():
    trainer = _trainer(switch_threshold_ratio=0.5)

    _run_step(trainer, sample_wait_seconds=2.0)

    assert trainer._pending_sync_metrics["separate_async/switch/idle"] == 1.0
    assert trainer._step_threshold == 32
    assert trainer._step_sample_wait_seconds == pytest.approx(2.0)
    assert trainer._switch_threshold_ratio == pytest.approx(0.5)


@pytest.mark.parametrize("hybrid_enabled", [True, False])
@pytest.mark.parametrize("standalone_memory", ["missing", None, 0.85])
@pytest.mark.parametrize("interpolated", [False, True])
def test_setup_standalone_memory_budget(monkeypatch, hybrid_enabled, standalone_memory, interpolated):
    trainer, standalone_calls, checkpoint_calls = _memory_budget_setup(
        monkeypatch, hybrid_enabled, standalone_memory, interpolated=interpolated
    )
    original = OmegaConf.to_container(trainer.config, resolve=False)

    trainer._setup()

    expected = 0.85 if standalone_memory == 0.85 else 0.45
    assert standalone_calls[0].actor_rollout_ref.rollout.gpu_memory_utilization == expected
    assert trainer.hybrid_config.actor_rollout_ref.rollout.gpu_memory_utilization == 0.45
    assert OmegaConf.to_container(trainer.config, resolve=False) == original
    rollout = checkpoint_calls[0]["rollout"]
    assert (rollout._manager, rollout.name) == (trainer.llm_server_manager, LLMServerManager.STANDALONE_POOL)
    assert checkpoint_calls[0]["actor_wg"] is trainer.actor_rollout_wg
    assert trainer.current_mode == (HybridEngineMode.ROLLOUT if hybrid_enabled else HybridEngineMode.TRAINER)


@pytest.mark.parametrize("hybrid_enabled", [True, False])
def test_setup_standalone_memory_failure_preserves_config(monkeypatch, hybrid_enabled):
    trainer, standalone_calls, checkpoint_calls = _memory_budget_setup(
        monkeypatch, hybrid_enabled, 0.85, fail_init=True
    )
    original = OmegaConf.to_container(trainer.config, resolve=False)

    with pytest.raises(RuntimeError, match="standalone init failed"):
        trainer._setup()

    assert standalone_calls[0].actor_rollout_ref.rollout.gpu_memory_utilization == 0.85
    assert OmegaConf.to_container(trainer.config, resolve=False) == original
    assert trainer.hybrid_config.actor_rollout_ref.rollout.gpu_memory_utilization == 0.45
    assert checkpoint_calls == []


def _memory_budget_setup(monkeypatch, hybrid_enabled, standalone_memory, *, interpolated=False, fail_init=False):
    trainer = object.__new__(PPOTrainerSeparateAsync)
    trainer._enable_hybrid_replicas = hybrid_enabled
    trainer.config = OmegaConf.create(
        {
            "memory": {"hybrid": 0.45, "standalone": 0.85},
            "actor_rollout_ref": {
                "rollout": {
                    "gpu_memory_utilization": "${memory.hybrid}" if interpolated else 0.45,
                    "name": "vllm",
                    "tensor_model_parallel_size": 1,
                    "data_parallel_size": 1,
                    "pipeline_model_parallel_size": 1,
                    "prometheus": {"enable": False},
                    "checkpoint_engine": {
                        "_target_": "verl.workers.config.CheckpointEngineConfig",
                        "backend": "nccl",
                    },
                }
            },
        }
    )
    if standalone_memory != "missing":
        trainer.config.actor_rollout_ref.rollout.standalone_gpu_memory_utilization = (
            "${memory.standalone}" if interpolated and standalone_memory is not None else standalone_memory
        )
    OmegaConf.set_struct(trainer.config, True)
    standalone_calls = []
    checkpoint_calls = []

    def base_setup(self):
        self.hybrid_config = self.config
        self.actor_rollout_wg = SimpleNamespace(workers=[object()] * 8)
        self._start_pools_before_checkpoint()

    def init_standalone_pool(*, config, start_rank=None):
        standalone_calls.append(config)
        if fail_init:
            raise RuntimeError("standalone init failed")
        return 2

    def create_checkpoint_manager(**kwargs):
        checkpoint_calls.append(kwargs)
        return object()

    trainer.llm_server_manager = SimpleNamespace(init_standalone_pool=SimpleNamespace(remote=init_standalone_pool))
    monkeypatch.setattr(trainer_module.PPOTrainer, "_setup", base_setup)
    monkeypatch.setattr(trainer_module, "CheckpointEngineManager", create_checkpoint_manager)
    return trainer, standalone_calls, checkpoint_calls


@pytest.mark.parametrize("model_engine", ["dp", "megatron", "veomni", "torchtitan"])
@pytest.mark.parametrize("hybrid_enabled", [True, False])
@pytest.mark.parametrize("standalone_memory", ["default", "null", "0.85"])
def test_setup_standalone_memory_from_hydra_override(monkeypatch, model_engine, hybrid_enabled, standalone_memory):
    trainer, standalone_calls, _ = _memory_budget_setup(monkeypatch, hybrid_enabled, None)
    overrides = [
        f"model_engine={model_engine}",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.45",
    ]
    if standalone_memory != "default":
        overrides.append(f"actor_rollout_ref.rollout.standalone_gpu_memory_utilization={standalone_memory}")
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        trainer.config = compose(config_name="ppo_trainer", overrides=overrides)

    expected = 0.85 if standalone_memory == "0.85" else 0.45
    assert trainer.config.actor_rollout_ref.rollout.standalone_gpu_memory_utilization == (
        None if standalone_memory == "null" else expected
    )
    original = OmegaConf.to_container(trainer.config, resolve=False)

    trainer._setup()

    assert standalone_calls[0].actor_rollout_ref.rollout.gpu_memory_utilization == expected
    assert trainer.config.actor_rollout_ref.rollout.gpu_memory_utilization == 0.45
    assert OmegaConf.to_container(trainer.config, resolve=False) == original


class _ResourcePool:
    """Stands in for a ``RayResourcePool``: its placement groups can be reserved, and ``events`` records it."""

    def __init__(self, name: str, events: list | None = None):
        self.name = name
        self.events = events

    def get_placement_groups(self, **kwargs):
        if self.events is not None:
            self.events.append(f"reserve {self.name}")
        return []

    def __repr__(self):
        return self.name


def _trainer_with_real_base_setup(
    monkeypatch,
    *,
    hybrid_enabled,
    hybrid_replicas=3,
    workers_per_replica=8,
    trainer_cls=PPOTrainerSeparateAsync,
    events=None,
):
    """A trainer whose ``_setup()`` runs the real ``PPOTrainer._setup``.

    What that method builds before the rollout control plane (tokenizer,
    dataloaders, worker groups, reward loop) is replaced. The test supplies
    ``LLMServerManager.create``. A replica takes ``workers_per_replica``
    workers, the same count for each parallel size, so that a replica size
    taken from one or two of the three is caught. ``trainer_cls`` is a
    subclass of ``PPOTrainer``: the trainer is built without ``__init__`` and
    gets only what ``_setup`` reads. With ``events``, the reservation of the
    training pool and the model initialization are recorded in it.
    """
    trainer = object.__new__(trainer_cls)
    trainer._enable_hybrid_replicas = hybrid_enabled
    trainer.config = OmegaConf.create(
        {
            "trainer": {"device": "cpu"},
            "global_profiler": {},
            "reward": {"reward_model": {"enable": False}},
            "actor_rollout_ref": {
                "model": {},
                "rollout": {
                    "name": "vllm",
                    "tensor_model_parallel_size": 2,
                    "data_parallel_size": 2,
                    "pipeline_model_parallel_size": 2,
                    "checkpoint_engine": {
                        "_target_": "verl.workers.config.CheckpointEngineConfig",
                        "backend": "nccl",
                    },
                },
            },
        }
    )
    for method in (
        "init_tokenizer",
        "_init_dataloader",
        "_init_dump_executor",
        "_init_resource_pool_mgr",
        "_load_checkpoint",
    ):
        setattr(trainer, method, lambda: None)
    trainer.total_training_steps = 1
    trainer.use_critic = trainer.use_reference_policy = trainer.use_teacher_policy = False

    class Worker:
        pass

    def record_init_model():
        if events is not None:
            events.append("init trainer models")

    actor_wg = SimpleNamespace(
        workers=[f"worker-{i}" for i in range(hybrid_replicas * workers_per_replica)],
        init_model=record_init_model,
    )
    training_pool = _ResourcePool("training-pool", events)
    trainer.role_worker_mapping = {base_module.Role.ActorRolloutRef: Worker}
    trainer.resource_pool_manager = SimpleNamespace(
        resource_pool_dict={"training": training_pool},
        create_resource_pool=lambda: None,
        get_resource_pool=lambda role: training_pool,
    )
    monkeypatch.setattr(base_module, "create_colocated_worker_cls", lambda class_dict: class_dict)
    monkeypatch.setattr(
        base_module,
        "RayWorkerGroup",
        lambda **kwargs: SimpleNamespace(spawn=lambda prefix_set: {name: actor_wg for name in prefix_set}),
    )
    monkeypatch.setattr(base_module, "RewardLoopManager", lambda **kwargs: None)
    monkeypatch.setattr(
        base_module, "CheckpointEngineManager", lambda **kwargs: SimpleNamespace(sleep_replicas=lambda: None)
    )
    monkeypatch.setattr(trainer_module, "CheckpointEngineManager", lambda **kwargs: object())
    return trainer


def _manager_with_pending_pool_requests(standalone_calls: list):
    """A manager whose pool requests return tokens that only ``ray.get`` settles.

    ``standalone_calls`` receives the ``start_rank`` of every standalone request.
    """

    def init_standalone_pool(*, config, start_rank=None):
        standalone_calls.append(start_rank)
        return "standalone-pool"

    return SimpleNamespace(
        init_hybrid_pool=SimpleNamespace(remote=lambda **kwargs: "hybrid-pool"),
        init_standalone_pool=SimpleNamespace(remote=init_standalone_pool),
    )


def _trainer_recording_the_setup_order(
    monkeypatch, *, hybrid_enabled, standalone="pending", hybrid_fails=False, trainer_cls=PPOTrainerSeparateAsync
):
    """A trainer that runs the real ``PPOTrainer._setup`` and records its order in ``events``.

    Recorded: every wait of the base setup (a ``ray.get`` on requests that can still
    block or fail), the checkpoint engine managers it builds, the hybrid engines going
    to sleep, the checkpoint load, and the ``start_rank`` of a standalone request. Not
    recorded: a wait on no pool, and the trainer's own read of the replica count,
    which comes after the base setup has waited for the pool.

    ``standalone`` is what the standalone pool does while the trainer sets up: it
    stays ``pending``, it is ready before the hybrid pool is (``ready first``), it
    fails before then (``failed first``), it has failed by the time the hybrid pool
    is ready (``failed meanwhile``), or it fails while the checkpoint loads
    (``fails later``). ``hybrid_fails``: the hybrid pool fails to be created.
    ``trainer_cls`` is the trainer whose ``_setup()`` runs: the separate-async
    trainer requests the standalone pool in the hook, the others start no pool.
    """
    events: list = []

    def create(cls, config, **kwargs):
        return _manager_with_pending_pool_requests(events)

    monkeypatch.setattr(LLMServerManager, "create", classmethod(create))
    trainer = _trainer_with_real_base_setup(
        monkeypatch, hybrid_enabled=hybrid_enabled, hybrid_replicas=3, trainer_cls=trainer_cls
    )
    trainer._load_checkpoint = lambda: events.append("load checkpoint")

    def build_hybrid_manager(**kwargs):
        events.append("hybrid checkpoint manager")
        return SimpleNamespace(sleep_replicas=lambda: events.append("sleep hybrid engines"))

    def build_standalone_manager(**kwargs):
        events.append("standalone checkpoint manager")
        return object()

    monkeypatch.setattr(base_module, "CheckpointEngineManager", build_hybrid_manager)
    monkeypatch.setattr(trainer_module, "CheckpointEngineManager", build_standalone_manager)

    def get(refs):
        if isinstance(refs, list) and refs:
            events.append(refs)
        for ref in refs if isinstance(refs, list) else [refs]:
            assert isinstance(ref, str), f"waited for {refs!r}"
            if ref == "hybrid-pool" and hybrid_fails:
                raise RuntimeError("hybrid init failed")
            if ref == "standalone-pool" and standalone not in ("pending", "ready first"):
                raise RuntimeError("standalone init failed")
        return 2 if isinstance(refs, str) else [2 for _ in refs]

    hybrid_waited = False
    passes = 0

    def wait(refs, num_returns=1, timeout=None):
        nonlocal hybrid_waited, passes
        if timeout is not None:
            # The check that follows the wait for the hybrid pool: it reports the pools
            # that failed by now and does not wait for the others.
            assert timeout == 0, "a pool that is still being created must not be waited for before the checkpoint"
            assert "hybrid-pool" not in refs, "the wait for the hybrid pool must block"
            failed = [ref for ref in refs if standalone == "failed meanwhile"]
            return failed, [ref for ref in refs if ref not in failed]
        assert num_returns == 1, "the wait for the hybrid pool must take one request at a time"
        passes += 1
        assert passes <= 2, "the wait for the hybrid pool does not end: the hybrid pool and one standalone pool are all"
        if "hybrid-pool" in refs:
            assert not hybrid_waited, "the hybrid pool is waited for twice"
        if standalone in ("ready first", "failed first") and "standalone-pool" in refs:
            first = "standalone-pool"
        elif "hybrid-pool" in refs:
            first = "hybrid-pool"
        else:
            first = refs[0]
        hybrid_waited = hybrid_waited or first == "hybrid-pool"
        return [first], [ref for ref in refs if ref != first]

    monkeypatch.setattr(trainer_module.ray, "get", get)
    monkeypatch.setattr(trainer_module.ray, "wait", wait)
    return trainer, events


def test_setup_waits_for_the_hybrid_pool_then_loads_the_checkpoint_then_waits_for_the_standalone_pool(monkeypatch):
    """The standalone pool is requested before the hybrid pool is waited for, with the
    first rank the hybrid replicas leave free. The hybrid pool is waited for before
    the checkpoint loads; the standalone pool keeps starting while the checkpoint
    loads and is waited for after it, before the checkpoint engine manager of the
    trainer is built."""
    trainer, events = _trainer_recording_the_setup_order(monkeypatch, hybrid_enabled=True)

    trainer._setup()

    # Twenty-four training workers at eight per replica leave ranks 0-2 to the hybrid replicas.
    assert events == [
        3,
        ["hybrid-pool"],
        "hybrid checkpoint manager",
        "sleep hybrid engines",
        "load checkpoint",
        ["standalone-pool"],
        "standalone checkpoint manager",
    ]
    assert trainer._standalone_pool_ref == "standalone-pool"


def test_setup_waits_for_the_hybrid_pool_on_its_own_when_the_standalone_pool_is_ready_first(monkeypatch):
    """A standalone pool that is ready before the hybrid pool does not end the wait:
    the hybrid pool is waited for next, on its own, and the checkpoint still loads
    before the standalone pool is read again."""
    trainer, events = _trainer_recording_the_setup_order(monkeypatch, hybrid_enabled=True, standalone="ready first")

    trainer._setup()

    assert events == [
        3,
        ["standalone-pool"],
        ["hybrid-pool"],
        "hybrid checkpoint manager",
        "sleep hybrid engines",
        "load checkpoint",
        ["standalone-pool"],
        "standalone checkpoint manager",
    ]


def test_setup_without_hybrid_replicas_requests_the_standalone_pool_before_the_checkpoint_loads(monkeypatch):
    """Without hybrid replicas the standalone pool is requested without a ``start_rank``,
    before the checkpoint loads, and waited for after it."""
    trainer, events = _trainer_recording_the_setup_order(monkeypatch, hybrid_enabled=False)

    trainer._setup()

    assert events == [None, "load checkpoint", ["standalone-pool"], "standalone checkpoint manager"]


def test_setup_without_hybrid_replicas_reports_a_standalone_pool_that_fails_after_the_checkpoint_loads(monkeypatch):
    """Without hybrid replicas nothing watches the standalone pool while it is created:
    its failure surfaces at the wait that follows the checkpoint load."""
    trainer, events = _trainer_recording_the_setup_order(monkeypatch, hybrid_enabled=False, standalone="fails later")

    with pytest.raises(RuntimeError, match="standalone init failed"):
        trainer._setup()

    assert events == [None, "load checkpoint", ["standalone-pool"]]


def test_setup_stops_at_once_when_the_standalone_pool_fails_while_the_hybrid_pool_is_created(monkeypatch):
    """A standalone pool that fails before the hybrid pool is ready is reported then:
    the hybrid pool is not waited for first."""
    trainer, events = _trainer_recording_the_setup_order(monkeypatch, hybrid_enabled=True, standalone="failed first")

    with pytest.raises(RuntimeError, match="standalone init failed"):
        trainer._setup()

    assert events == [3, ["standalone-pool"]]


def test_setup_reports_a_hybrid_pool_that_fails_to_be_created(monkeypatch):
    """A hybrid pool that fails is reported as soon as the wait for it returns, before
    the checkpoint engine manager is built and the checkpoint loads."""
    trainer, events = _trainer_recording_the_setup_order(monkeypatch, hybrid_enabled=True, hybrid_fails=True)

    with pytest.raises(RuntimeError, match="hybrid init failed"):
        trainer._setup()

    assert events == [3, ["hybrid-pool"]]


def test_setup_reports_a_standalone_pool_that_failed_by_the_time_the_hybrid_pool_was_ready(monkeypatch):
    """A standalone pool that has failed by the time the hybrid pool is ready is
    reported before the hybrid engines sleep and the checkpoint loads."""
    trainer, events = _trainer_recording_the_setup_order(
        monkeypatch, hybrid_enabled=True, standalone="failed meanwhile"
    )

    with pytest.raises(RuntimeError, match="standalone init failed"):
        trainer._setup()

    assert events == [3, ["hybrid-pool"], ["standalone-pool"]]


def test_setup_reports_a_standalone_pool_that_fails_while_the_checkpoint_loads(monkeypatch):
    """A standalone pool that is still being created when the hybrid pool is ready
    is not waited for: the checkpoint loads first, and the failure surfaces at the
    wait that follows it."""
    trainer, events = _trainer_recording_the_setup_order(monkeypatch, hybrid_enabled=True, standalone="fails later")

    with pytest.raises(RuntimeError, match="standalone init failed"):
        trainer._setup()

    assert events == [
        3,
        ["hybrid-pool"],
        "hybrid checkpoint manager",
        "sleep hybrid engines",
        "load checkpoint",
        ["standalone-pool"],
    ]


@pytest.mark.parametrize("trainer_cls", [PPOTrainerSync, PPOTrainerColocateAsync])
def test_setup_of_a_trainer_without_a_standalone_pool_waits_for_the_hybrid_pool_only(monkeypatch, trainer_cls):
    """The sync and the colocate-async trainers keep the hook of the base class and
    start no pool: they wait for the hybrid pool and for nothing else."""
    trainer, events = _trainer_recording_the_setup_order(monkeypatch, hybrid_enabled=True, trainer_cls=trainer_cls)

    trainer._setup()

    assert events == [["hybrid-pool"], "hybrid checkpoint manager", "sleep hybrid engines", "load checkpoint"]


def test_setup_run_again_requests_the_standalone_pool_from_the_new_manager(monkeypatch):
    """Every ``_setup()`` creates its own manager. A second run asks that manager for the
    standalone pool instead of reusing the request sent to the previous one."""
    requests: list[list] = []

    def create(cls, config, **kwargs):
        requests.append([])
        return _manager_with_pending_pool_requests(requests[-1])

    monkeypatch.setattr(LLMServerManager, "create", classmethod(create))
    trainer = _trainer_with_real_base_setup(monkeypatch, hybrid_enabled=False)

    trainer._setup()
    trainer._setup()

    # One request per manager, sent without ``start_rank``: no hybrid pool holds the leading ranks.
    assert requests == [[None], [None]]


def _trainer_recording_the_init_order(monkeypatch, *, hybrid_enabled, parallel_rollout_init=None):
    """A trainer that runs the real ``PPOTrainer._setup`` and records, in ``events``, when
    the training pool is reserved, when the standalone pool is requested (with its
    ``start_rank``), when the trainer models initialize, when the checkpoint loads and
    every wait on a list of pool requests. ``parallel_rollout_init`` is the value of
    ``trainer.v1.separate_async.parallel_rollout_init``; ``None`` leaves it unset.
    """
    events: list = []

    def create(cls, config, **kwargs):
        def init_standalone_pool(*, config, start_rank=None):
            events.append(("request standalone pool", start_rank))
            return "standalone-pool"

        return SimpleNamespace(
            init_hybrid_pool=SimpleNamespace(remote=lambda **kwargs: "hybrid-pool"),
            init_standalone_pool=SimpleNamespace(remote=init_standalone_pool),
        )

    monkeypatch.setattr(LLMServerManager, "create", classmethod(create))
    trainer = _trainer_with_real_base_setup(monkeypatch, hybrid_enabled=hybrid_enabled, events=events)
    if parallel_rollout_init is not None:
        trainer.config.trainer.v1 = {"separate_async": {"parallel_rollout_init": parallel_rollout_init}}
    trainer._load_checkpoint = lambda: events.append("load checkpoint")

    def get(refs):
        if isinstance(refs, list) and refs:
            events.append(list(refs))
        return 2 if isinstance(refs, str) else [2 for _ in refs]

    def wait(refs, num_returns=1, timeout=None):
        if timeout is not None:
            return [], list(refs)
        return [refs[0]], list(refs[1:])

    monkeypatch.setattr(trainer_module.ray, "get", get)
    monkeypatch.setattr(trainer_module.ray, "wait", wait)
    return trainer, SimpleNamespace(events=events)


def test_base_trainer_starts_no_pool_before_the_trainer_init():
    assert PPOTrainer._start_pools_before_trainer_init(SimpleNamespace()) == []


@pytest.mark.parametrize("parallel_rollout_init", [None, True])
def test_setup_without_hybrid_replicas_starts_the_standalone_pool_while_the_trainer_initializes(
    monkeypatch, parallel_rollout_init
):
    """By default, without hybrid replicas, the training pool is reserved and the
    standalone pool requested before the trainer models initialize; the pool is only
    waited for once the checkpoint is loaded."""
    trainer, rec = _trainer_recording_the_init_order(
        monkeypatch, hybrid_enabled=False, parallel_rollout_init=parallel_rollout_init
    )

    trainer._setup()

    assert rec.events == [
        "reserve training-pool",
        ("request standalone pool", None),
        "init trainer models",
        "load checkpoint",
        ["standalone-pool"],
    ]
    assert trainer._standalone_pool_ref == "standalone-pool"
    assert trainer.current_mode == HybridEngineMode.TRAINER


def test_setup_with_parallel_rollout_init_off_starts_the_standalone_pool_after_the_trainer(monkeypatch):
    """``parallel_rollout_init=False`` keeps the start of the standalone pool after the
    trainer models, without reserving the trainer's pools first."""
    trainer, rec = _trainer_recording_the_init_order(monkeypatch, hybrid_enabled=False, parallel_rollout_init=False)

    trainer._setup()

    assert rec.events == [
        "init trainer models",
        ("request standalone pool", None),
        "load checkpoint",
        ["standalone-pool"],
    ]


def test_setup_with_hybrid_replicas_starts_the_standalone_pool_after_the_trainer(monkeypatch):
    """With hybrid replicas, ``parallel_rollout_init`` is ignored: the standalone pool
    takes the ranks after the hybrid replicas and starts while they are created."""
    trainer, rec = _trainer_recording_the_init_order(monkeypatch, hybrid_enabled=True, parallel_rollout_init=True)

    trainer._setup()

    assert rec.events[:2] == ["init trainer models", ("request standalone pool", 3)]
    assert "reserve training-pool" not in rec.events


def test_compute_old_log_prob_skips_save_model_to_cpu_when_sync_step_is_one(monkeypatch):
    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        trainer_module.PPOTrainer,
        "_compute_old_log_prob",
        lambda self, batch, metrics: calls.append(("super", self.local_trigger_step)) or batch,
    )

    def make_stub(parameter_sync_step: int, *, bypass_mode: bool = False) -> PPOTrainerSeparateAsync:
        trainer = object.__new__(PPOTrainerSeparateAsync)
        trainer.config = OmegaConf.create({"algorithm": {"rollout_correction": {"bypass_mode": bypass_mode}}})
        trainer.parameter_sync_step = parameter_sync_step
        trainer.actor_rollout_wg = SimpleNamespace(
            save_model_to_cpu=lambda slot: calls.append(("save", slot)),
            restore_model_from_cpu=lambda slot: calls.append(("restore", slot)),
            clear_cpu_model=lambda slot: calls.append(("clear", slot)),
        )
        return trainer

    # parameter_sync_step == 1: local_trigger_step is always 0, so snapshot 0 is never restored and must be skipped.
    calls.clear()
    t1 = make_stub(parameter_sync_step=1)
    t1.local_trigger_step = 0
    t1._compute_old_log_prob("b0", {})
    assert calls == [("super", 0)]

    # parameter_sync_step > 1: snapshot 0 is saved at trigger 0 and restored at trigger 1.
    calls.clear()
    t2 = make_stub(parameter_sync_step=2)
    t2.local_trigger_step = 0
    t2._compute_old_log_prob("b0", {})
    t2.local_trigger_step = 1
    t2._compute_old_log_prob("b1", {})
    assert calls == [
        ("save", 0),
        ("super", 0),
        ("save", 1),
        ("restore", 0),
        ("super", 1),
        ("restore", 1),
        ("clear", 1),
    ]


def test_detach_actor_worker_delegates_cpu_snapshot_to_engine(monkeypatch):
    from verl.workers.engine.base import BaseEngine
    from verl.workers.engine.fsdp import transformer_impl as fsdp_impl
    from verl.workers.engine_workers import DetachActorWorker

    class DummyEngine(BaseEngine):
        def __init__(self):
            self.weight = 10

        def save_model_to_cpu(self):
            return ("snap", self.weight)

        def restore_model_from_cpu(self, saved_state):
            tag, val = saved_state
            assert tag == "snap"
            self.weight = val

    engine = DummyEngine()
    worker = object.__new__(DetachActorWorker)
    worker.actor = SimpleNamespace(engine=engine)

    worker.save_model_to_cpu(0)
    engine.weight = 99
    worker.restore_model_from_cpu(0)
    assert engine.weight == 10
    worker.clear_cpu_model(0)
    assert 0 not in worker.cpu_saved_models

    # Verify FSDPEngine dispatches FSDP1 vs FSDP2/VeOmni snapshot formats correctly.
    events: list[tuple] = []
    monkeypatch.setattr(fsdp_impl, "fsdp1_sharded_save_to_cpu", lambda m: ("fsdp1_state", m))
    monkeypatch.setattr(fsdp_impl, "fsdp1_sharded_load_from_cpu", lambda m, s: events.append(("load1", m, s)))
    monkeypatch.setattr(fsdp_impl, "fsdp2_sharded_save_to_cpu", lambda m: ({"w": m}, "spec"))
    monkeypatch.setattr(
        fsdp_impl, "fsdp2_sharded_load_from_cpu", lambda m, s, spec: events.append(("load2", m, s, spec))
    )

    for strategy in ("fsdp2", "veomni"):
        e2 = object.__new__(fsdp_impl.FSDPEngine)
        e2.module = f"mod_{strategy}"
        e2.engine_config = SimpleNamespace(strategy=strategy)
        saved2 = e2.save_model_to_cpu()
        assert saved2 == ({"w": f"mod_{strategy}"}, "spec")
        e2.restore_model_from_cpu(saved2)

    e1 = object.__new__(fsdp_impl.FSDPEngine)
    e1.module = "mod_fsdp1"
    e1.engine_config = SimpleNamespace(strategy="fsdp")
    saved1 = e1.save_model_to_cpu()
    assert saved1 == ("fsdp1_state", "mod_fsdp1")
    e1.restore_model_from_cpu(saved1)

    assert events == [
        ("load2", "mod_fsdp2", {"w": "mod_fsdp2"}, "spec"),
        ("load2", "mod_veomni", {"w": "mod_veomni"}, "spec"),
        ("load1", "mod_fsdp1", ("fsdp1_state", "mod_fsdp1")),
    ]


def test_cached_replay_reclaims_engine_without_waiting(monkeypatch):
    trainer = _trainer()
    skip = SimpleNamespace(steps=[1], is_enabled=lambda: True, has_v1_cache=lambda step: True)
    monkeypatch.setitem(trainer_module.SkipManager.skip_instances, "rollout_tq", skip)
    trainer._wait_for_sampleable = lambda *args: pytest.fail("cached replay must not wait for live groups")
    assert trainer._wait_for_sampleable_and_switch() == {}
    assert trainer.current_mode == HybridEngineMode.TRAINER


def test_aux_reclaim_lifecycle(monkeypatch):
    import sys
    from urllib.parse import quote

    import transfer_queue as tq

    from verl.trainer.ppo.v1.tq_aux_output import AuxTrainerState

    object_store = SimpleNamespace(aux_salt_prefix=lambda root, salt: f"{root}/{quote(salt, safe='')}/")
    monkeypatch.setitem(sys.modules, "vllm.distributed.aux_output_connector.object_store", object_store)
    trainer = _trainer(global_steps=4, total_training_steps=10)
    events = trainer.events
    monkeypatch.setattr(tq, "get_aux_store", lambda: SimpleNamespace(remove_prefix=events.append), raising=False)
    rows = {
        "old": {"is_prompt": True, "status": "finished", "global_steps": 1},
        "old_0": {"is_session": True, "status": "finished"},
        "p4": {"is_prompt": True, "status": "pending", "global_steps": 4},
    }
    monkeypatch.setattr(tq, "kv_list", lambda partition_id: {partition_id: rows})
    aux_kwargs = dict(
        rollout_uses_object_store=True,
        teacher_uses_object_store=True,
        namespace="ns",
        object_key_prefixes=["student", "teacher"],
        restore_key_prefix="restore/",
    )

    trainer.trainer_mode = "separate_async"
    trainer.actor_rollout_wg = SimpleNamespace(execute_func_rank_zero=lambda fn, prefixes: fn(prefixes))
    standalone = trainer.standalone_checkpoint_manager
    state = AuxTrainerState(**aux_kwargs)
    hybrid = trainer.hybrid_rollout_config
    standalone_only = HybridRolloutSwitchConfig(enable_switch=False)
    # Switching and asynchronous publication each keep one more version live for the pending prompt.
    for config, publish_weights, version in ((hybrid, True, 0), (hybrid, False, 1), (standalone_only, False, 2)):
        trainer.hybrid_rollout_config = config
        standalone.backend_cls.support_publish_weights = publish_weights
        state.maybe_reclaim(trainer)
        assert events == [f"student/ns%3A{version}/", f"teacher/ns%3A{version}/"]
        events.clear()

    # Restored objects must survive until the last pre-resume row drains.
    rows.clear()
    trainer.global_steps = 6
    trainer.hybrid_rollout_config = hybrid
    standalone.backend_cls.support_publish_weights = True
    trainer.aux_state = state
    state.on_load_checkpoint(trainer.global_steps)
    trainer.on_init_end()
    assert standalone.update_calls == [6]
    assert events == ["standalone_update", "hybrid_update", "standalone_wait"]

    events.clear()
    trainer.global_steps = 7
    rows["old_0_0"] = {"status": "success", "global_steps": 6}
    rows["p7"] = {"is_prompt": True, "status": "running", "global_steps": 7}
    state.maybe_reclaim(trainer)
    assert events == []
    del rows["old_0_0"]
    state.maybe_reclaim(trainer)
    assert events == ["restore/"]

    # Teacher requests can still use version 6 even with an empty queue and no pending weight update.
    rows.clear()
    standalone.backend_cls.support_publish_weights = False
    state.maybe_reclaim(trainer)
    assert events == ["restore/"]
    trainer.global_steps = 8
    state.maybe_reclaim(trainer)
    assert events == ["restore/", "student/ns%3A6/", "teacher/ns%3A6/"]

    events.clear()
    trainer.llm_server_manager.get_all_servers = SimpleNamespace(remote=lambda: ["s0"])
    trainer.llm_server_manager.remove_servers = SimpleNamespace(remote=lambda servers: events.append("remove"))
    trainer.teacher_model_manager = SimpleNamespace(
        abort_replicas=lambda reject_request, reset_prefix_cache: events.append(
            ("teacher_abort", reject_request, reset_prefix_cache)
        )
    )
    state.cleanup(trainer)
    assert events == [
        "standalone_wait",
        "hybrid_wait",
        "remove",
        "standalone_abort",
        "hybrid_abort",
        ("teacher_abort", True, False),
        "student/ns%3A",
        "teacher/ns%3A",
    ]

    # Teacher-only storage does not depend on the rollout weight version.
    events.clear()
    teacher_only = dict(aux_kwargs, rollout_uses_object_store=False, object_key_prefixes=["teacher"])
    trainer.aux_state = AuxTrainerState(**teacher_only)
    trainer.on_init_end()
    assert events == ["standalone_update", "hybrid_update"]

    # Record the wait, since submitting a flush alone cannot protect the objects from deletion.
    def ray_get(refs):
        if isinstance(refs, list):
            events.extend(refs)
        return refs

    monkeypatch.setattr(trainer_module.ray, "get", ray_get)
    student_server = SimpleNamespace(flush_aux_output=SimpleNamespace(remote=lambda: "student"))
    teacher_server = SimpleNamespace(flush_aux_output=SimpleNamespace(remote=lambda: "teacher"))
    targets = SimpleNamespace(server_handles=[student_server])
    sync_trainer = object.__new__(PPOTrainerSync)
    sync_trainer.trainer_mode = "sync"
    sync_trainer.global_steps = 1
    sync_trainer.actor_rollout_wg = trainer.actor_rollout_wg
    sync_trainer.llm_server_manager = SimpleNamespace(
        get_pool_weight_transfer_targets=SimpleNamespace(remote=lambda pool: targets)
    )
    sync_trainer.teacher_model_manager = SimpleNamespace(server_handles={"default": [teacher_server]})
    for free_cache_engine, expected_flushes in ((False, ["student", "teacher"]), (True, ["teacher"])):
        events.clear()
        sync_trainer.config = OmegaConf.create(
            {"actor_rollout_ref": {"rollout": {"free_cache_engine": free_cache_engine}}}
        )
        AuxTrainerState(**aux_kwargs).maybe_reclaim(sync_trainer)
        assert events == [*expected_flushes, "student/ns%3A0/", "teacher/ns%3A0/"]
