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
import logging
import os
import time
from collections import deque
from copy import deepcopy
from enum import Enum

import ray
from omegaconf import DictConfig, OmegaConf
from transfer_queue import KVBatchMeta

from verl.checkpoint_engine import CheckpointEngineManager, RolloutPoolHandle
from verl.trainer.config import HybridRolloutSwitchConfig
from verl.trainer.ppo.utils import Role, need_reward_model
from verl.trainer.ppo.v1.trainer_base import PPOTrainer, register_trainer
from verl.trainer.utils.skip import SkipManager
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.utils.profiler import marked_timer
from verl.workers.engine_workers import DetachActorWorker
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient, LLMServerManager

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class HybridEngineMode(Enum):
    TRAINER = "trainer"
    ROLLOUT = "rollout"


@register_trainer("separate_async")
class PPOTrainerSeparateAsync(PPOTrainer):
    """Asynchronous PPO trainer
    1. Trainer and rollout are separate, trainer may switch to rollout if idle.
    2. Partial rollout is enabled.
    """

    # Default for instances that bypass __init__ (e.g. test stubs): hybrid
    # replicas are enabled unless hybrid_rollout.enable_switch=False.
    _enable_hybrid_replicas = True
    _standalone_pool_ref = None
    _elasticity_enabled = False

    def __init__(self, config: DictConfig):
        train_batch_size = config.data.train_batch_size
        ppo_mini_batch_size = config.actor_rollout_ref.actor.ppo_mini_batch_size
        parameter_sync_step = config.trainer.v1.separate_async.parameter_sync_step
        assert train_batch_size == parameter_sync_step * ppo_mini_batch_size, (
            f"train_batch_size must equal parameter_sync_step * ppo_mini_batch_size in separate async "
            f"training, but got train_batch_size={train_batch_size}, "
            f"parameter_sync_step={parameter_sync_step}, ppo_mini_batch_size={ppo_mini_batch_size}"
        )
        assert config.actor_rollout_ref.rollout.nnodes > 0, "nnodes must be > 0 in separate async training"
        assert config.actor_rollout_ref.rollout.n_gpus_per_node > 0, (
            "n_gpus_per_node must be > 0 in separate async training"
        )
        assert config.actor_rollout_ref.rollout.checkpoint_engine.backend not in ("naive", "vllm_ipc"), (
            "please use nccl/nixl/mooncake/vllm_nccl/vllm_sparse_nccl/vllm_sharded_rdt/vllm_nccl_m2n, etc. "
            "backend for separate async training"
        )
        if need_reward_model(config):
            assert config.reward.reward_model.enable_resource_pool, (
                "Colocate reward model (reward.reward_model.enable_resource_pool=False) is not supported "
                "in separate async mode, because the standalone rollout never pauses to free GPU memory. "
                "Use standalone mode (reward.reward_model.enable_resource_pool=True) instead."
            )

        super().__init__(config)

        # Hybrid replicas on the training GPUs exist only to be lent to generation
        # between steps: without enable_switch they would sleep through all
        # steady-state training and only ever serve warmup and validation, while
        # permanently costing engine init, a startup weight sync, and the offload /
        # memory headroom their wake-ups require. They are therefore created only
        # when enable_switch=True.
        self.hybrid_rollout_config: HybridRolloutSwitchConfig = omega_conf_to_dataclass(
            self.config.trainer.v1.separate_async.hybrid_rollout
        )
        # Read by PPOTrainer._setup() (triggered by init()).
        self._enable_hybrid_replicas = self.hybrid_rollout_config.enable_switch
        if self.hybrid_rollout_config.enable_switch:
            # No support for PD disaggregation for switching
            rollout_cfg = self.config.get("actor_rollout_ref", {}).get("rollout", {})
            disaggregation_cfg = rollout_cfg.get("disaggregation", {})
            if bool(disaggregation_cfg.get("enabled", False)):
                raise ValueError(
                    "trainer.v1.separate_async.hybrid_rollout.enable_switch does not support rollout disaggregation: "
                    "step-boundary redistribution relies on paused replicas queueing new requests"
                )
            self._init_hybrid_rollout_state()

        raw_elasticity_cfg = self.config.trainer.v1.separate_async.get("elasticity", None)
        raw_mode = raw_elasticity_cfg.get("mode", "off") if raw_elasticity_cfg is not None else "off"
        if raw_mode == "off":
            return
        self._init_elasticity(raw_elasticity_cfg)

    def _init_elasticity(self, raw_elasticity_cfg) -> None:
        """Lazily initialize elasticity config, state, and validation callback only when mode != 'off'."""
        from verl.trainer.config import ElasticityConfig
        from verl.trainer.ppo.v1.elasticity import (
            ElasticityHistory,
            ShadowDecisionLogger,
            validate_elasticity_config,
        )

        self.elasticity_config: ElasticityConfig = omega_conf_to_dataclass(raw_elasticity_cfg)
        validate_elasticity_config(self.config, self.elasticity_config, self.hybrid_rollout_config)
        self._elasticity_enabled = True
        self._elasticity_generation = 0
        self._elasticity_history = ElasticityHistory()
        self._elasticity_shadow_logger = ShadowDecisionLogger(
            enabled=self.elasticity_config.shadow_log_decisions,
            log_path=self.elasticity_config.shadow_log_path,
        )
        self._elasticity_observer = None
        self._elasticity_observer_handles = None
        self._elasticity_clock = time.time
        self._elasticity_validation_active = False
        self._elasticity_warned_no_controller = False
        self._last_step_sample_wait_seconds = 0.0
        self._elasticity_last_actor_dispatch_metadata = None
        self._elasticity_base_on_validate_end = self.on_validate_end
        self._elasticity_base_balanced_batches = self._balanced_batches

        def _elasticity_on_validate_end() -> None:
            """Clear validation-active guard after base ``on_validate_end`` completes."""
            try:
                self._elasticity_base_on_validate_end()
            finally:
                self._elasticity_validation_active = False

        def _elasticity_balanced_batches(
            batch, *, worker_group, mesh_name, extra_info, model_config=None, metrics=None
        ):
            """Capture merged actor dispatch metadata read-only before delegating to ``_balanced_batches``."""
            if mesh_name == "actor" and model_config is not None:
                self._elasticity_last_actor_dispatch_metadata = {
                    **(batch.extra_info or {}),
                    **(extra_info or {}),
                }
            yield from self._elasticity_base_balanced_batches(
                batch,
                worker_group=worker_group,
                mesh_name=mesh_name,
                extra_info=extra_info,
                model_config=model_config,
                metrics=metrics,
            )

        self.on_validate_end = _elasticity_on_validate_end
        self._balanced_batches = _elasticity_balanced_batches

    def _init_resource_pool_mgr(self):
        super()._init_resource_pool_mgr()
        # Replace ActorRolloutRefWorker with DetachActorWorker to get CPU save/restore
        # capability needed for Decoupled PPO when parameter_sync_step > 1.
        # The base class uses a pure Actor role when hybrid replicas are disabled.
        if Role.Actor in self.role_worker_mapping:
            self.role_worker_mapping[Role.Actor] = ray.remote(DetachActorWorker)
            if Role.RefPolicy in self.role_worker_mapping:
                self.role_worker_mapping[Role.RefPolicy] = ray.remote(DetachActorWorker)
        elif Role.ActorRolloutRef in self.role_worker_mapping:
            self.role_worker_mapping[Role.ActorRolloutRef] = ray.remote(DetachActorWorker)
        elif Role.ActorRollout in self.role_worker_mapping:
            self.role_worker_mapping[Role.ActorRollout] = ray.remote(DetachActorWorker)

    def _init_hybrid_rollout_state(self) -> None:
        config = self.hybrid_rollout_config
        self._switch_threshold_ratio = config.switch_threshold_ratio
        self._idle_steps = 0
        self._calm_steps = 0
        self._step_sample_wait_seconds = 0.0
        self._step_wait_samples = 0
        self._sample_start = time.perf_counter()
        self._step_threshold = 0
        self._wait_seconds = 0.0
        self._wait_samples = 0
        self._to_rollout_costs: deque[float] = deque(maxlen=config.switch_cost_window_size)
        self._to_trainer_costs: deque[float] = deque(maxlen=config.switch_cost_window_size)
        rollout_cfg = self.config.get("actor_rollout_ref", {}).get("rollout", {})
        trainer_cfg = self.config.trainer
        hybrid_gpus = trainer_cfg.nnodes * trainer_cfg.n_gpus_per_node
        standalone_gpus = rollout_cfg.nnodes * rollout_cfg.n_gpus_per_node
        # TODO: Use a more accurate or dynamic scaling factor.
        self._scaling_factor = (hybrid_gpus + standalone_gpus) / standalone_gpus

    def _standalone_pool_config(self):
        """Config of the standalone pool.

        Standalone replicas have dedicated GPUs; keep their memory budget
        separate from the hybrid replicas that share GPUs with training.
        """
        standalone_config = deepcopy(self.config)
        standalone_rollout_config = standalone_config.actor_rollout_ref.rollout
        standalone_memory = standalone_rollout_config.get("standalone_gpu_memory_utilization")
        if standalone_memory is not None:
            standalone_rollout_config.gpu_memory_utilization = standalone_memory
        return standalone_config

    def _parallel_rollout_init(self) -> bool:
        """Whether the standalone pool starts while the trainer workers load their models.

        Only without hybrid replicas (``trainer.v1.separate_async.parallel_rollout_init``, default true). With
        hybrid replicas the standalone pool starts in :meth:`_start_pools_before_checkpoint`, while the hybrid pool
        is created and the checkpoint loads.
        """
        if self._enable_hybrid_replicas:
            return False
        return bool(OmegaConf.select(self.config, "trainer.v1.separate_async.parallel_rollout_init", default=True))

    def _start_pools_before_trainer_init(self) -> list:
        """Start the standalone pool before the trainer initializes (see :meth:`_parallel_rollout_init`).

        The placement groups of the trainer's resource pools are reserved first, so the standalone replicas can only
        take the remaining devices.
        """
        if not self._parallel_rollout_init():
            return []
        self._reserve_resource_pools()
        logger.info("[V1SepAsync] trainer resource pools reserved; starting the standalone rollout pool in parallel")
        self._standalone_pool_ref = self.llm_server_manager.init_standalone_pool.remote(
            config=self._standalone_pool_config()
        )
        return [self._standalone_pool_ref]

    def _start_pools_before_checkpoint(self) -> list:
        """Start the standalone pool now, unless it started before the trainer init; with hybrid replicas it takes
        the ranks after them."""
        if self._standalone_pool_ref is not None:
            return []
        hybrid_replicas = None
        if self._enable_hybrid_replicas:
            hybrid_replicas = len(self.actor_rollout_wg.workers) // LLMServerManager.replica_world_size(
                self.config.actor_rollout_ref.rollout
            )
        self._standalone_pool_ref = self.llm_server_manager.init_standalone_pool.remote(
            config=self._standalone_pool_config(), start_rank=hybrid_replicas
        )
        return [self._standalone_pool_ref]

    def _setup(self):
        # Every setup creates a new manager; a request kept from an earlier one would not reach it.
        self._standalone_pool_ref = None
        super()._setup()

        num_standalone_replicas = ray.get(self._standalone_pool_ref)

        # create checkpoint engine manager for trainer and standalone rollout
        checkpoint_engine_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine)
        self.standalone_checkpoint_manager = CheckpointEngineManager(
            config=checkpoint_engine_config,
            actor_wg=self.actor_rollout_wg,
            rollout=RolloutPoolHandle(self.llm_server_manager, LLMServerManager.STANDALONE_POOL),
        )

        # hybrid engine is in rollout mode after initialization
        if self._enable_hybrid_replicas:
            self.current_mode = HybridEngineMode.ROLLOUT
        else:
            # No colocated replicas exist on the training GPUs (the default;
            # they are only created when hybrid_rollout.enable_switch=True):
            # rollout is served exclusively by the standalone pool, so never enter
            # ROLLOUT mode; the mode-switch hooks become no-ops.
            self.current_mode = HybridEngineMode.TRAINER
            logger.info(
                "[V1SepAsync] no hybrid replicas on the training GPUs "
                "(trainer.v1.separate_async.hybrid_rollout.enable_switch=False): "
                f"rollout served by {num_standalone_replicas} standalone replicas only"
            )

    def _compute_old_log_prob(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Version-aware old_log_probs computation for Decoupled PPO.

        In bypass mode, delegates to the base class (copies rollout_log_probs directly).
        In Decoupled mode, uses save_model_to_cpu / restore_model_from_cpu to ensure
        all mini-batches within a parameter_sync_step cycle use the same stable π_old.

        - local_trigger_step == 0: Current weights are π_old → save to CPU, compute directly.
        - local_trigger_step >= 1: Save current weights → restore π_old → compute → restore current.
        """
        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
        if bypass_recomputing_logprobs:
            return super()._compute_old_log_prob(batch, metrics)

        if self.local_trigger_step == 0:
            # With parameter_sync_step == 1, local_trigger_step never reaches >= 1, so the
            # π_old snapshot is never restored; skip the redundant full-model D2H copy.
            if self.parameter_sync_step > 1:
                self.actor_rollout_wg.save_model_to_cpu(0)
            return super()._compute_old_log_prob(batch, metrics)
        else:
            self.actor_rollout_wg.save_model_to_cpu(self.local_trigger_step)
            self.actor_rollout_wg.restore_model_from_cpu(0)
            result = super()._compute_old_log_prob(batch, metrics)
            self.actor_rollout_wg.restore_model_from_cpu(self.local_trigger_step)
            self.actor_rollout_wg.clear_cpu_model(self.local_trigger_step)
            return result

    def get_llm_client(self):
        # The manager actor routes to the standalone pool and, while it is lent to generation, to the hybrid pool.
        return LLMServerManager.build_client(self.llm_server_manager, self.config, client_cls=FullyAsyncLLMServerClient)

    def on_init_end(self):
        # update weights after loading checkpoint
        self.standalone_checkpoint_manager.update_weights(self.global_steps)
        if self._enable_hybrid_replicas:
            self.checkpoint_manager.update_weights(self.global_steps)

    def on_train_end(self):
        self.standalone_checkpoint_manager.wait_for_weight_update()

    def on_validate_begin(self):
        if getattr(self, "_elasticity_enabled", False):
            self._elasticity_validation_active = True
        if self.current_mode == HybridEngineMode.TRAINER:
            logger.info("Switching hybrid engine to rollout mode for validation")
            self.switch_to_rollout()
        self.standalone_checkpoint_manager.wait_for_weight_update()

    def _get_sampleable_count(self, global_steps: int) -> int:
        return ray.get(self.streaming_dataloader.count_sampleable.remote(global_steps))

    def _wait_for_sampleable(self, global_steps: int, target_count: int) -> dict:
        return ray.get(self.streaming_dataloader.wait_sampleable.remote(global_steps, target_count))

    def on_step_begin(self):
        self._step_sample_wait_seconds = 0.0
        self._step_wait_samples = 0
        self._step_threshold = 0
        if self.hybrid_rollout_config.enable_switch:
            self.timing_raw["switch_wait"] = 0.0
        if self.current_mode != HybridEngineMode.ROLLOUT:
            return
        if not self.hybrid_rollout_config.enable_switch:
            self._timed_switch_to_trainer()
            return

        self._step_threshold = self._switch_threshold()
        sampleable_count = self._get_sampleable_count(self.global_steps)
        if sampleable_count >= self._step_threshold:
            self._timed_switch_to_trainer()

    def _timed_switch_to_trainer(self) -> None:
        """Switch Hybrid back to training and record the full remove/abort/sleep cost."""
        switch_start = time.perf_counter()
        with marked_timer("switch_to_trainer", self.timing_raw, color="cyan"):
            self.switch_to_trainer()
        if self.hybrid_rollout_config.enable_switch:
            self._to_trainer_costs.append(time.perf_counter() - switch_start)

    def on_sample_begin(self):
        if self.hybrid_rollout_config.enable_switch:
            sampleable = self._get_sampleable_count(self.global_steps)
            mini_batch_size = self.config.data.train_batch_size // self.parameter_sync_step
            self._step_wait_samples += max(0, mini_batch_size - sampleable)
        self._sample_start = time.perf_counter()

    def on_sample_end(self):
        self._step_sample_wait_seconds += time.perf_counter() - self._sample_start

    def prepare_step(self) -> dict:
        metrics = super().prepare_step()
        metrics.update(self._wait_for_sampleable_and_switch())
        return metrics

    def _wait_for_sampleable_and_switch(self) -> dict:
        if self.current_mode != HybridEngineMode.ROLLOUT:
            return {}

        skip_instance = SkipManager.skip_instances.get("rollout_tq")
        if (
            skip_instance is not None
            and skip_instance.is_enabled()
            and self.global_steps in skip_instance.steps
            and skip_instance.has_v1_cache(self.global_steps)
        ):
            self._timed_switch_to_trainer()
            return {}

        logger.info(f"Lending hybrid engine to generation until {self._step_threshold} groups are sampleable")
        with marked_timer("switch_wait", self.timing_raw, color="yellow"):
            eviction_metrics = self._wait_for_sampleable(self.global_steps, self._step_threshold)
        self._timed_switch_to_trainer()
        return eviction_metrics

    def _switch_threshold(self) -> int:
        """Sampleable prompts before switching to trainer, floored at one mini-batch."""
        train_batch_size = self.config.data.train_batch_size
        mini_batch_size = train_batch_size // self.parameter_sync_step
        target = round(self._switch_threshold_ratio * train_batch_size)
        return min(max(target, mini_batch_size), train_batch_size)

    def _step_had_idle(self) -> bool:
        """Whether waiting for sampleable prompts."""
        return self._step_sample_wait_seconds > self.replay_poll_interval

    def _adapt_switch_threshold(self, had_idle: bool) -> None:
        config = self.hybrid_rollout_config
        if had_idle:
            self._calm_steps = 0
            self._idle_steps = min(self._idle_steps + 1, config.switch_threshold_release_steps)
            if self._idle_steps < config.switch_threshold_release_steps:
                return
            self._switch_threshold_ratio = min(1.0, self._switch_threshold_ratio + config.switch_threshold_step_up)
            return

        self._idle_steps = 0
        self._calm_steps = min(self._calm_steps + 1, config.switch_threshold_release_steps)
        if self._calm_steps < config.switch_threshold_release_steps:
            return
        min_ratio = 1.0 / self.parameter_sync_step
        self._switch_threshold_ratio = max(min_ratio, self._switch_threshold_ratio - config.switch_threshold_step_down)

    def _effective_switch_cost(self) -> float | None:
        if not self._to_rollout_costs or not self._to_trainer_costs:
            return None
        return sum(self._to_rollout_costs) / len(self._to_rollout_costs) + sum(self._to_trainer_costs) / len(
            self._to_trainer_costs
        )

    def on_step_end(self):
        # The current step stays selected until weight synchronization finishes.
        if self.curr_step_profile:
            self._stop_rollout_profiling()

        config = self.hybrid_rollout_config
        should_switch = False
        prepare_seconds = 0.0
        decision_metrics: dict[str, float] = {}
        if config.enable_switch:
            ratio_used = self._switch_threshold_ratio
            had_idle = self._step_had_idle()
            if self._step_wait_samples > 0 and self._step_sample_wait_seconds > 0:
                self._wait_seconds += self._step_sample_wait_seconds
                self._wait_samples += self._step_wait_samples
            if config.adaptive_switch_threshold:
                self._adapt_switch_threshold(had_idle)

            decision_threshold = self._switch_threshold()
            has_next_step = self.global_steps < self.total_training_steps
            sampleable_count = self._get_sampleable_count(self.global_steps + 1) if has_next_step else 0
            remaining = max(0, decision_threshold - sampleable_count) if has_next_step else 0
            per_sample_time = self._wait_seconds / self._wait_samples if self._wait_samples > 0 else None
            effective_switch_cost = self._effective_switch_cost()
            benefit = (
                remaining * per_sample_time * (1.0 - 1.0 / self._scaling_factor)
                if per_sample_time is not None
                else None
            )
            should_switch = (
                has_next_step
                and remaining > 0
                and (benefit is None or effective_switch_cost is None or benefit > effective_switch_cost)
            )
            decision_metrics = {
                "separate_async/switch/threshold_ratio": ratio_used,
                "separate_async/switch/wait_samples": float(self._step_wait_samples),
                "separate_async/switch/idle": float(had_idle),
                "separate_async/decision/sampleable_count": float(sampleable_count),
                "separate_async/decision/remaining": float(remaining),
                "separate_async/decision/should_switch_to_rollout": float(should_switch),
            }
            if per_sample_time is not None:
                decision_metrics["separate_async/decision/per_sample_time_seconds"] = per_sample_time
            if effective_switch_cost is not None:
                decision_metrics["separate_async/decision/effective_switch_cost_seconds"] = effective_switch_cost

        if should_switch:
            prepare_start = time.perf_counter()
            # Accumulate preparation and wake-up under one user-facing transition metric.
            with marked_timer("switch_to_rollout", self.timing_raw, color="cyan"):
                ray.get(
                    self.llm_server_manager.enable_pool.remote(LLMServerManager.HYBRID_POOL, clear_sticky_cache=True)
                )
            prepare_seconds = time.perf_counter() - prepare_start

        with marked_timer("update_weights", self.timing_raw, color="red"):
            self._pending_sync_metrics = dict(
                self.standalone_checkpoint_manager.update_weights(self.global_steps) or {}
            )

        if config.enable_switch:
            self._pending_sync_metrics.update(decision_metrics)

            if should_switch:
                switch_start = time.perf_counter()
                with marked_timer("switch_to_rollout", self.timing_raw, color="cyan"):
                    logger.info("Switching hybrid engine to rollout mode for the next step")
                    self.switch_to_rollout(already_registered=True)
                self._to_rollout_costs.append(prepare_seconds + time.perf_counter() - switch_start)

        if getattr(self, "_elasticity_enabled", False):
            try:
                if hasattr(self, "_step_sample_wait_seconds"):
                    self._last_step_sample_wait_seconds = self._step_sample_wait_seconds
                elif "gen" in self.timing_raw:
                    self._last_step_sample_wait_seconds = self.timing_raw["gen"]
                else:
                    self._last_step_sample_wait_seconds = None
                self._run_elasticity_step_boundary()
            except Exception as exc:
                logger.warning(
                    "[Elasticity:%s] Skipping step-end elasticity hook due to error: %s",
                    getattr(getattr(self, "elasticity_config", None), "mode", "unknown"),
                    exc,
                )
                hist = getattr(self, "_elasticity_history", None)
                if hist is not None and hasattr(hist, "reset_pressure"):
                    self._elasticity_history = hist.reset_pressure()

    def _get_elasticity_observer(self):
        dl_handle = getattr(self, "streaming_dataloader", None)
        mgr_handle = getattr(self, "llm_server_manager", None)
        handles = (dl_handle, mgr_handle)
        prev_handles = getattr(self, "_elasticity_observer_handles", None)
        observer = getattr(self, "_elasticity_observer", None)
        if (
            observer is None
            or prev_handles is None
            or prev_handles[0] is not dl_handle
            or prev_handles[1] is not mgr_handle
        ):
            from verl.trainer.ppo.v1.elasticity import (
                ElasticityObserver,
                LLMServerManagerObserverAdapter,
                SeparateAsyncTrainerObserverAdapter,
                StreamingDataloaderObserverAdapter,
            )

            clock = getattr(self, "_elasticity_clock", time.time)
            disagg_cfg = (
                self.config.get("actor_rollout_ref", {}).get("rollout", {}).get("disaggregation", {})
                if hasattr(self, "config")
                else {}
            )
            disagg_enabled = bool(disagg_cfg.get("enabled", False)) if disagg_cfg else False
            observer = ElasticityObserver(
                dataloader_adapter=StreamingDataloaderObserverAdapter(
                    dl_handle,
                    consumption_version_getter=lambda: int(getattr(self, "global_steps", 0)) + 1,
                    ray_get=ray.get,
                ),
                rollout_adapter=LLMServerManagerObserverAdapter(
                    mgr_handle,
                    pool_name=LLMServerManager.STANDALONE_POOL,
                    disaggregation_enabled=disagg_enabled,
                    ray_get=ray.get,
                ),
                trainer_adapter=SeparateAsyncTrainerObserverAdapter(self, self.elasticity_config, clock=clock),
                clock=clock,
            )
            self._elasticity_observer = observer
            self._elasticity_observer_handles = handles
        return observer

    def _run_elasticity_step_boundary(self) -> None:
        """Observe, decide, and emit structured elasticity logs without mutating allocations."""
        from verl.trainer.ppo.v1.elasticity import decide, decision_to_metrics, estimate_current_rates

        if self.elasticity_config.mode in ("manual", "auto") and not self._elasticity_warned_no_controller:
            logger.warning(
                "elasticity.mode=%r has no resize controller attached in PR 1a; running read-only shadow logging only.",
                self.elasticity_config.mode,
            )
            self._elasticity_warned_no_controller = True

        try:
            observer = self._get_elasticity_observer()
            snapshot = observer.observe()
            eval_now = float(getattr(self, "_elasticity_clock", time.time)())
            decision = decide(snapshot, self._elasticity_history, self.elasticity_config, now=eval_now)
            if not decision.telemetry_valid:
                self._elasticity_history = self._elasticity_history.reset_pressure()
            else:
                _, supply_time, _, is_measured = estimate_current_rates(snapshot, self._elasticity_history)
                self._elasticity_history = self._elasticity_history.record_snapshot(
                    snapshot,
                    bottleneck=decision.bottleneck,
                    measured_supply_time_per_update=supply_time if is_measured else None,
                    decision_step=snapshot.trainer.global_step,
                )
        except Exception as exc:
            logger.warning(
                "[Elasticity:%s] Skipping step observation due to telemetry error: %s", self.elasticity_config.mode, exc
            )
            self._elasticity_history = self._elasticity_history.reset_pressure()
            return

        try:
            self._elasticity_shadow_logger.emit(snapshot, decision, mode=self.elasticity_config.mode)
        except Exception as exc:
            logger.warning(
                "[Elasticity:%s] Failed to emit shadow decision record: %s", self.elasticity_config.mode, exc
            )

        try:
            self._pending_sync_metrics.update(decision_to_metrics(decision, mode=self.elasticity_config.mode))
        except Exception as exc:
            logger.warning(
                "[Elasticity:%s] Failed to update shadow decision metrics: %s", self.elasticity_config.mode, exc
            )

    def _get_n_gpus_for_throughput(self) -> int:
        """Include standalone rollout GPUs in the throughput denominator."""
        trainer_gpus = self.resource_pool_manager.get_n_gpus()
        rollout_gpus = (
            self.config.actor_rollout_ref.rollout.n_gpus_per_node * self.config.actor_rollout_ref.rollout.nnodes
        )
        return trainer_gpus + rollout_gpus

    def switch_to_rollout(self, *, already_registered: bool = False):
        """Install committed weights and make Hybrid replicas available for generation."""
        if not self._enable_hybrid_replicas:
            return
        self.checkpoint_manager.update_weights(self.global_steps)
        self.checkpoint_manager.resume_generation_replicas()
        if not already_registered:
            ray.get(self.llm_server_manager.enable_pool.remote(LLMServerManager.HYBRID_POOL))
        self.current_mode = HybridEngineMode.ROLLOUT

    def switch_to_trainer(self):
        """Stop routing to Hybrid, abort partial requests, and return its GPU memory to training."""
        if not self._enable_hybrid_replicas:
            return
        ray.get(self.llm_server_manager.disable_pool.remote(LLMServerManager.HYBRID_POOL))
        self.current_mode = HybridEngineMode.TRAINER
