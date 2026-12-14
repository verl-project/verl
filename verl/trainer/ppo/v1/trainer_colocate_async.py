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

from verl.trainer.ppo.v1.trainer_base import PPOTrainer, register_trainer
from verl.utils.profiler import marked_timer
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient, LLMServerManager

logger = logging.getLogger(__name__)


@register_trainer("colocate_async")
class PPOTrainerColocateAsync(PPOTrainer):
    """Asynchronous PPO trainer
    1. Trainer and rollout are colocated.
    2. Partial rollout is enabled.
    """

    def get_llm_client(self):
        """Get the LLM server client for rollout generation."""
        return LLMServerManager.build_client(self.llm_server_manager, self.config, client_cls=FullyAsyncLLMServerClient)

    def on_init_end(self):
        # update weights after loading checkpoint
        self.checkpoint_manager.update_weights(self.global_steps)
        init_mc_metrics = self.checkpoint_manager.collect_mooncake_metrics(
            reset_step_counters=False,
            include_init=True,
            include_daemon_init=True,
        )
        self._init_mooncake_metrics = init_mc_metrics
        if init_mc_metrics:
            logger.info("[MooncakeTelemetry][init] %s", init_mc_metrics)
            print(f"[MooncakeTelemetry][init] {init_mc_metrics}", flush=True)

    def on_train_begin(self):
        init_mc_metrics = getattr(self, "_init_mooncake_metrics", None)
        if init_mc_metrics and getattr(self, "logger", None) is not None:
            self.logger.log(data=init_mc_metrics, step=self.global_steps)

    def on_step_end(self):
        with marked_timer("update_weights", self.timing_raw, color="red"):
            # wake up all replicas to update weights
            self.checkpoint_manager.update_weights(self.global_steps)
            # resume generation
            self.checkpoint_manager.resume_generation_replicas()
        step_mc_metrics = self.checkpoint_manager.collect_mooncake_metrics(
            reset_step_counters=True,
            include_init=True,
            include_daemon_init=True,
        )
        if step_mc_metrics:
            logger.info("[MooncakeTelemetry][step=%s] %s", self.global_steps, step_mc_metrics)
            print(f"[MooncakeTelemetry][step={self.global_steps}] {step_mc_metrics}", flush=True)
            pending = getattr(self, "_pending_sync_metrics", None) or {}
            pending.update(step_mc_metrics)
            self._pending_sync_metrics = pending

    def on_sample_end(self):
        # abort all unfinished requests and pause generation
        self.checkpoint_manager.abort_replicas()
        # sleep all replicas to discard weights and kv cache
        self.checkpoint_manager.sleep_replicas()
        if self.curr_step_profile:
            self._stop_rollout_profiling()
