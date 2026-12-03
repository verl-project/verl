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

from verl.trainer.ppo.v1.trainer_base import PPOTrainer, register_trainer
from verl.utils.profiler import marked_timer

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


@register_trainer("sync")
class PPOTrainerSync(PPOTrainer):
    """Synchronous PPO trainer
    1. Trainer and rollout are colocated
    2. Partial rollout is disabled
    """

    def on_init_end(self):
        # update weights after loading checkpoint
        self.checkpoint_manager.update_weights(self.global_steps)

    def on_step_end(self):
        with marked_timer("update_weights", self.timing_raw, color="red"):
            self._pending_sync_metrics = dict(self.checkpoint_manager.update_weights(self.global_steps) or {})

    def on_train_end(self):
        # Published-weight backends commit on a background loop. Drain the last
        # update before rollout workers are torn down.
        self.checkpoint_manager.wait_for_weight_update()

    def prepare_step(self) -> dict:
        # prepare_step submits the next prompts before on_sample_begin runs.
        # Drain the published generation first so those prompts see the new weights.
        with marked_timer("wait_weight_update", self.timing_raw, color="red"):
            self.checkpoint_manager.wait_for_weight_update()
        return super().prepare_step()

    def on_validate_begin(self):
        with marked_timer("wait_weight_update", self.timing_raw, color="red"):
            self.checkpoint_manager.wait_for_weight_update()

    def on_sample_end(self):
        # Sleep all replicas before actor training. The backend chooses whether
        # weights are discarded or offloaded.
        self.checkpoint_manager.sleep_replicas()
        if self.curr_step_profile:
            self._stop_rollout_profiling()
