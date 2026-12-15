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
"""Fail a run that produces no learning signal, instead of letting it finish as a success."""

from __future__ import annotations

import json
import math
import os
from typing import Any, Mapping, Optional

GRAD_NORM_KEY = "actor/grad_norm"
# Written next to each checkpoint, so a resumed run continues the streak.
STATE_FILE = "no_learning_signal_state.json"


class NoLearningSignalError(RuntimeError):
    """`actor/grad_norm` stayed at about zero for too many consecutive steps."""


def _check_actor_measures_grad_norm(actor_config: Mapping[str, Any]) -> None:
    """Reject actor setups whose `actor/grad_norm` is a placeholder instead of a measured norm.

    Megatron's single (non-chained) optimizer returns grad_norm=0.0 without measuring it when
    clip_grad is 0, and Megatron-FSDP returns that optimizer directly for one model chunk.
    """
    megatron = actor_config.get("megatron", None) or {}
    optim = actor_config["optim"]
    # OptimizerConfig replaces clip_grad with the deprecated grad_clip when set, and the Megatron
    # optimizer builder applies override_optimizer_config last.
    base_clip_grad = optim.get("grad_clip", None)
    if base_clip_grad is None:
        base_clip_grad = optim.get("clip_grad", None)
    override = optim.get("override_optimizer_config", None) or {}
    clip_grad = override.get("clip_grad", base_clip_grad) or 0.0
    if actor_config.get("strategy") == "megatron" and megatron.get("use_megatron_fsdp", False) and clip_grad <= 0:
        raise ValueError(
            "trainer.no_learning_signal_check needs a measured actor/grad_norm, but with "
            "actor_rollout_ref.actor.megatron.use_megatron_fsdp=True and "
            f"an effective clip_grad of {clip_grad} (actor_rollout_ref.actor.optim.clip_grad, the deprecated "
            "optim.grad_clip, or optim.override_optimizer_config.clip_grad, each taking precedence over the "
            "previous when set) Megatron reports a placeholder norm of 0. "
            "Set clip_grad > 0, or set trainer.no_learning_signal_check.enable=False."
        )


class NoLearningSignalMonitor:
    """Count consecutive post-warmup steps whose `actor/grad_norm` is at or below `grad_eps`.

    With GRPO, a group whose responses all get the same reward has zero advantage; when that
    holds for every group, the policy gradient is zero and the run trains nothing while still
    reporting success. Steps without an actor update (no `actor/grad_norm`, e.g. during critic
    warmup) and non-finite norms neither count nor reset the streak.
    """

    def __init__(self, warmup_steps: int, grad_eps: float, max_consecutive_dead_steps: int) -> None:
        if max_consecutive_dead_steps < 1:
            raise ValueError(f"max_consecutive_dead_steps must be >= 1, got {max_consecutive_dead_steps}")
        self.warmup_steps = warmup_steps
        self.grad_eps = grad_eps
        self.max_consecutive_dead_steps = max_consecutive_dead_steps
        self._first_dead_step: Optional[int] = None
        self._dead_steps = 0

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Optional[NoLearningSignalMonitor]:
        """Build the monitor from `trainer.no_learning_signal_check`, or None when it is disabled."""
        check = config["trainer"].get("no_learning_signal_check", None)
        if not check or not check.get("enable", False):
            return None
        _check_actor_measures_grad_norm(config["actor_rollout_ref"]["actor"])
        return cls(
            warmup_steps=int(check.get("warmup_steps", 20)),
            grad_eps=float(check.get("grad_eps", 1e-9)),
            max_consecutive_dead_steps=int(check.get("max_consecutive_dead_steps", 50)),
        )

    def observe(self, step: int, metrics: Mapping[str, Any]) -> Optional[NoLearningSignalError]:
        """Record one training step; return the error to raise once the streak reaches the limit.

        The caller raises it after the step is logged and checkpointed, so the failing step's
        metrics are kept and a resumed run starts with the full streak.
        """
        if step <= self.warmup_steps or GRAD_NORM_KEY not in metrics:
            return None
        grad_norm = float(metrics[GRAD_NORM_KEY])
        if not math.isfinite(grad_norm):
            return None
        if grad_norm > self.grad_eps:
            self._first_dead_step, self._dead_steps = None, 0
            return None

        if self._first_dead_step is None:
            self._first_dead_step = step
        self._dead_steps += 1
        return self.limit_error(step)

    def limit_error(self, step: int) -> Optional[NoLearningSignalError]:
        """Return the error once the streak ending at `step` has reached the limit, else None."""
        if self._dead_steps < self.max_consecutive_dead_steps:
            return None
        return NoLearningSignalError(
            f"No learning signal: {GRAD_NORM_KEY} was <= {self.grad_eps} for {self._dead_steps} consecutive "
            f"steps ({self._first_dead_step}-{step}), after {self.warmup_steps} warmup steps. "
            "Check that the reward is not constant and that responses within each prompt group get "
            "different rewards. Set trainer.no_learning_signal_check.enable=False to disable this check."
        )

    def save_state(self, checkpoint_dir: str) -> None:
        """Write the current streak into a checkpoint folder."""
        with open(os.path.join(checkpoint_dir, STATE_FILE), "w") as f:
            json.dump({"first_dead_step": self._first_dead_step, "dead_steps": self._dead_steps}, f)

    def load_state(self, checkpoint_dir: str) -> None:
        """Continue the streak saved in a checkpoint folder; a folder without one starts a new streak."""
        path = os.path.join(checkpoint_dir, STATE_FILE)
        if not os.path.exists(path):
            return
        with open(path) as f:
            state = json.load(f)
        self._first_dead_step, self._dead_steps = state["first_dead_step"], state["dead_steps"]
