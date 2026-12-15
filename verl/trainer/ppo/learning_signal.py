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

import math
from typing import Any, Mapping, Optional

GRAD_NORM_KEY = "actor/grad_norm"


class NoLearningSignalError(RuntimeError):
    """`actor/grad_norm` stayed at about zero for too many consecutive steps."""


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
    def from_config(cls, trainer_config: Mapping[str, Any]) -> Optional[NoLearningSignalMonitor]:
        """Build the monitor from `trainer.no_learning_signal_check`, or None when it is disabled."""
        check = trainer_config.get("no_learning_signal_check", None)
        if not check or not check.get("enable", False):
            return None
        return cls(
            warmup_steps=int(check.get("warmup_steps", 20)),
            grad_eps=float(check.get("grad_eps", 1e-9)),
            max_consecutive_dead_steps=int(check.get("max_consecutive_dead_steps", 50)),
        )

    def observe(self, step: int, metrics: Mapping[str, Any]) -> None:
        """Record one training step; raise `NoLearningSignalError` once the streak reaches the limit."""
        if step <= self.warmup_steps or GRAD_NORM_KEY not in metrics:
            return
        grad_norm = float(metrics[GRAD_NORM_KEY])
        if not math.isfinite(grad_norm):
            return
        if grad_norm > self.grad_eps:
            self._first_dead_step, self._dead_steps = None, 0
            return

        if self._first_dead_step is None:
            self._first_dead_step = step
        self._dead_steps += 1
        if self._dead_steps >= self.max_consecutive_dead_steps:
            raise NoLearningSignalError(
                f"No learning signal: {GRAD_NORM_KEY} was <= {self.grad_eps} for {self._dead_steps} consecutive "
                f"steps ({self._first_dead_step}-{step}), after {self.warmup_steps} warmup steps. "
                "Check that the reward is not constant and that responses within each prompt group get "
                "different rewards. Set trainer.no_learning_signal_check.enable=False to disable this check."
            )
