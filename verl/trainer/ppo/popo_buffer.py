# Copyright 2026 Individual Contributor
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

"""Bounded, trainer-local prioritized group replay for POPO (arXiv:2606.01281)."""

from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PromptGroup:
    """An indivisible rollout group, stamped with its oldest behavior policy version."""

    prompt_uid: str
    trajectories: Any
    group_reward_std: float
    staleness_step: int
    priority_score: float


class POPOBuffer:
    """FIFO eviction, weighted sampling without replacement and a hard policy-age limit.

    The caller owns the RNG and supplies self-contained snapshots, never live queue keys.
    A zero-variance group has zero mass, even when it is the only group left.
    """

    def __init__(self, capacity: int, max_staleness: int):
        if capacity <= 0 or max_staleness < 0:
            raise ValueError("POPO requires capacity > 0 and max_staleness >= 0")
        self.capacity = capacity
        self.max_staleness = max_staleness
        self._groups: OrderedDict[str, PromptGroup] = OrderedDict()

    def __len__(self) -> int:
        return len(self._groups)

    def add_group(self, prompt_uid: str, trajectories: Any, rewards, staleness_step: int) -> None:
        """Insert or refresh a prompt using one outcome per completed session."""
        scores = np.asarray(rewards, dtype=np.float64)
        if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
            raise ValueError("POPO requires a nonempty vector of finite group rewards")
        reward_std = 0.0 if scores.min() == scores.max() else float(scores.std())
        self._groups[prompt_uid] = PromptGroup(prompt_uid, trajectories, reward_std, staleness_step, reward_std)
        self._groups.move_to_end(prompt_uid)
        if len(self) > self.capacity:
            self._groups.popitem(last=False)

    def prune(self, current_step: int) -> None:
        """Policy versions can arrive out of order in asynchronous training."""
        for uid, group in list(self._groups.items()):
            if current_step - group.staleness_step > self.max_staleness:
                del self._groups[uid]

    def sample_groups(self, num_groups: int, current_step: int, rng: np.random.Generator) -> list[PromptGroup]:
        """Return up to num_groups eligible groups, preferring larger reward spread and lower age."""
        if num_groups < 0:
            raise ValueError("num_groups must be nonnegative")
        self.prune(current_step)
        eligible = [
            group
            for group in self._groups.values()
            if group.group_reward_std > 0 and group.staleness_step <= current_step
        ]
        if not num_groups or not eligible:
            return []
        scores = np.array([group.priority_score / (1 + current_step - group.staleness_step) for group in eligible])
        indices = rng.choice(len(eligible), size=min(num_groups, len(eligible)), replace=False, p=scores / scores.sum())
        return [replace(eligible[index], priority_score=float(scores[index])) for index in indices]

    def stats(self, current_step: int) -> dict[str, float]:
        self.prune(current_step)
        ages = [max(current_step - group.staleness_step, 0) for group in self._groups.values()]
        effective = sum(
            group.group_reward_std > 0 and group.staleness_step <= current_step for group in self._groups.values()
        )
        return {
            "buffer_size": len(self),
            "mean_staleness": sum(ages) / max(len(self), 1),
            "effective_group_ratio": effective / max(len(self), 1),
        }
