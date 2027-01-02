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
from dataclasses import dataclass, field
from typing import Optional

from verl.base_config import BaseConfig
from verl.workers.config import BaseModelConfig, CheckpointConfig, ModuleConfig  # noqa: F401

__all__ = [
    "CheckpointConfig",
    "ProfileConfig",
    "HybridRolloutSwitchConfig",
    "ElasticityConfig",
    "ELASTICITY_MODES",
    "BaseModelConfig",
]


@dataclass
class ProfileConfig(BaseConfig):
    """Configuration for profiling.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        profile_ranks (Optional[list[int]]): List of ranks to profile. None means all ranks.
        step_start (int): Starting step for profiling.
        step_end (int): Ending step for profiling.
        save_path (Optional[str]): Path to save profiling results.
    """

    profile_ranks: Optional[list[int]] = None
    step_start: int = -1
    step_end: int = -1
    save_path: Optional[str] = None


@dataclass
class HybridRolloutSwitchConfig(BaseConfig):
    """Configuration for lending idle trainer GPUs to rollout between training steps."""

    enable_switch: bool = False
    switch_threshold_ratio: float = 0.4
    adaptive_switch_threshold: bool = True
    switch_threshold_step_up: float = 0.05
    switch_threshold_step_down: float = 0.03
    switch_threshold_release_steps: int = 2
    switch_cost_window_size: int = 3

    def __post_init__(self):
        if not 0.0 < self.switch_threshold_ratio <= 1.0:
            raise ValueError(f"switch_threshold_ratio must be in (0, 1], got {self.switch_threshold_ratio}")
        if self.switch_cost_window_size <= 0:
            raise ValueError("switch_cost_window_size must be positive")


ELASTICITY_MODES = ("off", "shadow", "manual", "auto")


@dataclass
class ElasticityConfig(BaseConfig):
    """Configuration for opt-in V1 separate_async Auto elasticity policy and shadow logging."""

    mode: str = "off"
    min_train_replicas: int = 1
    max_train_replicas: Optional[int] = None
    min_rollout_replicas: int = 1
    max_rollout_replicas: Optional[int] = None
    eligible_devices: Optional[list[int]] = None
    protected_devices: list[int] = field(default_factory=list)
    max_observation_age_seconds: float = 30.0
    shadow_log_decisions: bool = True
    shadow_log_path: Optional[str] = None

    def __post_init__(self):
        if self.mode not in ELASTICITY_MODES:
            raise ValueError(f"elasticity.mode must be one of {ELASTICITY_MODES}")
        for role in ("train", "rollout"):
            low, high = self[f"min_{role}_replicas"], self[f"max_{role}_replicas"]
            if type(low) is not int or low < 1 or (high is not None and (type(high) is not int or high < low)):
                raise ValueError(f"Invalid {role} replica bounds: {low}, {high}")
        for key in ("eligible_devices", "protected_devices"):
            ids = self[key]
            if key == "eligible_devices" and ids is None:
                continue
            if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
                raise ValueError(f"{key} must be a list of unique non-negative integers")
        age = self.max_observation_age_seconds
        if type(age) not in (int, float) or not math.isfinite(age) or age <= 0:
            raise ValueError("max_observation_age_seconds must be finite and positive")
        if (
            type(self.shadow_log_decisions) is not bool
            or self.shadow_log_path is not None
            and not isinstance(self.shadow_log_path, str)
        ):
            raise ValueError("Expected a boolean shadow_log_decisions and optional string shadow_log_path")
