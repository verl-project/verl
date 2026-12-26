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

__all__ = ["CheckpointConfig", "ProfileConfig", "HybridRolloutSwitchConfig", "ElasticityConfig", "BaseModelConfig"]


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
    horizon_updates: int = 8
    max_observation_age_seconds: float = 30.0
    min_observations_for_steady_state: int = 3
    safety_margin_seconds: float = 10.0
    safety_margin_ratio: float = 0.05
    low_gain_scale_factor: float = 0.25
    low_gain_overhead_factor: float = 1.15
    low_gain_donor_penalty: float = 1.4
    early_clear_fraction: float = 0.25
    trial_budget_seconds: float = 240.0
    trial_budget_ratio: float = 0.85
    sustained_pressure_steps: int = 2
    tool_wait_discount_weight: float = 1.0
    min_rollout_headroom_ratio: float = 0.15
    scaling_efficiency: float = 0.96
    default_expand_pause_seconds: float = 18.8
    default_shrink_pause_seconds: float = 7.8
    default_drain_seconds: float = 10.0
    default_rollout_startup_seconds: float = 25.0
    default_overlap_credit_ratio: float = 1.0
    shadow_log_decisions: bool = True
    shadow_log_path: Optional[str] = None

    def __post_init__(self):
        def _is_int(value) -> bool:
            return isinstance(value, int) and not isinstance(value, bool)

        def _check_finite(name: str, value: float) -> float:
            if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite number, got {value!r}")
            return float(value)

        if self.mode not in ELASTICITY_MODES:
            raise ValueError(f"elasticity.mode must be one of {ELASTICITY_MODES}, got {self.mode!r}")

        if not _is_int(self.min_train_replicas) or self.min_train_replicas < 1:
            raise ValueError(f"min_train_replicas must be an integer >= 1, got {self.min_train_replicas!r}")
        if self.max_train_replicas is not None:
            if not _is_int(self.max_train_replicas) or self.max_train_replicas < self.min_train_replicas:
                raise ValueError(
                    f"max_train_replicas ({self.max_train_replicas!r}) must be >= min_train_replicas "
                    f"({self.min_train_replicas})"
                )

        if not _is_int(self.min_rollout_replicas) or self.min_rollout_replicas < 1:
            raise ValueError(f"min_rollout_replicas must be an integer >= 1, got {self.min_rollout_replicas!r}")
        if self.max_rollout_replicas is not None:
            if not _is_int(self.max_rollout_replicas) or self.max_rollout_replicas < self.min_rollout_replicas:
                raise ValueError(
                    f"max_rollout_replicas ({self.max_rollout_replicas!r}) must be >= min_rollout_replicas "
                    f"({self.min_rollout_replicas})"
                )

        if self.eligible_devices is not None:
            seen: set[int] = set()
            for dev in self.eligible_devices:
                if not _is_int(dev) or dev < 0:
                    raise ValueError(f"eligible_devices entries must be non-negative integers, got {dev!r}")
                if dev in seen:
                    raise ValueError(f"eligible_devices contains duplicate device id {dev}")
                seen.add(dev)

        for dev in self.protected_devices:
            if not _is_int(dev) or dev < 0:
                raise ValueError(f"protected_devices entries must be non-negative integers, got {dev!r}")

        for name in ("horizon_updates", "min_observations_for_steady_state", "sustained_pressure_steps"):
            value = getattr(self, name)
            if not _is_int(value) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {value!r}")

        if _check_finite("max_observation_age_seconds", self.max_observation_age_seconds) <= 0.0:
            raise ValueError("max_observation_age_seconds must be > 0")

        for name in (
            "safety_margin_seconds",
            "trial_budget_seconds",
            "default_expand_pause_seconds",
            "default_shrink_pause_seconds",
            "default_drain_seconds",
            "default_rollout_startup_seconds",
        ):
            if _check_finite(name, getattr(self, name)) < 0.0:
                raise ValueError(f"{name} must be >= 0")

        for name in ("safety_margin_ratio", "min_rollout_headroom_ratio"):
            val = _check_finite(name, getattr(self, name))
            if not 0.0 <= val < 1.0:
                raise ValueError(f"{name} must be in [0, 1), got {val}")

        for name in ("low_gain_scale_factor", "trial_budget_ratio", "tool_wait_discount_weight"):
            val = _check_finite(name, getattr(self, name))
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {val}")

        if not 0.0 <= _check_finite("default_overlap_credit_ratio", self.default_overlap_credit_ratio) <= 1.0:
            raise ValueError("default_overlap_credit_ratio must be in [0, 1]")

        for name in ("low_gain_overhead_factor", "low_gain_donor_penalty"):
            if _check_finite(name, getattr(self, name)) < 1.0:
                raise ValueError(f"{name} must be >= 1.0")

        for name in ("early_clear_fraction", "scaling_efficiency"):
            val = _check_finite(name, getattr(self, name))
            if not 0.0 < val <= 1.0:
                raise ValueError(f"{name} must be in (0, 1], got {val}")
