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
"""Offline synthetic transfer-plan compiler (model specs, backend topologies, virtual storage, runner)."""

from .config import (
    PRESETS,
    LogicalTensorSpec,
    ModelSpec,
    PlanGenConfig,
    RolloutTopology,
    TrainerTopology,
    config_from_dict,
    load_model_spec_from_hf_config,
    parse_block_shape,
)
from .runner import estimate_plan_footprint, expand_matrix_configs, generate_plan

__all__ = [
    "LogicalTensorSpec",
    "ModelSpec",
    "PRESETS",
    "PlanGenConfig",
    "RolloutTopology",
    "TrainerTopology",
    "config_from_dict",
    "estimate_plan_footprint",
    "expand_matrix_configs",
    "generate_plan",
    "load_model_spec_from_hf_config",
    "parse_block_shape",
]
