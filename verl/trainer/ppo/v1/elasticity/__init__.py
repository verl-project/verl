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

"""Opt-in V1 separate_async elasticity observation, policy, and shadow logging (RFC #9268 PR 1a)."""

from verl.trainer.config.config import ELASTICITY_MODES, ElasticityConfig
from verl.trainer.ppo.v1.elasticity.observer import (
    DataloaderObserverProtocol,
    ElasticityObserver,
    LLMServerManagerObserverAdapter,
    MultiTurnObserverProtocol,
    RolloutPoolObserverProtocol,
    SeparateAsyncTrainerObserverAdapter,
    StreamingDataloaderObserverAdapter,
    TrainerObserverProtocol,
)
from verl.trainer.ppo.v1.elasticity.policy import (
    check_target_batch_constraints,
    compute_tool_wait_discount,
    decide,
    detect_bottleneck,
    enumerate_candidate_allocations,
    estimate_current_rates,
    validate_elasticity_config,
    validate_plan_freshness,
)
from verl.trainer.ppo.v1.elasticity.shadow import (
    ShadowDecisionLogger,
    decision_to_metrics,
    format_decision_log_record,
)
from verl.trainer.ppo.v1.elasticity.types import (
    AllocationObservation,
    AllocationPlan,
    AllocationTopology,
    CandidateEvaluation,
    DataloaderMetrics,
    DeviceAssignment,
    ElasticityDecision,
    ElasticityHistory,
    ElasticitySnapshot,
    HandoffCostStats,
    LastSupplyCursor,
    MultiTurnMetrics,
    PlanValidationResult,
    RolloutPoolMetrics,
    ScenarioEstimate,
    TrainerMetrics,
)

__all__ = [
    "AllocationObservation",
    "AllocationPlan",
    "AllocationTopology",
    "CandidateEvaluation",
    "DataloaderMetrics",
    "DataloaderObserverProtocol",
    "DeviceAssignment",
    "ELASTICITY_MODES",
    "ElasticityConfig",
    "ElasticityDecision",
    "ElasticityHistory",
    "ElasticityObserver",
    "ElasticitySnapshot",
    "HandoffCostStats",
    "LLMServerManagerObserverAdapter",
    "LastSupplyCursor",
    "MultiTurnMetrics",
    "MultiTurnObserverProtocol",
    "PlanValidationResult",
    "RolloutPoolMetrics",
    "RolloutPoolObserverProtocol",
    "ScenarioEstimate",
    "SeparateAsyncTrainerObserverAdapter",
    "ShadowDecisionLogger",
    "StreamingDataloaderObserverAdapter",
    "TrainerMetrics",
    "TrainerObserverProtocol",
    "check_target_batch_constraints",
    "compute_tool_wait_discount",
    "decide",
    "decision_to_metrics",
    "detect_bottleneck",
    "enumerate_candidate_allocations",
    "estimate_current_rates",
    "format_decision_log_record",
    "validate_elasticity_config",
    "validate_plan_freshness",
]
