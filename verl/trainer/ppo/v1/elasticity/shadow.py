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

"""Structured decision logging and metric formatting for elasticity ``shadow`` mode."""

from __future__ import annotations

import json
import logging
import math
import os
from collections import deque
from typing import Any

from verl.trainer.ppo.v1.elasticity.types import ElasticityDecision, ElasticitySnapshot

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def _sanitize_json(value: Any) -> Any:
    """Recursively replace non-finite floats with ``None`` for strict JSON encoding."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_sanitize_json(v) for v in value]
    return value


def format_decision_log_record(
    snapshot: ElasticitySnapshot,
    decision: ElasticityDecision,
    *,
    mode: str = "shadow",
) -> dict[str, Any]:
    """Serialize one elasticity decision and key snapshot fields into a strict JSON-safe dict."""
    record: dict[str, Any] = {
        "event": "elasticity_decision",
        "mode": mode,
        "observed_at": decision.observed_at,
        "allocation_generation": decision.allocation_generation,
        "weight_version": decision.weight_version,
        "global_step": snapshot.trainer.global_step,
        "optimizer_update": snapshot.trainer.optimizer_update,
        "current_train_replicas": snapshot.topology.train_replicas,
        "current_rollout_replicas": snapshot.topology.rollout_replicas,
        "action": decision.action,
        "reason": decision.reason,
        "bottleneck": decision.bottleneck,
        "is_stale": decision.is_stale,
        "observation_age_seconds": decision.observation_age_seconds,
        "tool_wait_discount_factor": decision.tool_wait_discount_factor,
        "used_optional_metrics": decision.used_optional_metrics,
        "missing_critical_metrics": list(decision.missing_critical_metrics),
        "missing_optional_metrics": list(decision.missing_optional_metrics),
        "applied": False,
    }
    if decision.plan is not None:
        plan = decision.plan
        record["plan"] = {
            "direction": plan.direction,
            "created_at_weight_version": plan.created_at_weight_version,
            "expected_weight_version": plan.expected_weight_version,
            "target_train_replicas": plan.target_train_replicas,
            "target_rollout_replicas": plan.target_rollout_replicas,
            "moved_devices": list(plan.moved_devices),
            "donor_replica_ids": list(plan.donor_replica_ids),
            "earliest_commit_update": plan.earliest_commit_update,
            "defer_cycles": plan.defer_cycles,
            "is_trial": plan.is_trial,
            "expected_savings_seconds": plan.expected_savings_seconds,
        }
    else:
        record["plan"] = None
    return _sanitize_json(record)


def decision_to_metrics(decision: ElasticityDecision, *, mode: str = "shadow") -> dict[str, float]:
    """Convert an ``ElasticityDecision`` into flat finite numeric trainer metrics."""
    del mode
    raw: dict[str, float] = {
        "separate_async/elasticity/should_resize": float(decision.action != "keep"),
        "separate_async/elasticity/is_stale": float(decision.is_stale),
        "separate_async/elasticity/missing_critical_count": float(len(decision.missing_critical_metrics)),
        "separate_async/elasticity/tool_wait_discount_factor": float(decision.tool_wait_discount_factor),
        "separate_async/elasticity/observation_age_seconds": float(decision.observation_age_seconds),
    }
    if decision.plan is not None:
        raw["separate_async/elasticity/expected_savings_seconds"] = float(decision.plan.expected_savings_seconds)
        raw["separate_async/elasticity/target_train_replicas"] = float(decision.plan.target_train_replicas)
        raw["separate_async/elasticity/target_rollout_replicas"] = float(decision.plan.target_rollout_replicas)
        raw["separate_async/elasticity/is_trial"] = float(decision.plan.is_trial)
        raw["separate_async/elasticity/defer_cycles"] = float(decision.plan.defer_cycles)
    return {k: v for k, v in raw.items() if math.isfinite(v)}


class ShadowDecisionLogger:
    """Emits strict JSON elasticity decisions to logs, bounded memory, and optional JSONL."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        log_path: str | None = None,
        max_records: int = 256,
    ) -> None:
        self._enabled = enabled
        self._log_path = log_path
        self.records: deque[dict[str, Any]] = deque(maxlen=max_records)

    def emit(
        self,
        snapshot: ElasticitySnapshot,
        decision: ElasticityDecision,
        *,
        mode: str = "shadow",
    ) -> dict[str, Any]:
        """Record and emit one strict JSON decision log entry without aborting training on I/O errors."""
        record = format_decision_log_record(snapshot, decision, mode=mode)
        self.records.append(record)
        if self._enabled:
            serialized = json.dumps(record, sort_keys=True, allow_nan=False)
            logger.info("[Elasticity:%s] %s", mode, serialized)
            if self._log_path:
                try:
                    parent = os.path.dirname(os.path.abspath(self._log_path))
                    os.makedirs(parent, exist_ok=True)
                    with open(self._log_path, "a", encoding="utf-8") as f:
                        f.write(serialized + "\n")
                except OSError as exc:
                    logger.warning("[Elasticity:%s] Failed to append shadow log %r: %s", mode, self._log_path, exc)
        return record
