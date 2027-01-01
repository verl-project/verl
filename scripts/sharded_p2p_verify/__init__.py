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
"""Offline transfer-plan synthesis, certification & universal protocol proof package for ``sharded_p2p``.

Lightweight stdlib imports (``artifact`` + ``verdict``) load eagerly; heavy subsystems
(``checks``, ``synthesis``, ``protocol``) resolve lazily on attribute access so inspecting
artifacts or running verdict predicates requires neither ``torch`` nor ``z3-solver``.
"""

from __future__ import annotations

from typing import Any

from .artifact import SCHEMA_VERSION, TransferPlanArtifact, load_artifact, save_artifact
from .verdict import (
    REPORT_VERSION,
    compute_selftest_verdict,
    is_dag_passed,
    is_plan_check_passed,
    is_protocol_proof_passed,
    verify_artifact,
    verify_saved_artifact_roundtrip,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CheckResult": (".checks", "CheckResult"),
    "PlanCheckReport": (".checks", "PlanCheckReport"),
    "certify_schedule_dag": (".checks", "certify_schedule_dag"),
    "check_transfer_plan": (".checks", "check_transfer_plan"),
    "ModelSpec": (".synthesis", "ModelSpec"),
    "PlanGenConfig": (".synthesis", "PlanGenConfig"),
    "config_from_dict": (".synthesis", "config_from_dict"),
    "estimate_plan_footprint": (".synthesis", "estimate_plan_footprint"),
    "expand_matrix_configs": (".synthesis", "expand_matrix_configs"),
    "generate_plan": (".synthesis", "generate_plan"),
    "load_model_spec_from_hf_config": (".synthesis", "load_model_spec_from_hf_config"),
    "prove_protocol": (".protocol", "prove_protocol"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    mod = importlib.import_module(target[0], __name__)
    return getattr(mod, target[1])


__all__ = [
    "CheckResult",
    "ModelSpec",
    "PlanCheckReport",
    "PlanGenConfig",
    "REPORT_VERSION",
    "SCHEMA_VERSION",
    "TransferPlanArtifact",
    "certify_schedule_dag",
    "check_transfer_plan",
    "compute_selftest_verdict",
    "config_from_dict",
    "estimate_plan_footprint",
    "expand_matrix_configs",
    "generate_plan",
    "is_dag_passed",
    "is_plan_check_passed",
    "is_protocol_proof_passed",
    "load_artifact",
    "load_model_spec_from_hf_config",
    "prove_protocol",
    "save_artifact",
    "verify_artifact",
    "verify_saved_artifact_roundtrip",
]
