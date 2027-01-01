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
"""Authoritative fail-closed leaf verdict predicates and concrete-plan certification gate.

Design contracts:
  1. Pure leaf predicates have ZERO torch/verl/Z3 imports and NEVER raise on malformed input
     (non-dict leaves, missing keys, booleans masquerading as ints, duplicate/unknown IDs all
     return ``False``).
  2. Expected obligation ID sets are fixed constants — never derived from actual output lists.
  3. ``verify_artifact()`` and ``verify_saved_artifact_roundtrip()`` are the SINGLE concrete
     plan certification gates shared by ``cli check``, ``cli gen --check``, and ``cli selftest``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from .artifact import (
    EXPECTED_PLAN_CHECK_IDS,
    EXPECTED_PLAN_CHECK_SET,
    TransferPlanArtifact,
    load_raw_artifact_dict,
)

REPORT_VERSION = "2.0.0"

EXPECTED_SYNTHETIC_SCENARIOS: frozenset[str] = frozenset({
    "S1_dense_2T_4R_canonical_split_bucket",
    "S2_moe_4T_4R_strided_EP_empty_ETP_head",
    "S3_fp8_quant_2T_2R_1byte_canonical",
    "S4_gpt_oss_preserve_fused_2T_2R",
    "S5_asymmetric_4T_2R_whole_deterministic",
})
EXPECTED_INSTALL_VALIDATED_SCENARIOS: frozenset[str] = (
    EXPECTED_SYNTHETIC_SCENARIOS - {"S5_asymmetric_4T_2R_whole_deterministic"}
)

EXPECTED_PROTOCOL_PROVED_IDS: frozenset[str] = frozenset({
    "PARAM-INIT",
    "PARAM-STEP-01-T_pack_ready",
    "PARAM-STEP-02-R_batch_claim_slot",
    "PARAM-STEP-03-R_rdma_start_peer",
    "PARAM-STEP-04-R_rdma_done_peer",
    "PARAM-STEP-05-R_batch_dma_seal",
    "PARAM-STEP-06-R_send_consumed",
    "PARAM-STEP-07-T_recv_consumed",
    "PARAM-STEP-08-T_release_slot",
    "PARAM-STEP-09-R_install_start",
    "PARAM-STEP-10-R_install_done",
    "PARAM-STEP-11-Session_advance",
    "PARAM-STEP-12-Stale_message_drop",
    "PARAM-SAFETY",
    "PARAM-NEG-SKIP-REQUIRED-READ",
    "PARAM-NEG-OVERWRITE-UNINSTALLED",
    "PARAM-NEG-DUPLICATE-BATCH-CLAIM",
    "PARAM-NEG-INSTALL-UNWRITTEN-SLOT",
})
EXPECTED_PROTOCOL_VALIDATED_IDS: frozenset[str] = frozenset({
    "PARAM-TRACE-CONCURRENT-PEERS",
    "PARAM-TRACE-MULTIBATCH-SAME-PEER",
    "PARAM-NEG-PREMATURE-REUSE",
})
EXPECTED_PROTOCOL_ALL_IDS: frozenset[str] = EXPECTED_PROTOCOL_PROVED_IDS | EXPECTED_PROTOCOL_VALIDATED_IDS


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_status_in(val: Any, allowed: frozenset[str]) -> bool:
    return isinstance(val, str) and val in allowed


_PASSING_OBLIGATION_STATUSES: frozenset[str] = frozenset({"PROVED", "VALIDATED"})
_ALLOWED_INSTALL_STATUSES: frozenset[str] = frozenset({"VALIDATED", "NOT_APPLICABLE"})


def _index_obligations(obs: Any, expected_ids: frozenset[str]) -> Optional[dict[str, dict[str, Any]]]:
    if not isinstance(obs, list) or len(obs) != len(expected_ids):
        return None
    by_id: dict[str, dict[str, Any]] = {}
    for item in obs:
        if not isinstance(item, dict):
            return None
        oid = item.get("obligation_id")
        if not isinstance(oid, str) or oid in by_id:
            return None
        by_id[oid] = item
    if set(by_id.keys()) != expected_ids:
        return None
    return by_id


def is_plan_check_passed(
    rep: Any,
    *,
    require_install_validated: bool = False,
    expected_scenario: Optional[str] = None,
) -> bool:
    """Strictly verify all 8 PlanChecker obligations from leaf evidence (total, never raises)."""
    if not isinstance(rep, dict):
        return False
    if expected_scenario is not None and rep.get("scenario") != expected_scenario:
        return False
    by_id = _index_obligations(rep.get("obligations"), EXPECTED_PLAN_CHECK_SET)
    if by_id is None:
        return False
    for oid in EXPECTED_PLAN_CHECK_SET - {"PLAN-INSTALL"}:
        if not _is_status_in(by_id[oid].get("status"), _PASSING_OBLIGATION_STATUSES):
            return False
    if by_id["PLAN-PROVENANCE"].get("status") != "PROVED":
        return False
    inst_st = by_id["PLAN-INSTALL"].get("status")
    if require_install_validated:
        if inst_st != "VALIDATED":
            return False
    elif not _is_status_in(inst_st, _ALLOWED_INSTALL_STATUSES):
        return False
    return True


def is_dag_passed(dag: Any, *, expected_scenario: Optional[str] = None) -> bool:
    """Strictly verify DAG-PROGRESS leaf evidence (obligation ID, acyclicity, scenario, graph bounds)."""
    if not isinstance(dag, dict):
        return False
    if dag.get("obligation_id") != "DAG-PROGRESS":
        return False
    if expected_scenario is not None and dag.get("scenario") != expected_scenario:
        return False
    nodes = dag.get("nodes")
    edges = dag.get("edges")
    crit = dag.get("critical_path")
    return (
        dag.get("status") == "VALIDATED"
        and dag.get("acyclic") is True
        and _is_strict_int(nodes)
        and nodes > 0
        and _is_strict_int(edges)
        and edges >= 0
        and _is_strict_int(crit)
        and 1 <= crit <= nodes
    )


def is_protocol_proof_passed(proof: Any) -> bool:
    """Strictly verify all 21 universal Z3 protocol obligations (18 PROVED/unsat + 3 VALIDATED/sat)."""
    if not isinstance(proof, dict):
        return False
    by_id = _index_obligations(proof.get("obligations"), EXPECTED_PROTOCOL_ALL_IDS)
    if by_id is None:
        return False
    proved_ok = all(
        by_id[i].get("status") == "PROVED" and by_id[i].get("z3_result") == "unsat"
        for i in EXPECTED_PROTOCOL_PROVED_IDS
    )
    validated_ok = all(
        by_id[i].get("status") == "VALIDATED" and by_id[i].get("z3_result") == "sat"
        for i in EXPECTED_PROTOCOL_VALIDATED_IDS
    )
    return proved_ok and validated_ok


def verify_artifact(
    artifact: TransferPlanArtifact,
    *,
    require_install_validated: bool = False,
) -> dict[str, Any]:
    """Single authoritative concrete-plan certification gate (8-check PlanChecker + DAG-PROGRESS)."""
    from .checks import certify_schedule_dag, check_transfer_plan

    rep_dict = check_transfer_plan(artifact).to_dict()
    dag = certify_schedule_dag(artifact)
    plan_ok = is_plan_check_passed(
        rep_dict,
        require_install_validated=require_install_validated,
        expected_scenario=artifact.scenario,
    )
    dag_ok = is_dag_passed(dag, expected_scenario=artifact.scenario)
    return {
        "scenario": artifact.scenario,
        "overall_pass": bool(plan_ok and dag_ok),
        "plan_check_passed": plan_ok,
        "schedule_dag_passed": dag_ok,
        "num_trainers": artifact.num_trainers,
        "num_readers": artifact.num_readers,
        "num_windows": len(artifact.windows),
        "wire_plan_id": artifact.wire_plan_id,
        "semantic_plan_id": artifact.semantic_plan_id,
        "plan_check": rep_dict,
        "schedule_dag": dag,
    }


def verify_saved_artifact_roundtrip(
    original: TransferPlanArtifact,
    saved_path: str | Path,
    *,
    require_install_validated: bool = False,
) -> dict[str, Any]:
    """Reload raw saved JSON from disk, verify exact JSON-domain roundtrip identity, then certify it.

    Normalizes ``original.to_dict()`` through JSON first so Python tuples and integer dict keys
    (such as ``expert_map`` with >=10 ranks) are compared in the JSON data domain, while comparing
    against the raw parsed disk object directly so injected unknown top-level keys are detected.
    """
    raw_disk = load_raw_artifact_dict(saved_path)
    reloaded = TransferPlanArtifact.from_dict(raw_disk)
    orig_json_domain = json.loads(json.dumps(original.to_dict()))
    orig_canon = json.dumps(orig_json_domain, sort_keys=True, separators=(",", ":"))
    disk_canon = json.dumps(raw_disk, sort_keys=True, separators=(",", ":"))
    identity_match = (
        reloaded.scenario == original.scenario
        and reloaded.wire_plan_id == original.wire_plan_id
        and reloaded.semantic_plan_id == original.semantic_plan_id
        and disk_canon == orig_canon
    )
    cert = verify_artifact(reloaded, require_install_validated=require_install_validated)
    cert["artifact_path"] = str(saved_path)
    cert["roundtrip_exact"] = identity_match
    if not identity_match:
        cert["overall_pass"] = False
        cert["roundtrip_error"] = {
            "reason": "saved_artifact_roundtrip_mismatch",
            "expected_scenario": original.scenario,
            "actual_scenario": reloaded.scenario,
            "expected_wire_plan_id": original.wire_plan_id,
            "actual_wire_plan_id": reloaded.wire_plan_id,
            "expected_semantic_plan_id": original.semantic_plan_id,
            "actual_semantic_plan_id": reloaded.semantic_plan_id,
        }
    return cert


def compute_selftest_verdict(report: Any) -> dict[str, Any]:
    """Compute authoritative fail-closed verdict strictly from complete leaf evidence (never raises)."""
    if not isinstance(report, dict):
        return {
            "overall_pass": False,
            "plan_check": "FAIL",
            "schedule_dag": "FAIL",
            "protocol_proof": "FAIL",
        }

    scenarios = report.get("scenarios")
    plan_ok = False
    dag_ok = False
    if isinstance(scenarios, list) and len(scenarios) == len(EXPECTED_SYNTHETIC_SCENARIOS):
        names: list[str] = []
        valid_entries = True
        for entry in scenarios:
            if not isinstance(entry, dict) or not isinstance(entry.get("scenario"), str):
                valid_entries = False
                break
            names.append(entry["scenario"])
        if valid_entries and len(names) == len(set(names)) and set(names) == EXPECTED_SYNTHETIC_SCENARIOS:
            plan_ok = all(
                is_plan_check_passed(
                    e.get("plan_check"),
                    require_install_validated=(e["scenario"] in EXPECTED_INSTALL_VALIDATED_SCENARIOS),
                    expected_scenario=e["scenario"],
                )
                and e.get("roundtrip_exact") is True
                for e in scenarios
            )
            dag_ok = all(
                is_dag_passed(e.get("schedule_dag"), expected_scenario=e["scenario"])
                for e in scenarios
            )

    if "protocol_requested" not in report or not isinstance(report.get("protocol_requested"), bool):
        proto_ok = False
        proto_status = "FAIL"
    else:
        proto_req = report["protocol_requested"]
        proto_block = report.get("protocol_proof")
        if proto_req or proto_block is not None:
            proto_ok = is_protocol_proof_passed(proto_block)
            proto_status = "PASS" if proto_ok else "FAIL"
        else:
            proto_ok = True
            proto_status = "NOT_RUN"

    overall = bool(plan_ok and dag_ok and proto_ok)
    return {
        "overall_pass": overall,
        "plan_check": "PASS" if plan_ok else "FAIL",
        "schedule_dag": "PASS" if dag_ok else "FAIL",
        "protocol_proof": proto_status,
    }
