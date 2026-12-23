"""Dependency-free BioMA/peptide adapter contracts for PolySeg-Sci v6.2.

The real BioMA source is an optional harness dependency.  These immutable
records let the core and verifier agree on provenance before that harness is
available; missing token log-probs, alignment, restore state, or endpoint
provenance fail closed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence


def _hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class BiomaPolicyProvenance:
    request_id: str
    trajectory_id: str
    policy_version: str
    model_id: str
    tokenizer_hash: str
    sampling_config: Mapping[str, Any]
    teacher_only: bool = False

    def validate(self) -> None:
        for name in ("request_id", "trajectory_id", "policy_version", "model_id", "tokenizer_hash"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.sampling_config, Mapping):
            raise ValueError("sampling_config must be a mapping")
        if not isinstance(self.teacher_only, bool):
            raise ValueError("teacher_only must be boolean")


@dataclass(frozen=True)
class BiomaPolicyEvent:
    provenance: BiomaPolicyProvenance
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    token_logprobs: tuple[float, ...] | None
    finish_reason: str
    tool_call_id: str | None = None
    tool_name: str | None = None
    tool_argument_token_span: tuple[int, int] | None = None

    def validate(self) -> None:
        self.provenance.validate()
        if len(self.generated_token_ids) == 0:
            raise ValueError("generated_token_ids must be non-empty")
        if not all(isinstance(x, int) and not isinstance(x, bool) for x in self.prompt_token_ids + self.generated_token_ids):
            raise ValueError("token ids must be integers")
        if self.token_logprobs is None:
            if not self.provenance.teacher_only:
                raise ValueError("missing token log-probs require teacher_only=true")
        elif len(self.token_logprobs) != len(self.generated_token_ids):
            raise ValueError("token_logprobs must align one-to-one with generated tokens")
        if self.tool_argument_token_span is not None:
            start, end = self.tool_argument_token_span
            if not (isinstance(start, int) and isinstance(end, int) and 0 <= start <= end <= len(self.generated_token_ids)):
                raise ValueError("tool argument token span is invalid")


@dataclass(frozen=True)
class BiomaBoundarySnapshot:
    task_id: str
    run_id: str
    ledger_head_hash: str
    scientific_state_hash: str
    plan_hash: str
    memory_hash: str
    job_refs: tuple[str, ...]
    artifact_hashes: Mapping[str, str]
    runtime_versions: Mapping[str, str]
    policy: BiomaPolicyProvenance
    rng_state_hash: str
    remaining_execution_budget: float
    remaining_audit_budget: float
    restorable: bool
    restore_reason: str = ""

    def validate(self) -> None:
        for name in ("task_id", "run_id", "ledger_head_hash", "scientific_state_hash", "plan_hash", "memory_hash", "rng_state_hash"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a non-empty string")
        self.policy.validate()
        if self.remaining_execution_budget < 0 or self.remaining_audit_budget < 0:
            raise ValueError("remaining budgets must be non-negative")
        if not isinstance(self.restorable, bool):
            raise ValueError("restorable must be boolean")
        if not self.restorable and not self.restore_reason:
            raise ValueError("non-restorable boundary requires restore_reason")
        if not isinstance(self.artifact_hashes, Mapping) or not isinstance(self.runtime_versions, Mapping):
            raise ValueError("artifact_hashes and runtime_versions must be mappings")


@dataclass(frozen=True)
class BiomaEndpointRecord:
    endpoint_id: str
    fidelity: str
    value: tuple[float, ...]
    units: tuple[str, ...]
    provenance: Mapping[str, Any]
    qc_status: str
    independent: bool
    measured: bool = False

    def validate(self) -> None:
        if not self.endpoint_id or not self.fidelity or not self.qc_status:
            raise ValueError("endpoint identity, fidelity, and qc_status are required")
        if len(self.value) == 0 or len(self.value) != len(self.units):
            raise ValueError("endpoint values and units must be non-empty and aligned")
        if not isinstance(self.provenance, Mapping):
            raise ValueError("endpoint provenance must be a mapping")
        if self.measured and (not self.independent or not self.provenance.get("source_hash")):
            raise ValueError("measured endpoints require independent source_hash provenance")
        if self.qc_status not in {"passed", "failed", "missing", "not_run"}:
            raise ValueError("unknown endpoint qc_status")


@dataclass(frozen=True)
class BiomaTrajectoryRecord:
    trajectory_id: str
    policy_events: tuple[BiomaPolicyEvent, ...]
    boundary_snapshots: tuple[BiomaBoundarySnapshot, ...]
    endpoint_records: tuple[BiomaEndpointRecord, ...]
    raw_event_refs: tuple[str, ...]
    alignment_status: str
    execution_cost: Mapping[str, float]
    audit_cost: Mapping[str, float]

    def validate(self) -> None:
        if not self.trajectory_id or not self.raw_event_refs:
            raise ValueError("trajectory_id and raw_event_refs are required")
        if self.alignment_status not in {"complete", "alignment_incomplete", "invalid"}:
            raise ValueError("invalid alignment_status")
        for event in self.policy_events:
            event.validate()
        for snapshot in self.boundary_snapshots:
            snapshot.validate()
        for endpoint in self.endpoint_records:
            endpoint.validate()
        if not isinstance(self.execution_cost, Mapping) or not isinstance(self.audit_cost, Mapping):
            raise ValueError("cost fields must be mappings")
        if self.alignment_status == "complete" and not self.policy_events:
            raise ValueError("complete alignment requires at least one policy event")

    @property
    def research_eligible(self) -> bool:
        try:
            self.validate()
        except (TypeError, ValueError):
            return False
        return (
            self.alignment_status == "complete"
            and bool(self.boundary_snapshots)
            and all(snapshot.restorable for snapshot in self.boundary_snapshots)
            and all(endpoint.independent for endpoint in self.endpoint_records if endpoint.measured)
        )

    def digest(self) -> str:
        self.validate()
        return _hash(asdict(self))


def serialize_trajectory(record: BiomaTrajectoryRecord) -> dict[str, Any]:
    record.validate()
    payload = asdict(record)
    payload["research_eligible"] = record.research_eligible
    payload["trajectory_hash"] = record.digest()
    return payload
