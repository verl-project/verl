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

"""Immutable data types for V1 separate_async elasticity observation and policy."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Optional

_ACTOR_SUFFIX_RE = re.compile(r":actor=([^:]+):r=(\d+):pid=(\d+):st=(\d+)$")

DecisionAction = Literal["keep", "switch_next_publication", "defer_one_cycle"]
BottleneckKind = Literal["none", "train", "rollout", "tool_bound"]
ResizeDirection = Literal["expand_train", "shrink_train"]
DeviceOwner = Literal["train", "rollout", "unknown"]
DeviceNamespace = Literal["int_device_id", "opaque_ray"]
ScenarioName = Literal["forecast", "low_gain", "early_clear"]
PlanValidationAction = Literal["commit", "defer", "cancel"]


@dataclass(frozen=True)
class DeviceAssignment:
    """Ownership and health metadata for a single physical accelerator device."""

    device_id: int
    owner: DeviceOwner
    replica_id: int | None = None
    healthy: bool = True
    protected: bool = False
    physical_id: str | None = None


@dataclass(frozen=True)
class AllocationTopology:
    """Static and current device/batch topology used by candidate filtering."""

    total_devices: int
    shard_group_size: int
    rollout_replica_size: int
    train_replicas: int
    rollout_replicas: int
    parameter_sync_step: int
    train_batch_size: int
    ppo_mini_batch_size: int
    rollout_n: int
    mini_batch_mode: str = "fixed_trajectory"
    use_dynamic_bsz: bool = True
    micro_batch_size_per_gpu: int | None = None
    ulysses_sp_size: int = 1
    vpp_divisor: int = 1
    force_group_size: int = 1
    actor_strategy: str = "fsdp2"
    shuffle: bool = False
    disaggregation_enabled: bool = False
    hybrid_switch_enabled: bool = False
    devices: tuple[DeviceAssignment, ...] = ()
    eligible_device_ids: tuple[int, ...] | None = None
    protected_device_ids: tuple[int, ...] = ()
    placement_invalid: bool = False
    membership_identity: tuple[tuple[str, int, int, str | None], ...] = ()
    device_namespace: DeviceNamespace | None = None


@dataclass(frozen=True)
class DataloaderMetrics:
    """Read-only queue counters from ``StreamingDataloaderAsync`` (no sample payloads).

    ``evicted_groups_total`` is a reserved optional counter not used in current
    delta-based supply rate calculations.
    """

    sampleable_groups: int | None = None
    outstanding_groups: int | None = None
    unfinished_sessions: int | None = None
    watermark_sessions: int | None = None
    max_outstanding_groups: int | None = None
    completed_groups_in_window: int | None = None
    window_duration_seconds: float | None = None
    consumed_groups_total: int | None = None
    evicted_groups_total: int | None = None
    consumption_version: int | None = None
    input_exhausted: bool | None = None
    observed_at: float | None = None


@dataclass(frozen=True)
class RolloutPoolMetrics:
    """Read-only replica membership and load snapshot from ``LLMServerManager``."""

    active_replicas: int | None = None
    total_replicas: int | None = None
    total_inflight_requests: int | None = None
    replica_ids: tuple[int, ...] = ()
    replica_world_sizes: tuple[int, ...] = ()
    inflight_by_replica: tuple[tuple[int, int], ...] = ()
    replica_active: tuple[tuple[int, bool], ...] = ()
    replica_devices: tuple[tuple[int, tuple[int, ...]], ...] = ()
    replica_capacities: tuple[tuple[int, int], ...] = ()
    replica_health: tuple[tuple[int, bool], ...] = ()
    replica_placements: tuple[tuple[int, tuple[tuple[Any, ...], ...]], ...] = ()
    placement_invalid: bool = False
    max_concurrent_requests_per_replica: int | None = None
    rollouter_idle_ratio: float | None = None
    observed_at: float | None = None
    replica_bundle_resources: tuple[tuple[int, tuple[tuple[str, float], ...]], ...] = ()
    replica_actor_incarnations: tuple[tuple[int, tuple[tuple[str, int, int, int], ...]], ...] = ()


@dataclass(frozen=True)
class TrainerMetrics:
    """Read-only timing, progress, and lifecycle snapshot from ``PPOTrainerSeparateAsync``.

    ``checkpoint_in_progress`` and ``recovery_in_progress`` are reserved lifecycle inputs
    for PR 1b controller integration; ``trainer_base.py`` currently serializes normal
    checkpoint saving around ``on_step_end()``.
    """

    sample_wait_seconds: float | None = None
    update_duration_seconds: float | None = None
    global_step: int | None = None
    optimizer_update: int | None = None
    remaining_updates: int | None = None
    weight_sync_seconds: float | None = None
    prepared_overlap_seconds: float = 0.0
    trainer_idle_ratio: float | None = None
    checkpoint_in_progress: bool = False
    validation_in_progress: bool = False
    recovery_in_progress: bool = False
    observed_at: float | None = None


@dataclass(frozen=True)
class MultiTurnMetrics:
    """Optional multi-turn agent timing and execution-slot signals.

    Reserved optional inputs for multi-turn telemetry integrations; PR 1a does not
    attach a live multi-turn adapter inside ``PPOTrainerSeparateAsync`` by default.
    """

    tool_wait_ratio: float | None = None
    tool_wait_seconds: float | None = None
    total_turn_seconds: float | None = None
    available_execution_slots: int | None = None
    session_affinity_ratio: float | None = None
    observed_at: float | None = None


@dataclass(frozen=True)
class ElasticitySnapshot:
    """Timestamped, immutable observation consumed by ``decide(snapshot, history, config)``."""

    observed_at: float
    allocation_generation: int
    weight_version: int
    topology: AllocationTopology
    dataloader: DataloaderMetrics
    rollout: RolloutPoolMetrics
    trainer: TrainerMetrics
    multiturn: MultiTurnMetrics = field(default_factory=MultiTurnMetrics)
    missing_optional_metrics: tuple[str, ...] = ()


@dataclass(frozen=True)
class HandoffCostStats:
    """Measured handoff phase durations from a completed resize transition."""

    direction: ResizeDirection
    drain_seconds: float
    pause_seconds: float
    startup_seconds: float = 0.0
    overlap_credit_seconds: float = 0.0


@dataclass(frozen=True)
class AllocationObservation:
    """Aggregated empirical throughput observed under one ``(train_replicas, rollout_replicas)`` pair."""

    train_replicas: int
    rollout_replicas: int
    observation_count: int = 0
    mean_update_duration_seconds: float | None = None
    mean_supply_time_per_update_seconds: float | None = None
    supply_observation_count: int = 0


@dataclass(frozen=True)
class LastSupplyCursor:
    """Previous valid queue state used to compute delta-based supply rates without synthetic feedback."""

    observed_at: float
    sampleable_groups: int
    consumed_groups_total: int | None = None
    optimizer_update: int | None = None
    global_step: int | None = None


def _is_finite_real(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(float(value))


def _rolling_mean(old_mean: float | None, old_count: int, new_value: float) -> float:
    if old_mean is None or old_count <= 0:
        return new_value
    return (old_mean * old_count + new_value) / (old_count + 1)


def format_physical_placement_id(
    tok: tuple[Any, ...],
    incarnation: tuple[str, int, int, int] | None = None,
) -> str:
    """Format a canonical ``pg_bundle`` or ``accel`` token with optional actor incarnation suffix."""
    if tok[0] == "pg_bundle":
        base = f"pg_bundle:{tok[1]}:{tok[2]}:{tok[3]}"
    else:
        base = f"accel:{tok[1]}:{tok[2][0]}:{tok[2][1]}"
    if incarnation is not None:
        return f"{base}:actor={incarnation[0]}:r={incarnation[1]}:pid={incarnation[2]}:st={incarnation[3]}"
    return base


def parse_physical_placement_id(
    physical_id: Any,
) -> tuple[bool, tuple[Any, ...] | None, tuple[str, int, int, int] | None]:
    """Strictly parse a canonical ``physical_id`` back into ``(ok, token, incarnation_or_none)``."""
    if type(physical_id) is not str or not physical_id.strip():
        return False, None, None
    inc: tuple[str, int, int, int] | None = None
    base_str = physical_id
    if ":actor=" in physical_id:
        match = _ACTOR_SUFFIX_RE.search(physical_id)
        if match is None:
            return False, None, None
        aid, r_s, pid_s, st_s = match.groups()
        if not aid.strip():
            return False, None, None
        if str(int(r_s)) != r_s or str(int(pid_s)) != pid_s or str(int(st_s)) != st_s:
            return False, None, None
        pid_i = int(pid_s)
        if pid_i <= 0:
            return False, None, None
        base_str = physical_id[: match.start()]
        if ":actor=" in base_str:
            return False, None, None
        inc = (aid, int(r_s), pid_i, int(st_s))

    if base_str.startswith("pg_bundle:"):
        parts = base_str[len("pg_bundle:") :].split(":")
        if len(parts) != 3:
            return False, None, None
        node_id, pg_id, idx_s = parts
        if not node_id.strip() or not pg_id.strip() or not idx_s.isdigit() or str(int(idx_s)) != idx_s:
            return False, None, None
        return True, ("pg_bundle", node_id, pg_id, int(idx_s)), inc

    if base_str.startswith("accel:"):
        parts = base_str[len("accel:") :].split(":", 2)
        if len(parts) != 3:
            return False, None, None
        node_id, tag_s, val_s = parts
        if not node_id.strip() or tag_s not in ("0", "1"):
            return False, None, None
        if tag_s == "0":
            if not val_s.isdigit() or str(int(val_s)) != val_s:
                return False, None, None
            return True, ("accel", node_id, (0, int(val_s))), inc
        if not val_s.strip():
            return False, None, None
        return True, ("accel", node_id, (1, val_s)), inc

    return False, None, None


def is_valid_placement_token(tok: Any) -> tuple[bool, tuple[Any, ...] | None]:
    """Validate a canonical ``pg_bundle`` or ``accel`` placement token."""
    if not isinstance(tok, list | tuple) or len(tok) < 3:
        return False, None
    kind = tok[0]
    if kind == "pg_bundle":
        if (
            len(tok) != 4
            or not isinstance(tok[1], str)
            or not tok[1].strip()
            or not isinstance(tok[2], str)
            or not tok[2].strip()
            or type(tok[3]) is not int
            or tok[3] < 0
        ):
            return False, None
        return True, ("pg_bundle", tok[1], tok[2], tok[3])
    if kind == "accel":
        if (
            len(tok) != 3
            or not isinstance(tok[1], str)
            or not tok[1].strip()
            or not isinstance(tok[2], list | tuple)
            or len(tok[2]) != 2
        ):
            return False, None
        a_tag, a_val = tok[2]
        if type(a_tag) is not int:
            return False, None
        if a_tag == 0:
            if type(a_val) is not int or a_val < 0:
                return False, None
        elif a_tag == 1:
            if not isinstance(a_val, str) or not a_val.strip():
                return False, None
        else:
            return False, None
        return True, ("accel", tok[1], (a_tag, a_val))
    return False, None


def collect_missing_optional_metrics(
    dataloader: DataloaderMetrics,
    rollout: RolloutPoolMetrics,
    trainer: TrainerMetrics,
    multiturn: MultiTurnMetrics,
) -> tuple[str, ...]:
    """Return canonical names of optional metrics absent from the supplied records."""
    missing: list[str] = []
    if dataloader.completed_groups_in_window is None:
        missing.append("dataloader.completed_groups_in_window")
    if dataloader.window_duration_seconds is None:
        missing.append("dataloader.window_duration_seconds")
    if rollout.max_concurrent_requests_per_replica is None and not rollout.replica_capacities:
        missing.append("rollout.max_concurrent_requests_per_replica")
    if rollout.rollouter_idle_ratio is None:
        missing.append("rollout.rollouter_idle_ratio")
    if trainer.weight_sync_seconds is None:
        missing.append("trainer.weight_sync_seconds")
    if trainer.trainer_idle_ratio is None:
        missing.append("trainer.trainer_idle_ratio")
    if multiturn.tool_wait_ratio is None and (
        multiturn.tool_wait_seconds is None or multiturn.total_turn_seconds is None
    ):
        missing.append("multiturn.tool_wait_ratio")
    if multiturn.available_execution_slots is None:
        missing.append("multiturn.available_execution_slots")
    if multiturn.session_affinity_ratio is None:
        missing.append("multiturn.session_affinity_ratio")
    return tuple(missing)


def derive_ray_device_namespace_and_ids(
    all_tokens: list[tuple[Any, ...]] | tuple[tuple[Any, ...], ...],
    total_devices: int,
) -> tuple[bool, DeviceNamespace | None, dict[tuple[Any, ...], int]]:
    """Deterministically classify Ray placement tokens into ``int_device_id`` or ``opaque_ray`` logical IDs."""
    if type(total_devices) is not int or total_devices < 1:
        return False, None, {}
    if len(all_tokens) != total_devices or len(set(all_tokens)) != total_devices:
        return False, None, {}
    kinds = {t[0] for t in all_tokens}
    if len(kinds) != 1:
        return False, None, {}
    kind = next(iter(kinds))
    if kind not in ("accel", "pg_bundle"):
        return False, None, {}
    if (
        kind == "accel"
        and len({t[1] for t in all_tokens}) == 1
        and all(t[2][0] == 0 and 0 <= int(t[2][1]) < total_devices for t in all_tokens)
        and len({int(t[2][1]) for t in all_tokens}) == total_devices
    ):
        return True, "int_device_id", {t: int(t[2][1]) for t in all_tokens}
    return True, "opaque_ray", {t: idx for idx, t in enumerate(sorted(all_tokens))}


def derive_devices_membership_identity(
    devices: tuple[DeviceAssignment, ...],
) -> tuple[tuple[str, int, int, str | None], ...]:
    """Derive canonical device membership identity directly from ``DeviceAssignment`` entries."""
    if not devices:
        return ()
    return tuple(
        (d.owner, d.replica_id if d.replica_id is not None else -1, d.device_id, d.physical_id)
        for d in sorted(
            devices,
            key=lambda d: (d.owner, d.replica_id if d.replica_id is not None else -1, d.device_id),
        )
    )


def canonical_membership_identity(snapshot: ElasticitySnapshot) -> tuple[Any, ...]:
    """Return a deterministic canonical physical membership tuple derived from current devices.

    Returns ``()`` whenever ``snapshot.topology.devices`` is empty so ownership-presence
    transitions (``None -> mapped``, ``mapped -> unmapped``, ``unmapped -> mapped``) are
    tracked explicitly instead of treating empty ownership as compatible.
    """
    topo = snapshot.topology
    ro = snapshot.rollout
    if not topo.devices:
        return ()
    devices_part = derive_devices_membership_identity(topo.devices)
    placements_part = tuple(sorted(ro.replica_placements, key=lambda kv: kv[0])) if ro.replica_placements else ()
    incarnations_part = (
        tuple(sorted(ro.replica_actor_incarnations, key=lambda kv: kv[0])) if ro.replica_actor_incarnations else ()
    )
    ns_part = topo.device_namespace if topo.device_namespace is not None else "int_device_id"
    return (devices_part, placements_part, incarnations_part, ns_part)


@dataclass(frozen=True)
class ElasticityHistory:
    """Immutable history of per-allocation timings, handoff costs, and pressure streaks."""

    allocation_observations: tuple[AllocationObservation, ...] = ()
    handoff_history: tuple[HandoffCostStats, ...] = ()
    recent_supply_times_per_update: tuple[float, ...] = ()
    recent_weight_sync_durations: tuple[float, ...] = ()
    sustained_bottleneck: BottleneckKind = "none"
    sustained_pressure_steps: int = 0
    last_decision_step: int | None = None
    last_allocation_key: tuple[int, int, int] | None = None
    last_supply_cursor: LastSupplyCursor | None = None
    max_recent_samples: int = 16
    last_membership_identity: tuple[Any, ...] | None = None

    def get_allocation_observation(self, train_replicas: int, rollout_replicas: int) -> AllocationObservation | None:
        """Return empirical stats for ``(train_replicas, rollout_replicas)``, or ``None`` if unseen."""
        for obs in self.allocation_observations:
            if obs.train_replicas == train_replicas and obs.rollout_replicas == rollout_replicas:
                return obs
        return None

    def observation_count(self, train_replicas: int, rollout_replicas: int) -> int:
        """Return the number of observations recorded for an allocation."""
        obs = self.get_allocation_observation(train_replicas, rollout_replicas)
        return obs.observation_count if obs is not None else 0

    def latest_handoff_costs(self, direction: ResizeDirection) -> HandoffCostStats | None:
        """Return the most recent handoff cost measurement for ``direction``."""
        for stats in reversed(self.handoff_history):
            if stats.direction == direction:
                return stats
        return None

    def reset_pressure(self) -> ElasticityHistory:
        """Return a copy with the pressure streak cleared while preserving empirical history."""
        return replace(self, sustained_bottleneck="none", sustained_pressure_steps=0)

    def record_snapshot(
        self,
        snapshot: ElasticitySnapshot,
        *,
        bottleneck: BottleneckKind = "none",
        measured_supply_time_per_update: float | None = None,
        supply_time_per_update: float | None = None,
        decision_step: int | None = None,
    ) -> ElasticityHistory:
        """Return an updated history incorporating a valid snapshot observation.

        ``measured_supply_time_per_update`` (preferred) and legacy alias
        ``supply_time_per_update`` must represent measured rates only — never
        synthetic fallback estimates. Non-finite values are ignored. Incompatible
        rolling windows and cursors reset when the allocation changes, and pressure
        streaks reset on non-consecutive step gaps.
        """
        tr_r = snapshot.topology.train_replicas
        ro_r = snapshot.topology.rollout_replicas
        if type(tr_r) is not int or type(ro_r) is not int or tr_r < 1 or ro_r < 1:
            return self.reset_pressure()
        curr_key = (snapshot.allocation_generation, tr_r, ro_r)
        curr_membership = canonical_membership_identity(snapshot)
        membership_changed = (
            self.last_membership_identity is not None and curr_membership != self.last_membership_identity
        )
        alloc_changed = (self.last_allocation_key is not None and curr_key != self.last_allocation_key) or (
            membership_changed
        )

        effective_supply = (
            measured_supply_time_per_update if measured_supply_time_per_update is not None else supply_time_per_update
        )
        valid_supply = float(effective_supply) if (_is_finite_real(effective_supply) and effective_supply > 0) else None
        upd_dur = snapshot.trainer.update_duration_seconds
        valid_upd = float(upd_dur) if (_is_finite_real(upd_dur) and upd_dur > 0) else None
        sync_dur = snapshot.trainer.weight_sync_seconds
        valid_sync = float(sync_dur) if (_is_finite_real(sync_dur) and sync_dur >= 0) else None

        obs_list = list(self.allocation_observations)
        matched_idx = next(
            (i for i, obs in enumerate(obs_list) if obs.train_replicas == tr_r and obs.rollout_replicas == ro_r),
            None,
        )
        if valid_upd is not None:
            if matched_idx is None:
                obs_list.append(
                    AllocationObservation(
                        train_replicas=tr_r,
                        rollout_replicas=ro_r,
                        observation_count=1,
                        mean_update_duration_seconds=valid_upd,
                        mean_supply_time_per_update_seconds=valid_supply,
                        supply_observation_count=1 if valid_supply is not None else 0,
                    )
                )
            else:
                prev = obs_list[matched_idx]
                if valid_supply is not None:
                    new_supply = _rolling_mean(
                        prev.mean_supply_time_per_update_seconds,
                        prev.supply_observation_count,
                        valid_supply,
                    )
                    new_supply_count = prev.supply_observation_count + 1
                else:
                    new_supply = prev.mean_supply_time_per_update_seconds
                    new_supply_count = prev.supply_observation_count
                obs_list[matched_idx] = AllocationObservation(
                    train_replicas=tr_r,
                    rollout_replicas=ro_r,
                    observation_count=prev.observation_count + 1,
                    mean_update_duration_seconds=_rolling_mean(
                        prev.mean_update_duration_seconds, prev.observation_count, valid_upd
                    ),
                    mean_supply_time_per_update_seconds=new_supply,
                    supply_observation_count=new_supply_count,
                )

        recent_supply = [] if (alloc_changed or not curr_membership) else list(self.recent_supply_times_per_update)
        if valid_supply is not None and curr_membership:
            recent_supply.append(valid_supply)
            recent_supply = recent_supply[-self.max_recent_samples :]

        recent_sync = [] if (alloc_changed or not curr_membership) else list(self.recent_weight_sync_durations)
        if valid_sync is not None and curr_membership:
            recent_sync.append(valid_sync)
            recent_sync = recent_sync[-self.max_recent_samples :]

        is_gap = (
            decision_step is not None
            and self.last_decision_step is not None
            and decision_step != self.last_decision_step + 1
        )
        if not curr_membership:
            streak = 0
            new_bottleneck: BottleneckKind = "none"
        elif bottleneck in ("train", "rollout"):
            if not alloc_changed and not is_gap and bottleneck == self.sustained_bottleneck:
                streak = self.sustained_pressure_steps + 1
            else:
                streak = 1
            new_bottleneck = bottleneck
        else:
            streak = 0
            new_bottleneck = "none"

        lost_mapping = membership_changed and not curr_membership
        new_cursor = None if lost_mapping else self.last_supply_cursor
        sampleable = snapshot.dataloader.sampleable_groups
        if (
            not lost_mapping
            and _is_finite_real(snapshot.observed_at)
            and isinstance(sampleable, int)
            and not isinstance(sampleable, bool)
            and sampleable >= 0
        ):
            cursor_ts = (
                float(snapshot.dataloader.observed_at)
                if _is_finite_real(snapshot.dataloader.observed_at)
                else float(snapshot.observed_at)
            )
            new_cursor = LastSupplyCursor(
                observed_at=cursor_ts,
                sampleable_groups=sampleable,
                consumed_groups_total=snapshot.dataloader.consumed_groups_total,
                optimizer_update=snapshot.trainer.optimizer_update,
                global_step=snapshot.trainer.global_step,
            )

        new_membership: tuple[Any, ...] = curr_membership

        return replace(
            self,
            allocation_observations=tuple(obs_list),
            recent_supply_times_per_update=tuple(recent_supply),
            recent_weight_sync_durations=tuple(recent_sync),
            sustained_bottleneck=new_bottleneck,
            sustained_pressure_steps=streak,
            last_decision_step=decision_step if decision_step is not None else self.last_decision_step,
            last_allocation_key=curr_key,
            last_supply_cursor=new_cursor,
            last_membership_identity=new_membership,
        )

    def record_handoff(self, stats: HandoffCostStats) -> ElasticityHistory:
        """Return an updated history appending a completed handoff measurement."""
        handoffs = (*self.handoff_history, stats)[-self.max_recent_samples :]
        return replace(self, handoff_history=handoffs)


@dataclass(frozen=True)
class ScenarioEstimate:
    """Equal-work timing evaluation for one scenario and switching timing option."""

    scenario: ScenarioName
    timing_option: Literal["switch_next_publication", "defer_one_cycle"]
    current_seconds: float
    proposed_seconds: float
    switch_back_cost_seconds: float
    overlap_credit_seconds: float
    expected_savings_seconds: float
    passes_margin: bool


@dataclass(frozen=True)
class CandidateEvaluation:
    """Feasibility and three-scenario evaluation result for a candidate allocation."""

    direction: ResizeDirection
    target_train_replicas: int
    target_rollout_replicas: int
    moved_devices: tuple[int, ...]
    donor_replica_ids: tuple[int, ...]
    feasible: bool
    rejection_reasons: tuple[str, ...] = ()
    is_untried: bool = False
    is_trial: bool = False
    selected_timing: Optional[Literal["switch_next_publication", "defer_one_cycle"]] = None
    switch_next_estimates: tuple[ScenarioEstimate, ...] = ()
    defer_one_cycle_estimates: tuple[ScenarioEstimate, ...] = ()
    required_margin_seconds: float = 0.0
    trial_budget_seconds: float = 0.0
    worst_case_loss_seconds: float = 0.0
    approved: bool = False
    approval_reason: str = ""


@dataclass(frozen=True)
class AllocationPlan:
    """Fenced, read-only resize recommendation produced by ``decide()`` (consumed in PR 1b)."""

    direction: ResizeDirection
    expected_allocation_generation: int
    expected_weight_version: int
    current_train_replicas: int
    current_rollout_replicas: int
    target_train_replicas: int
    target_rollout_replicas: int
    moved_devices: tuple[int, ...]
    donor_replica_ids: tuple[int, ...]
    earliest_commit_update: int
    defer_cycles: int
    is_trial: bool
    expected_savings_seconds: float
    baseline_sampleable_groups: int
    created_at_weight_version: int | None = None
    expected_membership_identity: tuple[Any, ...] = ()
    donor_physical_identities: tuple[tuple[int, int, str | None], ...] = ()


@dataclass(frozen=True)
class ElasticityDecision:
    """Complete deterministic output of one ``decide(snapshot, history, config)`` call."""

    observed_at: float
    allocation_generation: int
    weight_version: int
    action: DecisionAction
    reason: str
    bottleneck: BottleneckKind
    tool_wait_discount_factor: float = 1.0
    used_optional_metrics: bool = False
    missing_critical_metrics: tuple[str, ...] = ()
    missing_optional_metrics: tuple[str, ...] = ()
    is_stale: bool = False
    observation_age_seconds: float = 0.0
    telemetry_valid: bool = True
    candidates: tuple[CandidateEvaluation, ...] = ()
    selected_candidate: Optional[CandidateEvaluation] = None
    plan: Optional[AllocationPlan] = None


@dataclass(frozen=True)
class PlanValidationResult:
    """Result of ``validate_plan_freshness()`` prior to committing a queued plan."""

    valid: bool
    action: PlanValidationAction
    reasons: tuple[str, ...] = ()
