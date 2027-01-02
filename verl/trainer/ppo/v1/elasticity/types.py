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

from dataclasses import dataclass, field, replace
from typing import Literal

DecisionAction = Literal["keep", "switch_next_publication", "defer_one_cycle"]
BottleneckKind = Literal["none", "train", "rollout", "tool_bound"]
ResizeDirection = Literal["expand_train", "shrink_train"]


@dataclass(frozen=True)
class ActorIncarnation:
    actor_id: str
    num_restarts: int
    pid: int
    start_time: int


@dataclass(frozen=True, order=True)
class PlacementToken:
    kind: Literal["accel", "pg_bundle"]
    node_id: str
    pg_id: str | None = None
    bundle_index: int | None = None
    accel_id: str | None = None


@dataclass(frozen=True)
class DeviceAssignment:
    device_id: int
    owner: Literal["train", "rollout", "unknown"]
    replica_id: int | None = None
    healthy: bool = True
    protected: bool = False
    placement: PlacementToken | None = None
    incarnation: ActorIncarnation | None = None


@dataclass(frozen=True)
class AllocationTopology:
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
    shuffle: bool = False
    actor_strategy: str = "fsdp2"
    disaggregation_enabled: bool = False
    hybrid_switch_enabled: bool = False
    devices: tuple[DeviceAssignment, ...] = ()
    placement_invalid: bool = False
    device_namespace: Literal["int_device_id", "opaque_ray"] | None = None


@dataclass(frozen=True)
class DataloaderMetrics:
    sampleable_groups: int | None = None
    outstanding_groups: int | None = None
    unfinished_sessions: int | None = None
    watermark_sessions: int | None = None
    max_outstanding_groups: int | None = None
    completed_groups_in_window: int | None = None
    window_duration_seconds: float | None = None
    consumed_groups_total: int | None = None
    consumption_version: int | None = None
    input_exhausted: bool | None = None
    observed_at: float | None = None


@dataclass(frozen=True)
class RolloutPoolMetrics:
    active_replicas: int | None = None
    total_replicas: int | None = None
    total_inflight_requests: int | None = None
    replica_ids: tuple[int, ...] = ()
    inflight_by_replica: tuple[tuple[int, int], ...] = ()
    replica_world_sizes: tuple[int, ...] = ()
    replica_bundle_resources: tuple[tuple[int, tuple[tuple[str, float], ...]], ...] = ()
    replica_active: tuple[tuple[int, bool], ...] = ()
    replica_devices: tuple[tuple[int, tuple[int, ...]], ...] = ()
    replica_capacities: tuple[tuple[int, int], ...] = ()
    replica_health: tuple[tuple[int, bool], ...] = ()
    replica_placements: tuple[tuple[int, tuple[PlacementToken, ...]], ...] = ()
    placement_invalid: bool = False
    max_concurrent_requests_per_replica: int | None = None
    rollouter_idle_ratio: float | None = None
    observed_at: float | None = None
    replica_actor_incarnations: tuple[tuple[int, tuple[ActorIncarnation, ...]], ...] = ()


@dataclass(frozen=True)
class TrainerMetrics:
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
    tool_wait_ratio: float | None = None
    tool_wait_seconds: float | None = None
    total_turn_seconds: float | None = None
    available_execution_slots: int | None = None
    observed_at: float | None = None


@dataclass(frozen=True)
class ElasticitySnapshot:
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
    direction: ResizeDirection
    drain_seconds: float
    pause_seconds: float
    startup_seconds: float = 0.0
    overlap_credit_seconds: float = 0.0


@dataclass(frozen=True)
class AllocationObservation:
    train_replicas: int
    rollout_replicas: int
    observation_count: int = 0
    mean_update_seconds: float | None = None
    mean_supply_seconds: float | None = None
    supply_count: int = 0


@dataclass(frozen=True)
class LastSupplyCursor:
    observed_at: float
    sampleable_groups: int
    consumed_groups_total: int | None = None
    optimizer_update: int | None = None
    global_step: int | None = None


@dataclass(frozen=True)
class ScenarioEstimate:
    scenario: Literal["forecast", "low_gain", "early_clear"]
    timing_option: Literal["switch_next_publication", "defer_one_cycle"]
    current_seconds: float
    proposed_seconds: float
    switch_back_cost_seconds: float
    overlap_credit_seconds: float
    expected_savings_seconds: float
    passes_margin: bool


@dataclass(frozen=True)
class CandidateEvaluation:
    direction: ResizeDirection
    target_train_replicas: int
    target_rollout_replicas: int
    moved_devices: tuple[int, ...]
    donor_replica_ids: tuple[int, ...]
    feasible: bool
    rejection_reasons: tuple[str, ...] = ()
    is_untried: bool = False
    is_trial: bool = False
    selected_timing: DecisionAction | None = None
    switch_next_estimates: tuple[ScenarioEstimate, ...] = ()
    defer_one_cycle_estimates: tuple[ScenarioEstimate, ...] = ()
    required_margin_seconds: float = 0.0
    trial_budget_seconds: float = 0.0
    worst_case_loss_seconds: float = 0.0
    approved: bool = False
    approval_reason: str = ""


@dataclass(frozen=True)
class AllocationPlan:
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
    expected_membership_identity: tuple = ()


@dataclass(frozen=True)
class ElasticityDecision:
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
    selected_candidate: CandidateEvaluation | None = None
    plan: AllocationPlan | None = None


@dataclass(frozen=True)
class PlanValidationResult:
    valid: bool
    action: Literal["commit", "defer", "cancel"]
    reasons: tuple[str, ...] = ()


def derive_ray_device_namespace_and_ids(tokens: tuple[PlacementToken, ...], total: int):
    """Number opaque placements deterministically. Only a dense single-node accelerator map is global."""
    if not tokens or len(tokens) != total or len(set(tokens)) != total or len({t.kind for t in tokens}) != 1:
        raise ValueError("Incomplete, duplicate or mixed Ray placements")
    for t in tokens:
        if not t.node_id or t.kind not in ("accel", "pg_bundle"):
            raise ValueError("Invalid placement")
        if t.kind == "accel" and not t.accel_id or t.kind == "pg_bundle" and (not t.pg_id or t.bundle_index is None):
            raise ValueError("Missing accelerator or bundle ID")
    if tokens[0].kind == "accel" and len({t.node_id for t in tokens}) == 1:
        if {t.accel_id for t in tokens} == set(map(str, range(total))):
            return "int_device_id", {t: int(t.accel_id) for t in tokens}
    return "opaque_ray", {t: i for i, t in enumerate(sorted(tokens))}


def canonical_membership_identity(snapshot: ElasticitySnapshot) -> tuple:
    """Track membership and process restarts independent of assignment order."""
    devices = tuple(sorted(snapshot.topology.devices, key=lambda d: d.device_id))
    return (snapshot.topology.device_namespace, devices) if devices else ()


def collect_missing_optional_metrics(dl, ro, tr, mt) -> tuple[str, ...]:
    """Report optional metrics unavailable to the policy."""
    ratio = mt.tool_wait_ratio if mt.tool_wait_ratio is not None or not mt.total_turn_seconds else mt.tool_wait_seconds
    optional = {
        "dataloader.completed_groups_in_window": dl.completed_groups_in_window,
        "dataloader.window_duration_seconds": dl.window_duration_seconds,
        "rollout.rollouter_idle_ratio": ro.rollouter_idle_ratio,
        "trainer.trainer_idle_ratio": tr.trainer_idle_ratio,
        "trainer.weight_sync_seconds": tr.weight_sync_seconds,
        "multiturn.tool_wait_ratio": ratio,
        "multiturn.available_execution_slots": mt.available_execution_slots,
    }
    return tuple(k for k, v in optional.items() if v is None)


@dataclass(frozen=True)
class ElasticityHistory:
    allocation_observations: tuple[AllocationObservation, ...] = ()
    handoff_history: tuple[HandoffCostStats, ...] = ()
    recent_supply_times_per_update: tuple[float, ...] = ()
    sustained_bottleneck: BottleneckKind = "none"
    sustained_pressure_steps: int = 0
    last_decision_step: int | None = None
    last_allocation_key: tuple[int, int, int] | None = None
    last_membership_identity: tuple | None = None
    last_supply_cursor: LastSupplyCursor | None = None

    def get_allocation_observation(self, train, rollout):
        counts = train, rollout
        return next((o for o in self.allocation_observations if (o.train_replicas, o.rollout_replicas) == counts), None)

    def observation_count(self, train, rollout):
        obs = self.get_allocation_observation(train, rollout)
        return obs.observation_count if obs else 0

    def latest_handoff_costs(self, direction):
        return next((h for h in reversed(self.handoff_history) if h.direction == direction), None)

    def reset_pressure(self):
        return ElasticityHistory(self.allocation_observations, self.handoff_history)

    def record_snapshot(self, snapshot: ElasticitySnapshot, *, bottleneck, measured_supply_time_per_update=None):
        """Accumulate consecutive observations, counting a repeated step at most once."""
        topo, dl, tr = snapshot.topology, snapshot.dataloader, snapshot.trainer
        counts = topo.train_replicas, topo.rollout_replicas
        key = snapshot.allocation_generation, *counts
        membership = canonical_membership_identity(snapshot)
        same = key == self.last_allocation_key and membership == self.last_membership_identity
        step = tr.global_step
        repeated = same and step is not None and step == self.last_decision_step
        streak = int(bottleneck != "none")
        if same and streak and bottleneck == self.sustained_bottleneck and self.last_decision_step is not None:
            if repeated or step == self.last_decision_step + 1:
                streak = self.sustained_pressure_steps + int(not repeated)
        obs = self.get_allocation_observation(*counts) or AllocationObservation(*counts)
        others = tuple(o for o in self.allocation_observations if (o.train_replicas, o.rollout_replicas) != counts)
        if not repeated and tr.update_duration_seconds is not None:
            n = obs.observation_count
            mean = ((obs.mean_update_seconds or 0) * n + tr.update_duration_seconds) / (n + 1)
            obs = replace(obs, observation_count=n + 1, mean_update_seconds=mean)
        rates = self.recent_supply_times_per_update if same else ()
        if measured_supply_time_per_update is not None and not repeated:
            rates = (*rates[-15:], measured_supply_time_per_update)
            n = obs.supply_count
            mean = ((obs.mean_supply_seconds or 0) * n + measured_supply_time_per_update) / (n + 1)
            obs = replace(obs, supply_count=n + 1, mean_supply_seconds=mean)
        ts = snapshot.observed_at if dl.observed_at is None else dl.observed_at
        cursor = LastSupplyCursor(ts, dl.sampleable_groups, dl.consumed_groups_total, tr.optimizer_update, step)
        return ElasticityHistory(
            (*others, obs), self.handoff_history, rates, bottleneck, streak, step, key, membership, cursor
        )
