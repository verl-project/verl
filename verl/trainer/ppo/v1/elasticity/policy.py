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

"""Deterministic three-scenario Auto elasticity policy and safety guards (RFC #9268 PR 1a)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from verl.trainer.config.config import ElasticityConfig
from verl.trainer.ppo.v1.elasticity.types import (
    AllocationPlan,
    AllocationTopology,
    BottleneckKind,
    CandidateEvaluation,
    DeviceAssignment,
    ElasticityDecision,
    ElasticityHistory,
    ElasticitySnapshot,
    PlanValidationResult,
    ResizeDirection,
    ScenarioEstimate,
    canonical_membership_identity,
    collect_missing_optional_metrics,
    derive_devices_membership_identity,
    derive_ray_device_namespace_and_ids,
    format_physical_placement_id,
    is_valid_placement_token,
    parse_physical_placement_id,
)

_CLOCK_SKEW_TOLERANCE_S = 1e-6
_BOTTLENECK_RATIO = 1.05
_TRIED_NOISE_FACTOR = 1.05
_TOOL_BOUND_DISCOUNT_THRESHOLD = 0.35
_SUPPORTED_ACTOR_STRATEGIES = ("fsdp2",)


def _cfg_get(config: Any, dotted_key: str, default: Any = None) -> Any:
    cur = config
    for part in dotted_key.split("."):
        if cur is None:
            return default
        if isinstance(cur, Mapping) or hasattr(cur, "get"):
            try:
                cur = cur.get(part, None)
            except Exception:
                return default
        else:
            cur = getattr(cur, part, None)
    return default if cur is None else cur


def _resolve_rollout_replica_size_from_cfg(config: Any) -> int:
    tp = int(_cfg_get(config, "actor_rollout_ref.rollout.tensor_model_parallel_size", 1))
    dp = int(_cfg_get(config, "actor_rollout_ref.rollout.data_parallel_size", 1))
    pp = int(_cfg_get(config, "actor_rollout_ref.rollout.pipeline_model_parallel_size", 1))
    if bool(_cfg_get(config, "actor_rollout_ref.rollout.disaggregation.enabled", False)):
        dtp_raw = _cfg_get(config, "actor_rollout_ref.rollout.disaggregation.decode_tensor_model_parallel_size")
        dtp = tp if dtp_raw is None else int(dtp_raw)
        pre = int(_cfg_get(config, "actor_rollout_ref.rollout.disaggregation.prefill_replicas", 1))
        dec = int(_cfg_get(config, "actor_rollout_ref.rollout.disaggregation.decode_replicas", 1))
        return max(1, (tp * pre + dtp * dec) * dp * pp)
    return max(1, tp * dp * pp)


def validate_elasticity_config(
    config: Any,
    elasticity_config: ElasticityConfig,
    hybrid_rollout_config: Any = None,
    *,
    device_assignments: tuple[DeviceAssignment, ...] | None = None,
) -> None:
    """Validate elasticity config compatibility with Step Switching and job device layout."""
    if elasticity_config.mode == "off":
        return
    tr_n = _cfg_get(config, "trainer.nnodes")
    tr_g = _cfg_get(config, "trainer.n_gpus_per_node")
    ro_n = _cfg_get(config, "actor_rollout_ref.rollout.nnodes")
    ro_g = _cfg_get(config, "actor_rollout_ref.rollout.n_gpus_per_node")
    tr_gpus = int(tr_n) * int(tr_g) if (tr_n is not None and tr_g is not None) else None
    ro_gpus = int(ro_n) * int(ro_g) if (ro_n is not None and ro_g is not None) else None
    total = tr_gpus + ro_gpus if (tr_gpus is not None and ro_gpus is not None) else None
    if total is not None and elasticity_config.eligible_devices is not None:
        oob = sorted(d for d in elasticity_config.eligible_devices if d >= total)
        if oob:
            raise ValueError(f"elasticity.eligible_devices outside total_gpus={total}: {oob}")
    if hybrid_rollout_config is not None:
        enable_sw = bool(_cfg_get(hybrid_rollout_config, "enable_switch", False))
    else:
        enable_sw = bool(_cfg_get(config, "trainer.v1.separate_async.hybrid_rollout.enable_switch", False))
    if enable_sw:
        if tr_gpus is None or ro_gpus is None or total is None:
            raise ValueError("hybrid_rollout.enable_switch=True requires explicit disjoint device topology")
        prot = set(elasticity_config.protected_devices)
        if device_assignments:
            all_d = {d.device_id for d in device_assignments}
            elig = all_d if elasticity_config.eligible_devices is None else set(elasticity_config.eligible_devices)
            overlap = sorted({d.device_id for d in device_assignments if d.owner == "train"} & (elig - prot))
            if overlap:
                raise ValueError(f"hybrid_rollout.enable_switch=True overlaps elasticity devices: {overlap}")
        else:
            all_d = set(range(total))
            elig = all_d if elasticity_config.eligible_devices is None else set(elasticity_config.eligible_devices)
            if len(elig - prot) > ro_gpus:
                raise ValueError(f"hybrid_rollout.enable_switch=True overlaps: elastic devices exceed {ro_gpus}")
    if total is not None and tr_gpus is not None:
        raw_fsdp = int(_cfg_get(config, "actor_rollout_ref.actor.fsdp_config.fsdp_size", -1))
        shard = tr_gpus if raw_fsdp <= 0 else raw_fsdp
        ro_sz = _resolve_rollout_replica_size_from_cfg(config)
        min_req = elasticity_config.min_train_replicas * shard + elasticity_config.min_rollout_replicas * ro_sz
        if min_req > total:
            raise ValueError(f"Elasticity replica minimums require {min_req} devices, exceeding total_gpus={total}")


def _is_valid_number(v: Any, *, allow_zero: bool = True) -> bool:
    if v is None or isinstance(v, bool) or not isinstance(v, int | float):
        return False
    fv = float(v)
    return math.isfinite(fv) and (fv >= 0.0 if allow_zero else fv > 0.0)


def _is_valid_count(v: Any, *, allow_zero: bool = True) -> bool:
    if v is None or isinstance(v, bool):
        return False
    if isinstance(v, int):
        return v >= 0 if allow_zero else v > 0
    if isinstance(v, float) and math.isfinite(v) and v.is_integer():
        return v >= 0.0 if allow_zero else v > 0.0
    return False


def _is_pos_int(v: Any) -> bool:
    return type(v) is int and v > 0


def _is_nn_int(v: Any) -> bool:
    return type(v) is int and v >= 0


def _valid_ns(v: Any) -> bool:
    return v is None or (type(v) is str and v in ("int_device_id", "opaque_ray"))


def _is_material_wait(wait_s: float, t_train: float) -> bool:
    return wait_s >= max(0.1, (_BOTTLENECK_RATIO - 1.0) * t_train)


def _check_staleness(snap: ElasticitySnapshot, cfg: ElasticityConfig, now: float | None) -> tuple[bool, float]:
    eval_now = snap.observed_at if now is None else float(now)
    if not math.isfinite(eval_now) or not math.isfinite(snap.observed_at):
        return True, math.inf
    ts = [snap.observed_at]
    for src in (snap.dataloader, snap.rollout, snap.trainer, snap.multiturn):
        if src.observed_at is not None:
            if not math.isfinite(src.observed_at):
                return True, math.inf
            ts.append(src.observed_at)
    age, future_skew = eval_now - min(ts), max(ts) - eval_now
    return (future_skew > _CLOCK_SKEW_TOLERANCE_S or age > cfg.max_observation_age_seconds), age


def _check_critical_metrics(snap: ElasticitySnapshot) -> tuple[str, ...]:
    dl, ro, tr = snap.dataloader, snap.rollout, snap.trainer
    missing = [
        name
        for name, ok in (
            ("dataloader.sampleable_groups", _is_valid_count(dl.sampleable_groups)),
            ("dataloader.outstanding_groups", _is_valid_count(dl.outstanding_groups)),
            ("dataloader.unfinished_sessions", _is_valid_count(dl.unfinished_sessions)),
            ("rollout.total_replicas", _is_valid_count(ro.total_replicas, allow_zero=False)),
            ("rollout.total_inflight_requests", _is_valid_count(ro.total_inflight_requests)),
            ("trainer.sample_wait_seconds", _is_valid_number(tr.sample_wait_seconds)),
            ("trainer.update_duration_seconds", _is_valid_number(tr.update_duration_seconds, allow_zero=False)),
        )
        if not ok
    ]
    act_ok = _is_valid_count(ro.active_replicas)
    tot_ok = _is_valid_count(ro.total_replicas, allow_zero=False)
    inf_ok = _is_valid_count(ro.total_inflight_requests)
    bad_act = (
        not act_ok
        or (tot_ok and int(ro.active_replicas) > int(ro.total_replicas))  # type: ignore[arg-type]
        or (inf_ok and int(ro.active_replicas) == 0 and int(ro.total_inflight_requests) > 0)  # type: ignore[arg-type]
    )
    if bad_act:
        missing.append("rollout.active_replicas")
    return tuple(sorted(set(missing)))


def compute_tool_wait_discount(snap: ElasticitySnapshot, cfg: ElasticityConfig) -> tuple[float, tuple[str, ...], bool]:
    """Compute rollout-expansion discount factor in ``[0, 1]`` from optional multi-turn metrics."""
    missing = set(snap.missing_optional_metrics) | set(
        collect_missing_optional_metrics(snap.dataloader, snap.rollout, snap.trainer, snap.multiturn)
    )
    mt, used, ratio, disc = snap.multiturn, False, None, 1.0
    if _is_valid_number(mt.tool_wait_ratio):
        ratio, used = min(1.0, max(0.0, float(mt.tool_wait_ratio))), True  # type: ignore[arg-type]
    elif _is_valid_number(mt.tool_wait_seconds) and _is_valid_number(mt.total_turn_seconds, allow_zero=False):
        ratio, used = min(1.0, max(0.0, float(mt.tool_wait_seconds) / float(mt.total_turn_seconds))), True  # type: ignore[arg-type]
    if ratio is not None:
        disc = max(0.0, min(1.0, 1.0 - cfg.tool_wait_discount_weight * ratio))
    if _is_valid_count(mt.available_execution_slots):
        used = True
        if int(mt.available_execution_slots) == 0:  # type: ignore[arg-type]
            disc = min(disc, 0.1)
    used = (
        used or _is_valid_number(snap.trainer.trainer_idle_ratio) or _is_valid_number(snap.rollout.rollouter_idle_ratio)
    )
    return disc, tuple(sorted(missing)), used


def estimate_current_rates(snap: ElasticitySnapshot, hist: ElasticityHistory) -> tuple[float, float, float, bool]:
    """Estimate ``(t_train_per_update, t_supply_per_update, t_weight_sync, is_measured_supply)``."""
    assert snap.trainer.update_duration_seconds is not None
    t_tr = float(snap.trainer.update_duration_seconds)
    g_u, p_step = max(1, snap.topology.ppo_mini_batch_size), max(1, snap.topology.parameter_sync_step)
    key = (snap.allocation_generation, snap.topology.train_replicas, snap.topology.rollout_replicas)
    mid = canonical_membership_identity(snap)
    same_alloc = (hist.last_allocation_key in (None, key)) and (hist.last_membership_identity in (None, mid))
    if _is_valid_number(snap.trainer.weight_sync_seconds):
        t_sync = float(snap.trainer.weight_sync_seconds)  # type: ignore[arg-type]
    elif same_alloc and hist.recent_weight_sync_durations:
        t_sync = sum(hist.recent_weight_sync_durations) / len(hist.recent_weight_sync_durations)
    else:
        t_sync = 0.0
    dl, wait_s = snap.dataloader, float(snap.trainer.sample_wait_seconds or 0.0)
    ready = int(dl.sampleable_groups or 0)
    if _is_valid_count(dl.completed_groups_in_window, allow_zero=False) and _is_valid_number(
        dl.window_duration_seconds, allow_zero=False
    ):
        return t_tr, (float(dl.window_duration_seconds) / float(dl.completed_groups_in_window)) * g_u, t_sync, True  # type: ignore[arg-type]
    cur, upd = hist.last_supply_cursor, snap.trainer.optimizer_update
    if (
        same_alloc
        and cur is not None
        and upd is not None
        and cur.optimizer_update is not None
        and upd > cur.optimizer_update
    ):
        du = upd - cur.optimizer_update
        has_cons = dl.consumed_groups_total is not None and cur.consumed_groups_total is not None
        d_cons = (
            (dl.consumed_groups_total - cur.consumed_groups_total)
            if (has_cons and dl.consumed_groups_total >= cur.consumed_groups_total)
            else du * g_u
        )  # type: ignore[operator]
        net = (ready - cur.sampleable_groups) + d_cons
        dl_ts = dl.observed_at if _is_valid_number(dl.observed_at) else snap.observed_at
        dt = max(max(0.0, float(dl_ts) - float(cur.observed_at)), du * t_tr + wait_s + t_sync)
        if net > 0:
            return t_tr, (dt / net) * g_u, t_sync, True
        if _is_material_wait(wait_s, t_tr) and ready < g_u:
            return t_tr, t_tr + wait_s / du, t_sync, False
        return t_tr, t_tr + max(wait_s / du, t_tr), t_sync, False
    if _is_material_wait(wait_s, t_tr):
        return t_tr, t_tr + wait_s / p_step, t_sync, False
    if same_alloc and hist.recent_supply_times_per_update:
        return t_tr, sum(hist.recent_supply_times_per_update) / len(hist.recent_supply_times_per_update), t_sync, False
    return t_tr, t_tr, t_sync, False


def detect_bottleneck(snap: ElasticitySnapshot, t_tr: float, t_sup: float, discount: float) -> BottleneckKind:
    g_u = max(1, snap.topology.ppo_mini_batch_size)
    ready = int(snap.dataloader.sampleable_groups or 0)
    inflight = int(snap.rollout.total_inflight_requests or 0)
    unfin = int(snap.dataloader.unfinished_sessions or 0)
    wait_s = float(snap.trainer.sample_wait_seconds or 0.0)
    ro_idle, tr_idle = snap.rollout.rollouter_idle_ratio, snap.trainer.trainer_idle_ratio
    ro_slow = t_sup > t_tr * _BOTTLENECK_RATIO
    tr_wait = (_is_material_wait(wait_s, t_tr) or (tr_idle is not None and tr_idle > 0.25)) and ready < g_u
    if ro_slow or tr_wait:
        if discount < _TOOL_BOUND_DISCOUNT_THRESHOLD:
            return "tool_bound"
        busy = (inflight > 0 or unfin > 0) and not (ro_idle is not None and ro_idle >= 0.5 and inflight == 0)
        return "rollout" if (busy or ro_slow) else "none"
    return "train" if (t_tr > t_sup * _BOTTLENECK_RATIO and ready >= g_u) else "none"


def check_target_batch_constraints(
    topo: AllocationTopology, target_tr: int, *, dispatch_metadata: Mapping[str, Any] | None = None
) -> tuple[bool, str | None]:
    """Side-effect-free batch constraint check matching ``PPOTrainer._balanced_batches``."""
    if not (_is_pos_int(target_tr) and _is_pos_int(topo.shard_group_size) and _is_pos_int(topo.ulysses_sp_size)):
        return False, "batch_divisibility_violation"
    ws = target_tr * topo.shard_group_size
    if ws % topo.ulysses_sp_size != 0:
        return False, "batch_divisibility_violation"
    dp = ws // topo.ulysses_sp_size
    gs = (
        dispatch_metadata["force_group_size"]
        if (dispatch_metadata and "force_group_size" in dispatch_metadata)
        else topo.force_group_size
    )
    rows = topo.ppo_mini_batch_size * topo.rollout_n
    if dp < 1 or type(gs) is not int or gs < 1 or rows < 1 or rows % gs != 0:
        return False, "batch_divisibility_violation"
    micro = None if topo.use_dynamic_bsz else topo.micro_batch_size_per_gpu
    if not topo.use_dynamic_bsz and (micro is None or micro < 1):
        return False, "batch_divisibility_violation"
    g_mult = dp * gs
    r_mult = g_mult * (micro or 1) * max(1, topo.vpp_divisor)
    if topo.mini_batch_mode == "fixed_trajectory":
        f_mult = g_mult if micro is None else r_mult
        if rows % f_mult != 0 or rows < r_mult or (topo.shuffle and gs > 1):
            return False, "batch_divisibility_violation"
    return True, None


def _replica_bounds(topo: AllocationTopology, cfg: ElasticityConfig) -> tuple[int, int, int, int]:
    s, r = topo.shard_group_size, topo.rollout_replica_size
    min_tr, min_ro = max(1, cfg.min_train_replicas), max(1, cfg.min_rollout_replicas)
    max_tr = (
        cfg.max_train_replicas if cfg.max_train_replicas is not None else max(1, (topo.total_devices - min_ro * r) // s)
    )
    max_ro = (
        cfg.max_rollout_replicas
        if cfg.max_rollout_replicas is not None
        else max(1, (topo.total_devices - min_tr * s) // r)
    )
    return min_tr, max_tr, min_ro, max_ro


def _donor_phys_ids(devices: tuple[DeviceAssignment, ...], moved: set[int]) -> tuple[tuple[int, int, str | None], ...]:
    return tuple(
        sorted(
            (d.device_id, d.replica_id, d.physical_id)
            for d in devices
            if d.device_id in moved and d.replica_id is not None
        )
    )


def _restrictions(topo: AllocationTopology, cfg: ElasticityConfig) -> tuple[set[int] | None, set[int]]:
    t_el = set(topo.eligible_device_ids) if topo.eligible_device_ids is not None else None
    c_el = set(cfg.eligible_devices) if cfg.eligible_devices is not None else None
    elig = t_el if c_el is None else (c_el if t_el is None else t_el & c_el)
    prot = (
        set(topo.protected_device_ids) | set(cfg.protected_devices) | {d.device_id for d in topo.devices if d.protected}
    )
    return elig, prot


def _validate_topology_shape(topo: AllocationTopology) -> tuple[bool, str | None]:
    vals = (
        topo.total_devices,
        topo.shard_group_size,
        topo.rollout_replica_size,
        topo.train_replicas,
        topo.rollout_replicas,
    )
    if not all(_is_pos_int(v) for v in vals):
        return False, "invalid_device_mapping"
    exp = topo.train_replicas * topo.shard_group_size + topo.rollout_replicas * topo.rollout_replica_size
    return (True, None) if exp == topo.total_devices else (False, "invalid_device_mapping")


def _phys_base(phys_id: str) -> str:
    sep = phys_id.rfind(":actor=")
    return phys_id[:sep] if sep != -1 else phys_id


def _check_rank_entries(
    entries: Any, exp_tot: int, val_ok: Any, err: str, *, require_full: bool = False
) -> tuple[bool, str | None, set[int], dict[int, Any]]:
    seen: dict[int, Any] = {}
    for rid, val in entries:
        if not _is_nn_int(rid) or rid in seen or not val_ok(val):
            return False, err, set(), {}
        seen[rid] = val
    if len(seen) > exp_tot or (require_full and len(seen) != exp_tot):
        return False, err, set(), {}
    return True, None, set(seen), seen


def _validate_device_map(snap: ElasticitySnapshot) -> tuple[bool, str | None]:
    topo, ro = snap.topology, snap.rollout
    if topo.placement_invalid or ro.placement_invalid or not _valid_ns(topo.device_namespace):
        return False, "invalid_device_mapping"
    ok, reason = _validate_topology_shape(topo)
    if not ok:
        return False, reason
    if topo.membership_identity and (
        not topo.devices or topo.membership_identity != derive_devices_membership_identity(topo.devices)
    ):
        return False, "invalid_device_mapping"
    if not topo.devices:
        return False, "unavailable_device_mapping"
    seen_ids, tr_r, ro_r, toks, aids, non_canon = set(), {}, {}, {}, set(), False
    for d in topo.devices:
        if not _is_nn_int(d.device_id) or d.device_id >= topo.total_devices or d.device_id in seen_ids:
            return False, "invalid_device_mapping"
        seen_ids.add(d.device_id)
        if d.owner == "unknown":
            return False, "unhealthy_or_unknown_device"
        if not _is_nn_int(d.replica_id) or d.owner not in ("train", "rollout"):
            return False, "invalid_device_mapping"
        (tr_r if d.owner == "train" else ro_r).setdefault(d.replica_id, []).append(d)
        if d.physical_id is not None:
            if type(d.physical_id) is not str or not d.physical_id.strip():
                return False, "invalid_device_mapping"
            if ":actor=" in d.physical_id or d.physical_id.startswith(("pg_bundle:", "accel:")):
                p_ok, p_tok, p_inc = parse_physical_placement_id(d.physical_id)
                if not p_ok or p_tok is None or (p_inc is not None and p_inc[0] in aids):
                    return False, "invalid_device_mapping"
                toks[d.device_id] = p_tok
                if p_inc is not None:
                    aids.add(p_inc[0])
            else:
                non_canon = True
    if (
        len(topo.devices) != topo.total_devices
        or len(tr_r) != topo.train_replicas
        or len(ro_r) != topo.rollout_replicas
    ):
        return False, "invalid_device_mapping"
    if any(len(v) != topo.shard_group_size for v in tr_r.values()) or any(
        len(v) != topo.rollout_replica_size for v in ro_r.values()
    ):
        return False, "invalid_device_mapping"
    if topo.device_namespace == "opaque_ray":
        if ro.replica_devices or non_canon or len(toks) != topo.total_devices:
            return False, "invalid_device_mapping"
        ns_ok, dns, t2i = derive_ray_device_namespace_and_ids(
            tuple(toks[d.device_id] for d in topo.devices), topo.total_devices
        )
        if not ns_ok or dns != "opaque_ray" or any(d.device_id != t2i[toks[d.device_id]] for d in topo.devices):
            return False, "invalid_device_mapping"
    elif toks:
        if len(toks) == topo.total_devices:
            ns_ok, dns, t2i = derive_ray_device_namespace_and_ids(
                tuple(toks[d.device_id] for d in topo.devices), topo.total_devices
            )
            if not ns_ok or dns != "int_device_id" or any(d.device_id != t2i[toks[d.device_id]] for d in topo.devices):
                return False, "invalid_device_mapping"
        else:
            vals = list(toks.values())
            if (
                len(set(vals)) != len(vals)
                or any(t[0] != "accel" or t[2][0] != 0 for t in vals)
                or len({t[1] for t in vals}) != 1
            ):
                return False, "invalid_device_mapping"
            if any(int(t[2][1]) != did for did, t in toks.items()):
                return False, "invalid_device_mapping"
    if ro.total_replicas is not None and (
        not _is_nn_int(ro.total_replicas) or ro.total_replicas != topo.rollout_replicas
    ):
        return False, "invalid_device_mapping"
    if ro.replica_ids and (
        any(not _is_nn_int(r) for r in ro.replica_ids)
        or len(set(ro.replica_ids)) != len(ro.replica_ids)
        or set(ro_r) != set(ro.replica_ids)
    ):
        return False, "invalid_device_mapping"
    if ro.replica_world_sizes and (
        len(ro.replica_world_sizes) != topo.rollout_replicas
        or any(not _is_pos_int(w) or w != topo.rollout_replica_size for w in ro.replica_world_sizes)
    ):
        return False, "invalid_device_mapping"
    if ro.replica_devices:
        ok, _, rset, rmap = _check_rank_entries(
            ro.replica_devices,
            topo.rollout_replicas,
            lambda ds: all(_is_nn_int(d) for d in ds) and len(ds) == len(set(ds)),
            "invalid_device_mapping",
            require_full=True,
        )
        if not ok or rset != set(ro_r) or any(set(ds) != {d.device_id for d in ro_r[r]} for r, ds in rmap.items()):
            return False, "invalid_device_mapping"
    if ro.inflight_by_replica:
        ok, _, rset, _ = _check_rank_entries(
            ro.inflight_by_replica, topo.rollout_replicas, _is_nn_int, "invalid_device_mapping"
        )
        if not ok or not rset.issubset(ro_r):
            return False, "invalid_device_mapping"
    return True, None


def _validate_replica_placements(
    snap: ElasticitySnapshot, ro_r: dict[int, list[DeviceAssignment]]
) -> tuple[bool, set[int], dict[int, list[tuple[Any, ...]]]]:
    topo, ro = snap.topology, snap.rollout
    if not _valid_ns(topo.device_namespace):
        return False, set(), {}
    if not ro.replica_placements:
        return True, set(), {}
    if len(ro.replica_placements) != topo.rollout_replicas:
        return False, set(), {}
    seen_r, seen_t, kinds, out = set(), set(), set(), {}
    for item in ro.replica_placements:
        if not isinstance(item, list | tuple) or len(item) != 2:
            return False, set(), {}
        rid, toks = item[0], item[1]
        if (
            not _is_nn_int(rid)
            or rid in seen_r
            or not isinstance(toks, list | tuple)
            or len(toks) != topo.rollout_replica_size
        ):
            return False, set(), {}
        seen_r.add(rid)
        plist = []
        for tok in toks:
            ok, p = is_valid_placement_token(tok)
            if not ok or p is None or p in seen_t:
                return False, set(), {}
            seen_t.add(p)
            kinds.add(p[0])
            plist.append(p)
        out[rid] = plist
    if len(kinds) != 1:
        return False, set(), {}
    if ro_r:
        if set(out) != set(ro_r):
            return False, set(), {}
        all_t = [t for ts in out.values() for t in ts]
        if (
            next(iter(kinds)) == "accel"
            and topo.device_namespace != "opaque_ray"
            and len({t[1] for t in all_t}) == 1
            and all(t[2][0] == 0 for t in all_t)
        ):
            if any({int(t[2][1]) for t in ts} != {d.device_id for d in ro_r[r]} for r, ts in out.items()):
                return False, set(), {}
        if any(d.physical_id is not None for d in topo.devices):
            ro_bases: set[str] = set()
            for r, ts in out.items():
                obs = set()
                for d in ro_r[r]:
                    if type(d.physical_id) is not str or not d.physical_id.strip():
                        return False, set(), {}
                    b = _phys_base(d.physical_id)
                    if b in obs:
                        return False, set(), {}
                    obs.add(b)
                if obs != {format_physical_placement_id(t) for t in ts}:
                    return False, set(), {}
                ro_bases.update(obs)
            tr_bases: set[str] = set()
            for d in topo.devices:
                if d.owner == "train":
                    if type(d.physical_id) is not str or not d.physical_id.strip():
                        return False, set(), {}
                    b = _phys_base(d.physical_id)
                    if b in tr_bases or b in ro_bases:
                        return False, set(), {}
                    tr_bases.add(b)
    return True, seen_r, out


def _validate_rollout_telemetry(snap: ElasticitySnapshot) -> tuple[bool, str | None]:
    topo, ro = snap.topology, snap.rollout
    if topo.placement_invalid or ro.placement_invalid or not _valid_ns(topo.device_namespace):
        return False, "invalid_device_mapping"
    ok, reason = _validate_topology_shape(topo)
    if not ok:
        return False, reason
    if topo.membership_identity and (
        not topo.devices or topo.membership_identity != derive_devices_membership_identity(topo.devices)
    ):
        return False, "invalid_device_mapping"
    if ro.total_replicas is not None and (
        not _is_nn_int(ro.total_replicas) or ro.total_replicas != topo.rollout_replicas
    ):
        return False, "invalid_device_mapping"
    exp_tot, ro_r, map_h, complete, partial = topo.rollout_replicas, {}, {}, [], []
    if topo.devices:
        ok, reason = _validate_device_map(snap)
        if not ok:
            return False, reason
        for d in topo.devices:
            if d.owner == "rollout" and d.replica_id is not None:
                ro_r.setdefault(d.replica_id, []).append(d)
        map_h = {r: all(d.healthy for d in ds) for r, ds in ro_r.items()}
        complete.append(("topology.devices", set(ro_r)))
    if ro.replica_ids:
        if (
            any(not _is_nn_int(r) for r in ro.replica_ids)
            or len(set(ro.replica_ids)) != len(ro.replica_ids)
            or len(ro.replica_ids) != exp_tot
        ):
            return False, "invalid_device_mapping"
        complete.append(("replica_ids", set(ro.replica_ids)))
    if ro.replica_world_sizes and (
        len(ro.replica_world_sizes) != exp_tot
        or any(not _is_pos_int(w) or w != topo.rollout_replica_size for w in ro.replica_world_sizes)
    ):
        return False, "invalid_device_mapping"
    if ro.replica_devices:
        ok, _, rset, rmap = _check_rank_entries(
            ro.replica_devices,
            exp_tot,
            lambda ds: len(ds) == len(set(ds)) and all(_is_nn_int(d) and d < topo.total_devices for d in ds),
            "invalid_device_mapping",
            require_full=True,
        )
        all_d = [d for ds in rmap.values() for d in ds]
        if not ok or len(all_d) != len(set(all_d)):
            return False, "invalid_device_mapping"
        complete.append(("replica_devices", rset))
    rp_ok, rp_ranks, parsed_rp = _validate_replica_placements(snap, ro_r)
    if not rp_ok:
        return False, "invalid_device_mapping"
    if rp_ranks:
        complete.append(("replica_placements", rp_ranks))
    if ro.replica_bundle_resources:
        seen_b, specs = set(), set()
        for item in ro.replica_bundle_resources:
            if (
                not isinstance(item, list | tuple)
                or len(item) != 2
                or not _is_nn_int(item[0])
                or item[0] in seen_b
                or not isinstance(item[1], list | tuple)
                or not item[1]
            ):
                return False, "invalid_device_mapping"
            norm = []
            for kv in item[1]:
                if (
                    not isinstance(kv, list | tuple)
                    or len(kv) != 2
                    or not isinstance(kv[0], str)
                    or not kv[0].strip()
                    or not _is_valid_number(kv[1], allow_zero=False)
                ):
                    return False, "invalid_device_mapping"
                norm.append((kv[0], float(kv[1])))
            specs.add(tuple(sorted(norm)))
            seen_b.add(item[0])
        if len(seen_b) != exp_tot or len(specs) != 1:
            return False, "invalid_device_mapping"
        complete.append(("replica_bundle_resources", seen_b))
    for name, entries, val_fn, err, full in (
        ("replica_health", ro.replica_health, lambda v: isinstance(v, bool), "inconsistent_rollout_health", False),
        ("replica_active", ro.replica_active, lambda v: isinstance(v, bool), "inconsistent_rollout_activity", True),
        ("inflight_by_replica", ro.inflight_by_replica, _is_nn_int, "inconsistent_rollout_activity", False),
        ("replica_capacities", ro.replica_capacities, _is_pos_int, "inconsistent_rollout_activity", False),
    ):
        if not entries:
            continue
        ok, err_r, rset, rmap = _check_rank_entries(entries, exp_tot, val_fn, err, require_full=full)
        if not ok:
            return False, err_r
        if name == "replica_health" and topo.devices and any(map_h.get(r) != h for r, h in rmap.items()):
            return False, "inconsistent_rollout_health"
        if (
            name == "replica_active"
            and ro.active_replicas is not None
            and _is_nn_int(ro.active_replicas)
            and sum(rmap.values()) != ro.active_replicas
        ):
            return False, "inconsistent_rollout_activity"
        if (
            name == "inflight_by_replica"
            and ro.total_inflight_requests is not None
            and _is_nn_int(ro.total_inflight_requests)
        ):
            s_inf = sum(rmap.values())
            if (len(rset) == exp_tot and s_inf != ro.total_inflight_requests) or s_inf > ro.total_inflight_requests:
                return False, "inconsistent_rollout_activity"
        (complete if len(rset) == exp_tot else partial).append((name, rset))
    if ro.replica_actor_incarnations:
        seen_ir, seen_a = set(), set()
        for item in ro.replica_actor_incarnations:
            if not isinstance(item, list | tuple) or len(item) != 2:
                return False, "invalid_device_mapping"
            rid, incs = item[0], item[1]
            if (
                not _is_nn_int(rid)
                or rid in seen_ir
                or not isinstance(incs, list | tuple)
                or len(incs) != topo.rollout_replica_size
            ):
                return False, "invalid_device_mapping"
            for inc in incs:
                bad = (
                    not isinstance(inc, list | tuple)
                    or len(inc) != 4
                    or not isinstance(inc[0], str)
                    or not inc[0].strip()
                )
                if (
                    bad
                    or not _is_nn_int(inc[1])
                    or not _is_pos_int(inc[2])
                    or not _is_nn_int(inc[3])
                    or inc[0] in seen_a
                ):
                    return False, "invalid_device_mapping"
                seen_a.add(inc[0])
            seen_ir.add(rid)
        if len(seen_ir) > exp_tot:
            return False, "invalid_device_mapping"
        (complete if len(seen_ir) == exp_tot else partial).append(("replica_actor_incarnations", seen_ir))
        if topo.devices:
            tr_aids = set()
            for d in topo.devices:
                if d.owner == "train" and type(d.physical_id) is str and ":actor=" in d.physical_id:
                    pok, _, pinc = parse_physical_placement_id(d.physical_id)
                    if not pok or pinc is None:
                        return False, "invalid_device_mapping"
                    tr_aids.add(pinc[0])
            if not seen_a.isdisjoint(tr_aids):
                return False, "invalid_device_mapping"
            for rid, incs in ro.replica_actor_incarnations:
                rdevs = ro_r.get(rid)
                if rdevs is None:
                    return False, "invalid_device_mapping"
                if any(d.physical_id is not None for d in rdevs) or topo.device_namespace == "opaque_ray":
                    pairs = []
                    for d in rdevs:
                        pok, ptok, pinc = parse_physical_placement_id(d.physical_id)
                        if not pok or ptok is None or pinc is None:
                            return False, "invalid_device_mapping"
                        pairs.append((ptok, pinc))
                    inc_set = {tuple(x) for x in incs}
                    if {p[1] for p in pairs} != inc_set or (
                        rid in parsed_rp
                        and set(pairs) != set(zip(parsed_rp[rid], (tuple(x) for x in incs), strict=True))
                    ):
                        return False, "invalid_device_mapping"
    if complete:
        canon = complete[0][1]
        for name, rset in complete[1:]:
            if rset != canon:
                return False, (
                    "inconsistent_rollout_health"
                    if name == "replica_health"
                    else (
                        "inconsistent_rollout_activity"
                        if name in ("replica_active", "inflight_by_replica")
                        else "invalid_device_mapping"
                    )
                )
        for name, rset in partial:
            if not rset.issubset(canon):
                return False, ("inconsistent_rollout_health" if name == "replica_health" else "invalid_device_mapping")
    elif partial and len(set().union(*(r for _, r in partial))) > exp_tot:
        return False, "inconsistent_rollout_activity"
    return True, None


def _check_step_switch_overlap(snap: ElasticitySnapshot, cfg: ElasticityConfig) -> tuple[bool, str | None]:
    if not snap.topology.hybrid_switch_enabled:
        return True, None
    ok, reason = _validate_device_map(snap)
    if not ok:
        return False, reason
    elig, prot = _restrictions(snap.topology, cfg)
    elastic = ({d.device_id for d in snap.topology.devices} if elig is None else elig) - prot
    return (
        (False, "step_switch_device_overlap")
        if ({d.device_id for d in snap.topology.devices if d.owner == "train"} & elastic)
        else (True, None)
    )


def _check_surviving_rollout_capacity(
    snap: ElasticitySnapshot,
    cfg: ElasticityConfig,
    donors: tuple[int, ...],
    min_ro: int,
    *,
    t_supply_curr: float | None = None,
    is_measured_supply: bool = False,
) -> tuple[bool, str | None]:
    ok, reason = _validate_rollout_telemetry(snap)
    if not ok:
        return False, reason
    ro, topo, donor_set = snap.rollout, snap.topology, set(donors)
    total_ro, active_cnt = int(ro.total_replicas or 0), int(ro.active_replicas or 0)
    if total_ro != topo.rollout_replicas:
        return False, "invalid_device_mapping"
    if total_ro - len(donor_set) < min_ro:
        return False, "insufficient_rollout_capacity"
    h_map, ro_r = dict(ro.replica_health), {}
    for d in topo.devices:
        if d.owner == "rollout" and d.replica_id is not None:
            ro_r.setdefault(d.replica_id, []).append(d)
    if ro_r:
        all_ids = set(ro_r)
    elif ro.replica_ids:
        all_ids = set(ro.replica_ids)
    elif ro.replica_active:
        all_ids = {r for r, _ in ro.replica_active}
    elif len(ro.replica_capacities) == total_ro:
        all_ids = {r for r, _ in ro.replica_capacities}
    elif len(ro.inflight_by_replica) == total_ro:
        all_ids = {r for r, _ in ro.inflight_by_replica}
    else:
        all_ids = set()
    healthy = {r for r in all_ids if all(d.healthy for d in ro_r.get(r, ())) and h_map.get(r, True)}
    if ro.replica_active:
        active_ids = {r for r, is_act in ro.replica_active if is_act}
        curr_usable_ids = active_ids & healthy if all_ids else active_ids
        surviving_usable_ids = curr_usable_ids - donor_set
        curr_n, surv_n = len(curr_usable_ids), len(surviving_usable_ids)
    elif all_ids:
        inactive = max(0, total_ro - active_cnt)
        surv_h = healthy - donor_set
        curr_n = min(active_cnt, len(healthy))
        surv_n = min(max(0, active_cnt - len(donor_set)), max(0, len(surv_h) - inactive))
        surviving_usable_ids = surv_h if active_cnt == total_ro else set()
    else:
        curr_n, surv_n, surviving_usable_ids = active_cnt, max(0, active_cnt - len(donor_set)), set()
    reserve = cfg.min_rollout_headroom_ratio
    if surv_n < min_ro or surv_n <= 0 or not (0.0 <= reserve < 1.0):
        return False, "insufficient_rollout_capacity"
    inflight, cap_map, dflt_cap = (
        int(ro.total_inflight_requests or 0),
        dict(ro.replica_capacities),
        ro.max_concurrent_requests_per_replica,
    )
    if cap_map or (dflt_cap is not None and dflt_cap > 0):
        if surviving_usable_ids:
            caps = [cap_map.get(r, dflt_cap) for r in surviving_usable_ids]
            surv_cap = 0 if any(c is None or c <= 0 for c in caps) else sum(int(c) for c in caps if c is not None)
        elif all_ids and cap_map:
            caps = [cap_map.get(r, dflt_cap) for r in (healthy - donor_set)]
            if any(c is None or c <= 0 for c in caps):
                return False, "insufficient_rollout_capacity"
            surv_cap = sum(sorted(int(c) for c in caps if c is not None)[:surv_n])
        else:
            surv_cap = surv_n * int(dflt_cap) if (dflt_cap is not None and dflt_cap > 0) else 0
        return (
            (False, "insufficient_rollout_capacity")
            if (surv_cap <= 0 or inflight > surv_cap * (1.0 - reserve))
            else (True, None)
        )
    if curr_n <= 0:
        return False, "insufficient_rollout_capacity"
    if ro.rollouter_idle_ratio is not None:
        proj = max(0.0, min(1.0, 1.0 - float(ro.rollouter_idle_ratio))) * (curr_n / surv_n)
        return (False, "insufficient_rollout_capacity") if proj > 1.0 - reserve else (True, None)
    dl = snap.dataloader
    if inflight > 0:
        budget = (
            dl.watermark_sessions
            if (dl.watermark_sessions and dl.watermark_sessions > 0)
            else (
                dl.max_outstanding_groups * max(1, topo.rollout_n)
                if (dl.max_outstanding_groups and dl.max_outstanding_groups > 0)
                else (dl.unfinished_sessions if (dl.unfinished_sessions and dl.unfinished_sessions > 0) else None)
            )
        )
        if budget is None:
            return False, "insufficient_supply_evidence"
        if inflight > budget * (surv_n / curr_n) * (1.0 - reserve):
            return False, "insufficient_rollout_capacity"
    if (
        not is_measured_supply
        or t_supply_curr is None
        or t_supply_curr <= 0.0
        or snap.trainer.update_duration_seconds is None
        or topo.train_replicas < 1
    ):
        return False, "insufficient_supply_evidence"
    g_u, p_step = max(1, topo.ppo_mini_batch_size), max(1, topo.parameter_sync_step)
    horizon = (
        cfg.horizon_updates
        if snap.trainer.remaining_updates is None
        else min(cfg.horizon_updates, max(1, snap.trainer.remaining_updates))
    )
    t_tr_tgt = float(snap.trainer.update_duration_seconds) / (
        ((topo.train_replicas + 1) / topo.train_replicas) * cfg.scaling_efficiency
    )
    t_sup_res = t_supply_curr * (curr_n / surv_n) / (1.0 - reserve)
    h_time = horizon * t_tr_tgt + (horizon // p_step) * float(snap.trainer.weight_sync_seconds or 0.0)
    return (
        (False, "insufficient_rollout_capacity")
        if (float(dl.sampleable_groups or 0) + h_time * g_u / t_sup_res < horizon * g_u)
        else (True, None)
    )


def _select_donor_devices(
    snap: ElasticitySnapshot, cfg: ElasticityConfig, direction: ResizeDirection, delta_ro: int
) -> tuple[tuple[int, ...], tuple[int, ...], list[str]]:
    topo = snap.topology
    ok, reason = _validate_device_map(snap)
    if not ok:
        return (), (), ([reason] if reason else [])
    elig, prot = _restrictions(topo, cfg)
    by_key: dict[tuple[str, int], list[DeviceAssignment]] = {}
    for d in topo.devices:
        if d.owner != "unknown" and d.replica_id is not None:
            by_key.setdefault((d.owner, d.replica_id), []).append(d)
    is_el = (
        lambda d: d.healthy and not d.protected and d.device_id not in prot and (elig is None or d.device_id in elig)
    )  # noqa: E731
    err = (
        ["unhealthy_or_unknown_device", "protected_or_ineligible_devices"]
        if any(not d.healthy or d.owner == "unknown" for d in topo.devices)
        else ["protected_or_ineligible_devices"]
    )
    if direction == "expand_train":
        inf_m = dict(snap.rollout.inflight_by_replica)
        grps = sorted(
            ((inf_m.get(r, 0), r), r, sorted(ds, key=lambda d: d.device_id))
            for (o, r), ds in by_key.items()
            if o == "rollout" and len(ds) == topo.rollout_replica_size and all(is_el(d) for d in ds)
        )
        if len(grps) < delta_ro:
            return (), (), err
        pick = grps[:delta_ro]
        return tuple(sorted(d.device_id for _, _, ds in pick for d in ds)), tuple(r for _, r, _ in pick), []
    grps_tr = sorted(
        (
            (r, sorted(ds, key=lambda d: d.device_id))
            for (o, r), ds in by_key.items()
            if o == "train" and len(ds) == topo.shard_group_size and all(is_el(d) for d in ds)
        ),
        key=lambda x: x[0],
        reverse=True,
    )
    return (tuple(d.device_id for d in grps_tr[0][1]), (grps_tr[0][0],), []) if grps_tr else ((), (), err)


def enumerate_candidate_allocations(
    snap: ElasticitySnapshot,
    cfg: ElasticityConfig,
    direction: ResizeDirection,
    *,
    t_supply_curr: float | None = None,
    is_measured_supply: bool = False,
) -> list[CandidateEvaluation]:
    topo = snap.topology
    ok, reason = _validate_topology_shape(topo)
    if not ok:
        return [CandidateEvaluation(direction, 1, 1, (), (), False, (reason or "invalid_device_mapping",))]
    s, r, c_tr, c_ro = topo.shard_group_size, topo.rollout_replica_size, topo.train_replicas, topo.rollout_replicas
    if topo.disaggregation_enabled:
        return [
            CandidateEvaluation(
                direction,
                c_tr + (1 if direction == "expand_train" else -1),
                c_ro,
                (),
                (),
                False,
                ("unsupported_layout",),
            )
        ]
    if c_tr < 1 or c_ro < 1:
        return [CandidateEvaluation(direction, max(1, c_tr), max(0, c_ro), (), (), False, ("invalid_replica_count",))]
    if s <= 0 or r <= 0 or s % r != 0:
        return [
            CandidateEvaluation(
                direction,
                c_tr + (1 if direction == "expand_train" else -1),
                c_ro,
                (),
                (),
                False,
                ("splits_rollout_replica",),
            )
        ]
    d_ro = s // r
    t_tr, t_ro = (c_tr + 1, c_ro - d_ro) if direction == "expand_train" else (c_tr - 1, c_ro + d_ro)
    min_tr, max_tr, min_ro, max_ro = _replica_bounds(topo, cfg)
    reasons = []
    if not (min_tr <= t_tr <= max_tr):
        reasons.append("train_replica_bounds")
    if not (min_ro <= t_ro <= max_ro):
        reasons.append("insufficient_rollout_capacity" if direction == "expand_train" else "rollout_bounds")
    b_ok, b_r = check_target_batch_constraints(topo, t_tr)
    if not b_ok and b_r:
        reasons.append(b_r)
    moved, donors, d_r = _select_donor_devices(snap, cfg, direction, d_ro)
    reasons.extend(d_r)
    if direction == "expand_train":
        if donors:
            c_ok, c_r = _check_surviving_rollout_capacity(
                snap, cfg, donors, min_ro, t_supply_curr=t_supply_curr, is_measured_supply=is_measured_supply
            )
            if not c_ok and c_r:
                reasons.append(c_r)
        elif int(snap.rollout.active_replicas or 0) - d_ro < min_ro:
            reasons.append("insufficient_rollout_capacity")
    uniq = tuple(dict.fromkeys(reasons))
    return [CandidateEvaluation(direction, t_tr, t_ro, moved, donors, not uniq, uniq)]


def _supply_with_startup(dt: float, g_u: int, t_since: float, d_start: float, t_pre: float, t_post: float) -> float:
    if dt <= 0.0:
        return 0.0
    if d_start <= 0.0 or t_since >= d_start:
        return dt * g_u / t_post
    pre = min(dt, d_start - t_since)
    return pre * g_u / t_pre + max(0.0, dt - pre) * g_u / t_post


def _wait_with_startup(need: float, g_u: int, t_since: float, d_start: float, t_pre: float, t_post: float) -> float:
    if need <= 0.0:
        return 0.0
    if d_start <= 0.0 or t_since >= d_start:
        return need * (t_post / g_u)
    rem = d_start - t_since
    sup = rem * g_u / t_pre
    return need * (t_pre / g_u) if sup >= need else rem + (need - sup) * (t_post / g_u)


def _simulate_equal_work_seconds(
    *,
    horizon_updates: int,
    parameter_sync_step: int,
    mini_batch_groups: int,
    initial_buffer: float,
    buffer_cap: float,
    t_train_pre: float,
    t_supply_pre: float,
    t_train_post: float,
    t_supply_post: float,
    t_sync: float,
    switch_at_update: int | None,
    unoverlapped_drain: float = 0.0,
    pause_seconds: float = 0.0,
    startup_seconds: float = 0.0,
    supply_during_pause: bool = True,
    early_clear_after_updates: int | None = None,
    cleared_update_seconds: float | None = None,
) -> float:
    t, buf, g_u, p_step = (
        0.0,
        min(buffer_cap, float(initial_buffer)),
        max(1, mini_batch_groups),
        max(1, parameter_sync_step),
    )
    switched, t_since, cleared = False, 0.0, False
    for u in range(horizon_updates):
        if early_clear_after_updates is not None and not cleared and u >= early_clear_after_updates:
            cleared, switched = True, False
        if not cleared and switch_at_update is not None and not switched and u == switch_at_update:
            switched, t_since = True, 0.0
            dt_tr = unoverlapped_drain + pause_seconds
            t += dt_tr
            if supply_during_pause:
                buf = min(buffer_cap, buf + dt_tr * g_u / t_supply_pre)
        if cleared and cleared_update_seconds is not None:
            tr_d, sp_pre, sp_post, d_st = cleared_update_seconds, cleared_update_seconds, cleared_update_seconds, 0.0
        elif switched:
            tr_d, sp_pre, sp_post, d_st = t_train_post, t_supply_pre, t_supply_post, startup_seconds
        else:
            tr_d, sp_pre, sp_post, d_st = t_train_pre, t_supply_pre, t_supply_pre, 0.0
        if buf < g_u:
            need = g_u - buf
            if switched and not cleared:
                dw = _wait_with_startup(need, g_u, t_since, d_st, sp_pre, sp_post)
                t_since += dw
            else:
                dw = need * (sp_post / g_u)
            t, buf = t + dw, float(g_u)
        buf, t = buf - g_u, t + tr_d
        if switched and not cleared:
            buf = min(buffer_cap, buf + _supply_with_startup(tr_d, g_u, t_since, d_st, sp_pre, sp_post))
            t_since += tr_d
        else:
            buf = min(buffer_cap, buf + tr_d * g_u / sp_post)
        if (u + 1) % p_step == 0:
            t += t_sync
            if switched and not cleared:
                buf = min(buffer_cap, buf + _supply_with_startup(t_sync, g_u, t_since, d_st, sp_pre, sp_post))
                t_since += t_sync
            else:
                buf = min(buffer_cap, buf + t_sync * g_u / sp_post)
    return t


def _handoff_priors(
    direction: ResizeDirection, hist: ElasticityHistory, cfg: ElasticityConfig
) -> tuple[float, float, float, float]:
    m = hist.latest_handoff_costs(direction)
    if m is not None:
        d = max(0.0, m.drain_seconds)
        return d, max(0.0, m.pause_seconds), max(0.0, m.startup_seconds), min(d, max(0.0, m.overlap_credit_seconds))
    if direction == "expand_train":
        d = cfg.default_drain_seconds
        return d, cfg.default_expand_pause_seconds, 0.0, d * cfg.default_overlap_credit_ratio
    return 0.0, cfg.default_shrink_pause_seconds, cfg.default_rollout_startup_seconds, 0.0


def _evaluate_candidate(
    cand: CandidateEvaluation,
    *,
    snapshot: ElasticitySnapshot,
    history: ElasticityHistory,
    config: ElasticityConfig,
    t_train_curr: float,
    t_supply_curr: float,
    t_sync: float,
    tool_wait_discount_factor: float,
) -> CandidateEvaluation:
    if not cand.feasible:
        return cand
    topo = snapshot.topology
    g_u, p_step = max(1, topo.ppo_mini_batch_size), max(1, topo.parameter_sync_step)
    b0 = float(snapshot.dataloader.sampleable_groups or 0)
    bcap = (
        float(snapshot.dataloader.max_outstanding_groups)
        if snapshot.dataloader.max_outstanding_groups is not None
        else math.inf
    )
    rem = snapshot.trainer.remaining_updates
    horizon = config.horizon_updates if rem is None else min(config.horizon_updates, max(0, rem))
    if horizon <= 0:
        return replace(cand, approved=False, approval_reason="insufficient_horizon")
    c_tr, c_ro, t_tr, t_ro, direction = (
        topo.train_replicas,
        topo.rollout_replicas,
        cand.target_train_replicas,
        cand.target_rollout_replicas,
        cand.direction,
    )
    if min(c_tr, c_ro, t_tr, t_ro) <= 0:
        return replace(
            cand,
            feasible=False,
            rejection_reasons=("invalid_replica_count",),
            approved=False,
            approval_reason="invalid_replica_count",
        )
    obs = history.get_allocation_observation(t_tr, t_ro)
    untried = (obs.observation_count if obs is not None else 0) < config.min_observations_for_steady_state
    drain_s, pause_s, start_s, ov_cap = _handoff_priors(direction, history, config)
    _, sb_pause, _, _ = _handoff_priors(
        "shrink_train" if direction == "expand_train" else "expand_train", history, config
    )
    if obs is not None and obs.mean_update_duration_seconds is not None:
        t_tr_f = obs.mean_update_duration_seconds
    else:
        t_tr_f = (
            (t_train_curr / ((t_tr / c_tr) * config.scaling_efficiency))
            if direction == "expand_train"
            else (t_train_curr * (c_tr / t_tr) / config.scaling_efficiency)
        )
    if obs is not None and obs.mean_supply_time_per_update_seconds is not None:
        t_sup_f = obs.mean_supply_time_per_update_seconds
    else:
        eff_ro = c_ro + (t_ro - c_ro) * tool_wait_discount_factor
        t_sup_f = (
            (t_supply_curr * (c_ro / t_ro))
            if direction == "expand_train"
            else (t_supply_curr * (c_ro / max(1e-6, eff_ro)))
        )
    if not untried:
        t_tr_lg, t_sup_lg, sup_pause_lg = t_tr_f * _TRIED_NOISE_FACTOR, t_sup_f * _TRIED_NOISE_FACTOR, True
    elif direction == "expand_train":
        t_tr_lg = (
            t_train_curr / (1.0 + config.low_gain_scale_factor * (t_tr / c_tr - 1.0))
        ) * config.low_gain_overhead_factor
        t_sup_lg, sup_pause_lg = t_supply_curr * (c_ro / t_ro) * config.low_gain_donor_penalty, False
    else:
        t_sup_lg = (
            t_supply_curr / (1.0 + config.low_gain_scale_factor * tool_wait_discount_factor * (t_ro / c_ro - 1.0))
        ) * config.low_gain_overhead_factor
        t_tr_lg, sup_pause_lg = t_train_curr * (c_tr / t_tr) * config.low_gain_donor_penalty, False

    def _sim(**kw: Any) -> float:
        args = dict(
            horizon_updates=horizon,
            parameter_sync_step=p_step,
            mini_batch_groups=g_u,
            initial_buffer=b0,
            buffer_cap=bcap,
            t_train_pre=t_train_curr,
            t_supply_pre=t_supply_curr,
            t_train_post=t_train_curr,
            t_supply_post=t_supply_curr,
            t_sync=t_sync,
            switch_at_update=None,
        )
        args.update(kw)
        return _simulate_equal_work_seconds(**args)

    t_curr, pre_cycle = _sim(), _sim(horizon_updates=min(p_step, horizon))
    req_margin = max(config.safety_margin_seconds, config.safety_margin_ratio * t_curr)
    h_early, cleared_s = max(1, round(horizon * config.early_clear_fraction)), min(t_train_curr, t_supply_curr)
    t_curr_ec = _sim(early_clear_after_updates=h_early, cleared_update_seconds=cleared_s)
    avail_imm = (
        float(snapshot.trainer.prepared_overlap_seconds)
        if _is_valid_number(snapshot.trainer.prepared_overlap_seconds)
        else 0.0
    )
    avail_def = avail_imm + pre_cycle

    def _build(opt: str, sw: int) -> tuple[ScenarioEstimate, ...]:
        if sw >= horizon:
            return ()
        credit_f = min(drain_s, ov_cap, avail_def if opt == "defer_one_cycle" else avail_imm)
        unoverlapped_f = max(0.0, drain_s - credit_f)
        credit_lg = 0.0 if untried else credit_f
        tp_f = _sim(
            t_train_post=t_tr_f,
            t_supply_post=t_sup_f,
            switch_at_update=sw,
            unoverlapped_drain=unoverlapped_f,
            pause_seconds=pause_s,
            startup_seconds=start_s,
        )
        sb_f = (
            sb_pause if (direction == "expand_train" and b0 + horizon * g_u * t_tr_f / t_sup_f < horizon * g_u) else 0.0
        )
        sv_f = t_curr - tp_f - sb_f
        tp_lg = _sim(
            t_train_post=t_tr_lg,
            t_supply_post=t_sup_lg,
            switch_at_update=sw,
            unoverlapped_drain=max(0.0, drain_s - credit_lg),
            pause_seconds=pause_s,
            startup_seconds=start_s,
            supply_during_pause=sup_pause_lg,
        )
        sv_lg = t_curr - tp_lg - sb_pause
        ec_sw = sw < h_early
        tp_ec = _sim(
            t_train_post=t_tr_f,
            t_supply_post=t_sup_f,
            switch_at_update=sw,
            unoverlapped_drain=(unoverlapped_f if ec_sw else 0.0),
            pause_seconds=(pause_s if ec_sw else 0.0),
            startup_seconds=(start_s if ec_sw else 0.0),
            early_clear_after_updates=h_early,
            cleared_update_seconds=cleared_s,
        )
        sb_ec = sb_pause if (ec_sw and h_early < horizon) else 0.0
        sv_ec = t_curr_ec - tp_ec - sb_ec
        return (
            ScenarioEstimate("forecast", opt, t_curr, tp_f, sb_f, credit_f, sv_f, sv_f >= req_margin),  # type: ignore[arg-type]
            ScenarioEstimate("low_gain", opt, t_curr, tp_lg, sb_pause, credit_lg, sv_lg, sv_lg >= req_margin),  # type: ignore[arg-type]
            ScenarioEstimate(
                "early_clear", opt, t_curr_ec, tp_ec, sb_ec, credit_f if ec_sw else 0.0, sv_ec, sv_ec >= req_margin
            ),  # type: ignore[arg-type]
        )

    sn_est, df_est = _build("switch_next_publication", 0), _build("defer_one_cycle", p_step)

    def _approve(ests: tuple[ScenarioEstimate, ...]) -> tuple[bool, bool, float, float, str]:
        if not ests:
            return False, False, 0.0, 0.0, "insufficient_horizon"
        fc, lg, ec = ests
        bud = (
            min(config.trial_budget_seconds, config.trial_budget_ratio * fc.expected_savings_seconds)
            if fc.expected_savings_seconds > 0
            else 0.0
        )
        loss = max(0.0, -lg.expected_savings_seconds, -ec.expected_savings_seconds)
        if not untried:
            return (
                (True, False, bud, loss, "approved_steady_state")
                if all(e.passes_margin for e in ests)
                else (False, False, bud, loss, "rejected_safety_margin")
            )
        if not fc.passes_margin:
            return False, False, bud, loss, "rejected_safety_margin"
        if history.sustained_pressure_steps < config.sustained_pressure_steps:
            return False, False, bud, loss, "rejected_insufficient_pressure"
        return (
            (True, True, bud, loss, "approved_trial_budget")
            if loss <= bud
            else (False, False, bud, loss, "rejected_trial_budget")
        )

    sn_r, df_r = _approve(sn_est), _approve(df_est)
    sn_fc = sn_est[0].expected_savings_seconds if sn_est else -math.inf
    df_fc = df_est[0].expected_savings_seconds if df_est else -math.inf
    if sn_r[0] and df_r[0]:
        sel, ch = ("defer_one_cycle", df_r) if df_fc > sn_fc else ("switch_next_publication", sn_r)
    elif sn_r[0]:
        sel, ch = "switch_next_publication", sn_r
    elif df_r[0]:
        sel, ch = "defer_one_cycle", df_r
    else:
        sel, ch = None, sn_r
    return replace(
        cand,
        is_untried=untried,
        is_trial=ch[1],
        selected_timing=sel,
        switch_next_estimates=sn_est,
        defer_one_cycle_estimates=df_est,
        required_margin_seconds=req_margin,
        trial_budget_seconds=ch[2],
        worst_case_loss_seconds=ch[3],
        approved=ch[0],
        approval_reason=ch[4],
    )  # type: ignore[arg-type]


def _validate_exact_donors(
    plan: AllocationPlan, snap: ElasticitySnapshot, cfg: ElasticityConfig, delta_ro: int
) -> list[str]:
    topo = snap.topology
    if topo.placement_invalid or snap.rollout.placement_invalid:
        return ["invalid_device_mapping"]
    if not topo.devices:
        return []
    ok, reason = _validate_device_map(snap)
    if not ok:
        return [reason or "invalid_device_mapping"]
    if not plan.moved_devices or not plan.donor_replica_ids:
        return ["moved_device_invalidated"]
    cancels: list[str] = []
    dev_map = {d.device_id: d for d in topo.devices}
    elig, prot = _restrictions(topo, cfg)
    owner = "rollout" if plan.direction == "expand_train" else "train"
    rep_sz = topo.rollout_replica_size if plan.direction == "expand_train" else topo.shard_group_size
    exp_n = delta_ro if plan.direction == "expand_train" else 1
    mset, dset = set(plan.moved_devices), set(plan.donor_replica_ids)
    if (
        len(mset) != len(plan.moved_devices)
        or len(dset) != len(plan.donor_replica_ids)
        or len(plan.donor_replica_ids) != exp_n
    ):
        cancels.append("moved_device_invalidated")
    else:
        for did in plan.moved_devices:
            d = dev_map.get(did)
            if (
                d is None
                or not d.healthy
                or d.owner != owner
                or d.protected
                or did in prot
                or (elig is not None and did not in elig)
                or d.replica_id not in dset
            ):
                cancels.append("moved_device_invalidated")
                break
        else:
            for rid in plan.donor_replica_ids:
                rdevs = {d.device_id for d in topo.devices if d.owner == owner and d.replica_id == rid}
                if len(rdevs) != rep_sz or not rdevs.issubset(mset):
                    cancels.append("moved_device_invalidated")
                    break
    if plan.expected_membership_identity and canonical_membership_identity(snap) != plan.expected_membership_identity:
        cancels.append("membership_identity_changed")
    if plan.donor_physical_identities and _donor_phys_ids(topo.devices, mset) != plan.donor_physical_identities:
        cancels.append("donor_identity_changed")
    return cancels


def decide(
    snapshot: ElasticitySnapshot, history: ElasticityHistory, config: ElasticityConfig, *, now: float | None = None
) -> ElasticityDecision:
    """Pure deterministic policy producing a keep/switch/defer recommendation."""
    if config.mode == "off":
        return ElasticityDecision(
            snapshot.observed_at,
            snapshot.allocation_generation,
            snapshot.weight_version,
            "keep",
            "elasticity_disabled",
            "none",
            telemetry_valid=False,
        )
    disc, miss_opt, used_opt = compute_tool_wait_discount(snapshot, config)
    is_stale, age = _check_staleness(snapshot, config, now)

    def _keep(
        reason: str,
        *,
        bn: BottleneckKind = "none",
        valid: bool = True,
        stale: bool = False,
        mc: tuple[str, ...] = (),
        cands: tuple[CandidateEvaluation, ...] = (),
    ) -> ElasticityDecision:
        return ElasticityDecision(
            snapshot.observed_at,
            snapshot.allocation_generation,
            snapshot.weight_version,
            "keep",
            reason,
            bn,
            disc,
            used_opt,
            mc,
            miss_opt,
            stale,
            age,
            valid,
            cands,
        )

    if is_stale:
        return _keep("stale_observation", valid=False, stale=True)
    if (
        snapshot.topology.placement_invalid
        or snapshot.rollout.placement_invalid
        or not _valid_ns(snapshot.topology.device_namespace)
    ):
        return _keep("invalid_device_mapping", valid=False)
    mc = _check_critical_metrics(snapshot)
    if mc:
        return _keep("missing_critical_metrics", valid=False, mc=mc)
    tr = snapshot.trainer
    if tr.checkpoint_in_progress or tr.validation_in_progress or tr.recovery_in_progress:
        return _keep("lifecycle_busy", valid=False)
    if snapshot.dataloader.input_exhausted is True:
        return _keep("input_exhausted", valid=False)
    if snapshot.topology.actor_strategy not in _SUPPORTED_ACTOR_STRATEGIES:
        return _keep("unsupported_backend", valid=False)
    if snapshot.topology.disaggregation_enabled:
        return _keep("unsupported_layout", valid=False)
    ok, reason = _validate_topology_shape(snapshot.topology)
    if not ok:
        return _keep(reason or "invalid_device_mapping", valid=False)
    if snapshot.topology.train_replicas < 1 or snapshot.topology.rollout_replicas < 1:
        return _keep("invalid_replica_count", valid=False)
    ok, reason = _validate_rollout_telemetry(snapshot)
    if not ok:
        return _keep(reason or "invalid_device_mapping", valid=False)
    ok, reason = _check_step_switch_overlap(snapshot, config)
    if not ok:
        return _keep(reason or "step_switch_device_overlap", valid=False)
    t_tr, t_sup, t_sync, is_meas = estimate_current_rates(snapshot, history)
    bn = detect_bottleneck(snapshot, t_tr, t_sup, disc)
    if bn in ("none", "tool_bound"):
        return _keep("balanced" if bn == "none" else "tool_wait_discounted", bn=bn)
    direction: ResizeDirection = "expand_train" if bn == "train" else "shrink_train"
    raw = enumerate_candidate_allocations(snapshot, config, direction, t_supply_curr=t_sup, is_measured_supply=is_meas)
    curr_key = (snapshot.allocation_generation, snapshot.topology.train_replicas, snapshot.topology.rollout_replicas)
    curr_mem = canonical_membership_identity(snapshot)
    eff_h = (
        history
        if (
            history.last_decision_step is not None
            and history.last_decision_step == tr.global_step
            and history.last_allocation_key == curr_key
            and history.last_membership_identity == curr_mem
            and history.sustained_bottleneck == bn
        )
        else history.record_snapshot(
            snapshot,
            bottleneck=bn,
            measured_supply_time_per_update=(t_sup if is_meas else None),
            decision_step=tr.global_step,
        )
    )
    ev = tuple(
        _evaluate_candidate(
            c,
            snapshot=snapshot,
            history=eff_h,
            config=config,
            t_train_curr=t_tr,
            t_supply_curr=t_sup,
            t_sync=t_sync,
            tool_wait_discount_factor=disc,
        )
        for c in raw
    )
    app = [c for c in ev if c.approved and c.selected_timing is not None]
    if not app:
        r = (
            (ev[0].rejection_reasons[0] if ev and ev[0].rejection_reasons else "infeasible")
            if all(not c.feasible for c in ev)
            else (next(c for c in ev if c.feasible).approval_reason or "rejected_safety_margin")
        )
        return _keep(r, bn=bn, cands=ev)
    fc = (
        lambda c: (
            c.switch_next_estimates if c.selected_timing == "switch_next_publication" else c.defer_one_cycle_estimates
        )[0].expected_savings_seconds
        if (c.switch_next_estimates or c.defer_one_cycle_estimates)
        else 0.0
    )  # noqa: E731
    best = max(app, key=lambda c: (fc(c), -c.target_train_replicas))
    assert best.selected_timing is not None
    if not _is_valid_count(tr.optimizer_update):
        return _keep("missing_optimizer_update", bn=bn, cands=ev)
    defer_cycles = 1 if best.selected_timing == "defer_one_cycle" else 0
    commit_upd = int(tr.optimizer_update) + defer_cycles * max(1, snapshot.topology.parameter_sync_step)  # type: ignore[arg-type]
    plan = AllocationPlan(
        best.direction,
        snapshot.allocation_generation,
        snapshot.weight_version + defer_cycles,
        snapshot.topology.train_replicas,
        snapshot.topology.rollout_replicas,
        best.target_train_replicas,
        best.target_rollout_replicas,
        best.moved_devices,
        best.donor_replica_ids,
        commit_upd,
        defer_cycles,
        best.is_trial,
        fc(best),
        int(snapshot.dataloader.sampleable_groups or 0),
        snapshot.weight_version,
        canonical_membership_identity(snapshot),
        _donor_phys_ids(snapshot.topology.devices, set(best.moved_devices)),
    )
    return ElasticityDecision(
        snapshot.observed_at,
        snapshot.allocation_generation,
        snapshot.weight_version,
        best.selected_timing,
        best.approval_reason,
        bn,
        disc,
        used_opt,
        (),
        miss_opt,
        False,
        age,
        True,
        ev,
        best,
        plan,
    )


def validate_plan_freshness(
    plan: AllocationPlan,
    snapshot: ElasticitySnapshot,
    config: ElasticityConfig,
    *,
    now: float,
    history: ElasticityHistory | None = None,
    measured_supply_time_per_update: float | None = None,
) -> PlanValidationResult:
    """Re-verify a queued ``AllocationPlan`` and every hard constraint immediately before commit."""
    if config.mode == "off":
        return PlanValidationResult(False, "cancel", ("elasticity_disabled",))
    if now is None or isinstance(now, bool) or not isinstance(now, int | float) or not math.isfinite(float(now)):
        return PlanValidationResult(False, "defer", ("invalid_evaluation_time",))
    cancels, defers = [], []
    if snapshot.allocation_generation != plan.expected_allocation_generation:
        cancels.append("allocation_generation_mismatch")
    if snapshot.trainer.remaining_updates is not None and not _is_valid_count(
        snapshot.trainer.remaining_updates, allow_zero=False
    ):
        cancels.append("insufficient_horizon")
    opt_upd = snapshot.trainer.optimizer_update
    allowed_wait = {plan.expected_weight_version} | (
        {plan.created_at_weight_version} if plan.created_at_weight_version is not None else set()
    )
    if not _is_valid_count(opt_upd) or int(opt_upd) < plan.earliest_commit_update:  # type: ignore[arg-type]
        defers.append("missing_optimizer_update" if not _is_valid_count(opt_upd) else "before_earliest_commit_update")
        if (
            (snapshot.weight_version not in allowed_wait)
            if plan.defer_cycles > 0
            else (snapshot.weight_version != plan.expected_weight_version)
        ):
            cancels.append("weight_version_mismatch")
    elif int(opt_upd) > plan.earliest_commit_update:  # type: ignore[arg-type]
        cancels.append("missed_commit_update")
        if snapshot.weight_version != plan.expected_weight_version:
            cancels.append("weight_version_mismatch")
    elif snapshot.weight_version != plan.expected_weight_version:
        cancels.append("weight_version_mismatch")
    if _check_staleness(snapshot, config, now)[0]:
        defers.append("stale_observation")
    mc = _check_critical_metrics(snapshot)
    if mc:
        defers.append("missing_critical_metrics")
    tr, topo = snapshot.trainer, snapshot.topology
    if tr.checkpoint_in_progress or tr.validation_in_progress or tr.recovery_in_progress:
        defers.append("lifecycle_busy")
    if snapshot.dataloader.input_exhausted is True:
        defers.append("input_exhausted")
    if topo.actor_strategy not in _SUPPORTED_ACTOR_STRATEGIES:
        cancels.append("unsupported_backend")
    if topo.disaggregation_enabled:
        cancels.append("unsupported_layout")
    shape_ok, shape_r = _validate_topology_shape(topo)
    if not shape_ok and shape_r:
        cancels.append(shape_r)
    if topo.placement_invalid or snapshot.rollout.placement_invalid or not _valid_ns(topo.device_namespace):
        cancels.append("invalid_device_mapping")
    if not mc and shape_ok:
        t_ok, t_r = _validate_rollout_telemetry(snapshot)
        if not t_ok and t_r:
            cancels.append(t_r)
    if shape_ok:
        sw_ok, sw_r = _check_step_switch_overlap(snapshot, config)
        if not sw_ok:
            (defers if sw_r == "unavailable_device_mapping" else cancels).append(sw_r or "step_switch_device_overlap")
        if topo.train_replicas != plan.current_train_replicas or topo.rollout_replicas != plan.current_rollout_replicas:
            cancels.append("allocation_topology_changed")
        s, r = topo.shard_group_size, topo.rollout_replica_size
        if s <= 0 or r <= 0 or s % r != 0:
            cancels.append("splits_rollout_replica")
        else:
            d_ro = s // r
            min_tr, max_tr, min_ro, max_ro = _replica_bounds(topo, config)
            exp_tr = plan.current_train_replicas + (1 if plan.direction == "expand_train" else -1)
            exp_ro = plan.current_rollout_replicas + (-d_ro if plan.direction == "expand_train" else d_ro)
            if plan.target_train_replicas != exp_tr or plan.target_rollout_replicas != exp_ro:
                cancels.append("allocation_topology_changed")
            if not (min_tr <= plan.target_train_replicas <= max_tr):
                cancels.append("train_replica_bounds")
            if not (min_ro <= plan.target_rollout_replicas <= max_ro):
                cancels.append(
                    "insufficient_rollout_capacity" if plan.direction == "expand_train" else "rollout_bounds"
                )
            b_ok, b_r = check_target_batch_constraints(topo, plan.target_train_replicas)
            if not b_ok and b_r:
                cancels.append(b_r)
            if not topo.devices and not (topo.placement_invalid or snapshot.rollout.placement_invalid):
                defers.append("unavailable_device_mapping")
            else:
                cancels.extend(_validate_exact_donors(plan, snapshot, config, d_ro))
            t_sup, is_meas, bn = None, False, None
            if not mc:
                disc, _, _ = compute_tool_wait_discount(snapshot, config)
                if measured_supply_time_per_update is not None and _is_valid_number(
                    measured_supply_time_per_update, allow_zero=False
                ):
                    t_tr, t_sup, is_meas = (
                        float(tr.update_duration_seconds),
                        float(measured_supply_time_per_update),
                        True,
                    )  # type: ignore[arg-type]
                else:
                    t_tr, t_sup, _, is_meas = estimate_current_rates(snapshot, history or ElasticityHistory())
                bn = detect_bottleneck(snapshot, t_tr, t_sup, disc)
            if plan.direction == "expand_train" and not mc and plan.donor_replica_ids:
                c_ok, c_r = _check_surviving_rollout_capacity(
                    snapshot, config, plan.donor_replica_ids, min_ro, t_supply_curr=t_sup, is_measured_supply=is_meas
                )
                if not c_ok and c_r:
                    (defers if c_r == "insufficient_supply_evidence" else cancels).append(c_r)
            if not mc and bn is not None:
                if plan.direction == "expand_train":
                    if int(snapshot.dataloader.sampleable_groups or 0) < min(
                        topo.ppo_mini_batch_size, plan.baseline_sampleable_groups // 2
                    ):
                        cancels.append("sample_supply_invalidated")
                    if bn in ("rollout", "tool_bound"):
                        cancels.append("bottleneck_reversed")
                    elif not is_meas:
                        defers.append("insufficient_supply_evidence")
                elif bn == "train":
                    cancels.append("bottleneck_reversed")
                elif bn == "tool_bound":
                    cancels.append("tool_wait_discounted")
                elif not is_meas and bn != "rollout":
                    defers.append("insufficient_supply_evidence")
    if cancels:
        return PlanValidationResult(False, "cancel", tuple(dict.fromkeys(cancels)))
    if defers:
        return PlanValidationResult(False, "defer", tuple(dict.fromkeys(defers)))
    return PlanValidationResult(True, "commit", ())
