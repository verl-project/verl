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

from collections import defaultdict

from verl.trainer.config import ElasticityConfig

from . import types


def _movable(device, cfg):
    eligible = cfg.eligible_devices is None or device.device_id in cfg.eligible_devices
    return eligible and not device.protected and device.device_id not in cfg.protected_devices


def validate_elasticity_config(config, cfg: ElasticityConfig, hybrid_rollout_config=None, *, device_assignments=()):
    """Check device bounds, replica minimums and known Step Switching conflicts."""
    if cfg.mode == "off":
        return
    trainer, roles = config["trainer"], config["actor_rollout_ref"]
    ro = roles["rollout"]
    train = trainer["nnodes"] * trainer["n_gpus_per_node"]
    rollout = ro["nnodes"] * ro["n_gpus_per_node"]
    total = train + rollout
    for key in ("eligible_devices", "protected_devices"):
        if any(i >= total for i in cfg[key] or ()):
            raise ValueError(f"{key} outside total_gpus={total}")
    hybrid = hybrid_rollout_config
    if hybrid is None:
        hybrid = trainer["v1"]["separate_async"]["hybrid_rollout"]
    if hybrid.get("enable_switch", False):
        eligible = range(total) if cfg.eligible_devices is None else cfg.eligible_devices
        overlap = len(set(eligible) - set(cfg.protected_devices)) > rollout
        if device_assignments:
            overlap = any(d.owner == "train" and _movable(d, cfg) for d in device_assignments)
        if overlap:
            raise ValueError("hybrid_rollout.enable_switch overlaps elasticity devices")
    shard = roles["actor"].get("fsdp_config", {}).get("fsdp_size", -1)
    tp = ro.get("tensor_model_parallel_size", 1)
    pd = ro.get("disaggregation", {})
    if pd.get("enabled"):
        decode = pd.get("decode_tensor_model_parallel_size") or tp
        tp = tp * pd.get("prefill_replicas", 1) + decode * pd.get("decode_replicas", 1)
    size = tp * ro.get("data_parallel_size", 1) * ro.get("pipeline_model_parallel_size", 1)
    if cfg.min_train_replicas * (shard if shard > 0 else train) + cfg.min_rollout_replicas * size > total:
        raise ValueError(f"Elasticity replica minimums exceed total_gpus={total}")


def check_target_batch_constraints(topo: types.AllocationTopology, target_train: int) -> bool:
    """Mirror the actor dispatch constraints of PPOTrainer._balanced_batches."""
    group = topo.force_group_size
    micro = 1 if topo.use_dynamic_bsz else topo.micro_batch_size_per_gpu
    factors = (target_train, topo.shard_group_size, topo.ulysses_sp_size, group, micro, topo.vpp_divisor)
    if any(type(v) is not int or v < 1 for v in factors):
        return False
    dp, remainder = divmod(target_train * topo.shard_group_size, topo.ulysses_sp_size)
    rows = topo.ppo_mini_batch_size * topo.rollout_n
    if remainder or rows < 1 or rows % group:
        return False
    if topo.mini_batch_mode != "fixed_trajectory":
        # Shuffling by UID preserves only groups wholly contained in each UID.
        return not topo.shuffle or topo.rollout_n % group == 0
    multiple = dp * group * micro * topo.vpp_divisor
    divisor = dp * group if topo.use_dynamic_bsz else multiple
    return rows >= multiple and rows % divisor == 0 and not (topo.shuffle and group > 1)


def _replicas(topo, owner):
    groups = defaultdict(list)
    for d in topo.devices:
        if d.owner == owner:
            groups[d.replica_id].append(d)
    return groups


def validate_device_map(snapshot: types.ElasticitySnapshot) -> bool:
    """Require complete whole-replica ownership in a single job-wide namespace."""
    topo, ro = snapshot.topology, snapshot.rollout
    devices = topo.devices
    if topo.placement_invalid or ro.placement_invalid or not devices or len(devices) != topo.total_devices:
        return False
    if any(type(d.replica_id) is not int or d.replica_id < 0 or d.owner not in ("train", "rollout") for d in devices):
        return False
    if {d.device_id for d in devices if type(d.device_id) is int} != set(range(topo.total_devices)):
        return False
    train, rollout = _replicas(topo, "train"), _replicas(topo, "rollout")
    if len(train) != topo.train_replicas or set(map(len, train.values())) != {topo.shard_group_size}:
        return False
    if len(rollout) != topo.rollout_replicas or any(len(ds) != topo.rollout_replica_size for ds in rollout.values()):
        return False
    if ro.replica_ids and set(rollout) != set(ro.replica_ids):
        return False
    if ro.replica_actor_incarnations:
        for rows in (ro.replica_placements, ro.replica_actor_incarnations):
            if len(rows) != len(rollout) or {r for r, _ in rows if type(r) is int} != rollout.keys():
                return False
        slots, actors = dict(ro.replica_placements), dict(ro.replica_actor_incarnations)
        for r, group in rollout.items():
            if not (len(slots[r]) == len(group) == len(actors[r])):
                return False
            if not all(isinstance(a, types.ActorIncarnation) for a in actors[r]):
                return False
            if set(zip(slots[r], actors[r], strict=True)) != {(d.placement, d.incarnation) for d in group}:
                return False
    tokens = tuple(d.placement for d in devices if d.placement is not None)
    if tokens or ro.replica_actor_incarnations:
        try:
            namespace, ids = types.derive_ray_device_namespace_and_ids(tokens, topo.total_devices)
        except ValueError:
            return False
        if namespace != topo.device_namespace or any(ids[d.placement] != d.device_id for d in devices):
            return False
    elif topo.device_namespace not in (None, "int_device_id"):
        return False
    # Ray accelerator IDs can repeat on different nodes.
    if topo.device_namespace != "opaque_ray" and ro.replica_devices:
        mapped = {r: {d.device_id for d in group} for r, group in rollout.items()}
        return mapped == {rank: set(ids) for rank, ids in ro.replica_devices}
    return True


def check_step_switch_overlap(snapshot: types.ElasticitySnapshot, cfg: ElasticityConfig) -> bool:
    """Flag shared trainer devices or uncertain ownership when Step Switching is enabled."""
    topo = snapshot.topology
    return topo.hybrid_switch_enabled and (
        not validate_device_map(snapshot) or any(d.owner == "train" and _movable(d, cfg) for d in topo.devices)
    )


def _active_rollout_ranks(snapshot):
    ro, topo = snapshot.rollout, snapshot.topology
    ranks = set(_replicas(topo, "rollout"))
    active, total = ro.active_replicas, ro.total_replicas
    if len(ranks) != topo.rollout_replicas or ranks != set(ro.replica_ids) or len(ranks) != len(ro.replica_ids):
        return None
    if total is not None and (type(total) is not int or total != len(ranks)):
        return None
    if not ro.replica_active:
        return ranks if type(active) is int and active > 0 and active == total else None
    flags = {k: v for k, v in ro.replica_active if type(k) is int and type(v) is bool}
    if len(ro.replica_active) != len(ranks) or flags.keys() != ranks:
        return None
    live = {k for k, v in flags.items() if v}
    return live if active is None or (type(active) is int and active == len(live)) else None


def check_surviving_rollout_capacity(
    snapshot: types.ElasticitySnapshot, cfg: ElasticityConfig, donors, *, reserve=0.15, projected_utilization=None
) -> bool:
    """Require verified active, healthy survivors with enough spare capacity."""
    ro, active = snapshot.rollout, _active_rollout_ranks(snapshot)
    if active is None:
        return False
    health, caps = dict(ro.replica_health), dict(ro.replica_capacities)
    survivors = active - set(donors)
    survivors -= {d.replica_id for d in snapshot.topology.devices if d.owner == "rollout" and not d.healthy}
    usable = [r for r in survivors if health.get(r, True)]
    if len(usable) < cfg.min_rollout_replicas or ro.total_inflight_requests is None:
        return False
    capacities = [caps.get(r, ro.max_concurrent_requests_per_replica) for r in usable]
    if all(type(c) is int and c > 0 for c in capacities):
        return ro.total_inflight_requests <= sum(capacities) * (1 - reserve)
    idle = ro.rollouter_idle_ratio
    if idle is not None and 0 <= idle <= 1:
        return (1 - idle) * len(active) <= len(usable) * (1 - reserve)
    if projected_utilization is None or not projected_utilization <= 1 - reserve:
        return False
    dl = snapshot.dataloader
    budget = dl.watermark_sessions or (dl.max_outstanding_groups or 0) * snapshot.topology.rollout_n
    return ro.total_inflight_requests * len(active) <= budget * len(usable) * (1 - reserve)


def select_donor_devices(snapshot: types.ElasticitySnapshot, cfg: ElasticityConfig, direction: types.ResizeDirection):
    """Select whole replicas by load and stable rank order."""
    topo, ro = snapshot.topology, snapshot.rollout
    if not validate_device_map(snapshot) or topo.shard_group_size % topo.rollout_replica_size:
        return (), ()
    expand = direction == "expand_train"
    groups = _replicas(topo, "rollout" if expand else "train")
    candidates = [r for r, ds in groups.items() if all(d.healthy and _movable(d, cfg) for d in ds)]
    if expand:
        loads, health = dict(ro.inflight_by_replica), dict(ro.replica_health)
        candidates = sorted((r for r in candidates if health.get(r, True)), key=lambda r: (loads.get(r, 0), r))
    else:
        candidates.sort(reverse=True)
    count = topo.shard_group_size // topo.rollout_replica_size if expand else 1
    if len(candidates) < count:
        return (), ()
    donors = tuple(candidates[:count])
    return tuple(sorted(d.device_id for r in donors for d in groups[r])), donors
