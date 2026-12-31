# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.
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
"""Rack-aware placement search for Ray resource pools.

Scale-up collectives (tensor parallel above all) are bandwidth-bound and suffer badly when a
group straddles two racks. This module picks *which* nodes a resource pool should land on so
that the highest-bandwidth parallelism groups stay inside one rack.

Racks are discovered from Ray custom resources named ``RACK_*``, which an operator declares at
node start-up, e.g. ``ray start --resources='{"RACK_A": 1}'``. Clusters that declare no such
resource get flat placement and none of this code has any effect.

Enable with ``config.trainer.enable_placement=True``.
"""

import copy
import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class ParallelismDegrees:
    """Parallelism degrees of one resource pool.

    ``world_size = TP x PP x CP x DP``. Expert parallelism is *not* a factor of the world size:
    it partitions experts inside the data-parallel dimension, so it never widens a rank group and
    is deliberately ignored by the rack search.
    """

    tensor_model_parallel_size: int = 1
    pipeline_model_parallel_size: int = 1
    context_parallel_size: int = 1
    expert_model_parallel_size: int = 1
    expert_tensor_parallel_size: int = 1
    sequence_parallel: bool = False
    data_parallel_size: int = 1
    model_parallel_size: int = 1

    def __post_init__(self) -> None:
        # model_parallel_size is derived, never independent. Keeping it as a plain field let a
        # directly-constructed ParallelismDegrees(tensor_model_parallel_size=4) report
        # model_parallel_size == 1, which made validate() a no-op (n_gpus % 1 == 0 always).
        for name in (
            "tensor_model_parallel_size",
            "pipeline_model_parallel_size",
            "context_parallel_size",
            "expert_model_parallel_size",
            "expert_tensor_parallel_size",
            "data_parallel_size",
        ):
            value = int(getattr(self, name))
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
            setattr(self, name, value)
        self.model_parallel_size = (
            self.tensor_model_parallel_size * self.pipeline_model_parallel_size * self.context_parallel_size
        )

    @classmethod
    def from_megatron_config(cls, megatron_cfg, n_gpus: int) -> "ParallelismDegrees":
        """Read degrees off a Megatron config, deriving DP from the world size."""
        tp = int(getattr(megatron_cfg, "tensor_model_parallel_size", 1) or 1)
        pp = int(getattr(megatron_cfg, "pipeline_model_parallel_size", 1) or 1)
        cp = int(getattr(megatron_cfg, "context_parallel_size", 1) or 1)
        ep = int(getattr(megatron_cfg, "expert_model_parallel_size", 1) or 1)
        etp = int(getattr(megatron_cfg, "expert_tensor_parallel_size", 1) or 1)
        sp = bool(getattr(megatron_cfg, "sequence_parallel", False))

        model_parallel_size = tp * pp * cp
        # An indivisible world size is a user error; report it through validate() rather than
        # silently rounding down to a DP that does not match the cluster.
        dp = max(1, n_gpus // model_parallel_size)

        return cls(
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            context_parallel_size=cp,
            expert_model_parallel_size=ep,
            expert_tensor_parallel_size=etp,
            sequence_parallel=sp,
            data_parallel_size=dp,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tensor_model_parallel_size": self.tensor_model_parallel_size,
            "pipeline_model_parallel_size": self.pipeline_model_parallel_size,
            "context_parallel_size": self.context_parallel_size,
            "expert_model_parallel_size": self.expert_model_parallel_size,
            "expert_tensor_parallel_size": self.expert_tensor_parallel_size,
            "sequence_parallel": self.sequence_parallel,
            "data_parallel_size": self.data_parallel_size,
            "model_parallel_size": self.model_parallel_size,
        }

    def validate(self, n_gpus: int, n_gpus_per_node: int, nnodes: int) -> list[str]:
        """Return human-readable findings; callers raise on the ``ERROR`` ones."""
        messages: list[str] = []

        if n_gpus % self.model_parallel_size != 0:
            messages.append(
                f"ERROR: Total GPUs ({n_gpus}) must be divisible by model_parallel_size "
                f"(TP={self.tensor_model_parallel_size} x PP={self.pipeline_model_parallel_size} "
                f"x CP={self.context_parallel_size} = {self.model_parallel_size})."
            )

        if self.expert_model_parallel_size > 1 and self.data_parallel_size % self.expert_model_parallel_size != 0:
            messages.append(
                f"ERROR: EP ({self.expert_model_parallel_size}) must divide DP ({self.data_parallel_size})."
            )

        if self.tensor_model_parallel_size > n_gpus_per_node:
            messages.append(
                f"WARNING: TP ({self.tensor_model_parallel_size}) > n_gpus_per_node ({n_gpus_per_node}). "
                f"Cross-node TP may reduce performance."
            )

        if self.pipeline_model_parallel_size > 1 and self.pipeline_model_parallel_size > nnodes:
            messages.append(f"WARNING: PP ({self.pipeline_model_parallel_size}) > nnodes ({nnodes}).")

        return messages

    def get_summary(self) -> str:
        return (
            f"TP={self.tensor_model_parallel_size}, PP={self.pipeline_model_parallel_size}, "
            f"CP={self.context_parallel_size}, EP={self.expert_model_parallel_size}, "
            f"DP={self.data_parallel_size}"
        )


def extract_degrees_from_config(config, n_gpus: int) -> Optional[ParallelismDegrees]:
    """Degrees of the actor's Megatron config, or ``None`` for non-Megatron strategies."""
    actor_cfg = getattr(config.actor_rollout_ref, "actor", None)
    megatron_cfg = getattr(actor_cfg, "megatron", None) if actor_cfg is not None else None

    if megatron_cfg is None:
        return None

    return ParallelismDegrees.from_megatron_config(megatron_cfg, n_gpus)


def _alive_accelerator_nodes() -> list[dict[str, Any]]:
    """Alive Ray nodes that actually own an accelerator."""
    try:
        import ray

        nodes = ray.nodes()
    except Exception as e:
        logger.warning("Failed to query Ray nodes: %s", e)
        return []

    alive = []
    for node in nodes:
        if not node.get("Alive", False):
            continue
        resources = node.get("Resources", {})
        # The head node is routinely CPU-only yet may still carry a RACK_* label; counting it as
        # rack capacity would promise accelerators that do not exist there.
        if resources.get("GPU", 0) == 0 and resources.get("NPU", 0) == 0:
            continue
        alive.append(node)
    return alive


def get_cluster_placement_racks() -> dict[str, list[str]]:
    """Map ``RACK_*`` resource name -> Ray ``NodeID`` list, accelerator nodes only."""
    rack_map: dict[str, list[str]] = defaultdict(list)

    for node in _alive_accelerator_nodes():
        resources = node.get("Resources", {})
        node_id = node.get("NodeID", "")
        # A node declaring several RACK_* keys is ambiguous; pick deterministically so repeated
        # searches on an unchanged cluster return the same placement.
        rack_keys = sorted((k for k in resources if k.upper().startswith("RACK_")), key=lambda k: k.upper())
        if rack_keys:
            rack_map[rack_keys[0]].append(node_id)

    return dict(rack_map)


def get_ray_declared_rack_resource_keys() -> set[str]:
    """Exact ``RACK_*`` resource names declared anywhere on the cluster (case-sensitive)."""
    try:
        import ray

        nodes = ray.nodes()
    except Exception as e:
        logger.warning("Failed to query Ray nodes for rack resource discovery: %s", e)
        return set()

    keys: set[str] = set()
    for node in nodes:
        if not node.get("Alive", False):
            continue
        for key in node.get("Resources", {}):
            if key.upper().startswith("RACK_"):
                keys.add(key)
    return keys


def apply_rack_bundle_resource_map(
    rack_ids: list[str],
    resource_map: Optional[dict[str, str]],
) -> list[str]:
    """Rename rack ids to the bundle resource names the cluster actually declares."""
    if not resource_map:
        return list(rack_ids)
    return [resource_map.get(rid, rid) for rid in rack_ids]


def get_ray_alive_node_ids() -> set[str]:
    try:
        import ray

        nodes = ray.nodes()
    except Exception as e:
        logger.warning("Failed to query Ray nodes for node id validation: %s", e)
        return set()

    return {n.get("NodeID", "") for n in nodes if n.get("Alive", False) and n.get("NodeID")}


def validate_ray_node_ids_exist(node_ids: list[str]) -> None:
    """Fail before ``pg.ready()`` if a pinned ``NodeID`` is not an alive node."""
    if not node_ids:
        return
    empty_slots = [i for i, nid in enumerate(node_ids) if not nid]
    if empty_slots:
        raise ValueError(f"placement_pin_node_affinity: empty Ray NodeID at slot(s) {empty_slots} in selected_nodes")
    try:
        import ray  # noqa: F401
    except Exception as e:
        raise RuntimeError("placement_pin_node_affinity: cannot validate NodeIDs because Ray is not importable") from e

    alive = get_ray_alive_node_ids()
    if not alive:
        raise ValueError(
            "placement_pin_node_affinity: ray.nodes() reported no alive NodeIDs; cannot validate placement targets"
        )

    missing = [nid for nid in node_ids if nid and nid not in alive]
    if not missing:
        return
    raise ValueError(
        f"placement_pin_node_affinity: Ray NodeID(s) {missing} are not among alive nodes. "
        f"Placement search must use ids from ray.nodes()[*]['NodeID']. "
        f"Alive NodeIDs (sample): {sorted(x for x in alive if x)[:32]}"
    )


def validate_placement_targets_distinct_ray_nodes(node_ids: list[str]) -> None:
    """Each STRICT_PACK group owns one machine, so pinned node ids must not repeat."""
    nonempty = [nid for nid in node_ids if nid]
    if len(nonempty) <= 1:
        return
    if len(set(nonempty)) != len(nonempty):
        raise ValueError(
            "placement_pin_node_affinity: duplicate Ray NodeID among placement targets "
            f"{node_ids}; each nnodes slot must be a distinct node for multi-node training"
        )


def validate_rack_bundle_resource_labels(rack_labels: list[str]) -> None:
    """Reject bundle rack resources the cluster never declared, with the exact names to use."""
    if not rack_labels:
        return
    available = get_ray_declared_rack_resource_keys()
    missing = [r for r in rack_labels if r and r not in available]
    if not missing:
        return
    raise ValueError(
        f"placement_pin_rack_resources: placement-group bundle rack resource(s) {missing} are not "
        "declared on any alive Ray node. Names must match exactly (case-sensitive) what "
        "`ray start --resources` registers, e.g. '{\"RACK_A\": 1}'. "
        f"Available RACK_* keys on this cluster: {sorted(available)}"
    )


def _can_place_rack_strict_pack_pg(
    res: dict[str, float],
    n_accel: int,
    rack_key: str,
    max_colocate_count: int,
    rack_fraction: float,
) -> bool:
    """Whether one STRICT_PACK group of ``n_accel`` bundles fits on this node."""
    if res.get("CPU", 0) < n_accel * max_colocate_count:
        return False
    if rack_key and res.get(rack_key, 0) < n_accel * rack_fraction:
        return False
    return res.get("GPU", 0) >= n_accel or res.get("NPU", 0) >= n_accel


def _consume_rack_strict_pack_pg(
    res: dict[str, float],
    n_accel: int,
    rack_key: str,
    max_colocate_count: int,
    rack_fraction: float,
) -> None:
    res["CPU"] = float(res.get("CPU", 0)) - n_accel * max_colocate_count
    if res.get("GPU", 0) >= n_accel:
        res["GPU"] = float(res.get("GPU", 0)) - n_accel
    else:
        res["NPU"] = float(res.get("NPU", 0)) - n_accel
    if rack_key:
        res[rack_key] = float(res.get(rack_key, 0)) - n_accel * rack_fraction


def validate_rack_pinned_pools_feasible(
    resource_pool_spec: dict[str, list[int]],
    pool_rack_labels: Optional[dict[str, list[str]]],
    node_available_resources: dict[str, dict[str, float]],
    max_colocate_count: int = 3,
    rack_fraction: float = 1e-4,
) -> None:
    """Fail fast when rack-pinned groups cannot fit, instead of hanging in ``pg.ready()``.

    Mirrors the bundle shape built by :meth:`RayResourcePool.request_placement_groups`: every
    bundle asks for ``max_colocate_count`` CPU, one accelerator and ``rack_fraction`` of the rack
    resource. Largest groups are placed first, which is the order most likely to succeed.
    """
    if not pool_rack_labels:
        return

    slots: list[tuple[int, str, str]] = []
    for pool_name, process_on_nodes in resource_pool_spec.items():
        rack_list = pool_rack_labels.get(pool_name)
        if not rack_list or len(rack_list) != len(process_on_nodes):
            continue
        for idx, n in enumerate(process_on_nodes):
            rkey = rack_list[idx]
            if not rkey:
                continue
            slots.append((n, rkey, f"{pool_name}[{idx}]"))

    if not slots:
        return

    state: dict[str, dict[str, float]] = copy.deepcopy(node_available_resources)
    for nid in state:
        state[nid] = {k: float(v) for k, v in state[nid].items()}

    slots.sort(key=lambda x: -x[0])

    for n_accel, rack_key, label in slots:
        placed = False
        for res in state.values():
            if _can_place_rack_strict_pack_pg(res, n_accel, rack_key, max_colocate_count, rack_fraction):
                _consume_rack_strict_pack_pg(res, n_accel, rack_key, max_colocate_count, rack_fraction)
                placed = True
                break
        if not placed:
            raise ValueError(
                "placement_pin_rack_resources: cannot place a STRICT_PACK placement group on any single node "
                f"for slot {label} (need {n_accel} GPU or NPU on one node, "
                f"CPU>={n_accel * max_colocate_count}, and rack {rack_key!r} >= {n_accel * rack_fraction}). "
                "Total cluster accelerators can be enough while no one node satisfies CPU/GPU/NPU+RACK together. "
                f"Node ids in this check (sample): {list(state.keys())[:12]}"
            )


def get_rack_capacities(rack_map: dict[str, list[str]], npus_per_node: int) -> dict[str, int]:
    return {rack_id: len(nodes) * npus_per_node for rack_id, nodes in rack_map.items()}


def _select_nodes_group_within_rack(
    total_npus: int,
    npus_per_node: int,
    rack_map: dict[str, list[str]],
    group_size: int,
    description: str,
) -> Optional[tuple[list[tuple[str, str]], list[int]]]:
    """Place every group of ``group_size`` accelerators inside a single rack.

    Returns ``(selected_nodes, process_on_nodes)`` in **group order**, or ``None`` when the
    grouping does not fit. Group order matters: verl assigns global ranks by walking the node
    list, so emitting nodes in any other order (sorted by rack id, say) hands a group's ranks to
    nodes in a different rack and defeats the whole search.
    """
    if group_size <= 1 or group_size > total_npus:
        return None

    if total_npus % group_size != 0:
        logger.debug("  x %s: total NPUs %d not divisible by group size %d", description, total_npus, group_size)
        return None

    num_groups = total_npus // group_size

    rack_state: dict[str, list[dict[str, str | int]]] = {
        rack_id: [{"id": node_id, "remaining": npus_per_node, "used": 0} for node_id in rack_map[rack_id]]
        for rack_id in rack_map
    }
    rack_remaining_capacity = {rack_id: len(nodes) * npus_per_node for rack_id, nodes in rack_map.items()}
    used_racks: set[str] = set()

    # Node order follows the order groups claim capacity, so group g's ranks stay contiguous.
    ordered_nodes: list[tuple[str, str]] = []
    seen_nodes: set[str] = set()
    node_usage: dict[str, int] = {}

    for group_idx in range(num_groups):
        candidate_racks = [rid for rid in rack_state if rack_remaining_capacity[rid] >= group_size]
        if not candidate_racks:
            logger.debug("  x %s: insufficient rack capacity for group %d", description, group_idx)
            return None

        # Prefer a rack already in use (packs tighter), then the roomiest, then by name.
        candidate_racks.sort(key=lambda rid: (rid not in used_racks, -rack_remaining_capacity[rid], rid))
        selected_rack = candidate_racks[0]
        group_remaining = group_size

        for node_state in rack_state[selected_rack]:
            if group_remaining <= 0:
                break
            remaining = int(node_state["remaining"])
            if remaining <= 0:
                continue
            allocation = min(remaining, group_remaining)
            node_state["remaining"] = remaining - allocation
            node_state["used"] = int(node_state["used"]) + allocation
            group_remaining -= allocation

            node_id = str(node_state["id"])
            if node_id not in seen_nodes:
                seen_nodes.add(node_id)
                ordered_nodes.append((selected_rack, node_id))
            node_usage[node_id] = node_usage.get(node_id, 0) + allocation

        if group_remaining > 0:
            # A rack with enough total capacity can still be too fragmented for one group.
            logger.debug("  x %s: rack %s cannot accommodate group size %d", description, selected_rack, group_size)
            return None

        rack_remaining_capacity[selected_rack] -= group_size
        used_racks.add(selected_rack)

    process_on_nodes = [node_usage[node_id] for _, node_id in ordered_nodes]

    if sum(process_on_nodes) != total_npus:
        logger.debug("  x %s: allocated %d != requested %d", description, sum(process_on_nodes), total_npus)
        return None

    logger.info("  + Strategy: %s", description)
    per_rack: dict[str, int] = defaultdict(int)
    for (rack_id, node_id), used in zip(ordered_nodes, process_on_nodes, strict=True):
        per_rack[rack_id] += used
    for rack_id, used in per_rack.items():
        logger.info("    %s: %d NPUs", rack_id, used)

    return ordered_nodes, process_on_nodes


def select_balanced_nodes(
    total_npus: int,
    npus_per_node: int,
    rack_map: dict[str, list[str]],
    degrees: Optional[ParallelismDegrees] = None,
) -> tuple[list[tuple[str, str]], list[int]]:
    """Choose nodes so the widest affordable rank group stays inside one rack.

    Tried in order, keeping the largest grouping that fits:

    1. one rack for everything,
    2. TP inside a rack,
    3. TP x CP inside a rack,
    4. TP x CP x PP inside a rack,
    5. one DP replica (TP x CP x PP) inside a rack,
    6. sequential fill of the roomiest racks,
    7. even spread across racks.

    Returns ``(selected_nodes, process_on_nodes)``. EP is ignored on purpose: it shards experts
    within DP and does not widen a rank group.
    """
    num_nodes_needed = (total_npus + npus_per_node - 1) // npus_per_node
    sorted_racks = sorted(rack_map.keys())

    if not sorted_racks:
        raise ValueError("No available rack in placement map")

    rack_capacities = get_rack_capacities(rack_map, npus_per_node)

    logger.info("Resource requirements: %d NPUs (%d nodes)", total_npus, num_nodes_needed)
    for rack_id in sorted_racks:
        logger.info("  %s: %d NPUs (%d nodes)", rack_id, rack_capacities[rack_id], len(rack_map[rack_id]))

    # Everything in one rack beats every other grouping; take the tightest rack that fits.
    suitable_racks = [(rid, cap) for rid, cap in rack_capacities.items() if cap >= total_npus]
    if suitable_racks:
        rack_id = min(suitable_racks, key=lambda x: x[1])[0]
        available_nodes = rack_map[rack_id]
        if len(available_nodes) < num_nodes_needed:
            raise ValueError(f"Rack {rack_id} has insufficient nodes")
        logger.info("+ Strategy: single rack allocation (%s)", rack_id)

        selected = [(rack_id, node_id) for node_id in available_nodes[:num_nodes_needed]]
        return selected, _even_process_counts(total_npus, npus_per_node, num_nodes_needed)

    selection: Optional[tuple[list[tuple[str, str]], list[int]]] = None

    if degrees:
        tp_size = degrees.tensor_model_parallel_size
        cp_size = degrees.context_parallel_size
        pp_size = degrees.pipeline_model_parallel_size
        dp_size = degrees.data_parallel_size

        logger.info("Parallelization: %s", degrees.get_summary())

        if tp_size > 1:
            attempt = _select_nodes_group_within_rack(total_npus, npus_per_node, rack_map, tp_size, "TP within rack")
            if attempt:
                selection = attempt
            else:
                # TP across racks is the worst case for scale-up bandwidth; make it loud.
                logger.warning("Unable to place TP groups within a single rack; TP will span racks.")

        if cp_size > 1:
            attempt = _select_nodes_group_within_rack(
                total_npus, npus_per_node, rack_map, tp_size * cp_size, "TPxCP within rack"
            )
            if attempt:
                selection = attempt

        if pp_size > 1:
            attempt = _select_nodes_group_within_rack(
                total_npus, npus_per_node, rack_map, tp_size * cp_size * pp_size, "TPxCPxPP within rack"
            )
            if attempt:
                selection = attempt
            else:
                logger.info("  -> PP will span racks")

        if dp_size > 1 and selection is None:
            model_parallel_size = tp_size * cp_size * pp_size
            attempt = _select_nodes_group_within_rack(
                total_npus, npus_per_node, rack_map, model_parallel_size, "DP replicas within rack"
            )
            if attempt:
                selection = attempt
            else:
                logger.info("  -> DP will span racks")

    if selection:
        return selection

    sequential = _sequential_allocation(total_npus, npus_per_node, num_nodes_needed, rack_map, rack_capacities)
    if sequential:
        return sequential

    return _symmetric_allocation(total_npus, npus_per_node, num_nodes_needed, rack_map, rack_capacities)


def _even_process_counts(total_npus: int, npus_per_node: int, num_nodes: int) -> list[int]:
    """Fill nodes to capacity, leaving any remainder on the last node."""
    counts = [npus_per_node] * num_nodes
    overflow = npus_per_node * num_nodes - total_npus
    if overflow > 0 and counts:
        counts[-1] -= overflow
    return counts


def _sequential_allocation(
    total_npus: int,
    npus_per_node: int,
    num_nodes_needed: int,
    rack_map: dict[str, list[str]],
    rack_capacities: dict[str, int],
) -> Optional[tuple[list[tuple[str, str]], list[int]]]:
    """Fill the roomiest rack completely, then the next, minimising the racks involved."""
    if sum(rack_capacities.values()) < total_npus:
        return None

    selected_nodes: list[tuple[str, str]] = []
    remaining_nodes = num_nodes_needed
    per_rack_usage: dict[str, int] = {}

    for rack_id in sorted(rack_capacities, key=lambda r: (-rack_capacities[r], r)):
        if remaining_nodes <= 0:
            break
        available_nodes = rack_map[rack_id]
        nodes_from_rack = min(len(available_nodes), remaining_nodes)
        selected_nodes.extend((rack_id, node_id) for node_id in available_nodes[:nodes_from_rack])
        if nodes_from_rack > 0:
            per_rack_usage[rack_id] = nodes_from_rack
        remaining_nodes -= nodes_from_rack

    if remaining_nodes > 0:
        return None

    logger.info("+ Strategy: Sequential allocation (fill largest racks first)")
    for rack_id, count in per_rack_usage.items():
        logger.info("    %s: %d nodes", rack_id, count)

    return selected_nodes, _even_process_counts(total_npus, npus_per_node, num_nodes_needed)


def _symmetric_allocation(
    total_npus: int,
    npus_per_node: int,
    num_nodes_needed: int,
    rack_map: dict[str, list[str]],
    rack_capacities: dict[str, int],
) -> tuple[list[tuple[str, str]], list[int]]:
    """Spread nodes as evenly as the racks allow."""
    logger.info("+ Strategy: Symmetric allocation across racks")
    # By node count, so the choice does not hinge on rack names being alphabetical.
    ranked_racks = sorted(rack_map, key=lambda r: (-len(rack_map[r]), r))

    if sum(rack_capacities.values()) < total_npus:
        raise ValueError(f"Insufficient capacity: need {total_npus} NPUs, have {sum(rack_capacities.values())}")

    num_racks_available = len(ranked_racks)
    chosen_racks = num_racks_available
    nodes_per_rack = num_nodes_needed // num_racks_available
    remainder = num_nodes_needed % num_racks_available

    def _fits(num_racks: int, base: int, extra: int) -> bool:
        for i in range(num_racks):
            want = base + (1 if i < extra else 0)
            if len(rack_map[ranked_racks[i]]) < want:
                return False
        return True

    for num_racks in range(1, num_racks_available + 1):
        if num_nodes_needed % num_racks == 0 and _fits(num_racks, num_nodes_needed // num_racks, 0):
            chosen_racks, nodes_per_rack, remainder = num_racks, num_nodes_needed // num_racks, 0
            break
    else:
        for num_racks in range(1, num_racks_available + 1):
            base, extra = divmod(num_nodes_needed, num_racks)
            if _fits(num_racks, base, extra):
                chosen_racks, nodes_per_rack, remainder = num_racks, base, extra
                break

    logger.info("  %d nodes -> %d racks", num_nodes_needed, chosen_racks)

    selected_nodes: list[tuple[str, str]] = []
    for rack_idx, rack_id in enumerate(ranked_racks[:chosen_racks]):
        nodes_to_take = nodes_per_rack + (1 if rack_idx < remainder else 0)
        available_nodes = rack_map[rack_id]
        if nodes_to_take > len(available_nodes):
            raise ValueError(f"Rack {rack_id} has insufficient nodes")
        for node_id in available_nodes[:nodes_to_take]:
            selected_nodes.append((rack_id, node_id))
            if len(selected_nodes) >= num_nodes_needed:
                break
        if len(selected_nodes) >= num_nodes_needed:
            break

    return selected_nodes, _even_process_counts(total_npus, npus_per_node, len(selected_nodes))


def compute_process_on_nodes(
    n_gpus_per_node: int,
    nnodes: int,
    degrees: Optional[ParallelismDegrees] = None,
    enable_placement: bool = False,
) -> tuple[list[int], Optional[list[tuple[str, str]]]]:
    """Return ``(process_on_nodes, selected_nodes)``; ``selected_nodes`` is ``None`` for flat placement."""
    n_gpus = n_gpus_per_node * nnodes
    process_on_nodes = [n_gpus_per_node] * nnodes

    if not enable_placement:
        return process_on_nodes, None

    rack_map = get_cluster_placement_racks()
    if not rack_map:
        logger.info("No rack information available, using flat placement")
        return process_on_nodes, None

    logger.info("Placement search enabled. Found %d racks.", len(rack_map))

    try:
        selected_nodes, selected_counts = select_balanced_nodes(
            total_npus=n_gpus,
            npus_per_node=n_gpus_per_node,
            rack_map=rack_map,
            degrees=degrees,
        )
    except Exception as e:
        # Placement is an optimisation: a failed search must never block training.
        logger.warning("Placement search failed: %s. Using flat placement.", e)
        return process_on_nodes, None

    logger.info("Placement selection: %d nodes, %s", len(selected_nodes), selected_counts)
    # process_on_nodes must agree with selected_nodes slot-for-slot: the Ray placement group at
    # index i is built from process_on_nodes[i] bundles and pinned to selected_nodes[i].
    return selected_counts, selected_nodes


def init_pool_degrees_and_spec(
    config,
    global_pool_id: str = "global_pool",
) -> tuple[dict[str, dict[str, Any]], dict[str, list[int]], Optional[list[tuple[str, str]]]]:
    """Build ``(pool_degrees, resource_pool_spec, selected_nodes)`` from a verl config.

    Placement search is off unless ``config.trainer.enable_placement`` is set, so existing
    configs keep flat placement.
    """
    from omegaconf import OmegaConf

    n_gpus_per_node = config.trainer.n_gpus_per_node
    nnodes = config.trainer.nnodes
    n_gpus = n_gpus_per_node * nnodes

    enable_placement = bool(OmegaConf.select(config, "trainer.enable_placement", default=False))

    degrees = extract_degrees_from_config(config, n_gpus)

    pool_degrees: dict[str, dict[str, Any]] = {}

    if degrees is not None:
        for msg in degrees.validate(n_gpus, n_gpus_per_node, nnodes):
            if msg.startswith("ERROR"):
                raise ValueError(msg)
            logger.warning(msg)

        pool_degrees[global_pool_id] = degrees.to_dict()
        logger.info("Parallelism degrees: %s", degrees.get_summary())

    process_on_nodes, selected_nodes = compute_process_on_nodes(
        n_gpus_per_node=n_gpus_per_node,
        nnodes=nnodes,
        degrees=degrees,
        enable_placement=enable_placement,
    )

    return pool_degrees, {global_pool_id: process_on_nodes}, selected_nodes
