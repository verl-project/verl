# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Local host/device identity and strict ``Trainer DP-x -> Rollout DP-x`` alignment for ``sharded_p2p``.

Pure geometry + lightweight machine-local metadata. No network I/O or cluster-topology label heuristics.
"""

from __future__ import annotations

import functools
import os
import socket
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Optional

import torch

from verl.plugin.platform import get_platform

from .flow import resolve_bind_ip
from .layout import SegmentKey, StreamWindow

__all__ = [
    "PeerLocality",
    "align_readers_to_trainer_domains",
    "collect_local_locality",
    "extract_trainer_dp_groups",
    "local_publisher_sets",
    "summarize_domain_alignment",
]


@dataclass(frozen=True, slots=True)
class PeerLocality:
    """Lightweight machine-local placement descriptor for one trainer target or rollout reader."""

    host_id: Optional[str] = None
    """Stable host + IPC/network namespace identity matching Ray actors and vLLM subprocesses."""
    hostname: Optional[str] = None
    """OS hostname."""
    host_ip: Optional[str] = None
    """Reachable host IP."""
    phy_dev_id: Optional[str] = None
    """Physical accelerator identifier (NPU physical ID, CUDA UUID, or device index string)."""

    def to_wire_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.host_id is not None:
            out["host_id"] = self.host_id
        if self.hostname is not None:
            out["hostname"] = self.hostname
        if self.host_ip is not None:
            out["host_ip"] = self.host_ip
        if self.phy_dev_id is not None:
            out["phy_dev_id"] = self.phy_dev_id
        return out

    @classmethod
    def from_wire_dict(cls, data: Optional[Mapping[str, Any]]) -> PeerLocality:
        if not data:
            return cls()
        return cls(
            host_id=None if data.get("host_id") is None else str(data["host_id"]),
            hostname=None if data.get("hostname") is None else str(data["hostname"]),
            host_ip=None if data.get("host_ip") is None else str(data["host_ip"]).strip("[]"),
            phy_dev_id=None if data.get("phy_dev_id") is None else str(data["phy_dev_id"]),
        )

    @property
    def node_key(self) -> Optional[str]:
        """Best available node-equality key across colocated processes."""
        return self.host_id or self.hostname or self.host_ip

    def same_node(self, other: PeerLocality) -> bool:
        if self.host_id and other.host_id:
            return self.host_id == other.host_id
        if self.hostname and other.hostname:
            return self.hostname == other.hostname
        if self.host_ip and other.host_ip:
            return self.host_ip == other.host_ip
        return False

    def same_device(self, other: PeerLocality) -> bool:
        return self.same_node(other) and self.phy_dev_id is not None and self.phy_dev_id == other.phy_dev_id


@functools.lru_cache(maxsize=1)
def _local_host_id() -> Optional[str]:
    """Stable host + IPC/network namespace ID identical across Ray actors and child WorkerProcs."""
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="utf-8") as f:
            boot_id = f.read().strip()
    except OSError:
        boot_id = ""
    if not boot_id:
        with suppress(OSError):
            return socket.gethostname() or None
        return None
    parts = [boot_id]
    for ns in ("ipc", "net"):
        with suppress(OSError):
            parts.append(os.readlink(f"/proc/self/ns/{ns}"))
    return ":".join(parts)


def _resolve_local_phy_dev_id() -> Optional[str]:
    """Resolve physical accelerator identity for the current process, or None on pure CPU."""
    platform = get_platform()
    if not platform.is_available():
        return None
    dev_name = platform.device_name
    if dev_name == "npu":
        try:
            from verl.plugin.platform.p2p.utils import _resolve_npu_device_ids

            phy_id, local_dev, _ = _resolve_npu_device_ids()
            return str(phy_id if phy_id is not None else local_dev)
        except Exception:  # noqa: BLE001
            with suppress(Exception):
                return str(int(torch.npu.current_device()))
            return None
    if dev_name == "cuda":
        with suppress(Exception):
            if torch.cuda.is_available():
                dev = int(torch.cuda.current_device())
                props = torch.cuda.get_device_properties(dev)
                uuid = getattr(props, "uuid", None)
                if uuid is not None:
                    return str(uuid)
                return str(dev)
        return None
    with suppress(Exception):
        return str(int(platform.current_device()))
    return None


def collect_local_locality() -> PeerLocality:
    """Collect lightweight machine-local placement metadata for the current worker process."""
    hostname: Optional[str] = None
    with suppress(OSError):
        hostname = socket.gethostname() or None
    host_ip: Optional[str] = None
    with suppress(Exception):
        ip = resolve_bind_ip()
        if ip and ip != "127.0.0.1":
            host_ip = ip.strip("[]")
    return PeerLocality(
        host_id=_local_host_id(),
        hostname=hostname,
        host_ip=host_ip,
        phy_dev_id=_resolve_local_phy_dev_id(),
    )


def local_publisher_sets(
    reader_locality: Optional[PeerLocality],
    publisher_localities: Mapping[int, PeerLocality],
) -> tuple[frozenset[int], frozenset[int]]:
    """Return ``(same_device_publishers, same_node_publishers)`` for one rollout reader."""
    if reader_locality is None or not publisher_localities:
        return frozenset(), frozenset()
    same_dev: list[int] = []
    same_node: list[int] = []
    for pub_rank, pub_loc in publisher_localities.items():
        if reader_locality.same_device(pub_loc):
            same_dev.append(pub_rank)
            same_node.append(pub_rank)
        elif reader_locality.same_node(pub_loc):
            same_node.append(pub_rank)
    return frozenset(same_dev), frozenset(same_node)


def extract_trainer_dp_groups(windows: Sequence[StreamWindow]) -> list[tuple[int, ...]]:
    """Derive the finest disjoint Trainer DP replica partition directly from compiled ``StreamWindow``s.

    Returns ``[DP_0, DP_1, ..., DP_{R-1}]`` where each entry is the sorted tuple of trainer ranks in
    that DP replica. Returns ``[]`` when there are no publishers or no duplicated shards (``R <= 1``).
    """
    if not windows:
        return []
    num_pubs = len(windows[0].layouts)
    if num_pubs <= 1:
        return []

    holders: dict[SegmentKey, list[int]] = {}
    for w in windows:
        for pub, layout in enumerate(w.layouts):
            for seg in layout.segments:
                owners = holders.setdefault(seg.key, [])
                if not owners or owners[-1] != pub:
                    if pub not in owners:
                        owners.append(pub)

    by_fanout: dict[int, set[tuple[int, ...]]] = {}
    for owners in holders.values():
        r = len(owners)
        if r >= 2:
            by_fanout.setdefault(r, set()).add(tuple(owners))

    if not by_fanout:
        return []

    def _try_partition(r: int) -> Optional[list[tuple[int, ...]]]:
        owner_tuples = by_fanout.get(r)
        if not owner_tuples:
            return None
        groups: list[set[int]] = [set() for _ in range(r)]
        for ot in owner_tuples:
            for k, pub in enumerate(ot):
                groups[k].add(pub)
        if any(not g for g in groups):
            return None
        union_size = len(set().union(*groups))
        if sum(len(g) for g in groups) != union_size:
            return None
        return [tuple(sorted(g)) for g in groups]

    # Prefer the finest non-trivial HSDP/DP replication partition (`2 <= R < num_pubs`),
    # e.g. for `ep_rep=2` + `dp_rep=4` pick `R=4` (nested inside `R=2`).
    sub_factors = sorted((r for r in by_fanout if 2 <= r < num_pubs), reverse=True)
    for r in sub_factors:
        partition = _try_partition(r)
        if partition is not None:
            return partition

    # Fallback: full-world replication (`R == num_pubs`, e.g. pure DDP or pure FSDP with replicated norms).
    if num_pubs in by_fanout:
        partition = _try_partition(num_pubs)
        if partition is not None:
            return partition

    return []


def _dp_slot_bounds(n_readers: int, num_groups: int) -> list[tuple[int, int]]:
    """Exact contiguous ``reader_index`` range ``[start, end)`` mapped to each DP group ``d`` by
    ``(reader_index * num_groups) // n_readers == d``.

    Notice ``ceil(d * n_readers / num_groups)`` is exact for every ``(n_readers, num_groups)``,
    including non-divisible ratios and ``n_readers < num_groups``.
    """
    bounds: list[tuple[int, int]] = []
    for d in range(num_groups):
        start = (d * n_readers + num_groups - 1) // num_groups
        end = ((d + 1) * n_readers + num_groups - 1) // num_groups
        bounds.append((start, end))
    return bounds


def align_readers_to_trainer_domains(
    *,
    windows: Sequence[StreamWindow],
    trainer_localities: Sequence[PeerLocality],
    rollout_peer_ids: Sequence[str],
    rollout_localities: Sequence[PeerLocality],
) -> tuple[dict[str, int], list[tuple[int, ...]]]:
    """Build a domain-aligned ``peer_rank_map`` assigning each rollout reader to ``Trainer DP-x``.

    Strictly implements ``Trainer DP-x -> Rollout DP-x`` without cluster-wide network-topology
    label heuristics:

    1. Every rollout ``peer_id`` receives a unique ``reader_index in 0 .. N_rollout - 1``.
    2. Exact capacity balance across Trainer DP groups (``max - min <= 1``), matching the exact
       contiguous index ranges used by ``(reader * R) // N_rollout``.
    3. Deterministic 3-level placement:
       - Colocated exact same ``(host_id, phy_dev_id)`` (same-NPU / same-GPU IPC)
       - Colocated same ``node_key`` (intra-node UB-IPC / NVLink)
       - Strict contiguous Rollout block order (``Trainer DP-x -> Rollout DP-x`` in disaggregated mode)
    4. Within each DP group, colocated readers are ordered to mirror their colocated trainer rank
       order so full-world replicated tensors also hit same-device IPC automatically.
    """
    n_readers = len(rollout_peer_ids)
    if n_readers == 0:
        return {}, []
    if len(rollout_localities) != n_readers:
        raise ValueError(
            f"rollout_localities length ({len(rollout_localities)}) != rollout_peer_ids length ({n_readers})"
        )

    dp_groups = extract_trainer_dp_groups(windows)
    num_groups = len(dp_groups)
    if num_groups <= 1:
        return {pid: idx for idx, pid in enumerate(rollout_peer_ids)}, dp_groups

    bounds = _dp_slot_bounds(n_readers, num_groups)
    rem = [end - start for start, end in bounds]
    assigned: list[list[int]] = [[] for _ in range(num_groups)]

    # Pre-index trainer physical devices and nodes per DP group.
    n_trainers = len(trainer_localities)
    dev_to_dps: dict[tuple[str, str], list[int]] = {}
    node_to_dps: dict[str, list[int]] = {}
    dp_node_counts: list[Counter[str]] = [Counter() for _ in range(num_groups)]
    dp_dev_to_rank: list[dict[tuple[str, str], int]] = [{} for _ in range(num_groups)]

    for d, group in enumerate(dp_groups):
        for tr_rank in group:
            if not (0 <= tr_rank < n_trainers):
                continue
            loc = trainer_localities[tr_rank]
            nk = loc.node_key
            if nk is not None:
                dp_node_counts[d][nk] += 1
                if d not in node_to_dps.setdefault(nk, []):
                    node_to_dps[nk].append(d)
                if loc.phy_dev_id is not None:
                    dev_key = (nk, loc.phy_dev_id)
                    dp_dev_to_rank[d].setdefault(dev_key, tr_rank)
                    if d not in dev_to_dps.setdefault(dev_key, []):
                        dev_to_dps[dev_key].append(d)

    def _natural_d(g: int) -> int:
        return (g * num_groups) // n_readers

    unassigned: set[int] = set(range(n_readers))

    # Pass 1: exact same physical device (colocated same-NPU / same-GPU IPC).
    for g in range(n_readers):
        loc = rollout_localities[g]
        nk = loc.node_key
        if nk is None or loc.phy_dev_id is None:
            continue
        cands = [d for d in dev_to_dps.get((nk, loc.phy_dev_id), ()) if rem[d] > 0]
        if not cands:
            continue
        nat = _natural_d(g)
        best_d = max(
            cands,
            key=lambda d: (dp_node_counts[d][nk], 1 if d == nat else 0, -abs(d - nat), rem[d], -d),
        )
        assigned[best_d].append(g)
        rem[best_d] -= 1
        unassigned.discard(g)

    # Pass 2: exact same node (colocated intra-node UB-IPC / NVLink).
    if unassigned:
        for g in sorted(unassigned):
            nk = rollout_localities[g].node_key
            if nk is None:
                continue
            cands = [d for d in node_to_dps.get(nk, ()) if rem[d] > 0]
            if not cands:
                continue
            nat = _natural_d(g)
            best_d = max(
                cands,
                key=lambda d: (dp_node_counts[d][nk], 1 if d == nat else 0, -abs(d - nat), rem[d], -d),
            )
            assigned[best_d].append(g)
            rem[best_d] -= 1
            unassigned.discard(g)

    # Pass 3: strict contiguous rollout block order (Trainer DP-x -> Rollout DP-x).
    if unassigned:
        remaining_ordered = sorted(unassigned)
        cursor = 0
        for d in range(num_groups):
            take = rem[d]
            if take <= 0:
                continue
            chunk = remaining_ordered[cursor : cursor + take]
            assigned[d].extend(chunk)
            rem[d] -= len(chunk)
            cursor += len(chunk)

    # Materialize peer_rank_map; within each DP group, mirror colocated trainer rank order.
    peer_rank_map: dict[str, int] = {}
    for d in range(num_groups):
        start, end = bounds[d]
        assert len(assigned[d]) == end - start
        dev_map = dp_dev_to_rank[d]

        def _within_group_key(g: int, _dev_map: dict[tuple[str, str], int] = dev_map) -> tuple[int, int, int]:
            loc = rollout_localities[g]
            nk = loc.node_key
            if nk is not None and loc.phy_dev_id is not None:
                tr = _dev_map.get((nk, loc.phy_dev_id))
                if tr is not None:
                    return (0, tr, g)
            return (1, 0, g)

        ordered_readers = sorted(assigned[d], key=_within_group_key)
        for offset, g in enumerate(ordered_readers):
            peer_rank_map[rollout_peer_ids[g]] = start + offset

    return peer_rank_map, dp_groups


def summarize_domain_alignment(
    *,
    dp_groups: Sequence[tuple[int, ...]],
    trainer_localities: Sequence[PeerLocality],
    rollout_localities: Sequence[PeerLocality],
    per_reader_active_publishers: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """Compute concise link-locality and domain-isolation diagnostics for logging and metrics."""
    n_trainers = len(trainer_localities)
    n_readers = len(rollout_localities)

    total_links = 0
    same_dev_links = 0
    same_node_links = 0
    cross_node_pairs: set[tuple[str, str]] = set()
    reader_counts = [0] * n_trainers
    readers_hitting_local_node = 0
    readers_with_local_trainer = 0

    trainer_nodes = {loc.node_key for loc in trainer_localities if loc.node_key is not None}

    for g, active_pubs in enumerate(per_reader_active_publishers):
        rloc = rollout_localities[g] if g < n_readers else PeerLocality()
        r_nk = rloc.node_key
        has_local_trainer = r_nk is not None and r_nk in trainer_nodes
        if has_local_trainer:
            readers_with_local_trainer += 1
        hit_local = False

        for pub in active_pubs:
            total_links += 1
            if 0 <= pub < n_trainers:
                reader_counts[pub] += 1
                tloc = trainer_localities[pub]
                if rloc.same_device(tloc):
                    same_dev_links += 1
                    same_node_links += 1
                    hit_local = True
                elif rloc.same_node(tloc):
                    same_node_links += 1
                    hit_local = True
                else:
                    t_nk = tloc.node_key
                    if r_nk is not None and t_nk is not None:
                        cross_node_pairs.add((t_nk, r_nk))
        if hit_local:
            readers_hitting_local_node += 1

    return {
        "dp_groups": len(dp_groups),
        "total_links": total_links,
        "same_dev_links": same_dev_links,
        "same_node_links": same_node_links,
        "cross_node_links": total_links - same_node_links,
        "cross_node_pairs": len(cross_node_pairs),
        "readers_hitting_local_node": readers_hitting_local_node,
        "readers_with_local_trainer": readers_with_local_trainer,
        "readers_per_trainer_min": min(reader_counts) if reader_counts else 0,
        "readers_per_trainer_max": max(reader_counts) if reader_counts else 0,
    }
