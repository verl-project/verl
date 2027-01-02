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
"""CPU unit tests for Phase #3.1 ``Trainer DP-x -> Rollout DP-x`` domain alignment."""

from __future__ import annotations

import asyncio

import pytest
import torch

from verl.checkpoint_engine.sharded_p2p.installer import BoxSource, Scatter, ScatterTarget
from verl.checkpoint_engine.sharded_p2p.layout import (
    active_publishers_for_layouts,
    assign_stream_duplicates,
    compile_stream_windows,
)
from verl.checkpoint_engine.sharded_p2p.receiver import ShardedP2PWeightReceiver
from verl.checkpoint_engine.sharded_p2p.topology import (
    PeerLocality,
    _dp_slot_bounds,
    align_readers_to_trainer_domains,
    build_trainer_dp_groups,
    local_publisher_sets,
    summarize_domain_alignment,
)
from verl.checkpoint_engine.sharded_p2p.wire import ShardedP2PTargetMeta, stream_plan_to_wire
from verl.checkpoint_engine.sharded_p2p_checkpoint_engine import ShardedP2PCheckpointEngine
from verl.workers.engine.hf_shard import (
    BlockPlacement,
    ExportGroup,
    HFShardMeta,
    ShardSpec,
    ShardSpecHFShardSource,
)


def _make_hsdp_windows(dp_replicate: int, dp_shard: int, *, n_layers: int = 2):
    n_trainers = dp_replicate * dp_shard
    per_rank_groups: list[list[ExportGroup]] = [[] for _ in range(n_trainers)]
    for rep in range(dp_replicate):
        for sh in range(dp_shard):
            rank = rep * dp_shard + sh
            groups: list[ExportGroup] = []
            for layer in range(n_layers):
                w_name = f"layers.{layer}.proj.weight"
                groups.append(
                    ExportGroup(
                        w_name,
                        (HFShardMeta(w_name, (dp_shard * 4, 4), torch.float32, (sh * 4, 0), (4, 4)),),
                        collective=False,
                    )
                )
                norm_name = f"layers.{layer}.norm.weight"
                groups.append(
                    ExportGroup(
                        norm_name,
                        (HFShardMeta(norm_name, (4,), torch.float32, (0,), (4,)),),
                        collective=False,
                    )
                )
            per_rank_groups[rank] = groups
    return compile_stream_windows(per_rank_groups, bucket_size=4096)


@pytest.mark.parametrize("n_readers,num_groups", [(128, 4), (128, 8), (8192, 8), (10, 3), (2, 4), (7, 7), (1, 4)])
def test_dp_slot_bounds_exact_bijection(n_readers: int, num_groups: int):
    bounds = _dp_slot_bounds(n_readers, num_groups)
    seen: list[int] = []
    caps: list[int] = []
    for d, (start, end) in enumerate(bounds):
        assert 0 <= start <= end <= n_readers
        caps.append(end - start)
        for idx in range(start, end):
            assert (idx * num_groups) // n_readers == d
            seen.append(idx)
    assert seen == list(range(n_readers))
    assert max(caps) - min(caps) <= 1


def test_build_trainer_dp_groups_edge_cases():
    """Trainer-reported dp_replica_rank drives DP groups deterministically and conservatively."""
    # Single replica (pure FSDP / dp_replicate == 1) -> no multi-replica domain alignment needed.
    assert build_trainer_dp_groups([0, 0, 0, 0]) == []
    # Empty or incomplete (missing/None) report -> conservative fallback [].
    assert build_trainer_dp_groups([]) == []
    assert build_trainer_dp_groups([0, None, 1, 1]) == []
    # Standard contiguous HSDP.
    assert build_trainer_dp_groups([0, 0, 1, 1, 2, 2]) == [(0, 1), (2, 3), (4, 5)]
    # Non-monotonic dp_replica_rank labels are ordered by each group's smallest global rank
    # so index d matches layout.py's ascending publisher order.
    assert build_trainer_dp_groups([2, 2, 0, 0, 1, 1]) == [(0, 1), (2, 3), (4, 5)]
    # Non-contiguous Megatron 5D DP layout (TP=2 x DP=4 x PP=2).
    megatron_ranks = [(r % 8) // 2 for r in range(16)]
    assert build_trainer_dp_groups(megatron_ranks) == [
        (0, 1, 8, 9),
        (2, 3, 10, 11),
        (4, 5, 12, 13),
        (6, 7, 14, 15),
    ]
    # Omitted dp_replica_rank falls back to identity mapping in align_readers_to_trainer_domains.
    locs = [PeerLocality(host_id=f"n{r // 2}", phy_dev_id=str(r % 2)) for r in range(4)]
    peer_map, dp_groups = align_readers_to_trainer_domains(
        trainer_dp_ranks=[None, None, None, None],
        trainer_localities=locs,
        rollout_peer_ids=["r0", "r1", "r2", "r3"],
        rollout_localities=list(reversed(locs)),
    )
    assert dp_groups == []
    assert peer_map == {"r0": 0, "r1": 1, "r2": 2, "r3": 3}


def test_target_meta_dp_replica_rank_wire_compat():
    """ShardedP2PTargetMeta wire format preserves dp_replica_rank and stays backwards-compatible."""
    meta_with = ShardedP2PTargetMeta(
        rank=3,
        peer_id="p3",
        p2p_info=b"info",
        regions=[],
        zmq_addr="tcp://127.0.0.1:12345",
        bucket_size=16,
        num_buffers=2,
        dp_replica_rank=2,
    )
    wire_with = meta_with.to_wire_dict()
    assert wire_with["dp_replica_rank"] == 2
    assert ShardedP2PTargetMeta.from_wire_dict(wire_with).dp_replica_rank == 2

    meta_without = ShardedP2PTargetMeta(
        rank=3,
        peer_id="p3",
        p2p_info=b"info",
        regions=[],
        zmq_addr="tcp://127.0.0.1:12345",
        bucket_size=16,
        num_buffers=2,
    )
    wire_without = meta_without.to_wire_dict()
    assert "dp_replica_rank" not in wire_without
    assert ShardedP2PTargetMeta.from_wire_dict(wire_without).dp_replica_rank is None


@pytest.mark.parametrize("dp_replicate,dp_shard", [(4, 32), (8, 16), (16, 8)])
def test_colocated_128_hsdp_achieves_100pct_local_ipc_and_zero_cross_domain(dp_replicate: int, dp_shard: int):
    """Colocated 128-NPU HSDP aligns every rollout worker to its colocated Trainer DP-x."""
    n = dp_replicate * dp_shard
    assert n == 128
    gpus_per_node = 4
    windows = _make_hsdp_windows(dp_replicate, dp_shard)
    window_layouts = [(w.window_id, w.layouts) for w in windows]

    trainer_locs = [
        PeerLocality(
            host_id=f"node-{r // gpus_per_node}",
            hostname=f"host-{r // gpus_per_node}",
            phy_dev_id=str(r % gpus_per_node),
        )
        for r in range(n)
    ]
    rollout_peer_ids = [f"rollout-{g}" for g in range(n)]
    rollout_locs = list(trainer_locs)

    trainer_dp_ranks = [r // dp_shard for r in range(n)]
    peer_rank_map, dp_groups = align_readers_to_trainer_domains(
        trainer_dp_ranks=trainer_dp_ranks,
        trainer_localities=trainer_locs,
        rollout_peer_ids=rollout_peer_ids,
        rollout_localities=rollout_locs,
    )
    assert len(dp_groups) == dp_replicate
    assert sorted(peer_rank_map.values()) == list(range(n))

    pub_loc_map = {r: trainer_locs[r] for r in range(n)}
    per_reader_active: list[list[int]] = []
    for g, pid in enumerate(rollout_peer_ids):
        ridx = peer_rank_map[pid]
        lpubs = local_publisher_sets(rollout_locs[g], pub_loc_map)
        skips = assign_stream_duplicates(windows, reader=ridx, num_readers=n, local_publishers=lpubs)
        active = active_publishers_for_layouts(
            window_layouts, reader=ridx, num_readers=n, local_publishers=lpubs
        )
        per_reader_active.append(active)
        expected_dp = g // dp_shard
        expected_pubs = list(range(expected_dp * dp_shard, (expected_dp + 1) * dp_shard))
        assert active == expected_pubs

        # Full-world replicated norm must be read ONLY from the exact colocated trainer rank `g`!
        norm_key = ("layers.0.norm.weight", (0,), (4,))
        norm_keepers = [p for p in range(n) if norm_key not in skips[p]]
        assert norm_keepers == [g], f"reader {g} pulled norm from {norm_keepers}, expected [{g}]"

    summary = summarize_domain_alignment(
        dp_groups=dp_groups,
        trainer_localities=trainer_locs,
        rollout_localities=rollout_locs,
        per_reader_active_publishers=per_reader_active,
    )
    assert summary["total_links"] == n * dp_shard
    assert summary["same_dev_links"] == n
    assert summary["same_node_links"] == n * gpus_per_node
    assert summary["cross_node_links"] == n * (dp_shard - gpus_per_node)
    assert summary["readers_hitting_local_node"] == n
    assert summary["readers_per_trainer_min"] == dp_shard
    assert summary["readers_per_trainer_max"] == dp_shard


def test_colocated_non_contiguous_megatron_dp_and_permuted_rollout():
    """Megatron TP=2, DP=4, PP=2 (non-contiguous DP ranks) + permuted rollout placement gets 100% locality."""
    # 16 ranks across 4 nodes (4 GPUs/node):
    # PP=0 on ranks 0..7: DP-0={0,1}, DP-1={2,3}, DP-2={4,5}, DP-3={6,7}
    # PP=1 on ranks 8..15: DP-0={8,9}, DP-1={10,11}, DP-2={12,13}, DP-3={14,15}
    n = 16
    per_rank_groups: list[list[ExportGroup]] = [[] for _ in range(n)]
    for pp in range(2):
        for dp in range(4):
            for tp in range(2):
                rank = pp * 8 + dp * 2 + tp
                w_name = f"pp{pp}.proj.weight"
                per_rank_groups[rank] = [
                    ExportGroup(
                        w_name,
                        (HFShardMeta(w_name, (8, 4), torch.float32, (tp * 4, 0), (4, 4)),),
                        collective=False,
                    ),
                    ExportGroup(
                        "global.norm.weight",
                        (HFShardMeta("global.norm.weight", (4,), torch.float32, (0,), (4,)),),
                        collective=False,
                    ),
                ]
    windows = compile_stream_windows(per_rank_groups, bucket_size=4096)
    window_layouts = [(w.window_id, w.layouts) for w in windows]

    # Trainer explicitly reports dp_replica_rank = (r % 8) // 2 (exact Megatron DP rank).
    trainer_dp_ranks = [(r % 8) // 2 for r in range(n)]
    dp_groups = build_trainer_dp_groups(trainer_dp_ranks)
    assert dp_groups == [(0, 1, 8, 9), (2, 3, 10, 11), (4, 5, 12, 13), (6, 7, 14, 15)]

    trainer_locs = [
        PeerLocality(host_id=f"node-{r // 4}", phy_dev_id=str(r % 4))
        for r in range(n)
    ]
    # Permute rollout worker order completely (reversed!).
    perm = list(reversed(range(n)))
    rollout_peer_ids = [f"r-{i}" for i in range(n)]
    rollout_locs = [trainer_locs[p] for p in perm]

    peer_rank_map, _ = align_readers_to_trainer_domains(
        trainer_dp_ranks=trainer_dp_ranks,
        trainer_localities=trainer_locs,
        rollout_peer_ids=rollout_peer_ids,
        rollout_localities=rollout_locs,
    )
    pub_loc_map = {r: trainer_locs[r] for r in range(n)}
    counts = [0] * n
    for g, pid in enumerate(rollout_peer_ids):
        ridx = peer_rank_map[pid]
        lpubs = local_publisher_sets(rollout_locs[g], pub_loc_map)
        active = active_publishers_for_layouts(
            window_layouts, reader=ridx, num_readers=n, local_publishers=lpubs
        )
        colocated_trainer = perm[g]
        expected_dp = (colocated_trainer % 8) // 2
        assert active == list(dp_groups[expected_dp])
        assert colocated_trainer in active
        for p in active:
            counts[p] += 1
    assert counts == [4] * n


def test_nested_multifactor_replication_ep_and_dp_stay_consistent_and_balanced():
    """Mixed ep_replicate=2 (groups of 8) + dp_replicate=4 (groups of 4) + full-world norms (R=16)."""
    n = 16
    per_rank_groups: list[list[ExportGroup]] = [[] for _ in range(n)]
    for r in range(n):
        ep_shard = r % 8   # ep_replicate = 2: {0..7}, {8..15}
        dp_shard = r % 4   # dp_replicate = 4: {0..3}, {4..7}, {8..11}, {12..15}
        per_rank_groups[r] = [
            ExportGroup(
                "moe.experts.weight",
                (HFShardMeta("moe.experts.weight", (32, 4), torch.float32, (ep_shard * 4, 0), (4, 4)),),
                collective=False,
            ),
            ExportGroup(
                "dense.proj.weight",
                (HFShardMeta("dense.proj.weight", (16, 4), torch.float32, (dp_shard * 4, 0), (4, 4)),),
                collective=False,
            ),
            ExportGroup(
                "norm.weight",
                (HFShardMeta("norm.weight", (4,), torch.float32, (0,), (4,)),),
                collective=False,
            ),
        ]

    windows = compile_stream_windows(per_rank_groups, bucket_size=4096)
    window_layouts = [(w.window_id, w.layouts) for w in windows]
    trainer_locs = [PeerLocality(host_id=f"node-{r // 4}", phy_dev_id=str(r % 4)) for r in range(n)]
    rollout_peer_ids = [f"r-{g}" for g in range(n)]

    trainer_dp_ranks = [r // 4 for r in range(n)]
    peer_rank_map, dp_groups = align_readers_to_trainer_domains(
        trainer_dp_ranks=trainer_dp_ranks,
        trainer_localities=trainer_locs,
        rollout_peer_ids=rollout_peer_ids,
        rollout_localities=trainer_locs,
    )
    assert dp_groups == [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15)]

    pub_loc_map = {r: trainer_locs[r] for r in range(n)}
    dense_counts = [0] * n
    moe_counts = [0] * n
    norm_counts = [0] * n
    for g, pid in enumerate(rollout_peer_ids):
        ridx = peer_rank_map[pid]
        lpubs = local_publisher_sets(trainer_locs[g], pub_loc_map)
        skips = assign_stream_duplicates(windows, reader=ridx, num_readers=n, local_publishers=lpubs)
        active = active_publishers_for_layouts(
            window_layouts, reader=ridx, num_readers=n, local_publishers=lpubs
        )
        ep_grp = g // 8
        dp_grp = g // 4
        # Active peers stay strictly inside the reader's EP group (size 8), never touching the other half!
        assert active == list(range(ep_grp * 8, (ep_grp + 1) * 8))

        for p in range(n):
            d_key = ("dense.proj.weight", ((p % 4) * 4, 0), (4, 4))
            m_key = ("moe.experts.weight", ((p % 8) * 4, 0), (4, 4))
            n_key = ("norm.weight", (0,), (4,))
            if d_key not in skips[p]:
                assert p // 4 == dp_grp
                dense_counts[p] += 1
            if m_key not in skips[p]:
                assert p // 8 == ep_grp
                moe_counts[p] += 1
            if n_key not in skips[p]:
                assert p == g
                norm_counts[p] += 1

    assert dense_counts == [4] * n
    assert moe_counts == [8] * n
    assert norm_counts == [1] * n


def test_disaggregated_contiguous_block_domain_isolation():
    """Standalone 64T -> 64R (R=4) strictly maps Trainer DP-x -> Rollout DP-x (4 isolated 1->1 blocks)."""
    dp_rep, dp_shard = 4, 16
    n_trainers = dp_rep * dp_shard
    n_readers = 64
    gpus_per_node = 4
    windows = _make_hsdp_windows(dp_rep, dp_shard, n_layers=1)
    window_layouts = [(w.window_id, w.layouts) for w in windows]

    # Disjoint trainer nodes (`t-node-*`) and rollout nodes (`r-node-*`).
    trainer_locs = [
        PeerLocality(
            host_id=f"t-node-{r // gpus_per_node}",
            phy_dev_id=str(r % gpus_per_node),
        )
        for r in range(n_trainers)
    ]
    rollout_peer_ids = [f"r-{g}" for g in range(n_readers)]
    rollout_locs = [
        PeerLocality(
            host_id=f"r-node-{g // gpus_per_node}",
            phy_dev_id=str(g % gpus_per_node),
        )
        for g in range(n_readers)
    ]

    trainer_dp_ranks = [r // dp_shard for r in range(n_trainers)]
    peer_rank_map, dp_groups = align_readers_to_trainer_domains(
        trainer_dp_ranks=trainer_dp_ranks,
        trainer_localities=trainer_locs,
        rollout_peer_ids=rollout_peer_ids,
        rollout_localities=rollout_locs,
    )
    # Strict contiguous identity mapping: Rollout DP-x reads exclusively from Trainer DP-x.
    per_reader_active = []
    for g, pid in enumerate(rollout_peer_ids):
        assert peer_rank_map[pid] == g
        active = active_publishers_for_layouts(window_layouts, reader=peer_rank_map[pid], num_readers=n_readers)
        per_reader_active.append(active)
        expected_dp = g // dp_shard
        assert active == list(range(expected_dp * dp_shard, (expected_dp + 1) * dp_shard))

    summary = summarize_domain_alignment(
        dp_groups=dp_groups,
        trainer_localities=trainer_locs,
        rollout_localities=rollout_locs,
        per_reader_active_publishers=per_reader_active,
    )
    # Cross-node pairs collapsed from 16*16=256 down to 4 * (4*4) = 64 (exact 4x reduction!).
    assert summary["cross_node_pairs"] == 4 * 4 * 4
    assert summary["readers_per_trainer_min"] == 16
    assert summary["readers_per_trainer_max"] == 16


def test_disaggregated_without_locality_still_isolates_dp_blocks():
    """Empty PeerLocality() still strictly maps Trainer DP-x -> Rollout DP-x with exact balance."""
    dp_rep, dp_shard = 4, 4
    n_trainers = dp_rep * dp_shard
    n_readers = 16
    windows = _make_hsdp_windows(dp_rep, dp_shard, n_layers=1)
    window_layouts = [(w.window_id, w.layouts) for w in windows]

    trainer_locs = [PeerLocality() for _ in range(n_trainers)]
    rollout_peer_ids = [f"r-{g}" for g in range(n_readers)]
    rollout_locs = [PeerLocality() for _ in range(n_readers)]

    trainer_dp_ranks = [r // dp_shard for r in range(n_trainers)]
    peer_rank_map, dp_groups = align_readers_to_trainer_domains(
        trainer_dp_ranks=trainer_dp_ranks,
        trainer_localities=trainer_locs,
        rollout_peer_ids=rollout_peer_ids,
        rollout_localities=rollout_locs,
    )
    per_reader_active = []
    for g, pid in enumerate(rollout_peer_ids):
        assert peer_rank_map[pid] == g
        active = active_publishers_for_layouts(window_layouts, reader=peer_rank_map[pid], num_readers=n_readers)
        per_reader_active.append(active)
        expected_dp = g // dp_shard
        assert active == list(range(expected_dp * dp_shard, (expected_dp + 1) * dp_shard))

    summary = summarize_domain_alignment(
        dp_groups=dp_groups,
        trainer_localities=trainer_locs,
        rollout_localities=rollout_locs,
        per_reader_active_publishers=per_reader_active,
    )
    assert summary["readers_per_trainer_min"] == 4
    assert summary["readers_per_trainer_max"] == 4


def test_end_to_end_domain_aligned_loopback_transfer_and_concurrency_cap():
    """End-to-end loopback transfer with domain alignment + max_concurrent_reads=1 reconstructs bit-exact weights."""
    torch.manual_seed(17)
    full = {f"w{i}": torch.randn((8, 8), dtype=torch.float32) for i in range(4)}
    full["norm"] = torch.randn((8,), dtype=torch.float32)

    class _HSDPTrainer:
        def __init__(self, rank: int):
            self.shard = rank % 2

        def get_per_tensor_param_shard(self):
            def _gen():
                for i in range(4):
                    name = f"w{i}"
                    lo = self.shard * 4
                    yield (
                        name,
                        full[name][lo : lo + 4].contiguous().reshape(-1),
                        ShardSpec(
                            full_shape=(8, 8),
                            place=BlockPlacement((4, 8), (lo, 0), (8, 8)),
                            contributes=True,
                        ),
                    )
                yield (
                    "norm",
                    full["norm"].contiguous().reshape(-1),
                    ShardSpec(
                        full_shape=(8,),
                        place=BlockPlacement((8,), (0,), (8,)),
                        contributes=True,
                    ),
                )

            return _gen(), None

    # 2 HSDP replicas x 2 shards = 4 trainers, 4 rollout readers (colocated on 2 nodes x 2 devices).
    sources = [ShardSpecHFShardSource(_HSDPTrainer(r), cast_fp32_to=None) for r in range(4)]
    windows = ShardedP2PCheckpointEngine.compile_plan([s.plan() for s in sources], bucket_size=512)
    wire_plan = stream_plan_to_wire(windows)

    engines = [
        ShardedP2PCheckpointEngine(
            bucket_size=512,
            device="cpu",
            p2p_backend="loopback",
            num_buffers=2,
            dp_replica_rank=r // 2,
        )
        for r in range(4)
    ]
    receivers = [ShardedP2PWeightReceiver() for _ in range(4)]

    async def _run():
        try:
            t_metas = [e.prepare(rank=r, role="trainer") for r, e in enumerate(engines)]
            assert [m.dp_replica_rank for m in t_metas] == [0, 0, 1, 1]
            # Verify wire round-trip preserves dp_replica_rank.
            for m in t_metas:
                assert ShardedP2PTargetMeta.from_wire_dict(m.to_wire_dict()).dp_replica_rank == m.dp_replica_rank
            r_preps = [
                rec.prepare(
                    bucket_size=512,
                    engine_kwargs={
                        "device": "cpu",
                        "p2p_backend": "loopback",
                        "recv_buffers": 2,
                        "max_concurrent_reads": 1,
                    },
                    reader_index=idx,
                )
                for idx, rec in enumerate(receivers)
            ]

            # Override localities to simulate 2 physical nodes x 2 devices, with rollout workers
            # in scrambled order `[2, 0, 3, 1]`.
            t_locs = [PeerLocality(host_id=f"n{r // 2}", phy_dev_id=str(r % 2)) for r in range(4)]
            r_perm = [2, 0, 3, 1]
            r_locs = [t_locs[p] for p in r_perm]
            target_dicts = []
            for r, m in enumerate(t_metas):
                d = m.to_wire_dict()
                d["locality"] = t_locs[r].to_wire_dict()
                target_dicts.append(d)
            for idx, rec in enumerate(receivers):
                assert rec.puller is not None
                rec.puller._locality = r_locs[idx]

            peer_ids = [p["peer_id"] for p in r_preps]
            peer_rank_map, _ = align_readers_to_trainer_domains(
                trainer_dp_ranks=[m.dp_replica_rank for m in t_metas],
                trainer_localities=t_locs,
                rollout_peer_ids=peer_ids,
                rollout_localities=r_locs,
            )

            counts = [0] * 4
            for idx, rec in enumerate(receivers):
                info = rec.init(
                    target_dicts,
                    wire_plan,
                    peer_rank_map=peer_rank_map,
                    num_readers=len(receivers),
                    plan_id="p31-e2e",
                    active_only=True,
                )
                colocated_t = r_perm[idx]
                expected_dp = colocated_t // 2
                assert info["active_publishers"] == [expected_dp * 2, expected_dp * 2 + 1]
                for p in info["active_publishers"]:
                    counts[p] += 1
            assert counts == [2, 2, 2, 2]

            for r, e in enumerate(engines):
                e.init_process_group(
                    rank=r,
                    world_size=8,
                    role="trainer",
                    num_trainers=4,
                    num_readers=counts[r],
                    windows=windows,
                    plan_id="p31-e2e",
                )

            dsts = [{k: torch.zeros_like(v) for k, v in full.items()} for _ in receivers]

            def _make_direct_box_source(dst_map: dict[str, torch.Tensor]) -> BoxSource:
                bs = BoxSource()
                bs.plans = {
                    name: Scatter(
                        (
                            ScatterTarget(
                                box=((0,) * tensor.ndim, tuple(tensor.shape)),
                                dst=tensor,
                            ),
                        )
                    )
                    for name, tensor in dst_map.items()
                }
                return bs

            loop = asyncio.get_running_loop()
            trainer_tasks = [asyncio.create_task(e.send_weights(sources[r], global_steps=1)) for r, e in enumerate(engines)]
            reader_tasks = [
                loop.run_in_executor(
                    None,
                    lambda rec=rec, dst=dsts[i]: rec.apply(
                        device="cpu",
                        on_fallback=lambda _w: None,
                        make_box_source=lambda _s, _d, _p, _dst=dst: _make_direct_box_source(_dst),
                        session_id=1,
                    ),
                )
                for i, rec in enumerate(receivers)
            ]
            await asyncio.gather(*trainer_tasks, *reader_tasks)

            for dst in dsts:
                for k, expected in full.items():
                    assert torch.equal(dst[k], expected), f"Mismatch on {k}"
        finally:
            for rec in receivers:
                rec.close()
            for e in engines:
                e.close()

    asyncio.run(_run())



