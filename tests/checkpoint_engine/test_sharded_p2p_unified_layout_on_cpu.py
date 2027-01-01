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
"""CPU oracle tests for unified sharded_p2p geometric layout and MoE planning (PR2)."""

from __future__ import annotations

import math

import pytest
import torch

from verl.checkpoint_engine.sharded_p2p import moe
from verl.checkpoint_engine.sharded_p2p.layout import (
    DEFAULT_ALIGN,
    SKIP,
    WHOLE,
    ReadBatch,
    Segment,
    SlabLayout,
    assign_duplicates,
    assign_stream_duplicates,
    build_read_plan,
    build_slab_layout,
    compile_read_batches,
    compile_stream_windows,
    split_box,
    split_meta,
)
from verl.workers.engine.hf_shard import ExportGroup, HFShardMeta


def _slice_tensor(tensor: torch.Tensor, offset: tuple[int, ...], shape: tuple[int, ...]) -> torch.Tensor:
    if not shape:
        return tensor
    return tensor[tuple(slice(o, o + s) for o, s in zip(offset, shape, strict=True))]


def _pack_slab(layout: SlabLayout, shards: dict[tuple[str, tuple[int, ...]], torch.Tensor]) -> torch.Tensor:
    """Pack a snapshot SlabLayout from trainer tensors keyed by (name, offset)."""
    slab = torch.zeros(max(layout.total_bytes, 1), dtype=torch.uint8)
    for seg in layout.segments:
        raw = shards[(seg.name, seg.offset)]
        src = raw.transpose(-1, -2) if seg.transposed else raw
        seg.view(slab).copy_(src)
    return slab


def _execute_batches_into(
    batches: list[ReadBatch],
    slabs: list[torch.Tensor],
    max_batch_bytes: int,
    dst: dict[str, torch.Tensor],
    coverage: dict[str, torch.Tensor],
) -> None:
    """Simulate bounded one-sided READ execution against trainer slabs and verify byte bounds."""
    recv = torch.empty(max_batch_bytes, dtype=torch.uint8)
    for batch in batches:
        assert batch.total_bytes <= max_batch_bytes
        for plan in batch.plans:
            remote = slabs[plan.publisher]
            for local_off, remote_off, nbytes in plan.ranges:
                assert 0 <= local_off and local_off + nbytes <= batch.total_bytes <= max_batch_bytes
                assert 0 <= remote_off and remote_off + nbytes <= remote.numel()
                recv[local_off : local_off + nbytes].copy_(remote[remote_off : remote_off + nbytes])
            for seg in plan.segments:
                for unstacked in seg.unstack():
                    val = unstacked.tensor(recv)
                    target = dst[unstacked.name]
                    cov = coverage[unstacked.name]
                    if unstacked.shape == ():
                        target.copy_(val)
                        cov.add_(1)
                    else:
                        sl = tuple(slice(o, o + s) for o, s in zip(unstacked.offset, unstacked.shape, strict=True))
                        target[sl].copy_(val)
                        cov[sl].add_(1)


@pytest.mark.parametrize("mode", ["canonical", "raw"])
@pytest.mark.parametrize("max_batch_bytes", [64, 512, 65536])
def test_snapshot_oracle_dense_2d_and_scalar(mode: str, max_batch_bytes: int):
    """End-to-end byte-exact oracle across dim-0 cuts, dim-1 cuts, 1D biases, and 0D scalars."""
    torch.manual_seed(0)
    full = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(16, 12, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(12, 16, dtype=torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": torch.randn(12, 24, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.randn(12, dtype=torch.float32),
        "model.layers.0.scale": torch.tensor(3.25, dtype=torch.float32),
    }

    # M=2 trainers: trainer 0 and 1 split dim 0 of 2D weights, both replicate 1D + 0D.
    trainer_metas = [[], []]
    trainer_shards = [{}, {}]
    for name, t in full.items():
        if t.ndim == 2:
            mid = t.shape[0] // 2
            for r, (o, s) in enumerate([(0, mid), (mid, t.shape[0] - mid)]):
                trainer_metas[r].append(HFShardMeta(name, t.shape, t.dtype, (o, 0), (s, t.shape[1])))
                trainer_shards[r][(name, (o, 0))] = t[o : o + s].contiguous()
        else:
            for r in range(2):
                trainer_metas[r].append(HFShardMeta(name, t.shape, t.dtype, (0,) * t.ndim, t.shape))
                trainer_shards[r][(name, (0,) * t.ndim)] = t.contiguous()

    layouts = [build_slab_layout(ms, mode=mode, align=16) for ms in trainer_metas]
    slabs = [_pack_slab(layout, shards) for layout, shards in zip(layouts, trainer_shards, strict=True)]

    # N=4 rollout TP ranks: column-parallel q_proj (dim 0), row-parallel o_proj & down_proj (dim 1).
    for tp_rank in range(4):
        boxes = {
            "model.layers.0.self_attn.q_proj.weight": ((tp_rank * 4, 0), (4, 12)),
            "model.layers.0.self_attn.o_proj.weight": ((0, tp_rank * 4), (12, 4)),
            "model.layers.0.mlp.down_proj.weight": ((0, tp_rank * 6), (12, 6)),
            "model.layers.0.input_layernorm.weight": WHOLE,
            "model.layers.0.scale": WHOLE,
        }
        batches = compile_read_batches(layouts, boxes, max_batch_bytes=max_batch_bytes, reader=tp_rank, align=16)
        dst = {k: torch.zeros_like(v) for k, v in full.items()}
        cov = {k: torch.zeros(v.shape, dtype=torch.int32) for k, v in full.items()}
        _execute_batches_into(batches, slabs, max_batch_bytes, dst, cov)

        for name, box in boxes.items():
            if box is WHOLE:
                assert torch.equal(dst[name], full[name])
                assert torch.all(cov[name] == 1)
            else:
                sl = tuple(slice(o, o + s) for o, s in zip(box[0], box[1], strict=True))
                assert torch.equal(dst[name][sl], full[name][sl])
                assert torch.all(cov[name][sl] == 1)
                # Ensure nothing outside requested box was touched.
                outside = cov[name].clone()
                outside[sl] = 0
                assert torch.all(outside == 0)

    # Verify canonical reduces descriptors for dim-1 cuts to 1 per (trainer, tensor).
    boxes_tp0: dict[str, object] = {k: SKIP for k in full}
    boxes_tp0["model.layers.0.mlp.down_proj.weight"] = ((0, 0), (12, 6))
    p = build_read_plan(layouts[0], 0, boxes_tp0)
    if mode == "canonical":
        assert len(p.ranges) == 1
    else:
        assert len(p.ranges) == 6  # one range per row on trainer 0


def test_assign_duplicates_exact_segment_key():
    """Deduplication keys by exact (name, offset, shape), NOT name alone (regression for PR4 bug)."""
    # Trainer 0 holds duplicated box A (rows 0..4) AND unique box B (rows 4..8) of tensor "w".
    # Trainer 1 holds only duplicated box A (rows 0..4) of tensor "w".
    m0 = [
        HFShardMeta("w", (8, 4), torch.float32, (0, 0), (4, 4)),
        HFShardMeta("w", (8, 4), torch.float32, (4, 0), (4, 4)),
    ]
    m1 = [
        HFShardMeta("w", (8, 4), torch.float32, (0, 0), (4, 4)),
    ]
    layouts = [build_slab_layout(m0), build_slab_layout(m1)]

    # Test both reader=0 and reader=1 so trainer 0 is skipped for box A on one of them.
    for reader in (0, 1):
        skips = assign_duplicates(layouts, reader=reader)
        # Box B on trainer 0 must NEVER be skipped!
        assert ("w", (4, 0), (4, 4)) not in skips[0]
        # Exactly one of trainer 0 or trainer 1 skips box A.
        assert (("w", (0, 0), (4, 4)) in skips[0]) ^ (("w", (0, 0), (4, 4)) in skips[1])

        # Verify full reconstruction gets all 8 rows with coverage == 1 everywhere.
        w = torch.arange(32, dtype=torch.float32).view(8, 4)
        slabs = [
            _pack_slab(layouts[0], {("w", (0, 0)): w[:4], ("w", (4, 0)): w[4:]}),
            _pack_slab(layouts[1], {("w", (0, 0)): w[:4]}),
        ]
        batches = compile_read_batches(layouts, None, max_batch_bytes=4096, reader=reader)
        dst = {"w": torch.zeros_like(w)}
        cov = {"w": torch.zeros(w.shape, dtype=torch.int32)}
        _execute_batches_into(batches, slabs, 4096, dst, cov)
        assert torch.equal(dst["w"], w)
        assert torch.all(cov["w"] == 1)


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("max_bytes", [4, 16, 48, 256])
def test_geometric_split_box_covers_exact_region(transposed: bool, max_bytes: int):
    """split_box partitions any 2D/3D box into disjoint contiguous sub-boxes <= max_bytes."""
    shape = (3, 6, 5)
    offset = (1, 2, 0)
    itemsize = 2  # bf16
    pieces = split_box(offset, shape, itemsize, max_bytes, transposed=transposed)
    assert len(pieces) >= 1
    grid = torch.zeros(shape, dtype=torch.int32)
    for p_off, p_shp in pieces:
        assert math.prod(p_shp) * itemsize <= max_bytes
        rel = tuple(slice(po - o, po - o + ps) for po, o, ps in zip(p_off, offset, p_shp, strict=True))
        grid[rel].add_(1)
    assert torch.all(grid == 1)


def test_split_meta_oversized_transposed_is_contiguous():
    """Oversized 2D transposed tensor splits along dim 1 (columns), matching stored layout."""
    meta = HFShardMeta("model.layers.0.self_attn.o_proj.weight", (8, 10), torch.float32, (0, 0), (8, 10))
    # 8 * 10 * 4 = 320 B; max_bytes = 96 B -> 3 columns per piece (3 * 8 * 4 = 96 B).
    subs = split_meta(meta, max_bytes=96, transposed=True)
    assert [s.local_shape for s in subs] == [(8, 3), (8, 3), (8, 3), (8, 1)]
    assert [s.offset for s in subs] == [(0, 0), (0, 3), (0, 6), (0, 9)]


def test_non_contiguous_ep_experts_and_coalescing():
    """Non-contiguous EP experts emit exact multi-box runs instead of pulling unowned experts."""
    torch.manual_seed(7)
    num_experts, inter, hidden = 8, 6, 4
    gate_up = torch.randn(num_experts, 2 * inter, hidden, dtype=torch.bfloat16)
    down = torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16)

    prefix = "model.layers.0"
    gu_name = f"{prefix}.mlp.experts.gate_up_proj"
    dn_name = f"{prefix}.mlp.experts.down_proj"

    # M=2 trainers split experts [0..3] and [4..7].
    t_metas = [
        [
            HFShardMeta(gu_name, gate_up.shape, gate_up.dtype, (0, 0, 0), (4, 2 * inter, hidden)),
            HFShardMeta(dn_name, down.shape, down.dtype, (0, 0, 0), (4, hidden, inter)),
        ],
        [
            HFShardMeta(gu_name, gate_up.shape, gate_up.dtype, (4, 0, 0), (4, 2 * inter, hidden)),
            HFShardMeta(dn_name, down.shape, down.dtype, (4, 0, 0), (4, hidden, inter)),
        ],
    ]
    layouts = [build_slab_layout(ms, mode="canonical", align=16) for ms in t_metas]

    # Pack slabs (gate_up viewed as [2E, I, H]).
    slabs = []
    for r, layout in enumerate(layouts):
        e0 = r * 4
        shards = {
            (gu_name, (2 * e0, 0, 0)): gate_up[e0 : e0 + 4].view(8, inter, hidden).contiguous(),
            (dn_name, (e0, 0, 0)): down[e0 : e0 + 4].contiguous(),
        }
        slabs.append(_pack_slab(layout, shards))

    # Rollout rank owns NON-CONTIGUOUS experts {0, 2, 5, 6} with TP slice on I [3..6)!
    owned = {0, 2, 5, 6}
    boxes: dict[str, object] = {}
    for e in range(num_experts):
        if e in owned:
            boxes[f"{prefix}.mlp.experts.{e}.gate_proj.weight"] = ((3, 0), (3, hidden))
            boxes[f"{prefix}.mlp.experts.{e}.up_proj.weight"] = ((3, 0), (3, hidden))
            boxes[f"{prefix}.mlp.experts.{e}.down_proj.weight"] = ((0, 3), (hidden, 3))
        else:
            boxes[f"{prefix}.mlp.experts.{e}.gate_proj.weight"] = SKIP
            boxes[f"{prefix}.mlp.experts.{e}.up_proj.weight"] = SKIP
            boxes[f"{prefix}.mlp.experts.{e}.down_proj.weight"] = SKIP

    # Verify stacked_boxes emits exact runs: {0}, {2}, {5, 6} -> 3 boxes (NOT WHOLE!).
    gu_runs = moe.stacked_boxes(gu_name, (2 * num_experts, inter, hidden), boxes)
    assert gu_runs == (
        ((0, 3, 0), (2, 3, hidden)),
        ((4, 3, 0), (2, 3, hidden)),
        ((10, 3, 0), (4, 3, hidden)),
    )
    dn_runs = moe.stacked_boxes(dn_name, (num_experts, hidden, inter), boxes)
    assert dn_runs == (
        ((0, 0, 3), (1, hidden, 3)),
        ((2, 0, 3), (1, hidden, 3)),
        ((5, 0, 3), (2, hidden, 3)),
    )

    batches = compile_read_batches(layouts, boxes, max_batch_bytes=4096, reader=0, align=16)
    # Total bytes pulled must equal EXACTLY owned experts' sliced bytes (no unowned experts!).
    pulled_bytes = sum(p.nbytes for b in batches for p in b.plans)
    expected_bytes = len(owned) * (2 * 3 * hidden + hidden * 3) * 2
    assert pulled_bytes == expected_bytes

    # Execute & verify exact values.
    dst = {}
    cov = {}
    for e in owned:
        dst[f"{prefix}.mlp.experts.{e}.gate_proj.weight"] = torch.zeros(inter, hidden, dtype=torch.bfloat16)
        dst[f"{prefix}.mlp.experts.{e}.up_proj.weight"] = torch.zeros(inter, hidden, dtype=torch.bfloat16)
        dst[f"{prefix}.mlp.experts.{e}.down_proj.weight"] = torch.zeros(hidden, inter, dtype=torch.bfloat16)
        cov[f"{prefix}.mlp.experts.{e}.gate_proj.weight"] = torch.zeros(inter, hidden, dtype=torch.int32)
        cov[f"{prefix}.mlp.experts.{e}.up_proj.weight"] = torch.zeros(inter, hidden, dtype=torch.int32)
        cov[f"{prefix}.mlp.experts.{e}.down_proj.weight"] = torch.zeros(hidden, inter, dtype=torch.int32)
    _execute_batches_into(batches, slabs, 4096, dst, cov)

    for e in owned:
        assert torch.equal(dst[f"{prefix}.mlp.experts.{e}.gate_proj.weight"][3:], gate_up[e, 3:inter])
        assert torch.equal(dst[f"{prefix}.mlp.experts.{e}.up_proj.weight"][3:], gate_up[e, inter + 3 :])
        assert torch.equal(dst[f"{prefix}.mlp.experts.{e}.down_proj.weight"][:, 3:], down[e, :, 3:])


def test_stream_windows_collective_lockstep_and_oversized_split():
    """Stream windows keep collective groups in lockstep, split oversized tensors, and reconstruct exact data."""
    torch.manual_seed(42)
    # 3 tensors:
    # - big_embed [16, 8] bf16 (256 B) > bucket_size=128 B, collective=True across ranks 0 & 1 (each holds half=128 B,
    #   actually let's make each rank hold 160 B so even 1 rank's shard exceeds bucket_size=128 B!).
    # - local_a [4, 8] bf16 (64 B), collective=False, only on rank 0 (causes skew before collective group!).
    # - shared_o [8, 8] bf16 (128 B), collective=True across ranks 0 & 1 (split dim 0: 64 B each).
    big_embed = torch.randn(20, 8, dtype=torch.bfloat16)  # 320 B total -> 160 B per rank (> 128 B bucket!)
    local_a = torch.randn(4, 8, dtype=torch.bfloat16)  # 64 B only on rank 0
    shared_o = torch.randn(8, 8, dtype=torch.bfloat16)  # 128 B total -> 64 B per rank
    replicated_norm = torch.randn(8, dtype=torch.float32)  # 32 B replicated on both ranks

    rank0_groups = [
        ExportGroup("local_a", (HFShardMeta("local_a", local_a.shape, local_a.dtype, (0, 0), local_a.shape),), False),
        ExportGroup(
            "g_embed",
            (HFShardMeta("embed.weight", big_embed.shape, big_embed.dtype, (0, 0), (10, 8)),),
            collective=True,
        ),
        ExportGroup(
            "g_o",
            (HFShardMeta("model.layers.0.self_attn.o_proj.weight", shared_o.shape, shared_o.dtype, (0, 0), (4, 8)),),
            collective=True,
        ),
        ExportGroup(
            "norm",
            (HFShardMeta("norm.weight", replicated_norm.shape, replicated_norm.dtype, (0,), replicated_norm.shape),),
            collective=False,
        ),
    ]
    rank1_groups = [
        ExportGroup(
            "norm",
            (HFShardMeta("norm.weight", replicated_norm.shape, replicated_norm.dtype, (0,), replicated_norm.shape),),
            collective=False,
        ),
        ExportGroup(
            "g_embed",
            (HFShardMeta("embed.weight", big_embed.shape, big_embed.dtype, (10, 0), (10, 8)),),
            collective=True,
        ),
        ExportGroup(
            "g_o",
            (HFShardMeta("model.layers.0.self_attn.o_proj.weight", shared_o.shape, shared_o.dtype, (4, 0), (4, 8)),),
            collective=True,
        ),
    ]

    bucket_size = 128
    windows = compile_stream_windows([rank0_groups, rank1_groups], bucket_size=bucket_size, mode="canonical", align=16)

    # Every rank's slab in every window must strictly fit within bucket_size.
    for w in windows:
        for layout in w.layouts:
            assert layout.total_bytes <= bucket_size

    # Collective group heads ("g_embed", "g_o") must appear in the SAME first window on both ranks!
    for gid in ("g_embed", "g_o"):
        first_win = []
        for r in range(2):
            wins_with_gid = [w.window_id for w in windows if any(item.group_id == gid for item in w.pack_items[r])]
            assert wins_with_gid
            first_win.append(wins_with_gid[0])
        assert first_win[0] == first_win[1], f"Collective group {gid} desynchronized: {first_win}"

    # Verify global stream deduplication handles `norm.weight` even when packed in different windows!
    stream_skips = assign_stream_duplicates(windows, reader=0)
    assert (("norm.weight", (0,), (8,)) in stream_skips[0]) ^ (("norm.weight", (0,), (8,)) in stream_skips[1])

    # Simulate streaming execution window-by-window with bounded reader staging <= 96 B.
    rank_tensors = [
        {
            ("local_a", (0, 0)): local_a,
            ("embed.weight", (0, 0)): big_embed[:10],
            ("model.layers.0.self_attn.o_proj.weight", (0, 0)): shared_o[:4],
            ("norm.weight", (0,)): replicated_norm,
        },
        {
            ("embed.weight", (10, 0)): big_embed[10:],
            ("model.layers.0.self_attn.o_proj.weight", (4, 0)): shared_o[4:],
            ("norm.weight", (0,)): replicated_norm,
        },
    ]

    full = {
        "local_a": local_a,
        "embed.weight": big_embed,
        "model.layers.0.self_attn.o_proj.weight": shared_o,
        "norm.weight": replicated_norm,
    }
    dst = {k: torch.zeros_like(v) for k, v in full.items()}
    cov = {k: torch.zeros(v.shape, dtype=torch.int32) for k, v in full.items()}

    reader_max_bytes = 96
    for w in windows:
        slabs = []
        for r in range(2):
            buf = torch.zeros(bucket_size, dtype=torch.uint8)
            for item in w.pack_items[r]:
                src = rank_tensors[r][(item.name, item.source_offset)]
                sub = _slice_tensor(src, item.sub_offset, item.sub_shape)
                if item.segment.transposed:
                    sub = sub.transpose(-1, -2)
                item.segment.view(buf).copy_(sub)
            slabs.append(buf)
        batches = compile_read_batches(
            w.layouts,
            boxes=None,
            max_batch_bytes=reader_max_bytes,
            reader=0,
            align=16,
            skips=stream_skips,
        )
        _execute_batches_into(batches, slabs, reader_max_bytes, dst, cov)

    for k, expected in full.items():
        assert torch.equal(dst[k], expected), f"Mismatch on {k}"
        assert torch.all(cov[k] == 1), f"Coverage mismatch on {k}: {cov[k]}"


def test_stream_windows_detects_collective_cycle():
    """Inconsistent collective ExportGroup order across ranks raises ValueError at plan time."""
    g_a = ExportGroup("A", (HFShardMeta("a", (4, 4), torch.float32, (0, 0), (4, 4)),), collective=True)
    g_b = ExportGroup("B", (HFShardMeta("b", (4, 4), torch.float32, (0, 0), (4, 4)),), collective=True)
    with pytest.raises(ValueError, match="Collective ExportGroup ordering cycle"):
        compile_stream_windows([[g_a, g_b], [g_b, g_a]], bucket_size=1024)


def test_multi_box_request_and_cross_segment_coalesce():
    """Reader can pass a tuple of disjoint boxes for one tensor and adjacent ranges coalesce."""
    t = torch.arange(64, dtype=torch.float32).view(8, 8)
    layout = build_slab_layout([HFShardMeta("w", (8, 8), torch.float32, (0, 0), (8, 8))], mode="canonical", align=1)
    slab = _pack_slab(layout, {("w", (0, 0)): t})

    # Request two adjacent row bands as separate boxes -> coalesced into 1 range!
    boxes = {"w": (((0, 0), (2, 8)), ((2, 0), (2, 8)), ((6, 0), (2, 8)))}
    batches = compile_read_batches([layout], boxes, max_batch_bytes=4096, align=1)
    assert len(batches) == 1
    assert len(batches[0].plans) == 1
    # Boxes [0..2) and [2..4) coalesce into 1 range; [6..8) is a second range -> 2 ranges total!
    assert len(batches[0].plans[0].ranges) == 2

    dst = {"w": torch.zeros_like(t)}
    cov = {"w": torch.zeros(t.shape, dtype=torch.int32)}
    _execute_batches_into(batches, [slab], 4096, dst, cov)
    assert torch.equal(dst["w"][0:4], t[0:4])
    assert torch.equal(dst["w"][6:8], t[6:8])
    assert torch.all(cov["w"][4:6] == 0)


def test_expand_shapes_rejects_gpt_oss_interleaved_layout():
    """Non-v5 stacked expert layout fails loudly in expand_shapes."""
    shapes = {
        "model.layers.0.mlp.experts.gate_up_proj": (16, 64, 128),  # [E, H, 2I] instead of [2E, I, H]
        "model.layers.0.mlp.experts.down_proj": (16, 64, 64),
    }
    with pytest.raises(ValueError, match="does not pair with down_proj"):
        moe.expand_shapes(shapes)


def test_segment_unstack_zero_copy_views():
    """Segment.unstack() yields row-accurate per-expert views for both gate_up_proj and down_proj."""
    dn = torch.arange(2 * 4 * 6, dtype=torch.float32).view(2, 4, 6)
    meta = HFShardMeta("model.layers.0.mlp.experts.down_proj", (2, 4, 6), torch.float32, (0, 0, 0), (2, 4, 6))
    layout = build_slab_layout([meta], mode="canonical", align=DEFAULT_ALIGN)
    slab = _pack_slab(layout, {(meta.name, meta.offset): dn})
    seg: Segment = layout.segments[0]
    assert seg.transposed is True
    unstacked = seg.unstack()
    assert [u.name for u in unstacked] == [
        "model.layers.0.mlp.experts.0.down_proj.weight",
        "model.layers.0.mlp.experts.1.down_proj.weight",
    ]
    for e, u in enumerate(unstacked):
        assert torch.equal(u.tensor(slab), dn[e])


def test_stream_windows_schedules_empty_collective_group_in_lockstep():
    """Empty collective ExportGroups (e.g. non-contributing ETP ranks) stay window-aligned with owners."""
    # Rank 0 owns heavy pre-group + collective ETP row; Rank 1 has empty collective ETP row + trailing group.
    heavy = ExportGroup("pre", (HFShardMeta("p", (8, 8), torch.float32, (0, 0), (8, 8)),), collective=False)
    etp_owner = ExportGroup(
        "etp_row",
        (HFShardMeta("model.layers.0.mlp.experts.0.down_proj.weight", (8, 8), torch.float32, (0, 0), (8, 8)),),
        collective=True,
    )
    etp_empty = ExportGroup("etp_row", (), collective=True)
    tail = ExportGroup("tail", (HFShardMeta("t", (8, 8), torch.float32, (0, 0), (8, 8)),), collective=False)

    # bucket_size fits exactly 1 tensor (256 B) so rank 0 cannot fit pre + etp_row in window 0.
    windows = compile_stream_windows([[heavy, etp_owner], [etp_empty, tail]], bucket_size=256, align=1)
    win_r0 = [w.window_id for w in windows if "etp_row" in w.advance_groups[0]]
    win_r1 = [w.window_id for w in windows if "etp_row" in w.advance_groups[1]]
    assert win_r0 == win_r1 and len(win_r0) == 1
    # tail on rank 1 must not advance ahead of etp_empty.
    win_tail = [w.window_id for w in windows if "tail" in w.advance_groups[1]]
    assert win_tail[0] >= win_r1[0]


def test_gpt_oss_preserve_fused_and_unsplit_partial_gate_up_disable_unstack():
    """preserve_fused=True and unsplit partial gate_up_proj keep unstack_moe=False through slab and read plan."""
    # 1. gpt_oss preserve_fused=True
    gu_gpt = HFShardMeta(
        "model.layers.0.mlp.experts.gate_up_proj",
        (4, 6, 8),
        torch.float32,
        (0, 0, 0),
        (4, 6, 8),
        preserve_fused=True,
    )
    dn_gpt = HFShardMeta(
        "model.layers.0.mlp.experts.down_proj",
        (4, 8, 6),
        torch.float32,
        (0, 0, 0),
        (4, 8, 6),
        preserve_fused=True,
    )
    assert moe.split_gate_up(gu_gpt) is None
    layout = build_slab_layout([gu_gpt, dn_gpt], mode="canonical", align=1)
    for seg in layout.segments:
        assert seg.unstack_moe is False
        assert seg.transposed is False
        assert seg.unstack() == [seg]
    # Reader passing per-expert SKIP entries must NOT drop a preserve_fused tensor.
    boxes = {"model.layers.0.mlp.experts.0.gate_proj.weight": SKIP}
    batches = compile_read_batches([layout], boxes=boxes, max_batch_bytes=1 << 20, align=1)
    got_segs = [seg for b in batches for p in b.plans for seg in p.segments]
    assert [s.name for s in got_segs] == [gu_gpt.name, dn_gpt.name]
    assert all(not s.unstack_moe for s in got_segs)

    # 2. Partial dim-1 gate_up_proj (not split_gate_up-able) also sets unstack_moe=False.
    partial_gu = HFShardMeta(
        "model.layers.1.mlp.experts.gate_up_proj",
        (2, 8, 4),
        torch.float32,
        (0, 0, 0),
        (2, 4, 4),
    )
    layout2 = build_slab_layout([partial_gu], mode="canonical", align=1)
    assert layout2.segments[0].unstack_moe is False
    assert layout2.segments[0].unstack() == [layout2.segments[0]]


def test_compile_read_batches_multi_publisher_whole_bounds_staging_to_one_tensor():
    """Multi-publisher Whole reads complete tensor-by-tensor so peak incomplete staging is <= 1 tensor."""
    n_pubs = 4
    n_tensors = 8
    # Each tensor (16, 4) float32 = 256 B total; each publisher holds 4 rows = 64 B.
    layouts = []
    for pub in range(n_pubs):
        metas = [HFShardMeta(f"layer.{i}.w", (16, 4), torch.float32, (pub * 4, 0), (4, 4)) for i in range(n_tensors)]
        layouts.append(build_slab_layout(metas, mode="canonical", align=1))

    # Tight batch budget (128 B = 2 shards per batch) forces multiple batches across publishers.
    batches = compile_read_batches(layouts, boxes=None, max_batch_bytes=128, reader=0, align=1)
    # Track how many tensors are simultaneously incomplete (have >0 shards received but <16 rows).
    received_rows: dict[str, int] = {}
    max_incomplete = 0
    completed_order: list[str] = []
    for batch in batches:
        for plan in batch.plans:
            for seg in plan.segments:
                received_rows[seg.name] = received_rows.get(seg.name, 0) + seg.shape[0]
                if received_rows[seg.name] == seg.global_shape[0]:
                    del received_rows[seg.name]
                    completed_order.append(seg.name)
                max_incomplete = max(max_incomplete, len(received_rows))

    assert max_incomplete <= 1
    assert completed_order == [f"layer.{i}.w" for i in range(n_tensors)]


def test_compile_read_batches_ring_shifts_multi_batch_publishers():
    """Readers ring-shift publisher partitioning across multi-batch pulls to avoid batch-level incast."""
    full = torch.arange(4 * 8 * 8, dtype=torch.float32).view(32, 8)
    layouts = [
        build_slab_layout(
            [HFShardMeta("w", (32, 8), torch.float32, (r * 8, 0), (8, 8))],
            mode="canonical",
            align=1,
        )
        for r in range(4)
    ]
    slabs = [_pack_slab(layouts[r], {("w", (r * 8, 0)): full[r * 8 : (r + 1) * 8]}) for r in range(4)]
    # Each shard is 8*8*4 = 256 B; max_batch_bytes=512 fits 2 publishers per batch -> 2 batches.
    first_batch_pubs = []
    for reader in range(4):
        batches = compile_read_batches(layouts, {"w": ((0, 0), (32, 8))}, max_batch_bytes=512, reader=reader, align=1)
        assert len(batches) == 2
        first_batch_pubs.append(tuple(p.publisher for p in batches[0].plans))
        dst = {"w": torch.zeros_like(full)}
        cov = {"w": torch.zeros(full.shape, dtype=torch.int32)}
        _execute_batches_into(batches, slabs, 512, dst, cov)
        assert torch.equal(dst["w"], full)
        assert torch.all(cov["w"] == 1)
    assert first_batch_pubs == [(0, 1), (1, 2), (2, 3), (3, 0)]
