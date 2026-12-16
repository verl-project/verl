# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
"""CPU tests of the ``sharded_nixl`` bucket layout and write planning (``sharded_nixl_layout``)."""

import functools

import pytest
import torch

from verl.checkpoint_engine.sharded_nixl_layout import (
    BoxSegment,
    BucketLayout,
    LayoutBuilder,
    ParamEntry,
    build_bucket_layout,
    clip_segments,
    contribution_range,
    contribution_ranges,
    expand_fused_moe_entry,
    index_runs,
    local_entry,
    local_shapes_key,
    merge_box_plans,
    normalize_slices,
    owned_name_filter,
    plan_box_writes,
    plan_indexed_writes,
    plan_rank_local_indexed_writes,
    plan_rank_local_writes,
    plan_writes,
    slices_digest,
    split_indexed_runs_for_expanded,
)
from verl.workers.engine.fsdp.utils.fsdp_utils import unfuse_moe_params
from verl.workers.engine.spec import BlockPlacement, ShardSpec
from verl.workers.rollout.base import RolloutLayout

BF16 = torch.bfloat16


def _entries(spec):
    """``ParamEntry`` list of plain tensors from ``(name, shape, dtype)`` tuples."""
    return [ParamEntry(n, tuple(s), d, n, 0) for n, s, d in spec]


def test_plan_indexed_writes_compacts_runs_across_buckets():
    builder = LayoutBuilder(bucket_size=8, align=2)
    entry = ParamEntry("w", (10,), BF16, "source")
    builder.add(entry)
    layout = builder.build()

    writes = plan_indexed_writes(layout, [entry], index_runs(torch.tensor([6]), torch.tensor([1, 2, 5, 6, 7, 9])))

    assert [(w.bucket_id, w.dst_offset, w.src_offset, w.length) for w in writes] == [
        (0, 2, 0, 4),
        (1, 2, 4, 6),
        (2, 2, 10, 2),
    ]


# ---------------------------------------------------------------- layout


def test_layout_first_fit_and_alignment():
    bucket = 1024
    layout = build_bucket_layout(_entries([("a", (100,), BF16), ("b", (100,), BF16), ("c", (300,), BF16)]), bucket, 256)
    a, b, c = layout.slots
    assert (a.bucket_id, a.offset) == (0, 0)
    assert (b.bucket_id, b.offset) == (0, 256)  # 200 bytes -> aligned up to 256
    assert (c.bucket_id, c.offset) == (1, 0)  # 600 bytes do not fit after 456
    assert layout.num_buckets == 2
    assert layout.total_bytes == 1000


def test_layout_chunks_tensor_larger_than_bucket():
    """A tensor larger than a bucket starts a fresh bucket and is cut into bucket-sized chunks."""
    bucket = 1024
    layout = build_bucket_layout(
        _entries([("s", (10,), BF16), ("big", (1500,), BF16), ("t", (10,), BF16)]), bucket, 256
    )
    slots = layout.slots_by_name["big"]
    assert [(s.bucket_id, s.chunk_offset, s.chunk_size, s.offset) for s in slots] == [
        (1, 0, 1024, 0),
        (2, 1024, 1024, 0),
        (3, 2048, 952, 0),
    ]
    t = layout.slots_by_name["t"][0]
    assert (t.bucket_id, t.offset) == (4, 0)  # 952 aligns up to 1024: no room left in bucket 3
    assert layout.num_buckets == 5


def test_layout_duplicate_names_raise():
    b = LayoutBuilder(1024)
    b.add(ParamEntry("x", (2,), BF16, "x", 0))
    with pytest.raises(ValueError):
        b.add(ParamEntry("x", (2,), BF16, "x", 0))


def test_layout_digest_and_wire_roundtrip():
    e = _entries([("a", (4, 4), BF16), ("b", (7,), torch.float32)])
    l1 = build_bucket_layout(e, 4096)
    l2 = build_bucket_layout(e, 4096)
    l3 = build_bucket_layout(e, 8192)
    assert l1.digest == l2.digest != l3.digest
    rt = BucketLayout.from_wire(l1.to_wire())
    assert rt.digest == l1.digest and rt.slots == l1.slots and rt.entries == l1.entries


# ---------------------------------------------------------------- MoE expansion


def test_expand_fused_moe_matches_unfuse_moe_params():
    """Every per-expert entry's byte range in the fused tensor equals ``unfuse_moe_params``."""
    E, inter, H = 4, 6, 5
    gate_up = torch.randn(E, 2 * inter, H, dtype=BF16)
    down = torch.randn(E, H, inter, dtype=BF16)
    named = [("model.layers.0.mlp.experts.gate_up_proj", gate_up), ("model.layers.0.mlp.experts.down_proj", down)]
    reference = dict(unfuse_moe_params(iter(named), "qwen3_moe"))
    for src_name, t in named:
        entries = expand_fused_moe_entry(src_name, tuple(t.shape), t.dtype, "qwen3_moe")
        flat = t.reshape(-1)
        assert all(e.name in reference for e in entries)
        for e in entries:
            ref = reference[e.name]
            assert tuple(ref.shape) == e.shape
            assert torch.equal(flat[e.src_elem_offset : e.src_elem_offset + e.numel].view(e.shape), ref)
    # gpt_oss keeps the fused layout for inference
    assert (
        len(expand_fused_moe_entry("model.layers.0.mlp.experts.gate_up_proj", (E, 2 * inter, H), BF16, "gpt_oss")) == 1
    )
    assert expand_fused_moe_entry("model.norm.weight", (H,), BF16, "qwen3_moe")[0].name == "model.norm.weight"


# ---------------------------------------------------------------- contribution range / write planning


def _block(full_shape, local_shape, global_offset, contributes=True):
    return ShardSpec(
        full_shape=tuple(full_shape),
        place=BlockPlacement(tuple(local_shape), tuple(global_offset), tuple(full_shape)),
        contributes=contributes,
    )


def test_contribution_range_shard0_and_replicated():
    """Shard(0) block, HSDP replica (no contribution), replicated tensor, unsupported dim-1 cut."""
    itemsize = 2
    spec = _block((8, 4), (2, 4), (4, 0))  # rank holding rows 4..6 of an 8x4 tensor
    assert contribution_range(spec, 8, itemsize) == (4 * 4 * itemsize, 8 * itemsize)
    assert contribution_range(_block((8, 4), (2, 4), (4, 0), contributes=False), 8, itemsize) is None
    rep = ShardSpec(full_shape=(3, 3), place=0, contributes=True)
    assert contribution_range(rep, 9, 4) == (0, 36)
    with pytest.raises(NotImplementedError):
        contribution_range(_block((8, 4), (8, 2), (0, 2)), 16, itemsize)  # dim-1 cut


def _simulate(full_tensors: dict[str, torch.Tensor], world: int, bucket_size: int, fused_model_type=None, owns=None):
    """Shard every tensor along dim 0 across ``world`` ranks and apply each rank's planned writes
    to fake buckets, asserting no two writes overlap. Returns (layout, buckets, entries_by_src)."""
    entries_by_src = {}
    builder = LayoutBuilder(bucket_size, 256)
    for name, t in full_tensors.items():
        es = expand_fused_moe_entry(name, tuple(t.shape), t.dtype, fused_model_type)
        entries_by_src[name] = es
        for e in es:
            builder.add(e)
    layout = builder.build()
    buckets = [bytearray(bucket_size) for _ in range(layout.num_buckets)]
    written = [bytearray(bucket_size) for _ in range(layout.num_buckets)]
    for rank in range(world):
        for name, t in full_tensors.items():
            rows = t.shape[0]
            per = (rows + world - 1) // world
            r0, r1 = min(rank * per, rows), min((rank + 1) * per, rows)
            if r0 >= r1:
                continue
            local = t[r0:r1].contiguous()
            spec = _block(t.shape, local.shape, (r0,) + (0,) * (t.dim() - 1))
            rng = contribution_range(spec, local.numel(), t.element_size())
            u8 = local.reshape(-1).view(torch.uint8).numpy().tobytes()
            for s in plan_writes(layout, entries_by_src[name], rng):
                if owns is not None and not owns(s.name):
                    continue
                buckets[s.bucket_id][s.dst_offset : s.dst_offset + s.length] = u8[
                    s.src_offset : s.src_offset + s.length
                ]
                assert not any(written[s.bucket_id][s.dst_offset : s.dst_offset + s.length]), "overlapping writes"
                written[s.bucket_id][s.dst_offset : s.dst_offset + s.length] = b"\x01" * s.length
    return layout, buckets, entries_by_src


def _reassemble(layout, buckets, name):
    """Concatenate a tensor's chunks from the fake buckets."""
    e = layout.entry_by_name[name]
    raw = bytearray()
    for s in layout.slots_by_name[name]:
        raw += buckets[s.bucket_id][s.offset : s.offset + s.chunk_size]
    return torch.frombuffer(bytes(raw), dtype=e.dtype).view(e.shape) if e.numel else torch.empty(e.shape, dtype=e.dtype)


@pytest.mark.parametrize("world", [1, 2, 3, 4])
def test_end_to_end_reassembly_dense(world):
    torch.manual_seed(0)
    tensors = {
        "embed": torch.randn(37, 16, dtype=BF16),  # uneven split across ranks
        "w1": torch.randn(8, 24, dtype=BF16),
        "big": torch.randn(600, 8, dtype=BF16),  # 9600 bytes > bucket -> chunked
        "bias": torch.randn(5, dtype=torch.float32),
        "tiny": torch.randn(1, 3, dtype=BF16),  # fewer rows than ranks
    }
    layout, buckets, _ = _simulate(tensors, world, bucket_size=4096)
    for name, t in tensors.items():
        assert torch.equal(_reassemble(layout, buckets, name), t), name


@pytest.mark.parametrize("world", [1, 2, 4])
def test_end_to_end_reassembly_fused_moe(world):
    """Sharded fused MoE tensors reassemble into the per-expert tensors of ``unfuse_moe_params``."""
    torch.manual_seed(1)
    E, inter, H = 8, 6, 5
    tensors = {
        "model.layers.0.mlp.experts.gate_up_proj": torch.randn(E, 2 * inter, H, dtype=BF16),
        "model.layers.0.mlp.experts.down_proj": torch.randn(E, H, inter, dtype=BF16),
        "model.layers.0.mlp.gate.weight": torch.randn(E, H, dtype=BF16),
    }
    ref = dict(unfuse_moe_params(iter(tensors.items()), "qwen3_moe"))
    layout, buckets, _ = _simulate(tensors, world, bucket_size=2048, fused_model_type="qwen3_moe")
    assert set(ref) == set(layout.entry_by_name)
    for name, t in ref.items():
        assert torch.equal(_reassemble(layout, buckets, name), t), name


def test_ownership_filter_ep_and_pp():
    rl = RolloutLayout(ep_size=2, ep_rank=1, local_experts={0: [2, 3], 1: [2, 3]}, layer_range=(0, 2))
    owns = owned_name_filter(rl)
    assert owns("model.embed_tokens.weight")
    assert owns("model.layers.0.mlp.experts.2.gate_proj.weight")
    assert not owns("model.layers.0.mlp.experts.0.gate_proj.weight")
    assert owns("model.layers.1.self_attn.q_proj.weight")
    assert not owns("model.layers.2.self_attn.q_proj.weight")  # other pipeline stage
    assert owns("model.layers.5.mlp.experts.0.up_proj.weight") is False
    assert not owns("model.language_model.layers.2.self_attn.q_proj.weight")
    assert owns("model.vision_tower.vision_model.encoder.layers.5.mlp.fc1.weight")  # not pipeline-split
    assert owned_name_filter(None)("anything")
    d = rl.to_dict()
    assert RolloutLayout.from_dict(d) == rl


@functools.cache
def _load_sharded_nixl_engine_mod():
    """Import ``sharded_nixl_checkpoint_engine`` even when ``nixl``/``cupy`` are absent (CPU CI)."""
    try:
        from verl.checkpoint_engine import sharded_nixl_checkpoint_engine as mod

        return mod
    except ImportError:
        pass

    import dataclasses
    import importlib.util
    import sys
    import types
    from pathlib import Path

    from verl.checkpoint_engine.base import CheckpointEngineRegistry

    stub_name = "verl.checkpoint_engine.nixl_checkpoint_engine"
    stub = types.ModuleType(stub_name)

    @dataclasses.dataclass
    class NixlAgentMetadata:
        agent_name: str
        agent_metadata: bytes
        zmq_ip: str
        zmq_port: int

    class NixlAgent:
        pass

    stub.NixlAgentMetadata = NixlAgentMetadata
    stub.NixlAgent = NixlAgent
    path = Path(__file__).resolve().parents[2] / "verl/checkpoint_engine/sharded_nixl_checkpoint_engine.py"
    spec = importlib.util.spec_from_file_location("_sharded_nixl_ce_cpu_test", path)
    mod = importlib.util.module_from_spec(spec)
    prev = sys.modules.get(stub_name)
    try:
        sys.modules[stub_name] = stub
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        # the stub-backed class must not stay registered: other tests expect the recorded import error
        CheckpointEngineRegistry._registry.pop("sharded_nixl", None)
        sys.modules.pop(spec.name, None)
        if prev is None:
            sys.modules.pop(stub_name, None)
        else:
            sys.modules[stub_name] = prev
    return mod


def test_slice_hash_is_64_bit_and_alignment_free():
    """The per-slice checksum is the XOR of the slice's 8-byte words (an 8-bit XOR of its bytes
    misses swapped bytes) and does not depend on where the slice sits in the buffer."""
    _hash_u8_many = _load_sharded_nixl_engine_mod()._hash_u8_many

    torch.manual_seed(0)
    data = torch.randint(0, 256, (37,), dtype=torch.uint8)
    data[0], data[1] = 1, 2
    expect = 0
    for word in torch.cat([data, torch.zeros(3, dtype=torch.uint8)]).view(torch.int64).tolist():
        expect ^= word & (2**64 - 1)
    buf = torch.zeros(64, dtype=torch.uint8)
    buf[3:40] = data
    assert _hash_u8_many(buf, [(3, 37), (0, 0)]) == [expect, 0]
    assert _hash_u8_many(data, [(0, 37)]) == [expect]
    swapped = data.clone()
    swapped[0], swapped[1] = data[1], data[0]
    assert _hash_u8_many(swapped, [(0, 37)]) != [expect]


def test_ownership_filtered_writes_only_touch_owned_slots():
    """Experts the generator does not own are never written."""
    torch.manual_seed(2)
    E, inter, H = 4, 4, 4
    tensors = {
        "model.layers.0.mlp.experts.gate_up_proj": torch.randn(E, 2 * inter, H, dtype=BF16),
        "model.layers.0.mlp.gate.weight": torch.randn(E, H, dtype=BF16),
    }
    owns = owned_name_filter(RolloutLayout(ep_size=2, ep_rank=0, local_experts={0: [0, 1]}))
    layout, buckets, _ = _simulate(tensors, 2, bucket_size=1024, fused_model_type="qwen3_moe", owns=owns)
    ref = dict(unfuse_moe_params(iter(tensors.items()), "qwen3_moe"))
    for name, t in ref.items():
        got = _reassemble(layout, buckets, name)
        if owns(name):
            assert torch.equal(got, t), name
        else:
            assert not torch.equal(got, t) or t.numel() == 0, f"{name} should not have been written"


# ---------------------------------------------------------------- rank-local (TP) boxes
#
# Brute-force reference: fill the full tensor with its own flat indices (torch.arange), so every
# byte that lands anywhere identifies exactly which source element it came from.

I32 = torch.int32


def _gather(src: bytes, segments) -> bytes:
    """Apply BoxSegments to a rank's local shard bytes (what the engine's pack loop does)."""
    out = bytearray()
    for s in segments:
        for j in range(s.nrows):
            o = s.src_offset + j * s.stride
            out += src[o : o + s.row_bytes]
    return bytes(out)


def _flat_ranges(numel: int, world: int, row_len: int | None):
    """Per-rank flat element intervals: FSDP2 Shard(0)-like (row-aligned) when ``row_len`` is
    given, otherwise an even split of the flat elements (not row-aligned)."""
    if row_len:
        rows = numel // row_len
        per = (rows + world - 1) // world
        return [(min(r * per, rows) * row_len, min((r + 1) * per, rows) * row_len) for r in range(world)]
    per = (numel + world - 1) // world
    return [(min(r * per, numel), min((r + 1) * per, numel)) for r in range(world)]


def _check_box(shape, box, world, row_aligned):
    full = torch.arange(int(torch.tensor(shape).prod()), dtype=I32).view(shape)
    e = ParamEntry("w", tuple(shape), I32, "w", 0)
    expected = full[tuple(slice(s, s + n) for s, n in box)].contiguous() if box is not None else full
    exp_bytes = expected.reshape(-1).numpy().tobytes()
    got = bytearray(len(exp_bytes))
    hit = bytearray(len(exp_bytes))
    row_len = shape[-1] if (row_aligned and len(shape) == 2) else None
    flat_u8 = full.reshape(-1).numpy().tobytes()
    for f0, f1 in _flat_ranges(full.numel(), world, row_len):
        if f0 >= f1:
            continue
        run = plan_box_writes(e, box, (f0 * 4, (f1 - f0) * 4))
        # brute force: which box elements (box order) come from [f0, f1)
        want = [i for i, v in enumerate(expected.reshape(-1).tolist()) if f0 <= v < f1]
        if not want:
            assert run is None
            continue
        assert run is not None
        assert len(run.segments) <= 3, run.segments
        assert want == list(range(want[0], want[-1] + 1)), "box ∩ interval must be contiguous in box order"
        assert (run.dst_offset, run.length) == (want[0] * 4, len(want) * 4)
        data = _gather(flat_u8[f0 * 4 : f1 * 4], run.segments)
        assert len(data) == run.length
        got[run.dst_offset : run.dst_offset + run.length] = data
        assert not any(hit[run.dst_offset : run.dst_offset + run.length]), "overlapping runs"
        hit[run.dst_offset : run.dst_offset + run.length] = b"\x01" * run.length
    assert all(hit), "box not fully covered"
    assert bytes(got) == exp_bytes


@pytest.mark.parametrize("world", [1, 2, 3, 4, 5, 7])
@pytest.mark.parametrize("row_aligned", [True, False])
@pytest.mark.parametrize(
    "shape, box",
    [
        ((8, 6), ((2, 3), (0, 6))),  # dim-0 (column-parallel) box
        ((8, 6), ((0, 8), (2, 2))),  # dim-1 (row-parallel) box
        ((8, 6), ((0, 8), (0, 3))),  # dim-1, first half
        ((8, 6), ((0, 8), (3, 3))),  # dim-1, second half
        ((9, 7), ((1, 5), (2, 4))),  # interior box
        ((9, 7), None),  # full tensor
        ((9, 7), ((0, 9), (0, 7))),  # explicit full box
        ((13,), ((4, 6),)),  # 1-D box
        ((5, 1), ((1, 3), (0, 1))),  # single column
        ((1, 11), ((0, 1), (3, 5))),  # single row
    ],
)
def test_plan_box_writes_brute_force(shape, box, world, row_aligned):
    """plan_box_writes vs brute force for every rank of a flat split: one contiguous destination
    run per rank equal to the box elements its interval holds, <= 3 source segments, and the
    union of all ranks' runs reconstructs ``full[box]`` exactly once."""
    _check_box(shape, box, world, row_aligned)


def test_plan_box_writes_random_intervals():
    """Arbitrary (not even-split) intervals over random boxes."""
    g = torch.Generator().manual_seed(0)
    for _ in range(300):
        R, C = (int(x) for x in torch.randint(1, 9, (2,), generator=g))
        r0 = int(torch.randint(0, R, (1,), generator=g))
        c0 = int(torch.randint(0, C, (1,), generator=g))
        nr = int(torch.randint(1, R - r0 + 1, (1,), generator=g))
        nc = int(torch.randint(1, C - c0 + 1, (1,), generator=g))
        cuts = sorted({0, R * C, *(int(x) for x in torch.randint(0, R * C, (3,), generator=g))})
        full = torch.arange(R * C, dtype=I32).view(R, C)
        e = ParamEntry("w", (R, C), I32, "w", 0)
        expected = full[r0 : r0 + nr, c0 : c0 + nc].reshape(-1)
        got = torch.full_like(expected, -1)
        flat = full.reshape(-1).numpy().tobytes()
        for f0, f1 in zip(cuts, cuts[1:], strict=False):
            run = plan_box_writes(e, ((r0, nr), (c0, nc)), (f0 * 4, (f1 - f0) * 4))
            if run is None:
                continue
            assert len(run.segments) <= 3
            data = torch.frombuffer(bytearray(_gather(flat[f0 * 4 : f1 * 4], run.segments)), dtype=I32)
            got[run.dst_offset // 4 : (run.dst_offset + run.length) // 4] = data
        assert torch.equal(got, expected)


def test_plan_rank_local_indexed_writes_matches_boxes():
    """HF-indexed (Megatron) contributions cut into generator boxes: two column-parallel trainer
    ranks against matching column boxes and a row box; back-to-back runs collapse to one slice."""
    R, C = 4, 8
    full = torch.arange(R * C, dtype=I32).view(R, C)
    e = ParamEntry("w", (R, C), I32, "w")
    for box in (((0, R), (0, 4)), ((0, R), (4, 4)), ((1, 2), (0, C))):
        builder = LayoutBuilder(bucket_size=1 << 20, align=8)
        builder.add(local_entry(e, box))
        layout = builder.build()
        boxes = normalize_slices({"w": {"full_shape": [R, C], "box": [list(b) for b in box]}})
        expected = full[box[0][0] : box[0][0] + box[0][1], box[1][0] : box[1][0] + box[1][1]].reshape(-1)
        got = torch.full_like(expected, -1)
        for r in range(2):
            indices = (torch.arange(R)[:, None] * C + torch.arange(r * 4, r * 4 + 4)).reshape(-1)
            values = full.reshape(-1)[indices].numpy().tobytes()
            runs = {"w": index_runs(torch.tensor([indices.numel()]), indices)}
            plan = plan_rank_local_indexed_writes({"w": [e]}, runs, layout, boxes).get("w", [])
            if box[1] == (r * 4, 4):
                assert len(plan) == 1 and len(plan[0].segments) == 1
            for w in plan:
                data = torch.frombuffer(bytearray(_gather(values, w.segments)), dtype=I32)
                got[w.dst_offset // 4 : (w.dst_offset + w.length) // 4] = data
        assert torch.equal(got, expected)


def test_plan_rank_local_indexed_writes_strided_box_is_one_segment():
    """A box narrower than the trainer's column shard (vLLM TP=8 against trainer TP=4) arrives as
    one HF run per row; the rows must coalesce into one strided segment, not one copy per row."""
    R, C = 6, 8
    full = torch.arange(R * C, dtype=I32).view(R, C)
    e = ParamEntry("w", (R, C), I32, "w")
    indices = (torch.arange(R)[:, None] * C + torch.arange(4)).reshape(-1)  # trainer rank 0: columns 0-3
    values = full.reshape(-1)[indices].numpy().tobytes()
    runs = {"w": index_runs(torch.tensor([indices.numel()]), indices)}
    for box in (((0, R), (0, 2)), ((0, R), (2, 2)), ((1, 4), (1, 2))):
        builder = LayoutBuilder(bucket_size=1 << 20, align=8)
        builder.add(local_entry(e, box))
        boxes = normalize_slices({"w": {"full_shape": [R, C], "box": [list(b) for b in box]}})
        (w,) = plan_rank_local_indexed_writes({"w": [e]}, runs, builder.build(), boxes)["w"]
        assert len(w.segments) == 1 and w.segments[0].nrows == box[0][1], w.segments
        expected = full[box[0][0] : box[0][0] + box[0][1], box[1][0] : box[1][0] + box[1][1]].reshape(-1)
        assert torch.equal(torch.frombuffer(bytearray(_gather(values, w.segments)), dtype=I32), expected)


def test_plan_box_writes_fused_moe_entry():
    """A per-expert entry inside a fused source tensor (src_elem_offset != 0): boxes are over the
    expert's own 2-D shape, sources are offsets into the rank's shard of the FUSED tensor."""
    E, inter, H = 3, 4, 6
    fused = torch.arange(E * 2 * inter * H, dtype=I32).view(E, 2 * inter, H)
    entries = expand_fused_moe_entry("model.layers.0.mlp.experts.gate_up_proj", (E, 2 * inter, H), I32, "qwen3_moe")
    flat = fused.reshape(-1).numpy().tobytes()
    world = 4
    for e in entries:
        ref = fused.reshape(-1)[e.src_elem_offset : e.src_elem_offset + e.numel].view(e.shape)
        for box in (((1, 2), (0, H)), ((0, inter), (3, 3))):
            expected = ref[box[0][0] : box[0][0] + box[0][1], box[1][0] : box[1][0] + box[1][1]].reshape(-1)
            got = torch.full_like(expected, -1)
            for f0, f1 in _flat_ranges(fused.numel(), world, None):
                run = plan_box_writes(e, box, (f0 * 4, (f1 - f0) * 4))
                if run is None:
                    continue
                data = torch.frombuffer(bytearray(_gather(flat[f0 * 4 : f1 * 4], run.segments)), dtype=I32)
                got[run.dst_offset // 4 : (run.dst_offset + run.length) // 4] = data
            assert torch.equal(got, expected), (e.name, box)


def test_clip_segments_matches_bytes():
    """clip_segments(segs, lo, hi) gathers exactly bytes [lo, hi) of the dense gather of segs."""
    src = bytes(range(256)) * 2
    segs = (BoxSegment(3, 1, 5, 5), BoxSegment(20, 4, 6, 16), BoxSegment(90, 1, 7, 7))
    dense = _gather(src, segs)
    for lo in range(len(dense)):
        for hi in range(lo + 1, len(dense) + 1):
            clipped = clip_segments(segs, lo, hi)
            assert _gather(src, clipped) == dense[lo:hi], (lo, hi, clipped)
            assert sum(s.nbytes for s in clipped) == hi - lo


def _tp_slices(shapes: dict, tp: int, rank: int, num_kv_heads: int, head_dim: int) -> dict:
    """Tiny Qwen-like TP rules: q/gate/embed dim 0, o/down dim 1, k/v replicated per kv head
    when tp > num_kv_heads, norms absent (full)."""
    out = {}
    for name, shape in shapes.items():
        if name.endswith(("k_proj.weight", "v_proj.weight")):
            if tp >= num_kv_heads:
                blk = rank // (tp // num_kv_heads)
                box = [[blk * head_dim, head_dim], [0, shape[1]]]
            else:
                n = shape[0] // tp
                box = [[rank * n, n], [0, shape[1]]]
        elif name.endswith(("q_proj.weight", "gate_proj.weight", "embed_tokens.weight")):
            n = shape[0] // tp
            box = [[rank * n, n], [0, shape[1]]]
        elif name.endswith(("o_proj.weight", "down_proj.weight")):
            n = shape[1] // tp
            box = [[0, shape[0]], [rank * n, n]]
        else:
            continue
        out[name] = {"full_shape": list(shape), "box": box}
    return out


@pytest.mark.parametrize("trainers", [1, 2, 3])
@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("row_aligned", [True, False])
def test_rank_local_end_to_end(trainers, tp, row_aligned):
    """Full rank-local pipeline on fake buckets: rank-local layout from local shapes (one tensor
    larger than a bucket), per-generator plans for a TP=tp replica plus a second (DP) replica,
    dedupe across generators (merge_box_plans), pack each distinct piece once per trainer, write
    every generator's table entries from the packed pieces, reassemble -> each generator holds
    exactly ``full[box]`` of every tensor. Also checks the dedupe: k/v pieces are shared by
    the TP ranks with identical boxes (num_kv_heads=2 < tp=4) and by the DP replica."""
    torch.manual_seed(3)
    nkv, hd, H = 2, 4, 8
    shapes = {
        "model.embed_tokens.weight": (16, H),
        "model.layers.0.self_attn.q_proj.weight": (4 * hd, H),
        "model.layers.0.self_attn.k_proj.weight": (nkv * hd, H),
        "model.layers.0.self_attn.v_proj.weight": (nkv * hd, H),
        "model.layers.0.self_attn.o_proj.weight": (H, 4 * hd),
        "model.layers.0.mlp.gate_proj.weight": (96, H),  # local 48 x 8 x 4B > 1 KiB bucket at tp=2
        "model.layers.0.mlp.down_proj.weight": (H, 96),
        "model.layers.0.input_layernorm.weight": (H,),
    }
    full = {n: torch.randn(s).to(torch.float32) for n, s in shapes.items()}
    entries_by_src = {n: [ParamEntry(n, tuple(s), torch.float32, n, 0)] for n, s in shapes.items()}
    bucket = 1024
    gens = [_tp_slices(shapes, tp, r, nkv, hd) for r in range(tp)] * 2  # two TP replicas (DP=2)
    assert len({local_shapes_key(s) for s in gens}) == 1
    assert len({slices_digest(s) for s in gens}) == tp
    boxes0 = normalize_slices(gens[0])
    builder = LayoutBuilder(bucket, 256)
    for n, (e,) in entries_by_src.items():
        builder.add(local_entry(e, boxes0[n][1] if n in boxes0 else None))
    layout = builder.build()
    assert any(len(v) > 1 for v in layout.slots_by_name.values()) or tp == 4

    recv = [[bytearray(bucket) for _ in range(layout.num_buckets)] for _ in gens]
    hit = [[bytearray(bucket) for _ in range(layout.num_buckets)] for _ in gens]
    for t in range(trainers):
        ranges, local_u8 = {}, {}
        for n, x in full.items():
            row_len = x.shape[-1] if (row_aligned and x.dim() == 2) else None
            f0, f1 = _flat_ranges(x.numel(), trainers, row_len)[t]
            ranges[n] = (f0 * 4, (f1 - f0) * 4) if f1 > f0 else None
            local_u8[n] = x.reshape(-1)[f0:f1].numpy().tobytes()
        plans = [plan_rank_local_writes(entries_by_src, ranges, layout, normalize_slices(s)) for s in gens]
        merged = merge_box_plans(plans)
        # dedupe: no two merged pieces share a key; never more pieces than the per-gen sum
        keys = [w.key for ws in merged.values() for w in ws]
        assert len(keys) == len(set(keys))
        assert len(keys) <= sum(len(ws) for p in plans for ws in p.values())
        packed = {}
        for src, ws in merged.items():
            for w in ws:
                packed[w.key] = _gather(local_u8[src], w.segments)
                assert len(packed[w.key]) == w.length
        for g, plan in enumerate(plans):
            for ws in plan.values():
                for w in ws:
                    data = packed[w.key]  # every table entry is served from the shared pieces
                    b = recv[g][w.bucket_id]
                    assert not any(hit[g][w.bucket_id][w.dst_offset : w.dst_offset + w.length]), "overlap"
                    hit[g][w.bucket_id][w.dst_offset : w.dst_offset + w.length] = b"\x01" * w.length
                    b[w.dst_offset : w.dst_offset + w.length] = data
        if tp == 4 and trainers == 1:
            k_pieces = merged["model.layers.0.self_attn.k_proj.weight"]
            # 4 TP ranks x 2 replicas share nkv=2 distinct k boxes
            assert len({w.box_key for w in k_pieces}) == nkv
    for g, sl in enumerate(gens):
        for n, x in full.items():
            spec = sl.get(n)
            ref = x[tuple(slice(s, s + c) for s, c in spec["box"])] if spec else x
            got = _reassemble(layout, recv[g], n)
            assert got.shape == ref.shape and torch.equal(got, ref.contiguous()), (g, n)


def test_slices_validation_and_rolloutlayout_roundtrip():
    with pytest.raises(ValueError):
        normalize_slices({"w": {"full_shape": [4, 4], "box": [[2, 3], [0, 4]]}})  # out of bounds
    with pytest.raises(ValueError):
        normalize_slices({"w": {"full_shape": [4, 4], "box": [[0, 2]]}})  # wrong ndim
    sl = {"w": {"full_shape": [4, 4], "box": [[0, 2], [0, 4]]}}
    rl = RolloutLayout(
        tp_size=2, wire_formats=["named_tensors", "rank_local_named_tensors"], slices=sl, slice_digest=slices_digest(sl)
    )
    assert RolloutLayout.from_dict(rl.to_dict()) == rl
    old = RolloutLayout.from_dict({"tp_size": 1, "tp_rank": 0, "local_experts": {}})  # no rank-local fields
    assert old.wire_formats == ["named_tensors"] and old.slices is None and old.slice_digest == ""
    with pytest.raises(ValueError):
        plan_rank_local_writes(
            {"w": [ParamEntry("w", (4, 6), BF16, "w", 0)]}, {"w": (0, 48)}, {"w": []}, normalize_slices(sl)
        )


def test_contribution_ranges_multidim_blocks():
    """contribution_ranges handles flat-contiguous, replicated, non-contributing, and multi-dim blocks."""
    isz = 2
    assert contribution_ranges(_block((8, 4), (2, 4), (4, 0)), 8, isz) == [(4 * 4 * isz, 0, 8 * isz)]
    assert contribution_ranges(_block((8, 4), (2, 4), (4, 0), contributes=False), 8, isz) == []
    assert contribution_ranges(_block((8, 4), (0, 4), (8, 0)), 0, isz) == []
    assert contribution_ranges(ShardSpec(full_shape=(3, 3), place=0, contributes=True), 9, 4) == [(0, 0, 36)]

    # 2-D dim-1 cut: (4, 6) -> local (4, 2) at offset (0, 4) => 4 runs of 2 elems
    ranges_2d = contribution_ranges(_block((4, 6), (4, 2), (0, 4)), 8, isz)
    assert ranges_2d == [((r * 6 + 4) * isz, r * 2 * isz, 2 * isz) for r in range(4)]

    # 3-D [Shard(0), Shard(1)] (VeOmni ep_fsdp > 1): (4, 8, 6) -> local (2, 4, 6) at offset (2, 4, 0)
    ranges_3d = contribution_ranges(_block((4, 8, 6), (2, 4, 6), (2, 4, 0)), 48, isz)
    assert ranges_3d == [(((2 + e) * 48 + 4 * 6) * isz, e * 24 * isz, 24 * isz) for e in range(2)]

    # 3-D dim-2 cut: (2, 3, 4) -> local (2, 3, 2) at offset (0, 0, 2) => 6 runs of 2 elems
    ranges_d2 = contribution_ranges(_block((2, 3, 4), (2, 3, 2), (0, 0, 2)), 12, isz)
    assert ranges_d2 == [
        (((i * 3 + j) * 4 + 2) * isz, (i * 3 + j) * 2 * isz, 2 * isz) for i in range(2) for j in range(3)
    ]


@pytest.mark.parametrize("ep,ep_fsdp", [(2, 2), (2, 4), (4, 2)])
@pytest.mark.parametrize("bucket_size", [512, 2048])
def test_multidim_veomni_ep_fsdp_named_and_rank_local(ep: int, ep_fsdp: int, bucket_size: int):
    """VeOmni ep_fsdp > 1 ([Shard(0), Shard(1)] on 3-D fused MoE + dim-1 cut on 2-D dense)
    reassembles bit-exact without overlapping writes in both named_tensors and rank_local modes."""
    torch.manual_seed(17)
    num_experts, inter_dim, hidden_dim = 8, 16, 12  # gate_up: (8, 32, 12), down: (8, 12, 16)
    full = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(16, 12, dtype=BF16),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(12, 16, dtype=BF16),
        "model.layers.0.mlp.experts.gate_up_proj": torch.randn(num_experts, 2 * inter_dim, hidden_dim, dtype=BF16),
        "model.layers.0.mlp.experts.down_proj": torch.randn(num_experts, hidden_dim, inter_dim, dtype=BF16),
    }

    # Build named_tensors layout
    builder = LayoutBuilder(bucket_size, 256)
    entries_by_src = {}
    for name, t in full.items():
        es = expand_fused_moe_entry(name, tuple(t.shape), t.dtype)
        entries_by_src[name] = es
        for e in es:
            builder.add(e)
    named_layout = builder.build()

    # Construct trainer shards: (ep_rank, fsdp_rank) grid of size ep * ep_fsdp, plus 1 HSDP duplicate
    world_ranks = [(er, fr, True) for er in range(ep) for fr in range(ep_fsdp)] + [(0, 0, False)]
    buckets = [bytearray(bucket_size) for _ in range(named_layout.num_buckets)]
    written = [bytearray(bucket_size) for _ in range(named_layout.num_buckets)]

    per_rank_shards: list[tuple[dict[str, list[tuple[int, int, int]]], dict[str, bytes]]] = []
    for er, fr, contributes in world_ranks:
        rank_ranges: dict[str, list[tuple[int, int, int]]] = {}
        rank_u8: dict[str, bytes] = {}
        for name, t in full.items():
            if t.dim() == 3:
                e_per = t.shape[0] // ep
                d1_per = t.shape[1] // ep_fsdp
                e0, d10 = er * e_per, fr * d1_per
                local = t[e0 : e0 + e_per, d10 : d10 + d1_per, :].contiguous()
                spec = _block(t.shape, local.shape, (e0, d10, 0), contributes=contributes)
            else:
                # 2-D dense sharded on dim 0 by ep and dim 1 by ep_fsdp
                r_per = t.shape[0] // ep
                c_per = t.shape[1] // ep_fsdp
                r0, c0 = er * r_per, fr * c_per
                local = t[r0 : r0 + r_per, c0 : c0 + c_per].contiguous()
                spec = _block(t.shape, local.shape, (r0, c0), contributes=contributes)
            rngs = contribution_ranges(spec, local.numel(), t.element_size())
            u8 = local.reshape(-1).view(torch.uint8).numpy().tobytes()
            rank_ranges[name] = rngs
            rank_u8[name] = u8
            for s in plan_writes(named_layout, entries_by_src[name], rngs):
                buckets[s.bucket_id][s.dst_offset : s.dst_offset + s.length] = u8[
                    s.src_offset : s.src_offset + s.length
                ]
                assert not any(written[s.bucket_id][s.dst_offset : s.dst_offset + s.length]), "overlapping writes"
                written[s.bucket_id][s.dst_offset : s.dst_offset + s.length] = b"\x01" * s.length
        per_rank_shards.append((rank_ranges, rank_u8))

    # Verify named_tensors bit-exact reassembly for every expanded tensor
    for name, t in full.items():
        if name.endswith("gate_up_proj"):
            for e in range(num_experts):
                gate_name = f"model.layers.0.mlp.experts.{e}.gate_proj.weight"
                up_name = f"model.layers.0.mlp.experts.{e}.up_proj.weight"
                assert torch.equal(_reassemble(named_layout, buckets, gate_name), t[e, :inter_dim])
                assert torch.equal(_reassemble(named_layout, buckets, up_name), t[e, inter_dim:])
        elif name.endswith("down_proj"):
            for e in range(num_experts):
                down_name = f"model.layers.0.mlp.experts.{e}.down_proj.weight"
                assert torch.equal(_reassemble(named_layout, buckets, down_name), t[e])
        else:
            assert torch.equal(_reassemble(named_layout, buckets, name), t)

    # Now verify rank_local_named_tensors (TP=2 boxes on dense + EP=2 expert ownership)
    tp = 2
    gen_slices = [
        {
            "model.layers.0.self_attn.q_proj.weight": {"full_shape": [16, 12], "box": [[r * 8, 8], [0, 12]]},
            "model.layers.0.self_attn.o_proj.weight": {"full_shape": [12, 16], "box": [[0, 12], [r * 8, 8]]},
        }
        for r in range(tp)
    ]
    gen_owns = [
        owned_name_filter(
            RolloutLayout(
                tp_size=tp, tp_rank=r, ep_size=2, ep_rank=r, local_experts={0: list(range(r * 4, (r + 1) * 4))}
            )
        )
        for r in range(tp)
    ]
    boxes0 = normalize_slices(gen_slices[0])
    rl_builder = LayoutBuilder(bucket_size, 256)
    for es in entries_by_src.values():
        for e in es:
            rl_builder.add(local_entry(e, boxes0[e.name][1] if e.name in boxes0 else None))
    rl_layout = rl_builder.build()

    recv = [[bytearray(bucket_size) for _ in range(rl_layout.num_buckets)] for _ in range(tp)]
    hit = [[bytearray(bucket_size) for _ in range(rl_layout.num_buckets)] for _ in range(tp)]
    for rank_ranges, rank_u8 in per_rank_shards:
        plans = [
            plan_rank_local_writes(entries_by_src, rank_ranges, rl_layout, normalize_slices(gen_slices[g]), gen_owns[g])
            for g in range(tp)
        ]
        merged = merge_box_plans(plans)
        packed = {w.key: _gather(rank_u8[src], w.segments) for src, ws in merged.items() for w in ws}
        for g, plan in enumerate(plans):
            for ws in plan.values():
                for w in ws:
                    b = recv[g][w.bucket_id]
                    assert not any(hit[g][w.bucket_id][w.dst_offset : w.dst_offset + w.length]), "overlap"
                    hit[g][w.bucket_id][w.dst_offset : w.dst_offset + w.length] = b"\x01" * w.length
                    b[w.dst_offset : w.dst_offset + w.length] = packed[w.key]

    gate_up_ref = full["model.layers.0.mlp.experts.gate_up_proj"]
    down_ref = full["model.layers.0.mlp.experts.down_proj"]
    for g in range(tp):
        sl = gen_slices[g]
        for qn in ("model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.o_proj.weight"):
            box = sl[qn]["box"]
            ref = full[qn][tuple(slice(s, s + c) for s, c in box)].contiguous()
            assert torch.equal(_reassemble(rl_layout, recv[g], qn), ref)
        for e in range(g * 4, (g + 1) * 4):
            gate_name = f"model.layers.0.mlp.experts.{e}.gate_proj.weight"
            up_name = f"model.layers.0.mlp.experts.{e}.up_proj.weight"
            down_name = f"model.layers.0.mlp.experts.{e}.down_proj.weight"
            assert torch.equal(_reassemble(rl_layout, recv[g], gate_name), gate_up_ref[e, :inter_dim])
            assert torch.equal(_reassemble(rl_layout, recv[g], up_name), gate_up_ref[e, inter_dim:])
            assert torch.equal(_reassemble(rl_layout, recv[g], down_name), down_ref[e])


# ---------------------------------------------------------------- retry quiescence & guards


class _FakeNixlAgent:
    """Minimal ``NixlAgent`` stand-in backed by an inproc ZMQ PULL socket for ``prepare`` tests."""

    def __init__(self, name: str):
        import asyncio
        from collections import defaultdict, deque

        import zmq
        import zmq.asyncio

        self.agent_name = name
        self._ctx = zmq.asyncio.Context()
        self.socket = self._ctx.socket(zmq.PULL)
        self.socket.bind(f"inproc://snx-test-{name}-{id(self)}")
        self.messages: dict[str, asyncio.Queue] = defaultdict(asyncio.Queue)
        self._notifs: dict[str, deque[bytes]] = defaultdict(deque)

    def close(self):
        self.socket.close(0)
        self._ctx.term()

    def get_agent_metadata(self):
        mod = _load_sharded_nixl_engine_mod()
        return mod.NixlAgentMetadata(self.agent_name, b"meta", "127.0.0.1", 0)

    def add_remote_agent(self, meta):
        return meta.agent_name

    def remove_remote_agent(self, name):
        pass

    def get_new_notifs(self):
        out = {k: list(v) for k, v in self._notifs.items() if v}
        self._notifs.clear()
        return out

    async def read_message(self, peer: str):
        return await self.messages[peer].get()


def _cpu_engine(name: str, **kwargs):
    """A ``device="cpu"`` engine on a ``_FakeNixlAgent``, with its staging buffers set so ``prepare``
    allocates none (pinned host memory needs a GPU driver)."""
    eng = _load_sharded_nixl_engine_mod().ShardedNixlCheckpointEngine(bucket_size=1024, device="cpu", **kwargs)
    eng.agent = _FakeNixlAgent(name)
    eng.bufs = [torch.zeros(1024, dtype=torch.uint8) for _ in range(eng.num_buffers)]
    eng.buf_descs = [(buf.data_ptr(), 1024, 0) for buf in eng.bufs]
    return eng


def test_quiesce_waits_for_proc_transfers_before_reuse():
    """``prepare`` on retry must wait for active ``PROC`` WRITEs to finish before releasing handles
    or draining notifications, so staging buffers are not reused under an in-flight DMA."""
    mod = _load_sharded_nixl_engine_mod()
    eng = _cpu_engine("trainer0", notif_timeout_s=1.0)
    agent = eng.agent
    try:
        polls = 0
        released = []
        handle = object()

        def check_xfer_state(h):
            nonlocal polls
            assert h is handle
            polls += 1
            if polls < 3:
                return "PROC"
            # Emulate UCX posting the trailing notification as the WRITE completes.
            agent._notifs["gen0"].append(b"ACK" + mod._ACK_HDR.pack(1, 0))
            return "DONE"

        def release_xfer_handle(h):
            assert h is handle and polls >= 3, "released while the WRITE was still running"
            released.append(h)

        agent.check_xfer_state = check_xfer_state
        agent.release_xfer_handle = release_xfer_handle
        eng._inflight[0] = [handle]

        meta = eng.prepare()

        assert polls == 3 and released == [handle] and eng._inflight == {}
        assert agent.get_new_notifs() == {}
        assert meta.attempt == 1
    finally:
        agent.close()


def test_quiesce_keeps_running_transfer_and_blocks_retry():
    """A WRITE still running at the deadline is never released (UCX can only try to cancel it, and it
    may still land): ``prepare`` raises and keeps the handle until a later ``prepare`` finds it stopped."""
    eng = _cpu_engine("trainer0", notif_timeout_s=0.01)
    try:
        handle, state, released = object(), ["PROC"], []
        eng.agent.check_xfer_state = lambda h: state[0]
        eng.agent.release_xfer_handle = released.append
        eng._inflight[0] = [handle]

        for _ in range(2):
            with pytest.raises(RuntimeError, match="still running"):
                eng.prepare()
            assert eng._inflight == {0: [handle]} and released == []

        state[0] = "DONE"
        eng.prepare()
        assert eng._inflight == {} and released == [handle]
    finally:
        eng.agent.close()


def test_retry_same_global_steps_uses_distinct_sync_id_and_ignores_late_notifs():
    """Retrying the same ``global_steps`` advances the attempt half of the 64-bit sync ID so delayed
    notifications and ZMQ messages from the failed attempt cannot match the retry, while a step
    mismatch within the same attempt still reaches the callers' sync-id checks."""
    import asyncio

    mod = _load_sharded_nixl_engine_mod()
    cls = mod.ShardedNixlCheckpointEngine
    t_eng = _cpu_engine("t0", is_master=True, notif_timeout_s=1.0)
    g_eng = _cpu_engine("g0", notif_timeout_s=1.0)
    g_agent = g_eng.agent

    def _connect():
        metas = [t_eng.prepare(), g_eng.prepare()]
        tkw, gkw = cls.build_topology(1, 1, metas)
        t_eng.init_process_group(**{k: v[0] for k, v in tkw.items()})
        g_eng.init_process_group(**{k: v[0] for k, v in gkw.items()})

    try:
        _connect()
        s1_t, s1_g = t_eng._next_sync_id(global_steps=1), g_eng._next_sync_id(global_steps=1)
        assert s1_t == s1_g

        # Retry the same global_steps=1 after a failure.
        _connect()
        s2_t, s2_g = t_eng._next_sync_id(global_steps=1), g_eng._next_sync_id(global_steps=1)
        assert s2_t == s2_g and s2_t != s1_t and (s2_t >> 32) > (s1_t >> 32)

        # Attempt-1 traffic arriving after prepare() is dropped; attempt-2 traffic for another step is
        # kept (parked or returned), so a version mismatch still fails fast instead of timing out.
        stale_snx = b"SNX" + mod._SNX_HDR.pack(s1_t, 0, 0, 0)
        other_step_snx = b"SNX" + mod._SNX_HDR.pack(s2_t + 1, 0, 0, 0)
        fresh_snx = b"SNX" + mod._SNX_HDR.pack(s2_t, 0, 0, 0)
        g_agent._notifs["t0"].extend([stale_snx, other_step_snx, fresh_snx])
        assert asyncio.run(g_eng._wait_notif("t0", b"SNX", s2_g, 0, 1.0)) == fresh_snx
        assert list(g_eng._notifs.values()) == [other_step_snx]

        g_agent.messages["t0"].put_nowait({"type": "hashes", "sync": s1_t, "k": 0, "rank": 0, "hashes": []})
        g_agent.messages["t0"].put_nowait({"type": "sync", "sync": s2_t + 1})
        assert asyncio.run(g_eng._read("t0", "sync", 1.0))["sync"] == s2_t + 1
    finally:
        t_eng.agent.close()
        g_agent.close()


def test_sharded_nixl_rejects_quantized_rollout_and_qat():
    """``sharded_nixl``'s shard export bypasses the trainer-side rollout weight quantizer, so a quantized
    checkpoint (also one under ``text_config``) or QAT must fail at startup; BF16 and other backends pass."""
    from types import SimpleNamespace

    from verl.workers.qat import dispatch_rollout_weight_quantizer

    def _rollout(backend="sharded_nixl"):
        return SimpleNamespace(
            name="vllm",
            checkpoint_engine=SimpleNamespace(backend=backend),
            quantization=SimpleNamespace(linear=None, moe=None, ignore=[], config_file=None),
        )

    def _model(quantization_config=None, text_config=None, model_type="deepseek_v4"):
        hf_config = SimpleNamespace(
            model_type=model_type, quantization_config=quantization_config, text_config=text_config
        )
        return SimpleNamespace(local_path="/model", hf_config=hf_config)

    fp8 = {"quant_method": "fp8"}
    assert dispatch_rollout_weight_quantizer(model_config=_model(), rollout_config=_rollout()) is None
    # DeepSeek-V4's native FP8 still passes through for the other backends
    assert dispatch_rollout_weight_quantizer(model_config=_model(fp8), rollout_config=_rollout("nixl")) is not None
    vlm = _model(text_config=SimpleNamespace(model_type="qwen3", quantization_config=fp8), model_type="qwen3_vl")
    for model, qat in ((_model(fp8), None), (vlm, None), (_model(fp8), SimpleNamespace(enable=True, mode="fp8"))):
        with pytest.raises(NotImplementedError, match="sharded_nixl"):
            dispatch_rollout_weight_quantizer(model_config=model, rollout_config=_rollout(), qat_config=qat)


@pytest.mark.parametrize("model", [{"lora_rank": 8}, {"lora_rank": 8, "lora": {"merge": True}}, {"lora": {"rank": 8}}])
def test_sharded_nixl_rejects_lora_at_config_validation(model, monkeypatch):
    """Shard export bypasses the trainer-side LoRA merge and adapter export, so ``validate_config``
    rejects LoRA (FSDP's ``lora_rank``, merged or not, and Megatron's ``lora.rank``) with ``sharded_nixl``
    before Ray starts or any model loads; other backends still accept it."""
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from verl.trainer.utils import config as config_mod

    monkeypatch.setattr(config_mod, "omega_conf_to_dataclass", lambda cfg: SimpleNamespace(validate=lambda *a: None))

    def _validate(backend):
        rollout = {"name": "sglang", "val_kwargs": {"do_sample": False}, "checkpoint_engine": {"backend": backend}}
        cfg = OmegaConf.create(
            {
                "data": {"train_batch_size": 4},
                "algorithm": {},
                "trainer": {"n_gpus_per_node": 1, "nnodes": 1},
                "actor_rollout_ref": {
                    "actor": {"use_dynamic_bsz": True, "policy_loss": {}},
                    "model": model,
                    "rollout": rollout,
                },
            }
        )
        config_mod.validate_config(cfg, use_reference_policy=False, use_critic=False)

    _validate("nixl")
    with pytest.raises(NotImplementedError, match="LoRA"):
        _validate("sharded_nixl")


def test_fsdp_shard_export_rejects_lora():
    """``FSDPEngine.get_per_tensor_param_shard`` rejects a LoRA actor even when ``validate_config`` is skipped."""
    from types import SimpleNamespace

    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    with pytest.raises(NotImplementedError, match="LoRA"):
        FSDPEngine.get_per_tensor_param_shard(SimpleNamespace(_is_lora=True))


def test_rollout_layout_sent_until_a_sync_confirms_it():
    """Steady-state hellos carry only the digest of the generator's ``RolloutLayout``, not its per-tensor
    slices, and the trainer keeps using its cached copy. After a sync the generator missed, one where a
    trainer lacked the layout (that sync fails instead of planning without it), or a layout change, the
    generator sends the full layout again."""
    import asyncio
    from types import SimpleNamespace

    cls = _load_sharded_nixl_engine_mod().ShardedNixlCheckpointEngine
    t_eng = _cpu_engine("t0", is_master=True, notif_timeout_s=0.2)
    g_eng = _cpu_engine("g0", notif_timeout_s=0.2)
    agents = {"t0": t_eng.agent, "g0": g_eng.agent}
    hellos = []

    def _sender(src):
        def send_message(peer, msg):
            if msg["type"] == "hello":
                hellos.append(msg)
            agents[peer].messages[src].put_nowait(msg)

        return send_message

    t_eng.agent.send_message, g_eng.agent.send_message = _sender("t0"), _sender("g0")
    slices = {"model.layers.0.w": {"full_shape": [4, 4], "box": [[0, 2], [0, 4]]}}
    rank_local = ["named_tensors", "rank_local_named_tensors"]
    g_eng.set_rollout_layout(RolloutLayout(tp_size=2, wire_formats=rank_local, slices=slices))
    empty_model = SimpleNamespace(get_per_tensor_param_shard=lambda: (iter(()), None))

    async def _receive(step):
        async for _ in g_eng._receive_chunks(step):
            pass

    def _sync(step):
        tkw, gkw = cls.build_topology(1, 1, [t_eng.prepare(), g_eng.prepare()])
        t_eng.init_process_group(**{k: v[0] for k, v in tkw.items()})
        g_eng.init_process_group(**{k: v[0] for k, v in gkw.items()})

        async def _both():
            return await asyncio.gather(t_eng.send_weights(empty_model, step), _receive(step), return_exceptions=True)

        return asyncio.run(_both())

    def _ok(step):
        return not any(isinstance(r, Exception) for r in _sync(step))

    try:
        assert _ok(1) and hellos[-1]["layout"]["slices"] == slices
        assert _ok(2) and "layout" not in hellos[-1]
        assert hellos[-1]["layout_digest"] == g_eng._rollout_layout_digest
        # the trainer still plans from its cached copy, rank-local shapes included
        assert t_eng.peers["g0"].layout.slices == slices and t_eng.active_wire_format == "rank_local_named_tensors"

        # a sync without g0 drops its layout on the trainer; g0 sees the attempt gap and resends it
        t_eng.prepare()
        t_eng.init_process_group(role="trainer", rank=0, world_size=1, peers=[], num_trainers=1)
        assert _ok(3) and "layout" in hellos[-1]

        # the trainer drops it without g0 missing a sync: that sync fails, the retry resends the layout
        t_eng.init_process_group(role="trainer", rank=0, world_size=1, peers=[], num_trainers=1)
        t_res, _g_res = _sync(4)
        assert isinstance(t_res, RuntimeError) and "cached rollout layout" in str(t_res)
        assert _ok(4) and "layout" in hellos[-1]

        # a changed layout has a new digest: it is sent once, then cached again
        new_slices = {"model.layers.0.w": {"full_shape": [4, 4], "box": [[2, 2], [0, 4]]}}
        g_eng.set_rollout_layout(RolloutLayout(tp_size=2, tp_rank=1, wire_formats=rank_local, slices=new_slices))
        assert _ok(5) and hellos[-1]["layout"]["slices"] == new_slices
        assert _ok(6) and "layout" not in hellos[-1] and t_eng.peers["g0"].layout.slices == new_slices
    finally:
        t_eng.agent.close()
        g_eng.agent.close()


def test_named_mode_grows_staging_buffer_for_padded_multirun_writes():
    """In named_tensors mode, multi-run slices padded to 8-byte alignment can exceed ``bucket_size``
    even when the tensors fit in one receiver bucket; the trainer grows its staging buffers while
    keeping the receiver bucket size unchanged."""
    import asyncio
    import ctypes
    from types import SimpleNamespace

    mod = _load_sharded_nixl_engine_mod()
    bucket_size = 1 << 20  # 1 MiB
    t_eng = mod.ShardedNixlCheckpointEngine(bucket_size=bucket_size, is_master=True, device="cpu", notif_timeout_s=1.0)
    g_eng = mod.ShardedNixlCheckpointEngine(bucket_size=bucket_size, device="cpu", notif_timeout_s=1.0)
    t_eng.agent, g_eng.agent = _FakeNixlAgent("t0"), _FakeNixlAgent("g0")

    def _alloc_unpinned(eng):
        def _alloc(nbytes):
            for _ in range(eng.num_buffers):
                buf = torch.zeros(nbytes, dtype=torch.uint8)
                eng.bufs.append(buf)
                eng.reg_descs.append(object())
                eng.buf_descs.append((buf.data_ptr(), nbytes, 0))

        return _alloc

    t_eng._alloc_buffers = _alloc_unpinned(t_eng)
    g_eng._alloc_buffers = _alloc_unpinned(g_eng)
    t_eng.agent.deregister_memory = lambda _rd: None
    g_eng.agent.deregister_memory = lambda _rd: None

    agents = {"t0": t_eng.agent, "g0": g_eng.agent}
    for src, ag in agents.items():
        ag.send_message = lambda peer, msg, _s=src: agents[peer].messages[_s].put_nowait(msg)
        ag.send_notif = lambda peer, notif, _s=src: agents[peer]._notifs[_s].append(notif)
        ag.get_xfer_descs = lambda descs, mem_type=None: list(descs)
        ag.check_xfer_state = lambda _h: "DONE"
        ag.release_xfer_handle = lambda _h: None

    def _init_xfer(op, local_descs, remote_descs, peer, notif):
        assert op == "WRITE"
        return (local_descs, remote_descs, peer, notif)

    def _transfer(h):
        local_descs, remote_descs, peer, notif = h
        for (laddr, length, _ldev), (raddr, rlen, _rdev) in zip(local_descs, remote_descs, strict=True):
            assert length == rlen
            ctypes.memmove(raddr, laddr, length)
        agents[peer]._notifs["t0"].append(notif)
        return "DONE"

    t_eng.agent.initialize_xfer = _init_xfer
    t_eng.agent.transfer = _transfer

    # (65, 2) BF16 sharded to (65, 1) -> 65 runs of 2 bytes each: 260 B in receiver (aligned to 512 B),
    # 65 * 8 = 520 B in trainer staging. Follow with (bucket_size - 512) B so both fit in 1 receiver bucket
    # while trainer staging needs bucket_size + 8 bytes.
    w0_local = torch.arange(65, dtype=torch.int16).view(torch.bfloat16).reshape(65, 1)
    w1_full = torch.arange((bucket_size - 512) // 2, dtype=torch.int32).to(torch.bfloat16)
    records = [
        ("model.layers.0.w0", w0_local.reshape(-1), _block((65, 2), (65, 1), (0, 0))),
        ("model.layers.0.w1", w1_full.reshape(-1), ShardSpec(full_shape=tuple(w1_full.shape), place=0)),
    ]
    fake_trainer = SimpleNamespace(get_per_tensor_param_shard=lambda: (iter(records), None))

    try:
        tkw, gkw = mod.ShardedNixlCheckpointEngine.build_topology(1, 1, [t_eng.prepare(), g_eng.prepare()])
        t_eng.init_process_group(**{k: v[0] for k, v in tkw.items()})
        g_eng.init_process_group(**{k: v[0] for k, v in gkw.items()})

        received: dict[str, torch.Tensor] = {}

        async def _recv():
            async for meta, buf in g_eng._receive_chunks(1):
                received[meta.name] = buf.view(meta.dtype).view(meta.shape).clone()

        async def _run():
            await asyncio.gather(t_eng.send_weights(fake_trainer, 1), _recv())

        asyncio.run(_run())

        assert t_eng.active_wire_format == "named_tensors"
        assert t_eng.bucket_size == bucket_size and g_eng.bucket_size == bucket_size
        assert t_eng.bufs[0].numel() > bucket_size and g_eng.bufs[0].numel() == bucket_size
        assert torch.equal(received["model.layers.0.w0"][:, :1], w0_local)
        assert torch.equal(received["model.layers.0.w1"], w1_full)
    finally:
        t_eng.agent.close()
        g_eng.agent.close()


@pytest.mark.parametrize("rank_local", [False, True])
def test_empty_etp_rank_sends_completed_buckets_before_next_collective(rank_local):
    """An empty ETP rank must not run ahead while the owner waits for ACK(0)."""
    import asyncio
    from types import SimpleNamespace

    mod = _load_sharded_nixl_engine_mod()
    ce = _cpu_engine("empty")
    ce.rank, ce.role, ce.num_trainers = 1, "trainer", 2
    peer = mod._Peer(None, "gen", 0, owns=lambda _: True)
    if rank_local:
        peer.layout = RolloutLayout(tp_size=1, slices={})
        peer.shapes_key = "local"
    ce.peer_order, ce.peers = ["gen"], {"gen": peer}
    sent = []

    async def hello(*args):
        return {"sync": 0, "layout_digest": None}

    async def ack(peer, kind, sync, bucket, timeout):
        assert bucket in sent

    ce._read, ce._wait_notif = hello, ack
    ce.agent.send_message = lambda *args: None
    ce.agent.send_notif = lambda peer, msg: sent.append(mod._SNX_HDR.unpack_from(msg, 3)[1])

    def export(with_indices):
        for i in range(2):
            if i and not with_indices:
                # The next call may block in NCCL. The fourth bucket is still open.
                assert sent == [0, 1, 2]
            name = f"model.layers.0.mlp.experts.{i}.down_proj.weight"
            idx = torch.empty(0, dtype=torch.int32) if with_indices else None
            yield name, [(name, (32, 64))], "bfloat16", torch.tensor([0]), idx, torch.empty(0, dtype=BF16), None

    engine = SimpleNamespace(get_per_tensor_param_hf_shard=lambda with_indices: (export(with_indices), None))
    try:
        asyncio.run(ce.send_weights(engine))
        assert sent == list(range(8))
    finally:
        ce.agent.close()


def test_split_indexed_runs_for_expanded_and_hf_grouped_moe_layout(monkeypatch):
    """Megatron grouped-export 3-D MoE slots expand to per-expert 2-D entries without duplicate names.

    Simulates EP=2 x ETP=2 (4 trainer ranks) exporting 4 experts over 2 rows per layer where
    every row reports the same stacked 3-D HF slot names ``*.mlp.experts.gate_up_proj`` and
    ``*.mlp.experts.down_proj``, and verifies bit-exact reconstruction + vLLM EP ownership.
    """
    from types import SimpleNamespace

    ShardedNixlCheckpointEngine = _load_sharded_nixl_engine_mod().ShardedNixlCheckpointEngine

    num_experts, inter, hidden = 4, 6, 4
    gate_up_name = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    down_name = "model.language_model.layers.0.mlp.experts.down_proj"
    gate_up_shape = (num_experts, 2 * inter, hidden)
    down_shape = (num_experts, hidden, inter)

    torch.manual_seed(42)
    full_gate_up = torch.randn(gate_up_shape, dtype=BF16)
    full_down = torch.randn(down_shape, dtype=BF16)

    # Unit-check split_indexed_runs_for_expanded directly on an ETP-split gate_up run.
    exp_gu = expand_fused_moe_entry(gate_up_name, gate_up_shape, BF16, model_type="qwen3_5_moe")
    e2_base = 2 * (2 * inter * hidden)
    half = (inter // 2) * hidden
    # ETP rank 1 owns second half of gate_proj and second half of up_proj for expert 2.
    slot_runs = [(e2_base + half, 0, half), (e2_base + inter * hidden + half, half, half)]
    split = split_indexed_runs_for_expanded(exp_gu, slot_runs)
    assert [e.name for e, _ in split] == [
        "model.language_model.layers.0.mlp.experts.2.gate_proj.weight",
        "model.language_model.layers.0.mlp.experts.2.up_proj.weight",
    ]
    assert all(e.src_elem_offset == 0 for e, _ in split)
    assert split[0][1] == [(half, 0, half)]
    assert split[1][1] == [(half, half, half)]

    # Build 4 simulated trainer ranks (ep_rank in {0, 1}, etp_rank in {0, 1}):
    #   row 0: ep0 -> expert 0, ep1 -> expert 2
    #   row 1: ep0 -> expert 1, ep1 -> expert 3
    # gate_up is split across ETP (half rows per etp_rank); down_proj is coalesced onto etp_rank == row % 2.
    def _rank_records(ep_rank: int, etp_rank: int):
        records = []
        for local_i in range(2):
            e = ep_rank * 2 + local_i
            base_gu = e * (2 * inter * hidden)
            g_rows = slice(etp_rank * (inter // 2), (etp_rank + 1) * (inter // 2))
            g_idx = torch.arange(g_rows.start * hidden, g_rows.stop * hidden, dtype=torch.int32) + base_gu
            u_idx = g_idx + inter * hidden
            idx_gu = torch.cat([g_idx, u_idx])
            val_gu = torch.cat(
                [
                    full_gate_up[e, g_rows].reshape(-1),
                    full_gate_up[e, inter + g_rows.start : inter + g_rows.stop].reshape(-1),
                ]
            )
            records.append(
                (
                    f"decoder.layers.0.mlp.experts.linear_fc1.weight{e}",
                    [(gate_up_name, gate_up_shape)],
                    "bfloat16",
                    torch.tensor([val_gu.numel()], dtype=torch.int64),
                    idx_gu,
                    val_gu,
                    None,
                )
            )
            base_dn = e * (hidden * inter)
            if etp_rank == local_i % 2:
                idx_dn = torch.arange(hidden * inter, dtype=torch.int32) + base_dn
                val_dn = full_down[e].reshape(-1)
                cnt_dn = torch.tensor([val_dn.numel()], dtype=torch.int64)
            else:
                idx_dn = torch.empty(0, dtype=torch.int32)
                val_dn = torch.empty(0, dtype=BF16)
                cnt_dn = torch.tensor([0], dtype=torch.int64)
            records.append(
                (
                    f"decoder.layers.0.mlp.experts.linear_fc2.weight{e}",
                    [(down_name, down_shape)],
                    "bfloat16",
                    cnt_dn,
                    idx_dn,
                    val_dn,
                    None,
                )
            )
        return records

    rank_coords = [(ep, etp) for ep in range(2) for etp in range(2)]
    all_rank_records = [_rank_records(ep, etp) for ep, etp in rank_coords]

    # Collect each rank's local expanded per-row metadata first via a stubbed all_gather_object.
    class _MockEngine:
        def __init__(self, recs):
            self._recs = recs
            self.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_5_moe"))

        def get_per_tensor_param_hf_shard(self, with_indices: bool = True):
            return iter(self._recs), None

    # Pre-compute per-rank local_expanded_per_row by running once in single-rank mode,
    # then run all 4 ranks with a synchronized mock all_gather_object.
    per_rank_local_exp = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    for recs in all_rank_records:
        ce_tmp = ShardedNixlCheckpointEngine(bucket_size=4096, is_master=False, device="cpu", rollout_dtype=BF16)
        # Collect expanded names per row directly from the single-rank pass.
        ce_tmp._build_hf_layout(_MockEngine(recs))
        per_rank_local_exp.append(
            [
                [(e.name, e.shape, str(e.dtype).removeprefix("torch.")) for e in ce_tmp._entries_by_src[r[0]]]
                for r in recs
            ]
        )

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)

    def _fake_all_gather_object(out_list, obj):
        for i in range(4):
            out_list[i] = per_rank_local_exp[i]

    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_all_gather_object)

    ces = []
    layouts = []
    for r, recs in enumerate(all_rank_records):
        ce = ShardedNixlCheckpointEngine(bucket_size=4096, is_master=(r == 0), device="cpu", rollout_dtype=BF16)
        lay = ce._build_hf_layout(_MockEngine(recs))
        ces.append(ce)
        layouts.append(lay)

    # All 4 trainer ranks must agree on the EXACT same global BucketLayout and digest.
    assert len({lay.digest for lay in layouts}) == 1
    layout = layouts[0]
    expected_names = {
        f"model.language_model.layers.0.mlp.experts.{e}.{proj}.weight"
        for e in range(num_experts)
        for proj in ("gate_proj", "up_proj", "down_proj")
    }
    assert set(layout.entry_by_name) == expected_names

    # Simulate writes into two vLLM EP=2 generators (gen 0 owns experts {0, 1}, gen 1 owns {2, 3}).
    for ep_g in range(2):
        owns = owned_name_filter(
            RolloutLayout(tp_size=2, tp_rank=ep_g, ep_size=2, ep_rank=ep_g, local_experts={0: [ep_g * 2, ep_g * 2 + 1]})
        )
        recv = [bytearray(layout.bucket_size) for _ in range(layout.num_buckets)]
        for ce, recs in zip(ces, all_rank_records, strict=True):
            for rec in recs:
                src_name = rec[0]
                u8 = rec[5].contiguous().view(-1).view(torch.uint8).numpy().tobytes()
                for s in ce._plan_cache[src_name][1]:
                    if owns(s.name):
                        recv[s.bucket_id][s.dst_offset : s.dst_offset + s.length] = u8[
                            s.src_offset : s.src_offset + s.length
                        ]
        for e in [ep_g * 2, ep_g * 2 + 1]:
            g_got = _reassemble(layout, recv, f"model.language_model.layers.0.mlp.experts.{e}.gate_proj.weight")
            u_got = _reassemble(layout, recv, f"model.language_model.layers.0.mlp.experts.{e}.up_proj.weight")
            d_got = _reassemble(layout, recv, f"model.language_model.layers.0.mlp.experts.{e}.down_proj.weight")
            assert torch.equal(g_got, full_gate_up[e, :inter])
            assert torch.equal(u_got, full_gate_up[e, inter:])
            assert torch.equal(d_got, full_down[e])
