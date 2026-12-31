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
"""CPU unit tests for the sharded-delta primitives.

The full sharded path (DTensor shards + gather-v across ranks vs the full-gather diff) is
validated bit-identically in a multi-GPU check; see
``tests/special_distributed/test_sharded_delta_gather.py`` (run with torchrun). These
tests cover the process-local pieces that CI can run without a process group.
"""

from __future__ import annotations

import pytest
import torch

from verl.checkpoint_engine.delta_sync.sparse_gather import shard_delta_indices


def test_large_identity_slot_preserves_offsets_on_all_ranks():
    from verl.workers.engine.spec import ShardSpec
    from verl.workers.engine.utils import _hf_entry_identity

    spec = ShardSpec(full_shape=(256, 4096, 4096))
    for local in ([], [10]):
        idx = torch.tensor(local, dtype=torch.int64)
        *_, pos, _ = _hf_entry_identity("w", spec, 255 * 4096**2, idx, torch.ones(len(local)))
        assert pos.dtype == torch.int64
        assert pos.tolist() == ([4_278_190_090] if local else [])


def test_mixed_width_delta_flush_roundtrip():
    """A wide offset after an odd int32 count cannot use an unaligned int64 view."""
    from verl.checkpoint_engine.delta_checkpoint_engine import (
        DeltaShardedCheckpointEngine,
        _bucket_sliced,
        _FlushBucket,
    )
    from verl.workers.rollout.sglang.utils.delta_loader import _decode_indices, _decode_one

    engine = object.__new__(DeltaShardedCheckpointEngine)
    engine.encoding = "indices"
    bucket = _FlushBucket(1024, engine._assemble_flush, None)
    offsets = [2, 4_278_190_090, 1]
    for i, (shape, offset) in enumerate(zip([(4,), (256, 4096, 4096), (2,)], offsets, strict=True)):
        _bucket_sliced(
            bucket, str(i), "bfloat16", shape, torch.tensor([offset]), torch.tensor([i], dtype=torch.bfloat16)
        )
    assert bucket.nbytes == 4 + 8 + 4 + 3 * 2
    bucket.seal()
    flush = bucket.pending
    assert flush.wire_bytes == 22
    assert [p.pos_width for p in flush.params] == [4, 8, 4]
    for i, p in enumerate(flush.params):
        assert _decode_indices(flush.positions_cpu, vars(p)).tolist() == [offsets[i]]
    # Exercise the full decoder without allocating a 4B-element CPU tensor.
    small = _decode_one("indices", flush.positions_cpu, flush.values_gpu, vars(flush.params[2]))
    assert small[0].isnan() and small[1] == 2


def test_mixed_dtype_seed_preserves_integer_buffer():
    from types import SimpleNamespace

    from verl.checkpoint_engine.delta_checkpoint_engine import DeltaShardedCheckpointEngine
    from verl.workers.rollout.sglang.utils.delta_loader import _apply_dense

    loaded = {}
    flushes = []

    def publish(params, values, is_last, verify):
        _apply_dense(SimpleNamespace(load_weights=loaded.update), [vars(p) for p in params], values)
        flushes.append((values.dtype, is_last))

    engine = object.__new__(DeltaShardedCheckpointEngine)
    engine.is_master = True
    engine.rollout_dtype = torch.bfloat16
    engine.bucket_size = 1024
    engine._publish_values_flush = publish
    engine._release_staging_pool = lambda phase: None
    weight = torch.tensor([1.5, -2], dtype=torch.bfloat16)
    ids = torch.tensor([1001, 123456, 1048583, 9999999], dtype=torch.int64)
    engine._send_full_seed(iter([("weight", weight), ("ids", ids)]))

    assert loaded["ids"].dtype == torch.int64 and torch.equal(loaded["ids"], ids)
    assert torch.equal(loaded["weight"], weight)
    assert flushes == [(torch.bfloat16, False), (torch.int64, True)]


@pytest.mark.parametrize("first, second", [("float8_e4m3fn", "bfloat16"), ("bfloat16", "float32")])
def test_mixed_dtype_delta_flushes(first, second):
    from verl.checkpoint_engine import delta_checkpoint_engine as delta
    from verl.checkpoint_engine.delta_sync.encode import checksum

    engine = object.__new__(delta.DeltaShardedCheckpointEngine)
    engine.encoding = "indices"
    flushes = []
    bucket = delta._FlushBucket(1024, engine._assemble_flush, lambda flush, last: flushes.append((flush, last)))
    idx = torch.tensor([0, 2], dtype=torch.int32)
    for name, dtype in (("a", first), ("b", second)):
        val = torch.tensor([1.5, -2], dtype=getattr(torch, dtype))
        delta._bucket_sliced(bucket, name, dtype, (3,), idx, val)
    bucket.seal()
    bucket.emit(is_last=True)

    assert [last for _, last in flushes] == [False, True]
    for (flush, _), dtype in zip(flushes, (first, second), strict=True):
        assert [p.dtype for p in flush.params] == [dtype]
        assert flush.values_gpu.dtype == getattr(torch, dtype)
        assert flush.values_gpu.tolist() == [1.5, -2]
        assert flush.wire_bytes == idx.nbytes + 2 * getattr(torch, dtype).itemsize
        assert flush.checksum == checksum(idx.view(torch.uint8), flush.values_gpu.double())


def test_delta_flush_rejects_mislabeled_values():
    from verl.checkpoint_engine.delta_checkpoint_engine import DeltaShardedCheckpointEngine, _FlushPiece

    engine = object.__new__(DeltaShardedCheckpointEngine)
    engine.encoding = "indices"
    piece = _FlushPiece("w", "bfloat16", [1], torch.tensor([0]), torch.tensor([1001]))
    with pytest.raises(ValueError, match="w: expected bfloat16"):
        engine._assemble_flush([piece])


@pytest.mark.parametrize(
    "first, second", [("bfloat16", "float32"), ("bfloat16", "int64"), ("float8_e4m3fn", "bfloat16")]
)
def test_mixed_dtype_gather_queue(monkeypatch, first, second):
    from verl.checkpoint_engine import delta_checkpoint_engine as delta

    def gather(idx, val, counts, **kwargs):
        sizes = counts.tolist()
        return list(zip(idx.split(sizes), val.split(sizes), strict=True))

    monkeypatch.setattr(delta, "gather_slot_entries_to_rank0", gather)
    got = {}

    def consume(name, dtype_str, shape, numel, idx, val):
        got[name] = (dtype_str, val)

    queue = delta._GatherQueue(batch_k=2, max_round_bytes=1024, is_r0=True, consume=consume)
    pg = object()  # pg=None bypasses concatenation
    expected = {}
    for name, dtype in (("a", first), ("b", second)):
        val = torch.tensor([1001, 123456] if dtype == "int64" else [1.5, -2], dtype=getattr(torch, dtype))
        expected[name] = val
        queue.put(pg, [(name, (2,))], dtype, torch.tensor([2]), torch.arange(2, dtype=torch.int32), val)
    queue.flush_all()

    for name, val in expected.items():
        dtype_str, actual = got[name]
        assert getattr(torch, dtype_str) == actual.dtype == val.dtype
        assert torch.equal(actual.view(torch.uint8), val.view(torch.uint8))


def test_gather_queue_empty_rank_matches_converter_dtypes(monkeypatch):
    """An untouched rank skips the converter, which may widen nonempty values."""
    from verl.checkpoint_engine import delta_checkpoint_engine as delta

    def gather(idx, val, counts, **kwargs):
        rounds.append((idx.dtype, val.dtype, counts.numel()))

    monkeypatch.setattr(delta, "gather_slot_entries_to_rank0", gather)
    for n in (0, 1):
        rounds = []
        pg = object()
        queue = delta._GatherQueue(batch_k=2, max_round_bytes=1024, is_r0=False, consume=None)
        for name, size in [("small", 2), ("wide", 2**31), ("other", 2)]:
            idx = torch.arange(n, dtype=torch.int64 if size >= 2**31 else torch.int32)
            val = torch.ones(n, dtype=torch.float32 if n and name == "small" else torch.bfloat16)
            queue.put(pg, [(name, (size,))], "bfloat16", torch.tensor([n]), idx, val)
        queue.flush_all()
        assert rounds == [(torch.int32, torch.bfloat16, 2), (torch.int64, torch.bfloat16, 1)]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_shard_delta_indices_matches_bytewise_diff(dtype):
    torch.manual_seed(0)
    # A "shard" of some parameter, whose flat start in the full param is `offset`.
    shard = torch.randn(1000, dtype=dtype)
    new = shard.clone()
    changed = torch.tensor([3, 17, 500, 999], dtype=torch.int64)
    new[changed] = new[changed] + 0.5
    offset = 4096  # this shard begins at flat position 4096 within the full param

    gidx, gval = shard_delta_indices(new, shard, offset)

    # positions are (offset + local changed index), bytewise-exact values
    assert torch.equal(gidx.sort().values, (changed + offset).sort().values)
    order = torch.argsort(gidx)
    got_pos = (gidx[order] - offset).to(torch.int64)
    assert torch.equal(
        gval[order].view(torch.int16 if dtype == torch.bfloat16 else torch.int32),
        new[got_pos].view(torch.int16 if dtype == torch.bfloat16 else torch.int32),
    )


def test_shard_delta_indices_no_change_is_empty():
    shard = torch.randn(256, dtype=torch.bfloat16)
    gidx, gval = shard_delta_indices(shard.clone(), shard, offset=0)
    assert gidx.numel() == 0
    assert gval.numel() == 0


def test_derive_dtensor_placement_unsharded():
    # A non-DTensor (replicated / unsharded) param: offset 0, no gather group,
    # and outside a process group rank 0 is assumed -> contributes.
    from verl.workers.engine.spec import ShardSpec, derive_dtensor_placement

    t = torch.randn(64, 8, dtype=torch.bfloat16)
    spec = ShardSpec.from_param(t)
    assert spec.mesh is None and spec.full_shape == (64, 8)
    offset, contributes, group = derive_dtensor_placement(spec)
    assert offset == 0 and contributes is True and group is None


def test_spec_to_hf_chunk_preserves_nan_sentinels():
    """A dim-0-separable converter must preserve NaN sentinel positions -- the
    property the engine's sender-side non-NaN extraction relies on."""
    from verl.workers.engine.spec import ShardSpec

    def to_hf_chunk(dim0_start, segment):
        # pure slice + rename, one output per dim-0 row (identity permutation)
        return [(f"w.{dim0_start + i}", segment[i]) for i in range(segment.shape[0])]

    spec = ShardSpec(
        full_shape=(6, 4),
        to_hf_chunk=to_hf_chunk,
        hf_slots=[(f"w.{i}", (4,)) for i in range(6)],
    )
    seg = torch.full((1, 4), float("nan"), dtype=torch.float32)
    seg[0, 3] = 42.0
    ((name, out),) = spec.to_hf_chunk(2, seg)
    fl = out.reshape(-1)
    pos = (~torch.isnan(fl)).nonzero(as_tuple=False).view(-1)
    assert name == "w.2" and pos.tolist() == [3] and fl[pos[0]] == 42.0


def test_mcore_shard_runs_replay_nan_probe_order():
    """Cached source runs (``lidx=None``) must reproduce the NaN probe's values in
    the same slot-major HF order without returning indices."""
    from types import SimpleNamespace

    from verl.workers.engine.megatron.utils.delta_export import McoreParamExport, _nan_block, mcore_hf_delta_entry
    from verl.workers.engine.spec import ShardSpec

    def to_hf(x, _module):
        # rows 0-1: row-parallel rank 1 of 2 (contiguous), rows 2-3: transposed (permuted)
        top, bottom = x[:2], x[2:]
        return {"row": torch.cat([_nan_block(top.shape, x.dtype, x.device), top], dim=1), "t": bottom.t()}

    param = torch.randn(4, 3).to(torch.bfloat16)
    rec = McoreParamExport(
        megatron_name="w",
        param=param,
        spec=ShardSpec(full_shape=(4, 3)),
        probe=SimpleNamespace(megatron_to_hf=to_hf),
        module=None,
        slots=[("row", (2, 6)), ("t", (3, 2))],
    )
    lval = param.reshape(-1)
    slots, _dt, counts, hf_idx, hf_val = mcore_hf_delta_entry(rec, 0, torch.arange(12), lval, {})
    for _ in range(2):  # discovery, then replay
        got_slots, _dt, got_counts, got_idx, got_val = mcore_hf_delta_entry(rec, 0, None, lval, {})
        assert got_idx is None and got_slots == slots
        assert torch.equal(got_counts, counts) and torch.equal(got_val, hf_val)
    assert rec.shard_runs[1] == [(0, 7), (9, 1), (7, 1), (10, 1), (8, 1), (11, 1)]


def test_gather_slot_entries_sub_rounds_world1():
    """max_round_bytes splits the slot list into deterministic sub-rounds; the
    reassembled output must equal the single-round result (world=1 mechanics)."""
    import torch.distributed as dist

    from verl.checkpoint_engine.delta_sync.sparse_gather import gather_slot_entries_to_rank0

    owns_pg = not dist.is_initialized()
    if owns_pg:
        dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        torch.manual_seed(7)
        k = 9
        counts = torch.tensor([5, 0, 3, 7, 1, 0, 4, 2, 6], dtype=torch.int64)
        n = int(counts.sum())
        idx = torch.randint(0, 1000, (n,), dtype=torch.int32)
        val = torch.randn(n, dtype=torch.bfloat16)

        ref = gather_slot_entries_to_rank0(idx, val, counts)
        per_elem = idx.element_size() + val.element_size()
        for budget_elems in (1, 4, 8):
            got = gather_slot_entries_to_rank0(idx, val, counts, max_round_bytes=budget_elems * per_elem)
            assert len(got) == k
            for (ri, rv), (gi, gv) in zip(ref, got, strict=True):
                assert torch.equal(ri, gi)
                assert torch.equal(rv, gv)
    finally:
        # leaving the default pg alive leaks into whatever test runs next in the
        # same session (repo convention: init in the test -> destroy in finally)
        if owns_pg:
            dist.destroy_process_group()


def test_prime_then_hf_delta_export_roundtrip():
    """The backend-side default delta strategy: prime_delta_snapshots pins the
    shards; a later pass through hf_delta_export yields a final-HF-coordinate
    entry with exactly the changed elements and refreshes the snapshot (a
    second delta pass yields a zero-count entry)."""
    from verl.workers.engine.spec import ShardSpec
    from verl.workers.engine.utils import _hf_entry_identity, hf_delta_export, prime_delta_snapshots

    w = torch.arange(12, dtype=torch.float32)
    spec = ShardSpec(full_shape=(12,))
    snaps: dict = {}

    prime_delta_snapshots(iter([("w", w.clone(), spec)]), snaps, pin=False)
    assert "w" in snaps and snaps["w"].numel() == 12

    w2 = w.clone()
    w2[3] = -1.0
    w2[7] = 42.0

    ((slots, dtype_str, counts, hf_idx, hf_val, pg),) = list(
        hf_delta_export(iter([("w", w2, spec)]), snaps, _hf_entry_identity)
    )
    assert slots == [("w", (12,))] and dtype_str == "float32" and pg is None
    assert counts.tolist() == [2]
    assert hf_idx.dtype == torch.int32 and hf_idx.tolist() == [3, 7]
    assert hf_val.tolist() == [-1.0, 42.0]

    ((_, _, counts2, hf_idx2, _, _),) = list(
        hf_delta_export(iter([("w", w2.clone(), spec)]), snaps, _hf_entry_identity)
    )
    assert counts2.tolist() == [0] and hf_idx2.numel() == 0


def test_hf_delta_export_converter_param():
    """A converter param's delta entry carries hf_slots-keyed final coordinates:
    the NaN probe maps each touched element through to_hf_chunk (the converter
    machinery is veomni's own -- see verl.workers.engine.veomni.utils.veomni_utils)."""
    import importlib.util
    import pathlib

    # veomni/utils/veomni_utils.py is torch-only, but the veomni package __init__ pulls in the
    # full engine (heavy deps); load the module by file path to keep this a CPU
    # unit test.
    import verl.workers.engine as _eng
    from verl.workers.engine.spec import BlockPlacement, ShardSpec
    from verl.workers.engine.utils import hf_delta_export, prime_delta_snapshots

    _p = pathlib.Path(_eng.__file__).parent / "veomni" / "utils" / "veomni_utils.py"
    _spec = importlib.util.spec_from_file_location("_veomni_delta_utils", _p)
    _m = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_m)
    hf_entry_converter = _m.hf_entry_converter

    def to_hf_chunk(dim0_start, segment):
        return [(f"w.{dim0_start + i}", segment[i]) for i in range(segment.shape[0])]

    spec = ShardSpec(
        full_shape=(3, 4),
        place=BlockPlacement((3, 4), (0, 0), (3, 4)),
        to_hf_chunk=to_hf_chunk,
        hf_slots=[(f"w.{i}", (4,)) for i in range(3)],
    )
    w = torch.arange(12, dtype=torch.float32)
    snaps: dict = {}
    prime_delta_snapshots(iter([("w", w.clone(), spec)]), snaps, pin=False)

    w2 = w.clone()
    w2[5] = -1.0  # row 1, col 1
    w2[11] = 42.0  # row 2, col 3
    ((slots, _dt, counts, hf_idx, hf_val, _pg),) = list(
        hf_delta_export(iter([("w", w2, spec)]), snaps, hf_entry_converter)
    )
    assert slots == spec.hf_slots
    assert counts.tolist() == [0, 1, 1]
    assert hf_idx.tolist() == [1, 3] and hf_val.tolist() == [-1.0, 42.0]


def _load_veomni_delta_utils():
    # veomni/utils/veomni_utils.py is torch-only, but the veomni package __init__ pulls in the
    # full engine (heavy deps); load the module by file path to keep this a CPU
    # unit test.
    import importlib.util
    import pathlib

    import verl.workers.engine as _eng

    _p = pathlib.Path(_eng.__file__).parent / "veomni" / "utils" / "veomni_utils.py"
    _spec = importlib.util.spec_from_file_location("_veomni_delta_utils", _p)
    _m = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_m)
    return _m


def test_hf_delta_export_converter_nontrivial_block():
    """The ep x fsdp double cut (veomni's real expert layout): this rank holds a
    strict sub-block -- experts 2:4, dim-1 window 3:6 of full (8, 6, 4) -- so
    the entry must translate through both the dim-0 (manual ep) and dim-1
    (FSDP ``Shard(1)``) offsets before slot attribution."""
    from verl.workers.engine.spec import BlockPlacement, ShardSpec
    from verl.workers.engine.utils import hf_delta_export, prime_delta_snapshots

    hf_entry_converter = _load_veomni_delta_utils().hf_entry_converter

    def to_hf_chunk(dim0_start, segment):
        return [(f"w.{dim0_start + i}", segment[i]) for i in range(segment.shape[0])]

    full_shape = (8, 6, 4)
    spec = ShardSpec(
        full_shape=full_shape,
        place=BlockPlacement((2, 3, 4), (2, 3, 0), full_shape),
        to_hf_chunk=to_hf_chunk,
        hf_slots=[(f"w.{i}", (6, 4)) for i in range(8)],
    )
    local = torch.arange(24, dtype=torch.float32)  # this rank's block, flat
    snaps: dict = {}
    prime_delta_snapshots(iter([("w", local.clone(), spec)]), snaps, pin=False)

    touched = local.clone()
    touched[5] = -1.0  # block (0,1,1) -> full (2,4,1) -> slot w.2, row-flat 17
    touched[23] = 42.0  # block (1,2,3) -> full (3,5,3) -> slot w.3, row-flat 23
    ((slots, _dt, counts, hf_idx, hf_val, _pg),) = list(
        hf_delta_export(iter([("w", touched, spec)]), snaps, hf_entry_converter)
    )
    assert slots == spec.hf_slots
    assert counts.tolist() == [0, 0, 1, 1, 0, 0, 0, 0]
    assert hf_idx.tolist() == [17, 23] and hf_val.tolist() == [-1.0, 42.0]


def test_hf_delta_export_replica_rank_stays_lockstep():
    """A rank whose block is an HSDP replica (``spec.contributes=False``) must
    emit the full slot enumeration with zero counts -- lockstep intact, nothing
    on the wire -- and still refresh its snapshot."""
    from verl.workers.engine.spec import BlockPlacement, ShardSpec
    from verl.workers.engine.utils import hf_delta_export, prime_delta_snapshots

    hf_entry_converter = _load_veomni_delta_utils().hf_entry_converter

    def to_hf_chunk(dim0_start, segment):
        return [(f"w.{dim0_start + i}", segment[i]) for i in range(segment.shape[0])]

    spec = ShardSpec(
        full_shape=(3, 4),
        place=BlockPlacement((3, 4), (0, 0), (3, 4)),
        to_hf_chunk=to_hf_chunk,
        hf_slots=[(f"w.{i}", (4,)) for i in range(3)],
        contributes=False,
    )
    w = torch.arange(12, dtype=torch.float32)
    snaps: dict = {}
    prime_delta_snapshots(iter([("w", w.clone(), spec)]), snaps, pin=False)

    w2 = w.clone()
    w2[5] = -1.0
    ((slots, _dt, counts, hf_idx, hf_val, _pg),) = list(
        hf_delta_export(iter([("w", w2, spec)]), snaps, hf_entry_converter)
    )
    assert slots == spec.hf_slots
    assert counts.tolist() == [0, 0, 0] and hf_idx.numel() == 0 and hf_val.numel() == 0
    assert torch.equal(snaps["w"], w2)  # replica still tracks its shard


def test_hf_delta_export_requires_seed():
    """A delta export without a prior prime must fail loud, not diff against
    garbage."""
    import pytest

    from verl.workers.engine.spec import ShardSpec
    from verl.workers.engine.utils import _hf_entry_identity, hf_delta_export

    def raw():
        yield "w", torch.zeros(4), ShardSpec(full_shape=(4,))

    with pytest.raises(AssertionError, match="seed snapshot"):
        list(hf_delta_export(raw(), {}, _hf_entry_identity))


def test_delta_export_skips_unowned_stateless_row(monkeypatch):
    """An unowned ordinary mapping must not remove or re-probe its owned neighbour."""
    import sys
    from types import ModuleType, SimpleNamespace

    import torch.distributed as dist

    from verl.workers.engine.megatron.utils import delta_export

    calls = []

    class _FakeStatelessMapping:
        is_expert = False

        def __init__(self, hf_name: str | None):
            self.hf_param = hf_name

        def megatron_to_hf(self, weights, _module):
            calls.append(self.hf_param)
            return {} if self.hf_param is None else {self.hf_param: weights}

    fake_mpu = ModuleType("megatron.core.parallel_state")
    fake_mpu.get_pipeline_model_parallel_world_size = lambda: 1
    fake_mpu.get_tensor_model_parallel_group = lambda: None
    fake_mpu.get_expert_model_parallel_world_size = lambda: 1
    fake_mpu.get_expert_data_parallel_world_size = lambda: 1
    fake_mpu.get_expert_data_parallel_rank = lambda: 0

    fake_mcore = ModuleType("megatron.core")
    fake_mcore.parallel_state = fake_mpu
    fake_megatron = ModuleType("megatron")
    fake_megatron.core = fake_mcore

    monkeypatch.setitem(sys.modules, "megatron", fake_megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", fake_mcore)
    monkeypatch.setitem(sys.modules, "megatron.core.parallel_state", fake_mpu)
    monkeypatch.setattr(delta_export, "make_probe", lambda mapping, _module: mapping)

    owns_pg = not dist.is_initialized()
    if owns_pg:
        dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        stateless_tasks = [
            SimpleNamespace(
                mapping=_FakeStatelessMapping(None),
                param_weight=torch.zeros(2, 4, dtype=torch.bfloat16),
                global_param_name="decoder.layers.0.unused_extra.weight",
                megatron_module=None,
            ),
            SimpleNamespace(
                mapping=_FakeStatelessMapping("model.layers.0.input_layernorm.weight"),
                param_weight=torch.zeros(4, dtype=torch.bfloat16),
                global_param_name="decoder.layers.0.input_layernorm.weight",
                megatron_module=None,
            ),
        ]
        stateless_bridge = SimpleNamespace(get_conversion_tasks=lambda _m: stateless_tasks)
        index = delta_export.build_export_index(stateless_bridge, None, slot_cache={})
        assert [rec.megatron_name for rec in index] == ["decoder.layers.0.input_layernorm.weight"]
        assert index[0].slots == [("model.layers.0.input_layernorm.weight", (4,))]
        assert calls == [None, "model.layers.0.input_layernorm.weight"]
    finally:
        if owns_pg:
            dist.destroy_process_group()


def test_delta_sharded_registry_matches_platform():
    """Importing checkpoint_engine must not overwrite CUDA delta_sharded with the Ascend HCCL subclass."""
    import verl.checkpoint_engine as ce
    from verl.checkpoint_engine.base import CheckpointEngineRegistry
    from verl.checkpoint_engine.delta_checkpoint_engine import (
        DeltaShardedCheckpointEngine,
        HCCLDeltaShardedCheckpointEngine,
    )
    from verl.utils.distributed.device import is_torch_npu_available

    npu_present = is_torch_npu_available(check_device=False)
    expected = HCCLDeltaShardedCheckpointEngine if npu_present else DeltaShardedCheckpointEngine
    assert CheckpointEngineRegistry.get("delta_sharded") is expected
    assert ("HCCLDeltaShardedCheckpointEngine" in ce.__all__) == npu_present


def test_delta_sharded_registration_dispatches_by_npu_availability(monkeypatch):
    """Registration must bind DeltaShardedCheckpointEngine off-NPU and HCCLDeltaShardedCheckpointEngine on NPU."""
    from types import SimpleNamespace

    from verl.checkpoint_engine.base import CheckpointEngineRegistry
    from verl.checkpoint_engine.delta_checkpoint_engine import (
        DeltaShardedCheckpointEngine,
        HCCLDeltaShardedCheckpointEngine,
        _register_delta_sharded_engine,
    )

    previous = CheckpointEngineRegistry._registry.get("delta_sharded")
    try:
        monkeypatch.delattr(torch, "npu", raising=False)
        assert _register_delta_sharded_engine() is DeltaShardedCheckpointEngine
        assert CheckpointEngineRegistry.get("delta_sharded") is DeltaShardedCheckpointEngine

        # CPU-only Ray driver on an Ascend host: torch_npu is present even when no NPU is visible.
        monkeypatch.setattr(torch, "npu", SimpleNamespace(is_available=lambda: False), raising=False)
        assert _register_delta_sharded_engine() is HCCLDeltaShardedCheckpointEngine
        assert CheckpointEngineRegistry.get("delta_sharded") is HCCLDeltaShardedCheckpointEngine

        monkeypatch.setattr(torch, "npu", SimpleNamespace(is_available=lambda: True), raising=False)
        assert _register_delta_sharded_engine() is HCCLDeltaShardedCheckpointEngine
        assert CheckpointEngineRegistry.get("delta_sharded") is HCCLDeltaShardedCheckpointEngine
    finally:
        if previous is None:
            CheckpointEngineRegistry._registry.pop("delta_sharded", None)
        else:
            CheckpointEngineRegistry._registry["delta_sharded"] = previous
