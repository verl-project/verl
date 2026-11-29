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

    from verl.workers.engine.megatron.delta_export import McoreParamExport, _nan_block, mcore_hf_delta_entry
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
    import os

    import torch.distributed as dist

    from verl.checkpoint_engine.delta_sync.sparse_gather import gather_slot_entries_to_rank0

    owns_pg = not dist.is_initialized()
    if owns_pg:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29512")
        dist.init_process_group(backend="gloo", rank=0, world_size=1)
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
    machinery is veomni's own -- see verl.workers.engine.veomni.utils)."""
    import importlib.util
    import pathlib

    # veomni/utils.py is torch-only, but the veomni package __init__ pulls in the
    # full engine (heavy deps); load the module by file path to keep this a CPU
    # unit test.
    import verl.workers.engine as _eng
    from verl.workers.engine.spec import BlockPlacement, ShardSpec
    from verl.workers.engine.utils import hf_delta_export, prime_delta_snapshots

    _p = pathlib.Path(_eng.__file__).parent / "veomni" / "utils.py"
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
    # veomni/utils.py is torch-only, but the veomni package __init__ pulls in the
    # full engine (heavy deps); load the module by file path to keep this a CPU
    # unit test.
    import importlib.util
    import pathlib

    import verl.workers.engine as _eng

    _p = pathlib.Path(_eng.__file__).parent / "veomni" / "utils.py"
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


def test_sync_device_stream_uses_current_stream_and_skips_cpu(monkeypatch):
    from types import SimpleNamespace

    from verl.workers.engine.utils import _sync_device_stream

    calls: list[tuple[str, torch.device]] = []

    class _FakeStream:
        def __init__(self, device: torch.device):
            self.device = device

        def synchronize(self):
            calls.append(("stream.synchronize", self.device))

    fake_cuda = SimpleNamespace(current_stream=lambda dev: _FakeStream(dev))
    monkeypatch.setattr(torch, "cuda", fake_cuda)

    _sync_device_stream(torch.device("cpu"))
    assert calls == []

    dev = torch.device("cuda", 0)
    _sync_device_stream(dev)
    assert calls == [("stream.synchronize", dev)]


def test_prime_and_hf_delta_export_sync_non_cpu_streams(monkeypatch):
    """Both prime_delta_snapshots and hf_delta_export must synchronize non-CPU
    source streams once after non_blocking D2H copies (including on early exit
    or error) and skip syncing for CPU tensors."""
    import pytest

    from verl.workers.engine import utils as engine_utils
    from verl.workers.engine.spec import ShardSpec

    synced: list[torch.device] = []
    monkeypatch.setattr(engine_utils, "_sync_device_stream", lambda dev: synced.append(dev))

    spec = ShardSpec(full_shape=(4,))
    snaps: dict = {}

    # 1. CPU tensors should not trigger stream synchronization.
    engine_utils.prime_delta_snapshots(iter([("w", torch.arange(4, dtype=torch.float32), spec)]), snaps, pin=False)
    assert synced == []

    list(
        engine_utils.hf_delta_export(
            iter([("w", torch.ones(4, dtype=torch.float32), spec)]),
            snaps,
            engine_utils._hf_entry_identity,
        )
    )
    assert synced == []

    # 2. Non-CPU tensors trigger one stream sync per distinct device after all copies.
    fake_dev = torch.device("cuda", 0)

    class _FakeDeviceTensor:
        def __init__(self, data: torch.Tensor, device: torch.device):
            self._data = data
            self.device = device
            self.dtype = data.dtype

        def detach(self):
            return self

        def contiguous(self):
            return self

        def view(self, *shape):
            return _FakeDeviceTensor(self._data.view(*shape), self.device)

        def numel(self):
            return self._data.numel()

    class _FakeSnap:
        def __init__(self, data: torch.Tensor):
            self._data = data
            self.copy_calls = 0

        def numel(self):
            return self._data.numel()

        def copy_(self, src, non_blocking=False):
            assert non_blocking is True
            self.copy_calls += 1
            self._data.copy_(src._data)
            return self

        def to(self, device, non_blocking=False):
            return self._data

    real_empty_like = torch.empty_like
    monkeypatch.setattr(
        torch,
        "empty_like",
        lambda tensor, **kwargs: _FakeSnap(real_empty_like(tensor._data)),
    )

    snaps_gpu: dict = {}
    t1 = _FakeDeviceTensor(torch.arange(4, dtype=torch.float32), fake_dev)
    t2 = _FakeDeviceTensor(torch.arange(4, 8, dtype=torch.float32), fake_dev)
    engine_utils.prime_delta_snapshots(iter([("w1", t1, spec), ("w2", t2, spec)]), snaps_gpu, pin=True)
    assert synced == [fake_dev]
    assert snaps_gpu["w1"].copy_calls == 1 and snaps_gpu["w2"].copy_calls == 1

    # 3. prime_delta_snapshots still synchronizes in finally if generator raises mid-way.
    synced.clear()

    def failing_gen():
        yield "w1", t1, spec
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        engine_utils.prime_delta_snapshots(failing_gen(), snaps_gpu, pin=True)
    assert synced == [fake_dev]

    # 4. hf_delta_export synchronizes on exhaustion and on early close().
    from verl.checkpoint_engine.delta_sync import sparse_gather

    monkeypatch.setattr(
        sparse_gather,
        "shard_delta_indices",
        lambda local, base, thresh: (
            torch.tensor([0], dtype=torch.int64),
            local._data[:1],
        ),
    )

    synced.clear()
    export_gen = engine_utils.hf_delta_export(
        iter([("w1", t1, spec), ("w2", t2, spec)]),
        snaps_gpu,
        engine_utils._hf_entry_identity,
    )
    next(export_gen)
    assert synced == []  # D2H copies remain pipelined while iterating
    export_gen.close()
    assert synced == [fake_dev]

    synced.clear()
    list(
        engine_utils.hf_delta_export(
            iter([("w1", t1, spec), ("w2", t2, spec)]),
            snaps_gpu,
            engine_utils._hf_entry_identity,
        )
    )
    assert synced == [fake_dev]


def test_prime_and_hf_delta_export_cuda_multistream_no_corruption():
    """Real CUDA regression test for #8903: overwriting source shards on a
    secondary stream right after prime_delta_snapshots / hf_delta_export must
    not corrupt the pinned CPU snapshots."""
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from verl.workers.engine.spec import ShardSpec
    from verl.workers.engine.utils import _hf_entry_identity, hf_delta_export, prime_delta_snapshots

    numel = 1 << 22
    spec = ShardSpec(full_shape=(numel,))
    w = torch.full((numel,), 42.0, dtype=torch.float32, device="cuda")
    snaps: dict = {}
    other_stream = torch.cuda.Stream()

    # Ensure prior GPU work is queued before prime_delta_snapshots.
    w.mul_(1.0)
    prime_delta_snapshots(iter([("w", w, spec)]), snaps, pin=True)
    with torch.cuda.stream(other_stream):
        w.fill_(-999.0)
    other_stream.synchronize()
    assert torch.all(snaps["w"] == 42.0)

    w2 = torch.full((numel,), 7.0, dtype=torch.float32, device="cuda")
    w2.mul_(1.0)
    list(hf_delta_export(iter([("w", w2, spec)]), snaps, _hf_entry_identity))
    with torch.cuda.stream(other_stream):
        w2.fill_(-888.0)
    other_stream.synchronize()
    assert torch.all(snaps["w"] == 7.0)
