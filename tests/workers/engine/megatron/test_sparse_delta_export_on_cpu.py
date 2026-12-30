# Copyright 2026 Individual Contributor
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
"""Differential tests against the existing Megatron NaN export."""

import weakref
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from verl.workers.engine.megatron.utils import delta_export as de
from verl.workers.engine.megatron.utils.sparse_batch import NpuSparseDeltaBatch, prepare_npu_sparse_delta_batch
from verl.workers.engine.megatron.utils.sparse_layout import CoordinatePlan
from verl.workers.engine.spec import ShardSpec

BF16 = torch.bfloat16


class _Probe:
    """A stand-in for a Bridge mapping with the real exporter's gather contract."""

    def __init__(self, convert, tp_size=1, tp_rank=0, delegate=None):
        self.convert = convert
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.delegate = delegate

    def gather_from_tp_ranks(self, tensor):
        sentinel = float("nan") if tensor.is_floating_point() else -1
        chunks = [torch.full_like(tensor, sentinel)] * self.tp_size
        chunks[self.tp_rank] = tensor
        return chunks

    def megatron_to_hf(self, tensor, module):
        return self.convert(self, tensor, module)


@pytest.fixture(autouse=True)
def _allow_test_mappings(monkeypatch):
    monkeypatch.setattr(de, "_coordinate_mapping_types", lambda: (_Probe, (_Probe,)))


def _record(probe, shape, *, device="cpu", **kwargs):
    spec = ShardSpec(full_shape=shape or (0,), place=0, contributes=shape is not None)
    param = torch.empty(shape, dtype=BF16, device=device) if shape is not None else None
    return de.McoreParamExport("local.weight", param, spec, probe, None, **kwargs)


def _seed(rec):
    cache = {}
    de.mcore_hf_delta_entry(rec, 0, torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=BF16), cache)
    rec.slots = cache[rec.megatron_name]
    return cache


def _assert_identical(actual, expected):
    assert actual[:2] == expected[:2]
    assert actual[2].dtype == expected[2].dtype and torch.equal(actual[2], expected[2])
    assert actual[3].dtype == expected[3].dtype and torch.equal(actual[3], expected[3])
    assert actual[4].dtype == expected[4].dtype
    assert torch.equal(actual[4].view(torch.int16), expected[4].view(torch.int16))


@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("transpose", [False, True])
def test_tp_delta_matches_probe_and_never_calls_bridge_again(dim, rank, transpose):
    def parallel(self, tensor, module):
        return {"weight": torch.cat(self.gather_from_tp_ranks(tensor), dim=dim)}

    def outer(self, tensor, module):
        weight = self.delegate.megatron_to_hf(tensor, module)["weight"]
        return {"weight": weight.T.contiguous() if transpose else weight}

    rec = _record(_Probe(outer, delegate=_Probe(parallel, tp_size=2, tp_rank=rank)), (4, 7))
    cache = _seed(rec)
    de.prepare_sparse_delta_plans([rec], cache)
    assert rec.coordinate_plan is not None
    for idx in (torch.tensor([0, 6, 13, 19, 27]), torch.tensor([1, 7, 16, 20, 26])):
        values = torch.tensor([-0.0, float("nan"), 19.0, float("inf"), -0.5], dtype=BF16)
        expected = de.mcore_hf_delta_entry(rec, 0, idx, values, cache)
        original = rec.probe.convert

        def unexpected_probe(*args):
            pytest.fail("steady sparse export entered the NaN probe")

        rec.probe.convert = unexpected_probe
        actual = de.mcore_hf_delta_entry(rec, 0, idx, values, cache, use_coordinate_plan=True)
        _assert_identical(actual, expected)
        rec.probe.convert = original


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("rank", [0, 1])
def test_qkv_static_head_selection_matches_probe(bias, rank, monkeypatch):
    def qkv(self, tensor, module):
        gathered = torch.cat(self.gather_from_tp_ranks(tensor), dim=0)
        heads = gathered.reshape(8, 2, -1)
        q_heads = torch.cat([torch.arange(0, 2), torch.arange(4, 6)])
        k_heads = torch.arange(2, 8, 4)
        v_heads = torch.arange(3, 8, 4)
        shape = (-1,) if bias else (-1, tensor.shape[-1])
        return {
            name: heads[selection].reshape(shape)
            for name, selection in zip(("q", "k", "v"), (q_heads, k_heads, v_heads), strict=True)
        }

    rec = _record(_Probe(qkv, tp_size=2, tp_rank=rank), (8,) if bias else (8, 5))
    cache = _seed(rec)
    # Simulate the shared directory having additional slots from another rank.
    rec.slots = [("remote", (10,)), *cache[rec.megatron_name][::-1]]
    de.prepare_sparse_delta_plans([rec], cache)
    plan = rec.coordinate_plan
    assert plan is not None and plan.head_lookup is not None
    assert len(plan.head_lookup.rows) == 4  # one row per local head, not per weight element
    idx = torch.arange(0, rec.param.numel(), 3)
    values = idx.to(BF16) - 1
    values[:3] = torch.tensor([-0.0, float("nan"), float("inf")], dtype=BF16)
    reference = de.mcore_hf_delta_entry(rec, 0, idx, values, cache)
    generic_rec = replace(rec, coordinate_plan=replace(plan, head_lookup=None))
    generic = de.mcore_hf_delta_entry(generic_rec, 0, idx, values, cache, use_coordinate_plan=True)
    _assert_identical(generic, reference)

    def unexpected_search(*args, **kwargs):
        pytest.fail("shared head lookup called the generic per-output search")

    monkeypatch.setattr(torch, "searchsorted", unexpected_search)
    _assert_identical(de.mcore_hf_delta_entry(rec, 0, idx, values, cache, use_coordinate_plan=True), reference)
    assert reference[2][0] == 0
    for empty_idx, empty_values in (
        (idx[:0], values[:0]),
        (idx[:2], torch.full_like(values[:2], float("nan"))),
    ):
        reference = de.mcore_hf_delta_entry(rec, 0, empty_idx, empty_values, cache)
        actual = de.mcore_hf_delta_entry(rec, 0, empty_idx, empty_values, cache, use_coordinate_plan=True)
        _assert_identical(actual, reference)


@pytest.mark.parametrize("reason", ["overlap", "hole", "unaligned_tp"])
def test_non_partitioned_selectors_keep_generic_coordinate_plan(reason):
    def convert(self, tensor, module):
        packed = torch.cat(self.gather_from_tp_ranks(tensor))
        heads = packed.reshape(-1, 2)
        right_start = {"overlap": 1, "hole": 3, "unaligned_tp": 1}[reason]
        return {
            "left": heads[torch.arange(0, 2 if reason != "unaligned_tp" else 1)],
            "right": heads[torch.arange(right_start, heads.shape[0])],
        }

    unaligned = reason == "unaligned_tp"
    rec = _record(_Probe(convert, tp_size=2, tp_rank=int(unaligned)), (3,) if unaligned else (8,))
    cache = _seed(rec)
    de.prepare_sparse_delta_plans([rec], cache)
    plan = rec.coordinate_plan
    assert plan is not None and plan.head_lookup is None
    idx = torch.arange(rec.param.numel())
    values = idx.to(BF16)
    reference = de.mcore_hf_delta_entry(rec, 0, idx, values, cache)
    actual = de.mcore_hf_delta_entry(rec, 0, idx, values, cache, use_coordinate_plan=True)
    _assert_identical(actual, reference)


def test_gated_split_and_full_shard_replay_are_unchanged(monkeypatch):
    def gated(self, tensor, module):
        gate, up = zip(*(chunk.chunk(2) for chunk in self.gather_from_tp_ranks(tensor)), strict=True)
        return {"gate": torch.cat(gate), "up": torch.cat(up)}

    rec = _record(_Probe(gated, tp_size=2, tp_rank=1), (6, 2))
    cache = _seed(rec)
    de.prepare_sparse_delta_plans([rec], cache)
    plan = rec.coordinate_plan
    assert plan is not None
    idx = torch.tensor([0, 1, 4, 6, 7, 11])
    values = idx.to(BF16)
    expected = de.mcore_hf_delta_entry(rec, 0, idx, values, cache)
    _assert_identical(de.mcore_hf_delta_entry(rec, 0, idx, values, cache, use_coordinate_plan=True), expected)

    def unexpected_plan(*args):
        pytest.fail("full shard export entered the steady delta plan")

    monkeypatch.setattr(plan, "execute", unexpected_plan)
    flat = torch.arange(12, dtype=BF16)
    record = (rec.megatron_name, flat, rec.spec)
    (indexed,) = de.mcore_hf_shard_export([record], {rec.megatron_name: rec}, cache, with_indices=True)
    (replayed,) = de.mcore_hf_shard_export([record], {rec.megatron_name: rec}, cache, with_indices=False)
    assert replayed[4] is None and torch.equal(replayed[5], indexed[5])


@pytest.mark.parametrize("reason", ["value_math", "fused_concat", "grouped", "shape_mismatch", "custom_mapping"])
def test_unsupported_layout_keeps_nan_path(reason):
    class Custom(_Probe):
        pass

    def convert(self, tensor, module):
        if reason == "value_math":
            return {"weight": tensor * 2}
        if reason == "fused_concat":
            return {"weight": torch.cat([tensor, tensor])}
        return {"weight": tensor}

    kind = Custom if reason == "custom_mapping" else _Probe
    rec = _record(kind(convert), (2, 3), grouped_export=de._GroupedExportMeta(1, 2) if reason == "grouped" else None)
    cache = _seed(rec)
    if reason == "shape_mismatch":
        rec.slots = cache[rec.megatron_name] = [("weight", (3, 2))]
    de.prepare_sparse_delta_plans([rec], cache)
    assert rec.coordinate_plan is None
    idx = torch.tensor([0, 5])
    vals = torch.tensor([1.0, -0.0], dtype=BF16)
    reference = de.mcore_hf_delta_entry(rec, 0, idx, vals, cache)
    _assert_identical(de.mcore_hf_delta_entry(rec, 0, idx, vals, cache, use_coordinate_plan=True), reference)


def test_snapshot_diff_reuses_plan_across_steady_rounds():
    from verl.workers.engine.utils import hf_delta_export, prime_delta_snapshots

    def row(self, tensor, module):
        return {"weight": torch.cat(self.gather_from_tp_ranks(tensor), dim=1)}

    rec = _record(_Probe(row, tp_size=2, tp_rank=1), (2, 3))
    rec.param.zero_()
    cache = _seed(rec)
    source = [(rec.megatron_name, rec.param, rec.spec)]
    direct_snap, reference_snap = {}, {}
    for snap in (direct_snap, reference_snap):
        prime_delta_snapshots(source, snap, pin=False)
    de.prepare_sparse_delta_plans([rec], cache)
    plan = rec.coordinate_plan
    assert plan is not None

    def export(snap, direct):
        def entry(name, spec, place, idx, vals):
            return de.mcore_hf_delta_entry(rec, place, idx, vals, cache, use_coordinate_plan=direct)

        (payload,) = hf_delta_export(source, snap, entry)
        assert payload[-1] is None  # unchanged gather routing from ShardSpec
        return payload[:-1]

    for updates in ((-0.0, 2.0), (1.0, 2.0), (1.0, 2.0)):
        rec.param[:, 1] = torch.tensor(updates, dtype=BF16)
        _assert_identical(export(direct_snap, True), export(reference_snap, False))
        assert rec.coordinate_plan is plan
    assert export(direct_snap, True)[2].tolist() == [0]


def test_wide_indices_and_empty_pp_placeholder():
    def column(self, tensor, module):
        return {"wide": torch.cat(self.gather_from_tp_ranks(tensor))}

    local_size = 1 << 30
    slots = [("wide", (3 * local_size,))]
    rec = _record(_Probe(column, tp_size=3, tp_rank=2), (local_size,), device="meta", slots=slots)
    remote = _record(None, None, slots=slots)
    cache = {rec.megatron_name: slots}
    de.prepare_sparse_delta_plans([rec, remote], cache)
    assert rec.coordinate_plan is not None and remote.coordinate_plan is None
    idx = torch.tensor([0, 31])
    vals = torch.tensor([-0.0, 2.0], dtype=BF16)
    _, _, counts, out_idx, out_val = de.mcore_hf_delta_entry(rec, 0, idx, vals, cache, use_coordinate_plan=True)
    assert out_idx.dtype == torch.int64 and out_idx.tolist() == [1 << 31, (1 << 31) + 31]
    assert counts.tolist() == [2] and torch.equal(out_val.view(torch.int16), vals.view(torch.int16))
    for row in (rec, remote):
        expected = de.mcore_hf_delta_entry(row, 0, idx[:0], vals[:0], cache)
        actual = de.mcore_hf_delta_entry(row, 0, idx[:0], vals[:0], cache, use_coordinate_plan=True)
        _assert_identical(actual, expected)
        assert actual[2].tolist() == [0] and actual[3].dtype == torch.int64


def _identity(self, tensor, module):
    return {"weight": tensor}


def _submit_identity(inputs, index_dtype):
    assert all(plan._npu_programs == {"weight": (((), ()),)} for plan, _, _ in inputs)
    return SimpleNamespace(finish=lambda: [{"weight": (idx.to(index_dtype), vals)} for _, idx, vals in inputs])


def test_batched_steady_export_keeps_order_and_fallbacks():
    def unsupported(self, tensor, module):
        return {"weight": tensor + 1}  # value math is not traced

    records, shards, cache, snaps = [], [], {}, {}
    for i, (fn, size) in enumerate(
        ((_identity, 8), (_identity, 8), (_identity, 8), (unsupported, 8), (_identity, 1000), (_identity, 8))
    ):
        rec = _record(_Probe(fn), (size,))
        rec.megatron_name = str(i)
        rec.spec = replace(rec.spec, gather_group=object())
        rec.param.fill_(i + 1)
        initial = torch.zeros_like(rec.param) if i != 1 else rec.param.clone()  # one empty row
        snaps[rec.megatron_name] = initial
        cache.update(_seed(rec))
        records.append(rec)
        shards.append((rec.megatron_name, rec.param, rec.spec))
    assert prepare_npu_sparse_delta_batch(records, cache) is None  # CPU must not load Ascend Triton
    de.prepare_sparse_delta_plans(records, cache)
    assert records[3].coordinate_plan is None
    by_name = {rec.megatron_name: rec for rec in records}
    submitted = []

    def fake_submit(inputs, *, index_dtype, metrics, sort_order):
        submitted.append(len(inputs))
        return _submit_identity(inputs, index_dtype)

    batch = NpuSparseDeltaBatch(records, fake_submit, max_rows=4, max_bytes=2 * 48 * 256)
    baseline = list(de.mcore_hf_delta_export(shards, by_name, cache, {k: v.clone() for k, v in snaps.items()}))
    metrics = Counter()
    actual = list(de.mcore_hf_delta_export(shards, by_name, cache, snaps, batch=batch, metrics=metrics))
    assert submitted == [2, 1] and metrics["max_fused_rows"] == 2
    assert all(torch.equal(snaps[rec.megatron_name], rec.param) for rec in records)
    for want, got, (_, _, spec) in zip(baseline, actual, shards, strict=True):
        assert got[-1] is want[-1] is spec.gather_group
        _assert_identical(got[:-1], want[:-1])


@pytest.fixture
def _live_delta_rows():
    records, cache, snaps = {}, {}, {}
    for i in range(3):
        rec = _record(_Probe(_identity), (8,))
        rec.megatron_name = str(i)
        rec.param.fill_(i + 1)
        cache.update(_seed(rec))
        records[rec.megatron_name] = rec
        snaps[rec.megatron_name] = torch.zeros_like(rec.param)
    de.prepare_sparse_delta_plans(list(records.values()), cache)
    return records, cache, snaps


@pytest.mark.parametrize("failure", ("submit", "finish", "close", "compile"))
def test_snapshot_commit_waits_for_each_exported_record(_live_delta_rows, failure):
    records, cache, snaps = _live_delta_rows
    attempted = []

    class CompileError(Exception):
        pass

    def fail():
        raise RuntimeError("injected fusion failure")

    def submit(inputs, *, index_dtype, metrics, sort_order):
        attempted.append(len(inputs))
        if len(attempted) == 1:
            # The byte limit caused the next row to be read before flushing.
            # Even that next row must still have its old CPU snapshot.
            assert not any(snap.count_nonzero() for snap in snaps.values())
            if failure == "submit":
                fail()
            if failure == "finish":
                return SimpleNamespace(finish=fail)
            if failure == "compile":
                raise CompileError("injected compilation failure")
        return _submit_identity(inputs, index_dtype)

    batch = NpuSparseDeltaBatch(records.values(), submit, max_bytes=2 * 48 * 256 + 1, compile_errors=(CompileError,))

    def export(bases, enabled=True):
        shards = ((name, rec.param, rec.spec) for name, rec in records.items())
        return de.mcore_hf_delta_export(shards, records, cache, bases, batch=batch if enabled else None)

    baseline = list(export({k: v.clone() for k, v in snaps.items()}, enabled=False))
    stream = export(snaps)
    if failure in ("submit", "finish"):
        with pytest.raises(RuntimeError, match="injected fusion failure"):
            next(stream)
        assert not any(snap.count_nonzero() for snap in snaps.values())
        result = list(export(snaps))
    elif failure == "close":
        first = next(stream)
        assert torch.equal(snaps["0"], records["0"].param)
        assert not snaps["1"].count_nonzero() and not snaps["2"].count_nonzero()
        stream.close()
        retry = list(export(snaps))
        assert retry[0][2].tolist() == [0]
        result = [first, *retry[1:]]
    else:
        result = list(stream)
        assert attempted == [2]  # both the failed window and subsequent rows fall back
    for got, want in zip(result, baseline, strict=True):
        _assert_identical(got[:-1], want[:-1])
    assert all(torch.equal(snaps[name], rec.param) for name, rec in records.items())


def test_wide_transpose_runs_outside_fused_windows(_live_delta_rows, monkeypatch):
    from verl.workers.engine.megatron.utils import sparse_batch as sb

    normal, cache, _ = _live_delta_rows
    width = 8192
    wide_slots = [("wide", (width, width))]
    wide = SimpleNamespace(
        param=torch.empty((width, width), dtype=BF16, device="meta"),
        megatron_name="wide",
        slots=wide_slots,
        coordinate_plan=CoordinatePlan.compile(lambda t: {"wide": t.t()}, (width, width), BF16, "cpu", wide_slots),
    )
    # This many changed elements would have passed the previous estimate.
    assert 698_880 * 48 < 32 << 20
    assert sb._needs_wide_sort(sb._lower(wide.coordinate_plan))
    events = []
    original_sort = sb._exact_sort

    def checked_sort(idx, bound):
        events.append(("wide_sort", bound))
        return original_sort(idx, bound)

    monkeypatch.setattr(sb, "_exact_sort", checked_sort)

    def submit(inputs, *, index_dtype, metrics, sort_order):
        events.append(("submit", len(inputs)))
        return _submit_identity(inputs, index_dtype)

    rows = [
        (normal["0"], 0, torch.tensor([0]), torch.tensor([1], dtype=BF16), None),
        (wide, 0, torch.tensor([3000, width + 500, width + 3000]), torch.tensor([1, 2, 3], dtype=BF16), None),
        (normal["1"], 0, torch.tensor([0]), torch.tensor([2], dtype=BF16), None),
    ]
    batch = NpuSparseDeltaBatch([*normal.values(), wide], submit)
    output = list(de.export_mcore_delta_entries(rows, cache, batch=batch))
    assert events == [("submit", 1), ("wide_sort", width * width), ("submit", 1)]
    assert output[1][3].tolist() == [500 * width + 1, 3000 * width, 3000 * width + 1]
    assert output[1][4].tolist() == [2, 1, 3]


def test_retained_dense_conversion_buffers_are_bounded_in_batch():
    records, cache, snaps = {}, {}, {}
    for i in range(4):
        rec = _record(_Probe(_identity), (64,))
        rec.megatron_name = str(i)
        rec.param = torch.nn.Parameter(torch.full((64,), i + 1, dtype=torch.float16), requires_grad=False)
        cache.update(_seed(rec))
        records[rec.megatron_name] = rec
        # Row 0 and 1 are unchanged; row 2 and 3 changed. Each FP16 -> BF16
        # conversion allocates a 128-byte temporary dense buffer.
        snaps[rec.megatron_name] = rec.param.detach().to(BF16) if i < 2 else torch.zeros(64, dtype=BF16)
    de.prepare_sparse_delta_plans(list(records.values()), cache)

    live_buffers = []
    max_live_at_submit = []
    submitted = []

    def _make_shard(rec):
        buf = rec.param.detach().to(BF16).reshape(-1)
        live_buffers.append(weakref.ref(buf))
        return rec.megatron_name, buf, rec.spec

    def shards():
        for rec in records.values():
            yield _make_shard(rec)

    def submit(inputs, *, index_dtype, metrics, sort_order):
        submitted.append(len(inputs))
        max_live_at_submit.append(sum(ref() is not None for ref in live_buffers))
        return _submit_identity(inputs, index_dtype)

    # Scratch for one 64-element row is 48 * 256 = 12288 bytes; adding 128 bytes
    # of temporary dense buffer makes one row 12416 bytes, so two changed rows
    # (24832 bytes) exceed max_bytes and must flush one at a time.
    batch = NpuSparseDeltaBatch(records.values(), submit, max_rows=8, max_bytes=48 * 256 + 128)
    stream = de.mcore_hf_delta_export(shards(), records, cache, snaps, batch=batch)

    # Unchanged rows emit immediately without buffering or retaining their dense copy.
    first = next(stream)
    assert first[2].tolist() == [0]
    assert len(live_buffers) == 1 and live_buffers[0]() is None
    second = next(stream)
    assert second[2].tolist() == [0]
    assert len(live_buffers) == 2 and live_buffers[1]() is None

    # Changed rows flush individually because retained dense buffer bytes hit max_bytes,
    # while snapshot commits still wait until each row is yielded.
    third = next(stream)
    assert third[2].tolist() == [64]
    assert torch.equal(snaps["2"], records["2"].param.detach().to(BF16))
    assert not snaps["3"].count_nonzero()
    assert live_buffers[2]() is None

    fourth = next(stream)
    assert fourth[2].tolist() == [64]
    assert torch.equal(snaps["3"], records["3"].param.detach().to(BF16))
    assert live_buffers[3]() is None
    assert submitted == [1, 1] and max_live_at_submit == [1, 1]
