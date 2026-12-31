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


def _make_fake_packed_moe_fsdp_engine(
    monkeypatch, *, model_type: str, num_experts: int = 4, inter: int = 6, hidden: int = 8
):
    """Build a minimal CPU-only FSDPEngine holding packed 3-D MoE params + a dense control."""
    from types import SimpleNamespace

    import torch.nn as nn

    import verl.workers.engine.fsdp.transformer_impl as fsdp_impl
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    class _SyntheticMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([nn.Module()])
            layer = self.model.layers[0]
            layer.self_attn = nn.Module()
            layer.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            layer.mlp = nn.Module()
            layer.mlp.experts = nn.Module()
            layer.mlp.experts.gate_up_proj = nn.Parameter(
                torch.randn(num_experts, 2 * inter, hidden, dtype=torch.bfloat16)
            )
            layer.mlp.experts.down_proj = nn.Parameter(torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16))

    monkeypatch.setattr(fsdp_impl, "get_device_id", lambda: torch.device("cpu"))
    monkeypatch.setattr(fsdp_impl, "log_gpu_memory_usage", lambda *args, **kwargs: None)
    engine = object.__new__(FSDPEngine)
    engine.module = _SyntheticMoE()
    engine.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type), lora={})
    engine._is_lora = False
    engine._uses_fsdp2_cpu_offload_policy = True
    engine._is_offload_param = False
    engine._delta_shard_snap = {}
    return engine


def _apply_delta_entries(target: dict[str, torch.Tensor], entries) -> None:
    """Apply HF-coordinate delta entries onto a rollout weight dict (failing with KeyError on unknown names)."""
    for slots, _dtype_str, counts, hf_idx, hf_val, _pg in entries:
        off = 0
        for (hf_name, hf_shape), c in zip(slots, counts.tolist(), strict=True):
            assert hf_name in target, f"delta emitted key {hf_name!r} never delivered by seed export"
            dst = target[hf_name]
            assert tuple(dst.shape) == tuple(hf_shape)
            if c:
                flat = dst.reshape(-1)
                flat[hf_idx[off : off + c].to(torch.int64)] = hf_val[off : off + c]
            off += c
        assert off == int(hf_idx.numel()) == int(hf_val.numel())


def test_fsdp_delta_packed_moe_matches_full_unfused_export(monkeypatch):
    """Issue #9257: FSDP steady delta export for packed 3-D MoE params (e.g. Qwen3-30B-A3B)
    must emit the same per-expert HF names as ``_get_per_tensor_param`` (``unfuse_moe_params``)
    and reconstruct every updated expert tensor bit-identically."""
    torch.manual_seed(42)
    engine = _make_fake_packed_moe_fsdp_engine(monkeypatch, model_type="qwen3_moe", num_experts=4, inter=6, hidden=8)

    seed_gen, _ = engine._get_per_tensor_param()
    rollout_weights = {name: tensor.clone() for name, tensor in seed_gen}
    assert "model.layers.0.mlp.experts.gate_up_proj" not in rollout_weights
    assert "model.layers.0.mlp.experts.down_proj" not in rollout_weights
    assert "model.layers.0.mlp.experts.0.gate_proj.weight" in rollout_weights
    assert "model.layers.0.mlp.experts.3.up_proj.weight" in rollout_weights
    assert "model.layers.0.mlp.experts.3.down_proj.weight" in rollout_weights
    assert "model.layers.0.self_attn.q_proj.weight" in rollout_weights

    engine.prime_delta_snapshots()

    with torch.no_grad():
        experts = engine.module.model.layers[0].mlp.experts
        experts.gate_up_proj[0, 1, 2] += 1.5  # expert 0 gate_proj
        experts.gate_up_proj[0, 7, 5] -= 2.0  # expert 0 up_proj
        experts.gate_up_proj[3, 11, 7] += 3.25  # expert 3 up_proj last element
        experts.down_proj[2, 4, 3] -= 1.25  # expert 2 down_proj
        engine.module.model.layers[0].self_attn.q_proj.weight[0, 0] += 0.5  # dense control

    delta_gen, _ = engine.get_per_tensor_param_delta_shard()
    entries = list(delta_gen)
    emitted_names = [hf_name for slots, *_ in entries for hf_name, _ in slots]
    assert set(emitted_names) == set(rollout_weights.keys())

    _apply_delta_entries(rollout_weights, entries)

    ref_gen, _ = engine._get_per_tensor_param()
    reference = dict(ref_gen)
    assert set(rollout_weights.keys()) == set(reference.keys())
    for k, ref_t in reference.items():
        assert torch.equal(rollout_weights[k].view(torch.int16), ref_t.view(torch.int16)), f"mismatch on {k}"

    # No further changes -> all zero counts
    delta_gen2, _ = engine.get_per_tensor_param_delta_shard()
    for _slots, _dt, counts, hf_idx, hf_val, _pg in delta_gen2:
        assert counts.sum().item() == 0 and hf_idx.numel() == 0 and hf_val.numel() == 0


def test_fsdp_delta_gpt_oss_keeps_packed_moe_names(monkeypatch):
    """GPT-OSS keeps packed 3-D expert tensors in both full and delta exports."""
    torch.manual_seed(7)
    engine = _make_fake_packed_moe_fsdp_engine(monkeypatch, model_type="gpt_oss", num_experts=3, inter=4, hidden=6)

    seed_gen, _ = engine._get_per_tensor_param()
    rollout_weights = {name: tensor.clone() for name, tensor in seed_gen}
    assert "model.layers.0.mlp.experts.gate_up_proj" in rollout_weights
    assert "model.layers.0.mlp.experts.down_proj" in rollout_weights

    engine.prime_delta_snapshots()
    with torch.no_grad():
        experts = engine.module.model.layers[0].mlp.experts
        experts.gate_up_proj[1, 5, 2] += 2.0
        experts.down_proj[2, 3, 1] -= 1.5

    delta_gen, _ = engine.get_per_tensor_param_delta_shard()
    entries = list(delta_gen)
    emitted_names = [hf_name for slots, *_ in entries for hf_name, _ in slots]
    assert set(emitted_names) == set(rollout_weights.keys())

    _apply_delta_entries(rollout_weights, entries)
    ref_gen, _ = engine._get_per_tensor_param()
    for k, ref_t in ref_gen:
        assert torch.equal(rollout_weights[k].view(torch.int16), ref_t.view(torch.int16)), f"mismatch on {k}"


def test_fsdp_hf_delta_entry_still_rejects_to_hf_chunk():
    """Specs carrying an explicit ``to_hf_chunk`` converter still belong to the owning backend (e.g. veomni)."""
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
    from verl.workers.engine.spec import ShardSpec

    engine = object.__new__(FSDPEngine)
    spec = ShardSpec(full_shape=(2, 4), to_hf_chunk=lambda s, seg: [("w", seg)])
    with pytest.raises(NotImplementedError, match="converter specs"):
        engine._hf_delta_entry("w", spec, 0, torch.empty(0, dtype=torch.int64), torch.empty(0))


def test_fused_moe_hf_slots_matches_unfuse_and_expand_entry():
    """``fused_moe_hf_slots`` matches both ``unfuse_moe_params`` and ``expand_fused_moe_entry``."""
    from verl.checkpoint_engine.sharded_p2p_layout import expand_fused_moe_entry
    from verl.workers.engine.fsdp.utils.fsdp_utils import fused_moe_hf_slots, unfuse_moe_params

    num_experts, inter, hidden = 4, 6, 8
    cases = [
        ("model.layers.0.mlp.experts.gate_up_proj", torch.randn(num_experts, 2 * inter, hidden, dtype=torch.bfloat16)),
        ("model.layers.0.mlp.experts.down_proj", torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16)),
        (
            "language_model.model.layers.2.mlp.experts.gate_up_proj",
            torch.randn(num_experts, 2 * inter, hidden, dtype=torch.bfloat16),
        ),
    ]
    for name, tensor in cases:
        slots = fused_moe_hf_slots(name, tuple(tensor.shape), "qwen3_moe")
        ref = [(n, tuple(t.shape)) for n, t in unfuse_moe_params([(name, tensor)], "qwen3_moe")]
        expanded = [
            (e.name, e.shape) for e in expand_fused_moe_entry(name, tuple(tensor.shape), tensor.dtype, "qwen3_moe")
        ]
        assert slots == ref == expanded

    # Non-expanded cases return None
    assert (
        fused_moe_hf_slots("model.layers.0.mlp.experts.gate_up_proj", (num_experts, 2 * inter, hidden), "gpt_oss")
        is None
    )
    assert fused_moe_hf_slots("model.layers.0.mlp.experts.down_proj", (num_experts, hidden, inter), "gpt_oss") is None
    assert fused_moe_hf_slots("model.layers.0.mlp.experts.0.gate_proj.weight", (inter, hidden), "qwen3_moe") is None
    assert fused_moe_hf_slots("model.layers.0.self_attn.q_proj.weight", (hidden, hidden), "qwen3_moe") is None

    with pytest.raises(AssertionError, match="2\\*intermediate"):
        fused_moe_hf_slots("model.layers.0.mlp.experts.gate_up_proj", (num_experts, 7, hidden), "qwen3_moe")


@pytest.mark.parametrize(
    "param_name,full_shape,blocks",
    [
        # Shard(0) even across 2 ranks
        (
            "model.layers.0.mlp.experts.gate_up_proj",
            (4, 6, 8),
            [((2, 6, 8), (0, 0, 0)), ((2, 6, 8), (2, 0, 0))],
        ),
        # Shard(0) uneven across 3 ranks (2, 1, 1)
        (
            "model.layers.0.mlp.experts.down_proj",
            (4, 8, 3),
            [((2, 8, 3), (0, 0, 0)), ((1, 8, 3), (2, 0, 0)), ((1, 8, 3), (3, 0, 0))],
        ),
        # Shard(1) uneven straddling the gate/up boundary ([0:4) covers gate [0:3) + up row 0, [4:6) covers up rows 1-2)
        (
            "model.layers.0.mlp.experts.gate_up_proj",
            (4, 6, 8),
            [((4, 4, 8), (0, 0, 0)), ((4, 2, 8), (0, 4, 0))],
        ),
        # Shard(2) along hidden/inter dim
        (
            "model.layers.0.mlp.experts.gate_up_proj",
            (4, 6, 8),
            [((4, 6, 5), (0, 0, 0)), ((4, 6, 3), (0, 0, 5))],
        ),
        (
            "model.layers.0.mlp.experts.down_proj",
            (4, 8, 6),
            [((4, 8, 4), (0, 0, 0)), ((4, 8, 2), (0, 0, 4))],
        ),
        # 2-D sharding (Shard(0), Shard(1)) with uneven dim-1 split
        (
            "model.layers.0.mlp.experts.gate_up_proj",
            (4, 6, 8),
            [
                ((2, 4, 8), (0, 0, 0)),
                ((2, 2, 8), (0, 4, 0)),
                ((2, 4, 8), (2, 0, 0)),
                ((2, 2, 8), (2, 4, 0)),
            ],
        ),
    ],
)
def test_hf_entry_contiguous_slots_sharding_geometries(param_name, full_shape, blocks):
    """Multi-rank sharded delta reconstruction over Shard(0), uneven Shard(1) straddling gate/up,
    Shard(2), 2-D sharding, plus an HSDP non-contributing replica rank."""
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
    from verl.workers.engine.fsdp.utils.fsdp_utils import fused_moe_hf_slots, unfuse_moe_params
    from verl.workers.engine.spec import BlockPlacement, ShardSpec
    from verl.workers.engine.utils import hf_delta_export, prime_delta_snapshots

    torch.manual_seed(123)
    w0 = torch.randn(full_shape, dtype=torch.bfloat16)
    w1 = w0.clone()
    # Mutate ~25% of elements across all experts and dims
    mask = torch.rand(full_shape) < 0.25
    w1[mask] = w1[mask] + 1.75

    rollout = {k: v.clone() for k, v in unfuse_moe_params([(param_name, w0)], "qwen3_moe")}
    reference = dict(unfuse_moe_params([(param_name, w1)], "qwen3_moe"))
    slots = fused_moe_hf_slots(param_name, full_shape, "qwen3_moe")
    assert slots is not None

    engine = object.__new__(FSDPEngine)

    def _slice_block(tensor, local_shape, offset):
        slices = tuple(slice(o, o + dim) for o, dim in zip(offset, local_shape, strict=True))
        return tensor[slices].contiguous().reshape(-1)

    # Include an extra HSDP replica rank (contributes=False) duplicating rank 0's block
    rank_specs = [(local_shape, offset, True) for local_shape, offset in blocks] + [(blocks[0][0], blocks[0][1], False)]

    seen_positions: dict[str, set[int]] = {k: set() for k in rollout}
    for local_shape, offset, contributes in rank_specs:
        spec = ShardSpec(
            full_shape=full_shape,
            place=BlockPlacement(local_shape, offset, full_shape),
            contributes=contributes,
            hf_slots=slots,
        )
        snaps: dict = {}
        prime_delta_snapshots(iter([(param_name, _slice_block(w0, local_shape, offset), spec)]), snaps, pin=False)

        updated_local = _slice_block(w1, local_shape, offset)
        ((got_slots, dtype_str, counts, hf_idx, hf_val, _pg),) = list(
            hf_delta_export(iter([(param_name, updated_local, spec)]), snaps, engine._hf_delta_entry)
        )
        assert got_slots == slots
        assert dtype_str == "bfloat16"
        assert hf_idx.dtype == torch.int32
        assert torch.equal(snaps[param_name], updated_local)

        if not contributes:
            assert counts.sum().item() == 0 and hf_idx.numel() == 0 and hf_val.numel() == 0
            continue

        # Check disjoint index ownership across ranks and apply to rollout weights
        off = 0
        for (hf_name, _), c in zip(got_slots, counts.tolist(), strict=True):
            if c:
                pos_list = hf_idx[off : off + c].tolist()
                assert seen_positions[hf_name].isdisjoint(pos_list), f"duplicate index on {hf_name}"
                seen_positions[hf_name].update(pos_list)
            off += c
        _apply_delta_entries(rollout, [(got_slots, dtype_str, counts, hf_idx, hf_val, None)])

    for k, ref_t in reference.items():
        assert torch.equal(rollout[k].view(torch.int16), ref_t.view(torch.int16)), f"mismatch on {k}"


def test_hf_entry_contiguous_slots_large_tensor_no_int32_overflow():
    """Packed MoE tensors exceeding 2^31 total elements must translate offsets in int64
    without overflowing int32 while keeping per-slot indices int32 (or int64 if a single slot >= 2^31)."""
    from verl.workers.engine.fsdp.utils.fsdp_utils import fused_moe_hf_slots
    from verl.workers.engine.spec import BlockPlacement, ShardSpec
    from verl.workers.engine.utils import _hf_entry_contiguous_slots

    # 256 * 4096 * 4096 = 4,294,967,296 > 2^31; each gate/up slot is (2048, 4096) = 8,388,608 < 2^31.
    full_shape = (256, 4096, 4096)
    slot_numel = 2048 * 4096
    slots = fused_moe_hf_slots("model.layers.0.mlp.experts.gate_up_proj", full_shape, "qwen3_moe")
    assert slots is not None and len(slots) == 512

    spec = ShardSpec(full_shape=full_shape, hf_slots=slots)
    place = BlockPlacement(local_shape=(1, 4096, 4096), global_offset=(255, 0, 0), full_shape=full_shape)

    # Touch one element in expert 255 gate_proj (local 17) and one in expert 255 up_proj (local slot_numel + 42).
    lidx = torch.tensor([17, slot_numel + 42], dtype=torch.int64)
    lval = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    got_slots, _dt, counts, hf_idx, hf_val = _hf_entry_contiguous_slots(
        "model.layers.0.mlp.experts.gate_up_proj", spec, place, lidx, lval
    )
    assert got_slots == slots
    assert counts.sum().item() == 2
    assert counts[510].item() == 1 and counts[511].item() == 1
    assert hf_idx.dtype == torch.int32
    assert hf_idx.tolist() == [17, 42]
    assert torch.equal(hf_val, lval)

    # Empty rank must agree on idx dtype (int32) and slot count (512).
    _, _, empty_counts, empty_idx, _ = _hf_entry_contiguous_slots(
        "model.layers.0.mlp.experts.gate_up_proj",
        spec,
        place,
        torch.empty(0, dtype=torch.int64),
        torch.empty(0, dtype=torch.bfloat16),
    )
    assert empty_counts.shape == (512,) and empty_counts.sum().item() == 0
    assert empty_idx.dtype == torch.int32

    # When a single slot itself >= 2^31, both non-empty and empty ranks must emit int64.
    huge_spec = ShardSpec(full_shape=(2, 65536, 32768), hf_slots=[("e.0", (65536, 32768)), ("e.1", (65536, 32768))])
    huge_slot_numel = 65536 * 32768  # 2^31
    for idxs in ([huge_slot_numel - 1], []):
        li = torch.tensor(idxs, dtype=torch.int64)
        lv = torch.ones(len(idxs), dtype=torch.bfloat16)
        _, _, c, hi, _ = _hf_entry_contiguous_slots("e", huge_spec, huge_slot_numel, li, lv)
        assert hi.dtype == torch.int64
        if idxs:
            assert c.tolist() == [0, 1] and hi.tolist() == [huge_slot_numel - 1]
        else:
            assert c.tolist() == [0, 0]


def test_fsdp_packed_moe_delta_flush_decode_roundtrip(monkeypatch):
    """Packed MoE deltas flow cleanly through ``_GatherQueue`` -> ``_FlushBucket`` ->
    ``DeltaShardedCheckpointEngine._assemble_flush`` -> ``delta_loader._decode_one``."""
    from verl.checkpoint_engine.delta_checkpoint_engine import (
        DeltaShardedCheckpointEngine,
        _bucket_sliced,
        _FlushBucket,
        _GatherQueue,
    )
    from verl.workers.rollout.sglang.utils.delta_loader import _decode_one

    torch.manual_seed(99)
    engine = _make_fake_packed_moe_fsdp_engine(monkeypatch, model_type="qwen3_moe", num_experts=3, inter=4, hidden=6)

    seed_gen, _ = engine._get_per_tensor_param()
    rollout = {name: tensor.clone() for name, tensor in seed_gen}
    engine.prime_delta_snapshots()

    with torch.no_grad():
        experts = engine.module.model.layers[0].mlp.experts
        experts.gate_up_proj[1, 2, 3] += 2.5  # expert 1 gate_proj
        experts.gate_up_proj[2, 6, 1] -= 1.75  # expert 2 up_proj
        experts.down_proj[0, 5, 2] += 0.75  # expert 0 down_proj

    ckpt_engine = object.__new__(DeltaShardedCheckpointEngine)
    ckpt_engine.encoding = "indices"
    flushes = []
    bucket = _FlushBucket(1 << 20, ckpt_engine._assemble_flush, lambda flush, _is_last: flushes.append(flush))

    def _consume(name, dtype_str, full_shape, _full_numel, aidx, aval):
        if aidx is not None and aidx.numel():
            _bucket_sliced(bucket, name, dtype_str, full_shape, aidx, aval)

    gq = _GatherQueue(batch_k=4, max_round_bytes=1 << 20, is_r0=True, consume=_consume)
    delta_gen, _ = engine.get_per_tensor_param_delta_shard()
    for slots, dtype_str, counts, hf_idx, hf_val, pg in delta_gen:
        gq.put(pg, slots, dtype_str, counts, hf_idx, hf_val)
    gq.flush_all()
    bucket.seal()
    bucket.emit(is_last=True)

    assert len(flushes) == 1
    flush = flushes[0]
    for p in flush.params:
        assert p.name in rollout, f"wire flush shipped unknown key {p.name!r}"
        decoded = _decode_one("indices", flush.positions_cpu, flush.values_gpu, vars(p))
        mask = ~torch.isnan(decoded)
        rollout[p.name][mask] = decoded[mask]

    ref_gen, _ = engine._get_per_tensor_param()
    for k, ref_t in ref_gen:
        assert torch.equal(rollout[k].view(torch.int16), ref_t.view(torch.int16)), f"mismatch on {k}"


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
