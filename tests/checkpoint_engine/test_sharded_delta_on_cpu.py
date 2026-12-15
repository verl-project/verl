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


def _apply_delta_entries(weights: dict[str, torch.Tensor], entries) -> None:
    for slots, _dtype_str, counts, hf_idx, hf_val, _pg in entries:
        offset = 0
        for (slot_name, slot_shape), count in zip(slots, counts.tolist(), strict=True):
            assert slot_name in weights, f"delta emitted unknown key {slot_name!r}"
            assert tuple(weights[slot_name].shape) == tuple(slot_shape)
            if count:
                idx = hf_idx[offset : offset + count].to(torch.int64)
                val = hf_val[offset : offset + count]
                weights[slot_name].reshape(-1)[idx] = val.to(weights[slot_name].device)
            offset += count
        assert offset == int(hf_idx.numel())


def test_fsdp_delta_export_unfuses_packed_moe_params_matching_full_export(monkeypatch):
    """FSDP steady delta export must emit the same per-expert HF names and values
    as the full seed export (``unfuse_moe_params``) for Transformers 5 packed MoE params."""
    from types import SimpleNamespace

    from verl.workers.engine.fsdp import transformer_impl
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
    from verl.workers.engine.fsdp.utils.fsdp_utils import unfuse_moe_params

    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: "cpu")

    torch.manual_seed(0)
    num_experts, inter, hidden = 4, 6, 8

    class DummyMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(torch.randn(num_experts, 2 * inter, hidden, dtype=torch.bfloat16))
            self.down_proj = torch.nn.Parameter(torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16))
            self.norm_w = torch.nn.Parameter(torch.randn(hidden, dtype=torch.bfloat16))

        def state_dict(self):
            return {
                "model.layers.0.mlp.experts.gate_up_proj": self.gate_up_proj,
                "model.layers.0.mlp.experts.down_proj": self.down_proj,
                "model.norm.weight": self.norm_w,
            }

    eng = object.__new__(FSDPEngine)
    eng._is_lora = False
    eng._is_offload_param = False
    eng._uses_fsdp2_cpu_offload_policy = False
    eng.module = DummyMoE()
    eng.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_moe"))

    # Seed (full export) teaches the rollout the unfused per-expert names.
    rollout = {k: v.clone() for k, v in unfuse_moe_params(eng.module.state_dict().items(), "qwen3_moe")}
    eng.prime_delta_snapshots()

    with torch.no_grad():
        eng.module.gate_up_proj[0, 0, 1] += 1.0
        eng.module.gate_up_proj[1, inter + 3, 7] -= 2.0
        eng.module.gate_up_proj[3, inter - 1, 4] += 0.5
        eng.module.down_proj[2, 5, 2] -= 1.5
        eng.module.norm_w[3] += 0.25

    delta_gen, _ = eng.get_per_tensor_param_delta_shard()
    entries = list(delta_gen)
    emitted_names = [slot_name for slots, *_ in entries for slot_name, _ in slots]
    assert set(emitted_names) == set(rollout.keys())

    _apply_delta_entries(rollout, entries)
    expected = dict(unfuse_moe_params(eng.module.state_dict().items(), "qwen3_moe"))
    for key, ref in expected.items():
        assert torch.equal(rollout[key], ref), f"mismatch on {key}"

    # Unchanged step produces zero counts across every slot.
    delta_gen2, _ = eng.get_per_tensor_param_delta_shard()
    for _slots, _dt, counts, hf_idx, hf_val, _pg in delta_gen2:
        assert counts.sum().item() == 0 and hf_idx.numel() == 0 and hf_val.numel() == 0


def test_fsdp_delta_export_keeps_gpt_oss_packed_experts(monkeypatch):
    """``gpt_oss`` keeps 3-D packed expert tensors in both full and delta exports."""
    from types import SimpleNamespace

    from verl.workers.engine.fsdp import transformer_impl
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
    from verl.workers.engine.fsdp.utils.fsdp_utils import unfuse_moe_params

    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: "cpu")

    torch.manual_seed(1)
    num_experts, inter, hidden = 2, 4, 6

    class DummyGptOss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(torch.randn(num_experts, 2 * inter, hidden, dtype=torch.bfloat16))
            self.down_proj = torch.nn.Parameter(torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16))

        def state_dict(self):
            return {
                "model.layers.0.mlp.experts.gate_up_proj": self.gate_up_proj,
                "model.layers.0.mlp.experts.down_proj": self.down_proj,
            }

    eng = object.__new__(FSDPEngine)
    eng._is_lora = False
    eng._is_offload_param = False
    eng._uses_fsdp2_cpu_offload_policy = False
    eng.module = DummyGptOss()
    eng.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="gpt_oss"))

    rollout = {k: v.clone() for k, v in unfuse_moe_params(eng.module.state_dict().items(), "gpt_oss")}
    eng.prime_delta_snapshots()

    with torch.no_grad():
        eng.module.gate_up_proj[1, 2, 3] += 1.0
        eng.module.down_proj[0, 4, 1] -= 1.0

    delta_gen, _ = eng.get_per_tensor_param_delta_shard()
    entries = list(delta_gen)
    emitted_names = [slot_name for slots, *_ in entries for slot_name, _ in slots]
    assert emitted_names == [
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.experts.down_proj",
    ]
    _apply_delta_entries(rollout, entries)
    expected = dict(unfuse_moe_params(eng.module.state_dict().items(), "gpt_oss"))
    for key, ref in expected.items():
        assert torch.equal(rollout[key], ref)


@pytest.mark.parametrize(
    "name,full_shape,blocks",
    [
        # FSDP2 Shard(0): 2 ranks split experts
        (
            "model.layers.0.mlp.experts.gate_up_proj",
            (4, 10, 6),
            [((2, 10, 6), (0, 0, 0)), ((2, 10, 6), (2, 0, 0))],
        ),
        # Uneven Shard(1): rank 1 straddles gate_proj (row 4) and up_proj (rows 5..7)
        (
            "model.layers.0.mlp.experts.gate_up_proj",
            (4, 10, 6),
            [((4, 4, 6), (0, 0, 0)), ((4, 4, 6), (0, 4, 0)), ((4, 2, 6), (0, 8, 0))],
        ),
        # Shard(2): splits hidden dim across every expert gate/up slice
        (
            "model.layers.0.mlp.experts.gate_up_proj",
            (4, 10, 6),
            [((4, 10, 3), (0, 0, 0)), ((4, 10, 3), (0, 0, 3))],
        ),
        # 2-D EP x FSDP (Shard(0), Shard(1)) on gate_up_proj
        (
            "model.layers.0.mlp.experts.gate_up_proj",
            (4, 10, 6),
            [
                ((2, 5, 6), (0, 0, 0)),
                ((2, 5, 6), (0, 5, 0)),
                ((2, 5, 6), (2, 0, 0)),
                ((2, 5, 6), (2, 5, 0)),
            ],
        ),
        # Multi-dim sharding on down_proj
        (
            "model.layers.0.mlp.experts.down_proj",
            (4, 6, 5),
            [
                ((2, 3, 5), (0, 0, 0)),
                ((2, 3, 5), (0, 3, 0)),
                ((2, 3, 5), (2, 0, 0)),
                ((2, 3, 5), (2, 3, 0)),
            ],
        ),
    ],
)
def test_fsdp_packed_moe_delta_sharded_blocks_and_replica(name, full_shape, blocks):
    """Sharded packed MoE deltas across arbitrary DTensor block cuts and non-contributing
    replicas reconstruct ``unfuse_moe_params(updated_full)`` bit-for-bit."""
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
    from verl.workers.engine.fsdp.utils.fsdp_utils import fused_moe_hf_slots, unfuse_moe_params
    from verl.workers.engine.spec import BlockPlacement, ShardSpec
    from verl.workers.engine.utils import hf_delta_export, prime_delta_snapshots

    torch.manual_seed(42)
    base_full = torch.randn(full_shape, dtype=torch.bfloat16)
    new_full = base_full.clone()
    # Mutate ~30% of elements across all experts and dims
    mask = torch.rand(full_shape) < 0.3
    new_full[mask] = torch.randn(int(mask.sum()), dtype=torch.bfloat16)

    slots = fused_moe_hf_slots(name, full_shape, "qwen3_moe")
    assert slots is not None

    eng = object.__new__(FSDPEngine)
    rollout = {k: v.clone() for k, v in unfuse_moe_params([(name, base_full)], "qwen3_moe")}

    for local_shape, offset in blocks:
        slices = tuple(slice(o, o + size) for o, size in zip(offset, local_shape, strict=True))
        spec = ShardSpec(
            full_shape=full_shape,
            place=BlockPlacement(local_shape, offset, full_shape),
            hf_slots=slots,
        )
        snaps: dict = {}
        prime_delta_snapshots(iter([(name, base_full[slices].contiguous().reshape(-1), spec)]), snaps, pin=False)
        entries = list(
            hf_delta_export(
                iter([(name, new_full[slices].contiguous().reshape(-1), spec)]),
                snaps,
                eng._hf_delta_entry,
            )
        )
        _apply_delta_entries(rollout, entries)

    expected = dict(unfuse_moe_params([(name, new_full)], "qwen3_moe"))
    assert set(rollout.keys()) == set(expected.keys())
    for key, ref in expected.items():
        assert torch.equal(rollout[key], ref), f"mismatch on {key}"

    # Replica rank (contributes=False) stays lockstep with zero counts and refreshes its snapshot.
    local_shape, offset = blocks[0]
    slices = tuple(slice(o, o + size) for o, size in zip(offset, local_shape, strict=True))
    rep_spec = ShardSpec(
        full_shape=full_shape,
        place=BlockPlacement(local_shape, offset, full_shape),
        hf_slots=slots,
        contributes=False,
    )
    rep_snaps: dict = {}
    prime_delta_snapshots(iter([(name, base_full[slices].contiguous().reshape(-1), rep_spec)]), rep_snaps, pin=False)
    ((got_slots, _dt, got_counts, got_idx, got_val, _pg),) = list(
        hf_delta_export(
            iter([(name, new_full[slices].contiguous().reshape(-1), rep_spec)]),
            rep_snaps,
            eng._hf_delta_entry,
        )
    )
    assert got_slots == slots
    assert got_counts.tolist() == [0] * len(slots) and got_idx.numel() == 0 and got_val.numel() == 0
    assert torch.equal(rep_snaps[name], new_full[slices].contiguous().reshape(-1))
