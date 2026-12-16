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
"""CPU unit tests for Megatron-Bridge ``is_grouped_export=True`` delta export."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import types

import pytest
import torch

from verl.workers.engine.spec import ShardSpec


def _load_delta_export():
    try:
        from verl.workers.engine.megatron.utils import delta_export

        return delta_export
    except ImportError:
        path = pathlib.Path(__file__).resolve().parents[4] / "verl/workers/engine/megatron/utils/delta_export.py"
        spec = importlib.util.spec_from_file_location("_delta_export_under_test", path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod


_de = _load_delta_export()
McoreParamExport = _de.McoreParamExport
_extract_expert_id = _de._extract_expert_id
_get_hf_expected_shape = _de._get_hf_expected_shape
_get_num_moe_experts = _de._get_num_moe_experts
_GroupedExportMeta = _de._GroupedExportMeta
_slot_idx_dtype = _de._slot_idx_dtype
mcore_hf_delta_entry = _de.mcore_hf_delta_entry


class _StubRowSplitProbe:
    """Mimics an ETP-sharded ``FusedGatedExpertMapping`` / ``FusedExpertMapping`` probe.

    Each ETP rank owns a disjoint slice of rows of one expert's 2D matrix and
    returns a full 2D per-expert tensor with NaNs outside this ETP rank's rows.
    """

    def __init__(self, hf_name: str, etp_rank: int, etp_size: int):
        self.hf_name = hf_name
        self.etp_rank = etp_rank
        self.etp_size = etp_size

    def megatron_to_hf(self, buf: torch.Tensor, _module):
        fill = -1 if not buf.is_floating_point() else float("nan")
        sentinel = torch.full_like(buf, fill)
        chunks = [sentinel] * self.etp_size
        chunks[self.etp_rank] = buf
        return {self.hf_name: torch.cat(chunks, dim=0)}


class _StubIdentityProbe:
    def __init__(self, hf_name: str):
        self.hf_name = hf_name

    def megatron_to_hf(self, buf: torch.Tensor, _module):
        return {self.hf_name: buf}


class _StubMultiKeyProbe:
    """Mimics ``StackedExpertGatedMLPMapping`` returning two stacked HF tensors."""

    def __init__(self, gate_name: str, up_name: str):
        self.gate_name = gate_name
        self.up_name = up_name

    def megatron_to_hf(self, buf: torch.Tensor, _module):
        gate, up = torch.chunk(buf, 2, dim=0)
        return {self.gate_name: gate, self.up_name: up}


def _make_record(
    megatron_name: str,
    param: torch.Tensor | None,
    probe,
    grouped_export: _GroupedExportMeta | None = None,
    slots: list | None = None,
) -> McoreParamExport:
    shape = tuple(param.shape) if param is not None else (0,)
    return McoreParamExport(
        megatron_name=megatron_name,
        param=param,
        spec=ShardSpec(full_shape=shape),
        probe=probe,
        module=None,
        slots=slots,
        grouped_export=grouped_export,
    )


def test_grouped_export_ep_etp_disjoint_and_bitwise_exact():
    num_experts = 4
    etp_size = 2
    rows_per_etp = 3
    hidden = 5
    hf_name = "model.layers.1.mlp.experts.gate_up_proj"

    torch.manual_seed(0)
    full_ref = torch.randn(num_experts, rows_per_etp * etp_size, hidden, dtype=torch.bfloat16)

    # Full-delta assembly across all (expert_id, etp_rank) shards.
    assembled = torch.full_like(full_ref, float("nan"))
    covered = torch.zeros(full_ref.numel(), dtype=torch.int32)
    flat = assembled.view(-1)

    for expert_id in range(num_experts):
        for etp_rank in range(etp_size):
            shard = full_ref[expert_id, etp_rank * rows_per_etp : (etp_rank + 1) * rows_per_etp].clone()
            rec = _make_record(
                megatron_name=f"decoder.layers.1.mlp.experts.linear_fc1.weight{expert_id}",
                param=shard,
                probe=_StubRowSplitProbe(hf_name, etp_rank, etp_size),
                grouped_export=_GroupedExportMeta(expert_id=expert_id, num_experts=num_experts),
            )
            slot_cache: dict = {}
            lidx = torch.arange(shard.numel(), dtype=torch.int64)
            slots, dtype_str, counts, hf_idx, hf_val = mcore_hf_delta_entry(rec, 0, lidx, shard.reshape(-1), slot_cache)
            assert dtype_str == "bfloat16"
            assert slots == [(hf_name, (num_experts, rows_per_etp * etp_size, hidden))]
            assert counts.tolist() == [shard.numel()]
            assert hf_idx.dtype == torch.int32
            pos = hf_idx.to(torch.int64)
            assert (covered[pos] == 0).all(), "overlapping coordinates across (expert_id, etp_rank)"
            flat[pos] = hf_val
            covered[pos] += 1

            # Sync 2+ fast path (lidx=None): _shard_runs must cache contiguous source runs
            # rather than falling back to the NaN probe.
            rec.slots = slots
            slots2, _dt2, counts2, hf_idx2, hf_val2 = mcore_hf_delta_entry(rec, 0, None, shard.reshape(-1), slot_cache)
            assert rec.shard_runs is not None and rec.shard_runs[1] is not None
            assert slots2 == slots
            assert counts2.tolist() == [shard.numel()]
            assert hf_idx2 is None
            assert torch.equal(hf_val2.view(torch.int16), hf_val.view(torch.int16))

    assert (covered == 1).all()
    assert torch.equal(assembled.view(torch.int16), full_ref.view(torch.int16))

    # Sparse partial delta: only 3 arbitrary elements changed on expert 2, ETP rank 1.
    shard = full_ref[2, rows_per_etp : 2 * rows_per_etp].clone()
    rec = _make_record(
        megatron_name="decoder.layers.1.mlp.experts.linear_fc1.weight2",
        param=shard,
        probe=_StubRowSplitProbe(hf_name, etp_rank=1, etp_size=etp_size),
        grouped_export=_GroupedExportMeta(expert_id=2, num_experts=num_experts),
        slots=[(hf_name, (num_experts, rows_per_etp * etp_size, hidden))],
    )
    sparse_idx = torch.tensor([0, 4, shard.numel() - 1], dtype=torch.int64)
    sparse_val = shard.reshape(-1)[sparse_idx]
    _slots, _dt, counts, hf_idx, hf_val = mcore_hf_delta_entry(rec, 0, sparse_idx, sparse_val, {})
    assert counts.tolist() == [3]
    expected = full_ref.reshape(-1)[hf_idx.to(torch.int64)]
    assert torch.equal(hf_val.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize(
    ("expected_shapes", "should_transpose"),
    [
        (None, True),  # unconditional when HF state shape unavailable
        ({"experts.down_proj": (4, 3, 5)}, True),  # adaptive: HF checkpoint is transposed
        ({"experts.down_proj": (4, 5, 3)}, False),  # adaptive: HF checkpoint already matches stacked
    ],
)
def test_grouped_export_transpose_on_export(expected_shapes, should_transpose):
    num_experts = 4
    hf_name = "experts.down_proj"
    torch.manual_seed(1)
    # Non-square per-expert slices [5, 3] so transpose [3, 5] is unambiguous.
    per_expert = [torch.randn(5, 3, dtype=torch.bfloat16) for _ in range(num_experts)]
    stacked = torch.stack(per_expert, dim=0)
    ref = stacked.transpose(-1, -2).contiguous() if should_transpose else stacked

    assembled = torch.full_like(ref, float("nan"))
    flat = assembled.view(-1)
    for eid, w in enumerate(per_expert):
        rec = _make_record(
            megatron_name=f"decoder.layers.0.mlp.experts.linear_fc2.weight{eid}",
            param=w,
            probe=_StubIdentityProbe(hf_name),
            grouped_export=_GroupedExportMeta(
                expert_id=eid,
                num_experts=num_experts,
                transpose_on_export=True,
                expected_shapes=expected_shapes,
            ),
        )
        lidx = torch.arange(w.numel(), dtype=torch.int64)
        slots, _dt, counts, hf_idx, hf_val = mcore_hf_delta_entry(rec, 0, lidx, w.reshape(-1), {})
        assert slots == [(hf_name, tuple(ref.shape))]
        assert counts.tolist() == [w.numel()]
        flat[hf_idx.to(torch.int64)] = hf_val

        # Verify _shard_runs fast path matches transposed & non-transposed values bit-exact.
        rec.slots = slots
        _s2, _d2, c2, idx2, val2 = mcore_hf_delta_entry(rec, 0, None, w.reshape(-1), {})
        assert idx2 is None
        assert c2.tolist() == [w.numel()]
        assert torch.equal(val2.view(torch.int16), hf_val.view(torch.int16))

    assert torch.equal(assembled.view(torch.int16), ref.view(torch.int16))


def test_grouped_export_1d_bias_and_multi_key():
    num_experts = 3
    hidden = 4
    # 1D per-expert bias with transpose_on_export=True must stay 2D (E, H).
    biases = [torch.arange(hidden, dtype=torch.bfloat16) + eid * 10 for eid in range(num_experts)]
    ref_bias = torch.stack(biases, dim=0)
    assembled = torch.full_like(ref_bias, float("nan"))
    for eid, b in enumerate(biases):
        rec = _make_record(
            megatron_name=f"decoder.layers.0.mlp.experts.linear_fc2.bias{eid}",
            param=b,
            probe=_StubIdentityProbe("model.layers.0.mlp.experts.down_proj_bias"),
            grouped_export=_GroupedExportMeta(expert_id=eid, num_experts=num_experts, transpose_on_export=True),
        )
        lidx = torch.arange(b.numel(), dtype=torch.int64)
        slots, _dt, _counts, hf_idx, hf_val = mcore_hf_delta_entry(rec, 0, lidx, b, {})
        assert slots == [("model.layers.0.mlp.experts.down_proj_bias", (num_experts, hidden))]
        assembled.view(-1)[hf_idx.to(torch.int64)] = hf_val
    assert torch.equal(assembled.view(torch.int16), ref_bias.view(torch.int16))

    # Multi-key grouped mapping (e.g. Step3.5 StackedExpertGatedMLPMapping).
    torch.manual_seed(2)
    fc1_list = [torch.randn(6, 4, dtype=torch.bfloat16) for _ in range(num_experts)]
    ref_gate = torch.stack([w[:3] for w in fc1_list], dim=0)
    ref_up = torch.stack([w[3:] for w in fc1_list], dim=0)
    got = {"gate": torch.full_like(ref_gate, float("nan")), "up": torch.full_like(ref_up, float("nan"))}
    for eid, w in enumerate(fc1_list):
        rec = _make_record(
            megatron_name=f"decoder.layers.0.mlp.experts.linear_fc1.weight{eid}",
            param=w,
            probe=_StubMultiKeyProbe("gate", "up"),
            grouped_export=_GroupedExportMeta(expert_id=eid, num_experts=num_experts),
        )
        lidx = torch.arange(w.numel(), dtype=torch.int64)
        slots, _dt, counts, hf_idx, hf_val = mcore_hf_delta_entry(rec, 0, lidx, w.reshape(-1), {})
        assert slots == [("gate", (num_experts, 3, 4)), ("up", (num_experts, 3, 4))]
        off = 0
        for (sname, _sshape), c in zip(slots, counts.tolist(), strict=True):
            got[sname].view(-1)[hf_idx[off : off + c].to(torch.int64)] = hf_val[off : off + c]
            off += c
    assert torch.equal(got["gate"].view(torch.int16), ref_gate.view(torch.int16))
    assert torch.equal(got["up"].view(torch.int16), ref_up.view(torch.int16))


def test_pp_placeholder_and_int64_index_dtype_alignment():
    small_slots = [("experts.gate_up_proj", (8, 128, 64))]
    large_slots = [("experts.gate_up_proj", (256, 4096, 4096))]  # 4B elems >= 2^31

    assert _slot_idx_dtype(small_slots) == torch.int32
    assert _slot_idx_dtype(large_slots) == torch.int64

    empty_idx = torch.empty(0, dtype=torch.int64)
    empty_val = torch.empty(0, dtype=torch.bfloat16)

    for slots, expected_dtype in [(small_slots, torch.int32), (large_slots, torch.int64)]:
        placeholder = _make_record("decoder.layers.1.mlp.experts.linear_fc1.weight0", None, None, slots=slots)
        owner = _make_record(
            "decoder.layers.1.mlp.experts.linear_fc1.weight0",
            torch.zeros(4, 4, dtype=torch.bfloat16),
            _StubIdentityProbe("experts.gate_up_proj"),
            grouped_export=_GroupedExportMeta(expert_id=0, num_experts=8),
            slots=slots,
        )
        for rec in (placeholder, owner):
            got_slots, _dt, counts, hf_idx, hf_val = mcore_hf_delta_entry(rec, 0, empty_idx, empty_val, {})
            assert got_slots == slots
            assert counts.tolist() == [0]
            assert hf_idx.dtype == expected_dtype
            assert hf_val.numel() == 0


def test_non_grouped_regression_and_shape_mismatch_guard():
    w = torch.randn(4, 3, dtype=torch.bfloat16)
    rec = _make_record("decoder.layers.0.mlp.linear_fc1.weight", w, _StubIdentityProbe("layers.0.mlp.fc1"))
    lidx = torch.arange(w.numel(), dtype=torch.int64)
    slots, _dt, counts, hf_idx, hf_val = mcore_hf_delta_entry(rec, 0, lidx, w.reshape(-1), {})
    assert slots == [("layers.0.mlp.fc1", (4, 3))]
    assert counts.tolist() == [12]
    assert hf_idx.tolist() == list(range(12))
    assert torch.equal(hf_val.view(torch.int16), w.reshape(-1).view(torch.int16))

    # Mismatched pre-seeded slot shape on a grouped-export record must fail loud.
    bad_rec = _make_record(
        "decoder.layers.0.mlp.experts.linear_fc1.weight0",
        w,
        _StubIdentityProbe("experts.gate_up_proj"),
        grouped_export=_GroupedExportMeta(expert_id=0, num_experts=4),
        slots=[("experts.gate_up_proj", (4, 3))],  # wrong 2D slot instead of (4, 4, 3)
    )
    with pytest.raises(AssertionError, match="does not match slot shape"):
        mcore_hf_delta_entry(bad_rec, 0, lidx, w.reshape(-1), {})


def test_grouped_export_checkpoint_shape_guard():
    """The checkpoint header is the only witness that num_experts and the slice rank are right."""
    hf_name = "experts.gate_up_proj"
    w = torch.randn(4, 3, dtype=torch.bfloat16)
    lidx = torch.arange(w.numel(), dtype=torch.int64)

    def _run(num_experts, param, checkpoint_shape):
        rec = _make_record(
            "decoder.layers.0.mlp.experts.linear_fc1.weight0",
            param,
            _StubIdentityProbe(hf_name),
            grouped_export=_GroupedExportMeta(
                expert_id=0,
                num_experts=num_experts,
                expected_shapes={hf_name: checkpoint_shape},
            ),
        )
        return mcore_hf_delta_entry(rec, 0, torch.arange(param.numel(), dtype=torch.int64), param.reshape(-1), {})

    # Agreeing checkpoint shape: 4 experts x [4, 3] slice.
    slots, _dt, counts, _idx, _val = _run(4, w, (4, 4, 3))
    assert slots == [(hf_name, (4, 4, 3))]
    assert counts.tolist() == [w.numel()]

    # num_experts resolved from the wrong config: slot claims 8 layers, checkpoint has 4.
    with pytest.raises(AssertionError, match="does not match the checkpoint tensor shape"):
        _run(8, w, (4, 4, 3))

    # Slice already carries a leading expert dim, so stacking would add a 4th dim.
    with pytest.raises(AssertionError, match="does not match the checkpoint tensor shape"):
        _run(4, torch.randn(4, 4, 3, dtype=torch.bfloat16), (4, 4, 3))

    # An unrelated key in expected_shapes must not be mistaken for this slot's truth.
    rec = _make_record(
        "decoder.layers.0.mlp.experts.linear_fc1.weight0",
        w,
        _StubIdentityProbe(hf_name),
        grouped_export=_GroupedExportMeta(expert_id=0, num_experts=4, expected_shapes={"experts.down_proj": (4, 9, 9)}),
    )
    slots, _dt, _counts, _idx, _val = mcore_hf_delta_entry(rec, 0, lidx, w.reshape(-1), {})
    assert slots == [(hf_name, (4, 4, 3))]


def test_helpers_extract_expert_id_num_experts_and_expected_shape(tmp_path):
    assert _extract_expert_id("decoder.layers.1.mlp.experts.linear_fc1.weight7") == 7
    assert _extract_expert_id("decoder.layers.1.mlp.experts.linear_fc2.bias12") == 12
    assert _extract_expert_id("decoder.layers.1.mlp.experts.local_experts.3.linear_fc1.weight") == 3
    assert _extract_expert_id("model.layers.1.mlp.experts.5.gate_proj.weight") == 5
    with pytest.raises(ValueError, match="No expert number"):
        _extract_expert_id("decoder.layers.0.self_attention.linear_qkv.weight")

    mod_with_cfg = types.SimpleNamespace(config=types.SimpleNamespace(num_moe_experts=16))
    wrapped = [types.SimpleNamespace(module=mod_with_cfg)]
    assert _get_num_moe_experts(None, mod_with_cfg) == 16
    assert _get_num_moe_experts(wrapped, types.SimpleNamespace()) == 16
    with pytest.raises(ValueError, match="num_moe_experts"):
        _get_num_moe_experts([types.SimpleNamespace()], types.SimpleNamespace())

    # Dict-backed hf_pretrained.state
    dict_bridge = types.SimpleNamespace(
        hf_pretrained=types.SimpleNamespace(state={"k1": torch.empty(8, 12, 6, dtype=torch.bfloat16)})
    )
    cache: dict = {}
    assert _get_hf_expected_shape(dict_bridge, "k1", cache) == (8, 12, 6)
    assert _get_hf_expected_shape(dict_bridge, "missing", cache) is None

    # Safetensors header-only lookup via source
    safetensors_torch = pytest.importorskip("safetensors.torch")
    st_path = tmp_path / "model.safetensors"
    safetensors_torch.save_file({"k_st": torch.zeros(4, 6, 8, dtype=torch.bfloat16)}, str(st_path))

    class _NoLoadState:
        def __init__(self, source):
            self.source = source

        def __contains__(self, _k):
            raise AssertionError("header-only safetensors lookup should not fall back to loading tensors")

    st_source = types.SimpleNamespace(path=tmp_path, key_to_filename_map={"k_st": "model.safetensors"})
    st_bridge = types.SimpleNamespace(hf_pretrained=types.SimpleNamespace(state=_NoLoadState(st_source)))
    st_cache: dict = {}
    assert _get_hf_expected_shape(st_bridge, "k_st", st_cache) == (4, 6, 8)

    # Without a key -> filename index, the shards are walked once and every header cached.
    shard_dir = tmp_path / "sharded"
    shard_dir.mkdir()
    safetensors_torch.save_file({"a": torch.zeros(2, 3, dtype=torch.bfloat16)}, str(shard_dir / "p1.safetensors"))
    safetensors_torch.save_file({"b": torch.zeros(5, 7, dtype=torch.bfloat16)}, str(shard_dir / "p2.safetensors"))
    scan_source = types.SimpleNamespace(path=shard_dir, key_to_filename_map=None)
    scan_bridge = types.SimpleNamespace(hf_pretrained=types.SimpleNamespace(state=_NoLoadState(scan_source)))
    scan_cache: dict = {}
    assert _get_hf_expected_shape(scan_bridge, "b", scan_cache) == (5, 7)
    assert scan_cache["a"] == (2, 3), "the single scan should cache sibling keys too"


class _StubColSplitRowParallelProbe:
    """Mimics an ETP-sharded ``RowParallelMapping`` probe (dim-1 column split)."""

    def __init__(self, hf_name: str, etp_rank: int, etp_size: int):
        self.hf_name = hf_name
        self.tp_rank = etp_rank
        self.tp_size = etp_size
        self.pp_group = _de._ProbeGroup(1, 0)
        self._etp_group = _de._ProbeGroup(etp_size, etp_rank)

    def gather_from_tp_ranks(self, tensor: torch.Tensor):
        override = getattr(self, "_override_tp_chunks", None)
        if override is not None:
            return list(override)
        nan = torch.full_like(tensor, float("nan"))
        out = [nan] * self.tp_size
        out[self.tp_rank] = tensor
        return out

    def megatron_to_hf(self, buf: torch.Tensor, _module):
        return {self.hf_name: torch.cat(self.gather_from_tp_ranks(buf), dim=1)}


@pytest.mark.parametrize("grouped", [False, True])
def test_mcore_hf_shard_export_etp_coalesce_single_contiguous_run(monkeypatch, grouped):
    """Under ETP>1, RowParallel expert shards coalesce into 1 contiguous run on owner_etp_rank."""
    etp_size = 2
    num_experts = 4
    rows, cols_per_etp = 6, 4
    hf_name = "model.layers.0.mlp.experts.down_proj" if grouped else "model.layers.0.mlp.experts.2.down_proj.weight"
    torch.manual_seed(7)
    full_w = torch.randn(rows, cols_per_etp * etp_size, dtype=torch.bfloat16)
    shards = [full_w[:, r * cols_per_etp : (r + 1) * cols_per_etp].contiguous() for r in range(etp_size)]

    def _fake_all_gather_into_tensor(output_tensor, input_tensor, group=None):
        assert group == "fake_etp_group"
        for r, s in enumerate(shards):
            output_tensor[r].copy_(s)

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", _fake_all_gather_into_tensor)

    slots = [(hf_name, (num_experts, rows, cols_per_etp * etp_size) if grouped else (rows, cols_per_etp * etp_size))]
    ge = _GroupedExportMeta(expert_id=2, num_experts=num_experts) if grouped else None

    for with_indices in (True, False):
        owner_outputs = []
        for etp_rank in range(etp_size):
            rec = McoreParamExport(
                megatron_name="decoder.layers.0.mlp.experts.linear_fc2.weight2",
                param=shards[etp_rank],
                spec=ShardSpec(full_shape=shards[etp_rank].shape, place=0, gather_group=None, contributes=True),
                probe=_StubColSplitRowParallelProbe(hf_name, etp_rank, etp_size),
                module=None,
                slots=slots,
                grouped_export=ge,
                etp_coalesce=("fake_etp_group", etp_rank, etp_size, 1),  # owner is rank 1
            )
            gen = [(rec.megatron_name, shards[etp_rank].reshape(-1), rec.spec)]
            out = list(_de.mcore_hf_shard_export(gen, {rec.megatron_name: rec}, {}, with_indices=with_indices))
            assert len(out) == 1
            _name, got_slots, dtype_str, counts, hf_idx, hf_val, _pg = out[0]
            assert got_slots == slots
            assert dtype_str == "bfloat16"
            if etp_rank != 1:
                assert counts.tolist() == [0]
                assert hf_val.numel() == 0
                assert (hf_idx is None) if not with_indices else (hf_idx.numel() == 0)
            else:
                assert counts.tolist() == [full_w.numel()]
                assert torch.equal(hf_val.view(torch.int16), full_w.reshape(-1).view(torch.int16))
                if with_indices:
                    base = 2 * full_w.numel() if grouped else 0
                    # Single contiguous run instead of `rows` scattered strips!
                    assert hf_idx.tolist() == list(range(base, base + full_w.numel()))
                else:
                    assert hf_idx is None
                owner_outputs.append(hf_val)
        assert len(owner_outputs) == 1


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("projection", ["gate_up_proj", "down_proj"])
def test_shard_export_preserves_linear_axes_and_delta_keeps_hf_axes(monkeypatch, projection, transposed):
    """The checkpoint orientation must not leak into the unfused Linear projections."""
    from verl.checkpoint_engine.sharded_nixl_layout import expand_fused_moe_entry

    key = f"model.layers.0.mlp.experts.{projection}"
    shape = (8, 6) if projection == "gate_up_proj" else (6, 4)
    w = torch.arange(torch.Size(shape).numel(), dtype=torch.bfloat16).reshape(shape)
    hf = w.T if transposed else w
    ge = _GroupedExportMeta(1, 2, transpose_on_export=True, expected_shapes={key: (2, *hf.shape)})
    rec = _make_record("fc.weight1", w, _StubIdentityProbe(key), grouped_export=ge)
    placeholder = _make_record("other.stage", None, None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(
        torch.distributed, "all_gather_object", lambda out, rows: out.__setitem__(slice(None), [rows, rows[::-1]])
    )
    cache = {}
    _de._exchange_slot_tables([rec, placeholder], cache)
    assert rec.slots == placeholder.slots == [(key, (2, *hf.shape))]
    assert (placeholder.shard_view or placeholder).slots == [(key, (2, *shape))]
    for indexed in (True, False, False):
        gen = [(rec.megatron_name, w.flatten(), ShardSpec(full_shape=shape, place=0))]
        (entry,) = _de.mcore_hf_shard_export(gen, {rec.megatron_name: rec}, cache, with_indices=indexed)
        _, slots, _, _, idx, values, _ = entry
        assert slots == [(key, (2, *shape))]
        if indexed:
            assert idx.tolist() == list(range(w.numel(), 2 * w.numel()))
        else:
            assert idx is None
        parts = expand_fused_moe_entry(key, slots[0][1], w.dtype)
        expected = w.chunk(2) if projection == "gate_up_proj" else (w,)
        for part, ref in zip(parts[len(expected) :], expected, strict=True):
            offset = part.src_elem_offset - w.numel()
            assert torch.equal(values[offset : offset + part.numel].view(part.shape), ref)
        w.add_(1)
    # Delta export must still use the original stacked checkpoint coordinates.
    _, _, _, idx, values = mcore_hf_delta_entry(rec, 0, torch.tensor([1]), w.flatten()[1:2], cache)
    assert idx.item() == w.numel() + (shape[0] if transposed else 1)
    assert values.item() == w.flatten()[1]
