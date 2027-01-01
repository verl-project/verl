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
"""CPU tests for Megatron-Bridge grouped MoE export."""

from types import SimpleNamespace

import pytest
import torch

from verl.workers.engine.hf_moe import expand_fused_moe_entry
from verl.workers.engine.megatron.utils import delta_export as de
from verl.workers.engine.spec import ShardSpec

BF16 = torch.bfloat16
PREFIX = "model.layers.0.mlp.experts."


def _record(w, grouped=None, *, key="weight", probe=None, **kwargs):
    spec = ShardSpec(full_shape=tuple(w.shape) if w is not None else (0,), place=0, contributes=w is not None)
    if probe is None and w is not None:
        probe = SimpleNamespace(megatron_to_hf=lambda buf, module: {key: buf})
    return de.McoreParamExport("fc.weight", w, spec, probe, None, grouped_export=grouped, **kwargs)


def _full_delta(rec):
    """Check that cached replay preserves the indexed probe's value order."""
    flat = rec.param.flatten()
    slots, dtype, counts, idx, values = de.mcore_hf_delta_entry(rec, 0, torch.arange(flat.numel()), flat, {})
    assert dtype == "bfloat16"
    rec.slots = slots
    replay_slots, _, replay_counts, replay_idx, replay = de.mcore_hf_delta_entry(rec, 0, None, flat, {})
    assert replay_idx is None and replay_slots == slots
    assert torch.equal(replay_counts, counts)
    assert torch.equal(replay.view(torch.int16), values.view(torch.int16))
    return counts.tolist(), idx, values


def _shard(rec, indexed):
    gen = [(rec.megatron_name, rec.param.flatten(), rec.spec)]
    (entry,) = de.mcore_hf_shard_export(gen, {rec.megatron_name: rec}, {}, with_indices=indexed)
    _, slots, dtype, counts, idx, values, _ = entry
    assert dtype == "bfloat16"
    return slots, counts.tolist(), idx, values


def test_grouped_export_ep_etp_disjoint_and_bitwise_exact():
    weights = torch.arange(120, dtype=BF16).view(4, 6, 5)
    positions = torch.arange(weights.numel()).view_as(weights)
    for expert, weight in enumerate(weights):
        for rank, shard in enumerate(weight.chunk(2)):

            def convert(buf, module, rank=rank):
                other = torch.full_like(buf, float("nan") if buf.is_floating_point() else -1)
                return {"gate_up": torch.cat([other, buf] if rank else [buf, other])}

            rec = _record(shard, de._GroupedExportMeta(expert, 4), probe=SimpleNamespace(megatron_to_hf=convert))
            counts, idx, values = _full_delta(rec)
            expected = positions[expert].chunk(2)[rank].flatten()
            assert rec.slots == [("gate_up", tuple(weights.shape))]
            assert counts == [shard.numel()] and idx.dtype == torch.int32
            assert torch.equal(idx, expected) and torch.equal(values, shard.flatten())

            local = torch.tensor([0, 4, shard.numel() - 1])
            _, _, counts, idx, values = de.mcore_hf_delta_entry(rec, 0, local, shard.flatten()[local], {})
            assert counts.tolist() == [3] and torch.equal(idx, expected[local])
            assert torch.equal(values, shard.flatten()[local])


@pytest.mark.parametrize("transposed", [False, True, None], ids=["native", "transposed", "no-header"])
@pytest.mark.parametrize("projection", ["gate_up_proj", "down_proj"])
def test_shard_export_preserves_linear_axes_and_delta_keeps_hf_axes(monkeypatch, projection, transposed):
    """Missing HF shape means Bridge transposes unconditionally; sharded Linear axes stay canonical."""
    key = PREFIX + projection
    shape = (8, 6) if projection == "gate_up_proj" else (6, 4)
    w = torch.arange(torch.Size(shape).numel(), dtype=BF16).view(shape)
    hf = w if transposed is False else w.T
    header = None if transposed is None else {key: (2, *hf.shape)}
    rec = _record(w, de._GroupedExportMeta(1, 2, transpose_on_export=True, expected_shapes=header), key=key)
    placeholder = _record(None)

    def gather(out, rows):
        out[:] = [rows, rows[::-1]]  # each PP stage owns one of the two rows

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    de._exchange_slot_tables([rec, placeholder], {})
    assert rec.slots == placeholder.slots == [(key, (2, *hf.shape))]
    assert (placeholder.shard_view or placeholder).slots == [(key, (2, *shape))]
    expected_idx = torch.arange(w.numel(), 2 * w.numel())
    counts, idx, values = _full_delta(rec)
    assert counts == [w.numel()] and torch.equal(idx, expected_idx)
    assert torch.equal(values, hf.flatten())

    for indexed in (True, False, False):
        slots, counts, idx, values = _shard(rec, indexed)
        assert slots == [(key, (2, *shape))] and counts == [w.numel()]
        assert torch.equal(idx, expected_idx) if indexed else idx is None
        parts = expand_fused_moe_entry(key, slots[0][1], w.dtype)
        expected = w.chunk(2) if projection == "gate_up_proj" else (w,)
        for part, ref in zip(parts[len(expected) :], expected, strict=True):
            offset = part.src_elem_offset - w.numel()
            assert torch.equal(values[offset : offset + part.numel].view(part.shape), ref)
        w.add_(1)
    _, _, _, idx, values = de.mcore_hf_delta_entry(rec, 0, torch.tensor([1]), w.flatten()[1:2], {})
    assert idx.item() == w.numel() + (1 if transposed is False else shape[0])
    assert values.item() == w.flatten()[1]


def test_grouped_export_1d_bias_and_multi_key():
    bias = torch.arange(4, dtype=BF16)
    rec = _record(bias, de._GroupedExportMeta(2, 3, transpose_on_export=True))
    counts, idx, values = _full_delta(rec)
    assert rec.slots == [("weight", (3, 4))] and counts == [4]
    assert idx.tolist() == [8, 9, 10, 11] and torch.equal(values, bias)

    def split(buf, module):
        gate, up = buf.chunk(2)
        return {"gate": gate, "up": up}

    w = torch.arange(24, dtype=BF16).view(6, 4)
    rec = _record(w, de._GroupedExportMeta(2, 3), probe=SimpleNamespace(megatron_to_hf=split))
    counts, idx, values = _full_delta(rec)
    assert rec.slots == [("gate", (3, 3, 4)), ("up", (3, 3, 4))]
    assert counts == [12, 12] and idx.tolist() == list(range(24, 36)) * 2
    assert torch.equal(values, w.flatten())


def test_pp_placeholder_and_int64_index_dtype_alignment():
    for shape, dtype in [((8, 128, 64), torch.int32), ((256, 4096, 4096), torch.int64)]:
        slots = [("weight", shape)]
        for w in (None, torch.empty(4, 4, dtype=BF16)):
            rec = _record(w, slots=slots)
            got, _, counts, idx, values = de.mcore_hf_delta_entry(
                rec, 0, torch.arange(0), torch.empty(0, dtype=BF16), {}
            )
            assert got == slots and counts.tolist() == [0]
            assert idx.dtype == dtype and idx.numel() == values.numel() == 0


def test_non_grouped_regression_and_shape_mismatch_guard():
    w = torch.arange(12, dtype=BF16).view(4, 3)
    rec = _record(w)
    counts, idx, values = _full_delta(rec)
    assert rec.slots == [("weight", (4, 3))] and counts == [12]
    assert idx.tolist() == list(range(12)) and torch.equal(values, w.flatten())
    with pytest.raises(AssertionError, match="does not match slot shape"):
        _full_delta(_record(w, de._GroupedExportMeta(0, 4), slots=rec.slots))


def test_grouped_export_checkpoint_shape_guard():
    w = torch.ones(4, 3, dtype=BF16)
    header = {"weight": (4, 4, 3)}
    for shapes in (header, {"other": (4, 9, 9)}):
        rec = _record(w, de._GroupedExportMeta(0, 4, expected_shapes=shapes))
        _full_delta(rec)
        assert rec.slots == list(header.items())
    for experts, param in [(8, w), (4, w.repeat(4, 1, 1))]:
        with pytest.raises(AssertionError, match="does not match the checkpoint tensor shape"):
            _full_delta(_record(param, de._GroupedExportMeta(0, experts, expected_shapes=header)))


def test_expert_id_and_config():
    assert de._extract_expert_id("decoder.layers.1.mlp.experts.linear_fc1.weight7") == 7
    assert de._extract_expert_id("decoder.layers.1.mlp.experts.linear_fc2.bias12") == 12
    assert de._extract_expert_id("decoder.layers.1.mlp.experts.local_experts.3.linear_fc1.weight") == 3
    assert de._extract_expert_id("model.layers.1.mlp.experts.5.gate_proj.weight") == 5
    with pytest.raises(ValueError, match="No expert number"):
        de._extract_expert_id("decoder.layers.0.self_attention.linear_qkv.weight")
    module = SimpleNamespace(config=SimpleNamespace(num_moe_experts=16))
    assert de._get_num_moe_experts(None, module) == 16
    assert de._get_num_moe_experts([SimpleNamespace(module=module)], None) == 16
    with pytest.raises(ValueError, match="num_moe_experts"):
        de._get_num_moe_experts([], None)


def test_expected_shape_from_state_and_safetensors_headers(tmp_path):
    bridge = SimpleNamespace(hf_pretrained=SimpleNamespace(state={"a": torch.empty(2, 3)}))
    assert de._get_hf_expected_shape(bridge, "a", {}) == (2, 3)
    assert de._get_hf_expected_shape(bridge, "missing", {}) is None

    st = pytest.importorskip("safetensors.torch")
    st.save_file({"a": torch.zeros(2, 3)}, str(tmp_path / "a.safetensors"))
    st.save_file({"b": torch.zeros(5, 7)}, str(tmp_path / "b.safetensors"))
    source = SimpleNamespace(path=tmp_path, key_to_filename_map={"a": "a.safetensors"})
    bridge.hf_pretrained.state = SimpleNamespace(source=source)  # no tensor lookup
    cache = {}
    assert de._get_hf_expected_shape(bridge, "a", cache) == (2, 3)
    assert "b" not in cache
    source.key_to_filename_map = None
    cache.clear()
    assert de._get_hf_expected_shape(bridge, "b", cache) == (5, 7)
    assert cache["a"] == (2, 3)  # one scan caches sibling headers


@pytest.mark.parametrize("grouped", [False, True])
def test_mcore_hf_shard_export_etp_coalesce_single_contiguous_run(monkeypatch, grouped):
    key = PREFIX + ("down_proj" if grouped else "2.down_proj.weight")
    w = torch.arange(48, dtype=BF16).view(6, 8)
    shards = torch.stack(w.chunk(2, dim=1))
    slots = [(key, (4, 6, 8) if grouped else (6, 8))]
    ge = de._GroupedExportMeta(2, 4) if grouped else None

    class RowProbe:
        def gather_from_tp_ranks(self, buf):
            return self._override_tp_chunks

        def megatron_to_hf(self, buf, module):
            return {key: torch.cat(self.gather_from_tp_ranks(buf), dim=1)}

    def gather(out, local, group):
        assert group == "etp"
        out.copy_(shards)

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    for rank, shard in enumerate(shards):
        rec = _record(shard, ge, probe=RowProbe(), slots=slots, etp_coalesce=("etp", rank, 2, 1))
        expected = w.flatten() if rank == 1 else w.flatten()[:0]
        start = 2 * w.numel() if grouped else 0
        for indexed in (True, False):
            got, counts, idx, values = _shard(rec, indexed)
            assert got == slots and counts == [expected.numel()]
            assert torch.equal(values, expected)
            assert idx.tolist() == list(range(start, start + expected.numel())) if indexed else idx is None


@pytest.mark.parametrize("pp_world", [1, 2])
def test_build_export_index_publish_all_replicas_pp1_and_pp2(monkeypatch, pp_world):
    """Megatron publish_all_replicas=True enables all DP/CP/EDP replicas while preserving replica affinity."""
    import sys
    import types

    tp_group = object()
    etmp_group = object()
    world_group = object()

    state = {"dp_rank": 0, "edp_rank": 0, "tp_rank": 0, "pp_rank": 0}
    fake_mpu = types.ModuleType("megatron.core.parallel_state")
    fake_mpu.get_pipeline_model_parallel_world_size = lambda: pp_world
    fake_mpu.get_pipeline_model_parallel_rank = lambda: state["pp_rank"]
    fake_mpu.get_tensor_model_parallel_group = lambda: tp_group
    fake_mpu.get_tensor_model_parallel_rank = lambda: state["tp_rank"]
    fake_mpu.get_data_parallel_rank = lambda with_context_parallel=False: state["dp_rank"]
    fake_mpu.get_expert_model_parallel_world_size = lambda: 2
    fake_mpu.get_expert_tensor_parallel_world_size = lambda: 1
    fake_mpu.get_expert_data_parallel_world_size = lambda: 2
    fake_mpu.get_expert_data_parallel_rank = lambda: state["edp_rank"]
    fake_mpu.get_expert_tensor_and_model_parallel_group = lambda: etmp_group

    fake_megatron = types.ModuleType("megatron")
    fake_mcore = types.ModuleType("megatron.core")
    fake_mcore.parallel_state = fake_mpu
    fake_megatron.core = fake_mcore
    monkeypatch.setitem(sys.modules, "megatron", fake_megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", fake_mcore)
    monkeypatch.setitem(sys.modules, "megatron.core.parallel_state", fake_mpu)

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2 if group is tp_group else 1)
    monkeypatch.setattr(torch.distributed, "all_gather_object", lambda out, obj: out.__setitem__(0, obj))
    monkeypatch.setattr(
        de,
        "make_probe",
        lambda mapping, module: SimpleNamespace(megatron_to_hf=lambda buf, mod: {mapping.hf_key: buf}),
    )

    tp_param = torch.zeros(4, 4, dtype=BF16)
    tp_param.tensor_model_parallel = True
    exp_param = torch.zeros(4, 4, dtype=BF16)
    norm_param = torch.zeros(4, dtype=BF16)

    def make_tasks(owned: bool):
        return [
            SimpleNamespace(
                global_param_name="tp.weight",
                param_weight=tp_param if owned else None,
                megatron_module=None,
                mapping=SimpleNamespace(is_expert=False, is_grouped_export=False, hf_key="tp.weight"),
            ),
            SimpleNamespace(
                global_param_name="exp.weight",
                param_weight=exp_param if owned else None,
                megatron_module=None,
                mapping=SimpleNamespace(is_expert=True, is_grouped_export=False, hf_key="exp.weight"),
            ),
            SimpleNamespace(
                global_param_name="norm.weight",
                param_weight=norm_param if owned else None,
                megatron_module=None,
                mapping=SimpleNamespace(is_expert=False, is_grouped_export=False, hf_key="norm.weight"),
            ),
        ]

    # Replica dp=1, edp=1, tp=1 on owner PP stage
    state.update(dp_rank=1, edp_rank=1, tp_rank=1, pp_rank=0)
    bridge = SimpleNamespace(get_conversion_tasks=lambda model: make_tasks(owned=True))

    rows_single = {r.megatron_name: r for r in de.build_export_index(bridge, None, {}, publish_all_replicas=False)}
    assert rows_single["tp.weight"].spec.contributes is False
    assert rows_single["exp.weight"].spec.contributes is False
    if pp_world > 1:
        assert rows_single["norm.weight"].spec.contributes is False
    else:
        assert rows_single["norm.weight"].spec.place is None

    rows_all_tp1 = {r.megatron_name: r for r in de.build_export_index(bridge, None, {}, publish_all_replicas=True)}
    assert rows_all_tp1["tp.weight"].spec.contributes is True
    assert rows_all_tp1["exp.weight"].spec.contributes is True
    assert rows_all_tp1["norm.weight"].spec.contributes is False  # tp_rank == 1 stays silent for replica affinity
    if pp_world == 1:
        assert rows_all_tp1["exp.weight"].spec.gather_group is etmp_group
        assert rows_all_tp1["norm.weight"].spec.gather_group is None

    # Replica dp=1, edp=1, tp=0 on owner PP stage: all 3 publish
    state.update(dp_rank=1, edp_rank=1, tp_rank=0, pp_rank=0)
    rows_all_tp0 = {r.megatron_name: r for r in de.build_export_index(bridge, None, {}, publish_all_replicas=True)}
    assert rows_all_tp0["tp.weight"].spec.contributes is True
    assert rows_all_tp0["exp.weight"].spec.contributes is True
    assert rows_all_tp0["norm.weight"].spec.contributes is True

    # Non-owner PP stage (param_weight=None) still never contributes
    if pp_world > 1:
        state.update(dp_rank=0, edp_rank=0, tp_rank=0, pp_rank=1)
        bridge_other = SimpleNamespace(get_conversion_tasks=lambda model: make_tasks(owned=False))
        # Exchange stub needs non-empty slots from owner stage so rows are not dropped as unowned
        monkeypatch.setattr(
            de,
            "_exchange_slot_tables",
            lambda rows, cache: [setattr(r, "slots", [(r.megatron_name, (4, 4))]) for r in rows],
        )
        rows_non_owner = {
            r.megatron_name: r for r in de.build_export_index(bridge_other, None, {}, publish_all_replicas=True)
        }
        assert all(r.spec.contributes is False for r in rows_non_owner.values())

