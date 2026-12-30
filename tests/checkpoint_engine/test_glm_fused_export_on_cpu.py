# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""CPU regressions through MegatronEngine's public shard-export adapters."""

from copy import copy
from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_HEADS = 2
_INPUT_WIDTH = 2
_SRC_NAMES = ("decoder.layers.0.attention.split_a.weight", "decoder.layers.0.attention.split_b.weight")
_NORM_SRC = "decoder.layers.0.input_layernorm.weight"
_NORM_SLOT = ("model.layers.0.input_layernorm.weight", (3,))
_KV = ("model.layers.0.self_attn.kv_b_proj.weight", ("k", "v"), (2, 1))
_Q = ("model.layers.0.self_attn.q_b_proj.weight", ("nope", "rope"), (3, 2))
_FUSIONS = [pytest.param(_KV, id="kv"), pytest.param(_Q, id="q")]

pytestmark = pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")


@dataclass(frozen=True)
class _FusedExportSpec:
    group_key: str
    role: str
    required_roles: tuple[str, ...]


class _FakeFusedMapping:
    is_expert = False

    def __init__(self, spec, width, pending, calls, tp_size, tp_rank, fail=None):
        self.fused_export_spec = spec
        self.hf_param = spec.group_key
        self.width = width
        self.pending = pending
        self.calls = calls
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.fail = fail

    def megatron_to_hf(self, weights, _module):
        spec = self.fused_export_spec
        self.calls.append((spec.role, (~weights.isnan()).sum().item()))
        if self.tp_size > 1:
            # Mimic a comm-stubbed column-parallel probe: peers' rows are NaN, not gathered weights.
            chunks = [torch.full_like(weights, float("nan"))] * self.tp_size
            chunks[self.tp_rank] = weights
            weights = torch.cat(chunks)
        self.pending[spec.role] = weights.reshape(_HEADS, self.width, _INPUT_WIDTH)
        if len(self.pending) < len(spec.required_roles):
            return {}
        fused = torch.cat([self.pending.pop(role) for role in spec.required_roles], dim=1).reshape(-1, _INPUT_WIDTH)
        if self.fail is not None and self.fail["armed"] and spec.role == spec.required_roles[-1]:
            self.fail["armed"] = False
            if self.fail["mode"] == "shape":
                return {spec.group_key: fused[:, :1]}
            if self.fail["mode"] == "count":
                flat = fused.reshape(-1).clone()
                flat[(~flat.isnan()).nonzero(as_tuple=False).view(-1)[0]] = float("nan")
                return {spec.group_key: flat.reshape(-1, _INPUT_WIDTH)}
            error_type = self.fail.get("error_type", RuntimeError)
            raise error_type("injected fused export failure")
        return {spec.group_key: fused}


class _FakeNormMapping:
    is_expert = False
    hf_param = _NORM_SLOT[0]

    def megatron_to_hf(self, weights, _module):
        return {self.hf_param: weights}


@pytest.fixture
def _gloo_world1():
    pytest.importorskip("megatron.core")
    if dist.is_initialized():
        pytest.skip("Requires its own single-rank Gloo group")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def _engine_and_weights(monkeypatch, fusion, *, pp_group=None, tp_group=None, owns_weights=True):
    from verl.workers.engine.megatron import transformer_impl
    from verl.workers.engine.megatron.utils import delta_export

    pp_size = 1 if pp_group is None else dist.get_world_size(pp_group)
    pp_rank = 0 if pp_group is None else dist.get_rank(pp_group)
    tp_group = dist.group.WORLD if tp_group is None else tp_group
    tp_size = dist.get_world_size(tp_group)
    tp_rank = dist.get_rank(tp_group)
    for name, result in {
        "get_pipeline_model_parallel_group": pp_group,
        "get_pipeline_model_parallel_world_size": pp_size,
        "get_pipeline_model_parallel_rank": pp_rank,
        "get_tensor_model_parallel_group": tp_group,
        "get_tensor_model_parallel_world_size": tp_size,
        "get_tensor_model_parallel_rank": tp_rank,
        "get_data_parallel_rank": 0,
        "get_expert_model_parallel_world_size": 1,
        "get_expert_tensor_parallel_world_size": 1,
        "get_expert_data_parallel_world_size": 1,
        "get_expert_data_parallel_rank": 0,
    }.items():
        monkeypatch.setattr(transformer_impl.mpu, name, lambda *args, result=result, **kwargs: result)
    monkeypatch.setattr(transformer_impl, "load_megatron_model_to_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(delta_export, "make_probe", lambda mapping, _module: copy(mapping))

    def task(name, mapping, param):
        return SimpleNamespace(mapping=mapping, param_weight=param, global_param_name=name, megatron_module=None)

    target, roles, widths = fusion
    weights = tuple(
        start + torch.arange(_HEADS * width * _INPUT_WIDTH, dtype=torch.bfloat16).reshape(-1, _INPUT_WIDTH)
        for start, width in zip((10, 40), widths, strict=True)
    )
    calls, pending = [], {}
    fail_state = {"armed": False, "mode": "raise"}
    members = []
    for name, role, width, full in zip(_SRC_NAMES, roles, widths, weights, strict=True):
        mapping = _FakeFusedMapping(
            _FusedExportSpec(target, role, roles), width, pending, calls, tp_size, tp_rank, fail=fail_state
        )
        local = full.chunk(tp_size, dim=0)[tp_rank] if owns_weights else None
        if local is not None and tp_size > 1:
            local.tensor_model_parallel = True
            local.partition_dim = 0
        members.append(task(name, mapping, local))
    norm = task(_NORM_SRC, _FakeNormMapping(), torch.tensor([2, 5, 9], dtype=torch.bfloat16) if owns_weights else None)
    # Neither the opaque source names nor the task order encodes the declaration's role order.
    tasks = [members[1], norm, members[0]]
    engine = object.__new__(transformer_impl.MegatronEngine)
    engine.bridge = SimpleNamespace(get_conversion_tasks=lambda _module: tasks)
    engine.module = None
    engine.peft_cls = None
    engine._fused_fail = fail_state
    return engine, weights, calls


def _full_reference(weights, widths):
    """Independently place each source's rows in each HF head's slab."""
    first, second = weights
    first_width, second_width = widths
    head_width = first_width + second_width
    out = first.new_empty((_HEADS * head_width, _INPUT_WIDTH))
    for head in range(_HEADS):
        dst = head * head_width
        out[dst : dst + first_width] = first[head * first_width : (head + 1) * first_width]
        out[dst + first_width : dst + head_width] = second[head * second_width : (head + 1) * second_width]
    return out


def _check_delta(entry, slot, positions, reference, group):
    slots, dtype, counts, indices, values, pg = entry
    assert slots == [slot] and dtype == "bfloat16" and pg is group
    assert counts.tolist() == [positions.numel()]
    indices = indices.long()
    torch.testing.assert_close(indices.sort().values, positions, atol=0, rtol=0)
    torch.testing.assert_close(values, reference.flatten()[indices], atol=0, rtol=0)
    return indices, values


def _check_hf_shard(entry, slot, reference, positions, group, layout=None):
    name, slots, dtype, counts, indices, values, pg = entry
    assert name == _SRC_NAMES[0] and slots == [slot] and dtype == "bfloat16" and pg is group
    assert counts.tolist() == [positions.numel()]
    if layout is None:
        assert indices is not None
        layout = indices.long()
        torch.testing.assert_close(layout.sort().values, positions, atol=0, rtol=0)
    elif indices is not None:  # The values-only consumer also accepts the full-probe fallback.
        torch.testing.assert_close(indices.long(), layout, atol=0, rtol=0)
    torch.testing.assert_close(values, reference.flatten()[layout], atol=0, rtol=0)
    return layout


@pytest.mark.parametrize("fusion", _FUSIONS)
def test_glm_fused_delta_five_rounds(monkeypatch, _gloo_world1, fusion):
    engine, weights, calls = _engine_and_weights(monkeypatch, fusion)
    target, roles, widths = fusion
    first_width, second_width = widths
    rollout = _full_reference(weights, widths)
    slot = (target, tuple(rollout.shape))
    initial = weights[0][first_width, 1].item()

    engine.prime_delta_snapshots()
    assert [role for role, _ in calls] == list(roles)
    raw, _ = engine.get_per_tensor_param_shard()
    raw = list(raw)
    assert [name for name, _, _ in raw] == [_SRC_NAMES[1], _NORM_SRC, _SRC_NAMES[0]]
    norm_weights = torch.tensor([2, 5, 9], dtype=torch.bfloat16)
    for (_, local, _), expected in zip(raw, (weights[1], norm_weights, weights[0]), strict=True):
        torch.testing.assert_close(local, expected.flatten(), atol=0, rtol=0)

    # Each round lists (source member, source row, column, value).
    rounds = (
        ((0, 0, 0, 0), (0, first_width, 1, 92)),  # first only; cross two heads and include a real zero
        ((1, 0, 1, 73), (1, second_width, 0, -12)),  # second only; cross two heads
        ((0, 0, 1, -3), (1, -1, -1, 7)),  # both
        (),  # neither, no probe
        ((0, first_width, 1, initial),),  # first again; return to seed value, not the current snapshot
    )
    for changes in rounds:
        calls.clear()
        touched = [0, 0]
        for member, row, col, value in changes:
            weights[member][row, col] = value
            touched[member] += 1
        expected = _full_reference(weights, widths)
        positions = (expected != rollout).flatten().nonzero().flatten()
        assert positions.numel() == len(changes)
        entries, _ = engine.get_per_tensor_param_delta_shard()
        fused, norm = entries
        indices, values = _check_delta(fused, slot, positions, expected, group=None)
        _check_delta(norm, _NORM_SLOT, positions[:0], norm_weights, group=None)
        rollout.view(-1).index_copy_(0, indices, values)
        torch.testing.assert_close(rollout, expected, atol=0, rtol=0)
        assert calls == (list(zip(roles, touched, strict=True)) if changes else [])


@pytest.mark.parametrize("fusion", _FUSIONS)
@pytest.mark.parametrize("mode", ["raise", "shape", "count"])
def test_glm_fused_delta_snapshot_not_advanced_on_failure(monkeypatch, _gloo_world1, fusion, mode):
    """A failed fused export must leave member snapshots untouched so the same
    weights can be retried without silently losing their delta."""
    engine, weights, calls = _engine_and_weights(monkeypatch, fusion)
    target, roles, widths = fusion
    rollout = _full_reference(weights, widths)
    slot = (target, tuple(rollout.shape))

    engine.prime_delta_snapshots()
    snapshot_before = {name: snap.clone() for name, snap in engine._delta_shard_snap.items()}
    calls.clear()

    # Change only the first member, then arm the final role to fail once.
    weights[0][0, 0] = 123
    engine._fused_fail["armed"] = True
    engine._fused_fail["mode"] = mode
    expected = _full_reference(weights, widths)
    positions = (expected != rollout).flatten().nonzero().flatten()

    exc, match = {
        "raise": (RuntimeError, "injected fused export failure"),
        "shape": (ValueError, "does not match slot"),
        "count": (ValueError, "retained"),
    }[mode]
    with pytest.raises(exc, match=match):
        entries, _ = engine.get_per_tensor_param_delta_shard()
        list(entries)

    # Snapshots must not have been advanced by the failed attempt.
    for name, snap in engine._delta_shard_snap.items():
        torch.testing.assert_close(snap, snapshot_before[name], atol=0, rtol=0)

    # Retrying with the same weights must export the real delta.
    entries, _ = engine.get_per_tensor_param_delta_shard()
    fused, _norm = entries
    indices, values = _check_delta(fused, slot, positions, expected, group=None)
    rollout.view(-1).index_copy_(0, indices, values)
    torch.testing.assert_close(rollout, expected, atol=0, rtol=0)

    # A third export with unchanged weights is empty again.
    calls.clear()
    entries, _ = engine.get_per_tensor_param_delta_shard()
    fused, _norm = entries
    assert fused[2].tolist() == [0] and fused[3].numel() == 0
    assert calls == []


@pytest.mark.parametrize("fusion", _FUSIONS)
def test_ascend_batch_preserves_glm_group_boundary_and_retry(monkeypatch, _gloo_world1, fusion):
    from verl.workers.engine.megatron.utils import delta_export as de
    from verl.workers.engine.megatron.utils import sparse_batch as sb

    engine, weights, calls = _engine_and_weights(monkeypatch, fusion)
    tasks = engine.bridge.get_conversion_tasks(None)
    prefix = []
    for i in range(2):
        task = copy(tasks[1])
        task.global_param_name = f"prefix.{i}.weight"
        task.mapping = copy(task.mapping)
        task.mapping.hf_param = f"model.{task.global_param_name}"
        task.param_weight = task.param_weight.clone()
        prefix.append(task)
    tasks[:0] = prefix

    prepared = []
    submissions = []

    def submit(inputs, *, index_dtype, metrics, sort_order):
        names = [next(iter(plan.outputs)) for plan, _, _ in inputs]
        submissions.append(names)
        out = [{name: (idx.to(index_dtype), vals)} for name, (_, idx, vals) in zip(names, inputs, strict=True)]
        return SimpleNamespace(finish=lambda: out)

    def prepare(index, cache):
        prepared.extend(rec.megatron_name for rec in index)
        assert all(isinstance(rec, de.McoreParamExport) for rec in index)
        monkeypatch.setattr(de, "_coordinate_mapping_types", lambda: (_FakeNormMapping, (_FakeNormMapping,)))
        de.prepare_sparse_delta_plans(index, cache)
        return sb.NpuSparseDeltaBatch(index, submit)

    monkeypatch.setenv("VERL_MEGATRON_SPARSE_DELTA_EXPORT", "1")
    monkeypatch.setattr(sb, "prepare_npu_sparse_delta_batch", prepare)
    engine.prime_delta_snapshots()
    assert prepared == [task.global_param_name for task in prefix] + [_NORM_SRC]

    old = {name: snap.clone() for name, snap in engine._delta_shard_snap.items()}
    for task in prefix:
        task.param_weight[0] = 21
    weights[0][0, 0] = 123
    tasks[-2].param_weight[1] = 22  # norm is after the logical GLM group
    calls.clear()
    engine._fused_fail["armed"] = True
    entries, _ = engine.get_per_tensor_param_delta_shard()
    for task in prefix:
        _check_delta(next(entries), (task.mapping.hf_param, (3,)), torch.tensor([0]), task.param_weight, None)
    with pytest.raises(RuntimeError, match="injected fused export failure"):
        next(entries)
    assert submissions == [[task.mapping.hf_param for task in prefix]]
    assert all(torch.equal(engine._delta_shard_snap[name], old[name]) for name in (*_SRC_NAMES, _NORM_SRC))

    # Retry the same model state: the emitted prefix is empty; the GLM group
    # and the ordinary row after it have not lost their changes.
    entries, _ = engine.get_per_tensor_param_delta_shard()
    *unchanged, glm, norm = list(entries)
    assert [entry[0][0][0] for entry in unchanged] == [task.mapping.hf_param for task in prefix]
    assert all(entry[2].tolist() == [0] for entry in unchanged)
    target, _, widths = fusion
    ref = _full_reference(weights, widths)
    _check_delta(glm, (target, tuple(ref.shape)), torch.tensor([0]), ref, None)
    _check_delta(norm, _NORM_SLOT, torch.tensor([1]), tasks[-2].param_weight, None)
    assert submissions[-1] == [_NORM_SLOT[0]]


@pytest.mark.parametrize("fusion", _FUSIONS)
def test_glm_fused_hf_shard_two_rounds(monkeypatch, _gloo_world1, fusion):
    engine, weights, _ = _engine_and_weights(monkeypatch, fusion)
    target, _, widths = fusion
    expected = _full_reference(weights, widths)
    slot = (target, tuple(expected.shape))
    positions = torch.arange(expected.numel())
    norm_ref = torch.tensor([2, 5, 9], dtype=torch.bfloat16)

    entries, _ = engine.get_per_tensor_param_hf_shard(with_indices=True)
    fused, norm = entries
    assert norm[0] == _NORM_SRC
    torch.testing.assert_close(norm[5], norm_ref, atol=0, rtol=0)
    layout = _check_hf_shard(fused, slot, expected, positions, group=None)

    weights[0][-1, 0] = -11
    weights[1][0, 1] = 0
    entries, _ = engine.get_per_tensor_param_hf_shard(with_indices=False)
    fused, norm = entries
    assert norm[0] == _NORM_SRC
    torch.testing.assert_close(norm[5], norm_ref, atol=0, rtol=0)
    _check_hf_shard(fused, slot, _full_reference(weights, widths), positions, group=None, layout=layout)


def _pp_tp_worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        singletons = [dist.new_group([r]) for r in range(2)]
        world = dist.group.WORLD
        for is_pp in (True, False):
            # PP: put both roles on rank 1, so rank 0 only sees the shared slot directory.
            # TP: hold one head on each rank and use both pieces of the same HF slot.
            owns_weights = not is_pp or rank == 1
            with pytest.MonkeyPatch.context() as patch:
                engine, weights, calls = _engine_and_weights(
                    patch,
                    _KV,
                    pp_group=world if is_pp else None,
                    tp_group=singletons[rank] if is_pp else world,
                    owns_weights=owns_weights,
                )
                target, roles, widths = _KV
                engine.prime_delta_snapshots()
                assert [role for role, _ in calls] == (list(roles) if owns_weights else [])
                calls.clear()
                before = _full_reference(weights, widths)
                weights[0][0, 0] = 0
                weights[1][-1, -1] = 88
                expected = _full_reference(weights, widths)
                covered = torch.arange(expected.numel())
                if not owns_weights:
                    covered = covered[:0]
                elif not is_pp:
                    covered = covered.chunk(2)[rank]
                positions = covered[(expected != before).flatten()[covered]]
                entries, _ = engine.get_per_tensor_param_delta_shard()
                fused, _norm = entries
                slot = (target, tuple(expected.shape))
                _check_delta(fused, slot, positions, expected, group=world)
                assert [role for role, _ in calls] == (list(roles) if owns_weights else [])

                entries, _ = engine.get_per_tensor_param_hf_shard(with_indices=True)
                fused, _norm = entries
                layout = _check_hf_shard(fused, slot, expected, covered, group=world)
                entries, _ = engine.get_per_tensor_param_hf_shard(with_indices=False)
                fused, _norm = entries
                _check_hf_shard(fused, slot, expected, covered, group=world, layout=layout)
                if not owns_weights:
                    assert calls == []
    finally:
        dist.destroy_process_group()


def test_glm_fused_export_pp_placeholder_and_tp_coordinates(tmp_path):
    pytest.importorskip("megatron.core")
    mp.spawn(_pp_tp_worker, args=((tmp_path / "gloo").as_uri(),), nprocs=2)


def _pp_fused_probe_failure_worker(rank, rendezvous, error_type):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        tp_groups = [dist.new_group([r]) for r in range(2)]
        with pytest.MonkeyPatch.context() as patch:
            engine, _, calls = _engine_and_weights(
                patch, _KV, pp_group=dist.group.WORLD, tp_group=tp_groups[rank], owns_weights=rank == 1
            )
            # Fail the owner's probe on the first index build, not during a delta export.
            if rank == 1:
                engine._fused_fail.update(armed=True, error_type=error_type)

            with pytest.raises(ValueError) as exc_info:
                engine.prime_delta_snapshots()

            target, roles, _ = _KV
            original_error = error_type("injected fused export failure")
            assert str(exc_info.value) == (
                f"{target}: fused export probe on rank 1: {error_type.__name__}: {original_error}"
            )
            assert [role for role, _ in calls] == (list(roles) if rank == 1 else [])
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("error_type", [KeyError, AssertionError])
def test_glm_fused_export_pp_probe_failure_reported_on_all_ranks(tmp_path, error_type):
    pytest.importorskip("megatron.core")
    mp.spawn(_pp_fused_probe_failure_worker, args=((tmp_path / "gloo").as_uri(), error_type), nprocs=2)
