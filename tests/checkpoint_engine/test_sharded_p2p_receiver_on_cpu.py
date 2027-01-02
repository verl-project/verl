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
"""CPU unit tests for sharded_p2p receiver, WeightInstaller, and vLLM box_source (PR3)."""

from __future__ import annotations

import sys
import types

import pytest
import torch
import torch.nn as nn

from verl.checkpoint_engine.sharded_p2p.installer import (
    SKIP_ACTION,
    WHOLE_ACTION,
    BoxSource,
    RankLocalBakeSource,
    Scatter,
    ScatterTarget,
    Skip,
    WeightInstaller,
    Whole,
)
from verl.checkpoint_engine.sharded_p2p.layout import (
    SKIP,
    WHOLE,
    SlabLayout,
    build_slab_layout,
    compile_read_batches,
)
from verl.workers.engine.hf_shard import HFShardMeta


class _TinyTPModel(nn.Module):
    """Toy TP=2 rank-1 model with column-parallel q, row-parallel o, full norm, buffer, and fallback."""

    def __init__(self) -> None:
        super().__init__()
        self.q_local = nn.Parameter(torch.zeros(4, 6, dtype=torch.bfloat16))
        self.o_local = nn.Parameter(torch.zeros(6, 4, dtype=torch.bfloat16))
        self.norm = nn.Parameter(torch.zeros(6, dtype=torch.float32))
        self.register_buffer("inv_freq", torch.zeros(3, dtype=torch.float32))
        self.scaled = nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))

    def load_weights(self, weights):
        for name, w in weights:
            if name == "model.layers.0.self_attn.q_proj.weight":
                self.q_local.data.copy_(w.narrow(0, 4, 4))
            elif name == "model.layers.0.self_attn.o_proj.weight":
                self.o_local.data.copy_(w.narrow(1, 4, 4))
            elif name == "model.layers.0.norm.weight":
                self.norm.data.copy_(w)
            elif name == "model.layers.0.scaled.weight":
                # Data-dependent op -> tainted -> falls back to Whole load_weights!
                self.scaled.data.copy_(w * 2.0)
            elif name == "model.layers.99.other_stage.weight":
                # Ignored on this rank -> Skip!
                continue


def _pack(layout: SlabLayout, shards: dict[tuple[str, tuple[int, ...]], torch.Tensor]) -> torch.Tensor:
    slab = torch.zeros(max(layout.total_bytes, 1), dtype=torch.uint8)
    for seg in layout.segments:
        raw = shards[(seg.name, seg.offset)]
        seg.view(slab).copy_(raw.transpose(-1, -2) if seg.transposed else raw)
    return slab


@pytest.mark.parametrize("max_batch_bytes", [32, 128, 4096])
def test_rank_local_bake_source_and_weight_installer_end_to_end(max_batch_bytes: int):
    """RankLocalBakeSource + WeightInstaller installs TP sub-boxes, full scatters, buffers, and Whole fallbacks."""
    torch.manual_seed(11)
    full = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(8, 6, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(6, 8, dtype=torch.bfloat16),
        "model.layers.0.norm.weight": torch.randn(6, dtype=torch.float32),
        "inv_freq": torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32),
        "model.layers.0.scaled.weight": torch.randn(4, 4, dtype=torch.bfloat16),
        "model.layers.99.other_stage.weight": torch.randn(4, 4, dtype=torch.bfloat16),
    }

    model = _TinyTPModel()
    shapes = {k: tuple(v.shape) for k, v in full.items()}
    source = RankLocalBakeSource(model, shapes)

    assert isinstance(source.plans["model.layers.0.self_attn.q_proj.weight"], Scatter)
    assert isinstance(source.plans["model.layers.0.self_attn.o_proj.weight"], Scatter)
    assert isinstance(source.plans["model.layers.0.norm.weight"], Scatter)
    assert isinstance(source.plans["model.layers.99.other_stage.weight"], Skip)
    # Buffer must NOT be skipped!
    assert isinstance(source.plans["inv_freq"], Whole)
    # Tainted scaled weight must fall back to Whole (omitted or Whole).
    assert "model.layers.0.scaled.weight" not in source.plans or isinstance(
        source.plans["model.layers.0.scaled.weight"], Whole
    )

    # M=2 trainers shard 2D tensors along dim 0, replicate 1D tensors.
    t_metas = [[], []]
    t_shards = [{}, {}]
    for name, t in full.items():
        if t.ndim == 2:
            mid = t.shape[0] // 2
            for r, (o, s) in enumerate([(0, mid), (mid, t.shape[0] - mid)]):
                t_metas[r].append(HFShardMeta(name, t.shape, t.dtype, (o, 0), (s, t.shape[1])))
                t_shards[r][(name, (o, 0))] = t[o : o + s].contiguous()
        else:
            for r in range(2):
                t_metas[r].append(HFShardMeta(name, t.shape, t.dtype, (0,), t.shape))
                t_shards[r][(name, (0,))] = t.contiguous()

    layouts = [build_slab_layout(ms, mode="canonical", align=16) for ms in t_metas]
    slabs = [_pack(layout, shards) for layout, shards in zip(layouts, t_shards, strict=True)]

    batches = compile_read_batches(layouts, source.layout_boxes(), max_batch_bytes=max_batch_bytes, align=16)
    fallback_seen: dict[str, torch.Tensor] = {}

    def on_fallback(batch: list[tuple[str, torch.Tensor]]) -> None:
        for name, tensor in batch:
            fallback_seen[name] = tensor.clone()
            if name == "inv_freq":
                model.inv_freq.copy_(tensor)
            else:
                model.load_weights([(name, tensor)])

    installer = WeightInstaller(source, device="cpu", on_fallback=on_fallback, load_batch_bytes=64)
    recv = torch.empty(max_batch_bytes, dtype=torch.uint8)
    for batch in batches:
        for plan in batch.plans:
            remote = slabs[plan.publisher]
            for local_off, remote_off, nbytes in plan.ranges:
                recv[local_off : local_off + nbytes].copy_(remote[remote_off : remote_off + nbytes])
        segs = [seg for plan in batch.plans for seg in plan.segments]
        installer.install_segments(recv, segs)
    metrics = installer.finish()

    assert metrics["box_source"] == "rank_local_bake"
    assert metrics["boxed_names"] == 3  # q, o, norm
    assert metrics["loaded_names"] == 2  # inv_freq, scaled
    assert "model.layers.99.other_stage.weight" not in installer.seen_names
    assert torch.equal(model.q_local, full["model.layers.0.self_attn.q_proj.weight"][4:8])
    assert torch.equal(model.o_local, full["model.layers.0.self_attn.o_proj.weight"][:, 4:8])
    assert torch.equal(model.norm, full["model.layers.0.norm.weight"])
    assert torch.equal(model.inv_freq, full["inv_freq"])
    assert torch.equal(model.scaled, full["model.layers.0.scaled.weight"] * 2.0)


def test_multi_destination_scatter_with_transposed_and_split_segments():
    """WeightInstaller supports multi-destination Scatter even when segments are transposed & split."""
    torch.manual_seed(3)
    w = torch.randn(8, 12, dtype=torch.bfloat16)
    name = "model.layers.0.mlp.down_proj.weight"

    # Two distinct destination views reading different column slices of down_proj!
    dst_a = torch.zeros(8, 4, dtype=torch.bfloat16)
    dst_b = torch.zeros(8, 4, dtype=torch.bfloat16)
    source = BoxSource()
    source.name = "multi_scatter_test"
    source.plans[name] = Scatter(
        targets=(
            ScatterTarget(box=((0, 0), (8, 4)), dst=dst_a),
            ScatterTarget(box=((0, 8), (8, 4)), dst=dst_b),
        )
    )

    layout = build_slab_layout([HFShardMeta(name, w.shape, w.dtype, (0, 0), w.shape)], mode="canonical", align=16)
    slab = _pack(layout, {(name, (0, 0)): w})

    # Tiny batch forces geometric splitting of both targets.
    max_batch_bytes = 48
    batches = compile_read_batches([layout], source.layout_boxes(), max_batch_bytes=max_batch_bytes, align=16)
    installer = WeightInstaller(source, device="cpu", on_fallback=lambda _: pytest.fail("unexpected fallback"))
    recv = torch.empty(max_batch_bytes, dtype=torch.uint8)
    for batch in batches:
        for plan in batch.plans:
            for local_off, remote_off, nbytes in plan.ranges:
                recv[local_off : local_off + nbytes].copy_(slab[remote_off : remote_off + nbytes])
        installer.install_segments(recv, [s for p in batch.plans for s in p.segments])
    metrics = installer.finish()

    assert metrics["boxed_names"] == 1
    assert metrics["transposed_boxes"] >= 2
    assert torch.equal(dst_a, w[:, 0:4])
    assert torch.equal(dst_b, w[:, 8:12])


def test_weight_installer_detects_incomplete_whole_tensor():
    """finish() raises RuntimeError loudly if a sharded Whole tensor was truncated."""
    w = torch.randn(8, 4, dtype=torch.float32)
    meta0 = HFShardMeta("w", (8, 4), torch.float32, (0, 0), (4, 4))
    layout = build_slab_layout([meta0], mode="canonical", align=16)
    slab = _pack(layout, {("w", (0, 0)): w[:4]})

    installer = WeightInstaller(BoxSource(), device="cpu", on_fallback=lambda _: None)
    installer.install_segments(slab, layout.segments)
    with pytest.raises(RuntimeError, match="incomplete Whole tensor"):
        installer.finish()


def test_plan_loads_source_multi_dest_and_buffer_preservation(monkeypatch):
    """PlanLoadsSource requires active direct reload, handles multi-dest Scatter, and preserves buffers."""
    from verl.workers.rollout.vllm.utils import box_source as bs_mod

    class _FakeParamMeta:
        def __init__(self, name, dtype, shape):
            self.name = name
            self.dtype = dtype
            self.shape = shape

    dst0 = torch.zeros(4, 6, dtype=torch.bfloat16)
    dst1 = torch.zeros(4, 6, dtype=torch.bfloat16)

    class _FakeLoadPlan:
        def get_boxes(self, name):
            return {
                "q": (((0, 4), (0, 6)), ((4, 8), (0, 6))),
                "skip_me": None,
                "inv_freq": None,
                "fallback": (((0, 4), (0, 4)),),
            }[name]

        def get_dest(self, name):
            return {
                "q": [(((0, 4), (0, 6)), dst0), (((4, 8), (0, 6)), dst1)],
                "skip_me": [],
                "inv_freq": [],
                "fallback": None,
            }[name]

    active_flag = {"active": False}

    fake_reload = types.ModuleType("vllm.model_executor.model_loader.reload")
    fake_reload.check_plannable = lambda model: None
    fake_reload.plan_loads = lambda model, metas: _FakeLoadPlan()

    fake_direct = types.ModuleType("vllm.model_executor.model_loader.reload.direct")
    fake_direct.direct_reload_active = lambda model: active_flag["active"]

    fake_wt_base = types.ModuleType("vllm.distributed.weight_transfer.base")
    fake_wt_base.ParamMeta = _FakeParamMeta

    # Register fake modules in sys.modules cleanly for the test scope.
    for mod_name, mod in {
        "vllm": types.ModuleType("vllm"),
        "vllm.distributed": types.ModuleType("vllm.distributed"),
        "vllm.distributed.weight_transfer": types.ModuleType("vllm.distributed.weight_transfer"),
        "vllm.distributed.weight_transfer.base": fake_wt_base,
        "vllm.model_executor": types.ModuleType("vllm.model_executor"),
        "vllm.model_executor.model_loader": types.ModuleType("vllm.model_executor.model_loader"),
        "vllm.model_executor.model_loader.reload": fake_reload,
        "vllm.model_executor.model_loader.reload.direct": fake_direct,
    }.items():
        monkeypatch.setitem(sys.modules, mod_name, mod)
    sys.modules["vllm.model_executor.model_loader"].reload = fake_reload

    model = nn.Module()
    model.register_parameter("dst0", nn.Parameter(dst0, requires_grad=False))
    model.register_parameter("dst1", nn.Parameter(dst1, requires_grad=False))
    model.register_buffer("inv_freq", torch.zeros(3, dtype=torch.float32))
    shapes = {"q": (8, 6), "skip_me": (4, 4), "inv_freq": (3,), "fallback": (4, 4)}

    # Must refuse to run outside an active direct-reload window!
    with pytest.raises(RuntimeError, match="active _weight_reload_context"):
        bs_mod.PlanLoadsSource(model, shapes)

    # Inside active direct-reload window: constructs multi-dest Scatter, Skip, Whole (buffer + fallback).
    active_flag["active"] = True
    src = bs_mod.PlanLoadsSource(model, shapes)
    assert isinstance(src.plans["q"], Scatter)
    assert len(src.plans["q"].targets) == 2
    assert src.plans["q"].targets[0].box == ((0, 0), (4, 6))
    assert src.plans["q"].targets[1].box == ((4, 0), (4, 6))
    assert src.plans["skip_me"] == SKIP_ACTION
    assert src.plans["inv_freq"] == WHOLE_ACTION
    assert src.plans["fallback"] == WHOLE_ACTION

    # layout_boxes produces exact SKIP / WHOLE / multi-box tuple.
    lboxes = src.layout_boxes()
    assert lboxes is not None
    assert lboxes["skip_me"] is SKIP
    assert lboxes["inv_freq"] is WHOLE
    assert lboxes["fallback"] is WHOLE
    assert lboxes["q"] == (((0, 0), (4, 6)), ((4, 0), (4, 6)))

    # If PlanLoadsSource fails on a custom model, select_box_source must fall back to RankLocalBakeSource
    # for plain PP=1 models instead of pulling the entire model whole via BoxSource().
    fake_reload.plan_loads = lambda model, metas: (_ for _ in ()).throw(RuntimeError("unsupported custom loader"))
    plain_model = _TinyTPModel()
    fake_vllm_cfg = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(enable_eplb=False, pipeline_parallel_size=1),
        speculative_config=None,
        quant_config=None,
        lora_config=None,
    )
    fallback_src = bs_mod.select_box_source(
        plain_model,
        {"model.layers.0.self_attn.q_proj.weight": (8, 6)},
        fake_vllm_cfg,
    )
    assert isinstance(fallback_src, RankLocalBakeSource)

    # Under layerwise reload (direct_reload_active == False), select_box_source must fall back to
    # plain BoxSource() (Whole) even when prefer="rank_local_bake" is requested.
    active_flag["active"] = False
    layerwise_src = bs_mod.select_box_source(
        plain_model,
        {"model.layers.0.self_attn.q_proj.weight": (8, 6)},
        fake_vllm_cfg,
        prefer="rank_local_bake",
    )
    assert type(layerwise_src) is BoxSource

    # model_type from vllm_config.model_config.hf_config propagates to RankLocalBakeSource (e.g. gpt_oss).
    active_flag["active"] = True
    seen_model_types: list[str | None] = []
    orig_bake = bs_mod.RankLocalBakeSource.__init__

    def _recording_init(self, model, shapes, *, model_type=None):
        seen_model_types.append(model_type)
        orig_bake(self, model, shapes, model_type=model_type)

    monkeypatch.setattr(bs_mod.RankLocalBakeSource, "__init__", _recording_init)
    fake_vllm_cfg.model_config = types.SimpleNamespace(hf_config=types.SimpleNamespace(model_type="gpt_oss"))
    bs_mod.select_box_source(
        plain_model,
        {"model.layers.0.self_attn.q_proj.weight": (8, 6)},
        fake_vllm_cfg,
        prefer="rank_local_bake",
    )
    assert seen_model_types == ["gpt_oss"]

    # prefer="auto" behaves like None, prefer="none" returns BoxSource(), invalid prefer raises ValueError.
    auto_src = bs_mod.select_box_source(
        plain_model,
        {"model.layers.0.self_attn.q_proj.weight": (8, 6)},
        fake_vllm_cfg,
        prefer="auto",
    )
    assert isinstance(auto_src, RankLocalBakeSource)
    none_src = bs_mod.select_box_source(
        plain_model,
        {"model.layers.0.self_attn.q_proj.weight": (8, 6)},
        fake_vllm_cfg,
        prefer="none",
    )
    assert type(none_src) is BoxSource
    with pytest.raises(ValueError, match="Unknown box_source prefer"):
        bs_mod.select_box_source(
            plain_model,
            {"model.layers.0.self_attn.q_proj.weight": (8, 6)},
            fake_vllm_cfg,
            prefer="bogus",
        )

    # PlanLoadsSource resolves real vLLM Write(module, tensor) names and calls single-string mark_loaded.
    marked: list[tuple[nn.Module, str]] = []

    def _mark_loaded_str(m, pname):
        assert isinstance(pname, str), f"mark_loaded must take a single str, got {type(pname)}"
        marked.append((m, pname))

    fake_direct.mark_loaded = _mark_loaded_str
    assert bs_mod._write_param_name(types.SimpleNamespace(module="model.layers.0", tensor="q_proj.weight")) == (
        "model.layers.0.q_proj.weight"
    )
    assert bs_mod._write_param_name(types.SimpleNamespace(module="", tensor="embed.weight")) == "embed.weight"
    src._written_params["q"] = ("model.layers.0.q_proj.weight", "model.layers.0.k_proj.weight")
    src.mark_loaded(["q"])
    assert marked == [
        (model, "model.layers.0.q_proj.weight"),
        (model, "model.layers.0.k_proj.weight"),
    ]

    # PlanLoadsSource.is_valid() detects parameter storage remapping (e.g. across sleep/wake).
    assert src.is_valid() is True
    assert src._param_sigs
    for pname in list(src._param_sigs):
        src._param_sigs[pname] = (0, 0, (), (), torch.bfloat16, torch.device("cpu"))
        assert src.is_valid() is False
        break


def _install_fake_vllm_reload(monkeypatch, plan_factory, active_flag):
    class _FakeParamMeta:
        def __init__(self, name, dtype, shape):
            self.name = name
            self.dtype = dtype
            self.shape = shape

    fake_reload = types.ModuleType("vllm.model_executor.model_loader.reload")
    fake_reload.check_plannable = lambda m: None
    fake_reload.plan_loads = lambda m, metas: plan_factory(m, metas)
    fake_direct = types.ModuleType("vllm.model_executor.model_loader.reload.direct")
    fake_direct.direct_reload_active = lambda m: active_flag["active"]
    fake_wt_base = types.ModuleType("vllm.distributed.weight_transfer.base")
    fake_wt_base.ParamMeta = _FakeParamMeta

    for mod_name, mod in {
        "vllm": types.ModuleType("vllm"),
        "vllm.distributed": types.ModuleType("vllm.distributed"),
        "vllm.distributed.weight_transfer": types.ModuleType("vllm.distributed.weight_transfer"),
        "vllm.distributed.weight_transfer.base": fake_wt_base,
        "vllm.model_executor": types.ModuleType("vllm.model_executor"),
        "vllm.model_executor.model_loader": types.ModuleType("vllm.model_executor.model_loader"),
        "vllm.model_executor.model_loader.reload": fake_reload,
        "vllm.model_executor.model_loader.reload.direct": fake_direct,
    }.items():
        monkeypatch.setitem(sys.modules, mod_name, mod)
    sys.modules["vllm.model_executor.model_loader"].reload = fake_reload


def test_plan_loads_source_refresh_rebinds_moved_storage_and_offsets(monkeypatch):
    """PlanLoadsSource.refresh() atomically rebinds moved storages (including nonzero offsets,
    buffers, tied aliases, cross-dtype views, and shared-storage [A|B] splits), drops the native
    LoadPlan to avoid pinning old storages, and rejects layout changes or ambiguous/unbound views."""
    import gc
    import weakref

    from verl.workers.rollout.vllm.utils import box_source as bs_mod

    active = {"active": True}
    plan_ref: list[weakref.ref] = []

    model = nn.Module()
    model.register_parameter("w13_weight", nn.Parameter(torch.zeros((2, 8, 6), dtype=torch.bfloat16)))
    # Shared storage [A | B] where vLLM bake.py labels B's write with anchor "a".
    shared_raw = torch.zeros(24, dtype=torch.bfloat16)
    model.register_parameter("a", nn.Parameter(shared_raw[:12].view(2, 6)))
    model.register_parameter("b", nn.Parameter(shared_raw[12:].view(2, 6)))
    # Tied parameter alias + persistent buffer + cross-dtype (int32 storage viewed as uint8).
    tied = nn.Parameter(torch.zeros((4, 4), dtype=torch.bfloat16))
    model.register_parameter("embed", tied)
    model.register_parameter("lm_head", tied)
    model.register_buffer("scale_buf", torch.zeros((4,), dtype=torch.float32), persistent=True)
    model.register_parameter("packed_i32", nn.Parameter(torch.zeros((2, 4), dtype=torch.int32), requires_grad=False))

    class _FakeLoadPlan:
        def __init__(self, m):
            self.dests = {
                "e0.gate": [(((0, 4), (0, 6)), m.w13_weight[0, :4, :])],
                "e1.up": [(((0, 4), (0, 6)), m.w13_weight[1, 4:, :])],
                "b_key": [(((0, 2), (0, 6)), m.b)],
                "embed": [(((0, 4), (0, 4)), m.embed)],
                "scale": [(((0, 4),), m.scale_buf)],
                "packed": [(((0, 2), (0, 16)), m.packed_i32.view(torch.uint8))],
            }
            self.entries = {
                # Deliberately label b_key's write with anchor "a" (matching vLLM bake.py:66).
                "b_key": types.SimpleNamespace(writes=(types.SimpleNamespace(module="", tensor="a"),)),
            }

        def get_boxes(self, name):
            return tuple(box for box, _ in self.dests[name])

        def get_dest(self, name):
            return list(self.dests[name])

    def _make_plan(m, _metas):
        p = _FakeLoadPlan(m)
        plan_ref.append(weakref.ref(p))
        return p

    _install_fake_vllm_reload(monkeypatch, _make_plan, active)

    shapes = {
        "e0.gate": (4, 6),
        "e1.up": (4, 6),
        "b_key": (2, 6),
        "embed": (4, 4),
        "scale": (4,),
        "packed": (2, 16),
    }
    src = bs_mod.PlanLoadsSource(model, shapes)
    gc.collect()
    assert plan_ref[0]() is None  # Native LoadPlan is not retained (does not pin old storages).
    assert src.targets_version == 0
    assert src.is_valid() is True
    assert src.refresh() is True
    assert src.targets_version == 0

    # 1) Relocate w13_weight (vllm-ascend rectangular NZ MoE PWAL), move b off shared storage,
    #    and relocate persistent buffer + cross-dtype packed param.
    old_w13 = model.w13_weight.data
    old_b = model.b.data
    model.w13_weight.data = torch.zeros((2, 8, 6), dtype=torch.bfloat16)
    model.b.data = torch.zeros((2, 6), dtype=torch.bfloat16)
    model.scale_buf = torch.zeros((4,), dtype=torch.float32)
    model.packed_i32.data = torch.zeros((2, 4), dtype=torch.int32)

    assert src.is_valid() is False  # Pure predicate sees stale views before refresh.
    assert src.targets_version == 0
    assert src.refresh() is True
    assert src.targets_version == 1
    assert src.is_valid() is True
    assert src.refresh() is True
    assert src.targets_version == 1  # No-op refresh does not bump version.

    src.plans["e0.gate"].targets[0].dst.fill_(3.0)
    src.plans["e1.up"].targets[0].dst.fill_(7.0)
    src.plans["b_key"].targets[0].dst.fill_(5.0)
    src.plans["scale"].targets[0].dst.fill_(2.5)
    src.plans["packed"].targets[0].dst.fill_(0x12)

    assert torch.equal(model.w13_weight[0, :4, :], torch.full((4, 6), 3.0, dtype=torch.bfloat16))
    assert torch.equal(model.w13_weight[1, 4:, :], torch.full((4, 6), 7.0, dtype=torch.bfloat16))
    assert torch.equal(old_w13, torch.zeros_like(old_w13))  # Old storage untouched.
    assert torch.equal(model.b, torch.full((2, 6), 5.0, dtype=torch.bfloat16))
    assert torch.equal(model.a, torch.zeros((2, 6), dtype=torch.bfloat16))  # Anchor "a" untouched.
    assert torch.equal(old_b, torch.zeros_like(old_b))
    assert torch.equal(model.scale_buf, torch.full((4,), 2.5, dtype=torch.float32))
    assert torch.equal(model.packed_i32.view(torch.uint8), torch.full((2, 16), 0x12, dtype=torch.uint8))

    # 2) Relocate into a fused buffer with nonzero storage_offset and verify surrounding sentinels.
    fused = torch.full((16 + 2 * 8 * 6 + 16,), -1.0, dtype=torch.bfloat16)
    model.w13_weight.data = fused[16 : 16 + 2 * 8 * 6].view(2, 8, 6)
    assert src.refresh() is True
    assert src.targets_version == 2
    src.plans["e0.gate"].targets[0].dst.fill_(9.0)
    assert torch.equal(model.w13_weight[0, :4, :], torch.full((4, 6), 9.0, dtype=torch.bfloat16))
    assert torch.equal(fused[:16], torch.full((16,), -1.0, dtype=torch.bfloat16))
    assert torch.equal(fused[-16:], torch.full((16,), -1.0, dtype=torch.bfloat16))

    # 3) Relocation that introduces partial overlap between previously independent owners must
    #    invalidate atomically (matching vLLM reload/plan.py _overlaps()) without mutating state.
    prev_b_target = src.plans["b_key"].targets[0]
    prev_embed_target = src.plans["embed"].targets[0]
    prev_sigs = dict(src._param_sigs)
    partial_overlap = torch.zeros(24, dtype=torch.bfloat16)
    model.b.data = partial_overlap[:12].view(2, 6)
    model.embed.data = partial_overlap[8:24].view(4, 4)  # Overlaps elements [8, 12) with b.
    assert src.refresh() is False
    assert src.targets_version == 2
    assert src.plans["b_key"].targets[0] is prev_b_target
    assert src.plans["embed"].targets[0] is prev_embed_target
    assert src._param_sigs == prev_sigs

    # Disjoint fused-buffer slices for b and embed on the same storage remain valid.
    disjoint_fused = torch.zeros(28, dtype=torch.bfloat16)
    model.b.data = disjoint_fused[:12].view(2, 6)
    model.embed.data = disjoint_fused[12:28].view(4, 4)
    assert src.refresh() is True
    assert src.targets_version == 3

    # 4) Layout change or inactive direct reload invalidates atomically without bumping version.
    prev_target = src.plans["e0.gate"].targets[0]
    model.w13_weight.data = torch.zeros((2, 6, 8), dtype=torch.bfloat16)
    assert src.refresh() is False
    assert src.targets_version == 3
    assert src.plans["e0.gate"].targets[0] is prev_target

    model.w13_weight.data = fused[16 : 16 + 2 * 8 * 6].view(2, 8, 6)
    active["active"] = False
    assert src.refresh() is False
    active["active"] = True

    # 5) Unbound destination tensor and ambiguous overlapping owners must not stay refreshable.
    standalone = torch.zeros((2, 2), dtype=torch.bfloat16)
    unbound_model = nn.Module()
    _install_fake_vllm_reload(
        monkeypatch,
        lambda m, _: types.SimpleNamespace(
            get_boxes=lambda n: (((0, 2), (0, 2)),),
            get_dest=lambda n: [(((0, 2), (0, 2)), standalone)],
        ),
        active,
    )
    unbound_src = bs_mod.PlanLoadsSource(unbound_model, {"x": (2, 2)})
    assert unbound_src.is_valid() is False
    assert unbound_src.refresh() is False

    overlap_raw = torch.zeros(16, dtype=torch.bfloat16)
    overlap_model = nn.Module()
    overlap_model.register_parameter("p0", nn.Parameter(overlap_raw[:16].view(4, 4)))
    overlap_model.register_parameter("p1", nn.Parameter(overlap_raw[8:16].view(2, 4)))
    _install_fake_vllm_reload(
        monkeypatch,
        lambda m, _: types.SimpleNamespace(
            get_boxes=lambda n: (((0, 2), (0, 4)),),
            get_dest=lambda n: [(((0, 2), (0, 4)), m.p1)],
        ),
        active,
    )
    overlap_src = bs_mod.PlanLoadsSource(overlap_model, {"y": (2, 4)})
    assert overlap_src.is_valid() is False
    assert overlap_src.refresh() is False


def test_puller_compiled_install_plans_recompile_on_targets_version_bump(monkeypatch):
    """StreamPuller._compile_install_plans must recompile when BoxSource.targets_version bumps
    while keeping ReadBatches cached, preventing stale-storage writes and stale coalescing."""
    from verl.checkpoint_engine.sharded_p2p.puller import StreamPuller
    from verl.checkpoint_engine.sharded_p2p.receiver import ShardedP2PWeightReceiver
    from verl.workers.rollout.vllm.utils import box_source as bs_mod

    active = {"active": True}
    # Use 8x16 BF16 (256B = DEFAULT_ALIGN) so adjacent slices coalesce into 1 fast_copy.
    shared = torch.zeros(2 * 8 * 16, dtype=torch.bfloat16)
    model = nn.Module()
    model.register_parameter("e0", nn.Parameter(shared[: 8 * 16].view(8, 16)))
    model.register_parameter("e1", nn.Parameter(shared[8 * 16 :].view(8, 16)))

    class _FakePlan:
        def get_boxes(self, name):
            return (((0, 8), (0, 16)),)

        def get_dest(self, name):
            return [(((0, 8), (0, 16)), getattr(model, name))]

    _install_fake_vllm_reload(monkeypatch, lambda m, _: _FakePlan(), active)
    src = bs_mod.PlanLoadsSource(model, {"e0": (8, 16), "e1": (8, 16)})

    metas = [
        HFShardMeta("e0", (8, 16), torch.bfloat16, (0, 0), (8, 16)),
        HFShardMeta("e1", (8, 16), torch.bfloat16, (0, 0), (8, 16)),
    ]
    layout = build_slab_layout(metas, mode="canonical", align=256)

    puller = StreamPuller(bucket_size=1 << 20, device="cpu", p2p_backend="auto")
    puller._window_layouts = [(0, (layout,))]

    def _run_round(val_e0: float, val_e1: float):
        slab = _pack(
            layout,
            {
                ("e0", (0, 0)): torch.full((8, 16), val_e0, dtype=torch.bfloat16),
                ("e1", (0, 0)): torch.full((8, 16), val_e1, dtype=torch.bfloat16),
            },
        )
        batches = puller._compile_batches(src, deterministic_order=False)
        batch = batches[0][0]
        recv_buf = torch.zeros(batch.total_bytes, dtype=torch.uint8)
        for plan in batch.plans:
            for dst_off, src_off, nbytes in plan.ranges:
                recv_buf[dst_off : dst_off + nbytes].copy_(slab[src_off : src_off + nbytes])
        installer = WeightInstaller(src, device="cpu", on_fallback=lambda _: None)
        install_plans = puller._compile_install_plans(installer, src, batches)
        assert install_plans is not None
        installer.install_compiled_batch(recv_buf, install_plans[0][0], synchronize=True)
        installer.finish()
        return batches, install_plans

    # Round 1: initial contiguous storage coalesces e0+e1 into 1 fast_copy and gets payload A.
    old_shared = shared
    batches1, plans1 = _run_round(1.0, 2.0)
    assert len(plans1[0][0].fast_copies) == 1
    assert torch.equal(model.e0, torch.full((8, 16), 1.0, dtype=torch.bfloat16))
    assert torch.equal(model.e1, torch.full((8, 16), 2.0, dtype=torch.bfloat16))

    # Round 2: relocate onto new contiguous storage -> ReadBatches reused, install plans recompiled.
    shared2 = torch.zeros(2 * 8 * 16, dtype=torch.bfloat16)
    model.e0.data = shared2[: 8 * 16].view(8, 16)
    model.e1.data = shared2[8 * 16 :].view(8, 16)
    assert src.refresh() is True
    assert src.targets_version == 1
    batches2, plans2 = _run_round(3.0, 4.0)
    assert batches2 is batches1
    assert plans2 is not plans1
    assert len(plans2[0][0].fast_copies) == 1
    assert torch.equal(model.e0, torch.full((8, 16), 3.0, dtype=torch.bfloat16))
    assert torch.equal(model.e1, torch.full((8, 16), 4.0, dtype=torch.bfloat16))
    # Old storage still holds payload A (proves no stale-storage write).
    assert torch.equal(old_shared[: 8 * 16].view(8, 16), torch.full((8, 16), 1.0, dtype=torch.bfloat16))
    assert torch.equal(old_shared[8 * 16 :].view(8, 16), torch.full((8, 16), 2.0, dtype=torch.bfloat16))

    # Round 3: unchanged storage -> both ReadBatches and install plans reused.
    assert src.refresh() is True
    assert src.targets_version == 1
    batches3, plans3 = _run_round(5.0, 6.0)
    assert batches3 is batches1
    assert plans3 is plans2
    assert torch.equal(model.e0, torch.full((8, 16), 5.0, dtype=torch.bfloat16))
    assert torch.equal(model.e1, torch.full((8, 16), 6.0, dtype=torch.bfloat16))

    # Round 4: split e0 and e1 onto separate storages -> coalescing recomputes to 2 fast_copies.
    model.e0.data = torch.zeros((8, 16), dtype=torch.bfloat16)
    model.e1.data = torch.zeros((8, 16), dtype=torch.bfloat16)
    assert src.refresh() is True
    assert src.targets_version == 2
    batches4, plans4 = _run_round(7.0, 8.0)
    assert batches4 is batches1
    assert plans4 is not plans3
    assert len(plans4[0][0].fast_copies) == 2
    assert torch.equal(model.e0, torch.full((8, 16), 7.0, dtype=torch.bfloat16))
    assert torch.equal(model.e1, torch.full((8, 16), 8.0, dtype=torch.bfloat16))
    assert torch.equal(shared2[: 8 * 16].view(8, 16), torch.full((8, 16), 5.0, dtype=torch.bfloat16))

    # Verify ShardedP2PWeightReceiver.apply() calls refresh() instead of rebuilding on relocation.
    make_calls = 0
    invalidate_calls = 0

    class _StubPuller:
        def tensor_metas(self):
            return {"e0": ((8, 16), torch.bfloat16), "e1": ((8, 16), torch.bfloat16)}

        def invalidate_compiled_batches(self):
            nonlocal invalidate_calls
            invalidate_calls += 1

        async def pull_stream(self, *, session_id, installer, box_source):
            return {"version": box_source.targets_version}

    receiver = ShardedP2PWeightReceiver()
    receiver._puller = _StubPuller()

    def _make_source(shapes, dtypes, prefer):
        nonlocal make_calls
        make_calls += 1
        return bs_mod.PlanLoadsSource(model, shapes, dtypes=dtypes)

    try:
        m1 = receiver.apply(device="cpu", on_fallback=lambda _: None, make_box_source=_make_source)
        assert make_calls == 1 and invalidate_calls == 1 and m1["version"] == 0

        # Relocate storage: receiver refreshes in place without rebuilding source or read batches!
        model.e0.data = torch.zeros((8, 16), dtype=torch.bfloat16)
        m2 = receiver.apply(device="cpu", on_fallback=lambda _: None, make_box_source=_make_source)
        assert make_calls == 1 and invalidate_calls == 1 and m2["version"] == 1

        # Genuine shape change: receiver rebuilds source and invalidates read batches.
        model.e0.data = torch.zeros((16, 8), dtype=torch.bfloat16)
        m3 = receiver.apply(device="cpu", on_fallback=lambda _: None, make_box_source=_make_source)
        assert make_calls == 2 and invalidate_calls == 2 and m3["version"] == 0
    finally:
        if receiver._loop is not None and not receiver._loop.is_closed():
            receiver._loop.close()


def test_installer_singleton_transpose_whole_no_aliasing_and_1byte_copy():
    """Singleton-dim [1, 4] transposed Whole (and 1-byte FP8/E8M0) must never alias the receive ring buffer."""
    from verl.checkpoint_engine.sharded_p2p.layout import Segment
    from verl.checkpoint_engine.sharded_p2p.transport import copy_tensor_bytes

    # 1) Singleton [1, 4] float32 + float8_e8m0fnu transposed Whole segments in the same buffer
    f32_expected = torch.tensor([[1.25, 2.5, 3.75, 5.0]], dtype=torch.float32)
    e8m0_expected = torch.tensor([[127, 128, 129, 130]], dtype=torch.uint8).view(torch.float8_e8m0fnu)
    fp8_expected = torch.arange(16, dtype=torch.uint8).reshape(4, 4).view(torch.float8_e4m3fn)

    buf = torch.zeros(128, dtype=torch.uint8)
    seg_f32 = Segment("scale_f32", (1, 4), torch.float32, (0, 0), (1, 4), start=0, transposed=True)
    seg_e8m0 = Segment("scale_e8m0", (1, 4), torch.float8_e8m0fnu, (0, 0), (1, 4), start=32, transposed=True)
    seg_fp8 = Segment("w_fp8", (4, 4), torch.float8_e4m3fn, (0, 0), (4, 4), start=64, transposed=True)

    copy_tensor_bytes(seg_f32.view(buf), f32_expected.transpose(-1, -2))
    copy_tensor_bytes(seg_e8m0.view(buf), e8m0_expected.transpose(-1, -2))
    copy_tensor_bytes(seg_fp8.view(buf), fp8_expected.transpose(-1, -2))

    # Scatter destination for FP8 transposed copy
    dst_fp8 = torch.zeros((4, 4), dtype=torch.float8_e4m3fn)
    bs = BoxSource()
    bs.plans["w_fp8"] = Scatter(targets=(ScatterTarget(box=((0, 0), (4, 4)), dst=dst_fp8),))

    received: dict[str, torch.Tensor] = {}
    installer = WeightInstaller(
        bs,
        device="cpu",
        on_fallback=lambda batch: received.update({k: v for k, v in batch}),
        clone_device_views=False,
    )
    installer.install_segments(buf, [seg_f32, seg_e8m0, seg_fp8], synchronize=True)

    # Clobber the receive ring buffer BEFORE finish() flushes _fallback_batch!
    buf.zero_()
    installer.finish()

    assert torch.equal(received["scale_f32"], f32_expected)
    assert torch.equal(received["scale_e8m0"].view(torch.uint8), e8m0_expected.view(torch.uint8))
    assert torch.equal(dst_fp8.view(torch.uint8), fp8_expected.view(torch.uint8))

    # 2) Non-contiguous strided 1-byte destinations (including transposed stride(-1) != 1 and
    # monkey-patched Tensor.view that materializes contiguous copies, e.g. Ascend MegatronAdaptor)
    # must still write in place to the underlying target storage.
    strided_buf = torch.zeros((4, 8), dtype=torch.float8_e4m3fn)
    copy_tensor_bytes(strided_buf[:, 4:], fp8_expected)
    assert torch.equal(strided_buf.view(torch.uint8)[:, 4:].contiguous(), fp8_expected.view(torch.uint8))

    transposed_buf = torch.zeros((8, 4), dtype=torch.float8_e4m3fn).t()
    copy_tensor_bytes(transposed_buf[:, 4:], fp8_expected)
    assert torch.equal(transposed_buf.t().view(torch.uint8)[4:, :].t().contiguous(), fp8_expected.view(torch.uint8))

    orig_view = torch.Tensor.view
    try:

        def _contiguizing_view(self, *args, **kwargs):
            t = self.contiguous() if not self.is_contiguous() else self
            return orig_view(t, *args, **kwargs)

        torch.Tensor.view = _contiguizing_view
        patched_buf = torch.zeros((4, 8), dtype=torch.float8_e4m3fn)
        copy_tensor_bytes(patched_buf[:, 4:], fp8_expected)
    finally:
        torch.Tensor.view = orig_view
    assert torch.equal(patched_buf.view(torch.uint8)[:, 4:].contiguous(), fp8_expected.view(torch.uint8))


def test_plan_loads_source_normalizes_npu_mxfp4_weight_packed_names(monkeypatch):
    """PlanLoadsSource normalizes ``.weight_packed`` -> ``.weight`` on NPU models with unpacked param names."""
    from verl.workers.rollout.vllm.patch import npu_patch
    from verl.workers.rollout.vllm.utils import box_source as bs_mod

    class _FakeParamMeta:
        def __init__(self, name, dtype, shape):
            self.name = name
            self.dtype = dtype
            self.shape = shape

    seen_meta_names: list[str] = []
    marked_plan_names: list[str] = []
    dst = torch.zeros(4, 4, dtype=torch.uint8)

    class _FakeLoadPlan:
        def get_boxes(self, name):
            return (((0, 4), (0, 4)),) if name == "model.layers.0.mlp.w.weight" else None

        def get_dest(self, name):
            return [(((0, 4), (0, 4)), dst)] if name == "model.layers.0.mlp.w.weight" else []

        def mark_loaded(self, names):
            marked_plan_names.extend(names)

    def _plan_loads(model, metas):
        seen_meta_names.extend(m.name for m in metas)
        return _FakeLoadPlan()

    fake_reload = types.ModuleType("vllm.model_executor.model_loader.reload")
    fake_reload.check_plannable = lambda model: None
    fake_reload.plan_loads = _plan_loads

    fake_direct = types.ModuleType("vllm.model_executor.model_loader.reload.direct")
    fake_direct.direct_reload_active = lambda model: True

    fake_wt_base = types.ModuleType("vllm.distributed.weight_transfer.base")
    fake_wt_base.ParamMeta = _FakeParamMeta

    for mod_name, mod in {
        "vllm": types.ModuleType("vllm"),
        "vllm.distributed": types.ModuleType("vllm.distributed"),
        "vllm.distributed.weight_transfer": types.ModuleType("vllm.distributed.weight_transfer"),
        "vllm.distributed.weight_transfer.base": fake_wt_base,
        "vllm.model_executor": types.ModuleType("vllm.model_executor"),
        "vllm.model_executor.model_loader": types.ModuleType("vllm.model_executor.model_loader"),
        "vllm.model_executor.model_loader.reload": fake_reload,
        "vllm.model_executor.model_loader.reload.direct": fake_direct,
    }.items():
        monkeypatch.setitem(sys.modules, mod_name, mod)
    sys.modules["vllm.model_executor.model_loader"].reload = fake_reload
    monkeypatch.setattr(npu_patch, "is_torch_npu_available", lambda check_device=False: True)

    class _UnpackedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(4, 4, dtype=torch.uint8), requires_grad=False)

    model = _UnpackedModel()
    src = bs_mod.PlanLoadsSource(
        model,
        {
            "model.layers.0.mlp.w.weight_packed": (4, 4),
            "model.layers.0.mlp.unowned.weight_packed": (4, 4),
        },
        dtypes={"model.layers.0.mlp.w.weight_packed": torch.uint8},
    )
    assert seen_meta_names == [
        "model.layers.0.mlp.w.weight",
        "model.layers.0.mlp.unowned.weight",
    ]
    assert isinstance(src.plans["model.layers.0.mlp.w.weight_packed"], Scatter)
    assert src.plans["model.layers.0.mlp.unowned.weight_packed"] == SKIP_ACTION

    src.mark_loaded(["model.layers.0.mlp.w.weight_packed"])
    assert marked_plan_names == ["model.layers.0.mlp.w.weight"]


def test_ownership_filter_box_source_and_explicit_prefer_guards():
    """OwnershipFilterBoxSource skips unowned PP/EP keys (weights+scales), keeps vision/buffers, and guards prefer."""
    from verl.workers.rollout.vllm.utils import box_source as bs_mod

    class _FakeMoE(nn.Module):
        def __init__(self, emap: list[int]):
            super().__init__()
            self.expert_map_manager = types.SimpleNamespace(expert_map=torch.tensor(emap, dtype=torch.int32))

    class _FakeLayer(nn.Module):
        def __init__(self, emap: list[int]):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.experts = _FakeMoE(emap)

    class _FakeDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.start_layer = 2
            self.end_layer = 4
            l0 = nn.Module()
            l0.rotary = nn.Module()
            l0.rotary.register_buffer("inv_freq", torch.zeros(4))
            self.layers = nn.ModuleDict({"0": l0, "2": _FakeLayer([0, 1, -1, -1]), "3": _FakeLayer([-1, -1, 0, 1])})

    class _FakeVLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _FakeDecoder()

    model = _FakeVLM()
    shapes = {
        "model.embed_tokens.weight": (8, 8),
        "model.layers.0.self_attn.q_proj.weight": (8, 8),
        "model.layers.0.self_attn.q_proj.weight_scale": (1, 1),
        "model.layers.0.rotary.inv_freq": (4,),
        "model.layers.2.mlp.experts.0.gate_proj.weight": (8, 8),
        "model.layers.2.mlp.experts.0.gate_proj.weight_scale": (8, 1),
        "model.layers.2.mlp.experts.2.gate_proj.weight": (8, 8),
        "model.layers.2.mlp.experts.2.gate_proj.weight_scale": (8, 1),
        "model.layers.3.mlp.experts.1.down_proj.weight": (8, 8),
        "model.layers.3.mlp.experts.3.down_proj.weight": (8, 8),
        # Vision encoder layers must NEVER be dropped by decoder PP layer_range.
        "visual.blocks.0.attn.qkv.weight": (8, 8),
        "vision_tower.encoder.layers.0.self_attn.q_proj.weight": (8, 8),
    }
    quant_pp_ep_cfg = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(
            enable_eplb=False,
            pipeline_parallel_size=2,
            enable_expert_parallel=True,
        ),
        speculative_config=None,
        quant_config=object(),
        lora_config=None,
        model_config=types.SimpleNamespace(hf_config=types.SimpleNamespace(model_type="qwen3_vl")),
    )

    src = bs_mod.select_box_source(model, shapes, quant_pp_ep_cfg)
    assert isinstance(src, bs_mod.OwnershipFilterBoxSource)
    assert src.plans["model.layers.0.self_attn.q_proj.weight"] == SKIP_ACTION
    assert src.plans["model.layers.0.self_attn.q_proj.weight_scale"] == SKIP_ACTION
    assert "model.layers.0.rotary.inv_freq" not in src.plans  # buffer never skipped
    assert "model.layers.2.mlp.experts.0.gate_proj.weight" not in src.plans
    assert "model.layers.2.mlp.experts.0.gate_proj.weight_scale" not in src.plans
    assert src.plans["model.layers.2.mlp.experts.2.gate_proj.weight"] == SKIP_ACTION
    assert src.plans["model.layers.2.mlp.experts.2.gate_proj.weight_scale"] == SKIP_ACTION
    assert src.plans["model.layers.3.mlp.experts.1.down_proj.weight"] == SKIP_ACTION
    assert "model.layers.3.mlp.experts.3.down_proj.weight" not in src.plans
    assert "visual.blocks.0.attn.qkv.weight" not in src.plans
    assert "vision_tower.encoder.layers.0.self_attn.q_proj.weight" not in src.plans

    # Explicit prefer="rank_local_bake" on quantized/PP>1 model is guarded and falls back to BoxSource().
    guarded = bs_mod.select_box_source(model, shapes, quant_pp_ep_cfg, prefer="rank_local_bake")
    assert type(guarded) is BoxSource
    # Explicit prefer="none" stays unfiltered even under PP/EP.
    unfiltered = bs_mod.select_box_source(model, shapes, quant_pp_ep_cfg, prefer="none")
    assert type(unfiltered) is BoxSource and not unfiltered.plans
    # EPLB disables OwnershipFilterBoxSource safely.
    quant_pp_ep_cfg.parallel_config.enable_eplb = True
    eplb_src = bs_mod.select_box_source(model, shapes, quant_pp_ep_cfg, prefer="ownership")
    assert type(eplb_src) is BoxSource
