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
"""CPU unit tests for unified HFShardSource, hf_moe, and ShardSpec quantization / Megatron export."""

from __future__ import annotations

import pytest
import torch

from verl.workers.engine.hf_shard import (
    HFShardMeta,
    ShardSpecHFShardSource,
    dense_box,
)
from verl.workers.engine.spec import BlockPlacement, IndexedPlacement, ShardSpec, index_runs_1d
from verl.workers.utils.hf_moe import expand_fused_moe_entry

# ---------------------------------------------------------------------------
# hf_moe tests
# ---------------------------------------------------------------------------


def test_expand_fused_moe_entry_gate_up_and_down():
    gu = expand_fused_moe_entry("model.layers.0.mlp.experts.gate_up_proj", (2, 8, 4), torch.bfloat16)
    assert len(gu) == 4
    assert [e.name for e in gu] == [
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.1.gate_proj.weight",
        "model.layers.0.mlp.experts.1.up_proj.weight",
    ]
    assert [e.shape for e in gu] == [(4, 4)] * 4
    assert [e.src_elem_offset for e in gu] == [0, 16, 32, 48]

    dn = expand_fused_moe_entry("model.layers.0.mlp.experts.down_proj", (2, 4, 6), torch.bfloat16)
    assert [e.name for e in dn] == [
        "model.layers.0.mlp.experts.0.down_proj.weight",
        "model.layers.0.mlp.experts.1.down_proj.weight",
    ]
    assert [e.src_elem_offset for e in dn] == [0, 24]

    # gpt_oss preserves 3-D stacked tensor verbatim
    gpt = expand_fused_moe_entry(
        "model.layers.0.mlp.experts.gate_up_proj", (2, 4, 8), torch.bfloat16, model_type="gpt_oss"
    )
    assert len(gpt) == 1 and gpt[0].name == "model.layers.0.mlp.experts.gate_up_proj" and gpt[0].shape == (2, 4, 8)


# ---------------------------------------------------------------------------
# dense_box tests
# ---------------------------------------------------------------------------


def test_dense_box_cases():
    # 0-D scalar
    assert dense_box(torch.tensor([0]), ()) == ((), ())
    assert dense_box(torch.tensor([1]), ()) is None

    # 1-D slice
    assert dense_box(torch.arange(3, 8), (16,)) == ((3,), (5,))
    assert dense_box(torch.tensor([0, 2, 4]), (16,)) is None

    # 2-D row cut (single contiguous range)
    grid = torch.arange(24).reshape(6, 4)
    assert dense_box(grid[2:5, :].reshape(-1), (6, 4)) == ((2, 0), (3, 4))

    # 2-D column cut (multi-run rectangular)
    assert dense_box(grid[:, 1:3].reshape(-1), (6, 4)) == ((0, 1), (6, 2))

    # 2-D sub-block
    assert dense_box(grid[1:4, 1:4].reshape(-1), (6, 4)) == ((1, 1), (3, 3))

    # 3-D expert sub-box
    cube = torch.arange(2 * 4 * 6).reshape(2, 4, 6)
    assert dense_box(cube[1:2, 1:3, 2:5].reshape(-1), (2, 4, 6)) == ((1, 1, 2), (1, 2, 3))

    # Non-rectangular / out-of-order / empty
    assert dense_box(torch.empty(0, dtype=torch.int64), (6, 4)) is None
    assert dense_box(grid[:, 1:3].reshape(-1).flip(0), (6, 4)) is None
    assert dense_box(torch.tensor([0, 1, 2, 4, 5]), (6, 4)) is None


# ---------------------------------------------------------------------------
# ShardSpecHFShardSource tests
# ---------------------------------------------------------------------------


class _FakeSpecEngine:
    def __init__(self, items):
        self.items = items
        self.calls: list[bool] = []

    def get_per_tensor_param_shard(self, meta_only: bool = False):
        self.calls.append(meta_only)

        def _gen():
            for name, tensor, spec in self.items:
                if meta_only:
                    yield name, torch.empty((tensor.numel(),), dtype=tensor.dtype, device="meta"), spec
                else:
                    yield name, tensor.reshape(-1), spec

        return _gen(), None


def test_shardspec_identity_and_block_placement():
    full_w = torch.arange(24, dtype=torch.bfloat16).reshape(6, 4)
    full_b = torch.arange(4, dtype=torch.float32)

    # Simulate 2 ranks with uneven dim-0 split + non-contributing replica
    rank0_items = [
        ("w", full_w[:4].clone(), ShardSpec((6, 4), place=BlockPlacement((4, 4), (0, 0), (6, 4)))),
        ("b", full_b.clone(), ShardSpec((4,), place=0, contributes=True)),
        (
            "empty_tail",
            torch.empty(0, dtype=torch.bfloat16),
            ShardSpec((2, 4), place=BlockPlacement((0, 4), (2, 0), (2, 4))),
        ),
    ]
    rank1_items = [
        ("w", full_w[4:].clone(), ShardSpec((6, 4), place=BlockPlacement((2, 4), (4, 0), (6, 4)))),
        ("b", full_b.clone(), ShardSpec((4,), place=0, contributes=False)),
        (
            "empty_tail",
            torch.empty(0, dtype=torch.bfloat16),
            ShardSpec((2, 4), place=BlockPlacement((0, 4), (2, 0), (2, 4))),
        ),
    ]

    e0, e1 = _FakeSpecEngine(rank0_items), _FakeSpecEngine(rank1_items)
    s0, s1 = ShardSpecHFShardSource(e0), ShardSpecHFShardSource(e1)

    g0, g1 = s0.plan(), s1.plan()
    assert e0.calls == [True] and e1.calls == [True]
    # Active-only plan(): empty non-collective groups (empty_tail, and non-contributing b on rank 1) are omitted.
    assert [g.src_name for g in g0] == ["w", "b"]
    assert [g.src_name for g in g1] == ["w"]
    assert len(g0[0].metas) == 1 and g0[0].metas[0].offset == (0, 0) and g0[0].metas[0].local_shape == (4, 4)
    assert len(g0[1].metas) == 1 and g0[1].metas[0].dtype == torch.bfloat16

    # Reconstruct full tensors from both ranks
    recon = {"w": torch.zeros_like(full_w), "b": torch.zeros(4, dtype=torch.bfloat16)}
    for src in (s0, s1):
        for name, view, meta in src.iter_shards():
            slices = tuple(slice(o, o + s) for o, s in zip(meta.offset, meta.local_shape, strict=True))
            recon[name][slices] = view
    assert torch.equal(recon["w"], full_w)
    assert torch.equal(recon["b"], full_b.to(torch.bfloat16))


def test_shardspec_row_slots_and_dim0_converter():
    # Profile 2: hf_slots (TorchTitan-style stacked experts)
    stack = torch.arange(2 * 3 * 4, dtype=torch.bfloat16).reshape(2, 3, 4)
    slots = [("e.0.w", (3, 4)), ("e.1.w", (3, 4)), ("e.2.w", (3, 4)), ("e.3.w", (3, 4))]
    slot_spec = ShardSpec(
        full_shape=(4, 3, 4),
        place=BlockPlacement((2, 3, 2), (2, 0, 2), (4, 3, 4)),
        hf_slots=slots,
    )

    # Profile 3a: transformers-v5 stacked fast path (kept stacked 3-D)
    v5_gu = torch.arange(2 * 6 * 4, dtype=torch.bfloat16).reshape(2, 6, 4)
    v5_spec = ShardSpec(
        full_shape=(4, 6, 4),
        place=BlockPlacement((2, 6, 4), (2, 0, 0), (4, 6, 4)),
        to_hf_chunk=lambda start, seg: [],  # fast path bypasses per-expert split
        hf_slots=[("x", (3, 4))] * 8,
    )

    # Profile 3b: general dim-0 converter (per-expert output)
    conv_raw = torch.arange(2 * 4 * 2, dtype=torch.bfloat16).reshape(2, 4, 2)

    def _conv(start: int, seg: torch.Tensor):
        out = []
        for i in range(seg.shape[0]):
            g, u = seg[i].chunk(2, dim=0)
            out.append((f"layer.0.exp.{start + i}.gate", g))
            out.append((f"layer.0.exp.{start + i}.up", u))
        return out

    conv_slots = [(f"layer.0.exp.{e}.{p}", (2, 2)) for e in range(4) for p in ("gate", "up")]
    conv_spec = ShardSpec(
        full_shape=(4, 4, 2),
        place=BlockPlacement((2, 4, 2), (2, 0, 0), (4, 4, 2)),
        to_hf_chunk=_conv,
        hf_slots=conv_slots,
    )

    engine = _FakeSpecEngine(
        [
            ("tt_stack", stack[:, :, 2:].contiguous(), slot_spec),
            ("model.layers.0.mlp.experts.gate_up_proj", v5_gu, v5_spec),
            ("custom.experts.w", conv_raw, conv_spec),
        ]
    )
    src = ShardSpecHFShardSource(engine)
    groups = src.plan()
    assert [m.name for m in groups[0].metas] == ["e.2.w", "e.3.w"]
    assert all(m.offset == (0, 2) and m.local_shape == (3, 2) for m in groups[0].metas)
    assert [m.name for m in groups[1].metas] == ["model.layers.0.mlp.experts.gate_up_proj"]
    assert groups[1].metas[0].offset == (2, 0, 0) and groups[1].metas[0].local_shape == (2, 6, 4)
    assert [m.name for m in groups[2].metas] == [
        "layer.0.exp.2.gate",
        "layer.0.exp.2.up",
        "layer.0.exp.3.gate",
        "layer.0.exp.3.up",
    ]

    emitted = list(src.iter_shards())
    assert [n for n, _, _ in emitted] == [m.name for g in groups for m in g.metas]
    for (n, v, m), planned in zip(emitted, [m for g in groups for m in g.metas], strict=True):
        assert n == planned.name and tuple(v.shape) == planned.local_shape and m == planned


def test_shardspec_preserves_fp32_when_cast_disabled():
    scale = torch.tensor([1.5, 2.5], dtype=torch.float32)
    engine = _FakeSpecEngine([("layer.0.weight_scale", scale, ShardSpec((2,), place=0))])
    src = ShardSpecHFShardSource(engine, cast_fp32_to=None)
    groups = src.plan()
    assert groups[0].metas[0].dtype == torch.float32
    _, view, meta = next(src.iter_shards())
    assert view.dtype == torch.float32 and meta.dtype == torch.float32


# ---------------------------------------------------------------------------
# Unified Megatron IndexedPlacement + quantization tests on ShardSpecHFShardSource
# ---------------------------------------------------------------------------


class _FakeUnifiedMegatronEngine:
    """Fake unified Megatron exporter emitting ``ShardSpec`` with ``IndexedPlacement`` / ``BlockPlacement``."""

    def __init__(self, entries, *, model_type: str | None = None):
        # entries: list of (name, full_shape, idx, values, collective_before)
        self.entries = entries
        self.calls: list[tuple[bool, bool]] = []
        self._rollout_weight_quantizer = None
        if model_type is not None:
            from types import SimpleNamespace

            self.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))

    def get_per_tensor_param_shard(self, with_indices: bool = True, meta_only: bool = False):
        self.calls.append((with_indices, meta_only))

        def _gen():
            for name, full_shape, idx, values, coll in self.entries:
                runs = index_runs_1d(idx)
                place = IndexedPlacement(
                    full_shape=full_shape,
                    runs=runs,
                    indices=idx if with_indices else None,
                )
                spec = ShardSpec(
                    full_shape=full_shape,
                    place=place,
                    contributes=values.numel() > 0,
                    collective_before=coll,
                )
                out_val = torch.empty((values.numel(),), dtype=values.dtype, device="meta") if meta_only else values
                yield name, out_val, spec

        return _gen(), None


def test_megatron_unified_shard_source_dense_and_replay():
    # 2 HF tensors from a fused Megatron QKV param (column-sliced on rank 0) + 1 empty PP stage tensor
    q = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3)
    k = torch.arange(100, 108, dtype=torch.bfloat16).reshape(4, 2)
    q_grid = torch.arange(24, dtype=torch.int64).reshape(4, 6)
    k_grid = torch.arange(16, dtype=torch.int64).reshape(4, 4)

    q_vals = q.reshape(-1).clone()
    k_vals = k.reshape(-1).clone()
    engine = _FakeUnifiedMegatronEngine(
        [
            ("model.layers.0.self_attn.q_proj.weight", (4, 6), q_grid[:, 0:3].reshape(-1), q_vals, False),
            ("model.layers.0.self_attn.k_proj.weight", (4, 4), k_grid[:, 2:4].reshape(-1), k_vals, False),
            (
                "model.layers.1.norm.weight",
                (8,),
                torch.empty(0, dtype=torch.int64),
                torch.empty(0, dtype=torch.bfloat16),
                False,
            ),
        ]
    )
    src = ShardSpecHFShardSource(engine)

    groups = src.plan()
    assert engine.calls == [(True, True)]
    # Empty IndexedPlacement on non-owner PP stage is a local no-op (omitted from active-only plan()).
    assert [g.src_name for g in groups] == [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
    ]
    assert groups[0].metas == (
        HFShardMeta("model.layers.0.self_attn.q_proj.weight", (4, 6), torch.bfloat16, (0, 0), (4, 3)),
    )
    assert groups[1].metas == (
        HFShardMeta("model.layers.0.self_attn.k_proj.weight", (4, 4), torch.bfloat16, (0, 2), (4, 2)),
    )

    # Steady-state replay uses with_indices=False, meta_only=False and reflects mutated values
    out1 = list(src.iter_shards())
    assert engine.calls == [(True, True), (False, False)]
    assert torch.equal(out1[0][1], q)
    assert torch.equal(out1[1][1], k)

    q_vals.add_(5)
    k_vals.add_(5)
    out2 = list(src.iter_shards())
    assert engine.calls == [(True, True), (False, False), (False, False)]
    assert torch.equal(out2[0][1], q + 5)
    assert torch.equal(out2[1][1], k + 5)

    # force_replan=True clears cache and re-runs cold meta_only discovery
    src.plan(force_replan=True)
    assert engine.calls[-1] == (True, True)


def test_megatron_unified_shard_source_fallback_non_rectangular():
    # Permuted/non-rectangular indices trigger gather fallback (single-rank pg=None)
    full = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    perm = torch.tensor([5, 0, 3, 2, 4, 1], dtype=torch.int64)
    vals = full.reshape(-1)[perm].clone()
    engine = _FakeUnifiedMegatronEngine([("model.embed_tokens.weight", (2, 3), perm, vals, False)])
    src = ShardSpecHFShardSource(engine)
    groups = src.plan()
    assert groups[0].collective is True
    assert groups[0].metas[0].is_full

    name, tensor, meta = next(src.iter_shards())
    assert name == "model.embed_tokens.weight"
    assert meta.offset == (0, 0) and meta.local_shape == (2, 3)
    assert torch.equal(tensor, full)


def test_shard_spec_duplicate_group_name_raises():
    spec = ShardSpec(full_shape=(2, 2), place=BlockPlacement((2, 2), (0, 0), (2, 2)), contributes=True)
    t = torch.zeros(4, dtype=torch.bfloat16)
    engine = _FakeSpecEngine([("dup.weight", t, spec), ("dup.weight", t, spec)])
    with pytest.raises(ValueError, match="duplicate export group name"):
        ShardSpecHFShardSource(engine).plan()


def test_shard_spec_v5_stacked_moe_dim1_ep_fsdp_local_no_gather():
    """VeOmni EP+FSDP2 shards gate_up_proj/down_proj on dim 1 (Shard(1)); export must stay 100% local."""
    n_exp, inter, hidden = 4, 6, 8
    full_gu = torch.arange(n_exp * 2 * inter * hidden, dtype=torch.bfloat16).reshape(n_exp, 2 * inter, hidden)
    full_dn = torch.arange(n_exp * hidden * inter, dtype=torch.bfloat16).reshape(n_exp, hidden, inter)

    gu_name = "model.layers.3.mlp.experts.gate_up_proj"
    dn_name = "model.layers.3.mlp.experts.down_proj"
    gu_slots = []
    for e in range(n_exp):
        gu_slots.append((f"model.layers.3.mlp.experts.{e}.gate_proj.weight", (inter, hidden)))
        gu_slots.append((f"model.layers.3.mlp.experts.{e}.up_proj.weight", (inter, hidden)))

    def _boom_converter(*args, **kwargs):
        raise AssertionError("v5 stacked MoE must not invoke to_hf_chunk or collective _gather_full")

    reconstructed_gu: dict[str, torch.Tensor] = {}
    reconstructed_dn = torch.zeros_like(full_dn)
    for (r0, r1), (h0, h1) in [((0, 3), (0, 2)), ((3, 9), (2, 5)), ((9, 12), (5, 8))]:
        gu_local = full_gu[2:4, r0:r1, :].contiguous()
        dn_local = full_dn[2:4, h0:h1, :].contiguous()
        gu_spec = ShardSpec(
            full_shape=(n_exp, 2 * inter, hidden),
            place=BlockPlacement(
                local_shape=(2, r1 - r0, hidden), global_offset=(2, r0, 0), full_shape=(n_exp, 2 * inter, hidden)
            ),
            contributes=True,
            to_hf_chunk=_boom_converter,
            hf_slots=gu_slots,
        )
        dn_spec = ShardSpec(
            full_shape=(n_exp, hidden, inter),
            place=BlockPlacement(
                local_shape=(2, h1 - h0, inter), global_offset=(2, h0, 0), full_shape=(n_exp, hidden, inter)
            ),
            contributes=True,
            to_hf_chunk=_boom_converter,
        )
        engine = _FakeSpecEngine([(gu_name, gu_local.reshape(-1), gu_spec), (dn_name, dn_local.reshape(-1), dn_spec)])
        src = ShardSpecHFShardSource(engine)
        groups = src.plan()
        assert all(not g.collective for g in groups), f"unexpected collective gather: {groups}"

        for name, tensor, meta in src.iter_shards():
            if name == dn_name:
                o0, o1, o2 = meta.offset
                s0, s1, s2 = meta.local_shape
                reconstructed_dn[o0 : o0 + s0, o1 : o1 + s1, o2 : o2 + s2] = tensor
            else:
                buf = reconstructed_gu.setdefault(name, torch.zeros(meta.global_shape, dtype=meta.dtype))
                o0, o1 = meta.offset
                s0, s1 = meta.local_shape
                buf[o0 : o0 + s0, o1 : o1 + s1] = tensor

    assert torch.equal(reconstructed_dn[2:4], full_dn[2:4])
    for e in (2, 3):
        assert torch.equal(reconstructed_gu[f"model.layers.3.mlp.experts.{e}.gate_proj.weight"], full_gu[e, :inter, :])
        assert torch.equal(reconstructed_gu[f"model.layers.3.mlp.experts.{e}.up_proj.weight"], full_gu[e, inter:, :])


def test_gpt_oss_preserve_fused_flag_on_shard_spec_and_megatron():
    """gpt_oss 3-D stacked MoE tensors must carry preserve_fused=True so layout/moe leave them fused."""
    from types import SimpleNamespace

    gu_name = "model.layers.0.mlp.experts.gate_up_proj"
    full_gu = torch.arange(2 * 6 * 4, dtype=torch.bfloat16).reshape(2, 6, 4)

    # ShardSpec path
    spec = ShardSpec(
        full_shape=(2, 6, 4),
        place=BlockPlacement(local_shape=(1, 6, 4), global_offset=(0, 0, 0), full_shape=(2, 6, 4)),
        contributes=True,
    )
    fsdp_engine = _FakeSpecEngine([(gu_name, full_gu[0:1].reshape(-1), spec)])
    fsdp_engine.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="gpt_oss"))
    fsdp_src = ShardSpecHFShardSource(fsdp_engine)
    groups = fsdp_src.plan()
    assert groups[0].metas[0].name == gu_name
    assert groups[0].metas[0].preserve_fused is True
    _, _, emitted_meta = next(fsdp_src.iter_shards())
    assert emitted_meta.preserve_fused is True

    # Unified Megatron IndexedPlacement path (even when partial on dim 1, gpt_oss stays fused)
    idx_3d = torch.arange(2 * 6 * 4, dtype=torch.int64).reshape(2, 6, 4)[0:1, 0:3, :].reshape(-1)
    vals = full_gu[0:1, 0:3, :].reshape(-1).clone()
    m_engine = _FakeUnifiedMegatronEngine([(gu_name, (2, 6, 4), idx_3d, vals, False)], model_type="gpt_oss")
    m_src = ShardSpecHFShardSource(m_engine)
    m_groups = m_src.plan()
    assert len(m_groups[0].metas) == 1
    assert m_groups[0].metas[0].name == gu_name
    assert m_groups[0].metas[0].preserve_fused is True


def test_iter_groups_empty_etp_collective_before():
    """Empty ETP collective row carries collective_before=True and yields (src_name, ()) from iter_groups()."""
    full = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    eng = _FakeUnifiedMegatronEngine(
        [
            (
                "model.layers.0.mlp.experts.0.down_proj.weight",
                (2, 3),
                torch.empty(0, dtype=torch.int64),
                torch.empty(0, dtype=torch.bfloat16),
                True,
            ),
            (
                "model.embed_tokens.weight",
                (2, 3),
                torch.arange(6, dtype=torch.int64),
                full.reshape(-1),
                False,
            ),
        ]
    )
    src = ShardSpecHFShardSource(eng)
    groups = src.plan()
    assert groups[0].collective is True and groups[0].metas == ()
    assert groups[1].collective is False and len(groups[1].metas) == 1

    streamed = list(src.iter_groups())
    assert [gid for gid, _ in streamed] == [
        "model.layers.0.mlp.experts.0.down_proj.weight",
        "model.embed_tokens.weight",
    ]
    assert streamed[0][1] == ()
    assert len(streamed[1][1]) == 1
    assert torch.equal(streamed[1][1][0][1], full)


def test_quant_capability_opt_in_and_fsdp_fail_fast():
    """BaseEngine/FSDPEngine opt out of sharded_p2p quantization; Megatron/VeOmni opt in."""
    from verl.workers.engine.base import BaseEngine
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
    from verl.workers.engine.megatron.transformer_impl import MegatronEngine

    assert BaseEngine.supports_sharded_p2p_quant is False
    assert FSDPEngine.supports_sharded_p2p_quant is False
    assert MegatronEngine.supports_sharded_p2p_quant is True

    try:
        from verl.workers.engine.veomni.transformer_impl import VeOmniEngine
    except ImportError:
        pass
    else:
        assert VeOmniEngine.supports_sharded_p2p_quant is True

    class _DummyQuantizer:
        def quantize_shards(self, items, meta_only: bool = False):
            return list(items)

    class _FakeFSDP:
        supports_sharded_p2p_quant = FSDPEngine.supports_sharded_p2p_quant
        _rollout_weight_quantizer = _DummyQuantizer()

        def get_per_tensor_param_shard(self, meta_only: bool = False):
            spec = ShardSpec((2, 2), place=BlockPlacement((2, 2), (0, 0), (2, 2)), contributes=True)
            t = torch.empty((4,), dtype=torch.bfloat16, device="meta" if meta_only else "cpu")
            return iter([("w", t, spec)]), None

    fsdp_src = ShardSpecHFShardSource(_FakeFSDP())
    with pytest.raises(NotImplementedError, match="does not support low-precision sharded_p2p quantization"):
        fsdp_src.plan()

    class _FakeOptIn(_FakeFSDP):
        supports_sharded_p2p_quant = True

    opt_in_src = ShardSpecHFShardSource(_FakeOptIn())
    assert [g.src_name for g in opt_in_src.plan()] == ["w"]
    assert len(list(opt_in_src.iter_groups())) == 1


def _gloo_hf_shard_worker(rank: int, world_size: int, init_file: str) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Replicate, Shard
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    from verl.workers.qat.sharded_quant import BlockQuantRecipe, quantize_2d_tensor

    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        # 1) Non-rectangular quantized IndexedPlacement (interleaved 1x32 blocks across 4 ranks) +
        #    PP>1 empty IndexedPlacement on ranks 1..3 (must stay local, collective=False!)
        g = torch.Generator().manual_seed(123)
        full_q = torch.randn((8, 64), generator=g, dtype=torch.bfloat16)
        full_pp = torch.randn((4, 4), generator=g, dtype=torch.bfloat16)
        mxfp8 = BlockQuantRecipe(
            block_rows=1,
            block_cols=32,
            pack_factor=1,
            weight_dtype=torch.float8_e4m3fn,
            scale_dtype=torch.uint8,
            scale_fmt="e8m0",
            weight_key="weight",
            scale_key="weight_scale",
        )
        exp_w, exp_s = quantize_2d_tensor(full_q, mxfp8)

        flat_q = full_q.contiguous().view(-1)
        n_blocks = flat_q.numel() // 32
        idx = torch.cat(
            [torch.arange(b * 32, (b + 1) * 32, dtype=torch.int64) for b in range(rank, n_blocks, world_size)]
        )
        q_runs = index_runs_1d(idx)
        q_spec = ShardSpec(
            full_shape=full_q.shape,
            place=IndexedPlacement(full_shape=full_q.shape, runs=q_runs, indices=idx),
            gather_group=dist.group.WORLD,
            contributes=True,
        )
        # Only rank 0 owns full_pp; ranks 1..3 have empty IndexedPlacement(runs=())
        pp_runs = index_runs_1d(torch.arange(full_pp.numel(), dtype=torch.int64)) if rank == 0 else ()
        pp_vals = full_pp.reshape(-1).clone() if rank == 0 else torch.empty(0, dtype=torch.bfloat16)
        pp_spec = ShardSpec(
            full_shape=full_pp.shape,
            place=IndexedPlacement(full_shape=full_pp.shape, runs=pp_runs),
            gather_group=dist.group.WORLD,
            contributes=(rank == 0),
        )

        # 2) Stage-2 cross-boundary FP8 (full_rows=32) + true nr==0 empty tail ranks (full_rows=2, br=2, ws=4)
        #    + HSDP inactive replica
        fp8_32 = BlockQuantRecipe(
            block_rows=32,
            block_cols=32,
            pack_factor=1,
            weight_dtype=torch.float8_e4m3fn,
            scale_dtype=torch.float8_e8m0fnu,
            scale_fmt="ue8m0",
            weight_key="weight",
            scale_key="scale",
        )
        fp8_tail = BlockQuantRecipe(
            block_rows=2,
            block_cols=32,
            pack_factor=1,
            weight_dtype=torch.float8_e4m3fn,
            scale_dtype=torch.float32,
            scale_fmt="fp32",
            weight_key="weight",
            scale_key="weight_scale_inv",
        )
        mesh_1d = init_device_mesh("cpu", (world_size,))
        mesh_hsdp = init_device_mesh("cpu", (2, 2))
        full_s2 = torch.randn((32, 64), generator=g, dtype=torch.bfloat16)
        exp_s2_w, exp_s2_s = quantize_2d_tensor(full_s2, fp8_32)
        s2_spec = ShardSpec(full_shape=(32, 64), mesh=mesh_1d, placements=(Shard(0),))
        s2_ls, s2_go = compute_local_shape_and_global_offset((32, 64), mesh_1d, [Shard(0)])
        s2_local = full_s2[int(s2_go[0]) : int(s2_go[0]) + int(s2_ls[0]), :].contiguous().reshape(-1)

        # With full_rows=2 on world_size=4, ranks 0..1 get 1 row each and ranks 2..3 get nr==0 rows.
        full_tail = torch.randn((2, 64), generator=g, dtype=torch.bfloat16)
        exp_tail_w, exp_tail_s = quantize_2d_tensor(full_tail, fp8_tail)
        tail_spec = ShardSpec(full_shape=(2, 64), mesh=mesh_1d, placements=(Shard(0),))
        t_ls, t_go = compute_local_shape_and_global_offset((2, 64), mesh_1d, [Shard(0)])
        assert (int(t_ls[0]) == 0) == (rank >= 2)
        tail_local = full_tail[int(t_go[0]) : int(t_go[0]) + int(t_ls[0]), :].contiguous().reshape(-1)

        hsdp_spec = ShardSpec(full_shape=(32, 64), mesh=mesh_hsdp, placements=(Replicate(), Shard(0)))
        h_ls, h_go = compute_local_shape_and_global_offset((32, 64), mesh_hsdp, [Replicate(), Shard(0)])
        h_local = full_s2[int(h_go[0]) : int(h_go[0]) + int(h_ls[0]), :].contiguous().reshape(-1)

        class _MultiQuant:
            def recipe_for_shard(self, name, full_shape, dtype):
                if name == "indexed.weight":
                    return mxfp8
                if name in ("stage2.weight", "hsdp.weight"):
                    return fp8_32
                if name == "stage2_tail.weight":
                    return fp8_tail
                return None

        eng = _FakeSpecEngine(
            [
                ("indexed.weight", flat_q[idx].contiguous(), q_spec),
                ("pp_only.weight", pp_vals, pp_spec),
                ("stage2.weight", s2_local, s2_spec),
                ("stage2_tail.weight", tail_local, tail_spec),
                ("hsdp.weight", h_local, hsdp_spec),
            ]
        )
        src = ShardSpecHFShardSource(eng, quantizer=_MultiQuant())
        groups = src.plan()
        by_name = {g.src_name: g for g in groups}
        # Non-rectangular quantized IndexedPlacement agreed via all_reduce(MIN).
        assert by_name["indexed.weight"].collective is True
        assert ("pp_only.weight" in by_name) == (rank == 0)  # empty PP IndexedPlacement omitted on non-owner ranks
        if rank == 0:
            assert by_name["pp_only.weight"].collective is False
        assert by_name["stage2.weight"].collective is True  # Stage-2 cross-boundary active on all 4 ranks
        # Stage-2 with nr==0 tail ranks still participates collectively.
        assert by_name["stage2_tail.weight"].collective is True
        assert ("hsdp.weight" in by_name) == (rank < 2)  # HSDP active on replica 0, omitted on replica 1
        if rank < 2:
            assert by_name["hsdp.weight"].collective is True

        out = {name: (tensor.clone(), meta) for name, tensor, meta in src.iter_shards()}
        assert torch.equal(out["indexed.weight"][0].view(torch.uint8), exp_w.view(torch.uint8))
        assert torch.equal(out["indexed.weight_scale"][0], exp_s)
        # Stage-2 exports each active rank's local quantized rows, while rank 0 owns the shared block scale.
        s2_r0, s2_nr = int(s2_go[0]), int(s2_ls[0])
        assert out["stage2.weight"][1].offset == (s2_r0, 0)
        assert torch.equal(out["stage2.weight"][0].view(torch.uint8), exp_s2_w[s2_r0 : s2_r0 + s2_nr].view(torch.uint8))
        if rank == 0:
            assert torch.equal(out["pp_only.weight"][0], full_pp)
            assert torch.equal(out["stage2.scale"][0].view(torch.uint8), exp_s2_s.view(torch.uint8))
            assert torch.equal(out["stage2_tail.weight_scale_inv"][0], exp_tail_s)
            assert torch.equal(out["hsdp.scale"][0].view(torch.uint8), exp_s2_s.view(torch.uint8))
        else:
            assert "pp_only.weight" not in out
            assert "stage2.scale" not in out
            assert "stage2_tail.weight_scale_inv" not in out
            assert "hsdp.scale" not in out
        # Stage-2 with nr==0 tail ranks: ranks 0..1 emit their 1-row weight shard; ranks 2..3 emit nothing.
        if rank < 2:
            t_r0, t_nr = int(t_go[0]), int(t_ls[0])
            assert out["stage2_tail.weight"][1].offset == (t_r0, 0)
            assert torch.equal(
                out["stage2_tail.weight"][0].view(torch.uint8), exp_tail_w[t_r0 : t_r0 + t_nr].view(torch.uint8)
            )
            h_r0, h_nr = int(h_go[0]), int(h_ls[0])
            assert out["hsdp.weight"][1].offset == (h_r0, 0)
            assert torch.equal(out["hsdp.weight"][0].view(torch.uint8), exp_s2_w[h_r0 : h_r0 + h_nr].view(torch.uint8))
        else:
            assert "stage2_tail.weight" not in out
            assert "hsdp.weight" not in out
    finally:
        dist.destroy_process_group()


def test_shard_spec_multirank_gloo_indexed_quant_pp_and_stage2(tmp_path):
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_gloo_available():
        pytest.skip("Requires Gloo")
    mp.spawn(_gloo_hf_shard_worker, args=(4, str(tmp_path / "gloo_hf_shard")), nprocs=4, join=True)


def test_shard_spec_replay_compiler_and_explicit_inner_close():
    """plan() is active-only, passes active ordinals to replay_compiler, and closes inner generators explicitly."""
    from verl.workers.engine.hf_shard import ShardSpecHFShardSource
    from verl.workers.engine.spec import BlockPlacement, IndexedPlacement, ShardSpec

    closed_inner: list[bool] = []
    seen_ordinals: list[tuple[int, ...]] = []
    materialized: list[str] = []
    held_refs: list[object] = []

    w_owned = torch.arange(8, dtype=torch.float32)
    entries = [
        (
            "empty.weight",
            torch.empty(0, dtype=torch.float32),
            ShardSpec(
                full_shape=(4, 2),
                place=IndexedPlacement(full_shape=(4, 2), runs=(), indices=None),
                contributes=False,
            ),
        ),
        (
            "owned.weight",
            w_owned,
            ShardSpec(
                full_shape=(4, 2),
                place=BlockPlacement(full_shape=(4, 2), local_shape=(4, 2), global_offset=(0, 0)),
                contributes=True,
            ),
        ),
        (
            "etp_coll.weight",
            torch.empty(0, dtype=torch.float32),
            ShardSpec(
                full_shape=(4, 2),
                place=IndexedPlacement(full_shape=(4, 2), runs=(), indices=None),
                contributes=False,
                collective_before=True,
            ),
        ),
        (
            "trailing_empty.weight",
            torch.empty(0, dtype=torch.float32),
            ShardSpec(
                full_shape=(4, 2),
                place=IndexedPlacement(full_shape=(4, 2), runs=(), indices=None),
                contributes=False,
            ),
        ),
    ]

    class _SparseBackendEngine:
        def get_per_tensor_param_shard(self, with_indices: bool = True, meta_only: bool = False):
            assert meta_only is True and with_indices is True
            return iter(entries), None

        def compile_replay(self, active_ordinals: tuple[int, ...]):
            seen_ordinals.append(active_ordinals)

            def _replay():
                def _gen():
                    try:
                        for idx in active_ordinals:
                            name, val, spec = entries[idx]
                            materialized.append(name)
                            yield name, val, spec
                    finally:
                        closed_inner.append(True)

                g = _gen()
                # Retain an external reference so cleanup MUST happen via explicit close(), not GC.
                held_refs.append(g)
                return g

            return _replay

    eng = _SparseBackendEngine()
    src = ShardSpecHFShardSource(eng, cast_fp32_to=None, replay_compiler=eng.compile_replay)
    planned = src.plan()
    assert [g.src_name for g in planned] == ["owned.weight", "etp_coll.weight"]
    assert seen_ordinals == [(1, 2)]

    # iter_groups() uses the compiled active-only replay and never materializes unselected entries.
    materialized.clear()
    active_groups = list(src.iter_groups())
    assert [gid for gid, _ in active_groups] == ["owned.weight", "etp_coll.weight"]
    assert materialized == ["owned.weight", "etp_coll.weight"]
    assert torch.equal(active_groups[0][1][0][1], w_owned.reshape(4, 2))
    assert active_groups[1][1] == ()

    # Early close of outer iter_groups() must deterministically run inner generator finally-block
    # even while an external reference is still alive in held_refs.
    closed_before = len(closed_inner)
    it = src.iter_groups()
    first_gid, _ = next(it)
    assert first_gid == "owned.weight"
    it.close()
    assert len(closed_inner) == closed_before + 1


def test_compile_mcore_sparse_replay_enforces_etp_head():
    """compile_mcore_sparse_replay filters rows by active ordinals and enforces ETP head preservation."""
    from types import SimpleNamespace

    from verl.workers.engine.megatron.utils.delta_export import (
        McoreRowPlan,
        McoreShardPlan,
        compile_mcore_sparse_replay,
    )
    from verl.workers.engine.spec import IndexedPlacement

    empty_pl = IndexedPlacement(full_shape=(2, 2), runs=(), indices=None)
    rows = [
        SimpleNamespace(megatron_name="r_skip"),  # ordinal 0
        SimpleNamespace(megatron_name="r_keep"),  # ordinals 1, 2
        SimpleNamespace(megatron_name="r_etp"),  # ordinals 3, 4
    ]
    shard_plan = McoreShardPlan(
        grouped_expansion={},
        rows={
            "r_skip": McoreRowPlan((("hf.skip", (2, 2), 0, [], empty_pl),), etp_collective=False),
            "r_keep": McoreRowPlan(
                (
                    ("hf.keep.a", (2, 2), 0, [], empty_pl),
                    ("hf.keep.b", (2, 2), 1, [(0, 4)], empty_pl),
                ),
                etp_collective=False,
            ),
            "r_etp": McoreRowPlan(
                (
                    ("hf.etp.0", (2, 2), 0, [], empty_pl),
                    ("hf.etp.1", (2, 2), 1, [(0, 4)], empty_pl),
                ),
                etp_collective=True,
            ),
        },
    )

    active, sel = compile_mcore_sparse_replay(rows, shard_plan, (2, 3))
    assert [r.megatron_name for r in active] == ["r_keep", "r_etp"]
    assert [entry[0] for entry in sel["r_keep"]] == ["hf.keep.b"]
    assert [entry[0] for entry in sel["r_etp"]] == ["hf.etp.0"]

    # Dropping ETP head (ordinal 3) while selecting ordinal 4 must fail loud.
    with pytest.raises(RuntimeError, match="ETP collective row head"):
        compile_mcore_sparse_replay(rows, shard_plan, (2, 4))

    with pytest.raises(RuntimeError, match="exceed cold export directory"):
        compile_mcore_sparse_replay(rows, shard_plan, (2, 3, 99))


def test_mcore_unified_hf_shard_export_sparse_replay_e2e(monkeypatch):
    """End-to-end Megatron cold plan -> compile_mcore_sparse_replay -> sparse replay + weight update."""
    from types import SimpleNamespace

    from verl.workers.engine.megatron.utils import delta_export as de

    rows = [
        SimpleNamespace(
            megatron_name="r_skip", has_local=False, shard_view=None, grouped_export=None, slots=(("hf.skip", (2, 2)),)
        ),
        SimpleNamespace(
            megatron_name="r_keep",
            has_local=True,
            shard_view=None,
            grouped_export=None,
            slots=(("hf.keep.a", (2, 2)), ("hf.keep.b", (2, 2))),
        ),
        SimpleNamespace(
            megatron_name="r_etp",
            has_local=False,
            shard_view=None,
            grouped_export=None,
            slots=(("hf.etp.0", (2, 2)), ("hf.etp.1", (2, 2))),
        ),
    ]
    records_by_name = {r.megatron_name: r for r in rows}
    w_keep_b = torch.arange(4, dtype=torch.bfloat16)
    seen_rows: list[str] = []

    def _fake_iter(gen, _records_by_name, _slot_cache, *, with_indices: bool = True):
        for r in gen:
            seen_rows.append(r.megatron_name)
            if r.megatron_name == "r_skip":
                yield (
                    "r_skip",
                    [("hf.skip", (2, 2))],
                    "bfloat16",
                    torch.tensor([0], dtype=torch.int64),
                    torch.empty(0, dtype=torch.int64) if with_indices else None,
                    torch.empty(0, dtype=torch.bfloat16),
                    None,
                    False,
                )
            elif r.megatron_name == "r_keep":
                yield (
                    "r_keep",
                    [("hf.keep.a", (2, 2)), ("hf.keep.b", (2, 2))],
                    "bfloat16",
                    torch.tensor([0, 4], dtype=torch.int64),
                    torch.arange(4, dtype=torch.int64) if with_indices else None,
                    w_keep_b.clone(),
                    None,
                    False,
                )
            elif r.megatron_name == "r_etp":
                yield (
                    "r_etp",
                    [("hf.etp.0", (2, 2)), ("hf.etp.1", (2, 2))],
                    "bfloat16",
                    torch.tensor([0, 0], dtype=torch.int64),
                    torch.empty(0, dtype=torch.int64) if with_indices else None,
                    torch.empty(0, dtype=torch.bfloat16),
                    None,
                    True,
                )

    monkeypatch.setattr(de, "_iter_mcore_hf_shard_export", _fake_iter)

    shard_plan = de.McoreShardPlan()

    class _MockMcoreEngine:
        supports_sharded_p2p_quant = True

        def get_per_tensor_param_shard(self, with_indices: bool = True, meta_only: bool = False):
            return (
                de.mcore_unified_hf_shard_export(
                    iter(rows),
                    rows,
                    records_by_name,
                    {},
                    shard_plan,
                    with_indices=with_indices,
                    meta_only=meta_only,
                ),
                None,
            )

        def compile_replay(self, active_ordinals: tuple[int, ...]):
            active_rows, selected_entries = de.compile_mcore_sparse_replay(rows, shard_plan, active_ordinals)

            def _replay():
                return de.mcore_unified_hf_shard_export(
                    iter(active_rows),
                    active_rows,
                    records_by_name,
                    {},
                    shard_plan,
                    with_indices=False,
                    meta_only=False,
                    selected_entries=selected_entries,
                )

            return _replay

    eng = _MockMcoreEngine()
    src = ShardSpecHFShardSource(eng, cast_fp32_to=None, replay_compiler=eng.compile_replay)
    groups = src.plan()
    assert [g.src_name for g in groups] == ["hf.keep.b", "hf.etp.0"]
    assert groups[0].collective is False and len(groups[0].metas) == 1
    assert groups[1].collective is True and groups[1].metas == ()

    # Steady-state replay skips r_skip completely, preserves ETP head, and reflects mutated weights.
    seen_rows.clear()
    w_keep_b.add_(10)
    replayed = list(src.iter_groups())
    assert seen_rows == ["r_keep", "r_etp"]
    assert [gid for gid, _ in replayed] == ["hf.keep.b", "hf.etp.0"]
    assert torch.equal(replayed[0][1][0][1], w_keep_b.reshape(2, 2))
    assert replayed[1][1] == ()

    # Default full get_per_tensor_param_shard() still emits the complete unpruned catalog.
    full_names = [n for n, _, _ in eng.get_per_tensor_param_shard(with_indices=False, meta_only=False)[0]]
    assert full_names == ["hf.skip", "hf.keep.a", "hf.keep.b", "hf.etp.0", "hf.etp.1"]


def test_shard_spec_iter_groups_rejects_missing_or_stale_plan():
    """iter_groups() must fail loud on missing or stale plans rather than implicitly calling WORLD plan()."""
    w = torch.arange(4, dtype=torch.bfloat16)

    class _Eng:
        supports_sharded_p2p_quant = True
        _rollout_weight_quantizer = None

        def __init__(self):
            self.calls = 0

        def get_per_tensor_param_shard(self, meta_only: bool = False):
            self.calls += 1
            spec = ShardSpec((2, 2), place=BlockPlacement((2, 2), (0, 0), (2, 2)), contributes=True)
            return iter([("w", torch.empty(4, dtype=torch.bfloat16, device="meta") if meta_only else w, spec)]), None

    eng = _Eng()
    src = ShardSpecHFShardSource(eng)
    with pytest.raises(RuntimeError, match="missing or stale export plan"):
        next(src.iter_groups())
    assert eng.calls == 0

    src.plan()
    assert eng.calls == 1
    eng._rollout_weight_quantizer = type("_Q", (), {"quantize_shards": lambda self, xs, meta_only=False: xs})()
    with pytest.raises(RuntimeError, match="missing or stale export plan"):
        next(src.iter_groups())
    assert eng.calls == 1


def test_shard_spec_cached_meta_rejects_shape_or_dtype_drift():
    """Identity cached-meta fast path fails loud on shape/dtype drift instead of falling back."""
    step = 0

    class _DriftingEng:
        def get_per_tensor_param_shard(self, meta_only: bool = False):
            if meta_only:
                spec = ShardSpec((2, 2), place=BlockPlacement((2, 2), (0, 0), (2, 2)), contributes=True)
                return iter([("w", torch.empty(4, dtype=torch.bfloat16, device="meta"), spec)]), None
            if step == 1:
                # Dtype drift (preserve_dtype=True changes wire dtype from bf16 to fp32)
                spec = ShardSpec(
                    (2, 2), place=BlockPlacement((2, 2), (0, 0), (2, 2)), contributes=True, preserve_dtype=True
                )
                return iter([("w", torch.ones(4, dtype=torch.float32), spec)]), None
            # Shape drift (global shape changed while local numel matches)
            spec = ShardSpec((4, 1), place=BlockPlacement((2, 2), (0, 0), (4, 1)), contributes=True)
            return iter([("w", torch.ones(4, dtype=torch.bfloat16), spec)]), None

    src = ShardSpecHFShardSource(_DriftingEng())
    src.plan()
    step = 1
    with pytest.raises(RuntimeError, match="export layout drifted"):
        list(src.iter_groups())
    step = 2
    with pytest.raises(RuntimeError, match="export layout drifted"):
        list(src.iter_groups())


def test_shard_spec_cached_meta_fast_path_rejects_swapped_quant_output_names():
    """Cached meta fast path must fail loud if a quantizer swaps output order between plan() and replay."""
    from verl.workers.engine.hf_shard import ShardSpecHFShardSource
    from verl.workers.engine.spec import BlockPlacement, ShardSpec

    w_a = torch.arange(8, dtype=torch.float32)
    w_b = torch.arange(8, 16, dtype=torch.float32)

    class _Eng:
        def get_per_tensor_param_shard(self, with_indices: bool = True, meta_only: bool = False):
            spec = ShardSpec(
                full_shape=(4, 2),
                place=BlockPlacement(full_shape=(4, 2), local_shape=(4, 2), global_offset=(0, 0)),
                contributes=True,
            )
            return iter([("base.weight", w_a, spec)]), None

    class _SwappingQuantizer:
        def __init__(self):
            self.calls = 0

        def quantize_shards(self, items, meta_only: bool = False):
            self.calls += 1
            _name, _flat, spec = items[0]
            if meta_only:
                return [("a.weight", w_a, spec), ("b.weight", w_b, spec)]
            # Swap two same-shape, same-dtype outputs on replay!
            return [("b.weight", w_b, spec), ("a.weight", w_a, spec)]

    src = ShardSpecHFShardSource(_Eng(), cast_fp32_to=None, quantizer=_SwappingQuantizer())
    src.plan()
    with pytest.raises(RuntimeError, match="quantized export order changed"):
        list(src.iter_groups())


def test_sequential_backend_skips_inactive_empty_group_quant_and_preserves_collective():
    """Sequential backends skip quantizer dispatch on inactive non-collective items while preserving collective ones."""
    from verl.workers.engine.hf_shard import ShardSpecHFShardSource
    from verl.workers.engine.spec import BlockPlacement, ShardSpec

    w_owned = torch.arange(8, dtype=torch.bfloat16)
    empty = torch.empty((0,), dtype=torch.bfloat16)

    class _SequentialEngine:
        def get_per_tensor_param_shard(self, meta_only: bool = False):
            spec_empty = ShardSpec(
                full_shape=(4, 2),
                place=BlockPlacement(full_shape=(4, 2), local_shape=(0, 2), global_offset=(0, 0)),
                contributes=False,
            )
            spec_collective_empty = ShardSpec(
                full_shape=(4, 2),
                place=BlockPlacement(full_shape=(4, 2), local_shape=(0, 2), global_offset=(0, 0)),
                contributes=False,
                collective_before=True,
            )
            spec_owned = ShardSpec(
                full_shape=(4, 2),
                place=BlockPlacement(full_shape=(4, 2), local_shape=(4, 2), global_offset=(0, 0)),
                contributes=True,
            )
            empty_t = torch.empty((0,), dtype=torch.bfloat16, device="meta") if meta_only else empty
            owned_t = torch.empty((8,), dtype=torch.bfloat16, device="meta") if meta_only else w_owned
            items = [
                ("empty.weight", empty_t, spec_empty),
                ("collective_empty.weight", empty_t, spec_collective_empty),
                ("owned.weight", owned_t, spec_owned),
            ]
            return iter(items), None

    class _RecordingQuantizer:
        def __init__(self):
            self.replay_names: list[str] = []

        def quantize_shards(self, items, meta_only: bool = False):
            name, flat, spec = items[0]
            if not meta_only:
                self.replay_names.append(name)
            return [(name, flat, spec)]

    q = _RecordingQuantizer()
    src = ShardSpecHFShardSource(_SequentialEngine(), cast_fp32_to=None, quantizer=q)
    planned = src.plan()
    assert [g.src_name for g in planned] == ["collective_empty.weight", "owned.weight"]
    assert planned[0].collective is True and planned[0].metas == ()
    assert planned[1].collective is False and len(planned[1].metas) == 1

    groups = list(src.iter_groups())
    assert [gid for gid, _ in groups] == ["collective_empty.weight", "owned.weight"]
    assert groups[0][1] == ()
    assert len(groups[1][1]) == 1
    assert q.replay_names == ["collective_empty.weight", "owned.weight"]
