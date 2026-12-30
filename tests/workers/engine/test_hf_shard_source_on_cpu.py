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

from verl.workers.engine.hf_moe import expand_fused_moe_entry, expand_fused_moe_shard
from verl.workers.engine.hf_shard import (
    HFShardMeta,
    ShardSpecHFShardSource,
    dense_box,
)
from verl.workers.engine.spec import BlockPlacement, IndexedPlacement, ShardSpec, index_runs_1d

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
    assert [g.src_name for g in g0] == ["w", "b", "empty_tail"]
    assert len(g0[0].metas) == 1 and g0[0].metas[0].offset == (0, 0) and g0[0].metas[0].local_shape == (4, 4)
    assert len(g0[1].metas) == 1 and g0[1].metas[0].dtype == torch.bfloat16
    assert g0[2].metas == ()
    assert g1[1].metas == ()  # contributes=False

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
    assert len(groups) == 3
    assert groups[0].metas == (
        HFShardMeta("model.layers.0.self_attn.q_proj.weight", (4, 6), torch.bfloat16, (0, 0), (4, 3)),
    )
    assert groups[1].metas == (
        HFShardMeta("model.layers.0.self_attn.k_proj.weight", (4, 4), torch.bfloat16, (0, 2), (4, 2)),
    )
    # Empty IndexedPlacement on non-owner PP stage is a local no-op (never triggers collective gather).
    assert groups[2].metas == () and groups[2].collective is False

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


def test_fsdp2_packed_moe_pre_quant_expansion_and_fp32_divisor():
    """3-D stacked MoE expands to per-expert 2-D before block quantization and honors FP32 anti-cliff divisors."""
    from verl.workers.qat.sharded_quant import BlockQuantRecipe, quantize_2d_tensor

    num_experts, inter, hidden = 2, 16, 32
    g = torch.Generator().manual_seed(99)
    # Place values in (6.0, 7.0] so FP32 anti-cliff divisor (7.0) differs bitwise from BF16 (6.0).
    full_gu = torch.randn(num_experts, 2 * inter, hidden, generator=g, dtype=torch.float32) * 0.5
    full_gu[:, :, 0] = 6.5
    full_dn = torch.randn(num_experts, hidden, inter, generator=g, dtype=torch.float32) * 0.5

    fp4_recipe = BlockQuantRecipe(
        block_rows=1,
        block_cols=32,
        pack_factor=2,
        weight_dtype=torch.uint8,
        scale_dtype=torch.uint8,
        scale_fmt="e8m0",
        weight_key="weight_packed",
        scale_key="weight_scale",
        is_fp4=True,
    )

    class _MockFP4Quantizer:
        def recipe_for_shard(self, name, full_shape, dtype):
            if ".experts." in name and name.endswith(".weight") and full_shape[1] % 32 == 0:
                return fp4_recipe
            return None

    gu_name = "model.layers.0.mlp.experts.gate_up_proj"
    dn_name = "model.layers.0.mlp.experts.down_proj"

    # Rank 0 owns expert 0; rank 1 owns expert 1
    reconstructed: dict[str, torch.Tensor] = {}
    for rank in (0, 1):
        gu_spec = ShardSpec(
            full_shape=full_gu.shape,
            place=BlockPlacement((1, 2 * inter, hidden), (rank, 0, 0), full_gu.shape),
            contributes=True,
        )
        dn_spec = ShardSpec(
            full_shape=full_dn.shape,
            place=BlockPlacement((1, hidden, inter), (rank, 0, 0), full_dn.shape),
            contributes=True,
        )
        # Verify expand_fused_moe_shard produces exact meta_only numels
        meta_exp = expand_fused_moe_shard(
            gu_name, torch.empty((2 * inter * hidden,), dtype=torch.float32, device="meta"), gu_spec, meta_only=True
        )
        assert meta_exp is not None and len(meta_exp) == 4
        assert all(t.device.type == "meta" for _, t, _ in meta_exp)

        class _Eng:
            def __init__(self, r, gs, ds):
                self._r = r
                self._gs = gs
                self._ds = ds
                self.saw_keep_fp32: list[bool] = []

            def get_per_tensor_param_shard(self, meta_only: bool = False, keep_fp32_for_quant: bool = False):
                self.saw_keep_fp32.append(keep_fp32_for_quant)
                dt = torch.float32 if keep_fp32_for_quant else torch.bfloat16

                def _gen():
                    gu_t = (
                        torch.empty((2 * inter * hidden,), dtype=dt, device="meta")
                        if meta_only
                        else full_gu[self._r : self._r + 1].to(dt).reshape(-1)
                    )
                    dn_t = (
                        torch.empty((hidden * inter,), dtype=dt, device="meta")
                        if meta_only
                        else full_dn[self._r : self._r + 1].to(dt).reshape(-1)
                    )
                    yield gu_name, gu_t, self._gs
                    yield dn_name, dn_t, self._ds

                return _gen(), None

        eng = _Eng(rank, gu_spec, dn_spec)
        src = ShardSpecHFShardSource(eng, quantizer=_MockFP4Quantizer())
        groups = src.plan()
        assert eng.saw_keep_fp32 == [True]
        # 2 experts * 2 (gate/up) + 2 experts * 1 (down) = 6 normalized ExportGroups
        assert len(groups) == 6
        for name, tensor, meta in src.iter_shards():
            reconstructed[name] = tensor.clone()
        assert eng.saw_keep_fp32 == [True, True]

    for e in range(num_experts):
        q_g, s_g = quantize_2d_tensor(full_gu[e, :inter, :], fp4_recipe)
        q_u, s_u = quantize_2d_tensor(full_gu[e, inter:, :], fp4_recipe)
        assert torch.equal(reconstructed[f"model.layers.0.mlp.experts.{e}.gate_proj.weight_packed"], q_g)
        assert torch.equal(reconstructed[f"model.layers.0.mlp.experts.{e}.gate_proj.weight_scale"], s_g)
        assert torch.equal(reconstructed[f"model.layers.0.mlp.experts.{e}.up_proj.weight_packed"], q_u)
        assert torch.equal(reconstructed[f"model.layers.0.mlp.experts.{e}.up_proj.weight_scale"], s_u)
        # down_proj cols=16 not divisible by 32 -> passthrough, downcast from FP32 to BF16
        dn_out = reconstructed[f"model.layers.0.mlp.experts.{e}.down_proj.weight"]
        assert dn_out.dtype == torch.bfloat16
        assert torch.equal(dn_out, full_dn[e].to(torch.bfloat16))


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
        assert groups[0].collective is True  # non-rectangular quantized IndexedPlacement agreed via all_reduce(MIN)
        assert groups[1].collective is False  # empty PP IndexedPlacement stays strictly local
        assert groups[2].collective is True  # Stage-2 cross-boundary active on all 4 ranks
        assert groups[3].collective is True  # Stage-2 with nr==0 tail ranks still participates collectively
        assert groups[4].collective is (rank < 2)  # HSDP active on replica 0, local no-op on replica 1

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
