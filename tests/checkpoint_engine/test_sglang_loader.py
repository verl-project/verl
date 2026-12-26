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
"""Bit-identity tests for the SGLang custom-weight-loader delta apply.

Builds sparse ``indices``-encoding flushes exactly as the sharded engines
assemble them (int32 within-parameter flat positions viewed as bytes + a value
stream + checksum) and feeds each through :func:`delta_loader.apply_delta`
against a stand-in model whose ``load_weights`` mimics SGLang's
``param.copy_(loaded)`` semantics. Verifies the masked in-place apply: changed
positions land bit-exactly, and positions outside the delta are never touched.
"""

from __future__ import annotations

import json

import torch

from verl.checkpoint_engine.delta_sync import DeltaParam, checksum
from verl.workers.rollout.sglang.utils.delta_loader import apply_delta


class _FakeModel:
    """Holds live params; load_weights lands on param.copy_(loaded), like SGLang."""

    def __init__(self, named: list[tuple[str, torch.Tensor]]):
        self.params = {n: t.clone() for n, t in named}

    def load_weights(self, chunk):
        for name, tensor in chunk:
            self.params[name].copy_(tensor)


def _make_named(dtype=torch.bfloat16) -> list[tuple[str, torch.Tensor]]:
    torch.manual_seed(0)
    return [
        ("layer.0.weight", torch.randn(64, 32, dtype=dtype)),
        ("layer.1.weight", torch.randn(32, 16, dtype=dtype)),
    ]


def _sparse_indices_flush(old_named, new_named):
    """Assemble one indices-encoding flush from a bytewise old/new diff --
    the same layout the sharded engines' ``_assemble_flush`` produces."""
    params, idx_pieces, val_pieces = [], [], []
    pos_off = val_off = 0
    for (name, old), (_, new) in zip(old_named, new_named, strict=True):
        fo, fn = old.reshape(-1), new.reshape(-1)
        changed = (fo.view(torch.uint8).view(fo.numel(), -1) != fn.view(torch.uint8).view(fn.numel(), -1)).any(dim=-1)
        idx = changed.nonzero(as_tuple=False).view(-1)
        if idx.numel() == 0:
            continue
        nnz = int(idx.numel())
        idx_pieces.append(idx.to(torch.int32))
        val_pieces.append(fn[idx])
        params.append(
            DeltaParam(
                name=name,
                dtype=str(new.dtype).replace("torch.", ""),
                shape=list(new.shape),
                pos_start=pos_off,
                pos_end=pos_off + nnz * 4,
                pos_width=4,
                val_start=val_off,
                val_end=val_off + nnz,
            )
        )
        pos_off += nnz * 4
        val_off += nnz
    positions = torch.cat(idx_pieces).contiguous().view(torch.uint8)
    values = torch.cat(val_pieces)
    return params, positions, values


def _named_tensors(params, positions, values, encoding="indices"):
    spec = {
        "encoding": encoding,
        "params": [vars(p) for p in params],
        "checksum": int(checksum(positions, values)),
    }
    spec_t = torch.frombuffer(bytearray(json.dumps(spec).encode()), dtype=torch.uint8)
    out = [("__delta_spec__", spec_t), ("__values__", values.clone())]
    if positions.numel():
        out.insert(1, ("__positions__", positions.clone()))
    return out


def test_masked_apply_bit_identical():
    named = _make_named()
    model = _FakeModel(named)

    new_named = []
    for name, t in named:
        new = t.clone()
        flat = new.view(-1)
        idx = torch.tensor([1, 17, 200, 511], dtype=torch.int64) % flat.numel()
        flat[idx] = flat[idx] + 0.5
        new_named.append((name, new))

    apply_delta(model, _named_tensors(*_sparse_indices_flush(named, new_named)))

    for name, expected in new_named:
        got = model.params[name]
        assert torch.equal(got.view(torch.int16), expected.view(torch.int16)), f"{name} not bit-identical"


def test_untouched_positions_preserved():
    """Positions absent from the delta must keep the model's LIVE values (not the
    trainer snapshot's) -- proves the apply is masked, not a full overwrite."""
    named = _make_named()
    model = _FakeModel(named)
    # Poison one untouched position in the live model; a full overwrite would revert it.
    sentinel_name = named[0][0]
    model.params[sentinel_name].view(-1)[3] = 42.0

    new_named = []
    for name, t in named:
        new = t.clone()
        new.view(-1)[7] = new.view(-1)[7] + 1.0  # change only position 7
        new_named.append((name, new))

    apply_delta(model, _named_tensors(*_sparse_indices_flush(named, new_named)))

    live = model.params[sentinel_name].view(-1)
    assert live[3].item() == 42.0, "masked apply must not touch positions outside the delta"
    assert live[7] == new_named[0][1].view(-1)[7]


def test_checksum_mismatch_raises():
    import pytest

    named = _make_named()
    new_named = [(n, t + 0.5) for n, t in named]
    named_tensors = _named_tensors(*_sparse_indices_flush(named, new_named))
    named_tensors[2][1].view(torch.uint8)[0] ^= 0xFF  # corrupt one value byte
    with pytest.raises(RuntimeError, match="checksum"):
        apply_delta(_FakeModel(named), named_tensors)


def test_dense_flush_applies_full_tensors():
    """Dense (first-sync) flushes carry values only; the loader must apply them verbatim."""
    named = _make_named()
    model = _FakeModel([(n, torch.zeros_like(t)) for n, t in named])  # dummy init

    params, pieces, val_off = [], [], 0
    for name, t in named:
        flat = t.contiguous().view(-1)
        params.append(
            {
                "name": name,
                "dtype": str(t.dtype).replace("torch.", ""),
                "shape": list(t.shape),
                "pos_start": 0,
                "pos_end": 0,
                "pos_width": 4,
                "val_start": val_off,
                "val_end": val_off + flat.numel(),
            }
        )
        pieces.append(flat)
        val_off += flat.numel()
    values = torch.cat(pieces)

    spec = {"encoding": "dense", "params": params, "checksum": int(checksum(torch.empty(0, dtype=torch.uint8), values))}
    spec_t = torch.frombuffer(bytearray(json.dumps(spec).encode()), dtype=torch.uint8)
    apply_delta(model, [("__delta_spec__", spec_t), ("__values__", values)])

    for name, expected in named:
        assert torch.equal(model.params[name].view(torch.int16), expected.view(torch.int16)), name


def _dense_verify_flush(named, is_last=True, verify=True):
    params, pieces, val_off = [], [], 0
    for name, t in named:
        flat = t.contiguous().view(-1)
        params.append(
            {
                "name": name,
                "dtype": str(t.dtype).replace("torch.", ""),
                "shape": list(t.shape),
                "pos_start": 0,
                "pos_end": 0,
                "pos_width": 4,
                "val_start": val_off,
                "val_end": val_off + flat.numel(),
            }
        )
        pieces.append(flat)
        val_off += flat.numel()
    values = torch.cat(pieces)
    spec = {
        "encoding": "dense",
        "verify": verify,
        "is_last": is_last,
        "params": params,
        "checksum": int(checksum(torch.empty(0, dtype=torch.uint8), values)),
    }
    spec_t = torch.frombuffer(bytearray(json.dumps(spec).encode()), dtype=torch.uint8)
    return [("__delta_spec__", spec_t), ("__values__", values)]


def test_verify_sweep_passes_on_identical_state():
    """A verify flush against a bit-identical model reports zero mismatches."""
    named = _make_named()
    model = _FakeModel([(n, t.clone()) for n, t in named])
    apply_delta(model, _dense_verify_flush(named))  # must not raise


def test_verify_sweep_fails_loud_on_divergence():
    """A single flipped element in the server state must fail the sweep."""
    import pytest

    named = _make_named()
    diverged = [(n, t.clone()) for n, t in named]
    diverged[1][1].view(-1)[3] += 1.0
    model = _FakeModel(diverged)
    with pytest.raises(RuntimeError, match="verification FAILED"):
        apply_delta(model, _dense_verify_flush(named))


def _default_weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    """Matches SGLang's ``default_weight_loader`` (uses ``fill_`` for 1-element shards)."""
    if param.numel() == 1 and loaded_weight.numel() == 1:
        param.data.fill_(loaded_weight.item())
    else:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight)


def _sharded_weight_loader(shard_axis: int, tp_rank: int):
    def _loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        shard_size = param.data.shape[shard_axis]
        shard = loaded_weight.narrow(shard_axis, tp_rank * shard_size, shard_size)
        _default_weight_loader(param, shard)

    return _loader


def _composed_weight_loader(loader, fn):
    def _inner(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        loader(param, loaded_weight)
        param.data.copy_(fn(param))

    return _inner


def _indices_flush_from_entries(entries: list[tuple[str, list[int], torch.Tensor, torch.Tensor]]):
    """Build an indices flush from explicit ``(name, shape, idx_int32, vals)`` pieces."""
    params, pos_parts, val_parts = [], [], []
    pos_off = val_off = 0
    val_dtype = entries[0][3].dtype
    for name, shape, idx, vals in entries:
        idx_u8 = idx.to(torch.int32).contiguous().view(torch.uint8)
        nnz = int(vals.numel())
        params.append(
            DeltaParam(
                name=name,
                dtype=str(vals.dtype).replace("torch.", ""),
                shape=list(shape),
                pos_start=pos_off,
                pos_end=pos_off + idx_u8.numel(),
                pos_width=4,
                val_start=val_off,
                val_end=val_off + nnz,
            )
        )
        pos_parts.append(idx_u8)
        val_parts.append(vals.contiguous())
        pos_off += idx_u8.numel()
        val_off += nnz
    positions = torch.cat(pos_parts) if pos_parts else torch.empty(0, dtype=torch.uint8)
    values = torch.cat(val_parts) if val_parts else torch.empty(0, dtype=val_dtype)
    return _named_tensors(params, positions, values, encoding="indices")


class _MambaLikeModel(torch.nn.Module):
    """Stand-in exercising SGLang's sharded + composed ``A = -exp(A_log)`` loader."""

    def __init__(
        self,
        shape: tuple[int, ...] = (4,),
        tp_rank: int = 0,
        use_transform: bool = True,
        inplace_transform: bool = False,
        buffer_weights: bool = False,
        param_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.A = torch.nn.Parameter(torch.empty(shape, dtype=param_dtype))
        self.buffer_weights = buffer_weights
        base_loader = _sharded_weight_loader(0, tp_rank)
        if use_transform and inplace_transform:

            def _inplace_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
                base_loader(param, loaded_weight)
                param.data.exp_().neg_()

            self.A.weight_loader = _inplace_loader
        elif use_transform:
            self.A.weight_loader = _composed_weight_loader(base_loader, lambda x: -torch.exp(x.float()))
        else:
            self.A.weight_loader = base_loader

    def load_weights(self, weights):
        if self.buffer_weights:
            weights = list(weights)
        params = dict(self.named_parameters())
        for name, w in weights:
            params[name].weight_loader(params[name], w)


def test_composed_transform_loader_preserves_untouched_elements():
    """Sparse updates through a multi-stage loader (Mamba ``A = -exp(A_log)``) must
    not re-transform untouched elements across repeated steps or cross-dtype loads."""
    for wire_dtype in (torch.float32, torch.bfloat16):
        model = _MambaLikeModel(shape=(4,), tp_rank=0, use_transform=True, param_dtype=torch.float32)
        a_log = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=wire_dtype)
        apply_delta(model, _dense_verify_flush([("A", a_log)], verify=False))

        for idx_i, new_val in ((0, 0.5), (2, 2.5), (0, -1.0)):
            a_log = a_log.clone()
            a_log[idx_i] = new_val
            flush = _indices_flush_from_entries(
                [("A", [4], torch.tensor([idx_i], dtype=torch.int32), torch.tensor([new_val], dtype=wire_dtype))]
            )
            apply_delta(model, flush)
            expected = -torch.exp(a_log.float())
            assert torch.equal(model.A.data.view(torch.int32), expected.view(torch.int32))

        # Idempotence verification must pass with zero mismatches against full a_log.
        apply_delta(model, _dense_verify_flush([("A", a_log)], verify=True))


def test_composed_transform_loader_tp_sharded_untouched_shard():
    """Under 2-way TP, a shard receiving zero changed indices must keep its exact
    transformed weights instead of applying ``-exp(...)`` a second time."""
    ranks = [_MambaLikeModel(shape=(2,), tp_rank=r, use_transform=True) for r in range(2)]
    a0 = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float32)
    a1 = torch.tensor([0.5, 1.0, 2.0, 3.0], dtype=torch.float32)
    sparse = _indices_flush_from_entries(
        [("A", [4], torch.tensor([0], dtype=torch.int32), torch.tensor([0.5], dtype=torch.float32))]
    )

    for m in ranks:
        apply_delta(m, _dense_verify_flush([("A", a0)], verify=False))
        apply_delta(m, sparse)

    got = torch.cat([m.A.data for m in ranks])
    expected = -torch.exp(a1)
    assert torch.equal(got.view(torch.int32), expected.view(torch.int32))


def test_composed_transform_loader_multi_piece_split():
    """Multiple entries for the same param in one flush (``MAX_ENTRY_ELEMS`` split)
    must commit between pieces for both streaming and list-buffering loaders."""
    a0 = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float32)
    expected = -torch.exp(torch.tensor([0.5, 1.0, 2.5, 3.0], dtype=torch.float32))
    flush = _indices_flush_from_entries(
        [
            ("A", [4], torch.tensor([0], dtype=torch.int32), torch.tensor([0.5], dtype=torch.float32)),
            ("A", [4], torch.tensor([2], dtype=torch.int32), torch.tensor([2.5], dtype=torch.float32)),
        ]
    )

    for buffer_weights in (False, True):
        model = _MambaLikeModel(shape=(4,), use_transform=True, buffer_weights=buffer_weights)
        apply_delta(model, _dense_verify_flush([("A", a0)], verify=False))
        apply_delta(model, flush)
        assert torch.equal(model.A.data.view(torch.int32), expected.view(torch.int32))


def test_one_element_shard_fill_loader_and_verify():
    """One-element TP shards go through SGLang's ``fill_`` path in
    ``default_weight_loader``; untouched shards must preserve live values (both
    plain and composed) and ``_verify_dense`` must detect divergence on them."""
    import pytest

    a0 = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float32)
    a1 = torch.tensor([0.5, 1.0, 2.0, 3.0], dtype=torch.float32)
    sparse = _indices_flush_from_entries(
        [("A", [4], torch.tensor([0], dtype=torch.int32), torch.tensor([0.5], dtype=torch.float32))]
    )

    for use_transform in (False, True):
        shards = [_MambaLikeModel(shape=(1,), tp_rank=r, use_transform=use_transform) for r in range(4)]
        for s in shards:
            apply_delta(s, _dense_verify_flush([("A", a0)], verify=False))
            apply_delta(s, sparse)
            apply_delta(s, _dense_verify_flush([("A", a1)], verify=True))

        got = torch.cat([s.A.data for s in shards])
        expected = -torch.exp(a1) if use_transform else a1
        assert not torch.isnan(got).any()
        assert torch.equal(got.view(torch.int32), expected.view(torch.int32))

        # Corrupting an untouched 1-element shard must fail _verify_dense loud.
        shards[2].A.data.fill_(999.0)
        with pytest.raises(RuntimeError, match="verification FAILED"):
            apply_delta(shards[2], _dense_verify_flush([("A", a1)], verify=True))


def test_inplace_transform_fused_slices_empty_delta_and_dtypes():
    """Covers in-place transforms, non-contiguous fused column slices, empty deltas,
    ``requires_grad=True`` parameters loaded under ``no_grad``, and bit-exact
    ``-0.0`` preservation across float64/float32/float16/bfloat16."""
    # 1. In-place transform (no second copy_ call)
    m_ip = _MambaLikeModel(shape=(4,), use_transform=True, inplace_transform=True)
    a0 = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float32)
    apply_delta(m_ip, _dense_verify_flush([("A", a0)], verify=False))
    apply_delta(
        m_ip,
        _indices_flush_from_entries(
            [("A", [4], torch.tensor([1], dtype=torch.int32), torch.tensor([1.5], dtype=torch.float32))]
        ),
    )
    expected_ip = -torch.exp(torch.tensor([0.0, 1.5, 2.0, 3.0], dtype=torch.float32))
    assert torch.equal(m_ip.A.data.view(torch.int32), expected_ip.view(torch.int32))

    # 2. Empty delta entry (nnz=0) must preserve live weights
    empty_flush = _indices_flush_from_entries(
        [("A", [4], torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.float32))]
    )
    apply_delta(m_ip, empty_flush)
    assert torch.equal(m_ip.A.data.view(torch.int32), expected_ip.view(torch.int32))

    # 3. Fused non-contiguous column slices + requires_grad=True under torch.no_grad()
    class _FusedColModel(torch.nn.Module):
        def __init__(self, dtype: torch.dtype):
            super().__init__()
            init = torch.tensor(
                [[1.0, -0.0, 2.0, -0.0], [3.0, 4.0, 5.0, 6.0]],
                dtype=torch.float32,
            ).to(dtype)
            self.fused = torch.nn.Parameter(init, requires_grad=True)

        def load_weights(self, weights):
            with torch.no_grad():
                for name, w in weights:
                    if name == "left":
                        self.fused.narrow(1, 0, 2).copy_(w)
                    elif name == "right":
                        self.fused.narrow(1, 2, 2).copy_(w)

    for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        fm = _FusedColModel(dtype)
        pre_bytes = fm.fused.detach().clone().view(torch.uint8)
        new_left = torch.tensor([9.0], dtype=torch.float32).to(dtype)
        new_right = torch.tensor([7.0], dtype=torch.float32).to(dtype)
        flush = _indices_flush_from_entries(
            [
                ("left", [2, 2], torch.tensor([0], dtype=torch.int32), new_left),
                ("right", [2, 2], torch.tensor([3], dtype=torch.int32), new_right),
            ]
        )
        apply_delta(fm, flush)
        got = fm.fused.detach()
        assert got[0, 0].float().item() == new_left.float().item()
        assert got[1, 3].float().item() == new_right.float().item()
        # Untouched -0.0 slots at (0, 1) and (0, 3) must remain bit-identical.
        got_bytes = got.view(torch.uint8)
        es = got.element_size()
        assert torch.equal(got_bytes[0, 1 * es : 2 * es], pre_bytes[0, 1 * es : 2 * es])
        assert torch.equal(got_bytes[0, 3 * es : 4 * es], pre_bytes[0, 3 * es : 4 * es])
        # Verify dense idempotence sweep works on non-contiguous column slices too.
        apply_delta(
            fm,
            _dense_verify_flush(
                [("left", got[:, :2].contiguous()), ("right", got[:, 2:].contiguous())],
                verify=True,
            ),
        )


def test_masked_apply_rollback_on_loader_exception():
    """An exception mid-load must restore touched parameters to their pre-load
    values (no NaN leakage) and unpatch ``Tensor.copy_`` / ``Tensor.fill_``."""
    import pytest

    orig_copy = torch.Tensor.copy_
    orig_fill = torch.Tensor.fill_

    class _CrashingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.A = torch.nn.Parameter(torch.tensor([-1.0, -2.0, -3.0, -4.0]))

        def load_weights(self, weights):
            for _, w in weights:
                self.A.data.copy_(w)
                raise RuntimeError("boom during transform")

    model = _CrashingModel()
    pre = model.A.data.clone()
    flush = _indices_flush_from_entries(
        [("A", [4], torch.tensor([0], dtype=torch.int32), torch.tensor([0.5], dtype=torch.float32))]
    )
    with pytest.raises(RuntimeError, match="boom during transform"):
        apply_delta(model, flush)

    assert torch.equal(model.A.data, pre)
    assert torch.Tensor.copy_ is orig_copy
    assert torch.Tensor.fill_ is orig_fill
