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
"""CPU coverage for the optional sharded gap/XOR wire and SGLang apply."""

import asyncio
import json
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from verl.checkpoint_engine.delta_checkpoint_engine import DeltaShardedCheckpointEngine, _FlushPiece
from verl.checkpoint_engine.delta_sync.gap_xor_zstd import _pack_gaps, _unpack_gaps
from verl.workers.rollout.sglang.utils.delta_loader import apply_delta


class Model:
    def __init__(self, **weights):
        self.weights = {k: v.clone() for k, v in weights.items()}

    def load_weights(self, chunk):
        for name, src in chunk:
            # Emulate two TP views with nonzero offsets and noncontiguous slices.
            for dst, part in zip(self.weights[name].chunk(2, -1), src.chunk(2, -1), strict=True):
                dst.copy_(part)


def _seed(**weights):
    pytest.importorskip("zstandard")
    dtype = next(iter(weights.values())).dtype
    engine = DeltaShardedCheckpointEngine(bucket_size=1 << 20, encoding="gap_xor_zstd", rollout_dtype=dtype)
    engine.is_master = True
    engine._publish_values_flush = Mock()
    engine._release_staging_pool = Mock()
    engine._send_full_seed(iter(weights.items()))
    return engine


def _piece(name, new, idx):
    rows = new.view(torch.uint8).reshape(new.numel(), new.element_size())
    return _FlushPiece(
        name, str(new.dtype).removeprefix("torch."), list(new.shape), idx, rows[idx].view(new.dtype).flatten()
    )


def _wire(flush):
    spec = {"encoding": flush.encoding, "params": [vars(p) for p in flush.params], "checksum": flush.checksum}
    return [
        ("__delta_spec__", torch.tensor(list(json.dumps(spec).encode()), dtype=torch.uint8)),
        ("__positions__", flush.positions_cpu),
        ("__values__", flush.values_gpu),
    ]


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.int8, torch.uint8, torch.float8_e4m3fn]
)
@pytest.mark.parametrize("count", [0, 1, 100, 1000, 10000, 100000])
def test_bit_exact(dtype, count):
    rng = torch.Generator().manual_seed(9497)
    old = torch.randint(256, (100, 1000 * dtype.itemsize), dtype=torch.uint8, generator=rng).view(dtype)
    new = old.clone()
    idx = torch.randperm(old.numel(), generator=rng)[:count]
    # Includes arbitrary NaN payloads, infinities and signed zeros.
    new.view(torch.uint8).reshape(-1, dtype.itemsize)[idx] ^= torch.arange(1, dtype.itemsize + 1, dtype=torch.uint8)
    engine = _seed(w=old)
    model = Model(w=old)
    flush = engine._assemble_flush([_piece("w", new, idx)])
    assert flush.nnz == count
    assert flush.params[0].encoding == ("indices" if count <= 1 else "gap_xor_zstd")
    apply_delta(model, _wire(flush))
    assert torch.equal(model.weights["w"].view(torch.uint8), new.view(torch.uint8))


def test_mixed_fallback_then_xor_and_checksum():
    old = torch.zeros(4096, dtype=torch.bfloat16)
    engine = _seed(w=old)
    model = Model(w=old)
    old.fill_(1)
    idx = torch.arange(old.numel())
    flush = engine._assemble_flush([_piece("w", old, idx[:1]), _piece("w", old, idx[1:])])
    assert [p.encoding for p in flush.params] == ["indices", "gap_xor_zstd"]
    flush.values_gpu[0] ^= 1
    with pytest.raises(RuntimeError, match="checksum"):
        apply_delta(model, _wire(flush))
    assert not model.weights["w"].count_nonzero()
    flush.values_gpu[0] ^= 1
    apply_delta(model, _wire(flush))
    assert torch.equal(model.weights["w"], old)
    old.fill_(2)
    flush = engine._assemble_flush([_piece("w", old, idx)])
    apply_delta(model, _wire(flush))
    assert torch.equal(model.weights["w"], old)


def test_gap_boundaries_and_malformed_streams():
    idx = np.array([0, 127, 255, 16639, 2**32, 2**55], dtype=np.int64)
    assert _unpack_gaps(_pack_gaps(idx), len(idx), 2**56).tolist() == idx.tolist()
    for data in (b"\x00", b"\x80", b"\x80\x00", b"\x80" * 9 + b"\x01", b"\x04"):
        with pytest.raises(ValueError):
            _unpack_gaps(data, 1, 3)


def test_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "zstandard", None)
    assert DeltaShardedCheckpointEngine(bucket_size=1024).encoding == "indices"
    with pytest.raises(ImportError, match="pip install zstandard"):
        DeltaShardedCheckpointEngine(bucket_size=1024, encoding="gap_xor_zstd")


@pytest.mark.parametrize("scale", [0.01, 0.02, 0.05])
def test_bf16_step_payload(scale):
    rng = torch.Generator().manual_seed(9497)
    old = (torch.randn(1 << 20, generator=rng) * scale).bfloat16()
    new = (old.float() + torch.randn(old.shape, generator=rng) * 1e-5).bfloat16()
    idx = (old != new).nonzero().flatten()
    pieces = [_piece("w", new, idx)]
    raw = DeltaShardedCheckpointEngine(bucket_size=1 << 24)._assemble_flush(pieces)
    coded = _seed(w=old)._assemble_flush(pieces)
    model = Model(w=old)
    apply_delta(model, _wire(coded))
    assert torch.equal(model.weights["w"], new)
    print(
        f"scale={scale} nnz={coded.nnz} indices={raw.wire_bytes} coded={coded.wire_bytes} "
        f"ratio={raw.wire_bytes / coded.wire_bytes:.2f}"
    )
    assert coded.wire_bytes * 2 < raw.wire_bytes


def test_sender_to_loader(monkeypatch):
    import verl.checkpoint_engine.delta_checkpoint_engine as module

    monkeypatch.setattr(module, "get_device_name", lambda: "cpu")
    old = torch.zeros(8192, dtype=torch.bfloat16)
    engine = _seed(w=old)
    engine.rank = 0
    engine._shard_seeded = True
    engine.socket = Mock()
    sent = []
    engine._bcast_send = sent.append
    model = Model(w=old)
    backend = Mock()
    idx = torch.arange(0, old.numel(), 2)
    new = old.clone()
    new[idx] = 1
    row = ([("w", new.shape)], "bfloat16", torch.tensor([idx.numel()]), idx, new[idx], None)
    backend.get_per_tensor_param_delta_shard.return_value = (iter([row]), None)
    metrics = asyncio.run(engine.send_weights(backend))
    meta = engine.socket.send_pyobj.call_args.args[0]
    assert meta["encoding"] == meta["spec"]["encoding"] == "gap_xor_zstd"
    assert meta["val_dtype"] == "uint8"
    assert [x.numel() for x in sent] == [meta["pos_numel"], meta["val_numel"]]
    assert metrics["checkpoint_engine/payload_mbytes"] == sum(x.nbytes for x in sent) / (1 << 20)
    spec = torch.tensor(list(json.dumps(meta["spec"]).encode()), dtype=torch.uint8)
    apply_delta(model, [("__delta_spec__", spec), ("__positions__", sent[0]), ("__values__", sent[1])])
    assert torch.equal(model.weights["w"], new)


def test_reject_transformed_copy_and_wrong_frame_length():
    old = torch.zeros(1024)
    engine = _seed(w=old)
    flush = engine._assemble_flush([_piece("w", old + 1, torch.arange(old.numel()))])
    model = Mock()
    model.load_weights.side_effect = lambda chunk: old.copy_(chunk[0][1].clone())
    with pytest.raises(ValueError, match="patch view"):
        apply_delta(model, _wire(flush))
    assert not old.count_nonzero()
    flush.params[0].pos_raw_bytes += 1
    with pytest.raises(ValueError, match="frame length"):
        apply_delta(model, _wire(flush))


@pytest.mark.parametrize("via_view", [False, True])
@torch.inference_mode()
def test_reject_in_place_norm_transform_before_copy(via_view):
    # Gemma v1 stores the HF norm plus one in its live weights.
    norm = torch.zeros(1024, dtype=torch.bfloat16)
    live = torch.ones_like(norm)
    flush = _seed(norm=norm)._assemble_flush([_piece("norm", norm + 0.25, torch.arange(norm.numel()))])
    assert flush.params[0].encoding == "gap_xor_zstd"

    def load_weights(chunk):
        patch = chunk[0][1]
        target = patch[::2] if via_view else patch
        target += 1.0
        live.copy_(patch)

    with pytest.raises(ValueError, match="in-place"):
        apply_delta(Mock(load_weights=load_weights), _wire(flush))
    assert torch.equal(live, torch.ones_like(norm))


@pytest.mark.parametrize("cache_halves", [False, True])
def test_fused_destination_rejects_entire_flush_before_live_writes(cache_halves):
    left, right = "model.layers.0.attn.wq_a.weight", "model.layers.0.attn.wkv.weight"
    old = torch.zeros(1024, dtype=torch.bfloat16)
    plain, fused = old.clone(), torch.cat([old, old])
    engine = _seed(**{"plain": old, left: old, right: old})
    flush = engine._assemble_flush(
        [_piece(name, old + 1, torch.arange(old.numel())) for name in ("plain", left, right)]
    )

    halves = {}

    def load_weights(chunk):
        weights = dict(chunk)
        if "plain" in weights:
            plain.copy_(weights.pop("plain"))
        if not weights:
            return
        halves.update(weights)
        if left not in halves or right not in halves:
            if cache_halves:
                return
            raise ValueError("fused destination requires both halves in one call")
        fused.copy_(torch.cat([halves[left], halves[right]]))

    with pytest.raises(ValueError, match="patch view" if cache_halves else "fused destination"):
        apply_delta(Mock(load_weights=load_weights), _wire(flush))
    assert torch.equal(plain, old)
    assert not fused.count_nonzero()


@pytest.mark.parametrize("padding", [None, 0, 1], ids=["empty", "zero-row", "nonzero-row"])
@torch.inference_mode()
def test_vocab_embedding_destination_padding(padding):
    old = torch.zeros(64, 16, dtype=torch.bfloat16)
    new = old + 1
    flush = _seed(w=old)._assemble_flush([_piece("w", new, torch.arange(old.numel()))])
    live = old[32:].clone()
    if padding is not None:
        live = torch.cat([live, torch.full_like(live[:1], padding)])
    before = live.clone()

    def load_weights(chunk):
        # VocabParallelEmbedding and ParallelLMHead unconditionally fill the tail.
        shard = chunk[0][1].narrow(0, 32, 32)
        live[: shard.shape[0]].data.copy_(shard)
        live[shard.shape[0] :].data.fill_(0)

    model = Mock(load_weights=load_weights)
    if padding is None:
        apply_delta(model, _wire(flush))
        assert torch.equal(live, new[32:])
    else:
        with pytest.raises(ValueError, match="in-place"):
            apply_delta(model, _wire(flush))
        assert torch.equal(live, before)


@pytest.mark.parametrize("target", ["patch", "empty-patch-view", "unrelated-empty"])
def test_reject_fill_outside_recorded_destination(target):
    old = torch.zeros(1024)
    live = old.clone()
    flush = _seed(w=old)._assemble_flush([_piece("w", old + 1, torch.arange(old.numel()))])

    def load_weights(chunk):
        patch = chunk[0][1]
        live.copy_(patch)
        tails = {"patch": patch[::2], "empty-patch-view": patch[1024:], "unrelated-empty": old[1024:]}
        tails[target].fill_(0)

    with pytest.raises(ValueError, match="in-place"):
        apply_delta(Mock(load_weights=load_weights), _wire(flush))
    assert torch.equal(live, old)
