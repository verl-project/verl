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
"""In-process sparse delta apply for SGLang, loaded via ``--custom-weight-loader``.

SGLang's ``update_weights_from_tensor`` supports pluggable loaders: when the
request's ``load_format`` names an import path registered in
``--custom-weight-loader``, SGLang ``dynamic_import``s it **inside every TP
worker process** and calls ``loader(model, named_tensors)``. That is exactly
the hook a sparse delta needs: the delta payload is decoded and applied *in
place* onto SGLang's live weights (masked overwrite of only the changed
positions), so the receiver never stages a full-model mirror anywhere —
peak memory is one decode chunk, independent of model size — and no SGLang
fork or patch is required.

Wire contract (what the delta checkpoint engine sends per flush):

* ``__delta_spec__`` — uint8 tensor holding a JSON manifest
  ``{"encoding", "params": [DeltaParam-dict...], "checksum"}``.
* ``__positions__`` — uint8 blob of packed positions (per-param slices are
  byte offsets ``pos_start:pos_end``; ``pos_width`` selects int32 or int64
  absolute positions).
* ``__values__``  — the changed values in the flush's (uniform) dtype;
  per-param slices are element offsets ``val_start:val_end``.

Register at server launch (verl config)::

    +actor_rollout_ref.rollout.engine_kwargs.sglang.custom_weight_loader='["verl.workers.rollout.sglang.utils.delta_loader.apply_delta"]'
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager

import torch

logger = logging.getLogger(__name__)

# Cap on the densified tensors handed to one model.load_weights call, matching
# SGLang's own delta-apply chunking default.
CHUNK_BYTES = 512 << 20

# Import path callers pass as both --custom-weight-loader and load_format.
LOADER_FQN = "verl.workers.rollout.sglang.utils.delta_loader.apply_delta"


def apply_delta(model: torch.nn.Module, named_tensors: Iterable[tuple[str, torch.Tensor]]) -> None:
    """Decode one sparse delta flush and masked-apply it onto ``model`` in place."""
    from verl.checkpoint_engine.delta_sync.encode import checksum as _checksum

    tensors = dict(named_tensors)
    spec = json.loads(bytes(tensors["__delta_spec__"].cpu().numpy().tobytes()).decode())
    values = tensors["__values__"]
    positions = tensors.get("__positions__")
    if positions is None:  # values-only flush (the seed) carries no positions
        positions = torch.empty(0, dtype=torch.uint8, device=values.device)

    got = _checksum(positions, values)
    if got != int(spec["checksum"]):
        raise RuntimeError(
            f"delta checksum mismatch in sglang loader: got {got}, expected {spec['checksum']}; "
            "indicates corruption between sender encode and receiver apply"
        )

    if spec["encoding"] == "dense":
        if spec.get("verify"):
            _verify_dense(model, spec["params"], values, bool(spec.get("is_last")))
            return
        _apply_dense(model, spec["params"], values)
        return

    encoding = spec["encoding"]
    chunk: list[tuple[str, torch.Tensor]] = []
    chunk_names: set[str] = set()
    chunk_bytes = 0
    for p in spec["params"]:
        t = _decode_one(encoding, positions, values, p)
        nbytes = t.numel() * t.element_size()
        if chunk and (chunk_bytes + nbytes > CHUNK_BYTES or p["name"] in chunk_names):
            _apply_masked_chunk(model, chunk)
            chunk, chunk_names, chunk_bytes = [], set(), 0
        chunk.append((p["name"], t))
        chunk_names.add(p["name"])
        chunk_bytes += nbytes
    if chunk:
        _apply_masked_chunk(model, chunk)


def _apply_dense(model: torch.nn.Module, params: list[dict], values: torch.Tensor) -> None:
    """Apply a dense (full-coverage) flush: plain chunked load, no masking needed."""
    chunk: list[tuple[str, torch.Tensor]] = []
    chunk_bytes = 0
    for p in params:
        dtype = getattr(torch, p["dtype"])
        t = values[p["val_start"] : p["val_end"]].to(dtype).view(p["shape"])
        nbytes = t.numel() * t.element_size()
        if chunk and chunk_bytes + nbytes > CHUNK_BYTES:
            model.load_weights(chunk)
            chunk, chunk_bytes = [], 0
        chunk.append((p["name"], t))
        chunk_bytes += nbytes
    if chunk:
        model.load_weights(chunk)


_VERIFY_STATS: dict = {"params": 0, "pieces": []}


def _verify_dense(model: torch.nn.Module, params: list[dict], values: torch.Tensor, is_last: bool) -> None:
    """State-equivalence sweep, phrased as an IDEMPOTENCE check: replaying the
    trainer's FULL current weights onto an in-sync server must be a no-op. For
    each parameter we snapshot every ``copy_`` destination (the exact internal
    slices sglang's own ``load_weights`` name-mapping resolves) BEFORE the
    load, run the real load path -- including multi-stage loaders that first
    write raw values and then transform in place (e.g. mamba's
    ``A = -exp(A_log)`` composed loader) -- and bit-compare the post-load state
    against the snapshot. Any changed element means the server's
    delta-accumulated state disagreed with the trainer's; that fails loud.
    Comparing per copy_ call instead would false-positive on every
    transform-loaded param (raw-vs-transformed at each stage)."""
    orig_copy = torch.Tensor.copy_
    orig_fill = torch.Tensor.fill_

    by_param = _VERIFY_STATS.setdefault("by_param", {})
    for p in params:
        touched: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

        def record(dst: torch.Tensor, _touched=touched) -> None:
            if dst.numel() > 0:
                key = _snapshot_key(dst)
                if key not in _touched:
                    detached = dst.detach()
                    _touched[key] = (detached, detached.clone())

        def snap_then_copy_(self: torch.Tensor, src: torch.Tensor, *args, _record=record, **kwargs) -> torch.Tensor:
            _record(self)
            return orig_copy(self, src, *args, **kwargs)

        def snap_then_fill_(self: torch.Tensor, *args, _record=record, **kwargs) -> torch.Tensor:
            _record(self)
            return orig_fill(self, *args, **kwargs)

        torch.Tensor.copy_ = snap_then_copy_
        torch.Tensor.fill_ = snap_then_fill_
        try:
            _apply_dense(model, [p], values)
        finally:
            torch.Tensor.copy_ = orig_copy
            torch.Tensor.fill_ = orig_fill
        bad = 0
        for dst, pre in touched.values():
            if dst.is_floating_point() and dst.element_size() == 2:
                bad += int((dst.contiguous().view(torch.int16) != pre.contiguous().view(torch.int16)).sum())
            else:
                bad += int((dst != pre).sum())
        if bad:
            by_param[p["name"]] = by_param.get(p["name"], 0) + bad
        _VERIFY_STATS["pieces"].append(bad)
    _VERIFY_STATS["params"] += len(params)
    if is_last:
        total = sum(_VERIFY_STATS["pieces"])
        n = _VERIFY_STATS["params"]
        _VERIFY_STATS["params"] = 0
        _VERIFY_STATS["pieces"] = []
        offenders = _VERIFY_STATS.pop("by_param", {})
        top = sorted(offenders.items(), key=lambda kv: -kv[1])[:12]
        logger.warning("DELTA-VERIFY sweep: params=%d mismatch_elems=%d offenders=%s", n, total, top)
        if total:
            raise RuntimeError(
                f"delta state verification FAILED: {total} elements differ between the "
                f"server's delta-accumulated weights and the trainer's full export; "
                f"top offenders: {top}"
            )


def _decode_indices(positions: torch.Tensor, p: dict) -> torch.Tensor:
    """Reinterpret the packed positions without narrowing a large HF slot."""
    width = p.get("pos_width", 4)
    if width not in (4, 8):
        raise ValueError(f"unsupported delta position width: {width}")
    pos_b = positions[p["pos_start"] : p["pos_end"]]
    # An odd count of int32 positions can precede an int64 piece. A contiguous
    # slice can still have a storage offset unsuitable for view(dtype).
    if pos_b.storage_offset() % width:
        pos_b = pos_b.clone()
    return pos_b.view(torch.int64 if width == 8 else torch.int32).long()


def _decode_one(encoding: str, positions: torch.Tensor, values: torch.Tensor, p: dict) -> torch.Tensor:
    """Densify one param's sparse delta into a full-shape NaN-masked tensor."""
    numel = math.prod(p["shape"])
    dtype = getattr(torch, p["dtype"])
    flat = torch.full((numel,), float("nan"), dtype=dtype, device=values.device)
    vals = values[p["val_start"] : p["val_end"]]
    if vals.numel() == 0:
        return flat.view(p["shape"])

    if encoding == "indices":
        idx = _decode_indices(positions, p)
    else:
        raise ValueError(f"unsupported delta encoding: {encoding!r}")

    flat.index_copy_(0, idx, vals.to(dtype))
    return flat.view(p["shape"])


def _snapshot_key(tensor: torch.Tensor) -> tuple:
    """Identity key for a destination tensor view's memory footprint."""
    if tensor.is_contiguous():
        return (tensor.data_ptr(), tensor.numel(), tensor.dtype, True)
    return (tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, False)


class _CommitAfterEach:
    """Iterable wrapper that commits masked writes after each yielded entry."""

    def __init__(self, items: list[tuple[str, torch.Tensor]], commit: Callable[[], None]) -> None:
        self._items = items
        self._commit = commit

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[tuple[str, torch.Tensor]]:
        for item in self._items:
            yield item
            self._commit()


def _apply_masked_chunk(model: torch.nn.Module, chunk: list[tuple[str, torch.Tensor]]) -> None:
    """Apply one sparse chunk under ``_masked_copy``, committing after each item."""
    with _masked_copy() as commit:
        model.load_weights(_CommitAfterEach(chunk, commit))


@contextmanager
def _masked_copy() -> Iterator[Callable[[], None]]:
    """Temporarily preserve pre-load values wherever a sparse load leaves NaN.

    SGLang's per-model ``load_weights`` writes parameters through
    ``Tensor.copy_`` (multi-element tensors and narrowed TP slices) or
    ``Tensor.fill_`` (1-element shards in ``default_weight_loader``), and
    multi-stage loaders such as Mamba's ``composed_weight_loader`` apply a
    second write that transforms the loaded raw values in place (e.g.
    ``A = -exp(A_log)``).

    Snapshotting each floating-point destination on its first write lets NaN
    sentinels propagate intact through intermediate transform stages, and
    restores untouched (still-NaN) positions when ``commit`` runs.
    """
    orig_copy = torch.Tensor.copy_
    orig_fill = torch.Tensor.fill_
    touched: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def record(dst: torch.Tensor) -> None:
        if dst.is_floating_point() and dst.numel() > 0:
            key = _snapshot_key(dst)
            if key not in touched:
                detached = dst.detach()
                touched[key] = (detached, detached.clone())

    def commit() -> None:
        if not touched:
            return
        # Sync-free masked restore: ``torch.where`` stays on-stream without
        # triggering a device->host sync per parameter -- ruinous for MoE
        # flushes carrying >10k per-expert entries.
        with torch.no_grad():
            for dst, pre in touched.values():
                orig_copy(dst, torch.where(torch.isnan(dst), pre, dst))
        touched.clear()

    def masked_copy_(self: torch.Tensor, src: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        record(self)
        return orig_copy(self, src, *args, **kwargs)

    def masked_fill_(self: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        record(self)
        return orig_fill(self, *args, **kwargs)

    torch.Tensor.copy_ = masked_copy_
    torch.Tensor.fill_ = masked_fill_
    try:
        yield commit
        commit()
    except BaseException:
        with torch.no_grad():
            for dst, pre in reversed(touched.values()):
                orig_copy(dst, pre)
        touched.clear()
        raise
    finally:
        torch.Tensor.copy_ = orig_copy
        torch.Tensor.fill_ = orig_fill
