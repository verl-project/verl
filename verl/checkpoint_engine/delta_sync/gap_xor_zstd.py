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
"""CPU codec for the opt-in sharded wire. Both streams use byte offsets."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .encode import ByteStreamParam, DeltaFlush, checksum


def _zstd():
    try:
        import zstandard
    except ImportError as exc:
        raise ImportError(
            "gap_xor_zstd requires 'zstandard' on sender and receiver. Install with pip install zstandard"
        ) from exc
    return zstandard


def _pack_gaps(indices: np.ndarray) -> np.ndarray:
    # The virtual previous position is -1, so even index zero has a positive gap.
    gaps = np.diff(indices, prepend=np.int64(-1))
    if np.any(gaps <= 0):
        raise ValueError("delta positions must be distinct and nonnegative")
    lengths = np.ones(gaps.size, dtype=np.int8)
    for shift in range(7, 63, 7):
        more = gaps >= (1 << shift)
        if not more.any():
            break
        lengths += more
    ends = lengths.cumsum()
    out = np.empty(ends[-1] if ends.size else 0, dtype=np.uint8)
    starts = ends - lengths
    for k in range(int(lengths.max(initial=0))):
        active = lengths > k
        out[starts[active] + k] = ((gaps[active] >> (7 * k)) & 127) | ((lengths[active] > k + 1).astype(np.uint8) << 7)
    return out


def _unpack_gaps(data: bytes, count: int, size: int) -> torch.Tensor:
    raw = np.frombuffer(data, dtype=np.uint8)
    ends = np.flatnonzero(raw < 128) + 1
    if ends.size != count or (raw.size and ends[-1] != raw.size):
        raise ValueError("invalid delta varint count")
    lengths = np.diff(ends, prepend=0)
    if np.any(lengths > 9) or np.any(raw[ends - 1] == 0):
        raise ValueError("invalid delta gap")
    starts = ends - lengths
    gaps = raw[starts].astype(np.int64) & 127
    for k in range(1, int(lengths.max(initial=0))):
        active = lengths > k
        gaps[active] |= (raw[starts[active] + k].astype(np.int64) & 127) << (7 * k)
    indices = gaps.cumsum() - 1
    if np.any(indices < 0) or np.any(indices >= size):
        raise ValueError("delta position out of bounds")
    return torch.from_numpy(indices)


class GapXorZstd:
    """Rank-zero HF-order mirror. Backend shard snapshots have already advanced at gather time."""

    def __init__(self):
        self.compressor = _zstd().ZstdCompressor(level=1)
        self.snapshots: dict[str, torch.Tensor] = {}

    def seed(self, name: str, flat: torch.Tensor) -> None:
        self.snapshots[name] = flat.detach().to("cpu", copy=True)

    def assemble(self, pieces) -> DeltaFlush:
        positions, values = bytearray(), bytearray()
        params = []
        for piece in pieces:
            snapshot = self.snapshots[piece.name]
            if (
                snapshot.numel() != math.prod(piece.shape)
                or snapshot.dtype != piece.val.dtype
                or snapshot.dtype != getattr(torch, piece.dtype_str)
            ):
                raise ValueError(f"delta shape or dtype mismatch for {piece.name}")
            base = snapshot.view(torch.uint8).reshape(snapshot.numel(), snapshot.element_size())
            idx, order = piece.idx.cpu().long().sort()
            new = piece.val.contiguous().view(torch.uint8).cpu().reshape(idx.numel(), base.size(1))[order]
            gaps = _pack_gaps(idx.numpy())
            planes = (base[idx] ^ new).T.contiguous().numpy()
            width = 8 if base.size(0) >= 1 << 31 else 4
            pos = self.compressor.compress(gaps)
            val = self.compressor.compress(planes)
            encoding = "gap_xor_zstd"
            if len(pos) + len(val) >= idx.numel() * width + new.numel():
                encoding = "indices"
                pos = idx.numpy().astype(np.int32 if width == 4 else np.int64, copy=False).tobytes()
                val = new.numpy().tobytes()
            base[idx] = new
            params.append(
                ByteStreamParam(
                    name=piece.name,
                    dtype=piece.dtype_str,
                    shape=list(piece.shape),
                    pos_width=width,
                    pos_start=len(positions),
                    pos_end=len(positions) + len(pos),
                    val_start=len(values),
                    val_end=len(values) + len(val),
                    encoding=encoding,
                    pos_raw_bytes=gaps.size if encoding == "gap_xor_zstd" else len(pos),
                    val_raw_bytes=new.numel(),
                )
            )
            positions.extend(pos)
            values.extend(val)

        def upload(blob):
            device = pieces[0].val.device
            return (
                torch.frombuffer(blob, dtype=torch.uint8).to(device)
                if blob
                else torch.empty(0, dtype=torch.uint8, device=device)
            )

        pos, val = upload(positions), upload(values)
        return DeltaFlush("gap_xor_zstd", params, pos, val, checksum(pos, val))


def decode_piece(positions: torch.Tensor, values: torch.Tensor, p: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Return sorted indices and rows of XOR bytes (absolute bytes for raw fallback)."""
    size = math.prod(p["shape"])
    width = getattr(torch, p["dtype"]).itemsize
    count, remainder = divmod(p["val_raw_bytes"], width)
    if remainder or not 0 <= count <= size:
        raise ValueError("invalid delta value length")
    pos = positions[p["pos_start"] : p["pos_end"]].cpu()
    val = values[p["val_start"] : p["val_end"]].cpu()
    if p["encoding"] == "indices":
        if p["pos_width"] not in (4, 8) or pos.numel() != count * p["pos_width"] or val.numel() != count * width:
            raise ValueError("invalid raw delta length")
        idx = pos.clone().view(torch.int32 if p["pos_width"] == 4 else torch.int64).long()
        if p["pos_raw_bytes"] != pos.numel() or torch.any((idx < 0) | (idx >= size)):
            raise ValueError("invalid raw delta positions")
        rows = val.reshape(count, width)
    elif p["encoding"] == "gap_xor_zstd":
        zstd = _zstd()

        def unpack(blob, length):
            frame = blob.numpy()
            if zstd.frame_content_size(frame) != length:
                raise ValueError("delta frame length mismatch")
            return zstd.ZstdDecompressor().decompress(frame, allow_extra_data=False)

        if not count <= p["pos_raw_bytes"] <= 9 * count:
            raise ValueError("invalid delta position length")
        idx = _unpack_gaps(unpack(pos, p["pos_raw_bytes"]), count, size)
        planes = unpack(val, count * width)
        rows = torch.frombuffer(bytearray(planes), dtype=torch.uint8).view(width, count).T
    else:
        raise ValueError(f"unsupported delta encoding: {p['encoding']!r}")
    return idx.to(values.device), rows.to(values.device)


class _PlanCopy(TorchDispatchMode):
    """Record sparse edits from a loader's view copies without retaining dense patches."""

    def __init__(self, patch, bits, mask):
        super().__init__()
        self.patch_ptr = patch.untyped_storage().data_ptr()
        self.dtype = patch.dtype
        self.bits = bits
        self.mask = mask
        self.updates = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        # VocabParallelEmbedding fills the padding tail even when it is empty.
        # Only skip a no-op on storage already validated as a copy destination.
        if func is torch.ops.aten.fill_.Scalar and args[1] == 0 and args[0].numel() == 0:
            tail = args[0]
            if any(tail.untyped_storage() is dst.untyped_storage() for dst, *_ in self.updates):
                return tail

        if func is not torch.ops.aten.copy_.default:
            # A view shares storage with the patch. Reject writes at dispatch
            # even under inference_mode, where version counters are unavailable.
            if func._schema.is_mutable:
                raise ValueError(f"gap_xor_zstd cannot apply an in-place loader transform: {func}")
            return func(*args, **(kwargs or {}))

        dst, src = args[:2]
        if (
            src.untyped_storage().data_ptr() != self.patch_ptr
            or dst.untyped_storage().data_ptr() == self.patch_ptr
            or dst.dtype != self.dtype
            or src.dtype != self.dtype
            or dst.shape != src.shape
            or dst.device != src.device
        ):
            raise ValueError("gap_xor_zstd requires a shape- and dtype-preserving copy from a patch view")

        # Keep only sparse edits across the flush. Raw fallback can write
        # zeros, so it needs the presence mask even for all-zero values.
        source = torch.atleast_1d(src.view(self.bits))
        present = source if self.mask is None else self.mask.as_strided(src.shape, src.stride(), src.storage_offset())
        index = torch.atleast_1d(present).nonzero(as_tuple=True)
        self.updates.append((torch.atleast_1d(dst.view(self.bits)), index, source[index], self.mask is None))
        return dst


def _plan_piece(model, positions, values, p):
    """Resolve SGLang's destination views without modifying live weights.

    Zero XOR bytes preserve unchanged elements, including arbitrary NaN payloads.
    Absolute fallback values need a separate presence mask. No floating-point
    operation may touch XOR bits, so only dtype-preserving views are supported.
    """
    idx, rows = decode_piece(positions, values, p)
    dtype = getattr(torch, p["dtype"])
    bits = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[dtype.itemsize]
    patch = torch.zeros(p["shape"], dtype=bits, device=values.device)
    patch.reshape(-1).view(torch.uint8).reshape(-1, dtype.itemsize)[idx] = rows
    mask = None
    if p["encoding"] == "indices":
        mask = torch.zeros_like(patch, dtype=torch.bool)
        mask.reshape(-1)[idx] = True

    patch = patch.view(dtype)
    with _PlanCopy(patch, bits, mask) as plan:
        model.load_weights([(p["name"], patch)])
    return plan.updates


@torch.no_grad()
def apply_flush(model, positions, values, params):
    """Preflight every decode and loader call before committing any sparse edits."""
    pending = []
    for p in params:
        pending.extend(_plan_piece(model, positions, values, p))

    for dst, index, update, xor in pending:
        if xor:
            dst[index] ^= update
        else:
            dst[index] = update
