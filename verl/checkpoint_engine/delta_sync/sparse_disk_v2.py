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
"""Wire-compatible ``sparse_disk/2`` bitwise-XOR and ``SDZ1`` delta codec.

Implements the exact ``sparse_disk/1`` and ``sparse_disk/2`` patch file format
consumed by vLLM's ``SparseDiskWeightTransferEngine`` without requiring ``vllm``
to be installed in the trainer environment:

1. **Bitwise-XOR & Replace Diffing** (:func:`diff_sparse_patches_iter`,
   :func:`diff_sparse_patches`): diffs checkpoint-coordinate tensors in raw bit
   space (``old_bits ^ new_bits``) via same-width integer views, coalesces dirty
   elements to ``block_bytes`` boundaries (e.g. 32B blocks), and switches to
   dense zero-index payloads whenever sparse ``(index, value)`` pairs exceed
   dense storage or ``dense_fallback_ratio``.
2. **SDZ1 Streaming Compression** (:func:`encode_sparse_patches_to_file`,
   :func:`encode_sparse_patches_bytes`, :func:`save_sparse_patches`,
   :func:`open_patch_file`): wraps the serialized ``safetensors`` payload in a
   5-byte ``b"SDZ1" + bytes([codec])`` header compressed with multi-threaded
   Zstandard (``codec=1``) or zlib (``codec=2``).
3. **Fail-Closed SHA-256 Digests** (:func:`tensor_sha256`,
   :func:`compute_tensor_digests_parallel`, :func:`apply_patch_file_to_state`):
   records per-tensor ``base_sha256`` and ``target_sha256`` digests in patch
   metadata and verifies them before and after mutation.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import io
import json
import math
import os
import tempfile
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from safetensors import safe_open
from safetensors.torch import save, save_file

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None  # type: ignore[assignment]

try:
    import zstandard as _zstd  # type: ignore[import-not-found]
except ImportError:
    _zstd = None

__all__ = [
    "CODEC_ZLIB",
    "CODEC_ZSTD",
    "COMPRESSED_MAGIC",
    "DeltaDiffStats",
    "FORMAT_V1",
    "FORMAT_V2",
    "MAX_DECOMPRESSED_PATCH_BYTES",
    "SparseWeightPatch",
    "apply_patch_file_to_state",
    "compute_tensor_digests_parallel",
    "diff_sparse_patches",
    "diff_sparse_patches_iter",
    "encode_sparse_patches_bytes",
    "encode_sparse_patches_to_file",
    "has_zstd",
    "is_frozen_tensor",
    "open_patch_file",
    "patch_file",
    "save_sparse_patches",
    "tensor_sha256",
]

CompressionMode = Literal["none", "auto", "zstd", "zlib"]
DiffMode = Literal["replace", "xor"]

FORMAT_V1 = "sparse_disk/1"
FORMAT_V2 = "sparse_disk/2"
COMPRESSED_MAGIC = b"SDZ1"
CODEC_ZSTD = 1
CODEC_ZLIB = 2
MAX_DECOMPRESSED_PATCH_BYTES = 512 << 30

_INT_VIEWS: dict[int, torch.dtype] = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
_STREAM_CHUNK = 8 << 20
_IN_MEMORY_SERIALIZE_MAX_BYTES = 4 << 30
_MAX_AUTO_ZSTD_THREADS = 16


@dataclass
class SparseWeightPatch:
    """Checkpoint-coordinate patch entry wire-compatible with vLLM ``SparseWeightPatch``."""

    name: str
    indices: torch.Tensor
    values: torch.Tensor
    full_shape: tuple[int, ...]


@dataclass
class DeltaDiffStats:
    """Telemetry summary produced by a single delta diff pass."""

    total_tensors: int = 0
    frozen_tensors: int = 0
    unchanged_tensors: int = 0
    changed_tensors: int = 0
    sparse_tensors: int = 0
    dense_fallback_tensors: int = 0
    total_bytes: int = 0
    changed_raw_bytes: int = 0
    uncompressed_patch_bytes: int = 0


def has_zstd() -> bool:
    """Return whether Python ``zstandard`` codec support is available in this runtime."""
    return _zstd is not None


def is_frozen_tensor(name: str, frozen_prefixes: tuple[str, ...]) -> bool:
    """Return whether ``name`` matches any configured ``frozen_prefixes`` substring."""
    return bool(frozen_prefixes) and any(prefix in name for prefix in frozen_prefixes)


def patch_file(patch_dir: str | Path, version: int) -> Path:
    """Canonical ``sparse_disk`` patch path for ``version`` (``patch-{version:012d}.safetensors``)."""
    if version < 1 or version > 10**12 - 1:
        raise ValueError(f"patch version must be in [1, 999999999999], got {version}")
    return Path(patch_dir) / f"patch-{version:012d}.safetensors"


def _to_cpu_contig(t: torch.Tensor) -> torch.Tensor:
    return t.detach() if (t.device.type == "cpu" and t.is_contiguous()) else t.detach().contiguous().cpu()


def _cpu_contiguous_sha256(cpu_t: torch.Tensor) -> str:
    return hashlib.sha256(cpu_t.reshape(-1).view(torch.uint8).numpy()).hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    """Raw little-endian byte SHA-256 digest of a tensor across any dtype (including BF16/FP8)."""
    return _cpu_contiguous_sha256(_to_cpu_contig(t))


def compute_tensor_digests_parallel(
    items: Sequence[tuple[str, torch.Tensor]],
    *,
    max_workers: int = 8,
) -> dict[str, str]:
    """Compute per-tensor SHA-256 digests in parallel over zero-copy CPU ``uint8`` views."""
    cpu_items = [(name, _to_cpu_contig(t)) for name, t in items if t.numel() > 0]
    if not cpu_items:
        return {}
    workers = max(1, min(int(max_workers), len(cpu_items)))
    if workers <= 1:
        return {name: _cpu_contiguous_sha256(cpu_t) for name, cpu_t in cpu_items}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="verl_sha256") as pool:
        futs = [(name, pool.submit(_cpu_contiguous_sha256, cpu_t)) for name, cpu_t in cpu_items]
        return {name: fut.result() for name, fut in futs}


def _resolve_compression(compression: CompressionMode) -> Literal["none", "zstd", "zlib"]:
    if compression not in ("none", "auto", "zstd", "zlib"):
        raise ValueError(
            f"Unsupported sparse_disk compression {compression!r}; expected 'none', 'auto', 'zstd', or 'zlib'"
        )
    if compression == "zstd" and _zstd is None:
        raise RuntimeError("compression='zstd' requires the `zstandard` package.")
    if compression == "auto":
        return "zstd" if _zstd is not None else "zlib"
    return compression


def _make_zstd_compressor(level: int, threads: int = -1) -> Any:
    assert _zstd is not None
    resolved_threads = min(os.cpu_count() or 1, _MAX_AUTO_ZSTD_THREADS) if threads < 0 else int(threads)
    if resolved_threads > 1:
        with contextlib.suppress(TypeError, ValueError, _zstd.ZstdError):
            return _zstd.ZstdCompressor(level=level, threads=resolved_threads)
    return _zstd.ZstdCompressor(level=level)


def _write_compressed_bytes(
    dst: Any,
    raw: bytes,
    resolved: Literal["none", "zstd", "zlib"],
    *,
    level: int = 3,
    zstd_threads: int = -1,
) -> None:
    if resolved == "none":
        dst.write(raw)
        return
    view = memoryview(raw)
    if resolved == "zstd":
        dst.write(COMPRESSED_MAGIC + bytes([CODEC_ZSTD]))
        cctx = _make_zstd_compressor(level=level, threads=zstd_threads)
        with cctx.stream_writer(dst, closefd=False) as writer:
            for off in range(0, len(view), _STREAM_CHUNK):
                writer.write(view[off : off + _STREAM_CHUNK])
        return
    dst.write(COMPRESSED_MAGIC + bytes([CODEC_ZLIB]))
    comp = zlib.compressobj(level=min(level, 6))
    for off in range(0, len(view), _STREAM_CHUNK):
        if chunk := comp.compress(view[off : off + _STREAM_CHUNK]):
            dst.write(chunk)
    if tail := comp.flush():
        dst.write(tail)


def _stream_decompress_to_file(
    src_path: Path,
    codec: int,
    dst_path: Path,
    *,
    max_decompressed_bytes: int = MAX_DECOMPRESSED_PATCH_BYTES,
) -> None:
    written = 0

    def _emit(out_f: Any, buf: bytes) -> None:
        nonlocal written
        if not buf:
            return
        written += len(buf)
        if written > max_decompressed_bytes:
            raise ValueError(f"{src_path}: decompressed SDZ1 size exceeds limit {max_decompressed_bytes} bytes")
        out_f.write(buf)

    with open(src_path, "rb") as src_f, open(dst_path, "wb") as dst_f:
        src_f.seek(5)
        if codec == CODEC_ZSTD:
            if _zstd is None:
                raise RuntimeError(f"{src_path}: zstd-compressed patch requires `zstandard`.")
            with _zstd.ZstdDecompressor().stream_reader(src_f, read_size=_STREAM_CHUNK) as reader:
                while chunk := reader.read(_STREAM_CHUNK):
                    _emit(dst_f, chunk)
        elif codec == CODEC_ZLIB:
            decomp = zlib.decompressobj()
            while chunk := src_f.read(_STREAM_CHUNK):
                out = decomp.decompress(chunk)
                if decomp.unused_data:
                    raise zlib.error("unexpected trailing data after zlib stream")
                _emit(dst_f, out)
            _emit(dst_f, decomp.flush())
            if not decomp.eof:
                raise zlib.error("truncated zlib stream")
            if decomp.unused_data:
                raise zlib.error("unexpected trailing data after zlib stream")
        else:
            raise ValueError(f"{src_path}: unknown SDZ1 compression codec {codec}")


def _patch_cache_key(path: Path) -> tuple[str, str]:
    resolved = path.resolve()
    st = resolved.stat()
    h = hashlib.sha256(f"{resolved}|{st.st_ino}|{st.st_size}|{st.st_mtime_ns}|".encode())
    with open(resolved, "rb") as f:
        h.update(f.read(4096))
        if st.st_size > 4096:
            f.seek(max(0, st.st_size - 4096))
            h.update(f.read(4096))
    dir_hash = hashlib.sha256(str(resolved.parent).encode()).hexdigest()[:16]
    return dir_hash, f"{dir_hash}_{h.hexdigest()[:24]}"


@contextlib.contextmanager
def open_patch_file(path: str | Path) -> Iterator[Any]:
    """Open either a raw ``safetensors`` patch or a compressed ``SDZ1`` patch file."""
    p = Path(path)
    with open(p, "rb") as f:
        magic = f.read(5)
    if len(magic) == 5 and magic[:4] == COMPRESSED_MAGIC:
        codec = magic[4]
        if _fcntl is not None:
            uid = os.getuid() if hasattr(os, "getuid") else 0
            base_dir = os.environ.get("VLLM_SPARSE_DISK_CACHE_DIR") or tempfile.gettempdir()
            cache_root = Path(base_dir) / f"vllm_sparse_disk_{uid}"
            cache_root.mkdir(parents=True, exist_ok=True)
            dir_hash, key = _patch_cache_key(p)
            cached = cache_root / f"{key}.safetensors"
            with open(cache_root / f"{dir_hash}.lock", "a+b") as lock_f:
                _fcntl.flock(lock_f.fileno(), _fcntl.LOCK_EX)
                try:
                    if not cached.exists():
                        tmp = cache_root / f"{key}.{os.getpid()}.tmp"
                        try:
                            _stream_decompress_to_file(p, codec, tmp)
                            os.replace(tmp, cached)
                            for entry in cache_root.glob(f"{dir_hash}_*.safetensors"):
                                if entry != cached:
                                    with contextlib.suppress(OSError):
                                        entry.unlink()
                        except BaseException:
                            with contextlib.suppress(OSError):
                                tmp.unlink()
                            raise
                    _fcntl.flock(lock_f.fileno(), _fcntl.LOCK_SH)
                    with safe_open(cached, framework="pt") as sf:
                        yield sf
                finally:
                    _fcntl.flock(lock_f.fileno(), _fcntl.LOCK_UN)
            return
        with tempfile.TemporaryDirectory(prefix="verl_sdz1_") as tmpdir:
            dst = Path(tmpdir) / "patch.safetensors"
            _stream_decompress_to_file(p, codec, dst)
            with safe_open(dst, framework="pt") as sf:
                yield sf
        return
    with safe_open(p, framework="pt") as sf:
        yield sf


def diff_sparse_patches_iter(
    pairs: Iterable[tuple[str, torch.Tensor | None, torch.Tensor]],
    *,
    mode: DiffMode = "xor",
    block_bytes: int = 32,
    frozen_prefixes: tuple[str, ...] = (),
    dense_fallback: bool = True,
    dense_fallback_ratio: float | None = None,
    compute_digests: bool = True,
    explicit_base_digests: Mapping[str, str] | None = None,
    known_base_digests: Mapping[str, str] | None = None,
    digest_workers: int = 8,
    on_changed_cpu_tensor: Callable[[str, torch.Tensor], None] | None = None,
    stats: DeltaDiffStats | None = None,
) -> tuple[list[SparseWeightPatch], dict[str, str], dict[str, str]]:
    """Stream ``(name, base_tensor_or_None, new_tensor)`` triples and build patches.

    Reuses ``known_base_digests`` in :math:`O(1)` when provided and overlaps
    ``target_sha256`` hashing across ``digest_workers`` CPU threads.
    """
    if mode not in ("replace", "xor"):
        raise ValueError(f"Unsupported diff mode {mode!r}; expected 'replace' or 'xor'")
    if block_bytes <= 0:
        raise ValueError(f"block_bytes must be positive, got {block_bytes}")
    if dense_fallback_ratio is not None and not (0.0 < float(dense_fallback_ratio) <= 1.0):
        raise ValueError(f"dense_fallback_ratio must be in (0.0, 1.0], got {dense_fallback_ratio}")

    patches: list[SparseWeightPatch] = []
    base_digests: dict[str, str] = {}
    target_digests: dict[str, str] = {}
    seen: set[str] = set()
    st = stats if stats is not None else DeltaDiffStats()

    eff_workers = max(1, int(digest_workers)) if compute_digests else 1
    hash_pool = (
        concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers, thread_name_prefix="verl_diff_sha")
        if (compute_digests and eff_workers > 1)
        else None
    )
    base_futs: list[tuple[str, concurrent.futures.Future[str]]] = []
    target_futs: list[tuple[str, concurrent.futures.Future[str]]] = []

    def _schedule_digest(
        t_name: str,
        cpu_t: torch.Tensor,
        futs: list[tuple[str, concurrent.futures.Future[str]]],
        out: dict[str, str],
    ) -> None:
        if hash_pool is not None:
            futs.append((t_name, hash_pool.submit(_cpu_contiguous_sha256, cpu_t)))
        else:
            out[t_name] = _cpu_contiguous_sha256(cpu_t)

    try:
        for name, base_t, new_t in pairs:
            if name in seen:
                raise ValueError(f"{name} appears twice in diff pairs")
            seen.add(name)
            st.total_tensors += 1
            tensor_nbytes = int(new_t.numel()) * int(new_t.element_size())
            st.total_bytes += tensor_nbytes

            if is_frozen_tensor(name, frozen_prefixes):
                st.frozen_tensors += 1
                continue

            elem_size = new_t.element_size()
            if elem_size not in _INT_VIEWS:
                raise ValueError(f"Unsupported element size {elem_size} for {name!r}")
            if base_t is not None and (base_t.shape != new_t.shape or base_t.dtype != new_t.dtype):
                raise ValueError(
                    f"Tensor {name!r} mismatch: base=({tuple(base_t.shape)}, {base_t.dtype}) "
                    f"vs new=({tuple(new_t.shape)}, {new_t.dtype})"
                )
            if new_t.numel() == 0:
                st.unchanged_tensors += 1
                continue

            full_shape = tuple(int(d) for d in new_t.shape)
            n_elems = int(new_t.numel())
            index_dtype = torch.int64 if n_elems >= 2**31 else torch.int32
            index_bytes = 8 if index_dtype == torch.int64 else 4

            if base_t is None:
                if mode != "replace":
                    raise ValueError(f"base_tensor is None for {name!r}, which requires mode='replace'")
                cpu_new = _to_cpu_contig(new_t)
                if on_changed_cpu_tensor is not None:
                    on_changed_cpu_tensor(name, cpu_new)
                if compute_digests:
                    _schedule_digest(name, cpu_new, target_futs, target_digests)
                    if explicit_base_digests is not None and name in explicit_base_digests:
                        base_digests[name] = explicit_base_digests[name]
                if dense_fallback:
                    patches.append(SparseWeightPatch(name, torch.empty(0, dtype=index_dtype), cpu_new, full_shape))
                    st.dense_fallback_tensors += 1
                    st.uncompressed_patch_bytes += tensor_nbytes
                else:
                    patches.append(
                        SparseWeightPatch(
                            name, torch.arange(n_elems, dtype=index_dtype), cpu_new.reshape(-1), full_shape
                        )
                    )
                    st.sparse_tensors += 1
                    st.uncompressed_patch_bytes += n_elems * (index_bytes + elem_size)
                st.changed_tensors += 1
                st.changed_raw_bytes += tensor_nbytes
                continue

            int_dt = _INT_VIEWS[elem_size]
            b_flat = base_t.detach().contiguous().view(-1).view(int_dt)
            n_flat = new_t.detach().contiguous().view(-1).view(int_dt)
            xor_flat = torch.bitwise_xor(b_flat, n_flat)
            if not bool((xor_flat != 0).any()):
                st.unchanged_tensors += 1
                continue

            st.changed_tensors += 1
            st.changed_raw_bytes += tensor_nbytes
            cpu_new_opt = _to_cpu_contig(new_t) if (compute_digests or on_changed_cpu_tensor is not None) else None
            if cpu_new_opt is not None and on_changed_cpu_tensor is not None:
                on_changed_cpu_tensor(name, cpu_new_opt)
            if compute_digests:
                assert cpu_new_opt is not None
                if known_base_digests is not None and name in known_base_digests:
                    base_digests[name] = known_base_digests[name]
                else:
                    _schedule_digest(name, _to_cpu_contig(base_t), base_futs, base_digests)
                _schedule_digest(name, cpu_new_opt, target_futs, target_digests)

            elems_per_block = block_bytes // elem_size
            use_blocks = elems_per_block > 1 and block_bytes % elem_size == 0 and n_elems % elems_per_block == 0
            if use_blocks:
                dirty_blocks = (xor_flat.view(-1, elems_per_block) != 0).any(dim=1)
                dirty_elems = int(dirty_blocks.sum()) * elems_per_block
            else:
                dirty_mask = xor_flat != 0
                dirty_elems = int(dirty_mask.sum())

            should_emit_dense = (
                dense_fallback
                and n_elems > 0
                and (
                    dirty_elems * (index_bytes + elem_size) >= n_elems * elem_size
                    or (dense_fallback_ratio is not None and dirty_elems >= n_elems * dense_fallback_ratio)
                )
            )
            if should_emit_dense:
                if mode == "replace" and cpu_new_opt is not None:
                    dense_cpu = cpu_new_opt
                else:
                    dense_vals = xor_flat if mode == "xor" else n_flat
                    dense_cpu = dense_vals.view(new_t.dtype).reshape(new_t.shape).cpu()
                patches.append(SparseWeightPatch(name, torch.empty(0, dtype=index_dtype), dense_cpu, full_shape))
                st.dense_fallback_tensors += 1
                st.uncompressed_patch_bytes += tensor_nbytes
                continue

            if use_blocks:
                dirty_block_idx = torch.nonzero(dirty_blocks, as_tuple=False).squeeze(1)
                offsets = torch.arange(elems_per_block, device=dirty_block_idx.device, dtype=torch.int64)
                indices = (
                    dirty_block_idx.to(torch.int64).unsqueeze(1) * elems_per_block + offsets.unsqueeze(0)
                ).reshape(-1)
            else:
                indices = torch.nonzero(dirty_mask, as_tuple=False).squeeze(1)

            idx_out = indices.to(index_dtype)
            vals_int = xor_flat[indices] if mode == "xor" else n_flat[indices]
            patches.append(SparseWeightPatch(name, idx_out.cpu(), vals_int.view(new_t.dtype).cpu(), full_shape))
            st.sparse_tensors += 1
            st.uncompressed_patch_bytes += int(idx_out.numel()) * (index_bytes + elem_size)

        for t_name, fut in base_futs:
            base_digests[t_name] = fut.result()
        for t_name, fut in target_futs:
            target_digests[t_name] = fut.result()
    finally:
        if hash_pool is not None:
            hash_pool.shutdown(wait=True)

    return patches, base_digests, target_digests


def diff_sparse_patches(
    base_state: Mapping[str, torch.Tensor] | None,
    new_state: Mapping[str, torch.Tensor],
    *,
    mode: DiffMode = "xor",
    block_bytes: int = 32,
    frozen_prefixes: tuple[str, ...] = (),
    dense_fallback: bool = True,
    dense_fallback_ratio: float | None = None,
    compute_digests: bool = True,
    explicit_base_digests: Mapping[str, str] | None = None,
    known_base_digests: Mapping[str, str] | None = None,
    digest_workers: int = 8,
    stats: DeltaDiffStats | None = None,
) -> tuple[list[SparseWeightPatch], dict[str, str], dict[str, str]]:
    """Compute checkpoint-coordinate ``SparseWeightPatch`` entries between ``base_state`` and ``new_state``."""

    def _iter_pairs() -> Iterator[tuple[str, torch.Tensor | None, torch.Tensor]]:
        for name, new_t in new_state.items():
            if is_frozen_tensor(name, frozen_prefixes):
                yield name, None if base_state is None else base_state.get(name), new_t
            elif base_state is None:
                yield name, None, new_t
            else:
                if name not in base_state:
                    raise KeyError(f"Tensor {name!r} missing from base_state")
                yield name, base_state[name], new_t

    return diff_sparse_patches_iter(
        _iter_pairs(),
        mode=mode,
        block_bytes=block_bytes,
        frozen_prefixes=frozen_prefixes,
        dense_fallback=dense_fallback,
        dense_fallback_ratio=dense_fallback_ratio,
        compute_digests=compute_digests,
        explicit_base_digests=explicit_base_digests,
        known_base_digests=known_base_digests,
        digest_workers=digest_workers,
        stats=stats,
    )


def _prepare_sparse_safetensors_dict(
    patches: Iterable[SparseWeightPatch],
    *,
    mode: DiffMode = "replace",
    base_sha256: Mapping[str, str] | None = None,
    target_sha256: Mapping[str, str] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    if mode not in ("replace", "xor"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'replace' or 'xor'")

    groups: dict[torch.dtype, list[SparseWeightPatch]] = {}
    dense_patches: list[SparseWeightPatch] = []
    names: set[str] = set()
    for patch in patches:
        indices = patch.indices
        if indices.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"indices of {patch.name} must be int32 or int64")
        if patch.name in names:
            raise ValueError(f"{patch.name} is patched twice")
        names.add(patch.name)
        full_numel = math.prod(patch.full_shape)
        if indices.ndim == 1 and indices.numel() == 0 and full_numel > 0 and patch.values.numel() == full_numel:
            dense_patches.append(patch)
            continue
        if indices.ndim != 1 or indices.shape != patch.values.shape:
            raise ValueError(f"indices and values of {patch.name} must be 1-D and the same length")
        if indices.numel() and not (
            bool((indices[1:] > indices[:-1]).all()) and int(indices[0]) >= 0 and int(indices[-1]) < full_numel
        ):
            raise ValueError(f"indices of {patch.name} must be strictly increasing and in range")
        groups.setdefault(patch.values.dtype, []).append(patch)

    tensors: dict[str, torch.Tensor] = {}
    entries: list[dict[str, Any]] = []
    for i, group in enumerate(groups.values()):
        index_dtype = torch.int64 if any(math.prod(p.full_shape) >= 2**31 for p in group) else torch.int32
        tensors[f"{i}.indices"] = torch.cat([p.indices.detach().cpu().to(index_dtype) for p in group])
        tensors[f"{i}.values"] = torch.cat([p.values.detach().cpu() for p in group])
        entries += [
            {"name": p.name, "shape": list(p.full_shape), "group": i, "count": p.indices.numel()} for p in group
        ]
    for j, patch in enumerate(dense_patches):
        key = f"d.{j}"
        tensors[key] = patch.values.detach().cpu().contiguous().reshape(patch.full_shape)
        entries.append({"name": patch.name, "shape": list(patch.full_shape), "dense": True, "key": key})

    use_v2 = mode != "replace" or bool(base_sha256) or bool(target_sha256) or bool(dense_patches)
    metadata: dict[str, str] = {"format": FORMAT_V2 if use_v2 else FORMAT_V1, "patches": json.dumps(entries)}
    if use_v2:
        metadata["mode"] = mode
    if base_sha256:
        metadata["base_sha256"] = json.dumps(dict(base_sha256))
    if target_sha256:
        metadata["target_sha256"] = json.dumps(dict(target_sha256))
    return tensors, metadata


class _HashingBinaryWriter:
    """File-like binary writer computing byte length and SHA-256 on the fly."""

    def __init__(self, raw_f: Any) -> None:
        self._f = raw_f
        self.hasher = hashlib.sha256()
        self.nbytes = 0

    def write(self, data: bytes | bytearray | memoryview) -> int:
        written = self._f.write(data)
        self.hasher.update(data)
        self.nbytes += len(data)
        return written

    def flush(self) -> None:
        self._f.flush()


def encode_sparse_patches_to_file(
    patches: Iterable[SparseWeightPatch],
    dst_path: str | Path,
    *,
    mode: DiffMode = "xor",
    compression: CompressionMode = "auto",
    compress_level: int = 3,
    zstd_threads: int = -1,
    base_sha256: Mapping[str, str] | None = None,
    target_sha256: Mapping[str, str] | None = None,
    overwrite: bool = True,
) -> tuple[int, str]:
    """Atomically stream-encode ``patches`` to ``dst_path`` and return ``(payload_nbytes, payload_sha256)``."""
    resolved = _resolve_compression(compression)
    out = Path(dst_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and out.exists():
        raise FileExistsError(f"Patch file already exists: {out}")

    tensors, metadata = _prepare_sparse_safetensors_dict(
        patches, mode=mode, base_sha256=base_sha256, target_sha256=target_sha256
    )
    raw_tensor_bytes = sum(int(t.numel()) * int(t.element_size()) for t in tensors.values())

    fd_out, out_tmp_str = tempfile.mkstemp(prefix=".verl_out_st_", dir=str(out.parent))
    os.close(fd_out)
    out_tmp = Path(out_tmp_str)
    try:
        if resolved == "none":
            save_file(tensors, str(out_tmp), metadata=metadata)
            del tensors
            hasher = hashlib.sha256()
            nbytes = 0
            with open(out_tmp, "rb") as rf:
                while chunk := rf.read(_STREAM_CHUNK):
                    hasher.update(chunk)
                    nbytes += len(chunk)
            digest = hasher.hexdigest()
        elif raw_tensor_bytes <= _IN_MEMORY_SERIALIZE_MAX_BYTES:
            raw_bytes = save(tensors, metadata)
            del tensors
            with open(out_tmp, "wb") as dst_raw_f:
                hw = _HashingBinaryWriter(dst_raw_f)
                _write_compressed_bytes(hw, raw_bytes, resolved, level=compress_level, zstd_threads=zstd_threads)
                hw.flush()
                nbytes, digest = hw.nbytes, hw.hasher.hexdigest()
            del raw_bytes
        else:
            fd_raw, raw_tmp_str = tempfile.mkstemp(prefix=".verl_raw_st_", dir=str(out.parent))
            os.close(fd_raw)
            raw_tmp = Path(raw_tmp_str)
            try:
                save_file(tensors, str(raw_tmp), metadata=metadata)
                del tensors
                with open(raw_tmp, "rb") as src_f, open(out_tmp, "wb") as dst_raw_f:
                    hw = _HashingBinaryWriter(dst_raw_f)
                    if resolved == "zstd":
                        hw.write(COMPRESSED_MAGIC + bytes([CODEC_ZSTD]))
                        cctx = _make_zstd_compressor(level=compress_level, threads=zstd_threads)
                        cctx.copy_stream(src_f, hw, read_size=_STREAM_CHUNK, write_size=_STREAM_CHUNK)
                    else:
                        hw.write(COMPRESSED_MAGIC + bytes([CODEC_ZLIB]))
                        comp = zlib.compressobj(level=min(compress_level, 6))
                        while chunk := src_f.read(_STREAM_CHUNK):
                            if cchunk := comp.compress(chunk):
                                hw.write(cchunk)
                        if tail := comp.flush():
                            hw.write(tail)
                    hw.flush()
                    nbytes, digest = hw.nbytes, hw.hasher.hexdigest()
            finally:
                with contextlib.suppress(OSError):
                    raw_tmp.unlink()

        if not overwrite:
            try:
                os.link(out_tmp, out)
            except FileExistsError:
                raise
            except OSError:
                excl_fd = os.open(str(out), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                with os.fdopen(excl_fd, "wb") as dst_f, open(out_tmp, "rb") as src_f:
                    while blk := src_f.read(_STREAM_CHUNK):
                        dst_f.write(blk)
            out_tmp.unlink(missing_ok=True)
        else:
            os.replace(out_tmp, out)
        return nbytes, digest
    except BaseException:
        with contextlib.suppress(OSError):
            out_tmp.unlink()
        raise


def encode_sparse_patches_bytes(
    patches: Iterable[SparseWeightPatch],
    *,
    mode: DiffMode = "xor",
    compression: CompressionMode = "auto",
    compress_level: int = 3,
    zstd_threads: int = -1,
    base_sha256: Mapping[str, str] | None = None,
    target_sha256: Mapping[str, str] | None = None,
) -> bytes:
    """Serialize ``patches`` into wire bytes (raw ``safetensors`` or ``SDZ1`` compressed)."""
    resolved = _resolve_compression(compression)
    tensors, metadata = _prepare_sparse_safetensors_dict(
        patches, mode=mode, base_sha256=base_sha256, target_sha256=target_sha256
    )
    buf = io.BytesIO()
    _write_compressed_bytes(buf, save(tensors, metadata), resolved, level=compress_level, zstd_threads=zstd_threads)
    return buf.getvalue()


def save_sparse_patches(
    patches: Iterable[SparseWeightPatch],
    patch_dir: str | Path,
    version: int,
    *,
    mode: DiffMode = "replace",
    compression: CompressionMode = "none",
    compress_level: int = 3,
    zstd_threads: int = -1,
    base_sha256: Mapping[str, str] | None = None,
    target_sha256: Mapping[str, str] | None = None,
) -> Path:
    """Atomically write ``version``'s ``sparse_disk/1`` or ``sparse_disk/2`` patch file to ``patch_dir``."""
    dst = patch_file(patch_dir, version)
    encode_sparse_patches_to_file(
        patches,
        dst,
        mode=mode,
        compression=compression,
        compress_level=compress_level,
        zstd_threads=zstd_threads,
        base_sha256=base_sha256,
        target_sha256=target_sha256,
        overwrite=False,
    )
    return dst


def apply_patch_file_to_state(
    state: MutableMapping[str, torch.Tensor],
    path: str | Path,
    *,
    verify_sha256: bool = True,
    require_base_sha256: bool = True,
    frozen_prefixes: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Fail-closed reference applier for ``sparse_disk/1`` and ``sparse_disk/2`` patch files."""
    with open_patch_file(path) as f:
        metadata = f.metadata() or {}
        fmt = metadata.get("format")
        if fmt not in (FORMAT_V1, FORMAT_V2):
            raise ValueError(f"{path}: not a {FORMAT_V1} or {FORMAT_V2} patch file (got {fmt!r})")
        mode = metadata.get("mode", "replace")
        if mode not in ("replace", "xor"):
            raise ValueError(f"{path}: unsupported patch mode {mode!r}")
        entries = json.loads(metadata["patches"])
        if len({e["name"] for e in entries}) != len(entries):
            raise ValueError(f"{path}: a tensor is patched twice")

        base_sha256: dict[str, str] = json.loads(metadata["base_sha256"]) if "base_sha256" in metadata else {}
        target_sha256: dict[str, str] = json.loads(metadata["target_sha256"]) if "target_sha256" in metadata else {}

        active_entries = [e for e in entries if e.get("dense") or e.get("count", 0) > 0]
        for e in active_entries:
            if is_frozen_tensor(e["name"], frozen_prefixes):
                raise ValueError(f"{e['name']} is excluded by frozen_prefixes and cannot be patched")
            if e["name"] not in state:
                raise KeyError(f"Patched tensor {e['name']!r} not found in state")

        if verify_sha256:
            active_names = [e["name"] for e in active_entries]
            if require_base_sha256:
                if missing_base := [n for n in active_names if n not in base_sha256]:
                    raise ValueError(
                        "verify_sha256=True requires base_sha256 and target_sha256 "
                        f"for all patched tensors (missing base={missing_base[:5]})"
                    )
            if missing_target := [n for n in active_names if n not in target_sha256]:
                raise ValueError(
                    f"verify_sha256=True requires target_sha256 for all patched tensors (missing {missing_target[:5]})"
                )
            for name in active_names:
                if name in base_sha256:
                    actual_base = tensor_sha256(state[name])
                    if actual_base != base_sha256[name]:
                        raise ValueError(
                            f"Fail-closed base SHA256 mismatch on {name!r}: "
                            f"got={actual_base[:16]} expected={base_sha256[name][:16]}"
                        )

        staged: dict[str, torch.Tensor] = {}
        for e in (x for x in entries if x.get("dense")):
            name = e["name"]
            dst_orig = state[name]
            raw_val = f.get_tensor(e["key"])
            expected_shape = tuple(int(d) for d in dst_orig.shape)
            if (tuple(e["shape"]), raw_val.dtype, tuple(raw_val.shape)) != (
                expected_shape,
                dst_orig.dtype,
                expected_shape,
            ):
                raise ValueError(
                    f"Dense patch mismatch on {name!r}: patch=({e['shape']}, {raw_val.shape}, {raw_val.dtype}) "
                    f"vs state=({expected_shape}, {dst_orig.dtype})"
                )
            int_dt = _INT_VIEWS[dst_orig.element_size()]
            work = dst_orig.detach().contiguous().clone()
            if mode == "xor":
                work.view(int_dt).bitwise_xor_(raw_val.contiguous().view(int_dt))
            else:
                work.view(int_dt).copy_(raw_val.contiguous().view(int_dt))
            staged[name] = work

        sparse_entries = [x for x in entries if not x.get("dense")]
        for group_id in sorted({e["group"] for e in sparse_entries}):
            group = [e for e in sparse_entries if e["group"] == group_id]
            indices = f.get_tensor(f"{group_id}.indices")
            values = f.get_tensor(f"{group_id}.values")
            if indices.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"Unsupported sparse index dtype {indices.dtype} in group {group_id} of {path}")
            total_count = sum(int(e["count"]) for e in group)
            if indices.ndim != 1 or values.ndim != 1 or indices.numel() != total_count or values.numel() != total_count:
                raise ValueError(f"Malformed sparse group {group_id} in {path}")
            offset = 0
            for e in group:
                name = e["name"]
                dst_orig = state[name]
                expected_shape = tuple(int(d) for d in dst_orig.shape)
                if (tuple(e["shape"]), values.dtype) != (expected_shape, dst_orig.dtype):
                    raise ValueError(
                        f"Sparse patch mismatch on {name!r}: patch=({e['shape']}, {values.dtype}) "
                        f"vs state=({expected_shape}, {dst_orig.dtype})"
                    )
                count = int(e["count"])
                if count == 0:
                    continue
                idx_slice = indices[offset : offset + count].to(torch.int64)
                val_slice = values[offset : offset + count]
                offset += count
                full_numel = dst_orig.numel()
                if not (
                    bool((idx_slice[1:] > idx_slice[:-1]).all())
                    and int(idx_slice[0]) >= 0
                    and int(idx_slice[-1]) < full_numel
                ):
                    raise ValueError(f"Out-of-range or non-increasing indices for {name!r}")
                int_dt = _INT_VIEWS[dst_orig.element_size()]
                work = dst_orig.detach().contiguous().clone()
                flat_int = work.view(-1).view(int_dt)
                src_int = val_slice.contiguous().view(int_dt)
                if mode == "xor":
                    flat_int[idx_slice] ^= src_int
                else:
                    flat_int[idx_slice] = src_int
                staged[name] = work

        if verify_sha256:
            for name, new_t in staged.items():
                if name in target_sha256:
                    actual_target = tensor_sha256(new_t)
                    if actual_target != target_sha256[name]:
                        raise ValueError(
                            f"Fail-closed target SHA256 mismatch on {name!r}: "
                            f"got={actual_target[:16]} expected={target_sha256[name][:16]}"
                        )

        for name, new_t in staged.items():
            state[name].copy_(new_t)

        return {"format": fmt, "mode": mode, "patched_tensors": len(staged)}
