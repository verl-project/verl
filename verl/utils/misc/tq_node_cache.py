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

"""Node-local shared-memory cache for immutable large TransferQueue fields.

Eliminates redundant TransferQueue pulls for read-only payloads (such as MoE R3
``routed_experts``) across:
1. Co-located trainer ranks on the same node (TP x PP x CP sharing one DP shard), via
   cross-process single-flight ``fcntl.flock`` deduplication.
2. Repeated training phases on the same batch (e.g. ``compute_log_prob`` ->
   ``compute_ref_log_prob`` -> ``update_actor``).

Cached tensors (both dense ``torch.Tensor`` and jagged ``torch.jagged`` NestedTensors)
are stored in a 64-byte-aligned binary file under ``/dev/shm`` (falling back to the
system temp dir when ``/dev/shm`` is unavailable) and mapped into every reader process
via ``mmap.ACCESS_COPY`` (``MAP_PRIVATE`` copy-on-write), so read-only access shares
physical RAM pages with zero extra per-rank copies.
"""

import asyncio
import atexit
import fcntl
import hashlib
import json
import logging
import mmap
import os
import stat
import struct
import tempfile
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

_MAGIC = b"VLTQ0001"
_HEADER_PREFIX_FMT = "<8sI"
_HEADER_PREFIX_SIZE = struct.calcsize(_HEADER_PREFIX_FMT)
_ALIGNMENT = 64
_DEFAULT_MAX_ENTRIES = 16
_FAIL_MARKER_TTL_SEC = 10.0

_ENV_CACHE_FIELDS = "VERL_TQ_NODE_CACHE_FIELDS"
_ENV_CACHE_DIR = "VERL_TQ_NODE_CACHE_DIR"
_ENV_CACHE_MAX_ENTRIES = "VERL_TQ_NODE_CACHE_MAX_ENTRIES"
_ENV_CACHE_NAMESPACE = "VERL_TQ_NODE_CACHE_NAMESPACE"

_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "bool": torch.bool,
    "uint8": torch.uint8,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}
_NAME_BY_DTYPE: dict[torch.dtype, str] = {v: k for k, v in _DTYPE_BY_NAME.items()}


def _align_up(offset: int, alignment: int = _ALIGNMENT) -> int:
    return ((offset + alignment - 1) // alignment) * alignment


def get_node_cache_fields() -> frozenset[str]:
    """Return the set of TransferQueue field names configured for node-local caching."""
    raw = os.getenv(_ENV_CACHE_FIELDS, "").strip()
    if not raw:
        return frozenset()
    return frozenset(f.strip() for f in raw.split(",") if f.strip())


def default_cache_dir() -> Path:
    """Return the default node-local shared-memory cache directory."""
    env_dir = os.getenv(_ENV_CACHE_DIR, "").strip()
    if env_dir:
        return Path(env_dir)
    uid = os.getuid() if hasattr(os, "getuid") else 0
    shm_root = Path("/dev/shm")
    if shm_root.is_dir() and os.access(shm_root, os.W_OK):
        return shm_root / f"verl_tq_cache_{uid}"
    return Path(tempfile.gettempdir()) / f"verl_tq_cache_{uid}"


def default_max_entries() -> int:
    """Return the maximum number of cached shard files kept per node directory."""
    raw = os.getenv(_ENV_CACHE_MAX_ENTRIES, "").strip()
    if not raw:
        return _DEFAULT_MAX_ENTRIES
    try:
        return max(1, int(raw))
    except ValueError:
        logger.warning(
            "Invalid %s=%r; falling back to default %d.",
            _ENV_CACHE_MAX_ENTRIES,
            raw,
            _DEFAULT_MAX_ENTRIES,
        )
        return _DEFAULT_MAX_ENTRIES


def default_cache_namespace() -> str:
    """Return a run-scoped namespace to prevent stale hits across separate jobs."""
    for env_name in (_ENV_CACHE_NAMESPACE, "RAY_JOB_ID", "MASTER_PORT"):
        val = os.getenv(env_name, "").strip()
        if val:
            return f"{env_name}={val}"
    return ""


def _ensure_private_dir(cache_dir: Path) -> None:
    """Create ``cache_dir`` with mode ``0o700`` and verify it is owned by the current UID."""
    cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not hasattr(os, "getuid"):
        return
    st = os.stat(cache_dir)
    if not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"Node cache path {cache_dir} is not a directory.")
    if st.st_uid != os.getuid():
        raise PermissionError(
            f"Node cache directory {cache_dir} is owned by uid={st.st_uid}, expected uid={os.getuid()}."
        )
    if st.st_mode & 0o077:
        os.chmod(cache_dir, 0o700)
        st = os.stat(cache_dir)
        if st.st_mode & 0o077:
            raise PermissionError(f"Node cache directory {cache_dir} has insecure permissions {oct(st.st_mode)}.")


def make_shard_key(
    partition_ids: Any,
    global_indexes: Any,
    field_name: str,
    sample_keys: Sequence[Any] | None = None,
    namespace: str | None = None,
) -> str:
    """Build a deterministic filename-safe cache key for one DP shard of one field."""
    ns = default_cache_namespace() if namespace is None else namespace
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(ns.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(field_name.encode("utf-8"))
    hasher.update(b"\x00")
    for pid in partition_ids:
        hasher.update(str(pid).encode("utf-8"))
        hasher.update(b",")
    hasher.update(b"\x00")
    for idx in global_indexes:
        hasher.update(int(idx).to_bytes(8, "little", signed=True))
    if sample_keys is not None:
        hasher.update(b"\x00")
        for sk in sample_keys:
            hasher.update(str(sk).encode("utf-8"))
            hasher.update(b"\x1f")
    return f"{field_name}_{hasher.hexdigest()}"


def _tensor_raw_bytes(tensor: torch.Tensor) -> memoryview:
    """Return a zero-copy byte ``memoryview`` of a contiguous CPU tensor."""
    contig = tensor.detach().cpu().contiguous()
    # View as uint8 through untyped_storage so bfloat16/int16/etc. all work cleanly.
    byte_tensor = torch.empty(0, dtype=torch.uint8).set_(
        contig.untyped_storage(),
        contig.storage_offset() * contig.element_size(),
        (contig.numel() * contig.element_size(),),
    )
    return memoryview(byte_tensor.numpy())


def _write_tensor_file(path: Path, tensor: torch.Tensor) -> None:
    """Atomically write a dense or ``torch.jagged`` CPU tensor to ``path``."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Node cache only supports torch.Tensor, got {type(tensor).__name__}")

    if tensor.is_nested:
        if tensor.layout != torch.jagged:
            raise ValueError(f"Unsupported nested tensor layout: {tensor.layout}")
        ragged_idx = int(getattr(tensor, "_ragged_idx", 1))
        if ragged_idx != 1:
            raise ValueError(f"Unsupported jagged ragged_idx={ragged_idx}; only ragged_idx=1 is supported.")
        values = tensor.values().detach().cpu().contiguous()
        offsets = tensor.offsets().detach().cpu().contiguous()
        val_dtype = _NAME_BY_DTYPE.get(values.dtype)
        off_dtype = _NAME_BY_DTYPE.get(offsets.dtype)
        if val_dtype is None or off_dtype is None:
            raise ValueError(f"Unsupported jagged dtypes: values={values.dtype}, offsets={offsets.dtype}")
        val_bytes = _tensor_raw_bytes(values)
        off_bytes = _tensor_raw_bytes(offsets)
        header_meta: dict[str, Any] = {
            "kind": "jagged",
            "dtype": val_dtype,
            "values_shape": list(values.shape),
            "values_nbytes": len(val_bytes),
            "offsets_dtype": off_dtype,
            "offsets_shape": list(offsets.shape),
            "offsets_nbytes": len(off_bytes),
            "ragged_idx": ragged_idx,
        }
        payload_chunks = [val_bytes, off_bytes]
    else:
        values = tensor.detach().cpu().contiguous()
        val_dtype = _NAME_BY_DTYPE.get(values.dtype)
        if val_dtype is None:
            raise ValueError(f"Unsupported tensor dtype: {values.dtype}")
        val_bytes = _tensor_raw_bytes(values)
        header_meta = {
            "kind": "dense",
            "dtype": val_dtype,
            "values_shape": list(values.shape),
            "values_nbytes": len(val_bytes),
        }
        payload_chunks = [val_bytes]

    # Compute exact aligned offsets (two-pass JSON encode so offsets are exact).
    for _ in range(2):
        raw_header = json.dumps(header_meta, separators=(",", ":")).encode("utf-8")
        val_offset = _align_up(_HEADER_PREFIX_SIZE + len(raw_header))
        header_meta["values_offset"] = val_offset
        if header_meta["kind"] == "jagged":
            off_offset = _align_up(val_offset + header_meta["values_nbytes"])
            header_meta["offsets_offset"] = off_offset

    raw_header = json.dumps(header_meta, separators=(",", ":")).encode("utf-8")
    val_offset = header_meta["values_offset"]
    prefix = struct.pack(_HEADER_PREFIX_FMT, _MAGIC, len(raw_header))
    pad_after_header = val_offset - (_HEADER_PREFIX_SIZE + len(raw_header))
    assert pad_after_header >= 0

    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.monotonic_ns()}")
    try:
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(prefix)
            f.write(raw_header)
            if pad_after_header:
                f.write(b"\x00" * pad_after_header)
            f.write(payload_chunks[0])
            if len(payload_chunks) == 2:
                cur_end = val_offset + header_meta["values_nbytes"]
                pad_between = header_meta["offsets_offset"] - cur_end
                if pad_between:
                    f.write(b"\x00" * pad_between)
                f.write(payload_chunks[1])
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _read_tensor_mmap(path: Path) -> torch.Tensor:
    """Zero-copy map a cached tensor file via ``mmap.ACCESS_COPY`` (COW shared pages)."""
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)

    if len(mm) < _HEADER_PREFIX_SIZE:
        mm.close()
        raise ValueError(f"Truncated node cache file: {path}")

    magic, header_len = struct.unpack_from(_HEADER_PREFIX_FMT, mm, 0)
    if magic != _MAGIC:
        mm.close()
        raise ValueError(f"Invalid node cache magic in {path}: {magic!r}")

    header_end = _HEADER_PREFIX_SIZE + header_len
    if header_end > len(mm):
        mm.close()
        raise ValueError(f"Corrupt node cache header length in {path}")

    meta = json.loads(mm[_HEADER_PREFIX_SIZE:header_end].decode("utf-8"))
    val_dtype = _DTYPE_BY_NAME[meta["dtype"]]
    val_shape = tuple(meta["values_shape"])
    val_offset = int(meta["values_offset"])
    val_nbytes = int(meta["values_nbytes"])
    val_numel = 1
    for dim in val_shape:
        val_numel *= dim

    if val_numel == 0:
        values = torch.empty(val_shape, dtype=val_dtype)
    else:
        if val_offset + val_nbytes > len(mm):
            mm.close()
            raise ValueError(f"Truncated values payload in {path}")
        values = torch.frombuffer(mm, dtype=val_dtype, count=val_numel, offset=val_offset).view(val_shape)

    if meta["kind"] == "dense":
        if val_numel == 0:
            mm.close()
        return values

    ragged_idx = int(meta.get("ragged_idx", 1))
    if ragged_idx != 1:
        mm.close()
        raise ValueError(f"Unsupported jagged ragged_idx={ragged_idx} in {path}")
    off_dtype = _DTYPE_BY_NAME[meta["offsets_dtype"]]
    off_shape = tuple(meta["offsets_shape"])
    off_offset = int(meta["offsets_offset"])
    off_nbytes = int(meta["offsets_nbytes"])
    off_numel = 1
    for dim in off_shape:
        off_numel *= dim
    if off_offset + off_nbytes > len(mm):
        mm.close()
        raise ValueError(f"Truncated offsets payload in {path}")
    offsets = torch.frombuffer(mm, dtype=off_dtype, count=off_numel, offset=off_offset).view(off_shape)
    return torch.nested.nested_tensor_from_jagged(values, offsets=offsets)


class NodeSharedFieldCache:
    """Process-shared, single-flight node-local cache for immutable TransferQueue fields."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        max_entries: int | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        self.max_entries = max_entries if max_entries is not None else default_max_entries()
        self._dir_ready = False
        try:
            _ensure_private_dir(self.cache_dir)
            self._dir_ready = True
        except OSError as exc:
            logger.warning("Node cache directory %s unavailable (%s); will fall back on lookup.", self.cache_dir, exc)
        self.hits = 0
        self.peer_hits = 0
        self.misses = 0

    def _data_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.bin"

    def _lock_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.lock"

    def _fail_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.fail"

    @staticmethod
    def _touch_entry(path: Path) -> None:
        try:
            os.utime(path, None)
        except OSError:
            pass

    def _has_recent_fail_marker(self, key: str) -> bool:
        fail_path = self._fail_path(key)
        try:
            st = fail_path.stat()
        except OSError:
            return False
        if (time.time() - st.st_mtime) < _FAIL_MARKER_TTL_SEC:
            return True
        try:
            fail_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False

    def _write_fail_marker(self, key: str) -> None:
        fail_path = self._fail_path(key)
        try:
            fd = os.open(fail_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            os.close(fd)
        except OSError:
            pass

    def _prune_lru(self, keep_key: str) -> None:
        """Evict least-recently-used ``*.bin`` files beyond ``self.max_entries``.

        Unlinking on POSIX keeps existing ``mmap`` mappings valid until readers drop them.
        Empty ``*.lock`` files are intentionally retained so active ``flock`` holders
        always coordinate on the same inode.
        """
        try:
            entries = [(p.stat().st_mtime_ns, p) for p in self.cache_dir.glob("*.bin") if p.stem != keep_key]
        except OSError:
            return
        excess = len(entries) + 1 - self.max_entries
        if excess <= 0:
            return
        entries.sort(key=lambda item: item[0])
        for _, old_path in entries[:excess]:
            try:
                old_path.unlink(missing_ok=True)
                self._fail_path(old_path.stem).unlink(missing_ok=True)
                logger.debug("Evicted old node cache entry %s (max_entries=%d).", old_path.name, self.max_entries)
            except OSError:
                pass

    def try_get(self, key: str) -> torch.Tensor | None:
        """Lock-free fast-path lookup for an already-published shard file."""
        if not self._dir_ready:
            try:
                _ensure_private_dir(self.cache_dir)
                self._dir_ready = True
            except OSError:
                return None
        path = self._data_path(key)
        if not path.exists():
            return None
        try:
            tensor = _read_tensor_mmap(path)
            self._touch_entry(path)
            self.hits += 1
            return tensor
        except Exception as exc:
            logger.warning("Failed reading node cache entry %s (%s); will refetch.", path.name, exc)
            return None

    async def get_or_fetch(
        self,
        key: str,
        fetcher: Callable[[], Awaitable[torch.Tensor]],
    ) -> torch.Tensor:
        """Return a zero-copy shared view of ``key``, fetching once per node on miss."""
        cached = self.try_get(key)
        if cached is not None:
            logger.debug("Node cache HIT (fast path) for key=%s (pid=%d).", key, os.getpid())
            return cached

        lock_path = self._lock_path(key)
        data_path = self._data_path(key)

        try:
            _ensure_private_dir(self.cache_dir)
            self._dir_ready = True
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        except OSError as exc:
            logger.warning(
                "Node cache setup/lock open failed for key=%s (%s); falling back to direct fetch.",
                key,
                exc,
            )
            return await fetcher()

        unlocked = False
        try:
            # Acquire cross-process single-flight lock off the asyncio event loop.
            try:
                await asyncio.to_thread(fcntl.flock, lock_fd, fcntl.LOCK_EX)
            except OSError as exc:
                unlocked = True
                logger.warning(
                    "Node cache flock failed for key=%s (%s); falling back to direct fetch.",
                    key,
                    exc,
                )
                return await fetcher()

            # Double-check: a co-located peer may have published the file while we waited.
            if data_path.exists():
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                unlocked = True
                try:
                    tensor = _read_tensor_mmap(data_path)
                    self._touch_entry(data_path)
                    self.peer_hits += 1
                    logger.debug("Node cache PEER HIT after single-flight wait for key=%s (pid=%d).", key, os.getpid())
                    return tensor
                except Exception as exc:
                    logger.warning("Corrupt peer node cache entry %s (%s); refetching.", data_path.name, exc)
                    await asyncio.to_thread(fcntl.flock, lock_fd, fcntl.LOCK_EX)
                    unlocked = False

            # If a peer recently failed to publish this key (e.g. ENOSPC), release the lock
            # immediately so remaining ranks fetch in parallel instead of serializing.
            if self._has_recent_fail_marker(key):
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                unlocked = True
                logger.debug(
                    "Node cache negative marker active for key=%s (pid=%d); bypassing lock to fetch directly.",
                    key,
                    os.getpid(),
                )
                return await fetcher()

            # We won single-flight: pull once from TransferQueue and publish to shared memory.
            self.misses += 1
            logger.debug("Node cache MISS for key=%s (pid=%d); pulling from TransferQueue.", key, os.getpid())
            fetched = await fetcher()
            try:
                await asyncio.to_thread(_write_tensor_file, data_path, fetched)
                self._fail_path(key).unlink(missing_ok=True)
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                unlocked = True
                self._prune_lru(keep_key=key)
                # Re-map the shared file so the leader shares the same COW pages and releases
                # its transient private TransferQueue buffer immediately.
                return _read_tensor_mmap(data_path)
            except Exception as exc:
                self._write_fail_marker(key)
                logger.warning(
                    "Node cache publish failed for key=%s (%s); falling back to private tensor.",
                    key,
                    exc,
                )
                return fetched
        finally:
            if not unlocked:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            os.close(lock_fd)

    def clear(self) -> int:
        """Remove all cached shard payload files in ``self.cache_dir``."""
        removed = 0
        if not self.cache_dir.exists():
            return 0
        for p in list(self.cache_dir.glob("*.bin")) + list(self.cache_dir.glob("*.fail")):
            try:
                p.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
        return removed


_DEFAULT_NODE_CACHE: NodeSharedFieldCache | None = None


def get_default_node_cache() -> NodeSharedFieldCache:
    """Return the process-wide default :class:`NodeSharedFieldCache`."""
    global _DEFAULT_NODE_CACHE
    if _DEFAULT_NODE_CACHE is None:
        _DEFAULT_NODE_CACHE = NodeSharedFieldCache()
    return _DEFAULT_NODE_CACHE


def clear_default_node_cache() -> int:
    """Clear the process-wide default node cache if initialized."""
    global _DEFAULT_NODE_CACHE
    if _DEFAULT_NODE_CACHE is None:
        return 0
    return _DEFAULT_NODE_CACHE.clear()


def _cleanup_temp_files_on_exit() -> None:
    if _DEFAULT_NODE_CACHE is None or not _DEFAULT_NODE_CACHE.cache_dir.exists():
        return
    pid_marker = f".tmp.{os.getpid()}."
    for p in _DEFAULT_NODE_CACHE.cache_dir.glob(f"*{pid_marker}*"):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


atexit.register(_cleanup_temp_files_on_exit)
