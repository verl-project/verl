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
"""Cross-cluster two-stage ``sparse_disk/2`` delta checkpoint engine (``vllm_remote_delta``).

Synchronizes weights from a ``verl`` trainer cluster (FSDP / FSDP2 / Megatron)
to a separate remote rollout cluster over HTTP using ``sparse_disk/2``
bitwise-XOR + ``SDZ1`` (Zstandard / zlib) delta patches:

1. **Lockstep Multi-Rank Export With Pre-Flight Broadcast**: Rank 0 validates remote
   rollout health, ``run_id`` epoch state, checkpoint catalog dtypes, and codec
   negotiation before broadcasting ``(ok, err)`` across trainer ranks so no rank
   enters FSDP2 ``DTensor.full_tensor()`` collectives when pre-flight fails.
2. **Stage 1 (Non-Blocking Upload & Worker Thread CPU Staging While Serving)**:
   Rank 0 stream-encodes ``old_bits ^ new_bits`` to a local staging file, streams
   it directly over HTTP with ``X-Payload-SHA256`` verification (bypassing Ray
   Plasma ``/dev/shm``), and triggers background worker-thread CPU staging
   without stalling active GPU token generation.
3. **Stage 2 (Atomic GPU Commit Fence)**: Only after Stage 1 succeeds across all
   remote replicas does rank 0 pause admission, commit the staged pinned host
   copy into GPU weights in place, reset KV caches, advance ``global_steps``,
   and resume generation.
4. **Capability-Aware Replica Catch-Up**: Retains a count- and byte-bounded local
   file history of ``SDZ1`` delta patches (with automatic full ``replace``
   baseline resync when pruned or when replica capabilities change) so restarted
   replicas catch up bit-for-bit.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Coroutine, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

import aiohttp
import torch

from verl.checkpoint_engine.base import CheckpointEngine, CheckpointEngineRegistry
from verl.checkpoint_engine.delta_sync.sparse_disk_v2 import (
    DeltaDiffStats,
    compute_tensor_digests_parallel,
    diff_sparse_patches,
    diff_sparse_patches_iter,
    encode_sparse_patches_to_file,
    has_zstd,
    is_frozen_tensor,
)

__all__ = [
    "CrossClusterDeltaCheckpointEngine",
    "PatchHistoryEntry",
]

logger = logging.getLogger(__name__)

_TRANSIENT_HTTP_STATUSES = frozenset({429, 502, 504})
_MAX_HTTP_UPLOAD_CHUNKS = 4096
_MAX_UPLOAD_CHUNK_MBYTES = 256
_MIN_TRAINER_SHM_FREE_BYTES = 8 << 30
_STAGE_HEADROOM_BYTES = 512 << 20
_T = TypeVar("_T")


class _StripedUploadUnsupportedError(Exception):
    """Raised when a remote rollout endpoint does not expose chunked upload routes (HTTP 404/405)."""


def _dist_rank_world() -> tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return 0, 1


def _iter_engine_params(engine: Any, *, layered_summon: bool = False) -> Iterator[tuple[str, torch.Tensor]]:
    params, peft_config = engine.get_per_tensor_param(layered_summon=layered_summon, base_sync_done=True)
    if peft_config is not None:
        raise NotImplementedError(
            "CrossClusterDeltaCheckpointEngine does not support unmerged LoRA adapters; "
            "set actor_rollout_ref.model.lora.merge=True."
        )
    return iter(params)


async def _await_remote(handle: Any, method: str, *args: Any, **kwargs: Any) -> Any:
    fn = getattr(handle, method)
    if hasattr(fn, "remote"):
        return await fn.remote(*args, **kwargs)
    res = fn(*args, **kwargs)
    return await res if asyncio.iscoroutine(res) else res


async def _gather_with_cancel(coros: Iterable[Coroutine[Any, Any, _T]]) -> list[_T]:
    """Run coroutines concurrently, cancelling and draining siblings if any coroutine fails."""
    tasks = [asyncio.create_task(c) for c in coros]
    if not tasks:
        return []
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        pending = [t for t in tasks if not t.done()]
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for t in tasks:
            if t.done() and not t.cancelled():
                with contextlib.suppress(BaseException):
                    _ = t.exception()
        raise


def _digests_fingerprint(digests: dict[str, str] | None) -> str | None:
    if not digests:
        return None
    return hashlib.sha256(json.dumps(digests, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


async def _stream_file_chunks(path: Path, chunk_bytes: int = 4 << 20) -> AsyncIterator[bytes]:
    f_obj = await asyncio.to_thread(open, path, "rb")
    try:
        while blk := await asyncio.to_thread(f_obj.read, chunk_bytes):
            yield blk
    finally:
        await asyncio.to_thread(f_obj.close)


@dataclass
class PatchHistoryEntry:
    """Metadata and local file handle for one historical delta patch."""

    version: int
    path: Path
    nbytes: int
    sha256: str
    use_v2: bool
    mode: Literal["xor", "replace"]
    compression: Literal["zstd", "zlib", "none"]
    has_digests: bool
    has_base_digests: bool
    cold_start_anchored: bool = False
    base_digests_fingerprint: str | None = None


@CheckpointEngineRegistry.register("vllm_remote_delta")
class CrossClusterDeltaCheckpointEngine(CheckpointEngine):
    """Cross-cluster ``sparse_disk/2`` bitwise-XOR + ``SDZ1`` two-stage checkpoint engine."""

    is_vllm_native = True
    requires_engine = True
    is_colocated = False
    manages_remote_quiesce = True

    def __init__(
        self,
        bucket_size: int,
        is_master: bool = False,
        *,
        mode: Literal["xor", "replace"] = "xor",
        compression: Literal["auto", "zstd", "zlib", "none"] = "auto",
        compress_level: int = 3,
        block_bytes: int = 32,
        dense_fallback: bool = True,
        verify_sha256: bool = True,
        frozen_prefixes: tuple[str, ...] | list[str] = (),
        layered_summon: bool = False,
        rollout_dtype: torch.dtype | str | None = torch.bfloat16,
        skip_seed: bool = False,
        max_retained_versions: int = 16,
        max_retained_mbytes: int = 2048,
        verify_live_gpu_sha256: bool = False,
        free_remote_kv_cache: bool = False,
        zstd_threads: int = -1,
        hash_threads: int = 8,
        gpu_accelerated_diff: bool = True,
        upload_num_streams: int = 8,
        upload_chunk_mbytes: int = 8,
        peer_fanout: bool = True,
        fanout_degree: int = 4,
        compressed_xor_dense_ratio: float = 0.04,
    ) -> None:
        if mode not in ("xor", "replace"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'xor' or 'replace'")
        if compression not in ("auto", "zstd", "zlib", "none"):
            raise ValueError(f"Unsupported compression {compression!r}")
        if block_bytes <= 0:
            raise ValueError(f"block_bytes must be > 0, got {block_bytes}")
        if max_retained_versions < 1 or max_retained_mbytes < 1 or hash_threads < 1:
            raise ValueError("max_retained_versions, max_retained_mbytes, and hash_threads must be >= 1")
        if upload_num_streams < 1 or fanout_degree < 1:
            raise ValueError("upload_num_streams and fanout_degree must be >= 1")
        if not (1 <= int(upload_chunk_mbytes) <= _MAX_UPLOAD_CHUNK_MBYTES):
            raise ValueError(
                f"upload_chunk_mbytes must be in [1, {_MAX_UPLOAD_CHUNK_MBYTES}], got {upload_chunk_mbytes}"
            )
        if not (0.0 < float(compressed_xor_dense_ratio) <= 1.0):
            raise ValueError(f"compressed_xor_dense_ratio must be in (0.0, 1.0], got {compressed_xor_dense_ratio}")

        self.bucket_size = int(bucket_size)
        self.is_master = bool(is_master)
        self.mode: Literal["xor", "replace"] = mode
        self.compression: Literal["auto", "zstd", "zlib", "none"] = compression
        self.compress_level = int(compress_level)
        self.block_bytes = int(block_bytes)
        self.dense_fallback = bool(dense_fallback)
        self.verify_sha256 = bool(verify_sha256)
        self.frozen_prefixes: tuple[str, ...] = tuple(frozen_prefixes)
        self.layered_summon = bool(layered_summon)
        if rollout_dtype is None or rollout_dtype == "auto":
            self.rollout_dtype: torch.dtype | None = None
        elif isinstance(rollout_dtype, str):
            self.rollout_dtype = getattr(torch, rollout_dtype)
        else:
            self.rollout_dtype = rollout_dtype
        self.skip_seed = bool(skip_seed)
        self.max_retained_versions = int(max_retained_versions)
        self.max_retained_bytes = int(max_retained_mbytes) * (1 << 20)
        self.verify_live_gpu_sha256 = bool(verify_live_gpu_sha256)
        self.free_remote_kv_cache = bool(free_remote_kv_cache)
        self.zstd_threads = int(zstd_threads)
        self.hash_threads = int(hash_threads)
        self.gpu_accelerated_diff = bool(gpu_accelerated_diff)
        self.upload_num_streams = int(upload_num_streams)
        self.upload_chunk_mbytes = int(upload_chunk_mbytes)
        self.upload_chunk_bytes = int(upload_chunk_mbytes) * (1 << 20)
        self.peer_fanout = bool(peer_fanout)
        self.fanout_degree = int(fanout_degree)
        self.compressed_xor_dense_ratio = float(compressed_xor_dense_ratio)

        self._run_id: str = uuid.uuid4().hex
        self._server_handles: list[Any] = []
        self._replica_world_sizes: list[int] = []
        self._base_snapshot: dict[str, torch.Tensor] = {}
        self._snapshot_digests: dict[str, str] = {}
        self._snapshot_valid: bool = False
        self._catalog_dtypes: dict[str, torch.dtype] = {}
        self._cold_start_base_digests: dict[int, dict[str, str]] = {}
        self._expected_target_digests: dict[str, str] = {}
        self._seeded: bool = False
        self._version: int = 0
        self._last_live_verified_version: int | None = None
        self._patch_history: OrderedDict[int, PatchHistoryEntry] = OrderedDict()
        self._local_stage_dir: Path | None = None
        self._disk_fallback_stage_dir: Path | None = None
        self._registered_atexit_dirs: set[str] = set()
        self._http_session: aiohttp.ClientSession | None = None
        self._http_session_loop: asyncio.AbstractEventLoop | None = None

    def _register_temp_dir(self, path: Path) -> Path:
        dir_str = str(path)
        if dir_str not in self._registered_atexit_dirs:
            self._registered_atexit_dirs.add(dir_str)
            atexit.register(shutil.rmtree, dir_str, True)
        return path

    def _ensure_stage_dir(self, *, required_bytes: int = 0) -> Path:
        need_free = max(
            int(required_bytes) + _STAGE_HEADROOM_BYTES, self.max_retained_bytes * 2, _MIN_TRAINER_SHM_FREE_BYTES
        )
        if self._local_stage_dir is None or not self._local_stage_dir.exists():
            parent_dir: str | None = None
            shm_root = Path("/dev/shm")
            if os.name == "posix" and shm_root.is_dir() and os.access(shm_root, os.W_OK | os.X_OK):
                with contextlib.suppress(OSError):
                    if shutil.disk_usage(shm_root).free >= need_free:
                        parent_dir = str(shm_root)
            self._local_stage_dir = self._register_temp_dir(
                Path(tempfile.mkdtemp(prefix="verl_xcluster_delta_", dir=parent_dir))
            )
        if required_bytes > 0:
            with contextlib.suppress(OSError):
                if shutil.disk_usage(self._local_stage_dir).free < int(required_bytes) + _STAGE_HEADROOM_BYTES:
                    if self._disk_fallback_stage_dir is None or not self._disk_fallback_stage_dir.exists():
                        self._disk_fallback_stage_dir = self._register_temp_dir(
                            Path(tempfile.mkdtemp(prefix="verl_xcluster_delta_disk_"))
                        )
                    return self._disk_fallback_stage_dir
        return self._local_stage_dir

    async def _get_http_session(self) -> aiohttp.ClientSession:
        running_loop = asyncio.get_running_loop()
        if (
            self._http_session is None
            or self._http_session.closed
            or self._http_session_loop is not running_loop
            or self._http_session_loop.is_closed()
        ):
            if (
                self._http_session is not None
                and not self._http_session.closed
                and self._http_session_loop is running_loop
            ):
                await self._http_session.close()
            self._http_session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(limit=256, keepalive_timeout=60.0)
            )
            self._http_session_loop = running_loop
        return self._http_session

    def close_local_resources(self) -> None:
        """Close local HTTP connection pool and purge staged delta patch files."""
        sess, sess_loop = self._http_session, self._http_session_loop
        self._http_session, self._http_session_loop = None, None
        if sess is not None and not sess.closed and sess_loop is not None and not sess_loop.is_closed():
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is sess_loop:
                running.create_task(sess.close())
            else:
                with contextlib.suppress(RuntimeError):
                    sess_loop.call_soon_threadsafe(sess_loop.create_task, sess.close())
        for d in (self._local_stage_dir, self._disk_fallback_stage_dir):
            if d is not None and d.exists():
                shutil.rmtree(d, ignore_errors=True)
        self._local_stage_dir = None
        self._disk_fallback_stage_dir = None
        self._patch_history.clear()

    def prepare(self) -> dict[str, Any]:
        return {}

    @classmethod
    def build_topology(cls, actor_wg_world_size: int, rollout_world_size: int, metadata: list[dict]):
        return {}, {}

    def init_process_group(self, **kwargs: Any) -> None:
        return None

    def finalize(self) -> None:
        return None

    def configure_targets(self, server_handles: list[Any], replica_world_sizes: list[int]) -> None:
        if not server_handles or len(server_handles) != len(replica_world_sizes):
            raise ValueError("server_handles and replica_world_sizes must be non-empty and match in length")
        self._server_handles = list(server_handles)
        self._replica_world_sizes = [int(w) for w in replica_world_sizes]

    async def receive_weights(self, global_steps: int | None = None):
        raise NotImplementedError("CrossClusterDeltaCheckpointEngine delivers delta patches directly over HTTP.")

    def _prune_history(self, *, keep_version: int | None = None) -> None:
        while len(self._patch_history) > self.max_retained_versions:
            if next(iter(self._patch_history)) == keep_version:
                break
            _, evicted = self._patch_history.popitem(last=False)
            evicted.path.unlink(missing_ok=True)
        while sum(e.nbytes for e in self._patch_history.values()) > self.max_retained_bytes and self._patch_history:
            if next(iter(self._patch_history)) == keep_version:
                break
            _, evicted = self._patch_history.popitem(last=False)
            evicted.path.unlink(missing_ok=True)

    def _record_patch_entry(self, entry: PatchHistoryEntry) -> None:
        old = self._patch_history.pop(entry.version, None)
        if old is not None and old.path != entry.path:
            old.path.unlink(missing_ok=True)
        self._patch_history[entry.version] = entry
        self._prune_history(keep_version=entry.version)

    def _ingest_catalog_dtypes(self, raw_dtypes: dict[str, str] | None) -> None:
        for name, dt_str in (raw_dtypes or {}).items():
            dt = getattr(torch, dt_str.removeprefix("torch."), None)
            if isinstance(dt, torch.dtype):
                self._catalog_dtypes[name] = dt

    def _resolve_target_dtype(self, name: str, t: torch.Tensor) -> torch.dtype:
        if (cat_dt := self._catalog_dtypes.get(name)) is not None:
            return cat_dt
        if not t.is_floating_point() or t.element_size() == 1 or self.rollout_dtype is None:
            return t.dtype
        return self.rollout_dtype

    def _iter_cast_params_lockstep(
        self,
        engine: Any,
        *,
        is_sender: bool,
        force_replace: bool = False,
        allow_gpu_diff: bool = False,
    ) -> Iterator[tuple[str, torch.Tensor | None, torch.Tensor]]:
        raw_iter = _iter_engine_params(engine, layered_summon=self.layered_summon)
        try:
            for name, tensor in raw_iter:
                t = tensor.detach()
                target_dt = self._resolve_target_dtype(name, t)
                if t.dtype != target_dt:
                    t = t.to(target_dt)
                if not is_sender:
                    del t
                    continue
                if is_frozen_tensor(name, self.frozen_prefixes):
                    meta_cur = t.to("meta")
                    del t
                    yield name, None, meta_cur
                    continue
                if (
                    allow_gpu_diff
                    and not force_replace
                    and name in self._base_snapshot
                    and t.device.type not in ("cpu", "meta")
                ):
                    t_contig = t.contiguous()
                    prev_dev = self._base_snapshot[name].to(device=t_contig.device)
                    del t
                    yield name, prev_dev, t_contig
                    del prev_dev, t_contig
                    continue
                if t.device.type == "cpu":
                    shares = t.numel() > 0 and t.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
                    cpu_cur = t.clone(memory_format=torch.contiguous_format) if shares else t.contiguous()
                else:
                    cpu_cur = t.contiguous().cpu()
                del t
                yield name, (None if force_replace else self._base_snapshot.get(name)), cpu_cur
                self._base_snapshot[name] = cpu_cur
        finally:
            for _ in raw_iter:
                pass

    def _update_snapshot_tensor(self, name: str, cpu_tensor: torch.Tensor) -> None:
        self._base_snapshot[name] = cpu_tensor

    def _drain_non_sender(self, engine: Any) -> None:
        for _ in self._iter_cast_params_lockstep(engine, is_sender=False):
            pass

    async def _http_request_with_retry(
        self,
        method: str,
        url: str,
        *,
        api_key: str | None,
        timeout_s: float,
        max_retries: int,
        backoff_s: float,
        headers: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        data_factory: Callable[[], Any] | None = None,
        on_status: Callable[[int, str], None] | None = None,
    ) -> dict[str, Any]:
        req_headers = dict(headers or {})
        if api_key:
            req_headers["Authorization"] = f"Bearer {api_key}"
        timeout = aiohttp.ClientTimeout(total=timeout_s, sock_connect=min(15.0, timeout_s))
        last_err: BaseException | None = None
        for attempt in range(1, max_retries + 1):
            session = await self._get_http_session()
            data = data_factory() if data_factory is not None else None
            try:
                async with session.request(
                    method, url, json=json_body, data=data, headers=req_headers, timeout=timeout
                ) as resp:
                    text = await resp.text()
                    if on_status is not None:
                        on_status(resp.status, text)
                    if resp.status >= 400:
                        err = RuntimeError(
                            f"Remote rollout {method} {url} failed with HTTP {resp.status}: {text[:500]}"
                        )
                        if resp.status in _TRANSIENT_HTTP_STATUSES and attempt < max_retries:
                            last_err = err
                            await asyncio.sleep(backoff_s * attempt)
                            continue
                        raise err
                    return json.loads(text) if text else {}
            except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, asyncio.TimeoutError) as e:
                last_err = e
                if attempt >= max_retries:
                    break
                await asyncio.sleep(backoff_s * attempt)
        assert last_err is not None
        raise RuntimeError(
            f"Remote rollout {method} {url} unreachable after {max_retries} attempt(s): {last_err}"
        ) from last_err

    async def _upload_file_striped_http(
        self,
        *,
        base_url: str,
        api_key: str | None,
        timeout_s: float,
        max_retries: int,
        backoff_s: float,
        version: int,
        file_path: Path,
        file_size: int,
        sha256_hex: str,
    ) -> None:
        """Parallel multi-stream byte-range striped upload for high-BDP cross-cluster WAN links."""
        min_chunk = (file_size + _MAX_HTTP_UPLOAD_CHUNKS - 1) // _MAX_HTTP_UPLOAD_CHUNKS
        eff_chunk_bytes = max(self.upload_chunk_bytes, min_chunk)
        if eff_chunk_bytes > (_MAX_UPLOAD_CHUNK_MBYTES << 20):
            raise _StripedUploadUnsupportedError("Payload too large for bounded chunk size; use streaming PUT.")
        num_chunks = (file_size + eff_chunk_bytes - 1) // eff_chunk_bytes
        if num_chunks <= 1:
            raise _StripedUploadUnsupportedError("Single chunk payload uses direct PUT.")

        upload_id = uuid.uuid4().hex[:16]
        sem = asyncio.Semaphore(min(self.upload_num_streams, num_chunks))

        def _read_slice_and_hash(off: int, length: int) -> tuple[bytes, str]:
            with open(file_path, "rb") as rf:
                rf.seek(off)
                buf = rf.read(length)
            return buf, hashlib.sha256(buf).hexdigest()

        def _check_chunk_supported(status: int, _text: str) -> None:
            if status in (404, 405):
                raise _StripedUploadUnsupportedError(f"Chunk upload endpoint returned HTTP {status}")

        async def _put_one_chunk(chunk_idx: int) -> None:
            off = chunk_idx * eff_chunk_bytes
            length = min(eff_chunk_bytes, file_size - off)
            async with sem:
                chunk_data, chunk_sha = await asyncio.to_thread(_read_slice_and_hash, off, length)
                await self._http_request_with_retry(
                    "PUT",
                    f"{base_url}/v1/verl/delta/patches/{int(version)}/chunks/{int(chunk_idx)}?upload_id={upload_id}",
                    api_key=api_key,
                    timeout_s=timeout_s,
                    max_retries=max_retries,
                    backoff_s=backoff_s,
                    headers={
                        "Content-Type": "application/octet-stream",
                        "Content-Length": str(len(chunk_data)),
                        "X-Chunk-SHA256": chunk_sha,
                    },
                    data_factory=lambda: chunk_data,
                    on_status=_check_chunk_supported,
                )

        await _gather_with_cancel([_put_one_chunk(i) for i in range(num_chunks)])
        await self._http_request_with_retry(
            "POST",
            f"{base_url}/v1/verl/delta/patches/{int(version)}/commit_chunks",
            api_key=api_key,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_s=backoff_s,
            json_body={
                "upload_id": upload_id,
                "num_chunks": num_chunks,
                "total_bytes": file_size,
                "expected_sha256": sha256_hex,
            },
        )

    async def _upload_file_direct_or_rpc(self, handle: Any, version: int, file_path: Path, sha256_hex: str) -> None:
        if hasattr(handle, "get_upload_target"):
            target = await _await_remote(handle, "get_upload_target")
            base_url = target["base_url"]
            api_key = target.get("api_key")
            timeout_s = float(target.get("control_timeout_s", 300.0))
            max_retries = max(int(target.get("max_retries", 3)), 1)
            backoff_s = float(target.get("retry_backoff_s", 0.5))
            file_size = file_path.stat().st_size
            if self.upload_num_streams > 1 and file_size > self.upload_chunk_bytes:
                try:
                    await self._upload_file_striped_http(
                        base_url=base_url,
                        api_key=api_key,
                        timeout_s=timeout_s,
                        max_retries=max_retries,
                        backoff_s=backoff_s,
                        version=version,
                        file_path=file_path,
                        file_size=file_size,
                        sha256_hex=sha256_hex,
                    )
                    return
                except _StripedUploadUnsupportedError:
                    pass
            await self._http_request_with_retry(
                "PUT",
                f"{base_url}/v1/verl/delta/patches/{int(version)}",
                api_key=api_key,
                timeout_s=timeout_s,
                max_retries=max_retries,
                backoff_s=backoff_s,
                headers={
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(file_size),
                    "X-Payload-SHA256": sha256_hex,
                },
                data_factory=lambda: _stream_file_chunks(file_path),
            )
            return
        raw_bytes = await asyncio.to_thread(file_path.read_bytes)
        await _await_remote(handle, "delta_upload_patch", version, raw_bytes, sha256_hex)

    async def _ensure_replicas_initialized(
        self, *, need_cold_start_digests: bool, can_skip_seed: bool
    ) -> tuple[list[dict[str, Any]], set[int]]:
        healths = list(await asyncio.gather(*[_await_remote(h, "check_health") for h in self._server_handles]))
        can_replay_from_v0 = self._version == 0 or (1 in self._patch_history)
        has_cold_anchored_patch = any(e.cold_start_anchored for e in self._patch_history.values())
        want_digests = bool(self.verify_sha256 and (need_cold_start_digests or has_cold_anchored_patch))

        init_indices: list[int] = []
        init_tasks = []
        reloaded_w0_non_target_indices: set[int] = set()
        for idx, (handle, info) in enumerate(zip(self._server_handles, healths, strict=True)):
            host_ver = int(info.get("host_copy_version") or 0)
            base_ver = int(info.get("base_version") or 0)
            unseeded_nonzero_base = bool(info.get("delta_initialized")) and (
                not bool(info.get("host_copy_seeded", True))
                or (base_ver > 0 and int(info.get("weight_version") or 0) == 0)
            )
            needs_reset = (
                bool(info.get("weights_dirty"))
                or (bool(info.get("delta_initialized")) and info.get("run_id") != self._run_id)
                or (host_ver > self._version)
                or unseeded_nonzero_base
            )
            if not (needs_reset or not bool(info.get("delta_initialized"))):
                continue

            self._cold_start_base_digests.pop(idx, None)
            if needs_reset or bool(info.get("available_patches")):
                await _await_remote(handle, "delta_reset")
            if not can_replay_from_v0:
                healths[idx] = await _await_remote(handle, "check_health")
                continue

            w0_is_target = bool(self._version == 0 and can_skip_seed)
            if not w0_is_target:
                reloaded_w0_non_target_indices.add(idx)
            init_indices.append(idx)
            init_tasks.append(
                _await_remote(
                    handle,
                    "delta_init",
                    base_version=0,
                    verify_sha256=self.verify_sha256,
                    frozen_prefixes=self.frozen_prefixes,
                    run_id=self._run_id,
                    include_catalog_digests=want_digests,
                    keep_paused=bool(not w0_is_target or needs_reset),
                )
            )

        if init_tasks:
            for idx, init_res in zip(init_indices, await asyncio.gather(*init_tasks), strict=True):
                self._ingest_catalog_dtypes(init_res.get("catalog_dtypes"))
                if init_res.get("catalog_base_sha256"):
                    self._cold_start_base_digests[idx] = dict(init_res["catalog_base_sha256"])
            refreshed = await asyncio.gather(
                *[_await_remote(self._server_handles[i], "check_health") for i in init_indices]
            )
            for idx, info in zip(init_indices, refreshed, strict=True):
                healths[idx] = info

        if ((not self._catalog_dtypes) or (want_digests and 0 not in self._cold_start_base_digests)) and any(
            bool(h.get("delta_initialized")) for h in healths
        ):
            ready_idx = (
                0
                if bool(healths[0].get("delta_initialized"))
                else next(i for i, h in enumerate(healths) if bool(h.get("delta_initialized")))
            )
            with contextlib.suppress(Exception):
                cat = await _await_remote(
                    self._server_handles[ready_idx], "delta_catalog_info", include_digests=want_digests
                )
                self._ingest_catalog_dtypes(cat.get("dtypes"))
                if cat.get("base_sha256"):
                    self._cold_start_base_digests[ready_idx] = dict(cat["base_sha256"])

        return healths, reloaded_w0_non_target_indices

    def _negotiate_compression(self, healths: list[dict[str, Any]], *, use_v2: bool) -> Literal["zstd", "zlib", "none"]:
        if not use_v2 or self.compression == "none":
            return "none"
        remote_sets = [set(h.get("supported_compressions") or ["zstd", "zlib", "none"]) for h in healths]
        common = set.intersection(*remote_sets) if remote_sets else {"zlib", "none"}
        if self.compression == "zstd":
            if not has_zstd():
                raise RuntimeError("compression='zstd' requested, but trainer lacks `zstandard` package.")
            if "zstd" not in common:
                raise RuntimeError("compression='zstd' requested, but one or more remote replicas do not support zstd.")
            return "zstd"
        if self.compression == "zlib":
            return "zlib" if "zlib" in common else "none"
        if has_zstd() and "zstd" in common:
            return "zstd"
        return "zlib" if "zlib" in common else "none"

    def _build_full_replace_snapshot_file(
        self,
        dst_path: Path,
        *,
        use_v2: bool,
        compression: Literal["zstd", "zlib", "none"],
        explicit_base_digests: dict[str, str] | None,
    ) -> tuple[int, str]:
        compute_dig = bool(self.verify_sha256 and use_v2)
        patches, base_digests, target_digests = diff_sparse_patches(
            None,
            self._base_snapshot,
            mode="replace",
            block_bytes=self.block_bytes,
            frozen_prefixes=self.frozen_prefixes,
            dense_fallback=bool(use_v2),
            compute_digests=compute_dig,
            explicit_base_digests=explicit_base_digests if compute_dig else None,
            digest_workers=self.hash_threads,
        )
        return encode_sparse_patches_to_file(
            patches,
            dst_path,
            mode="replace",
            compression=compression if use_v2 else "none",
            compress_level=self.compress_level,
            zstd_threads=self.zstd_threads,
            base_sha256=base_digests if (compute_dig and base_digests) else None,
            target_sha256=target_digests if (compute_dig and target_digests) else None,
        )

    def _can_replay_entry_on_replica(
        self,
        replica_idx: int,
        entry: PatchHistoryEntry,
        health: dict[str, Any],
        *,
        expected_prev_version: int,
    ) -> bool:
        rep_v2 = int(health.get("sparse_disk_version", 1)) >= 2
        if entry.use_v2 and not rep_v2:
            return False
        rep_comps = set(health.get("supported_compressions") or (["zstd", "zlib", "none"] if rep_v2 else ["none"]))
        if entry.compression not in rep_comps:
            return False
        if self.verify_sha256 and rep_v2:
            if not entry.has_digests or not entry.has_base_digests:
                return False
            if entry.mode == "replace":
                if entry.cold_start_anchored:
                    rep_cold = self._cold_start_base_digests.get(replica_idx)
                    if expected_prev_version != 0 or rep_cold is None:
                        return False
                    if _digests_fingerprint(rep_cold) != entry.base_digests_fingerprint:
                        return False
                elif expected_prev_version != entry.version - 1:
                    return False
        return True

    def _classify_replica_incremental(
        self, replica_idx: int, health: dict[str, Any], target_version: int
    ) -> tuple[bool, set[int], list[int]]:
        is_init = (
            bool(health.get("delta_initialized"))
            and health.get("run_id") == self._run_id
            and bool(health.get("host_copy_seeded", True))
            and not (int(health.get("base_version") or 0) > 0 and int(health.get("weight_version") or 0) == 0)
        )
        host_ver = int(health.get("host_copy_version") or 0) if is_init else 0
        available = set(health.get("available_patches") or []) if is_init else set()
        needed = list(range(host_ver + 1, target_version + 1))
        can_incremental = is_init and all(
            v in self._patch_history
            and self._can_replay_entry_on_replica(
                replica_idx, self._patch_history[v], health, expected_prev_version=v - 1
            )
            for v in needed
        )
        return can_incremental, available, [v for v in needed if v not in available]

    async def _upload_and_stage_replica(
        self,
        replica_idx: int,
        handle: Any,
        health: dict[str, Any],
        target_version: int,
        *,
        use_v2: bool,
        compression: Literal["zstd", "zlib", "none"],
        reloaded_w0_non_target_indices: set[int] | None = None,
    ) -> tuple[int, float, float]:
        can_incremental, _available, missing = self._classify_replica_incremental(replica_idx, health, target_version)
        t_up0 = time.perf_counter()
        uploaded_bytes = 0

        if not can_incremental:
            rep_use_v2 = int(health.get("sparse_disk_version", 1)) >= 2
            rep_compression = self._negotiate_compression([health], use_v2=rep_use_v2)
            await _await_remote(handle, "delta_reset")
            reloaded_w0_on_gpu = False
            try:
                reloaded_w0_on_gpu = True
                if reloaded_w0_non_target_indices is not None:
                    reloaded_w0_non_target_indices.add(replica_idx)
                init_res = await _await_remote(
                    handle,
                    "delta_init",
                    base_version=target_version - 1,
                    verify_sha256=bool(self.verify_sha256 and rep_use_v2),
                    frozen_prefixes=self.frozen_prefixes,
                    run_id=self._run_id,
                    include_catalog_digests=bool(self.verify_sha256 and rep_use_v2),
                    keep_paused=True,
                )
                self._ingest_catalog_dtypes(init_res.get("catalog_dtypes"))
                rep_base_digests = dict(init_res.get("catalog_base_sha256") or {})
                if rep_base_digests:
                    self._cold_start_base_digests[replica_idx] = rep_base_digests

                snap_bytes = sum(int(t.numel()) * int(t.element_size()) for t in self._base_snapshot.values())
                resync_file = (
                    self._ensure_stage_dir(required_bytes=snap_bytes)
                    / f"resync_r{replica_idx}_v{target_version}.safetensors"
                )
                try:
                    full_len, full_sha = self._build_full_replace_snapshot_file(
                        resync_file,
                        use_v2=rep_use_v2,
                        compression=rep_compression,
                        explicit_base_digests=rep_base_digests or self._cold_start_base_digests.get(replica_idx),
                    )
                    await self._upload_file_direct_or_rpc(handle, target_version, resync_file, full_sha)
                    uploaded_bytes += full_len
                finally:
                    resync_file.unlink(missing_ok=True)

                upload_s = time.perf_counter() - t_up0
                t_st0 = time.perf_counter()
                if rep_use_v2:
                    await _await_remote(handle, "delta_stage", target_version)
                return uploaded_bytes, upload_s, time.perf_counter() - t_st0
            except BaseException as exc:
                if reloaded_w0_on_gpu:
                    with contextlib.suppress(BaseException):
                        await _await_remote(handle, "delta_reset")
                    with contextlib.suppress(BaseException):
                        await _await_remote(handle, "abort_all_requests", reset_prefix_cache=False, reject_request=True)
                    exc.remote_weights_dirty = True  # type: ignore[attr-defined]
                    if isinstance(exc, Exception) and "REMOTE_WEIGHTS_DIRTY" not in str(exc):
                        err = RuntimeError(
                            f"REMOTE_WEIGHTS_DIRTY: replica {replica_idx} failed mid-resync after "
                            f"delta_init(base_version={target_version - 1}): {exc}"
                        )
                        err.remote_weights_dirty = True  # type: ignore[attr-defined]
                        raise err from exc
                raise

        for v in missing:
            entry = self._patch_history[v]
            await self._upload_file_direct_or_rpc(handle, v, entry.path, entry.sha256)
            uploaded_bytes += entry.nbytes
        upload_s = time.perf_counter() - t_up0
        t_st0 = time.perf_counter()
        if use_v2:
            await _await_remote(handle, "delta_stage", target_version)
        return uploaded_bytes, upload_s, time.perf_counter() - t_st0

    async def _stage_replicas_coordinated(
        self,
        replica_entries: list[tuple[int, Any, dict[str, Any]]],
        target_version: int,
        *,
        use_v2: bool,
        compression: Literal["zstd", "zlib", "none"],
        reloaded_w0_non_target_indices: set[int] | None = None,
    ) -> tuple[int, int, float, float]:
        """Upload-once across WAN + intra-cluster k-ary tree peer fan-out + pipelined CPU staging."""
        if not replica_entries:
            return 0, 0, 0.0, 0.0

        resync_entries: list[tuple[int, Any, dict[str, Any]]] = []
        inc_entries: list[tuple[int, Any, dict[str, Any]]] = []
        available_by_rep: dict[int, set[int]] = {}
        missing_by_rep: dict[int, list[int]] = {}
        handle_map: dict[int, Any] = {}

        for idx, h, info in replica_entries:
            handle_map[idx] = h
            can_inc, avail, missing = self._classify_replica_incremental(idx, info, target_version)
            if can_inc:
                inc_entries.append((idx, h, info))
                available_by_rep[idx] = avail
                missing_by_rep[idx] = missing
            else:
                resync_entries.append((idx, h, info))
                if reloaded_w0_non_target_indices is not None:
                    reloaded_w0_non_target_indices.add(idx)

        resync_coros = [
            self._upload_and_stage_replica(
                idx,
                h,
                info,
                target_version,
                use_v2=use_v2,
                compression=compression,
                reloaded_w0_non_target_indices=reloaded_w0_non_target_indices,
            )
            for idx, h, info in resync_entries
        ]

        async def _run_incremental_fanout() -> tuple[int, int, float, float]:
            if not inc_entries:
                return 0, 0, 0.0, 0.0

            peer_urls: dict[int, str] = {}
            if self.peer_fanout and len(inc_entries) > 1:
                probe_indices = [
                    idx
                    for idx, h, _ in inc_entries
                    if hasattr(h, "get_upload_target") and hasattr(h, "delta_pull_patch")
                ]
                if len(probe_indices) > 1:
                    targets = await asyncio.gather(
                        *[_await_remote(handle_map[idx], "get_upload_target") for idx in probe_indices]
                    )
                    for idx, tgt in zip(probe_indices, targets, strict=True):
                        if p_url := (tgt.get("peer_url") or tgt.get("base_url")):
                            peer_urls[idx] = str(p_url)

            t_up_start = time.perf_counter()
            wan_bytes, peer_bytes = 0, 0
            remaining_counts = {idx: len(missing_by_rep[idx]) for idx, _, _ in inc_entries}
            upload_finish_times: dict[int, float] = {}
            stage_tasks: dict[int, asyncio.Task[float]] = {}

            async def _stage_one_rep(rep_idx: int) -> float:
                t_s0 = time.perf_counter()
                if use_v2:
                    await _await_remote(handle_map[rep_idx], "delta_stage", target_version)
                return time.perf_counter() - t_s0

            def _mark_received(rep_idx: int, ver: int) -> None:
                available_by_rep[rep_idx].add(ver)
                remaining_counts[rep_idx] -= 1
                if remaining_counts[rep_idx] == 0 and rep_idx not in stage_tasks:
                    upload_finish_times[rep_idx] = time.perf_counter() - t_up_start
                    stage_tasks[rep_idx] = asyncio.create_task(_stage_one_rep(rep_idx))

            async def _direct_upload_many(indices: list[int], ver: int, entry: PatchHistoryEntry) -> int:
                await _gather_with_cancel(
                    [self._upload_file_direct_or_rpc(handle_map[idx], ver, entry.path, entry.sha256) for idx in indices]
                )
                for idx in indices:
                    _mark_received(idx, ver)
                return entry.nbytes * len(indices)

            try:
                for idx, _, _ in inc_entries:
                    if remaining_counts[idx] == 0:
                        upload_finish_times[idx] = 0.0
                        stage_tasks[idx] = asyncio.create_task(_stage_one_rep(idx))

                for v in sorted({v for vs in missing_by_rep.values() for v in vs}):
                    entry = self._patch_history[v]
                    needing_v = [idx for idx, _, _ in inc_entries if v in missing_by_rep[idx]]
                    existing_donors = [
                        idx for idx, _, _ in inc_entries if v in available_by_rep[idx] and idx in peer_urls
                    ]
                    can_fanout = (
                        self.peer_fanout
                        and len(peer_urls) >= 2
                        and (len(needing_v) > 1 or bool(existing_donors))
                        and any(idx in peer_urls for idx in [*existing_donors, *needing_v])
                    )
                    if not can_fanout:
                        wan_bytes += await _direct_upload_many(needing_v, v, entry)
                        continue

                    ready_donors = list(existing_donors)
                    pending_children = list(needing_v)
                    if not ready_donors:
                        lead_pos = next((i for i, r in enumerate(pending_children) if r in peer_urls), 0)
                        lead_idx = pending_children.pop(lead_pos)
                        wan_bytes += await _direct_upload_many([lead_idx], v, entry)
                        if lead_idx in peer_urls:
                            ready_donors.append(lead_idx)

                    while pending_children:
                        if not ready_donors:
                            wan_bytes += await _direct_upload_many(pending_children, v, entry)
                            pending_children.clear()
                            break
                        wave_cap = len(ready_donors) * self.fanout_degree
                        wave, pending_children = pending_children[:wave_cap], pending_children[wave_cap:]

                        async def _pull_or_fallback(
                            donor_rep: int,
                            child_rep: int,
                            patch_ver: int = v,
                            patch_entry: PatchHistoryEntry = entry,
                        ) -> tuple[int, int, bool]:
                            donor_url, child_url = peer_urls.get(donor_rep), peer_urls.get(child_rep)
                            if (
                                donor_url
                                and donor_url != child_url
                                and hasattr(handle_map[child_rep], "delta_pull_patch")
                            ):
                                try:
                                    await _await_remote(
                                        handle_map[child_rep],
                                        "delta_pull_patch",
                                        patch_ver,
                                        donor_url,
                                        patch_entry.sha256,
                                    )
                                    return donor_rep, child_rep, True
                                except Exception as pull_exc:
                                    logger.warning(
                                        "Intra-cluster peer pull v=%d (%s -> replica %d) failed (%s); "
                                        "falling back to direct trainer upload.",
                                        patch_ver,
                                        donor_url,
                                        child_rep,
                                        pull_exc,
                                    )
                            await self._upload_file_direct_or_rpc(
                                handle_map[child_rep], patch_ver, patch_entry.path, patch_entry.sha256
                            )
                            return donor_rep, child_rep, False

                        wave_results = await _gather_with_cancel(
                            [
                                _pull_or_fallback(ready_donors[pos % len(ready_donors)], child_idx)
                                for pos, child_idx in enumerate(wave)
                            ]
                        )
                        donor_attempts: dict[int, int] = {}
                        donor_successes: dict[int, int] = {}
                        for donor_idx, child_idx, used_peer in wave_results:
                            donor_attempts[donor_idx] = donor_attempts.get(donor_idx, 0) + 1
                            if used_peer:
                                donor_successes[donor_idx] = donor_successes.get(donor_idx, 0) + 1
                                peer_bytes += entry.nbytes
                            else:
                                wan_bytes += entry.nbytes
                            _mark_received(child_idx, v)
                            if child_idx in peer_urls:
                                ready_donors.append(child_idx)
                        dead_donors = {
                            d_idx
                            for d_idx, att in donor_attempts.items()
                            if att > 0 and donor_successes.get(d_idx, 0) == 0
                        }
                        if dead_donors:
                            ready_donors = [d_idx for d_idx in ready_donors if d_idx not in dead_donors]
                            for d_idx in dead_donors:
                                peer_urls.pop(d_idx, None)

                stage_durations = await asyncio.gather(*stage_tasks.values()) if stage_tasks else []
                return (
                    wan_bytes,
                    peer_bytes,
                    max(upload_finish_times.values(), default=0.0),
                    max(stage_durations, default=0.0),
                )
            finally:
                pending_stage = [t for t in stage_tasks.values() if not t.done()]
                if pending_stage:
                    for t in pending_stage:
                        t.cancel()
                    await asyncio.gather(*pending_stage, return_exceptions=True)
                for t in stage_tasks.values():
                    if t.done() and not t.cancelled():
                        with contextlib.suppress(BaseException):
                            _ = t.exception()

        if resync_coros:
            all_res = await _gather_with_cancel([_run_incremental_fanout(), *resync_coros])
            wan_b, peer_b, inc_up_s, inc_st_s = all_res[0]  # type: ignore[misc]
            for r_bytes, r_up_s, r_st_s in all_res[1:]:  # type: ignore[misc]
                wan_b += r_bytes
                inc_up_s = max(inc_up_s, r_up_s)
                inc_st_s = max(inc_st_s, r_st_s)
            return wan_b, peer_b, inc_up_s, inc_st_s
        return await _run_incremental_fanout()

    async def _resume_paused_clean_replicas(self, healths: list[dict[str, Any]]) -> None:
        tasks = [
            _await_remote(h, "resume_generation")
            for h, info in zip(self._server_handles, healths, strict=True)
            if not bool(info.get("weights_dirty"))
            and (bool(info.get("submission_paused")) or bool(info.get("kv_cache_released")))
        ]
        if tasks:
            await asyncio.gather(*tasks)

    async def _commit_all_replicas(
        self,
        target_version: int,
        global_steps: int | None,
        *,
        reloaded_w0_non_target_indices: set[int] | None = None,
    ) -> float:
        t0 = time.perf_counter()
        in_gpu_commit_window = False
        released_kv = False
        w0_indices = reloaded_w0_non_target_indices if reloaded_w0_non_target_indices is not None else set()
        try:
            await asyncio.gather(
                *[_await_remote(h, "abort_all_requests", reset_prefix_cache=True) for h in self._server_handles]
            )
            if self.free_remote_kv_cache:
                released_kv = True
                await asyncio.gather(*[_await_remote(h, "release_kv_cache") for h in self._server_handles])

            in_gpu_commit_window = True
            await asyncio.gather(
                *[
                    _await_remote(h, "delta_commit", target_version, global_steps=global_steps, clear_kv_cache=True)
                    for h in self._server_handles
                ]
            )
            if self.verify_live_gpu_sha256 and self._expected_target_digests:
                await self._verify_remote_gpu_digests()
                self._last_live_verified_version = target_version
            in_gpu_commit_window = False
            w0_indices.clear()

            if released_kv:
                await asyncio.gather(*[_await_remote(h, "resume_kv_cache") for h in self._server_handles])
            await asyncio.gather(*[_await_remote(h, "resume_generation") for h in self._server_handles])
            return time.perf_counter() - t0
        except BaseException as exc:
            if not in_gpu_commit_window:
                safe_handles = [h for i, h in enumerate(self._server_handles) if i not in w0_indices]
                if released_kv:
                    await asyncio.gather(
                        *[_await_remote(h, "resume_kv_cache") for h in self._server_handles], return_exceptions=True
                    )
                if safe_handles:
                    await asyncio.gather(
                        *[_await_remote(h, "resume_generation") for h in safe_handles], return_exceptions=True
                    )
            else:
                exc.remote_weights_dirty = True  # type: ignore[attr-defined]
                await asyncio.gather(
                    *[
                        _await_remote(h, "abort_all_requests", reset_prefix_cache=False, reject_request=True)
                        for h in self._server_handles
                    ],
                    return_exceptions=True,
                )
                if isinstance(exc, Exception) and "REMOTE_WEIGHTS_DIRTY" not in str(exc):
                    dirty_err = RuntimeError(f"REMOTE_WEIGHTS_DIRTY: {exc}")
                    dirty_err.remote_weights_dirty = True  # type: ignore[attr-defined]
                    raise dirty_err from exc
            raise

    async def _verify_remote_gpu_digests(self) -> None:
        wanted_names = list(self._expected_target_digests.keys())
        reports = await asyncio.gather(
            *[_await_remote(h, "delta_parameter_sha256", wanted_names) for h in self._server_handles]
        )
        for rep_idx, rep in enumerate(reports):
            workers = rep.get("workers") or []
            if not workers:
                raise RuntimeError(f"Replica {rep_idx} returned empty worker list for delta_parameter_sha256")
            rep_ws = self._replica_world_sizes[rep_idx] if rep_idx < len(self._replica_world_sizes) else 1
            rep_verified = 0
            for worker in workers:
                ckpt_digests = worker.get("checkpoint_digests") or {}
                has_reload_plan = bool(worker.get("has_reload_plan"))
                source_map = (
                    ckpt_digests
                    if ckpt_digests
                    else ((worker.get("digests") or {}) if (not has_reload_plan and rep_ws == 1) else {})
                )
                for name, got_sha in source_map.items():
                    if (exp_sha := self._expected_target_digests.get(name)) is not None:
                        if got_sha != exp_sha:
                            raise RuntimeError(
                                f"Live GPU post-reload SHA-256 mismatch on replica={rep_idx} {name!r}: "
                                f"got={got_sha[:16]} expected={exp_sha[:16]}"
                            )
                        rep_verified += 1
            if rep_verified == 0 and rep_ws == 1 and all(not bool(w.get("has_reload_plan")) for w in workers):
                raise RuntimeError(
                    f"verify_live_gpu_sha256=True verified 0 parameters on TP=1 replica {rep_idx}; "
                    "check parameter/catalog name mapping."
                )

    def _broadcast_preflight_status(self, err_msg: str | None, *, world_size: int, is_sender: bool) -> None:
        if world_size <= 1 or not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            if err_msg is not None:
                raise RuntimeError(err_msg)
            return
        box: list[str | None] = [err_msg if is_sender else None]
        torch.distributed.broadcast_object_list(box, src=0)
        if box[0] is not None:
            raise RuntimeError(box[0])

    async def send_weights(self, engine: Any, global_steps: int | None = None) -> dict[str, float] | None:
        t_total0 = time.perf_counter()
        rank, world_size = _dist_rank_world()
        is_sender = rank == 0

        if not is_sender:
            self._broadcast_preflight_status(None, world_size=world_size, is_sender=False)
            self._drain_non_sender(engine)
            return None

        can_skip_seed = bool(self.skip_seed and (global_steps is None or int(global_steps) == 0))
        healths: list[dict[str, Any]] = []
        reloaded_w0_non_target_indices: set[int] = set()
        use_v2 = True
        effective_mode: Literal["xor", "replace"] = self.mode
        effective_compression: Literal["zstd", "zlib", "none"] = "none"
        force_replace = bool(not self._seeded and not can_skip_seed) or bool(self._seeded and not self._snapshot_valid)

        try:
            if not self._server_handles:
                raise RuntimeError("configure_targets() must be called before send_weights()")
            healths, reloaded_w0_non_target_indices = await self._ensure_replicas_initialized(
                need_cold_start_digests=bool(force_replace and self._version == 0 and self.verify_sha256),
                can_skip_seed=can_skip_seed,
            )
            use_v2 = all(int(h.get("sparse_disk_version", 1)) >= 2 for h in healths)
            effective_mode = self.mode if use_v2 else "replace"
            effective_compression = self._negotiate_compression(healths, use_v2=use_v2)
        except BaseException as pre_exc:
            self._broadcast_preflight_status(
                f"CrossClusterDelta pre-flight failed: {pre_exc}", world_size=world_size, is_sender=True
            )
            raise
        else:
            self._broadcast_preflight_status(None, world_size=world_size, is_sender=True)

        try:
            return await self._send_weights_post_preflight(
                engine=engine,
                global_steps=global_steps,
                t_total0=t_total0,
                can_skip_seed=can_skip_seed,
                force_replace=force_replace,
                healths=healths,
                use_v2=use_v2,
                effective_mode=effective_mode,
                effective_compression=effective_compression,
                reloaded_w0_non_target_indices=reloaded_w0_non_target_indices,
            )
        except BaseException as exc:
            if reloaded_w0_non_target_indices and not getattr(exc, "remote_weights_dirty", False):
                await asyncio.gather(
                    *[
                        _await_remote(
                            self._server_handles[i], "abort_all_requests", reset_prefix_cache=False, reject_request=True
                        )
                        for i in sorted(reloaded_w0_non_target_indices)
                    ],
                    return_exceptions=True,
                )
                exc.remote_weights_dirty = True  # type: ignore[attr-defined]
                if isinstance(exc, Exception) and "REMOTE_WEIGHTS_DIRTY" not in str(exc):
                    dirty_err = RuntimeError(f"REMOTE_WEIGHTS_DIRTY: {exc}")
                    dirty_err.remote_weights_dirty = True  # type: ignore[attr-defined]
                    raise dirty_err from exc
            raise

    async def _audit_before_noop_resume(self) -> None:
        if (
            self.verify_live_gpu_sha256
            and self._expected_target_digests
            and self._last_live_verified_version != self._version
        ):
            await self._verify_remote_gpu_digests()
            self._last_live_verified_version = self._version

    async def _send_weights_post_preflight(
        self,
        *,
        engine: Any,
        global_steps: int | None,
        t_total0: float,
        can_skip_seed: bool,
        force_replace: bool,
        healths: list[dict[str, Any]],
        use_v2: bool,
        effective_mode: Literal["xor", "replace"],
        effective_compression: Literal["zstd", "zlib", "none"],
        reloaded_w0_non_target_indices: set[int],
    ) -> dict[str, float]:
        t_diff0 = time.perf_counter()
        stats = DeltaDiffStats()
        compute_digests = bool(self.verify_sha256 or self.verify_live_gpu_sha256)
        if not compute_digests:
            self._snapshot_digests.clear()
            self._expected_target_digests.clear()
        elif self._seeded and self._snapshot_valid and self._base_snapshot:
            missing_digest_items = [
                (n, t)
                for n, t in self._base_snapshot.items()
                if t.numel() > 0
                and not is_frozen_tensor(n, self.frozen_prefixes)
                and (n not in self._snapshot_digests or n not in self._expected_target_digests)
            ]
            if missing_digest_items:
                backfilled = compute_tensor_digests_parallel(missing_digest_items, max_workers=self.hash_threads)
                self._snapshot_digests.update(backfilled)
                self._expected_target_digests.update(backfilled)

        if not self._seeded and can_skip_seed:
            self._snapshot_valid = False
            self._snapshot_digests.clear()
            seed_digest_items: list[tuple[str, torch.Tensor]] = []
            for name, _prev, cur in self._iter_cast_params_lockstep(engine, is_sender=True):
                stats.total_tensors += 1
                stats.total_bytes += int(cur.numel()) * int(cur.element_size())
                if is_frozen_tensor(name, self.frozen_prefixes):
                    stats.frozen_tensors += 1
                elif compute_digests and cur.numel() > 0:
                    seed_digest_items.append((name, cur))
            if seed_digest_items:
                computed_seed = compute_tensor_digests_parallel(seed_digest_items, max_workers=self.hash_threads)
                self._expected_target_digests.update(computed_seed)
                self._snapshot_digests.update(computed_seed)
                del seed_digest_items
            await self._audit_before_noop_resume()
            self._seeded = True
            self._snapshot_valid = True
            if global_steps is not None:
                await asyncio.gather(
                    *[_await_remote(h, "set_global_steps", global_steps) for h in self._server_handles]
                )
            await self._resume_paused_clean_replicas(healths)
            return {
                "checkpoint_engine/version": float(self._version),
                "checkpoint_engine/total_tensors": float(stats.total_tensors),
                "checkpoint_engine/changed_tensors": 0.0,
                "checkpoint_engine/changed_tensor_ratio": 0.0,
                "checkpoint_engine/raw_model_mbytes": stats.total_bytes / (1 << 20),
                "checkpoint_engine/payload_mbytes": 0.0,
                "checkpoint_engine/compression_ratio": 0.0,
                "checkpoint_engine/sync_time_s": time.perf_counter() - t_total0,
            }

        self._snapshot_valid = False
        cold_start_anchored = False
        if force_replace:
            self._snapshot_digests.clear()
            if self._version == 0:
                explicit_base = self._cold_start_base_digests.get(0)
                cold_start_anchored = True
            else:
                explicit_base = dict(self._expected_target_digests) if self._expected_target_digests else None
            patches, base_digests, target_digests = diff_sparse_patches_iter(
                self._iter_cast_params_lockstep(engine, is_sender=True, force_replace=True),
                mode="replace",
                block_bytes=self.block_bytes,
                frozen_prefixes=self.frozen_prefixes,
                dense_fallback=bool(use_v2),
                compute_digests=compute_digests,
                explicit_base_digests=explicit_base if (self.verify_sha256 and use_v2) else None,
                digest_workers=self.hash_threads,
                stats=stats,
            )
            encode_mode: Literal["xor", "replace"] = "replace"
            self._seeded = True
        else:
            eff_dense_ratio = (
                self.compressed_xor_dense_ratio
                if (self.dense_fallback and use_v2 and effective_mode == "xor" and effective_compression != "none")
                else None
            )
            patches, base_digests, target_digests = diff_sparse_patches_iter(
                self._iter_cast_params_lockstep(
                    engine, is_sender=True, force_replace=False, allow_gpu_diff=self.gpu_accelerated_diff
                ),
                mode=effective_mode,
                block_bytes=self.block_bytes,
                frozen_prefixes=self.frozen_prefixes,
                dense_fallback=bool(self.dense_fallback and use_v2),
                dense_fallback_ratio=eff_dense_ratio,
                compute_digests=compute_digests,
                known_base_digests=self._snapshot_digests if (compute_digests and self._snapshot_digests) else None,
                digest_workers=self.hash_threads,
                on_changed_cpu_tensor=self._update_snapshot_tensor,
                stats=stats,
            )
            encode_mode = effective_mode

        if compute_digests:
            if force_replace:
                self._snapshot_digests = dict(target_digests)
            elif target_digests:
                self._snapshot_digests.update(target_digests)
        else:
            self._snapshot_digests.clear()
            self._expected_target_digests.clear()

        if not patches:
            self._snapshot_valid = True
            diff_encode_s = time.perf_counter() - t_diff0
            if self._version > 0:
                lagging = [
                    (idx, h, info)
                    for idx, (h, info) in enumerate(zip(self._server_handles, healths, strict=True))
                    if int(info.get("weight_version") or 0) < self._version or info.get("run_id") != self._run_id
                ]
                if lagging:
                    await self._stage_replicas_coordinated(
                        lagging,
                        self._version,
                        use_v2=use_v2,
                        compression=effective_compression,
                        reloaded_w0_non_target_indices=reloaded_w0_non_target_indices,
                    )
                    await self._commit_all_replicas(
                        self._version, global_steps, reloaded_w0_non_target_indices=reloaded_w0_non_target_indices
                    )
                else:
                    await self._audit_before_noop_resume()
                    if global_steps is not None:
                        await asyncio.gather(
                            *[_await_remote(h, "set_global_steps", global_steps) for h in self._server_handles]
                        )
                    await self._resume_paused_clean_replicas(healths)
            else:
                await self._audit_before_noop_resume()
                if global_steps is not None:
                    await asyncio.gather(
                        *[_await_remote(h, "set_global_steps", global_steps) for h in self._server_handles]
                    )
                await self._resume_paused_clean_replicas(healths)
            return {
                "checkpoint_engine/version": float(self._version),
                "checkpoint_engine/total_tensors": float(stats.total_tensors),
                "checkpoint_engine/changed_tensors": 0.0,
                "checkpoint_engine/changed_tensor_ratio": 0.0,
                "checkpoint_engine/raw_model_mbytes": stats.total_bytes / (1 << 20),
                "checkpoint_engine/payload_mbytes": 0.0,
                "checkpoint_engine/compression_ratio": 0.0,
                "checkpoint_engine/diff_encode_s": diff_encode_s,
                "checkpoint_engine/sync_time_s": time.perf_counter() - t_total0,
            }

        next_version = self._version + 1
        stage_dir = self._ensure_stage_dir(required_bytes=stats.uncompressed_patch_bytes)
        patch_path = stage_dir / f"delta-v{next_version:012d}.safetensors"
        use_digests = bool(self.verify_sha256 and use_v2)
        payload_len, payload_sha = encode_sparse_patches_to_file(
            patches,
            patch_path,
            mode=encode_mode if use_v2 else "replace",
            compression=effective_compression if use_v2 else "none",
            compress_level=self.compress_level,
            zstd_threads=self.zstd_threads,
            base_sha256=base_digests if (use_digests and base_digests) else None,
            target_sha256=target_digests if (use_digests and target_digests) else None,
        )
        del patches
        self._snapshot_valid = True
        diff_encode_s = time.perf_counter() - t_diff0

        if compute_digests:
            if force_replace:
                self._expected_target_digests = dict(target_digests)
            else:
                self._expected_target_digests.update(target_digests)

        self._record_patch_entry(
            PatchHistoryEntry(
                version=next_version,
                path=patch_path,
                nbytes=payload_len,
                sha256=payload_sha,
                use_v2=use_v2,
                mode=encode_mode if use_v2 else "replace",
                compression=effective_compression if use_v2 else "none",
                has_digests=bool(use_digests and target_digests),
                has_base_digests=bool(use_digests and base_digests and len(base_digests) == len(target_digests)),
                cold_start_anchored=bool(cold_start_anchored and base_digests),
                base_digests_fingerprint=_digests_fingerprint(base_digests) if cold_start_anchored else None,
            )
        )
        self._version = next_version

        all_rep_entries = [
            (idx, h, info) for idx, (h, info) in enumerate(zip(self._server_handles, healths, strict=True))
        ]
        wan_uploaded_bytes, peer_pulled_bytes, max_upload_s, max_stage_s = await self._stage_replicas_coordinated(
            all_rep_entries,
            next_version,
            use_v2=use_v2,
            compression=effective_compression,
            reloaded_w0_non_target_indices=reloaded_w0_non_target_indices,
        )
        commit_s = await self._commit_all_replicas(
            next_version, global_steps, reloaded_w0_non_target_indices=reloaded_w0_non_target_indices
        )
        total_s = time.perf_counter() - t_total0

        raw_mbytes = stats.total_bytes / (1 << 20)
        changed_raw_mbytes = stats.changed_raw_bytes / (1 << 20)
        payload_mbytes = payload_len / (1 << 20)
        compression_ratio = (stats.total_bytes / payload_len) if payload_len > 0 else 0.0
        changed_comp_ratio = (stats.changed_raw_bytes / payload_len) if payload_len > 0 else 0.0

        return {
            "checkpoint_engine/version": float(self._version),
            "checkpoint_engine/total_tensors": float(stats.total_tensors),
            "checkpoint_engine/changed_tensors": float(stats.changed_tensors),
            "checkpoint_engine/sparse_tensors": float(stats.sparse_tensors),
            "checkpoint_engine/dense_fallback_tensors": float(stats.dense_fallback_tensors),
            "checkpoint_engine/changed_tensor_ratio": (
                stats.changed_tensors / max(stats.total_tensors - stats.frozen_tensors, 1)
            ),
            "checkpoint_engine/raw_model_mbytes": raw_mbytes,
            "checkpoint_engine/changed_raw_mbytes": changed_raw_mbytes,
            "checkpoint_engine/payload_mbytes": payload_mbytes,
            "checkpoint_engine/wan_uploaded_mbytes": wan_uploaded_bytes / (1 << 20),
            "checkpoint_engine/peer_pulled_mbytes": peer_pulled_bytes / (1 << 20),
            "checkpoint_engine/compression_ratio": compression_ratio,
            "checkpoint_engine/changed_compression_ratio": changed_comp_ratio,
            "checkpoint_engine/diff_encode_s": diff_encode_s,
            "checkpoint_engine/upload_s": max_upload_s,
            "checkpoint_engine/stage_cpu_s": max_stage_s,
            "checkpoint_engine/pause_commit_s": commit_s,
            "checkpoint_engine/sync_time_s": total_s,
        }
