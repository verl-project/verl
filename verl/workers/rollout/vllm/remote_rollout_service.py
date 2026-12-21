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
"""Standalone cross-cluster vLLM rollout service with ``sparse_disk/2`` two-stage delta sync.

Designed to run on a completely separate rollout cluster (zero Ray dependency,
zero shared filesystem with the training cluster), aligning with:
- verl decoupled rollout service roadmap (PR #8526)
- verl standalone replica lifecycle contract (PR #8168)
- vLLM native ``SparseDiskWeightTransferEngine`` ``sparse_disk/2`` (bitwise-XOR +
  ``SDZ1`` Zstd/zlib compression + two-stage CPU background staging + fail-closed
  SHA-256 verification).

Can be launched standalone inside a pure ``vllm`` container without ``ray``,
``tensordict``, or ``transfer_queue`` installed.
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import base64
import concurrent.futures
import contextlib
import hashlib
import hmac
import http.client
import inspect
import ipaddress
import json
import logging
import math
import os
import re
import shutil
import socket
import ssl
import sys
import tempfile
import threading
import time
import urllib.parse
import zlib
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

try:
    import zstandard as _zstd_probe  # type: ignore[import-not-found]
except ImportError:
    _zstd_probe = None

# Reuse canonical verl wire/logprob helpers when verl is installed; keep lightweight standalone fallbacks
# so this file also runs as a single self-contained script inside a pure vLLM container.
try:
    from verl.workers.rollout.vllm.remote_vllm_replica import decode_ndarray_payload, encode_ndarray_payload
except ImportError:
    _MAX_NDARRAY_PAYLOAD_BYTES = 256 << 20
    _ALLOWED_NDARRAY_DTYPES = frozenset(
        {
            "bool",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
            "float16",
            "float32",
            "float64",
        }
    )

    def encode_ndarray_payload(arr: np.ndarray) -> dict[str, Any]:
        contiguous = np.ascontiguousarray(arr)
        dtype_name = str(contiguous.dtype)
        if dtype_name not in _ALLOWED_NDARRAY_DTYPES or contiguous.nbytes > _MAX_NDARRAY_PAYLOAD_BYTES:
            raise ValueError(f"Unsupported or oversized ndarray payload ({dtype_name}, {contiguous.nbytes}B)")
        return {
            "__ndarray__": True,
            "dtype": dtype_name,
            "shape": [int(d) for d in contiguous.shape],
            "data_b64": base64.b64encode(contiguous.tobytes()).decode("ascii"),
        }

    def decode_ndarray_payload(obj: Any) -> Any:
        if not (isinstance(obj, dict) and obj.get("__ndarray__") is True):
            return obj
        dtype_name = str(obj.get("dtype", ""))
        raw_shape = obj.get("shape", ())
        if (
            dtype_name not in _ALLOWED_NDARRAY_DTYPES
            or not isinstance(raw_shape, list | tuple)
            or len(raw_shape) > 32
            or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in raw_shape)
        ):
            raise ValueError("Invalid ndarray payload header")
        shape = tuple(int(d) for d in raw_shape)
        dt = np.dtype(dtype_name)
        expected = math.prod(shape) * dt.itemsize
        data_b64 = obj.get("data_b64")
        if (
            expected > _MAX_NDARRAY_PAYLOAD_BYTES
            or not isinstance(data_b64, str)
            or len(data_b64) > ((expected + 2) // 3) * 4 + 16
        ):
            raise ValueError("Invalid or oversized ndarray data_b64")
        raw = base64.b64decode(data_b64, validate=True)
        if len(raw) != expected:
            raise ValueError(f"ndarray payload byte length {len(raw)} != expected {expected}")
        if dt == np.dtype(np.bool_):
            return (np.frombuffer(raw, dtype=np.uint8) != 0).reshape(shape).copy()
        return np.frombuffer(raw, dtype=dt).reshape(shape).copy()


try:
    from verl.workers.rollout.vllm.utils.logprob_utils import (
        extract_response_topk_logprobs_with_coverage as _extract_topk_logprobs,
    )
    from verl.workers.rollout.vllm.utils.logprob_utils import extract_sampled_logprobs as _extract_sampled_logprobs
except ImportError:

    def _extract_sampled_logprobs(logprobs: Any) -> list[float]:
        if hasattr(logprobs, "start_indices") and hasattr(logprobs, "logprobs"):
            return [float(logprobs.logprobs[start]) for start in logprobs.start_indices]
        return [
            float(getattr(next(iter(pos.values())), "logprob", next(iter(pos.values()))))
            for pos in logprobs
            if isinstance(pos, dict) and pos
        ]

    def _extract_topk_logprobs(
        logprobs: Any, k: int, vocab_size: int | None = None
    ) -> tuple[list[float], np.ndarray, np.ndarray, np.ndarray]:
        if k <= 0 or not hasattr(logprobs, "token_ids") or not hasattr(logprobs, "logprobs"):
            raise ValueError("Top-k logprob extraction requires k > 0 and vLLM FlatLogprobs support.")
        n_tok, width = len(logprobs), k + 1
        if n_tok == 0:
            return [], np.empty((0, k), np.int32), np.empty((0, k), np.float32), np.empty((0,), np.bool_)
        if len(logprobs.token_ids) != n_tok * width or len(logprobs.logprobs) != n_tok * width:
            raise ValueError(f"Expected {n_tok * width} FlatLogprobs entries, got {len(logprobs.token_ids)}")
        if hasattr(logprobs, "start_indices") and hasattr(logprobs, "end_indices"):
            if list(logprobs.start_indices) != list(range(0, n_tok * width, width)) or list(
                logprobs.end_indices
            ) != list(range(width, (n_tok + 1) * width, width)):
                raise ValueError(f"Expected contiguous FlatLogprobs rows of width {width}")
        ids = np.asarray(logprobs.token_ids, dtype=np.int32).reshape(n_tok, width)
        lps = np.asarray(logprobs.logprobs, dtype=np.float32).reshape(n_tok, width)
        head_ids, head_lps = ids[:, 1:].copy(), lps[:, 1:].copy()
        complete = np.zeros(n_tok, dtype=np.bool_)
        if all(hasattr(logprobs, attr) for attr in ("start_indices", "end_indices", "ranks")):
            ranks = np.asarray(logprobs.ranks).reshape(n_tok, width)
            if not np.all(ranks[:, 1:] == np.arange(1, k + 1)):
                raise ValueError("Sampler top-k entries must carry consecutive provider ranks 1..k")
            if vocab_size is not None and k == vocab_size:
                complete[:] = True
            complete |= np.isneginf(head_lps).any(-1)
        return lps[:, 0].tolist(), head_ids, head_lps, complete


__all__ = [
    "RemoteDeltaWorkerExtension",
    "RemoteRolloutBackendState",
    "create_remote_rollout_app",
    "decode_ndarray_payload",
    "encode_ndarray_payload",
    "main",
    "parse_args",
]

logger = logging.getLogger("verl.remote_rollout_service")

_GATE_BARRIER_TIMEOUT_S = 60.0
_UPLOAD_CHUNK_BYTES = 4 << 20
_MAX_UPLOAD_CHUNKS = 4096
_MAX_SINGLE_CHUNK_BYTES = 512 << 20
_MIN_SHM_FREE_BYTES = 4 << 30
_PEER_CONNECT_TIMEOUT_S = 5.0
_PEER_PULL_TIMEOUT_S = 180.0
_MAX_VERSION_NUMBER = 1_000_000_000
_MAX_VERSION_JUMP = 1024
_HEX_CHARS = frozenset("0123456789abcdef")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_UPLOAD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_FORBIDDEN_PEER_HOSTS = frozenset(
    {
        "metadata.google.internal",
        "metadata.google.internal.",
        "metadata",
        "metadata.",
        "instance-data",
        "instance-data.",
    }
)
_NAT64_WELL_KNOWN_NET = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL_NET = ipaddress.ip_network("64:ff9b:1::/48")
_AWS_IPV6_IMDS_NET = ipaddress.ip_network("fd00:ec2::/32")
_IPV4_CLOUD_METADATA_ADDR = ipaddress.IPv4Address("100.100.100.200")


def _is_forbidden_ipv4(v4: ipaddress.IPv4Address) -> bool:
    return bool(v4.is_link_local or v4.is_multicast or v4.is_unspecified or v4 == _IPV4_CLOUD_METADATA_ADDR)


def _is_forbidden_peer_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str.split("%", 1)[0])
    except ValueError:
        return True
    if isinstance(addr, ipaddress.IPv4Address):
        return _is_forbidden_ipv4(addr)
    if addr.ipv4_mapped is not None:
        return _is_forbidden_ipv4(addr.ipv4_mapped)
    if addr.sixtofour is not None:
        return _is_forbidden_ipv4(addr.sixtofour)
    if addr.teredo is not None:
        server_v4, client_v4 = addr.teredo
        return _is_forbidden_ipv4(server_v4) or _is_forbidden_ipv4(client_v4)
    if addr in _NAT64_WELL_KNOWN_NET or addr in _NAT64_LOCAL_NET:
        return _is_forbidden_ipv4(ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF))
    if addr != ipaddress.IPv6Address("::1") and (int(addr) >> 32) == 0:
        return _is_forbidden_ipv4(ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF))
    if addr in _AWS_IPV6_IMDS_NET:
        return True
    return bool(addr.is_link_local or addr.is_multicast or addr.is_unspecified)


def _validate_peer_source_and_resolve(source_url: str, version: int) -> tuple[str, str, int, str, list[str]]:
    raw = (source_url or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="source_url must not be empty.")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise HTTPException(status_code=400, detail=f"Invalid peer source_url scheme or host: {source_url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise HTTPException(status_code=400, detail="Credentials in peer source_url are disallowed.")
    if parsed.query or parsed.fragment:
        raise HTTPException(status_code=400, detail="Query parameters and fragments in peer source_url are disallowed.")
    hostname = parsed.hostname.strip()
    if hostname.lower() in _FORBIDDEN_PEER_HOSTS:
        raise HTTPException(status_code=400, detail=f"Disallowed metadata hostname in source_url: {hostname!r}")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid port in source_url: {exc}") from exc
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise HTTPException(status_code=502, detail=f"Failed to resolve peer host {hostname!r}: {exc}") from exc
    if not infos:
        raise HTTPException(status_code=502, detail=f"No address records returned for peer host {hostname!r}")

    resolved_ips: list[str] = []
    for _family, _socktype, _proto, _canon, sockaddr in infos:
        ip_str = str(sockaddr[0])
        if _is_forbidden_peer_ip(ip_str):
            raise HTTPException(
                status_code=400,
                detail=f"Disallowed link-local/multicast/unspecified peer address {ip_str!r} for {hostname!r}",
            )
        if ip_str not in resolved_ips:
            resolved_ips.append(ip_str)
    canonical_path = f"{parsed.path.rstrip('/')}/v1/verl/delta/patches/{int(version)}"
    host_header = f"[{hostname}]:{port}" if ":" in hostname else f"{hostname}:{port}"
    return parsed.scheme, hostname, port, canonical_path, [host_header, *resolved_ips]


def _cpu_uint8_sha256(flat_u8: torch.Tensor) -> str:
    return hashlib.sha256(flat_u8.numpy()).hexdigest()


def _tensor_sha256_local(t: torch.Tensor) -> str:
    return _cpu_uint8_sha256(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu())


def _patch_path(patch_dir: Path, version: int) -> Path:
    if version < 1 or version > _MAX_VERSION_NUMBER:
        raise ValueError(f"patch version must be in [1, {_MAX_VERSION_NUMBER}], got {version}")
    return patch_dir / f"patch-{version:012d}.safetensors"


def _box_numel(box: Any) -> int:
    return math.prod(int(b) - int(a) for a, b in box)


def _assemble_full_u8_view(parts: Any, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor | None:
    """Reassemble box-sliced views into a contiguous CPU ``uint8`` view if ``parts`` fully cover ``shape``."""
    total_elems = math.prod(shape)
    if not parts or total_elems == 0:
        return None
    if len(parts) == 1 and _box_numel(parts[0][0]) == total_elems:
        return parts[0][1].detach().contiguous().reshape(-1).view(torch.uint8).cpu()
    if sum(_box_numel(box) for box, _ in parts) != total_elems:
        return None
    full = torch.empty(shape, dtype=dtype)
    covered = torch.zeros(shape, dtype=torch.bool)
    for box, view in parts:
        slices = tuple(slice(a, b) for a, b in box)
        full[slices].copy_(view.detach().cpu().view(full[slices].shape))
        covered[slices] = True
    return full.reshape(-1).view(torch.uint8) if bool(covered.all()) else None


def _extract_prompt_logprobs(prompt_logprobs: Any) -> list[float]:
    if hasattr(prompt_logprobs, "start_indices") and hasattr(prompt_logprobs, "end_indices"):
        return [
            float(prompt_logprobs.logprobs[s])
            for s, e in zip(prompt_logprobs.start_indices, prompt_logprobs.end_indices, strict=False)
            if e > s
        ]
    out: list[float] = []
    for entry in prompt_logprobs:
        if isinstance(entry, dict) and entry:
            first_lp = next(iter(entry.values()))
            out.append(float(getattr(first_lp, "logprob", first_lp)))
    return out


def _aborted_response(global_steps: int | None, weight_version: int) -> dict[str, Any]:
    return {
        "token_ids": [],
        "log_probs": None,
        "stop_reason": "aborted",
        "num_preempted": 0,
        "extra_fields": {"global_steps": global_steps, "weight_version": weight_version},
    }


def _hash_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    sz = 0
    with open(path, "rb") as rf:
        while blk := rf.read(_UPLOAD_CHUNK_BYTES):
            h.update(blk)
            sz += len(blk)
    return h.hexdigest(), sz


class RemoteDeltaWorkerExtension:
    """Worker extension mixed into vLLM workers for non-blocking staging, resets, catalog, and GPU SHA-256 audits."""

    def _get_verl_stage_lock(self) -> threading.Lock:
        lock = getattr(self, "_verl_stage_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._verl_stage_lock = lock
        return lock

    def _get_verl_stage_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        ex = getattr(self, "_verl_stage_executor", None)
        if ex is None:
            ex = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="verl_sd_stage")
            self._verl_stage_executor = ex
        return ex

    def _get_verl_hash_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        ex = getattr(self, "_verl_hash_executor", None)
        if ex is None:
            ex = concurrent.futures.ThreadPoolExecutor(
                max_workers=max(1, min(os.cpu_count() or 1, 8)),
                thread_name_prefix="verl_sd_sha",
            )
            self._verl_hash_executor = ex
        return ex

    def _verl_verify_copy_digests_parallel(
        self, copy: Any, expected: Mapping[str, str], *, stage: str
    ) -> tuple[int, int]:
        """Parallel zero-copy SHA-256 verification matching ``_HostCopy.verify_digests`` without ``.tobytes()``."""
        pending: list[tuple[str, str, torch.Tensor]] = []
        skipped_sharded = 0
        frozen_names = getattr(copy, "frozen_names", ())
        for name, expected_sha in expected.items():
            if name not in copy.catalog or name in frozen_names:
                continue
            shape, dtype = copy.catalog[name]
            flat_u8 = _assemble_full_u8_view(copy._views(name), shape, dtype)
            if flat_u8 is None:
                skipped_sharded += 1
            else:
                pending.append((name, expected_sha, flat_u8))
        if not pending:
            return 0, skipped_sharded
        pool = self._get_verl_hash_executor()
        futs = [(name, exp_sha, pool.submit(_cpu_uint8_sha256, flat_u8)) for name, exp_sha, flat_u8 in pending]
        for name, exp_sha, fut in futs:
            actual_sha = fut.result()
            if actual_sha != exp_sha:
                raise ValueError(
                    f"Fail-closed {stage} SHA256 mismatch on {name!r}: got={actual_sha[:16]} expected={exp_sha[:16]}"
                )
        return len(futs), skipped_sharded

    def verl_start_stage_sparse_disk(self, version: int) -> dict[str, Any]:
        """Launch Stage-1 CPU patch staging on a worker background thread without touching accelerator globals."""
        wte = getattr(self, "weight_transfer_engine", None)
        if wte is None:
            raise RuntimeError("Weight transfer engine is not configured on worker.")
        prev_fut: concurrent.futures.Future[Any] | None = getattr(self, "_verl_stage_future", None)
        if prev_fut is not None and not prev_fut.done():
            raise RuntimeError("Another sparse_disk background stage operation is already running.")

        target = int(version)
        self._verl_last_stage_status = None
        stage_lock = self._get_verl_stage_lock()

        def _run_stage() -> int:
            import vllm.distributed.weight_transfer.sparse_disk_engine as sde
            from safetensors import SafetensorError

            with stage_lock:
                wte_dev = getattr(wte, "device", None)
                acc = getattr(torch, "accelerator", None)
                if (
                    wte_dev is not None
                    and wte_dev.type not in ("cpu", "meta")
                    and acc is not None
                    and acc.is_available()
                ):
                    acc.set_device_index(wte_dev)
                init_info = getattr(wte, "_init_info", None)
                if init_info is None:
                    raise RuntimeError("Sparse disk weight transfer engine is not initialized.")
                copy = getattr(wte, "_copy", None)
                if copy is None:
                    raise RuntimeError("Sparse disk host copy is not built yet; run initial delta_init first.")
                newest = max(int(getattr(wte, "_loaded", 0)), int(copy.version))
                if target < newest:
                    raise RuntimeError(
                        f"Worker already at version {newest}, newer than requested stage target {target}"
                    )

                map_device = torch.device("cpu")
                zstd_errs = getattr(sde, "_ZSTD_ERRORS", ())
                want_verify = bool(getattr(init_info, "verify_sha256", False))
                while copy.version < target:
                    path = sde.patch_file(init_info.patch_dir, copy.version + 1)
                    try:
                        with sde._open_patch_file(path) as pf:
                            mode, writes, target_sha256 = copy.map(pf, verify_sha256=False, map_device=map_device)
                            if want_verify:
                                metadata = pf.metadata() or {}
                                entries = json.loads(metadata["patches"])
                                base_sha256 = json.loads(metadata["base_sha256"]) if "base_sha256" in metadata else {}
                                active = [e["name"] for e in entries if e.get("dense") or e.get("count", 0) > 0]
                                missing_b = [n for n in active if n not in base_sha256]
                                missing_t = [n for n in active if n not in target_sha256]
                                if missing_b or missing_t:
                                    raise ValueError(
                                        "verify_sha256=True requires base_sha256 and target_sha256 "
                                        f"for patched tensors (missing base={missing_b[:5]}, target={missing_t[:5]})"
                                    )
                                if base_sha256:
                                    self._verl_verify_copy_digests_parallel(copy, base_sha256, stage="base")
                    except (ValueError, SafetensorError, zlib.error, *zstd_errs) as exc:
                        raise ValueError(f"{path}: {exc}") from exc
                    try:
                        for dtype, positions, values in writes:
                            buf_view = copy.buffers[dtype].view(values.dtype)
                            if isinstance(positions, slice):
                                dst_np, src_np = buf_view[positions].numpy(), values.contiguous().numpy()
                                if mode == "xor":
                                    np.bitwise_xor(dst_np, src_np, out=dst_np)
                                else:
                                    dst_np[:] = src_np
                            elif mode == "xor":
                                buf_view[positions] ^= values
                            else:
                                buf_view[positions] = values
                        if want_verify and target_sha256:
                            self._verl_verify_copy_digests_parallel(copy, target_sha256, stage="target")
                    except BaseException:
                        wte.shutdown()
                        raise
                    del writes
                    copy.version += 1
                return target

        self._verl_stage_future = self._get_verl_stage_executor().submit(_run_stage)
        return {"started": True, "version": target}

    def verl_poll_stage_sparse_disk(self) -> dict[str, Any]:
        """Idempotent non-blocking poll checking whether background CPU staging has completed."""
        fut: concurrent.futures.Future[Any] | None = getattr(self, "_verl_stage_future", None)
        if fut is None:
            cached: dict[str, Any] | None = getattr(self, "_verl_last_stage_status", None)
            return dict(cached) if cached is not None else {"done": True, "version": None, "error": None}
        if not fut.done():
            return {"done": False, "version": None, "error": None}
        self._verl_stage_future = None
        err = fut.exception()
        rank = int(getattr(self, "rank", 0))
        status = (
            {"done": True, "version": None, "error": f"rank={rank} {type(err).__name__}: {err}"}
            if err is not None
            else {"done": True, "version": fut.result(), "error": None}
        )
        self._verl_last_stage_status = status
        return dict(status)

    def verl_reset_sparse_disk(self) -> dict[str, Any]:
        """Reset ``SparseDiskWeightTransferEngine`` state for clean catch-up or recovery."""
        fut: concurrent.futures.Future[Any] | None = getattr(self, "_verl_stage_future", None)
        if fut is not None:
            try:
                fut.result(timeout=60.0)
            except concurrent.futures.TimeoutError as te:
                raise RuntimeError(
                    "Timed out waiting 60s for in-flight sparse_disk staging thread before reset"
                ) from te
            except Exception:
                pass
            self._verl_stage_future = None
        self._verl_last_stage_status = None
        with self._get_verl_stage_lock():
            wte = getattr(self, "weight_transfer_engine", None)
            if wte is not None:
                wte.shutdown()
                if hasattr(wte, "_init_info"):
                    wte._init_info = None
                if hasattr(wte, "_loaded"):
                    wte._loaded = 0
        return {"reset": True, "rank": int(getattr(self, "rank", 0))}

    def verl_catalog_info(self, include_digests: bool = False) -> dict[str, Any]:
        """Return checkpoint catalog dtypes and optional cold-start base SHA-256 digests on TP=0, DP=0."""
        rank = int(getattr(self, "rank", 0))
        par_cfg = getattr(getattr(self, "vllm_config", None), "parallel_config", None)
        dp_rank = int(getattr(par_cfg, "data_parallel_index", 0) or 0)
        if rank != 0 or dp_rank != 0:
            return {"rank": rank, "dp_rank": dp_rank, "dtypes": {}, "base_sha256": {}}
        with self._get_verl_stage_lock():
            wte = getattr(self, "weight_transfer_engine", None)
            copy = getattr(wte, "_copy", None) if wte is not None else None
            if copy is None:
                return {"rank": rank, "dp_rank": dp_rank, "dtypes": {}, "base_sha256": {}}

            dtypes = {name: str(dt).removeprefix("torch.") for name, (_shape, dt) in copy.catalog.items()}
            base_sha256: dict[str, str] = {}
            if include_digests:
                sharded_missing: set[str] = set()
                pending_cat: list[tuple[str, torch.Tensor]] = []
                frozen_names = getattr(copy, "frozen_names", ())
                for name, (shape, dtype) in copy.catalog.items():
                    if name in frozen_names or math.prod(shape) == 0:
                        continue
                    flat_u8 = _assemble_full_u8_view(copy._views(name), shape, dtype)
                    if flat_u8 is None:
                        sharded_missing.add(name)
                    else:
                        pending_cat.append((name, flat_u8))
                if pending_cat:
                    pool = self._get_verl_hash_executor()
                    for n, fut in [(n, pool.submit(_cpu_uint8_sha256, u8)) for n, u8 in pending_cat]:
                        base_sha256[n] = fut.result()
                if sharded_missing and wte is not None:
                    from vllm.model_executor.model_loader import get_model_loader

                    loader = get_model_loader(wte.vllm_config.load_config)
                    for name, t in loader.get_all_weights(wte.model_config, wte.model):
                        if name in sharded_missing and t.numel() > 0:
                            base_sha256[name] = _tensor_sha256_local(t)
            return {"rank": rank, "dp_rank": dp_rank, "dtypes": dtypes, "base_sha256": base_sha256}

    def verl_parameter_sha256(self, names: list[str] | None = None) -> dict[str, Any]:
        """Return live GPU parameter digests/pointers and checkpoint-coordinate live GPU slice digests."""
        with self._get_verl_stage_lock():
            model = self.model_runner.model
            wanted = set(names) if names is not None else None
            digests: dict[str, str] = {}
            ptrs: dict[str, int] = {}
            shapes: dict[str, list[int]] = {}
            for name, param in model.named_parameters():
                if wanted is not None and name not in wanted:
                    continue
                digests[name] = _tensor_sha256_local(param)
                ptrs[name] = int(param.data_ptr())
                shapes[name] = [int(d) for d in param.shape]

            checkpoint_digests: dict[str, str] = {}
            wte = getattr(self, "weight_transfer_engine", None)
            copy = getattr(wte, "_copy", None) if wte is not None else None
            has_reload_plan = bool(copy is not None and hasattr(copy, "plan"))
            if has_reload_plan:
                from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

                frozen_names = getattr(copy, "frozen_names", ())
                for name, (shape, dtype) in copy.catalog.items():
                    if name in frozen_names or (wanted is not None and name not in wanted) or math.prod(shape) == 0:
                        continue
                    entry = copy.plan.entries.get(name)
                    if entry is not None and getattr(entry, "writes", None):
                        if any(
                            isinstance(
                                getattr(model.get_submodule(w.module) if w.module else model, "quant_method", None),
                                QuantizeMethodBase,
                            )
                            for w in entry.writes
                        ):
                            continue
                    dest = copy.plan.get_dest(name)
                    if not dest or any(dst_view.dtype != dtype for _box, dst_view in dest):
                        continue
                    flat_u8 = _assemble_full_u8_view(dest, shape, dtype)
                    if flat_u8 is not None:
                        checkpoint_digests[name] = _cpu_uint8_sha256(flat_u8)

            return {
                "rank": int(getattr(self, "rank", 0)),
                "has_reload_plan": has_reload_plan,
                "num_parameters": len(digests),
                "digests": digests,
                "checkpoint_digests": checkpoint_digests,
                "ptrs": ptrs,
                "shapes": shapes,
            }


class GenerateRequestModel(BaseModel):
    request_id: str
    prompt_ids: list[int]
    sampling_params: dict[str, Any] = Field(default_factory=dict)
    priority: int = 0
    session_id: str | None = None


class AbortRequestModel(BaseModel):
    reset_prefix_cache: bool = True
    reject_request: bool = False
    abort_only: bool = False


class AbortSingleRequestModel(BaseModel):
    request_id: str


class SetGlobalStepsModel(BaseModel):
    global_steps: int | None


class WakeUpModel(BaseModel):
    tags: list[str] | None = None


class SleepModel(BaseModel):
    level: int = 1


class DeltaInitModel(BaseModel):
    base_version: int = Field(default=0, ge=0, le=_MAX_VERSION_NUMBER)
    verify_sha256: bool = True
    frozen_prefixes: list[str] = Field(default_factory=list)
    run_id: str | None = None
    include_catalog_digests: bool = False
    keep_paused: bool = False


class DeltaStageModel(BaseModel):
    version: int = Field(ge=1, le=_MAX_VERSION_NUMBER)


class DeltaCommitModel(BaseModel):
    version: int = Field(ge=1, le=_MAX_VERSION_NUMBER)
    global_steps: int | None = None
    clear_kv_cache: bool = True


class DeltaPullPatchModel(BaseModel):
    version: int = Field(ge=1, le=_MAX_VERSION_NUMBER)
    source_url: str
    expected_sha256: str


class DeltaCommitChunksModel(BaseModel):
    upload_id: str
    num_chunks: int = Field(ge=1, le=_MAX_UPLOAD_CHUNKS)
    total_bytes: int = Field(ge=1)
    expected_sha256: str


class ParameterShaRequestModel(BaseModel):
    names: list[str] | None = None


def _select_sdz1_cache_dir(patch_dir: Path, replica_rank: int) -> tuple[Path, bool]:
    """Prefer RAM-backed ``/dev/shm`` for ``SDZ1`` decompression when >= 4 GiB is free."""
    if env_existing := os.environ.get("VLLM_SPARSE_DISK_CACHE_DIR"):
        p = Path(env_existing)
        p.mkdir(parents=True, exist_ok=True)
        return p, False
    shm_root = Path("/dev/shm")
    if os.name == "posix" and shm_root.is_dir() and os.access(shm_root, os.W_OK | os.X_OK):
        with contextlib.suppress(OSError):
            if shutil.disk_usage(shm_root).free >= _MIN_SHM_FREE_BYTES:
                return Path(tempfile.mkdtemp(prefix=f"verl_sdz1_cache_r{int(replica_rank)}_", dir=str(shm_root))), True
    disk_dir = patch_dir / "sdz1_cache"
    disk_dir.mkdir(parents=True, exist_ok=True)
    return disk_dir, False


def _purge_patch_files(
    patch_dir: Path,
    *,
    max_version: int | None = None,
    purge_sdz1_cache: bool = False,
    purge_tmp_uploads: bool = False,
) -> None:
    if not patch_dir.exists():
        return
    for p in patch_dir.glob("patch-*.safetensors"):
        if max_version is not None:
            suffix = p.stem.removeprefix("patch-")
            if not (suffix.isdigit() and int(suffix) <= max_version):
                continue
        with contextlib.suppress(OSError):
            p.unlink()
    if max_version is not None:
        for part_p in patch_dir.glob(".chunk_*.part"):
            pieces = part_p.name.split("_", 3)
            if len(pieces) >= 2 and pieces[1].isdigit() and int(pieces[1]) <= max_version:
                with contextlib.suppress(OSError):
                    part_p.unlink()
    if purge_tmp_uploads:
        for pattern in (".*.tmp", ".chunk_*.part"):
            for tmp_p in patch_dir.glob(pattern):
                with contextlib.suppress(OSError):
                    tmp_p.unlink()
    if purge_sdz1_cache:
        dir_hash = hashlib.sha256(str(patch_dir.resolve()).encode()).hexdigest()[:16]
        uid = os.getuid() if hasattr(os, "getuid") else 0
        roots: list[Path] = [patch_dir / "sdz1_cache", Path(tempfile.gettempdir()) / f"vllm_sparse_disk_{uid}"]
        if env_cache := os.environ.get("VLLM_SPARSE_DISK_CACHE_DIR"):
            roots += [Path(env_cache), Path(env_cache) / f"vllm_sparse_disk_{uid}"]
        seen: set[Path] = set()
        for root in roots:
            if root in seen or not root.exists():
                continue
            seen.add(root)
            for target_dir in [root, *(d for d in root.glob("vllm_sparse_disk_*") if d.is_dir())]:
                for sub in target_dir.glob(f"{dir_hash}_*"):
                    if sub.is_file() and sub.suffix in (".safetensors", ".tmp"):
                        with contextlib.suppress(OSError):
                            sub.unlink()


class RemoteRolloutBackendState:
    """Backend controller wrapping a live vLLM ``AsyncLLM`` (or an injected test double)."""

    def __init__(
        self,
        *,
        engine: Any,
        patch_dir: str | Path,
        model_path: str,
        max_model_len: int,
        dtype: str = "bfloat16",
        response_length: int = 512,
        prompt_length: int = 512,
        world_size: int = 1,
        tensor_parallel_size: int | None = None,
        data_parallel_size: int = 1,
        full_determinism: bool = False,
        seed: int = 42,
        replica_rank: int = 0,
        free_cache_engine: bool = False,
        sparse_disk_version: int = 2,
        supported_compressions: list[str] | None = None,
        owns_patch_dir: bool = False,
        owned_sdz1_cache_dir: str | Path | None = None,
        max_upload_bytes: int = 64 << 30,
        peer_api_key: str | None = None,
    ) -> None:
        self.engine = engine
        self.patch_dir = Path(patch_dir)
        self.patch_dir.mkdir(parents=True, exist_ok=True)
        self.owns_patch_dir = bool(owns_patch_dir)
        self.owned_sdz1_cache_dir = Path(owned_sdz1_cache_dir) if owned_sdz1_cache_dir is not None else None
        self.max_upload_bytes = int(max_upload_bytes)
        self.peer_api_key = peer_api_key.strip() if peer_api_key and peer_api_key.strip() else None
        self.model_path = model_path
        self.max_model_len = int(max_model_len)
        self.dtype = str(dtype)
        self.response_length = int(response_length)
        self.prompt_length = int(prompt_length)
        self.world_size = int(world_size)
        self.data_parallel_size = max(int(data_parallel_size), 1)
        self.tensor_parallel_size = (
            int(tensor_parallel_size)
            if tensor_parallel_size is not None
            else max(self.world_size // self.data_parallel_size, 1)
        )
        self.full_determinism = bool(full_determinism)
        self.seed = int(seed)
        self.replica_rank = int(replica_rank)
        self.free_cache_engine = bool(free_cache_engine)
        self.sparse_disk_version = int(sparse_disk_version)
        if supported_compressions is not None:
            self.supported_compressions = list(supported_compressions)
        elif self.sparse_disk_version >= 2:
            self.supported_compressions = ["zstd", "zlib", "none"] if _zstd_probe is not None else ["zlib", "none"]
        else:
            self.supported_compressions = ["none"]

        self.global_steps: int | None = None
        self.run_id: str | None = None
        self.base_version: int = 0
        self.weight_version: int = 0
        self.host_copy_version: int | None = None
        self.host_copy_seeded: bool = True
        self.pending_baseline_commit: bool = False
        self.delta_initialized: bool = False
        self.weights_dirty: bool = False
        self.verify_sha256: bool = True
        self.frozen_prefixes: tuple[str, ...] = ()

        self._submission_paused: bool = False
        self._rejecting: bool = False
        self._admitting: int = 0
        self._inflight: int = 0
        self._kv_cache_released: bool = False
        self._reset_epoch: int = 0
        self._patch_digests: dict[int, str] = {}
        self._resume_event = asyncio.Event()
        self._resume_event.set()
        self._delta_lock = asyncio.Lock()

    def close(self) -> None:
        """Clean up owned patch and RAM-disk decompression cache directories."""
        if self.owns_patch_dir and self.patch_dir.exists():
            shutil.rmtree(self.patch_dir, ignore_errors=True)
        else:
            _purge_patch_files(self.patch_dir, purge_sdz1_cache=True, purge_tmp_uploads=True)
        if self.owned_sdz1_cache_dir is not None and self.owned_sdz1_cache_dir.exists():
            shutil.rmtree(self.owned_sdz1_cache_dir, ignore_errors=True)

    def available_patches(self) -> list[int]:
        """Return sorted patch version numbers currently staged on disk."""
        out = [
            int(s) for p in self.patch_dir.glob("patch-*.safetensors") if (s := p.stem.removeprefix("patch-")).isdigit()
        ]
        return sorted(out)

    def health_dict(self) -> dict[str, Any]:
        """Build JSON health snapshot reported by ``GET /v1/verl/health``."""
        return {
            "status": "dirty" if self.weights_dirty else "ok",
            "model_path": self.model_path,
            "dtype": self.dtype,
            "max_model_len": self.max_model_len,
            "world_size": self.world_size,
            "tensor_parallel_size": self.tensor_parallel_size,
            "data_parallel_size": self.data_parallel_size,
            "free_cache_engine": self.free_cache_engine,
            "sparse_disk_version": self.sparse_disk_version,
            "supported_compressions": self.supported_compressions,
            "run_id": self.run_id,
            "global_steps": self.global_steps,
            "weight_version": self.weight_version,
            "host_copy_version": self.host_copy_version,
            "host_copy_seeded": self.host_copy_seeded,
            "base_version": self.base_version,
            "delta_initialized": self.delta_initialized,
            "weights_dirty": self.weights_dirty,
            "submission_paused": self._submission_paused,
            "kv_cache_released": self._kv_cache_released,
            "inflight_requests": self._inflight,
            "available_patches": self.available_patches(),
        }

    def _dp_rank_for_session(self, session_id: str | None) -> int | None:
        if session_id is None or self.data_parallel_size <= 1:
            return None
        return zlib.crc32(str(session_id).encode()) % self.data_parallel_size

    def _sync_resume_event(self) -> None:
        if (not self._submission_paused) or self._rejecting or self.weights_dirty:
            self._resume_event.set()
        else:
            self._resume_event.clear()

    def _set_weights_dirty(self, dirty: bool) -> None:
        self.weights_dirty = bool(dirty)
        self._sync_resume_event()

    async def _park_until_admitted(self) -> tuple[dict[str, Any] | None, int | None, int]:
        while True:
            if self.weights_dirty:
                raise HTTPException(
                    status_code=503,
                    detail="Rollout weights are dirty after a failed weight update; refusing generation.",
                )
            if not self._submission_paused:
                self._admitting += 1
                return None, self.global_steps, self.weight_version
            if self._rejecting:
                return _aborted_response(self.global_steps, self.weight_version), self.global_steps, self.weight_version
            self._sync_resume_event()
            await self._resume_event.wait()

    async def generate(self, req: GenerateRequestModel, raw_request: Request | None = None) -> dict[str, Any]:
        """Serve one rollout generation request respecting the Stage-2 submission gate."""
        if self.weights_dirty:
            raise HTTPException(
                status_code=503,
                detail="Rollout weights are dirty after a failed weight update; refusing generation.",
            )
        if not req.prompt_ids:
            raise HTTPException(status_code=400, detail="prompt_ids must be non-empty.")
        try:
            prompt_ids = [int(t) for t in req.prompt_ids]
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid prompt_ids: {exc}") from exc
        max_possible_tokens = self.max_model_len - len(prompt_ids)
        if max_possible_tokens < 1:
            raise HTTPException(
                status_code=400,
                detail=f"Prompt length ({len(prompt_ids)}) leaves no room within max_model_len ({self.max_model_len}).",
            )

        sp = dict(req.sampling_params)
        try:
            if "max_tokens" in sp:
                max_tokens = int(sp.pop("max_tokens"))
            elif "max_new_tokens" in sp:
                max_tokens = int(sp.pop("max_new_tokens"))
            else:
                max_tokens = min(self.response_length, self.prompt_length + self.response_length - len(prompt_ids))
            topk_log_probs = int(sp.pop("topk_log_probs", 0) or 0)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid numeric sampling parameter: {exc}") from exc
        max_tokens = max(1, min(max_tokens, max_possible_tokens))
        if topk_log_probs < 0:
            raise HTTPException(status_code=400, detail=f"topk_log_probs must be >= 0, got {topk_log_probs}")
        want_logprobs = bool(sp.pop("logprobs", False)) or topk_log_probs > 0
        sp["logprobs"] = (topk_log_probs if topk_log_probs > 0 else 0) if want_logprobs else None
        if sp["logprobs"] is not None:
            sp["flat_logprobs"] = True
        sp.setdefault("repetition_penalty", 1.0)
        sp.setdefault("ignore_eos", False)
        if self.full_determinism:
            sp.setdefault("seed", self.replica_rank + self.seed)
        if not sp.get("stop") and not sp.get("bad_words"):
            sp.setdefault("detokenize", False)

        if hasattr(self.engine, "generate_tokens_for_test"):
            rejected, adm_steps, adm_ver = await self._park_until_admitted()
            if rejected is not None:
                return rejected
            self._admitting -= 1
            self._inflight += 1
            try:
                return await self.engine.generate_tokens_for_test(
                    request_id=req.request_id,
                    prompt_ids=prompt_ids,
                    max_tokens=max_tokens,
                    sampling_params=sp,
                    global_steps=adm_steps,
                    weight_version=adm_ver,
                )
            finally:
                self._inflight -= 1

        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        from vllm.outputs import STREAM_FINISHED
        from vllm.sampling_params import RequestOutputKind
        from vllm.v1.engine.exceptions import EngineDeadError

        if (sp.get("n") or 1) == 1:
            sp.setdefault("output_kind", RequestOutputKind.FINAL_ONLY)
        try:
            vllm_sp = SamplingParams(max_tokens=max_tokens, **sp)
        except TypeError as exc:
            if topk_log_probs > 0:
                raise HTTPException(
                    status_code=400,
                    detail="topk_log_probs > 0 requires a vLLM version supporting SamplingParams(flat_logprobs=True).",
                ) from exc
            sp.pop("flat_logprobs", None)
            try:
                vllm_sp = SamplingParams(max_tokens=max_tokens, **sp)
            except (TypeError, ValueError) as inner_exc:
                raise HTTPException(status_code=400, detail=f"Invalid sampling_params: {inner_exc}") from inner_exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid sampling_params: {exc}") from exc

        if topk_log_probs > 0:
            if getattr(vllm_sp, "temperature", 1.0) <= 0:
                raise HTTPException(status_code=400, detail="topk_log_probs > 0 requires temperature > 0.")
            if getattr(vllm_sp, "logprob_token_ids", None) is not None:
                raise HTTPException(
                    status_code=400, detail="topk_log_probs > 0 cannot be combined with logprob_token_ids."
                )

        try:
            prompt: Any = TokensPrompt(prompt_token_ids=prompt_ids)
        except TypeError:
            prompt = {"prompt_token_ids": prompt_ids}

        rejected, adm_steps, adm_ver = await self._park_until_admitted()
        if rejected is not None:
            return rejected

        queue: Any = None
        admitted = False
        disconnect_task: asyncio.Task[None] | None = None
        gen_task: asyncio.Task[Any] | None = None

        async def _run_engine_request() -> Any:
            nonlocal queue, admitted
            queue = await self.engine.add_request(
                req.request_id,
                prompt,
                vllm_sp,
                lora_request=None,
                priority=req.priority,
                data_parallel_rank=self._dp_rank_for_session(req.session_id),
            )
            admitted = True
            self._admitting -= 1
            res, finished = None, False
            while not finished:
                output = queue.get_nowait() or await queue.get()
                finished = output.finished
                if output is not STREAM_FINISHED:
                    res = output
            return res

        self._inflight += 1
        try:
            gen_task = asyncio.create_task(_run_engine_request())
            if raw_request is not None:

                async def _watch_disconnect() -> None:
                    while not gen_task.done():
                        if await raw_request.is_disconnected():
                            gen_task.cancel()
                            return
                        await asyncio.sleep(0.2)

                disconnect_task = asyncio.create_task(_watch_disconnect())
            final_res = await gen_task
        except BaseException as e:
            if type(e).__name__ in ("RetryableRequestError", "GracefulHTTPError") or (
                self._submission_paused and "paused" in str(e).lower()
            ):
                return _aborted_response(adm_steps, adm_ver)
            if not isinstance(e, EngineDeadError) and queue is not None:
                with contextlib.suppress(BaseException):
                    await asyncio.shield(self.engine.abort(queue.request_id, internal=True))
            raise
        finally:
            if disconnect_task is not None:
                disconnect_task.cancel()
                with contextlib.suppress(BaseException):
                    await disconnect_task
            self._inflight -= 1
            if not admitted:
                self._admitting -= 1
            if queue is not None:
                queue.close()

        assert final_res is not None
        if not final_res.outputs:
            return _aborted_response(adm_steps, adm_ver)

        extra_fields: dict[str, Any] = {
            "global_steps": adm_steps,
            "weight_version": adm_ver,
            "num_cached_tokens": getattr(final_res, "num_cached_tokens", None),
        }
        if getattr(vllm_sp, "prompt_logprobs", None) is not None and getattr(final_res, "prompt_logprobs", None):
            extra_fields["prompt_logprobs"] = _extract_prompt_logprobs(final_res.prompt_logprobs)

        out0 = final_res.outputs[0]
        token_ids = [int(t) for t in out0.token_ids]
        log_probs: list[float] | None = None
        if vllm_sp.logprobs:
            k = int(vllm_sp.logprobs)
            if out0.logprobs is not None and token_ids:
                log_probs, topk_ids, topk_lps, support_complete = _extract_topk_logprobs(
                    out0.logprobs, k, vocab_size=self.engine.model_config.get_vocab_size()
                )
            else:
                log_probs = []
                topk_ids = np.empty((0, k), dtype=np.int32)
                topk_lps = np.empty((0, k), dtype=np.float32)
                support_complete = np.empty((0,), dtype=np.bool_)
            extra_fields["response_topk_ids"] = encode_ndarray_payload(topk_ids)
            extra_fields["response_topk_log_probs"] = encode_ndarray_payload(topk_lps)
            extra_fields["response_support_complete"] = encode_ndarray_payload(support_complete)
        elif vllm_sp.logprobs is not None:
            log_probs = _extract_sampled_logprobs(out0.logprobs) if (out0.logprobs is not None and token_ids) else []

        finish_reason = out0.finish_reason
        stop_reason = {"abort": "aborted", "stop": "completed"}.get(finish_reason, finish_reason)
        return {
            "token_ids": token_ids,
            "log_probs": log_probs,
            "stop_reason": stop_reason,
            "num_preempted": getattr(out0, "num_preempted", None),
            "extra_fields": extra_fields,
        }

    async def abort_request(self, request_id: str) -> dict[str, Any]:
        if hasattr(self.engine, "abort"):
            try:
                await self.engine.abort(request_id)
            except KeyError:
                pass
        return {"status": "aborted", "request_id": request_id}

    async def abort_all_requests(
        self,
        *,
        reset_prefix_cache: bool = True,
        reject_request: bool = False,
        abort_only: bool = False,
    ) -> dict[str, Any]:
        if hasattr(self.engine, "abort_all_for_test"):
            if not abort_only:
                self._submission_paused = True
                self._rejecting = reject_request
                self._sync_resume_event()
            return await self.engine.abort_all_for_test(abort_only=abort_only)

        if abort_only:
            processor = self.engine.output_processor
            request_ids = list(processor.request_states)
            parent_ids = [pid for pid in processor.parent_requests if pid not in processor.request_states]
            await self.engine.abort([*request_ids, *parent_ids], internal=True)
            return {"aborted_count": len(request_ids), "request_ids": request_ids}

        self._submission_paused = True
        self._rejecting = reject_request
        self._sync_resume_event()
        deadline = time.monotonic() + _GATE_BARRIER_TIMEOUT_S
        while self._admitting > 0:
            if time.monotonic() > deadline:
                raise RuntimeError(f"Submission gate barrier timed out with {self._admitting} admission(s) in flight")
            await asyncio.sleep(0.01)

        processor = getattr(self.engine, "output_processor", None)
        request_ids = list(processor.request_states.keys()) if processor is not None else []
        if "mode" in inspect.signature(self.engine.pause_generation).parameters:
            await self.engine.pause_generation(mode="abort", clear_cache=reset_prefix_cache)
        else:
            await self.engine.pause_generation(wait_for_inflight_requests=False, clear_cache=reset_prefix_cache)
        return {"aborted_count": len(request_ids), "request_ids": request_ids}

    async def resume_generation(self) -> dict[str, Any]:
        if self.weights_dirty:
            raise HTTPException(
                status_code=409,
                detail="Cannot resume generation while weights_dirty=True after a failed weight update.",
            )
        if self.pending_baseline_commit:
            raise HTTPException(
                status_code=409,
                detail="Cannot resume generation while a baseline replace resync is pending delta_commit.",
            )
        if self._kv_cache_released:
            await self.resume_kv_cache()
        if hasattr(self.engine, "resume_generation"):
            await self.engine.resume_generation()
        self._rejecting = False
        self._submission_paused = False
        self._sync_resume_event()
        return {"status": "resumed", "global_steps": self.global_steps, "weight_version": self.weight_version}

    async def clear_kv_cache(self) -> dict[str, Any]:
        if hasattr(self.engine, "reset_prefix_cache"):
            if "reset_connector" in inspect.signature(self.engine.reset_prefix_cache).parameters:
                await self.engine.reset_prefix_cache(reset_connector=True)
            else:
                await self.engine.reset_prefix_cache()
        for method_name in ("reset_mm_cache", "reset_encoder_cache"):
            if hasattr(self.engine, method_name):
                await getattr(self.engine, method_name)()
        return {"status": "cleared"}

    async def release_kv_cache(self) -> dict[str, Any]:
        if not self.free_cache_engine:
            return {"status": "skipped"}
        if hasattr(self.engine, "wait_for_requests_to_drain"):
            await self.engine.wait_for_requests_to_drain()
        self._kv_cache_released = True
        if hasattr(self.engine, "sleep"):
            await self.engine.sleep(level=1)
        if hasattr(self.engine, "wake_up"):
            await self.engine.wake_up(tags=["weights"])
        return {"status": "released"}

    async def resume_kv_cache(self) -> dict[str, Any]:
        if not self.free_cache_engine:
            self._kv_cache_released = False
            return {"status": "skipped"}
        if hasattr(self.engine, "wake_up"):
            await self.engine.wake_up(tags=["kv_cache"])
        self._kv_cache_released = False
        await self.clear_kv_cache()
        return {"status": "resumed_kv_cache"}

    async def sleep(self, level: int = 1) -> dict[str, Any]:
        if not self.free_cache_engine:
            return {"status": "skipped"}
        if hasattr(self.engine, "wait_for_requests_to_drain"):
            await self.engine.wait_for_requests_to_drain()
        self._kv_cache_released = True
        if hasattr(self.engine, "sleep"):
            await self.engine.sleep(level=level)
        return {"status": "slept", "level": level}

    async def wake_up(self, tags: list[str] | None = None) -> dict[str, Any]:
        if not self.free_cache_engine:
            self._kv_cache_released = False
            return {"status": "skipped"}
        effective_tags = tags or ["kv_cache", "weights"]
        if hasattr(self.engine, "wake_up"):
            await self.engine.wake_up(tags=effective_tags)
        if "kv_cache" in effective_tags:
            self._kv_cache_released = False
            await self.clear_kv_cache()
        return {"status": "awake"}

    async def _collective_rpc_all(self, method: str, kwargs: dict[str, Any] | None = None) -> list[Any]:
        kw = kwargs or {}
        engine_core = getattr(self.engine, "engine_core", None)
        core_engines = getattr(engine_core, "core_engines", None)
        if core_engines and len(core_engines) > 1 and hasattr(engine_core, "call_utility_all_async"):
            per_engine = await engine_core.call_utility_all_async("collective_rpc", method, None, (), kw)
            return [item for engine_results in per_engine for item in engine_results]
        return list(await self.engine.collective_rpc(method=method, kwargs=kw))

    async def _engine_init_wt(self, init_info: dict[str, Any]) -> None:
        if hasattr(self.engine, "delta_init_for_test"):
            await self.engine.delta_init_for_test(init_info)
            return
        from vllm.distributed.weight_transfer.base import WeightTransferInitRequest

        await self.engine.init_weight_transfer_engine(WeightTransferInitRequest(init_info=init_info))

    async def _engine_reset_wt(self) -> None:
        if hasattr(self.engine, "delta_reset_for_test"):
            await self.engine.delta_reset_for_test()
        elif hasattr(self.engine, "delta_shutdown_for_test"):
            await self.engine.delta_shutdown_for_test()
        elif hasattr(self.engine, "collective_rpc"):
            await self._collective_rpc_all("verl_reset_sparse_disk")
        elif hasattr(self.engine, "shutdown_weight_transfer_engine"):
            await self.engine.shutdown_weight_transfer_engine()

    async def _engine_stage_wt(self, version: int) -> None:
        if hasattr(self.engine, "delta_stage_for_test"):
            await self.engine.delta_stage_for_test(version)
            return
        if hasattr(self.engine, "delta_update_for_test"):
            await self.engine.delta_update_for_test({"version": version, "stage_only": True})
            return
        await self._collective_rpc_all("verl_start_stage_sparse_disk", {"version": int(version)})

        async def _drain_all_workers() -> list[str]:
            seen_errors: list[str] = []
            while True:
                statuses = await self._collective_rpc_all("verl_poll_stage_sparse_disk")
                for s in statuses:
                    if (err_msg := s.get("error")) and str(err_msg) not in seen_errors:
                        seen_errors.append(str(err_msg))
                if all(bool(s.get("done")) for s in statuses):
                    return seen_errors
                await asyncio.sleep(0.03)

        drain_task = asyncio.create_task(_drain_all_workers())
        try:
            errors = await asyncio.shield(drain_task)
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await asyncio.shield(drain_task)
            raise
        if errors:
            raise RuntimeError(f"Worker sparse_disk CPU staging failed: {'; '.join(errors)}")

    async def _engine_catalog_info(self, include_digests: bool = False) -> dict[str, Any]:
        if hasattr(self.engine, "catalog_info_for_test"):
            return await self.engine.catalog_info_for_test(include_digests=include_digests)
        if not hasattr(self.engine, "collective_rpc"):
            return {"dtypes": {}, "base_sha256": {}}
        for rep in await self._collective_rpc_all("verl_catalog_info", {"include_digests": bool(include_digests)}):
            if int(rep.get("rank", -1)) == 0 and int(rep.get("dp_rank", 0)) == 0 and rep.get("dtypes"):
                return {"dtypes": rep.get("dtypes", {}), "base_sha256": rep.get("base_sha256", {})}
        return {"dtypes": {}, "base_sha256": {}}

    async def _engine_start_update(self) -> None:
        if hasattr(self.engine, "delta_start_for_test"):
            await self.engine.delta_start_for_test()
        else:
            await self.engine.start_weight_update()

    async def _engine_update_weights(self, update_info: dict[str, Any]) -> None:
        if hasattr(self.engine, "delta_update_for_test"):
            await self.engine.delta_update_for_test(update_info)
            return
        from vllm.distributed.weight_transfer.base import WeightTransferUpdateRequest

        await self.engine.update_weights(WeightTransferUpdateRequest(update_info=update_info))

    async def _engine_finish_update(self, weight_version: str | None) -> None:
        if hasattr(self.engine, "delta_finish_for_test"):
            await self.engine.delta_finish_for_test(weight_version)
        elif len(inspect.signature(self.engine.finish_weight_update).parameters) >= 1:
            await self.engine.finish_weight_update(weight_version)
        else:
            await self.engine.finish_weight_update()

    @staticmethod
    def _validate_version(version: int) -> int:
        if version < 1 or version > _MAX_VERSION_NUMBER:
            raise HTTPException(
                status_code=400, detail=f"Patch version must be in [1, {_MAX_VERSION_NUMBER}], got {version}"
            )
        return int(version)

    @staticmethod
    def _validate_sha256(raw_sha: str | None, label: str = "X-Payload-SHA256") -> str:
        norm = (raw_sha or "").strip().lower()
        if len(norm) != 64 or not all(c in _HEX_CHARS for c in norm):
            raise HTTPException(
                status_code=400, detail=f"Missing or invalid {label} (64 lowercase hex digest required)."
            )
        return norm

    async def _check_existing_patch_locked(
        self, version: int, dst: Path, norm_sha: str, *, allow_committed_shortcut: bool = False
    ) -> dict[str, Any] | None:
        if allow_committed_shortcut and self.delta_initialized and version <= self.weight_version:
            return {"status": "already_exists", "version": version, "bytes": 0, "sha256": norm_sha}
        if not dst.exists():
            return None
        existing_sha = self._patch_digests.get(version)
        if existing_sha is None:
            existing_sha, existing_sz = await asyncio.to_thread(_hash_file, dst)
            self._patch_digests[version] = existing_sha
        else:
            existing_sz = dst.stat().st_size
        if hmac.compare_digest(existing_sha.encode("ascii"), norm_sha.encode("ascii")):
            return {"status": "already_exists", "version": version, "bytes": existing_sz, "sha256": existing_sha}
        raise HTTPException(
            status_code=409,
            detail=(
                f"Patch version {version} already exists with different SHA-256 "
                f"(existing={existing_sha[:16]}, incoming={norm_sha[:16]})."
            ),
        )

    async def _publish_verified_tmp_locked(
        self,
        *,
        version: int,
        dst: Path,
        tmp_path: Path,
        actual_sha: str,
        total_bytes: int,
        start_epoch: int,
        op_name: str,
        status_label: str = "uploaded",
    ) -> dict[str, Any]:
        if self._reset_epoch != start_epoch:
            raise HTTPException(
                status_code=409, detail=f"Delta engine was reset during {op_name} of version {version}; retry."
            )
        if self.delta_initialized and version <= self.weight_version:
            tmp_path.unlink(missing_ok=True)
            return {"status": "already_exists", "version": version, "bytes": total_bytes, "sha256": actual_sha}
        if existing := await self._check_existing_patch_locked(version, dst, actual_sha):
            tmp_path.unlink(missing_ok=True)
            return existing
        await asyncio.to_thread(os.replace, tmp_path, dst)
        self._patch_digests[version] = actual_sha
        return {"status": status_label, "version": version, "bytes": total_bytes, "sha256": actual_sha}

    async def _stream_request_to_verified_tmp(
        self,
        request: Request,
        *,
        prefix: str,
        norm_sha: str,
        max_bytes: int,
        label: str,
    ) -> tuple[Path, int, str]:
        cl_hdr = request.headers.get("content-length")
        if cl_hdr and cl_hdr.isdigit() and int(cl_hdr) > max_bytes:
            raise HTTPException(
                status_code=413, detail=f"{label} Content-Length {cl_hdr} exceeds limit {max_bytes} bytes."
            )
        fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=str(self.patch_dir))
        tmp_path = Path(tmp_name)
        hasher = hashlib.sha256()
        total_bytes = 0
        out_f = os.fdopen(fd, "wb")
        io_lock = threading.Lock()

        def _write_and_hash(buf: bytes) -> None:
            with io_lock:
                out_f.write(buf)
                hasher.update(buf)

        def _close_out() -> None:
            with io_lock:
                if not out_f.closed:
                    out_f.close()

        try:
            try:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise HTTPException(
                            status_code=413, detail=f"{label} stream exceeded limit ({max_bytes} bytes)."
                        )
                    await asyncio.to_thread(_write_and_hash, chunk)
            finally:
                await asyncio.shield(asyncio.to_thread(_close_out))
            actual_sha = hasher.hexdigest()
            if not hmac.compare_digest(actual_sha.encode("ascii"), norm_sha.encode("ascii")):
                raise HTTPException(
                    status_code=422,
                    detail=f"{label} SHA-256 mismatch: got={actual_sha[:16]} expected={norm_sha[:16]}",
                )
            return tmp_path, total_bytes, actual_sha
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    async def delta_init(self, req: DeltaInitModel) -> dict[str, Any]:
        async with self._delta_lock:
            t0 = time.perf_counter()
            if self.delta_initialized or self.weights_dirty:
                try:
                    await self._engine_reset_wt()
                except Exception as exc:
                    self._set_weights_dirty(True)
                    raise HTTPException(
                        status_code=500,
                        detail={"error": "worker_reset_failed", "weights_dirty": True, "message": str(exc)},
                    ) from exc
                self.delta_initialized = False

            init_payload: dict[str, Any] = {"patch_dir": str(self.patch_dir), "base_version": int(req.base_version)}
            if self.sparse_disk_version >= 2:
                if req.verify_sha256:
                    init_payload["verify_sha256"] = True
                if req.frozen_prefixes:
                    init_payload["frozen_prefixes"] = list(req.frozen_prefixes)
            await self._engine_init_wt(init_payload)

            paused_by_init = False
            if not self._submission_paused:
                await self.abort_all_requests(reset_prefix_cache=True)
                paused_by_init = True
            if int(req.base_version) > 0 or req.run_id != self.run_id:
                self.global_steps = None
            should_keep_paused = bool(req.keep_paused or int(req.base_version) > 0)
            self.pending_baseline_commit = int(req.base_version) > 0
            started_reload = False
            try:
                await self._engine_start_update()
                started_reload = True
                await self._engine_update_weights({"version": int(req.base_version)})
                await self._engine_finish_update(str(req.base_version) if int(req.base_version) == 0 else None)
                started_reload = False
                await self.clear_kv_cache()
                self._set_weights_dirty(False)
            except BaseException as e:
                self.delta_initialized = False
                self.host_copy_version = None
                self.host_copy_seeded = False
                self.pending_baseline_commit = False
                if started_reload:
                    with contextlib.suppress(Exception):
                        await self._engine_finish_update(None)
                self._set_weights_dirty(True)
                if isinstance(e, Exception) and not isinstance(e, HTTPException):
                    raise HTTPException(
                        status_code=500,
                        detail={"error": "init_reload_failed", "weights_dirty": True, "message": str(e)},
                    ) from e
                raise
            finally:
                if (
                    paused_by_init
                    and not should_keep_paused
                    and not self.pending_baseline_commit
                    and not self.weights_dirty
                    and not self._rejecting
                ):
                    await self.resume_generation()

            self.run_id = req.run_id
            self.base_version = int(req.base_version)
            self.host_copy_version = int(req.base_version)
            self.host_copy_seeded = int(req.base_version) == 0
            self.weight_version = 0 if int(req.base_version) > 0 else int(req.base_version)
            self.verify_sha256 = bool(req.verify_sha256)
            self.frozen_prefixes = tuple(req.frozen_prefixes)
            self.delta_initialized = True

            cat = await self._engine_catalog_info(include_digests=req.include_catalog_digests)
            return {
                "status": "initialized",
                "run_id": self.run_id,
                "base_version": self.base_version,
                "host_copy_version": self.host_copy_version,
                "weight_version": self.weight_version,
                "world_size": self.world_size,
                "sparse_disk_version": self.sparse_disk_version,
                "catalog_dtypes": cat.get("dtypes", {}),
                "catalog_base_sha256": cat.get("base_sha256", {}),
                "init_time_s": time.perf_counter() - t0,
            }

    async def delta_catalog_info(self, include_digests: bool = False) -> dict[str, Any]:
        async with self._delta_lock:
            if not self.delta_initialized:
                raise HTTPException(status_code=409, detail="Delta engine not initialized.")
            return await self._engine_catalog_info(include_digests=include_digests)

    async def delta_reset(self) -> dict[str, Any]:
        async with self._delta_lock:
            try:
                await self._engine_reset_wt()
            except Exception as exc:
                self._set_weights_dirty(True)
                raise HTTPException(
                    status_code=500,
                    detail={"error": "worker_reset_failed", "weights_dirty": True, "message": str(exc)},
                ) from exc
            self._reset_epoch += 1
            self._patch_digests.clear()
            await asyncio.to_thread(_purge_patch_files, self.patch_dir, purge_sdz1_cache=True, purge_tmp_uploads=True)
            self.delta_initialized = False
            self.host_copy_version = None
            self.host_copy_seeded = False
            self.pending_baseline_commit = False
            self.base_version = 0
            self.run_id = None
            return {"status": "reset", "weight_version": self.weight_version}

    async def delta_upload_patch(self, version: int, request: Request, expected_sha256: str | None) -> dict[str, Any]:
        ver = self._validate_version(version)
        norm_sha = self._validate_sha256(expected_sha256, "X-Payload-SHA256")
        start_epoch = self._reset_epoch
        dst = _patch_path(self.patch_dir, ver)

        async with self._delta_lock:
            if existing := await self._check_existing_patch_locked(ver, dst, norm_sha):
                return existing

        tmp_path, total_bytes, actual_sha = await self._stream_request_to_verified_tmp(
            request,
            prefix=f".upload_{ver:012d}_",
            norm_sha=norm_sha,
            max_bytes=self.max_upload_bytes,
            label=f"Patch version {ver}",
        )
        try:
            async with self._delta_lock:
                return await self._publish_verified_tmp_locked(
                    version=ver,
                    dst=dst,
                    tmp_path=tmp_path,
                    actual_sha=actual_sha,
                    total_bytes=total_bytes,
                    start_epoch=start_epoch,
                    op_name="upload",
                )
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    async def delta_download_patch(self, version: int) -> StreamingResponse:
        """Lock-free streaming download of an immutable published patch file for intra-cluster peer fan-out."""
        ver = self._validate_version(version)
        dst = _patch_path(self.patch_dir, ver)
        try:
            f = await asyncio.to_thread(open, dst, "rb")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Patch version {ver} not found.") from exc
        try:
            headers: dict[str, str] = {"Content-Length": str(os.fstat(f.fileno()).st_size)}
            if known_sha := self._patch_digests.get(ver):
                headers["X-Payload-SHA256"] = known_sha
            close_lock = threading.Lock()

            def _close_idempotent() -> None:
                with close_lock:
                    if not f.closed:
                        f.close()

            async def _stream_file() -> AsyncIterator[bytes]:
                try:
                    while blk := await asyncio.to_thread(f.read, _UPLOAD_CHUNK_BYTES):
                        yield blk
                finally:
                    await asyncio.to_thread(_close_idempotent)

            return StreamingResponse(
                _stream_file(),
                media_type="application/octet-stream",
                headers=headers,
                background=BackgroundTask(_close_idempotent),
            )
        except BaseException:
            await asyncio.to_thread(f.close)
            raise

    async def delta_upload_patch_chunk(
        self,
        version: int,
        chunk_idx: int,
        upload_id: str,
        request: Request,
        expected_chunk_sha256: str | None,
    ) -> dict[str, Any]:
        """Receive and verify one byte-range chunk of a parallel multi-stream striped upload."""
        ver = self._validate_version(version)
        if chunk_idx < 0 or chunk_idx >= _MAX_UPLOAD_CHUNKS:
            raise HTTPException(status_code=400, detail=f"chunk_idx must be in [0, {_MAX_UPLOAD_CHUNKS - 1}]")
        clean_uid = (upload_id or "").strip()
        if not _UPLOAD_ID_RE.fullmatch(clean_uid):
            raise HTTPException(status_code=400, detail="Invalid upload_id (expected 1..64 [A-Za-z0-9_-] chars).")
        norm_sha = self._validate_sha256(expected_chunk_sha256, "X-Chunk-SHA256")
        if self.delta_initialized:
            cur_ver = self.base_version if self.host_copy_version is None else self.host_copy_version
            if ver - cur_ver > _MAX_VERSION_JUMP:
                raise HTTPException(
                    status_code=409, detail=f"Patch version {ver} exceeds max version jump {_MAX_VERSION_JUMP}."
                )

        start_epoch = self._reset_epoch
        part_dst = self.patch_dir / f".chunk_{ver:012d}_{clean_uid}_{chunk_idx:04d}.part"
        tmp_path, chunk_bytes, actual_sha = await self._stream_request_to_verified_tmp(
            request,
            prefix=f".chunktmp_{ver:012d}_{clean_uid}_{chunk_idx:04d}_",
            norm_sha=norm_sha,
            max_bytes=min(self.max_upload_bytes, _MAX_SINGLE_CHUNK_BYTES),
            label=f"Chunk {chunk_idx} of version {ver}",
        )
        try:
            async with self._delta_lock:
                if self._reset_epoch != start_epoch:
                    raise HTTPException(
                        status_code=409, detail=f"Delta engine was reset during chunk upload of v={ver}."
                    )
                if self.delta_initialized and ver <= self.weight_version:
                    tmp_path.unlink(missing_ok=True)
                    return {
                        "status": "already_committed",
                        "version": ver,
                        "upload_id": clean_uid,
                        "chunk_idx": chunk_idx,
                        "bytes": chunk_bytes,
                        "sha256": actual_sha,
                    }
                await asyncio.to_thread(os.replace, tmp_path, part_dst)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return {
            "status": "chunk_uploaded",
            "version": ver,
            "upload_id": clean_uid,
            "chunk_idx": chunk_idx,
            "bytes": chunk_bytes,
            "sha256": actual_sha,
        }

    async def delta_commit_patch_chunks(self, version: int, req: DeltaCommitChunksModel) -> dict[str, Any]:
        """Atomically assemble verified upload chunks, check full SHA-256, and publish ``patch-{version}``."""
        ver = self._validate_version(version)
        clean_uid = (req.upload_id or "").strip()
        if not _UPLOAD_ID_RE.fullmatch(clean_uid):
            raise HTTPException(status_code=400, detail="Invalid upload_id (expected 1..64 [A-Za-z0-9_-] chars).")
        norm_sha = self._validate_sha256(req.expected_sha256, "expected_sha256")
        if req.total_bytes > self.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"total_bytes {req.total_bytes} exceeds max_upload_bytes ({self.max_upload_bytes}).",
            )

        start_epoch = self._reset_epoch
        dst = _patch_path(self.patch_dir, ver)
        part_paths = [
            self.patch_dir / f".chunk_{ver:012d}_{clean_uid}_{i:04d}.part" for i in range(int(req.num_chunks))
        ]

        def _cleanup_parts() -> None:
            for pp in part_paths:
                pp.unlink(missing_ok=True)

        async with self._delta_lock:
            if existing := await self._check_existing_patch_locked(ver, dst, norm_sha, allow_committed_shortcut=True):
                await asyncio.to_thread(_cleanup_parts)
                return existing
            if missing_idx := [i for i, pp in enumerate(part_paths) if not pp.exists()]:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": "missing_chunks",
                        "version": ver,
                        "upload_id": clean_uid,
                        "missing_chunk_indices": missing_idx[:32],
                    },
                )

        def _assemble() -> tuple[Path, int, str]:
            fd_a, tmp_a_name = tempfile.mkstemp(
                prefix=f".assemble_{ver:012d}_{clean_uid}_", suffix=".tmp", dir=str(self.patch_dir)
            )
            os.close(fd_a)
            tmp_a = Path(tmp_a_name)
            h = hashlib.sha256()
            written = 0
            try:
                with open(tmp_a, "wb") as out_f:
                    for pp in part_paths:
                        with open(pp, "rb") as in_f:
                            while blk := in_f.read(_UPLOAD_CHUNK_BYTES):
                                written += len(blk)
                                if written > self.max_upload_bytes:
                                    raise ValueError(
                                        f"Assembled size exceeded max_upload_bytes ({self.max_upload_bytes})"
                                    )
                                out_f.write(blk)
                                h.update(blk)
                return tmp_a, written, h.hexdigest()
            except BaseException:
                tmp_a.unlink(missing_ok=True)
                raise

        assembled_tmp: Path | None = None
        try:
            try:
                assembled_tmp, actual_bytes, actual_sha = await asyncio.to_thread(_assemble)
            except FileNotFoundError as exc:
                raise HTTPException(
                    status_code=409, detail=f"Chunk disappeared during commit of v={ver}: {exc}"
                ) from exc
            except ValueError as exc:
                raise HTTPException(status_code=413, detail=str(exc)) from exc

            if actual_bytes != int(req.total_bytes):
                raise HTTPException(
                    status_code=422, detail=f"Assembled byte length {actual_bytes} != expected {req.total_bytes}."
                )
            if not hmac.compare_digest(actual_sha.encode("ascii"), norm_sha.encode("ascii")):
                raise HTTPException(
                    status_code=422,
                    detail=f"Assembled payload SHA-256 mismatch: got={actual_sha[:16]} expected={norm_sha[:16]}",
                )
            async with self._delta_lock:
                return await self._publish_verified_tmp_locked(
                    version=ver,
                    dst=dst,
                    tmp_path=assembled_tmp,
                    actual_sha=actual_sha,
                    total_bytes=actual_bytes,
                    start_epoch=start_epoch,
                    op_name="commit_chunks",
                )
        except BaseException:
            if assembled_tmp is not None:
                assembled_tmp.unlink(missing_ok=True)
            raise
        finally:
            await asyncio.shield(asyncio.to_thread(_cleanup_parts))

    async def delta_pull_patch(self, req: DeltaPullPatchModel) -> dict[str, Any]:
        """Pull a verified patch directly from a sibling replica over the rollout cluster's internal LAN."""
        ver = self._validate_version(int(req.version))
        norm_sha = self._validate_sha256(req.expected_sha256, "expected_sha256")
        scheme, hostname, port, canonical_path, addr_info = _validate_peer_source_and_resolve(req.source_url, ver)
        host_header, resolved_ips = addr_info[0], addr_info[1:]
        start_epoch = self._reset_epoch
        dst = _patch_path(self.patch_dir, ver)

        async with self._delta_lock:
            if existing := await self._check_existing_patch_locked(ver, dst, norm_sha, allow_committed_shortcut=True):
                return existing

        def _pull_to_tmp() -> tuple[Path, int, str]:
            fd_p, tmp_p_name = tempfile.mkstemp(prefix=f".pull_{ver:012d}_", suffix=".tmp", dir=str(self.patch_dir))
            os.close(fd_p)
            tmp_p = Path(tmp_p_name)
            headers: dict[str, str] = {"Host": host_header}
            if self.peer_api_key:
                headers["Authorization"] = f"Bearer {self.peer_api_key}"
            conn: http.client.HTTPConnection | None = None
            try:
                last_sock_err: OSError | None = None
                raw_sock: socket.socket | None = None
                connected_ip = ""
                for ip_target in resolved_ips:
                    cand = socket.socket(socket.AF_INET6 if ":" in ip_target else socket.AF_INET, socket.SOCK_STREAM)
                    cand.settimeout(_PEER_CONNECT_TIMEOUT_S)
                    try:
                        cand.connect((ip_target, port))
                        raw_sock, connected_ip = cand, ip_target
                        break
                    except OSError as se:
                        cand.close()
                        last_sock_err = se
                if raw_sock is None:
                    raise ConnectionError(f"Could not connect to peer {hostname}:{port}: {last_sock_err}")
                peer_ip = str(raw_sock.getpeername()[0])
                if _is_forbidden_peer_ip(peer_ip):
                    raw_sock.close()
                    raise PermissionError(f"Disallowed peer socket address {peer_ip!r}")

                if scheme == "https":
                    tls_ctx = ssl.create_default_context()
                    try:
                        wrapped = tls_ctx.wrap_socket(raw_sock, server_hostname=hostname)
                    except BaseException:
                        raw_sock.close()
                        raise
                    wrapped.settimeout(_PEER_PULL_TIMEOUT_S)
                    conn = http.client.HTTPSConnection(hostname, port, timeout=_PEER_PULL_TIMEOUT_S, context=tls_ctx)
                    conn.sock = wrapped
                else:
                    raw_sock.settimeout(_PEER_PULL_TIMEOUT_S)
                    conn = http.client.HTTPConnection(connected_ip, port, timeout=_PEER_PULL_TIMEOUT_S)
                    conn.sock = raw_sock

                conn.request("GET", canonical_path, headers=headers)
                resp = conn.getresponse()
                if 300 <= resp.status < 400:
                    raise PermissionError(f"Redirects disallowed in peer patch pull (HTTP {resp.status})")
                if resp.status != 200:
                    raise RuntimeError(
                        f"Peer GET {canonical_path} returned HTTP {resp.status}: "
                        f"{resp.read(512).decode('utf-8', errors='replace')}"
                    )
                cl_hdr = resp.getheader("Content-Length")
                if cl_hdr and cl_hdr.isdigit() and int(cl_hdr) > self.max_upload_bytes:
                    raise OverflowError(
                        f"Peer Content-Length {cl_hdr} exceeds max_upload_bytes ({self.max_upload_bytes})"
                    )

                h = hashlib.sha256()
                pulled = 0
                with open(tmp_p, "wb") as out_f:
                    while blk := resp.read(_UPLOAD_CHUNK_BYTES):
                        pulled += len(blk)
                        if pulled > self.max_upload_bytes:
                            raise OverflowError(f"Peer stream exceeded max_upload_bytes ({self.max_upload_bytes})")
                        out_f.write(blk)
                        h.update(blk)
                return tmp_p, pulled, h.hexdigest()
            except BaseException:
                tmp_p.unlink(missing_ok=True)
                raise
            finally:
                if conn is not None:
                    with contextlib.suppress(Exception):
                        conn.close()

        tmp_pulled: Path | None = None
        try:
            try:
                tmp_pulled, total_bytes, actual_sha = await asyncio.to_thread(_pull_to_tmp)
            except PermissionError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except OverflowError as exc:
                raise HTTPException(status_code=413, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"Peer patch pull for v={ver} failed: {exc}") from exc

            if not hmac.compare_digest(actual_sha.encode("ascii"), norm_sha.encode("ascii")):
                raise HTTPException(
                    status_code=422,
                    detail=f"Pulled peer payload SHA-256 mismatch: got={actual_sha[:16]} expected={norm_sha[:16]}",
                )
            async with self._delta_lock:
                return await self._publish_verified_tmp_locked(
                    version=ver,
                    dst=dst,
                    tmp_path=tmp_pulled,
                    actual_sha=actual_sha,
                    total_bytes=total_bytes,
                    start_epoch=start_epoch,
                    op_name="peer pull",
                    status_label="pulled",
                )
        except BaseException:
            if tmp_pulled is not None:
                tmp_pulled.unlink(missing_ok=True)
            raise

    def _missing_versions_up_to(self, target_version: int) -> list[int]:
        cur = self.base_version if self.host_copy_version is None else self.host_copy_version
        if target_version - cur > _MAX_VERSION_JUMP:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "version_jump_too_large",
                    "host_copy_version": cur,
                    "requested_version": target_version,
                    "max_jump": _MAX_VERSION_JUMP,
                },
            )
        return [v for v in range(cur + 1, target_version + 1) if not _patch_path(self.patch_dir, v).exists()]

    async def delta_stage(self, req: DeltaStageModel) -> dict[str, Any]:
        async with self._delta_lock:
            if not self.delta_initialized or self.host_copy_version is None:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": "not_initialized",
                        "message": "Delta engine not initialized; call /v1/verl/delta/init.",
                    },
                )
            target = int(req.version)
            if target < self.host_copy_version:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": "version_regression",
                        "host_copy_version": self.host_copy_version,
                        "requested_version": target,
                    },
                )
            if missing := self._missing_versions_up_to(target):
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": "missing_patches",
                        "host_copy_version": self.host_copy_version,
                        "requested_version": target,
                        "missing_versions": missing,
                    },
                )
            t0 = time.perf_counter()
            if self.sparse_disk_version >= 2 and target > self.host_copy_version:
                try:
                    await self._engine_stage_wt(target)
                    self.host_copy_version = target
                    self.host_copy_seeded = True
                except BaseException as e:
                    self.delta_initialized = False
                    self.host_copy_version = None
                    self.host_copy_seeded = False
                    if isinstance(e, Exception) and not isinstance(e, HTTPException):
                        raise HTTPException(status_code=422, detail={"error": "stage_failed", "message": str(e)}) from e
                    raise
            return {
                "status": "staged",
                "host_copy_version": self.host_copy_version,
                "weight_version": self.weight_version,
                "stage_time_s": time.perf_counter() - t0,
            }

    async def delta_commit(self, req: DeltaCommitModel) -> dict[str, Any]:
        async with self._delta_lock:
            if not self._submission_paused:
                raise HTTPException(
                    status_code=409,
                    detail="Cannot commit weights while submission gate is open; call abort_all_requests first.",
                )
            if not self.delta_initialized or self.host_copy_version is None:
                raise HTTPException(
                    status_code=409, detail="Delta engine not initialized; call /v1/verl/delta/init first."
                )
            target = int(req.version)
            if target < self.weight_version:
                raise HTTPException(
                    status_code=409, detail=f"Target version {target} < loaded weight_version {self.weight_version}"
                )
            if missing := self._missing_versions_up_to(target):
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": "missing_patches",
                        "host_copy_version": self.host_copy_version,
                        "requested_version": target,
                        "missing_versions": missing,
                    },
                )

            t0 = time.perf_counter()
            started_reload = False
            try:
                await self._engine_start_update()
                started_reload = True
                update_payload: dict[str, Any] = {"version": target}
                if self.sparse_disk_version >= 2:
                    update_payload["stage_only"] = False
                await self._engine_update_weights(update_payload)
                await self._engine_finish_update(str(req.global_steps) if req.global_steps is not None else str(target))
                started_reload = False
                if req.clear_kv_cache:
                    await self.clear_kv_cache()
                self._set_weights_dirty(False)
                self.host_copy_version = target
                self.host_copy_seeded = True
                self.pending_baseline_commit = False
                self.weight_version = target
                if req.global_steps is not None:
                    self.global_steps = int(req.global_steps)
            except BaseException as e:
                self.delta_initialized = False
                self.host_copy_version = None
                self.host_copy_seeded = False
                if started_reload:
                    with contextlib.suppress(Exception):
                        await self._engine_finish_update(None)
                self._set_weights_dirty(True)
                if isinstance(e, Exception) and not isinstance(e, HTTPException):
                    raise HTTPException(
                        status_code=500, detail={"error": "commit_failed", "weights_dirty": True, "message": str(e)}
                    ) from e
                raise

            for v in [k for k in self._patch_digests if k <= target]:
                self._patch_digests.pop(v, None)
            await asyncio.to_thread(_purge_patch_files, self.patch_dir, max_version=target, purge_sdz1_cache=True)
            return {
                "status": "committed",
                "weight_version": self.weight_version,
                "host_copy_version": self.host_copy_version,
                "global_steps": self.global_steps,
                "commit_time_s": time.perf_counter() - t0,
            }

    async def parameter_sha256(self, names: list[str] | None = None) -> dict[str, Any]:
        async with self._delta_lock:
            if hasattr(self.engine, "parameter_sha256_for_test"):
                return await self.engine.parameter_sha256_for_test(names)
            return {
                "weight_version": self.weight_version,
                "global_steps": self.global_steps,
                "workers": await self._collective_rpc_all("verl_parameter_sha256", {"names": names}),
            }


def create_remote_rollout_app(
    backend: RemoteRolloutBackendState,
    *,
    api_key: str | None = None,
) -> FastAPI:
    """Create the FastAPI application serving the remote rollout control, generation, and delta plane."""
    app = FastAPI(title="verl Cross-Cluster Rollout & Delta Sync Service")
    app.state.backend = backend
    clean_key = api_key.strip() if api_key else None
    if clean_key and backend.peer_api_key is None:
        backend.peer_api_key = clean_key
    expected_auth_bytes = f"Bearer {clean_key}".encode() if clean_key else None

    async def _verify_auth(authorization: str | None = Header(default=None)) -> None:
        if expected_auth_bytes is None:
            return
        if not authorization or not hmac.compare_digest(
            authorization.encode("utf-8", errors="surrogatepass"), expected_auth_bytes
        ):
            raise HTTPException(status_code=401, detail="Unauthorized remote rollout request.")

    auth_dep = [Depends(_verify_auth)]

    @app.get("/v1/verl/health", dependencies=auth_dep)
    async def health() -> dict[str, Any]:
        return backend.health_dict()

    @app.post("/v1/verl/generate", dependencies=auth_dep)
    async def generate(req: GenerateRequestModel, request: Request) -> dict[str, Any]:
        return await backend.generate(req, raw_request=request)

    @app.post("/v1/verl/control/abort_request", dependencies=auth_dep)
    async def abort_single(req: AbortSingleRequestModel) -> dict[str, Any]:
        return await backend.abort_request(req.request_id)

    @app.post("/v1/verl/control/abort_all_requests", dependencies=auth_dep)
    async def abort_all(req: AbortRequestModel) -> dict[str, Any]:
        return await backend.abort_all_requests(
            reset_prefix_cache=req.reset_prefix_cache,
            reject_request=req.reject_request,
            abort_only=req.abort_only,
        )

    @app.post("/v1/verl/control/resume_generation", dependencies=auth_dep)
    async def resume_gen() -> dict[str, Any]:
        return await backend.resume_generation()

    @app.post("/v1/verl/control/clear_kv_cache", dependencies=auth_dep)
    async def clear_kv() -> dict[str, Any]:
        return await backend.clear_kv_cache()

    @app.post("/v1/verl/control/release_kv_cache", dependencies=auth_dep)
    async def release_kv() -> dict[str, Any]:
        return await backend.release_kv_cache()

    @app.post("/v1/verl/control/resume_kv_cache", dependencies=auth_dep)
    async def resume_kv() -> dict[str, Any]:
        return await backend.resume_kv_cache()

    @app.post("/v1/verl/control/sleep", dependencies=auth_dep)
    async def sleep_ep(req: SleepModel) -> dict[str, Any]:
        return await backend.sleep(level=req.level)

    @app.post("/v1/verl/control/wake_up", dependencies=auth_dep)
    async def wake_ep(req: WakeUpModel) -> dict[str, Any]:
        return await backend.wake_up(tags=req.tags)

    @app.post("/v1/verl/control/set_global_steps", dependencies=auth_dep)
    async def set_steps(req: SetGlobalStepsModel) -> dict[str, Any]:
        backend.global_steps = req.global_steps
        return {"status": "ok", "global_steps": backend.global_steps}

    @app.post("/v1/verl/delta/init", dependencies=auth_dep)
    async def delta_init_ep(req: DeltaInitModel) -> dict[str, Any]:
        return await backend.delta_init(req)

    @app.get("/v1/verl/delta/catalog", dependencies=auth_dep)
    async def delta_catalog_ep(include_digests: bool = False) -> dict[str, Any]:
        return await backend.delta_catalog_info(include_digests=include_digests)

    @app.post("/v1/verl/delta/reset", dependencies=auth_dep)
    async def delta_reset_ep() -> dict[str, Any]:
        return await backend.delta_reset()

    @app.get("/v1/verl/delta/patches/{version}", dependencies=auth_dep)
    async def delta_download_ep(version: int) -> StreamingResponse:
        return await backend.delta_download_patch(version)

    @app.put("/v1/verl/delta/patches/{version}", dependencies=auth_dep)
    async def delta_upload_ep(
        version: int,
        request: Request,
        x_payload_sha256: str | None = Header(default=None),
    ) -> dict[str, Any]:
        return await backend.delta_upload_patch(version, request, x_payload_sha256)

    @app.put("/v1/verl/delta/patches/{version}/chunks/{chunk_idx}", dependencies=auth_dep)
    async def delta_upload_chunk_ep(
        version: int,
        chunk_idx: int,
        request: Request,
        upload_id: str = Query(...),
        x_chunk_sha256: str | None = Header(default=None),
    ) -> dict[str, Any]:
        return await backend.delta_upload_patch_chunk(version, chunk_idx, upload_id, request, x_chunk_sha256)

    @app.post("/v1/verl/delta/patches/{version}/commit_chunks", dependencies=auth_dep)
    async def delta_commit_chunks_ep(version: int, req: DeltaCommitChunksModel) -> dict[str, Any]:
        return await backend.delta_commit_patch_chunks(version, req)

    @app.post("/v1/verl/delta/pull_patch", dependencies=auth_dep)
    async def delta_pull_ep(req: DeltaPullPatchModel) -> dict[str, Any]:
        return await backend.delta_pull_patch(req)

    @app.post("/v1/verl/delta/stage", dependencies=auth_dep)
    async def delta_stage_ep(req: DeltaStageModel) -> dict[str, Any]:
        return await backend.delta_stage(req)

    @app.post("/v1/verl/delta/commit", dependencies=auth_dep)
    async def delta_commit_ep(req: DeltaCommitModel) -> dict[str, Any]:
        return await backend.delta_commit(req)

    @app.post("/v1/verl/delta/parameter_sha256", dependencies=auth_dep)
    async def delta_sha_ep(req: ParameterShaRequestModel) -> dict[str, Any]:
        return await backend.parameter_sha256(req.names)

    return app


def _resolve_standalone_worker_extension_cls() -> str:
    this_dir = str(Path(__file__).resolve().parent)
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)
    path_parts = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if this_dir not in path_parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([this_dir, *path_parts])
    return "remote_rollout_service.RemoteDeltaWorkerExtension"


def _build_vllm_backend_from_cli(args: argparse.Namespace) -> RemoteRolloutBackendState:
    os.environ.setdefault("VLLM_RELOAD_MODE", args.reload_mode)
    if args.patch_dir:
        patch_dir = Path(args.patch_dir)
        patch_dir.mkdir(parents=True, exist_ok=True)
        owns_patch_dir = False
    else:
        patch_dir = Path(tempfile.mkdtemp(prefix=f"verl_remote_delta_r{args.replica_rank}_"))
        owns_patch_dir = True
        atexit.register(shutil.rmtree, str(patch_dir), True)

    cache_dir, owns_shm_cache = _select_sdz1_cache_dir(patch_dir, args.replica_rank)
    os.environ.setdefault("VLLM_SPARSE_DISK_CACHE_DIR", str(cache_dir))
    if owns_shm_cache:
        atexit.register(shutil.rmtree, str(cache_dir), True)

    import vllm.distributed.weight_transfer.sparse_disk_engine as sde
    from vllm.config.weight_transfer import WeightTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine.async_llm import AsyncLLM

    sparse_disk_version = 2 if hasattr(sde, "_FORMAT_V2") else 1
    engine_kwargs: dict[str, Any] = {
        "model": args.model,
        "tensor_parallel_size": args.tensor_parallel_size,
        "data_parallel_size": args.data_parallel_size,
        "dtype": args.dtype,
        "load_format": args.load_format,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "max_logprobs": args.max_logprobs,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enforce_eager": args.enforce_eager,
        "trust_remote_code": args.trust_remote_code,
        "enable_prefix_caching": args.enable_prefix_caching,
        "enable_sleep_mode": bool(args.enable_sleep_mode or args.free_cache_engine),
        "disable_log_stats": True,
        "seed": args.seed + args.replica_rank,
        "worker_extension_cls": _resolve_standalone_worker_extension_cls(),
        "weight_transfer_config": WeightTransferConfig(backend="sparse_disk"),
        "logprobs_mode": args.logprobs_mode,
    }
    sig_params = set(inspect.signature(AsyncEngineArgs).parameters)
    engine_args = AsyncEngineArgs(**{k: v for k, v in engine_kwargs.items() if k in sig_params})
    usage_context = UsageContext.OPENAI_API_SERVER
    vllm_config = engine_args.create_engine_config(usage_context=usage_context)
    extra = (
        {"disable_log_stats": True}
        if "disable_log_stats" in inspect.signature(AsyncLLM.from_vllm_config).parameters
        else {}
    )
    engine = AsyncLLM.from_vllm_config(vllm_config=vllm_config, usage_context=usage_context, **extra)

    return RemoteRolloutBackendState(
        engine=engine,
        patch_dir=patch_dir,
        model_path=args.model,
        max_model_len=int(vllm_config.model_config.max_model_len),
        dtype=str(vllm_config.model_config.dtype).removeprefix("torch."),
        response_length=args.response_length,
        prompt_length=args.prompt_length,
        world_size=int(args.tensor_parallel_size * args.data_parallel_size),
        tensor_parallel_size=args.tensor_parallel_size,
        data_parallel_size=args.data_parallel_size,
        full_determinism=args.full_determinism,
        seed=args.seed,
        replica_rank=args.replica_rank,
        free_cache_engine=args.free_cache_engine,
        sparse_disk_version=sparse_disk_version,
        owns_patch_dir=owns_patch_dir,
        owned_sdz1_cache_dir=cache_dir if owns_shm_cache else None,
        max_upload_bytes=int(float(args.max_upload_gb) * (1 << 30)),
        peer_api_key=args.api_key,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse standalone remote rollout service CLI flags."""
    parser = argparse.ArgumentParser(description="Standalone verl cross-cluster rollout & sparse_disk/2 service")
    parser.add_argument("--model", type=str, required=True, help="HuggingFace model ID or local checkpoint path")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19080)
    parser.add_argument("--ssl-keyfile", type=str, default=None, help="Optional TLS private key file for HTTPS")
    parser.add_argument("--ssl-certfile", type=str, default=None, help="Optional TLS certificate file for HTTPS")
    parser.add_argument("--replica-rank", type=int, default=0)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--data-parallel-size", type=int, default=1)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--load-format", type=str, default="auto")
    parser.add_argument("--reload-mode", type=str, default="direct")
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--prompt-length", type=int, default=512)
    parser.add_argument("--response-length", type=int, default=512)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--max-logprobs", type=int, default=256)
    parser.add_argument("--max-upload-gb", type=float, default=64.0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--enforce-eager", action="store_true", default=False)
    parser.add_argument("--trust-remote-code", action="store_true", default=False)
    parser.add_argument("--enable-prefix-caching", action="store_true", default=True)
    parser.add_argument("--no-enable-prefix-caching", dest="enable_prefix_caching", action="store_false")
    parser.add_argument("--enable-sleep-mode", action="store_true", default=False)
    parser.add_argument("--free-cache-engine", action="store_true", default=False)
    parser.add_argument("--full-determinism", action="store_true", default=False)
    parser.add_argument("--logprobs-mode", type=str, default="processed_logprobs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patch-dir", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=os.environ.get("VERL_REMOTE_ROLLOUT_API_KEY"))
    parser.add_argument("--allow-unauthenticated", action="store_true", default=False)
    args = parser.parse_args(argv)
    if str(args.load_format).strip().lower() in {"dummy", "fastsafetensors", "instanttensor"}:
        parser.error(
            f"--load-format={args.load_format!r} is incompatible with vLLM SparseDiskWeightTransferEngine "
            "(use 'auto' or 'safetensors')."
        )
    if bool(args.ssl_keyfile) != bool(args.ssl_certfile):
        parser.error("--ssl-keyfile and --ssl-certfile must be provided together.")
    if args.host not in _LOOPBACK_HOSTS and not (args.api_key and args.api_key.strip()):
        if not args.allow_unauthenticated:
            parser.error(
                f"Binding to non-loopback --host={args.host!r} requires --api-key "
                "(or VERL_REMOTE_ROLLOUT_API_KEY), or pass --allow-unauthenticated explicitly."
            )
        logger.warning(
            "RemoteRolloutService is listening on non-loopback %s:%d WITHOUT authentication!", args.host, args.port
        )
    return args


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint launching ``uvicorn`` for the standalone remote rollout service."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    import uvicorn

    backend = _build_vllm_backend_from_cli(args)
    app = create_remote_rollout_app(backend, api_key=args.api_key)
    try:
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            ssl_keyfile=args.ssl_keyfile,
            ssl_certfile=args.ssl_certfile,
            log_level="info",
        )
    finally:
        backend.close()


if __name__ == "__main__":
    main()
