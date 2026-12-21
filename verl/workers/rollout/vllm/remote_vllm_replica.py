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
"""Zero-GPU Ray forwarder actor and RolloutReplica for external remote vLLM rollout.

Follows the zero-GPU forwarder invariant from RFC #6537 / PR #7102 and the
external rollout service architecture from PR #8526:
- All inference GPUs live in an external rollout cluster (zero shared Ray GCS).
- Inside the trainer's Ray cluster, each remote replica is represented by one
  zero-CPU, zero-GPU :class:`RemoteVLLMHttpServer` forwarder actor so
  :class:`LLMServerManager`, :class:`FullyAsyncLLMServerClient`, sticky-session
  routing, and :class:`CheckpointEngineManager` operate unchanged without
  requiring ``vllm`` on the training cluster.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import math
import os
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import ray
from ray.actor import ActorHandle

from verl.utils.tokenizer import normalize_token_ids
from verl.workers.config import HFModelConfig, RolloutConfig
from verl.workers.config.rollout import normalize_remote_endpoint_url
from verl.workers.rollout.replica import RolloutMode, RolloutReplica, TokenOutput

__all__ = [
    "RemoteVLLMHttpServer",
    "RemoteVLLMReplica",
    "decode_ndarray_payload",
    "encode_ndarray_payload",
]

logger = logging.getLogger(__name__)

_TRANSIENT_IDEMPOTENT_STATUSES = frozenset({429, 502, 504})
_MAX_NDARRAY_PAYLOAD_BYTES = 256 << 20
_ALLOWED_NDARRAY_DTYPES: frozenset[str] = frozenset(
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
    """Encode a primitive NumPy array into a JSON-safe base64 envelope."""
    contiguous = np.ascontiguousarray(arr)
    dtype_name = str(contiguous.dtype)
    if dtype_name not in _ALLOWED_NDARRAY_DTYPES:
        raise ValueError(f"Unsupported ndarray payload dtype {dtype_name!r}")
    if contiguous.nbytes > _MAX_NDARRAY_PAYLOAD_BYTES:
        raise ValueError(f"ndarray payload size {contiguous.nbytes} exceeds limit {_MAX_NDARRAY_PAYLOAD_BYTES}")
    return {
        "__ndarray__": True,
        "dtype": dtype_name,
        "shape": [int(d) for d in contiguous.shape],
        "data_b64": base64.b64encode(contiguous.tobytes()).decode("ascii"),
    }


def decode_ndarray_payload(obj: Any) -> Any:
    """Decode a JSON base64 NumPy envelope validated against primitive dtypes and size bounds."""
    if not (isinstance(obj, dict) and obj.get("__ndarray__") is True):
        return obj
    dtype_name = str(obj.get("dtype", ""))
    if dtype_name not in _ALLOWED_NDARRAY_DTYPES:
        raise ValueError(f"Disallowed ndarray payload dtype {dtype_name!r}")
    raw_shape = obj.get("shape")
    if (
        not isinstance(raw_shape, list | tuple)
        or len(raw_shape) > 32
        or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in raw_shape)
    ):
        raise ValueError(f"Invalid ndarray shape envelope: {raw_shape!r}")
    shape = tuple(int(d) for d in raw_shape)
    dt = np.dtype(dtype_name)
    expected_nbytes = math.prod(shape) * dt.itemsize
    if expected_nbytes > _MAX_NDARRAY_PAYLOAD_BYTES:
        raise ValueError(f"ndarray payload size {expected_nbytes} exceeds limit {_MAX_NDARRAY_PAYLOAD_BYTES}")
    data_b64 = obj.get("data_b64")
    max_b64_len = ((expected_nbytes + 2) // 3) * 4 + 4
    if not isinstance(data_b64, str) or len(data_b64) > max_b64_len:
        raise ValueError("Invalid or oversized base64 ndarray payload string")
    raw = base64.b64decode(data_b64, validate=True)
    if len(raw) != expected_nbytes:
        raise ValueError(f"ndarray payload byte length {len(raw)} != expected {expected_nbytes}")
    if dtype_name == "bool":
        return (np.frombuffer(raw, dtype=np.uint8).reshape(shape) != 0).copy()
    return np.frombuffer(raw, dtype=dt).reshape(shape).copy()


def _hash_file_sha256(file_path: Path, chunk_bytes: int = 4 << 20) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as rf:
        while blk := rf.read(chunk_bytes):
            h.update(blk)
    return h.hexdigest()


async def _iter_file_chunks(file_path: Path, chunk_bytes: int = 4 << 20) -> AsyncIterator[bytes]:
    f_obj = await asyncio.to_thread(open, file_path, "rb")
    try:
        while blk := await asyncio.to_thread(f_obj.read, chunk_bytes):
            yield blk
    finally:
        await asyncio.to_thread(f_obj.close)


class RemoteVLLMHttpServer:
    """Zero-CPU, zero-GPU forwarder actor proxying to one remote rollout cluster endpoint."""

    def __init__(
        self,
        *,
        endpoint: str,
        replica_rank: int,
        peer_endpoint: str | None = None,
        api_key: str | None = None,
        request_timeout_s: float = 600.0,
        control_timeout_s: float = 300.0,
        max_retries: int = 3,
        retry_backoff_s: float = 0.5,
        rollout_config: RolloutConfig | None = None,
    ) -> None:
        self.base_url, self.host_port = normalize_remote_endpoint_url(endpoint)
        self.peer_url = normalize_remote_endpoint_url(peer_endpoint)[0] if peer_endpoint is not None else self.base_url
        self.replica_rank = int(replica_rank)
        raw_key = api_key if api_key is not None else os.environ.get("VERL_REMOTE_ROLLOUT_API_KEY")
        self.api_key = raw_key.strip() if raw_key and raw_key.strip() else None
        self.request_timeout_s = float(request_timeout_s)
        self.control_timeout_s = float(control_timeout_s)
        self.max_retries = max(int(max_retries), 1)
        self.retry_backoff_s = float(retry_backoff_s)
        self._rollout_config = rollout_config
        self._session: aiohttp.ClientSession | None = None
        self._session_loop: asyncio.AbstractEventLoop | None = None
        self._warned_profile: bool = False
        self.global_steps: int | None = None
        self.remote_world_size: int = 1
        self.remote_tensor_parallel_size: int = 1

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers: dict[str, str] = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        if extra:
            headers.update(extra)
        return headers

    async def _get_session(self) -> aiohttp.ClientSession:
        running_loop = asyncio.get_running_loop()
        if (
            self._session is None
            or self._session.closed
            or self._session_loop is not running_loop
            or self._session_loop.is_closed()
        ):
            if self._session is not None and not self._session.closed and self._session_loop is running_loop:
                await self._session.close()
            self._session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=1024, keepalive_timeout=60.0))
            self._session_loop = running_loop
        return self._session

    async def close(self) -> None:
        """Close the underlying ``aiohttp.ClientSession`` if owned by the active event loop."""
        if self._session is not None and not self._session.closed:
            running_loop = asyncio.get_running_loop()
            if self._session_loop is running_loop and not running_loop.is_closed():
                await self._session.close()
        self._session = None
        self._session_loop = None

    def get_upload_target(self) -> dict[str, Any]:
        """Return direct HTTP upload coordinates so trainer Rank 0 bypasses Ray Plasma ``/dev/shm``."""
        return {
            "base_url": self.base_url,
            "peer_url": self.peer_url,
            "api_key": self.api_key,
            "control_timeout_s": self.control_timeout_s,
            "max_retries": self.max_retries,
            "retry_backoff_s": self.retry_backoff_s,
        }

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        data: Any = None,
        data_factory: Callable[[], Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout_s: float | None = None,
        idempotent: bool = False,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        total_timeout = max(float(timeout_s if timeout_s is not None else self.control_timeout_s), 0.05)
        timeout = aiohttp.ClientTimeout(total=total_timeout, sock_connect=min(15.0, total_timeout))
        attempts = self.max_retries if idempotent else 1
        last_err: BaseException | None = None

        for attempt in range(1, attempts + 1):
            session = await self._get_session()
            body = data_factory() if data_factory is not None else data
            try:
                async with session.request(
                    method,
                    url,
                    json=json_body,
                    data=body,
                    headers=self._headers(extra_headers),
                    timeout=timeout,
                ) as resp:
                    text = await resp.text()
                    if resp.status >= 400:
                        err = RuntimeError(
                            f"Remote rollout {method} {url} failed with HTTP {resp.status}: {text[:500]}"
                        )
                        if idempotent and resp.status in _TRANSIENT_IDEMPOTENT_STATUSES and attempt < attempts:
                            last_err = err
                            await asyncio.sleep(self.retry_backoff_s * attempt)
                            continue
                        raise err
                    if not text:
                        return {}
                    try:
                        return json.loads(text)
                    except json.JSONDecodeError as je:
                        raise RuntimeError(
                            f"Remote rollout {method} {url} returned invalid JSON (HTTP {resp.status}): {text[:200]}"
                        ) from je
            except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, asyncio.TimeoutError) as e:
                last_err = e
                if attempt >= attempts:
                    break
                await asyncio.sleep(self.retry_backoff_s * attempt)
        assert last_err is not None
        raise RuntimeError(
            f"Remote rollout {method} {url} unreachable after {attempts} attempt(s): {last_err}"
        ) from last_err

    async def _post_ctrl(
        self, action: str, payload: dict[str, Any] | None = None, *, idempotent: bool = True
    ) -> dict[str, Any]:
        return await self._request_json(
            "POST",
            f"/v1/verl/control/{action}",
            json_body=payload if payload is not None else {},
            idempotent=idempotent,
        )

    async def check_health(self, *, timeout_s: float = 30.0, idempotent: bool = True) -> dict[str, Any]:
        """Query ``/v1/verl/health`` and cache the remote replica's parallel topology."""
        info = await self._request_json("GET", "/v1/verl/health", timeout_s=timeout_s, idempotent=idempotent)
        self.remote_world_size = int(info.get("world_size", 1) or 1)
        self.remote_tensor_parallel_size = int(info.get("tensor_parallel_size", self.remote_world_size) or 1)
        return info

    async def snapshot(self) -> dict[str, Any]:
        """Server state snapshot compatible with external load-balancer router plugins."""
        return await self.check_health()

    def get_rollout_config(self) -> RolloutConfig | None:
        """Return the trainer-side :class:`RolloutConfig` attached to this forwarder."""
        return self._rollout_config

    async def wait_until_healthy(self, timeout_s: float = 120.0) -> dict[str, Any]:
        """Poll ``check_health`` until ``ok`` or ``dirty``, strictly bounded by ``timeout_s``."""
        deadline = time.monotonic() + float(timeout_s)
        last_err: BaseException | None = None
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting {timeout_s:.1f}s for {self.base_url} to become healthy: {last_err}"
                ) from last_err
            try:
                info = await self.check_health(timeout_s=min(30.0, remaining), idempotent=False)
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"Timed out waiting {timeout_s:.1f}s for remote rollout {self.base_url} to become healthy."
                    )
                status = info.get("status")
                if status in ("ok", "dirty"):
                    if status == "dirty":
                        logger.warning(
                            "Remote rollout %s reachable with weights_dirty=True; trainer initial weight sync "
                            "will reset and re-seed it before opening generation.",
                            self.base_url,
                        )
                    return info
                last_err = RuntimeError(f"Remote rollout unhealthy status: {info}")
            except TimeoutError:
                raise
            except Exception as e:
                last_err = e
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting {timeout_s:.1f}s for {self.base_url} to become healthy: {last_err}"
                ) from last_err
            await asyncio.sleep(min(1.0, remaining))

    def get_server_address(self) -> str:
        """Return unique ``host:port[/path]`` identifier used for sticky-session routing."""
        return self.host_port

    async def generate(
        self,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        request_id: str,
        image_data: list[Any] | None = None,
        video_data: list[Any] | None = None,
        audio_data: list[Any] | None = None,
        mm_processor_kwargs: dict[str, Any] | None = None,
        priority: int = 0,
        kv_transfer_params: dict[str, Any] | None = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> TokenOutput:
        """Forward a token-in / token-out rollout generation request to the remote endpoint."""
        if image_data is not None or video_data is not None or audio_data is not None:
            raise NotImplementedError("Cross-cluster remote vLLM rollout currently supports text token prompts only.")
        if kv_transfer_params is not None:
            raise NotImplementedError("Cross-cluster remote vLLM rollout does not support cross-cluster PD KV handoff.")

        resp = await self._request_json(
            "POST",
            "/v1/verl/generate",
            json_body={
                "request_id": str(request_id),
                "prompt_ids": [int(t) for t in normalize_token_ids(prompt_ids)],
                "sampling_params": dict(sampling_params),
                "priority": int(priority),
                "session_id": session_id,
            },
            timeout_s=self.request_timeout_s,
            idempotent=False,
        )
        extra_fields = {k: decode_ndarray_payload(v) for k, v in dict(resp.get("extra_fields") or {}).items()}
        if extra_fields.get("global_steps") is None and self.global_steps is not None:
            extra_fields["global_steps"] = self.global_steps
        return TokenOutput(
            token_ids=[int(t) for t in (resp.get("token_ids") or [])],
            log_probs=resp.get("log_probs"),
            routed_experts=None,
            stop_reason=resp.get("stop_reason"),
            num_preempted=resp.get("num_preempted"),
            extra_fields=extra_fields,
        )

    async def abort_request(self, request_id: str) -> dict[str, Any]:
        return await self._post_ctrl("abort_request", {"request_id": str(request_id)})

    async def abort_all_requests(
        self,
        reset_prefix_cache: bool = True,
        reject_request: bool = False,
        abort_only: bool = False,
    ) -> dict[str, Any]:
        return await self._post_ctrl(
            "abort_all_requests",
            {
                "reset_prefix_cache": bool(reset_prefix_cache),
                "reject_request": bool(reject_request),
                "abort_only": bool(abort_only),
            },
        )

    async def resume_engine_generation(self) -> dict[str, Any]:
        return await self.resume_generation()

    async def open_submission_gate(self) -> dict[str, Any]:
        return {"status": "ok"}

    async def resume_generation(self) -> dict[str, Any]:
        return await self._post_ctrl("resume_generation")

    async def clear_kv_cache(self) -> dict[str, Any]:
        return await self._post_ctrl("clear_kv_cache")

    async def release_kv_cache(self) -> dict[str, Any]:
        return await self._post_ctrl("release_kv_cache")

    async def resume_kv_cache(self) -> dict[str, Any]:
        return await self._post_ctrl("resume_kv_cache")

    async def sleep(self, level: int = 1) -> dict[str, Any]:
        return await self._post_ctrl("sleep", {"level": int(level)})

    async def wake_up(self, tags: list[str] | None = None) -> dict[str, Any]:
        return await self._post_ctrl("wake_up", {"tags": tags})

    async def set_global_steps(self, global_steps: int | None) -> dict[str, Any]:
        res = await self._post_ctrl("set_global_steps", {"global_steps": global_steps})
        self.global_steps = global_steps
        return res

    async def start_profile(self, **kwargs: Any) -> None:
        if not self._warned_profile:
            self._warned_profile = True
            logger.warning(
                "RemoteVLLMHttpServer replica=%d (%s): remote cluster profiling is a no-op.",
                self.replica_rank,
                self.base_url,
            )

    async def stop_profile(self) -> None:
        return None

    # ---- Cross-cluster sparse_disk/2 delta protocol proxies ----

    async def delta_init(
        self,
        *,
        base_version: int = 0,
        verify_sha256: bool = True,
        frozen_prefixes: tuple[str, ...] | list[str] = (),
        run_id: str | None = None,
        include_catalog_digests: bool = False,
        keep_paused: bool = False,
    ) -> dict[str, Any]:
        return await self._request_json(
            "POST",
            "/v1/verl/delta/init",
            json_body={
                "base_version": int(base_version),
                "verify_sha256": bool(verify_sha256),
                "frozen_prefixes": list(frozen_prefixes),
                "run_id": run_id,
                "include_catalog_digests": bool(include_catalog_digests),
                "keep_paused": bool(keep_paused),
            },
            idempotent=False,
        )

    async def delta_catalog_info(self, include_digests: bool = False) -> dict[str, Any]:
        flag = "true" if include_digests else "false"
        return await self._request_json("GET", f"/v1/verl/delta/catalog?include_digests={flag}", idempotent=True)

    async def delta_reset(self) -> dict[str, Any]:
        return await self._request_json("POST", "/v1/verl/delta/reset", json_body={}, idempotent=True)

    async def delta_upload_patch(
        self,
        version: int,
        payload: bytes | str | Path,
        sha256_hex: str | None = None,
    ) -> dict[str, Any]:
        path = f"/v1/verl/delta/patches/{int(version)}"
        if isinstance(payload, str | Path):
            file_path = Path(payload)
            file_size = file_path.stat().st_size
            digest = sha256_hex or await asyncio.to_thread(_hash_file_sha256, file_path)
            return await self._request_json(
                "PUT",
                path,
                data_factory=lambda: _iter_file_chunks(file_path),
                extra_headers={
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(file_size),
                    "X-Payload-SHA256": digest,
                },
                idempotent=True,
            )
        digest = sha256_hex or hashlib.sha256(payload).hexdigest()
        return await self._request_json(
            "PUT",
            path,
            data=payload,
            extra_headers={"Content-Type": "application/octet-stream", "X-Payload-SHA256": digest},
            idempotent=True,
        )

    async def delta_stage(self, version: int) -> dict[str, Any]:
        return await self._request_json(
            "POST", "/v1/verl/delta/stage", json_body={"version": int(version)}, idempotent=False
        )

    async def delta_pull_patch(self, version: int, source_url: str, expected_sha256: str) -> dict[str, Any]:
        return await self._request_json(
            "POST",
            "/v1/verl/delta/pull_patch",
            json_body={
                "version": int(version),
                "source_url": str(source_url),
                "expected_sha256": str(expected_sha256),
            },
            idempotent=False,
        )

    async def delta_commit(
        self,
        version: int,
        *,
        global_steps: int | None = None,
        clear_kv_cache: bool = True,
    ) -> dict[str, Any]:
        res = await self._request_json(
            "POST",
            "/v1/verl/delta/commit",
            json_body={"version": int(version), "global_steps": global_steps, "clear_kv_cache": bool(clear_kv_cache)},
            idempotent=False,
        )
        if global_steps is not None:
            self.global_steps = int(global_steps)
        return res

    async def delta_parameter_sha256(self, names: list[str] | None = None) -> dict[str, Any]:
        return await self._request_json(
            "POST", "/v1/verl/delta/parameter_sha256", json_body={"names": names}, idempotent=True
        )


class RemoteVLLMReplica(RolloutReplica):
    """RolloutReplica backed by a standalone remote cluster HTTP rollout service (0 local Ray GPUs)."""

    def __init__(
        self,
        replica_rank: int,
        config: RolloutConfig,
        model_config: HFModelConfig,
        gpus_per_node: int = 1,
        is_reward_model: bool = False,
        is_teacher_model: bool = False,
        name_suffix: str = "",
        *,
        endpoint: str | None = None,
        peer_endpoint: str | None = None,
    ) -> None:
        replica_ws = (
            int(config.tensor_model_parallel_size)
            * int(config.data_parallel_size)
            * int(config.pipeline_model_parallel_size)
        )
        safe_gpus_per_node = max(int(gpus_per_node or 0), replica_ws, 1)
        super().__init__(
            replica_rank=replica_rank,
            config=config,
            model_config=model_config,
            gpus_per_node=safe_gpus_per_node,
            is_reward_model=is_reward_model,
            is_teacher_model=is_teacher_model,
            name_suffix=name_suffix,
        )
        remote_cfg = self.config.remote
        ep_index: int | None = None
        if endpoint is None:
            if replica_rank >= len(remote_cfg.endpoints):
                raise ValueError(
                    f"replica_rank={replica_rank} out of range for rollout.remote.endpoints "
                    f"(len={len(remote_cfg.endpoints)})"
                )
            endpoint = remote_cfg.endpoints[replica_rank]
            ep_index = replica_rank
        elif remote_cfg.endpoints:
            norm_given = normalize_remote_endpoint_url(endpoint)[0]
            ep_index = next(
                (i for i, c in enumerate(remote_cfg.endpoints) if normalize_remote_endpoint_url(c)[0] == norm_given),
                None,
            )
        if peer_endpoint is None and getattr(remote_cfg, "peer_endpoints", None) is not None:
            peer_eps = remote_cfg.peer_endpoints
            assert peer_eps is not None
            lookup_idx = ep_index if ep_index is not None else replica_rank
            if lookup_idx >= len(peer_eps):
                raise ValueError(
                    f"replica index {lookup_idx} out of range for rollout.remote.peer_endpoints (len={len(peer_eps)})"
                )
            peer_endpoint = peer_eps[lookup_idx]
        self.endpoint = endpoint
        self.peer_endpoint = peer_endpoint
        self._remote_world_size = self.world_size
        self.server_class = ray.remote(RemoteVLLMHttpServer)

    def rollout_worker_use_gpu(self) -> bool:
        """Remote rollout servers consume zero GPUs on the training Ray cluster."""
        return False

    def get_metrics_server_endpoints(self) -> list[tuple[str, dict[str, str]]]:
        """Remote rollout services run outside the trainer cluster and expose no local Prometheus scrape target."""
        return []

    async def prepare_standalone(self, resource_pool: Any = None) -> None:
        """Remote cluster replicas claim zero GPUs and zero placement groups in the trainer Ray cluster."""
        self.rollout_mode = RolloutMode.STANDALONE
        self._owns_standalone_resource_pool = False
        self.resource_pool = None
        self.workers = []

    async def launch_servers(self) -> None:
        """Launch the zero-CPU, zero-GPU :class:`RemoteVLLMHttpServer` forwarder actor and verify remote health."""
        remote_cfg = self.config.remote
        server = self.server_class.options(
            num_cpus=0,
            name=f"remote_vllm_server_{self.replica_rank}{self.name_suffix}",
            max_concurrency=self.config.ray_actor_max_concurrency,
        ).remote(
            endpoint=self.endpoint,
            replica_rank=self.replica_rank,
            peer_endpoint=self.peer_endpoint,
            api_key=remote_cfg.api_key,
            request_timeout_s=remote_cfg.request_timeout_s,
            control_timeout_s=remote_cfg.control_timeout_s,
            max_retries=remote_cfg.max_retries,
            rollout_config=self.config,
        )
        self.servers = [server]
        health = await server.wait_until_healthy.remote(timeout_s=remote_cfg.health_check_timeout_s)
        self._remote_world_size = int(health.get("world_size", self.world_size) or self.world_size)
        if self._remote_world_size != self.world_size:
            logger.warning(
                "RemoteVLLMReplica rank=%d (%s) reports remote world_size=%d, while trainer rollout config "
                "specifies replica world_size=%d.",
                self.replica_rank,
                self.endpoint,
                self._remote_world_size,
                self.world_size,
            )
        remote_max_len = health.get("max_model_len")
        required_len = int(self.config.prompt_length or 0) + int(self.config.response_length or 0)
        if remote_max_len is not None and required_len > 0 and int(remote_max_len) < required_len:
            logger.warning(
                "RemoteVLLMReplica rank=%d (%s) max_model_len=%s is smaller than prompt_length+response_length=%d.",
                self.replica_rank,
                self.endpoint,
                remote_max_len,
                required_len,
            )
        self._server_handle = server
        self._server_address = await server.get_server_address.remote()

    def get_weight_transfer_targets(self) -> list[tuple[ActorHandle, int]]:
        """Return ``[(forwarder_actor_handle, remote_world_size)]`` for checkpoint engine discovery."""
        return [(self.servers[0], self._remote_world_size)]
