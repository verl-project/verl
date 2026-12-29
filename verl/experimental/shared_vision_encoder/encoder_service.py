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
"""Ray-managed standalone frozen VisionEncoderService and async Singleflight client."""

import asyncio
import logging
import time
from typing import Any
from uuid import uuid4

import ray
import torch
from omegaconf import DictConfig
from transformers import AutoConfig

from verl.experimental.shared_vision_encoder.adapters import get_vision_encoder_adapter
from verl.experimental.shared_vision_encoder.store import EmbeddingStore
from verl.utils.distributed.device import get_device_name, get_torch_device, is_device_available
from verl.utils.misc.fs import copy_to_local
from verl.utils.tensor.torch_dtypes import PrecisionType

logger = logging.getLogger(__name__)


def _resolve_encoder_device(device_cfg: str, worker_rank: int) -> str:
    if device_cfg == "cpu":
        return "cpu"

    detected = get_device_name()
    if is_device_available() and detected != "cpu" and device_cfg in ("auto", detected):
        dev_mod = get_torch_device()
        count = max(1, dev_mod.device_count())
        idx = worker_rank % count
        dev_mod.set_device(idx)
        return f"{detected}:{idx}"

    if device_cfg != "auto":
        raise RuntimeError(
            f"shared_vision_encoder.device={device_cfg!r} requested but active platform device is {detected!r}"
        )
    return "cpu"


class LocalVisionEncoder:
    """In-process standalone frozen vision encoder."""

    def __init__(
        self,
        model_path: str,
        dtype: str = "bfloat16",
        device: str = "auto",
        worker_rank: int = 0,
        trust_remote_code: bool = False,
        offload_to_cpu: bool = False,
        use_shm: bool = False,
        vision_tower=None,
        model_type: str | None = None,
    ):
        self.dtype = PrecisionType.to_dtype(dtype)
        self.target_device = _resolve_encoder_device(device, worker_rank)
        self.worker_rank = worker_rank
        self.offload_to_cpu = offload_to_cpu

        if vision_tower is not None:
            if not model_type:
                raise ValueError("model_type must be provided when injecting a prebuilt vision_tower")
            self.model_path = model_path
            self.hf_config = None
            self.model_type = model_type
            self.adapter = get_vision_encoder_adapter(self.model_type)
            self.vision_tower = vision_tower.to(device=self.target_device, dtype=self.dtype).eval()
            self.vision_tower.requires_grad_(False)
        else:
            self.model_path = copy_to_local(model_path, use_shm=use_shm)
            self.hf_config = AutoConfig.from_pretrained(self.model_path, trust_remote_code=trust_remote_code)
            self.model_type = self.hf_config.model_type
            self.adapter = get_vision_encoder_adapter(self.model_type)
            load_device = "cpu" if offload_to_cpu else self.target_device
            self.vision_tower = self.adapter.load_vision_tower(
                model_path=self.model_path,
                hf_config=self.hf_config,
                dtype=self.dtype,
                device=load_device,
                trust_remote_code=trust_remote_code,
            )
        self._num_calls = 0
        self._num_images = 0
        self._total_encode_time_s = 0.0

    def encode_images(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, float]:
        t0 = time.perf_counter()
        if self.offload_to_cpu and self.target_device != "cpu":
            self.vision_tower.to(self.target_device)
        try:
            embeds = self.adapter.encode_images(self.vision_tower, pixel_values, image_grid_thw)
        finally:
            if self.offload_to_cpu and self.target_device != "cpu":
                self.vision_tower.to("cpu")
                if is_device_available():
                    get_torch_device().empty_cache()
        elapsed = time.perf_counter() - t0
        self._num_calls += 1
        self._num_images += int(image_grid_thw.shape[0])
        self._total_encode_time_s += elapsed
        return embeds, elapsed

    def get_stats(self) -> dict[str, Any]:
        return {
            "worker_rank": self.worker_rank,
            "device": self.target_device,
            "model_type": self.model_type,
            "num_calls": self._num_calls,
            "num_images": self._num_images,
            "total_encode_time_s": self._total_encode_time_s,
        }


@ray.remote
class VisionEncoderService:
    """Ray actor hosting a standalone frozen vision encoder."""

    def __init__(
        self,
        model_path: str,
        dtype: str = "bfloat16",
        device: str = "auto",
        worker_rank: int = 0,
        trust_remote_code: bool = False,
        offload_to_cpu: bool = False,
        use_shm: bool = False,
    ):
        self._encoder = LocalVisionEncoder(
            model_path=model_path,
            dtype=dtype,
            device=device,
            worker_rank=worker_rank,
            trust_remote_code=trust_remote_code,
            offload_to_cpu=offload_to_cpu,
            use_shm=use_shm,
        )

    def ready(self) -> dict[str, Any]:
        return self._encoder.get_stats()

    def encode_images(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, float]:
        return self._encoder.encode_images(pixel_values, image_grid_thw)

    def get_stats(self) -> dict[str, Any]:
        return self._encoder.get_stats()


class VisionEncoderClient:
    """Async round-robin client with Singleflight coalescing and optional store write-through."""

    def __init__(self, worker_handles: list[ray.actor.ActorHandle]):
        if not worker_handles:
            raise ValueError("VisionEncoderClient requires at least one worker handle")
        self._workers = list(worker_handles)
        self._next_idx = 0
        self._inflight: dict[str, asyncio.Future[tuple[torch.Tensor, float]]] = {}
        self.singleflight_coalesced = 0

    async def encode_images(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, float]:
        worker = self._workers[self._next_idx % len(self._workers)]
        self._next_idx += 1
        return await worker.encode_images.remote(pixel_values, image_grid_thw)

    async def encode_images_singleflight(
        self,
        dedup_key: str,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        *,
        store: EmbeddingStore | None = None,
        store_key: str | None = None,
    ) -> tuple[torch.Tensor, float]:
        """Coalesce concurrent encodes sharing ``dedup_key`` and write once to ``store``."""
        existing_fut = self._inflight.get(dedup_key)
        if existing_fut is not None:
            self.singleflight_coalesced += 1
            return await asyncio.shield(existing_fut)

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[tuple[torch.Tensor, float]] = loop.create_future()
        self._inflight[dedup_key] = fut
        try:
            embeds, encode_time_s = await self.encode_images(pixel_values, image_grid_thw)
            if store is not None and store_key:
                await store.async_put_if_absent(store_key, embeds)
            if not fut.done():
                fut.set_result((embeds, encode_time_s))
            return embeds, encode_time_s
        except BaseException as exc:
            if not fut.done():
                if isinstance(exc, asyncio.CancelledError):
                    fut.cancel()
                else:
                    fut.set_exception(exc)
                    # Retrieve exception so asyncio does not warn when there are no followers.
                    fut.exception()
            raise
        finally:
            self._inflight.pop(dedup_key, None)

    async def get_stats(self) -> list[dict[str, Any]]:
        results = []
        for worker in self._workers:
            results.append(await worker.get_stats.remote())
        return results


def create_vision_encoder_workers(config: DictConfig) -> list[ray.actor.ActorHandle]:
    model_cfg = config.actor_rollout_ref.model
    enc_cfg = model_cfg.shared_vision_encoder
    num_workers = int(enc_cfg.get("num_workers", 1))
    device = str(enc_cfg.get("device", "auto"))
    dtype = str(enc_cfg.get("dtype", "bfloat16"))
    offload_to_cpu = bool(enc_cfg.get("offload_to_cpu", False))
    trust_remote_code = bool(model_cfg.get("trust_remote_code", False))
    use_shm = bool(model_cfg.get("use_shm", False))
    model_path = str(model_cfg.path)

    node_ids = [
        node["NodeID"]
        for node in ray.nodes()
        if node["Alive"] and node["Resources"].get("CPU", 0) > 0
    ]

    workers: list[ray.actor.ActorHandle] = []
    for i in range(num_workers):
        options: dict[str, Any] = {
            "name": f"vision_encoder_service_{i}_{uuid4().hex[:8]}",
            "num_cpus": 1,
        }
        if node_ids:
            options["scheduling_strategy"] = ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                node_id=node_ids[i % len(node_ids)],
                soft=True,
            )
        workers.append(
            VisionEncoderService.options(**options).remote(
                model_path=model_path,
                dtype=dtype,
                device=device,
                worker_rank=i,
                trust_remote_code=trust_remote_code,
                offload_to_cpu=offload_to_cpu,
                use_shm=use_shm,
            )
        )

    stats = ray.get([w.ready.remote() for w in workers])
    logger.info("Initialized %d shared VisionEncoderService worker(s): %s", len(workers), stats)
    return workers


def shutdown_vision_encoder_workers(worker_handles: list[ray.actor.ActorHandle] | None) -> None:
    """Explicitly terminate Ray VisionEncoderService actors."""
    if not worker_handles:
        return
    for handle in worker_handles:
        try:
            ray.kill(handle, no_restart=True)
        except Exception as exc:
            logger.debug("Ignored error shutting down VisionEncoderService actor: %s", exc)
