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
"""vLLM ECConnector plugin and shared-memory EC cache for Path B-3.

Eliminates the rollout-side inline serialization bottleneck (e.g. n=32 x 32 MB = ~1 GB/prompt
for Qwen3-VL DeepStack embeddings) without forking vLLM or vllm-ascend:

1. VisionEncoderService encodes each unique prompt once and publishes per-image
   safetensors files atomically to ``ec_shared_storage_path`` (default ``/dev/shm/verl_sve_ec``).
2. AgentLoop sends only tiny metadata (``image_grid_thw``, ~24 bytes) plus
   ``multi_modal_uuids`` to vLLM (with ``ec_role="ec_consumer"``).
3. Stock vLLM loads ``VerlSharedECConnector`` via ``ec_connector_module_path``.
   Each vLLM TP worker loads each unique prompt embedding ONCE from ``/dev/shm``
   directly onto its local NPU/GPU device and caches it in vLLM's ``EncoderCache``
   across all ``rollout.n`` generations.
"""

from dataclasses import dataclass, field
import glob
import logging
import os
import re
import time
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import torch

logger = logging.getLogger(__name__)

DEFAULT_EC_SHARED_STORAGE_PATH = "/dev/shm/verl_sve_ec"
_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_ec_key(key: str) -> str:
    """Convert an arbitrary content-addressed key into a flat, safe filename stem."""
    return _SAFE_KEY_RE.sub("_", str(key))


def ec_item_filepath(storage_path: str, mm_hash: str) -> str:
    """Return the canonical safetensors path for a single EC cache item."""
    return os.path.join(storage_path, f"{sanitize_ec_key(mm_hash)}.safetensors")


def compute_image_embed_uuids(mm_embed_key: str, num_images: int) -> list[str]:
    """Return deterministic per-image UUIDs matching vLLM's per-item ``multi_modal_uuids``."""
    if num_images <= 1:
        return [mm_embed_key]
    return [f"{mm_embed_key}__img{idx}" for idx in range(num_images)]


def _split_embeds_by_image(
    image_embeds: torch.Tensor, image_grid_thw: torch.Tensor
) -> list[torch.Tensor]:
    """Split packed ``[total_tokens, D]`` embeddings into per-image contiguous tensors."""
    cpu_embeds = image_embeds.detach().cpu().contiguous()
    num_images = int(image_grid_thw.shape[0])
    if num_images <= 1:
        return [cpu_embeds]

    patch_counts = image_grid_thw.detach().cpu().to(torch.long).prod(dim=-1)
    total_patches = int(patch_counts.sum().item())
    total_tokens = int(cpu_embeds.shape[0])
    if total_tokens <= 0 or total_patches <= 0 or total_patches % total_tokens != 0:
        raise ValueError(
            f"Cannot split image_embeds shape={tuple(cpu_embeds.shape)} across "
            f"image_grid_thw={image_grid_thw.tolist()}"
        )
    merge_area = total_patches // total_tokens
    token_sizes = (patch_counts // merge_area).tolist()
    if sum(token_sizes) != total_tokens:
        raise ValueError(
            f"Per-image token sizes {token_sizes} do not sum to total_tokens={total_tokens}"
        )
    return [chunk.contiguous() for chunk in torch.split(cpu_embeds, token_sizes, dim=0)]


def publish_prompt_embeds_to_ec_cache(
    storage_path: str,
    mm_embed_key: str,
    image_embeds: torch.Tensor,
    image_grid_thw: torch.Tensor,
) -> list[str]:
    """Atomically publish per-image embeddings to ``storage_path`` and return item UUIDs."""
    import safetensors.torch

    os.makedirs(storage_path, exist_ok=True)
    per_image_embeds = _split_embeds_by_image(image_embeds, image_grid_thw)
    item_uuids = compute_image_embed_uuids(mm_embed_key, len(per_image_embeds))

    for item_uuid, tensor in zip(item_uuids, per_image_embeds, strict=True):
        final_path = ec_item_filepath(storage_path, item_uuid)
        if os.path.exists(final_path):
            continue
        tmp_path = os.path.join(
            storage_path, f".tmp.{sanitize_ec_key(item_uuid)}.{os.getpid()}.{uuid4().hex[:8]}.safetensors"
        )
        try:
            safetensors.torch.save_file({"ec_cache": tensor}, tmp_path)
            os.replace(tmp_path, final_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    return item_uuids


def remove_prompt_embeds_from_ec_cache(storage_path: str, mm_embed_keys: list[str]) -> int:
    """Remove published EC cache files for finished-step ``mm_embed_keys``."""
    if not storage_path or not os.path.isdir(storage_path):
        return 0

    removed = 0
    for key in dict.fromkeys(mm_embed_keys):
        safe_prefix = sanitize_ec_key(key)
        exact = os.path.join(storage_path, f"{safe_prefix}.safetensors")
        candidates = [exact] if os.path.exists(exact) else []
        candidates.extend(glob.glob(os.path.join(storage_path, f"{safe_prefix}__img*.safetensors")))
        for path in candidates:
            try:
                os.unlink(path)
                removed += 1
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.debug("Ignored error removing EC cache file %s: %s", path, exc)
    return removed


try:
    from vllm.distributed.ec_transfer.ec_connector.base import (
        ECConnectorBase,
        ECConnectorMetadata,
        ECConnectorRole,
    )
    from vllm.v1.core.sched.output import SchedulerOutput

    _HAS_VLLM_EC = True
except ImportError:  # pragma: no cover - CPU-only environments without vLLM
    ECConnectorBase = object  # type: ignore[assignment,misc]
    ECConnectorMetadata = object  # type: ignore[assignment,misc]
    ECConnectorRole = Any  # type: ignore[assignment,misc]
    SchedulerOutput = Any  # type: ignore[assignment,misc]
    _HAS_VLLM_EC = False

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.request import Request


@dataclass
class VerlECItemMeta:
    mm_hash: str
    num_token: int


@dataclass
class VerlECConnectorMetadata(ECConnectorMetadata):
    mm_datas: list[VerlECItemMeta] = field(default_factory=list)

    def add_mm_data(self, mm_hash: str, num_token: int) -> None:
        self.mm_datas.append(VerlECItemMeta(mm_hash=mm_hash, num_token=num_token))


class VerlSharedECConnector(ECConnectorBase):
    """Stock-vLLM ECConnector plugin consuming precomputed embeddings from shared memory.

    Loaded dynamically by vLLM via ``ec_connector_module_path``:
    - ``ec_connector``: ``"VerlSharedECConnector"``
    - ``ec_role``: ``"ec_consumer"``
    - ``ec_connector_module_path``: ``"verl.experimental.shared_vision_encoder.vllm_ec_connector"``
    - ``ec_connector_extra_config``: ``{"shared_storage_path": "/dev/shm/verl_sve_ec"}``
    """

    def __init__(self, vllm_config: "VllmConfig", role: ECConnectorRole):
        super().__init__(vllm_config=vllm_config, role=role)
        self._mm_datas_need_loads: dict[str, int] = {}
        transfer_config = vllm_config.ec_transfer_config
        if transfer_config is None:
            raise ValueError("ec_transfer_config must be set for VerlSharedECConnector")
        self._storage_path = str(
            transfer_config.get_from_extra_config("shared_storage_path", DEFAULT_EC_SHARED_STORAGE_PATH)
        )
        os.makedirs(self._storage_path, exist_ok=True)
        model_dtype = getattr(getattr(vllm_config, "model_config", None), "dtype", None)
        self._expected_dtype: torch.dtype | None = model_dtype if isinstance(model_dtype, torch.dtype) else None
        self._loaded_items = 0
        self._cache_hits = 0
        self._loaded_bytes = 0
        self._total_load_time_s = 0.0

    # ------------------------------
    # Worker-side methods
    # ------------------------------

    @staticmethod
    def _resolve_worker_device() -> str:
        from vllm.platforms import current_platform

        device = current_platform.device_type
        # Ascend NPU returns is_cuda_alike() == False, so explicitly qualify device index
        # to prevent cross-device accesses in TP>1 deployments (NPU AI Core errcode=95).
        if current_platform.is_cuda_alike() or device == "npu":
            return f"{device}:{current_platform.current_device()}"
        return device

    @staticmethod
    def _is_tp_rank0() -> bool:
        try:
            from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

            return get_tensor_model_parallel_rank() == 0
        except Exception:
            return True

    def start_load_caches(self, encoder_cache: dict[str, torch.Tensor], **kwargs: Any) -> None:
        import safetensors.torch
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        metadata = self._get_connector_metadata()
        if metadata is None:
            return
        assert isinstance(metadata, VerlECConnectorMetadata)
        assert encoder_cache is not None
        if not metadata.mm_datas:
            return

        device = self._resolve_worker_device()
        step_loaded = 0
        step_bytes = 0
        t0 = time.perf_counter()

        for mm_data in metadata.mm_datas:
            if mm_data.mm_hash in encoder_cache:
                self._cache_hits += 1
                continue
            filepath = ec_item_filepath(self._storage_path, mm_data.mm_hash)
            with gpu_sync_allowed():
                try:
                    ec_tensor = safetensors.torch.load_file(filepath, device=device)["ec_cache"]
                except Exception:
                    cpu_tensor = safetensors.torch.load_file(filepath, device="cpu")["ec_cache"]
                    ec_tensor = cpu_tensor.to(device=device, non_blocking=True)
            if ec_tensor.ndim < 2 or int(ec_tensor.shape[0]) != int(mm_data.num_token):
                raise ValueError(
                    f"VerlSharedECConnector shape mismatch for key={mm_data.mm_hash!r}: "
                    f"loaded shape={tuple(ec_tensor.shape)}, expected num_token={mm_data.num_token}"
                )
            if self._expected_dtype is not None and ec_tensor.dtype != self._expected_dtype:
                raise ValueError(
                    f"VerlSharedECConnector dtype mismatch for key={mm_data.mm_hash!r}: "
                    f"loaded dtype={ec_tensor.dtype}, expected {self._expected_dtype}"
                )
            encoder_cache[mm_data.mm_hash] = ec_tensor
            nbytes = int(ec_tensor.numel() * ec_tensor.element_size())
            step_loaded += 1
            step_bytes += nbytes
            self._loaded_items += 1
            self._loaded_bytes += nbytes

        if step_loaded > 0:
            elapsed = time.perf_counter() - t0
            self._total_load_time_s += elapsed
            if self._is_tp_rank0() and (self._loaded_items <= 4 or self._loaded_items % 8 == 0):
                logger.info(
                    "[SharedVisionEncoder][ECConnector] device=%s step_loaded=%d step_mb=%.1f "
                    "step_load=%.1fms | totals: loaded=%d hits=%d total_mb=%.1f total_load=%.3fs",
                    device,
                    step_loaded,
                    step_bytes / (1024 * 1024),
                    elapsed * 1000,
                    self._loaded_items,
                    self._cache_hits,
                    self._loaded_bytes / (1024 * 1024),
                    self._total_load_time_s,
                )

    def save_caches(self, encoder_cache: dict[str, torch.Tensor], mm_hash: str, **kwargs: Any) -> None:
        # Consumer-only connector; VisionEncoderService owns publishing to shared memory.
        return

    def shutdown(self) -> None:
        if self._loaded_items > 0 and self._is_tp_rank0():
            logger.info(
                "[SharedVisionEncoder][ECConnector] shutdown summary: loaded=%d hits=%d "
                "total_mb=%.1f total_load=%.3fs",
                self._loaded_items,
                self._cache_hits,
                self._loaded_bytes / (1024 * 1024),
                self._total_load_time_s,
            )

    # ------------------------------
    # Scheduler-side methods
    # ------------------------------

    def has_cache_item(self, identifier: str) -> bool:
        return os.path.exists(ec_item_filepath(self._storage_path, identifier))

    def update_state_after_alloc(self, request: "Request", index: int) -> None:
        mm_hash = request.mm_features[index].identifier
        if not self.is_consumer or not self.has_cache_item(mm_hash):
            return
        num_encoder_token = request.get_num_encoder_embeds(index)
        self._mm_datas_need_loads[mm_hash] = num_encoder_token

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> ECConnectorMetadata:
        meta = VerlECConnectorMetadata()
        for mm_hash, num_encoder_token in self._mm_datas_need_loads.items():
            meta.add_mm_data(mm_hash=mm_hash, num_token=num_encoder_token)
        self._mm_datas_need_loads.clear()
        return meta

    def request_finished(self, request: "Request") -> tuple[bool, dict[str, Any] | None]:
        return False, None
