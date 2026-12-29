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
"""Data structures for shared vision encoder precomputed multimodal features."""

from dataclasses import dataclass, field
import hashlib
import os
from typing import Any

import torch

MM_TOKEN_TYPE_IDS_SENTINEL_KEY = "_sve_has_mm_token_type_ids"


def compute_checkpoint_fingerprint(model_path: str, dtype: str) -> str:
    """Compute a short fingerprint isolating keys across checkpoints and encoder dtypes."""
    hasher = hashlib.sha256()
    real_path = os.path.realpath(model_path) if model_path else ""
    hasher.update(real_path.encode("utf-8"))
    hasher.update(b"|")
    hasher.update(str(dtype).encode("utf-8"))
    if real_path and os.path.isdir(real_path):
        for fname in ("config.json", "model.safetensors.index.json", "model.safetensors"):
            fpath = os.path.join(real_path, fname)
            if os.path.isfile(fpath):
                st = os.stat(fpath)
                hasher.update(f"|{fname}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    return hasher.hexdigest()[:12]


def compute_mm_hash(pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> str:
    """Compute a deterministic content hash for a prompt's image tensors and dtype."""
    hasher = hashlib.sha256()
    grid_bytes = image_grid_thw.detach().cpu().contiguous().numpy().tobytes()
    hasher.update(grid_bytes)
    pv = pixel_values.detach().cpu().contiguous()
    hasher.update(str(pv.dtype).encode("utf-8"))
    hasher.update(str(tuple(pv.shape)).encode("utf-8"))
    hasher.update(pv.view(torch.uint8).numpy().tobytes())
    return hasher.hexdigest()


@dataclass
class PrecomputedMMResult:
    """Precomputed prompt tokens and visual embeddings shared across rollout and training."""

    prompt_ids: list[int]
    image_embeds: torch.Tensor
    image_grid_thw: torch.Tensor
    mm_processor_kwargs: dict[str, Any] = field(default_factory=dict)
    has_mm_token_type_ids: bool = True
    mm_hash: str = ""
    mm_embed_key: str | None = None
    ec_cache_key: str | None = None
    ec_image_uuids: list[str] | None = None
    encode_time_s: float = 0.0

    @property
    def num_images(self) -> int:
        return int(self.image_grid_thw.shape[0])

    @property
    def num_image_tokens(self) -> int:
        return int(self.image_embeds.shape[0])

    @property
    def nbytes(self) -> int:
        return int(self.image_embeds.numel() * self.image_embeds.element_size())

    def to_vllm_image_data(self, *, metadata_only: bool = False) -> dict[str, torch.Tensor]:
        if metadata_only:
            return {"image_grid_thw": self.image_grid_thw}
        return {
            "image_embeds": self.image_embeds,
            "image_grid_thw": self.image_grid_thw,
        }

    def to_vllm_multi_modal_uuids(self) -> dict[str, list[str]] | None:
        if self.ec_image_uuids:
            return {"image": list(self.ec_image_uuids)}
        return None

    def to_training_multi_modal_inputs(self) -> dict[str, Any]:
        if self.mm_embed_key:
            mmi: dict[str, Any] = {
                "mm_embed_key": self.mm_embed_key,
                "image_grid_thw": self.image_grid_thw,
            }
        else:
            mmi = {
                "image_embeds": self.image_embeds,
                "image_grid_thw": self.image_grid_thw,
            }
        if self.has_mm_token_type_ids:
            mmi[MM_TOKEN_TYPE_IDS_SENTINEL_KEY] = True
        return mmi
