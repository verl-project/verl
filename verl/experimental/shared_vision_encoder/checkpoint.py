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
"""Checkpoint helpers for re-attaching frozen vision tower weights on HF export and offline merge."""

from collections.abc import Iterator
import json
import logging
import os

import torch

from .adapters import get_vision_encoder_adapter

logger = logging.getLogger(__name__)

STRIPPED_VISION_META_FILENAME = "stripped_vision_tower_meta.json"


def save_stripped_vision_meta(local_path: str, base_model_path: str, model_type: str) -> str:
    """Persist stripped frozen vision tower metadata alongside sharded FSDP checkpoints."""
    meta_path = os.path.join(local_path, STRIPPED_VISION_META_FILENAME)
    payload = {
        "base_model_path": base_model_path,
        "model_type": model_type,
    }
    tmp_path = meta_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, meta_path)
    return meta_path


def load_stripped_vision_meta(local_path: str) -> tuple[str, str] | None:
    """Load ``(base_model_path, model_type)`` written by ``save_stripped_vision_meta``, if present."""
    if not local_path:
        return None
    meta_path = os.path.join(local_path, STRIPPED_VISION_META_FILENAME)
    if not os.path.isfile(meta_path):
        return None
    with open(meta_path, encoding="utf-8") as f:
        payload = json.load(f)
    base_model_path = payload.get("base_model_path")
    model_type = payload.get("model_type")
    if not base_model_path or not model_type:
        raise ValueError(f"Invalid {STRIPPED_VISION_META_FILENAME} at {meta_path}: {payload!r}")
    return str(base_model_path), str(model_type)


def iter_reattached_frozen_vision_weights(
    base_model_path: str,
    model_type: str,
    *,
    already_written_keys: set[str] | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield original frozen vision tower tensors from ``base_model_path`` missing from ``already_written_keys``."""
    adapter = get_vision_encoder_adapter(model_type)
    vision_weights = adapter.load_frozen_vision_state_dict(base_model_path)
    existing = already_written_keys or set()
    reattached = 0
    for name, tensor in vision_weights.items():
        if name in existing:
            continue
        reattached += 1
        yield name, tensor
    logger.info(
        "[SharedVisionEncoder] Re-attached %d frozen vision tensors from %s (model_type=%s)",
        reattached,
        base_model_path,
        model_type,
    )
