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
"""Shared Vision Encoder for multimodal RL (encode once, reuse across rollout and training)."""

from .adapters import (
    Qwen2VLFamilyAdapter,
    Qwen3VLFamilyAdapter,
    VisionEncoderAdapter,
    get_vision_encoder_adapter,
    is_vision_encoder_supported,
    register_vision_encoder_adapter,
)
from .checkpoint import iter_reattached_frozen_vision_weights
from .encoder_service import (
    LocalVisionEncoder,
    VisionEncoderClient,
    VisionEncoderService,
    create_vision_encoder_workers,
)
from .prefetcher import (
    PrefetchStats,
    SharedEmbeddingPrefetcher,
    extract_microbatch_mm_embed_keys,
)
from .store import (
    DEFAULT_EMBED_STORE_PARTITION,
    EMBED_FIELD_NAME,
    EmbeddingStore,
    InMemoryEmbeddingStore,
    LocalEmbeddingCache,
    TransferQueueEmbeddingStore,
)
from .types import PrecomputedMMResult, compute_mm_hash

from .vllm_ec_connector import (
    DEFAULT_EC_SHARED_STORAGE_PATH,
    compute_image_embed_uuids,
    ec_item_filepath,
    publish_prompt_embeds_to_ec_cache,
    remove_prompt_embeds_from_ec_cache,
)

__all__ = [
    "DEFAULT_EC_SHARED_STORAGE_PATH",
    "compute_image_embed_uuids",
    "ec_item_filepath",
    "publish_prompt_embeds_to_ec_cache",
    "remove_prompt_embeds_from_ec_cache",
    "DEFAULT_EMBED_STORE_PARTITION",
    "EMBED_FIELD_NAME",
    "EmbeddingStore",
    "InMemoryEmbeddingStore",
    "LocalEmbeddingCache",
    "LocalVisionEncoder",
    "PrecomputedMMResult",
    "PrefetchStats",
    "Qwen2VLFamilyAdapter",
    "Qwen3VLFamilyAdapter",
    "SharedEmbeddingPrefetcher",
    "TransferQueueEmbeddingStore",
    "VisionEncoderAdapter",
    "VisionEncoderClient",
    "VisionEncoderService",
    "compute_mm_hash",
    "create_vision_encoder_workers",
    "extract_microbatch_mm_embed_keys",
    "get_vision_encoder_adapter",
    "is_vision_encoder_supported",
    "iter_reattached_frozen_vision_weights",
    "register_vision_encoder_adapter",
]
