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
from .checkpoint import (
    STRIPPED_VISION_META_FILENAME,
    iter_reattached_frozen_vision_weights,
    load_stripped_vision_meta,
    save_stripped_vision_meta,
)
from .encoder_service import (
    LocalVisionEncoder,
    VisionEncoderClient,
    VisionEncoderService,
    create_vision_encoder_workers,
    shutdown_vision_encoder_workers,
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
from .types import (
    MM_TOKEN_TYPE_IDS_SENTINEL_KEY,
    PrecomputedMMResult,
    compute_checkpoint_fingerprint,
    compute_mm_hash,
)

from .vllm_ec_connector import (
    DEFAULT_EC_SHARED_STORAGE_PATH,
    compute_image_embed_uuids,
    ec_item_filepath,
    publish_prompt_embeds_to_ec_cache,
    remove_prompt_embeds_from_ec_cache,
)

__all__ = [
    "DEFAULT_EC_SHARED_STORAGE_PATH",
    "DEFAULT_EMBED_STORE_PARTITION",
    "EMBED_FIELD_NAME",
    "EmbeddingStore",
    "InMemoryEmbeddingStore",
    "LocalEmbeddingCache",
    "LocalVisionEncoder",
    "MM_TOKEN_TYPE_IDS_SENTINEL_KEY",
    "PrecomputedMMResult",
    "PrefetchStats",
    "Qwen2VLFamilyAdapter",
    "Qwen3VLFamilyAdapter",
    "STRIPPED_VISION_META_FILENAME",
    "SharedEmbeddingPrefetcher",
    "TransferQueueEmbeddingStore",
    "VisionEncoderAdapter",
    "VisionEncoderClient",
    "VisionEncoderService",
    "compute_checkpoint_fingerprint",
    "compute_image_embed_uuids",
    "compute_mm_hash",
    "create_vision_encoder_workers",
    "ec_item_filepath",
    "extract_microbatch_mm_embed_keys",
    "get_vision_encoder_adapter",
    "is_vision_encoder_supported",
    "iter_reattached_frozen_vision_weights",
    "load_stripped_vision_meta",
    "publish_prompt_embeds_to_ec_cache",
    "register_vision_encoder_adapter",
    "remove_prompt_embeds_from_ec_cache",
    "save_stripped_vision_meta",
    "shutdown_vision_encoder_workers",
]
