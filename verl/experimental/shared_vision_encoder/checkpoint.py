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
"""Checkpoint re-attachment utilities for stripped frozen vision towers."""

from collections.abc import Iterator
import logging

import torch

from .adapters import get_vision_encoder_adapter

logger = logging.getLogger(__name__)


def iter_reattached_frozen_vision_weights(
    base_model_path: str,
    model_type: str,
    already_written_keys: set[str] | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield original frozen vision weights from ``base_model_path`` missing from an exported actor."""
    adapter = get_vision_encoder_adapter(model_type)
    frozen_sd = adapter.load_frozen_vision_state_dict(base_model_path)
    skip = already_written_keys or set()
    reattached = 0
    for key, tensor in frozen_sd.items():
        if key in skip:
            continue
        reattached += 1
        yield key, tensor
    logger.info(
        "[SharedVisionEncoder] Re-attached %d frozen %s vision tensors from %s into exported HF checkpoint",
        reattached,
        model_type,
        base_model_path,
    )
