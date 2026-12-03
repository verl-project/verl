# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

__all__ = [
    "get_mcore_engine_forward_fn",
    "get_mcore_forward_fused_model_engine_fn",
]

_REGISTRY_LOADED = False


def _load_registry():
    global _REGISTRY_LOADED
    from verl.workers.engine.megatron.patch.mcore_patch import (
        apply_patch_megatron_v012_with_torch_v28_v29,
        neutralize_broken_flash_attn_cute,
    )

    if not _REGISTRY_LOADED:
        # Must precede the `.registry` import below: it reaches megatron's GPT layer specs,
        # whose optional FA4 probe crashes on a broken `flash_attn.cute`.
        neutralize_broken_flash_attn_cute()
    from . import registry

    if not _REGISTRY_LOADED:
        apply_patch_megatron_v012_with_torch_v28_v29()
        _REGISTRY_LOADED = True
    return registry


def __getattr__(name: str):
    if name in __all__:
        return getattr(_load_registry(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
