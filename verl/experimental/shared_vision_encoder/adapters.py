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
"""Model-family adapters for standalone vision tower loading, stripping, and embedding injection."""

from abc import ABC, abstractmethod
import copy
import json
import logging
import os
from typing import Any

import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPooling

logger = logging.getLogger(__name__)

_ADAPTER_REGISTRY: dict[str, type["VisionEncoderAdapter"]] = {}


def register_vision_encoder_adapter(*model_types: str):
    def decorator(cls: type["VisionEncoderAdapter"]):
        for mt in model_types:
            _ADAPTER_REGISTRY[mt] = cls
        return cls

    return decorator


def get_vision_encoder_adapter(model_type: str) -> "VisionEncoderAdapter":
    cls = _ADAPTER_REGISTRY.get(model_type)
    if cls is None:
        supported = sorted(_ADAPTER_REGISTRY.keys())
        raise ValueError(
            f"Unsupported model_type={model_type!r} for shared_vision_encoder. "
            f"Registered adapters: {supported}"
        )
    return cls()


def is_vision_encoder_supported(model_type: str | None) -> bool:
    return model_type in _ADAPTER_REGISTRY


def _load_prefixed_safetensors(
    model_path: str,
    prefixes: tuple[str, ...],
    *,
    strip_prefix: bool = True,
) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    index_path = os.path.join(model_path, "model.safetensors.index.json")
    single_path = os.path.join(model_path, "model.safetensors")

    state_dict: dict[str, torch.Tensor] = {}

    if os.path.isfile(index_path):
        with open(index_path, encoding="utf-8") as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]
        shard_to_keys: dict[str, list[tuple[str, str]]] = {}
        for full_key, shard_name in weight_map.items():
            for prefix in prefixes:
                if full_key.startswith(prefix):
                    out_key = full_key[len(prefix) :] if strip_prefix else full_key
                    shard_to_keys.setdefault(shard_name, []).append((full_key, out_key))
                    break
        if not shard_to_keys:
            raise FileNotFoundError(f"No keys matching prefixes {prefixes} found in {index_path}")
        for shard_name, key_pairs in shard_to_keys.items():
            shard_path = os.path.join(model_path, shard_name)
            with safe_open(shard_path, framework="pt", device="cpu") as f:
                for full_key, out_key in key_pairs:
                    state_dict[out_key] = f.get_tensor(full_key)
    elif os.path.isfile(single_path):
        with safe_open(single_path, framework="pt", device="cpu") as f:
            for full_key in f.keys():
                for prefix in prefixes:
                    if full_key.startswith(prefix):
                        out_key = full_key[len(prefix) :] if strip_prefix else full_key
                        state_dict[out_key] = f.get_tensor(full_key)
                        break
        if not state_dict:
            raise FileNotFoundError(f"No keys matching prefixes {prefixes} found in {single_path}")
    else:
        raise FileNotFoundError(
            f"Neither model.safetensors.index.json nor model.safetensors found under {model_path}"
        )

    return state_dict


class VisionEncoderAdapter(ABC):
    _WEIGHT_PREFIXES: tuple[str, ...] = ("visual.", "model.visual.")

    @abstractmethod
    def load_vision_tower(
        self,
        model_path: str,
        hf_config: Any,
        dtype: torch.dtype,
        device: torch.device | str,
        trust_remote_code: bool = False,
    ) -> nn.Module: ...

    @abstractmethod
    def encode_images(
        self,
        vision_tower: nn.Module,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> torch.Tensor: ...

    @abstractmethod
    def strip_vision_tower(self, model: nn.Module) -> list[str]: ...

    @abstractmethod
    def build_hf_mm_encoder_outputs(
        self,
        image_embeds: torch.Tensor,
        hf_config: Any = None,
    ) -> dict[str, Any]: ...

    def load_frozen_vision_state_dict(self, model_path: str) -> dict[str, torch.Tensor]:
        return _load_prefixed_safetensors(model_path, self._WEIGHT_PREFIXES, strip_prefix=False)


@register_vision_encoder_adapter("qwen2_5_vl", "qwen2_vl")
class Qwen2VLFamilyAdapter(VisionEncoderAdapter):
    _WEIGHT_PREFIXES = ("visual.", "model.visual.")

    def _get_vision_model_cls(self, model_type: str):
        if model_type == "qwen2_5_vl":
            from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
                Qwen2_5_VisionTransformerPretrainedModel,
            )

            return Qwen2_5_VisionTransformerPretrainedModel
        if model_type == "qwen2_vl":
            from transformers.models.qwen2_vl.modeling_qwen2_vl import (
                Qwen2VisionTransformerPretrainedModel,
            )

            return Qwen2VisionTransformerPretrainedModel
        raise ValueError(f"Unexpected model_type={model_type!r} in Qwen2VLFamilyAdapter")

    def load_vision_tower(
        self,
        model_path: str,
        hf_config: Any,
        dtype: torch.dtype,
        device: torch.device | str,
        trust_remote_code: bool = False,
    ) -> nn.Module:
        vision_cls = self._get_vision_model_cls(hf_config.model_type)
        vision_config = copy.deepcopy(hf_config.vision_config)
        vision_config._attn_implementation = "sdpa"

        state_dict = _load_prefixed_safetensors(model_path, self._WEIGHT_PREFIXES, strip_prefix=True)
        vision_tower = vision_cls._from_config(vision_config)
        vision_tower.load_state_dict(state_dict, strict=True, assign=True)
        vision_tower = vision_tower.to(device=device, dtype=dtype)
        vision_tower.eval()
        vision_tower.requires_grad_(False)
        logger.info(
            "Loaded standalone %s vision tower (%d tensors) onto device=%s dtype=%s",
            hf_config.model_type,
            len(state_dict),
            device,
            dtype,
        )
        return vision_tower

    def encode_images(
        self,
        vision_tower: nn.Module,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        param = next(vision_tower.parameters())
        device = param.device
        dtype = param.dtype

        with torch.inference_mode():
            pv = pixel_values.to(device=device, dtype=dtype, non_blocking=True)
            thw = image_grid_thw.to(device=device, dtype=torch.long, non_blocking=True)
            out = vision_tower(pv, grid_thw=thw, return_dict=True)
            if isinstance(out, BaseModelOutputWithPooling):
                embeds = out.pooler_output
            elif isinstance(out, tuple):
                embeds = out[0]
            else:
                embeds = out
            return embeds.detach().to(device="cpu", dtype=dtype).contiguous()

    def strip_vision_tower(self, model: nn.Module) -> list[str]:
        stripped: list[str] = []
        inner = getattr(model, "model", model)
        if getattr(inner, "visual", None) is not None:
            inner.visual = None
            stripped.append("model.visual" if inner is not model else "visual")
        return stripped

    def build_hf_mm_encoder_outputs(
        self,
        image_embeds: torch.Tensor,
        hf_config: Any = None,
    ) -> dict[str, Any]:
        return {
            "image": BaseModelOutputWithPooling(pooler_output=(image_embeds,)),
        }


@register_vision_encoder_adapter("qwen3_vl", "qwen3_vl_moe")
class Qwen3VLFamilyAdapter(VisionEncoderAdapter):
    """Adapter for Qwen3-VL / Qwen3-VL-MoE with DeepStack packed embedding layout."""

    _WEIGHT_PREFIXES = ("visual.", "model.visual.")

    def _get_vision_classes(self, model_type: str):
        if model_type == "qwen3_vl_moe":
            from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import (
                BaseModelOutputWithDeepstackFeatures,
                Qwen3VLMoeVisionModel,
            )

            return Qwen3VLMoeVisionModel, BaseModelOutputWithDeepstackFeatures
        if model_type == "qwen3_vl":
            from transformers.models.qwen3_vl.modeling_qwen3_vl import (
                BaseModelOutputWithDeepstackFeatures,
                Qwen3VLVisionModel,
            )

            return Qwen3VLVisionModel, BaseModelOutputWithDeepstackFeatures
        raise ValueError(f"Unexpected model_type={model_type!r} in Qwen3VLFamilyAdapter")

    def load_vision_tower(
        self,
        model_path: str,
        hf_config: Any,
        dtype: torch.dtype,
        device: torch.device | str,
        trust_remote_code: bool = False,
    ) -> nn.Module:
        vision_cls, _ = self._get_vision_classes(hf_config.model_type)
        vision_config = copy.deepcopy(hf_config.vision_config)
        vision_config._attn_implementation = "sdpa"

        state_dict = _load_prefixed_safetensors(model_path, self._WEIGHT_PREFIXES, strip_prefix=True)
        vision_tower = vision_cls._from_config(vision_config)
        vision_tower.load_state_dict(state_dict, strict=True, assign=True)
        vision_tower = vision_tower.to(device=device, dtype=dtype)
        vision_tower.eval()
        vision_tower.requires_grad_(False)
        logger.info(
            "Loaded standalone %s vision tower (%d tensors, deepstack_levels=%d) onto device=%s dtype=%s",
            hf_config.model_type,
            len(state_dict),
            len(getattr(vision_config, "deepstack_visual_indexes", []) or []),
            device,
            dtype,
        )
        return vision_tower

    def encode_images(
        self,
        vision_tower: nn.Module,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        param = next(vision_tower.parameters())
        device = param.device
        dtype = param.dtype

        with torch.inference_mode():
            pv = pixel_values.to(device=device, dtype=dtype, non_blocking=True)
            thw = image_grid_thw.to(device=device, dtype=torch.long, non_blocking=True)
            out = vision_tower(pv, grid_thw=thw, return_dict=True)
            main_embeds = out.pooler_output
            deepstack_feats = list(getattr(out, "deepstack_features", None) or [])
            packed = torch.cat([main_embeds, *deepstack_feats], dim=-1) if deepstack_feats else main_embeds
            return packed.detach().to(device="cpu", dtype=dtype).contiguous()

    def strip_vision_tower(self, model: nn.Module) -> list[str]:
        stripped: list[str] = []
        inner = getattr(model, "model", model)
        if getattr(inner, "visual", None) is not None:
            inner.visual = None
            stripped.append("model.visual" if inner is not model else "visual")
        return stripped

    def build_hf_mm_encoder_outputs(
        self,
        image_embeds: torch.Tensor,
        hf_config: Any = None,
    ) -> dict[str, Any]:
        model_type = getattr(hf_config, "model_type", "qwen3_vl_moe")
        _, output_cls = self._get_vision_classes(model_type)

        vision_cfg = getattr(hf_config, "vision_config", None) if hf_config is not None else None
        deepstack_indexes = list(getattr(vision_cfg, "deepstack_visual_indexes", []) or [])
        num_levels = len(deepstack_indexes)
        if num_levels > 0:
            visual_dim = getattr(vision_cfg, "out_hidden_size", None)
            if visual_dim is None:
                visual_dim = image_embeds.shape[-1] // (1 + num_levels)
            expected_dim = visual_dim * (1 + num_levels)
            if image_embeds.shape[-1] != expected_dim:
                raise ValueError(
                    f"Expected packed Qwen3-VL image_embeds dim={expected_dim} "
                    f"(visual_dim={visual_dim} * (1 + {num_levels} deepstack levels)), "
                    f"got shape {tuple(image_embeds.shape)}"
                )
            chunks = torch.split(image_embeds, visual_dim, dim=-1)
            main_embeds = chunks[0]
            deepstack_features = [(feat,) for feat in chunks[1:]]
        else:
            main_embeds = image_embeds
            deepstack_features = []

        return {
            "image": output_cls(
                pooler_output=(main_embeds,),
                deepstack_features=deepstack_features,
            )
        }
