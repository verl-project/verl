# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Read Hugging Face safetensors into the final FSDP2 parameter layout."""

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from .fsdp_utils import meta_device_init


def _physical_state(module):
    """Collect physical FSDP2 state, including persistent buffers and tied aliases."""
    params = dict(module.named_parameters(remove_duplicate=False))
    for prefix, child in module.named_modules(remove_duplicate=False):
        for name, buffer in child._buffers.items():
            if buffer is not None and name not in child._non_persistent_buffers_set:
                params[f"{prefix}.{name}" if prefix else name] = buffer
    return params


def build_meta_model(auto_class, config, dtype):
    """Construct the model without allocating full parameters on any rank."""
    with torch.random.fork_rng(devices=[]), meta_device_init():
        if hasattr(auto_class, "from_config"):
            model = auto_class.from_config(config.hf_config, dtype=dtype, trust_remote_code=config.trust_remote_code)
        else:
            # FSDP-Turbo can supply a concrete PreTrainedModel instead of an AutoModel.
            model = auto_class._from_config(config.hf_config, dtype=dtype)
    model.tie_weights()
    model.eval()
    if callable(getattr(model, "get_hf_weight_slice_loader", None)):
        return model

    from transformers.conversion_mapping import get_model_conversion_mapping

    # Even a same-name HF conversion can transpose a weight.
    rules = get_model_conversion_mapping(model)
    for name in _physical_state(model):
        if any(rule.rename_source_key(name)[1] is not None for rule in rules):
            raise ValueError(f"HF conversion for {name} requires get_hf_weight_slice_loader for sharded loading")
    return model


def _weight_map(directory):
    # Match from_pretrained when both the single file and a shard index exist.
    single = directory / "model.safetensors"
    if single.is_file():
        with safe_open(single, framework="pt") as handle:
            return dict.fromkeys(handle.keys(), single.name)
    index = directory / "model.safetensors.index.json"
    weights = json.loads(index.read_text())["weight_map"]
    if not weights or any(Path(f).is_absolute() or ".." in Path(f).parts for f in weights.values()):
        raise ValueError(f"Invalid weight map in {index}")
    return weights


@torch.no_grad()
def load_hf_checkpoint(model, path, *, device, cpu_offload):
    """Materialize final shards and fill them in-place before building the optimizer."""
    directory = Path(path)
    weight_map = _weight_map(directory)
    get_loader = getattr(model, "get_hf_weight_slice_loader", None)
    convert = get_loader(weight_map.keys()) if get_loader else None

    # Preserve tied parameters across meta materialization. FSDP's _apply
    # refreshes its own references and padding for the materialized shards.
    aliases = defaultdict(list)
    state = _physical_state(model)
    if convert is None and (unexpected := weight_map.keys() - state.keys()):
        raise ValueError(f"Unexpected checkpoint tensor: {min(unexpected)}")
    for name, value in state.items():
        aliases[id(value)].append(name)
    buffers = set()
    for name, buffer in model.named_buffers():
        if buffer.is_meta and name not in state:
            raise ValueError(f"Nonpersistent buffer {name} must be initialized by the model")
        buffers.add(id(buffer))
    param_device = "cpu" if cpu_offload else device

    def materialize(tensor):
        target = device if id(tensor) in buffers else param_device
        return torch.empty_like(tensor, device=target) if tensor.is_meta else tensor.to(target)

    model._apply(materialize)

    @lru_cache(maxsize=8)
    def open_file(filename):
        return safe_open(directory / filename, framework="pt", device="cpu")

    def source(name):
        return open_file(weight_map[name]).get_slice(name)

    state = _physical_state(model)
    if torch.distributed.is_initialized():
        # Nonpersistent buffers are initialized by the constructor on each rank.
        for name, buffer in sorted(model.named_buffers()):
            if name not in state and not isinstance(buffer, DTensor):
                torch.distributed.broadcast(buffer, src=0)

    for names in aliases.values():
        supplied = [n for n in names if n in weight_map]
        if len(supplied) > 1:
            raise ValueError(f"Multiple checkpoint tensors for tied weights: {supplied}")
        name = supplied[0] if supplied else names[0]
        tensor = state[names[0]]
        for other in names[1:]:
            if state[other] is not tensor:
                parent, _, attr = other.rpartition(".")
                setattr(model.get_submodule(parent), attr, tensor)
        if isinstance(tensor, DTensor):
            local = tensor.to_local()
            shape, offset = compute_local_shape_and_global_offset(tensor.shape, tensor.device_mesh, tensor.placements)
            if tuple(local.shape) != tuple(shape):
                raise ValueError(f"Unexpected local shard shape for {name}: {local.shape} vs {shape}")
        else:
            local, offset = tensor, (0,) * tensor.ndim
        if convert and convert(name, tensor.shape, offset, local, source):
            continue
        accessor = source(name)
        if tuple(accessor.get_shape()) != tuple(tensor.shape):
            raise ValueError(f"Checkpoint shape mismatch for {name}: {accessor.get_shape()} vs {tensor.shape}")
        indices = tuple(slice(o, o + n) for o, n in zip(offset, local.shape, strict=True))
        local.copy_(accessor[indices])
