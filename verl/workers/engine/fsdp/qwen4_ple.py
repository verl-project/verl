# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

"""Stream the live Qwen4 PLE embedding under its checkpoint shard names."""

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch.distributed.tensor import DTensor, Shard


@lru_cache(maxsize=16)
def checkpoint_parts(model_dir, name, rows, width, expected_parts=None):
    """Return the HF shard layout, or None for a direct weight. Never read tensor data."""
    root = Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        weights = json.loads(index_path.read_text())["weight_map"]
    else:
        candidates = list(root.glob("*.safetensors"))
        if len(candidates) != 1:
            raise ValueError(f"Expected a safetensors index or a single weights file in {root}")
        with safe_open(candidates[0], framework="pt", device="cpu") as checkpoint:
            weights = dict.fromkeys(checkpoint.keys(), candidates[0].name)
    prefix = name.removesuffix(".weight") + ".shard_"
    files = defaultdict(list)
    for key, filename in weights.items():
        if key.startswith(prefix) and key.endswith(".weight"):
            index = key[len(prefix) : -len(".weight")]
            if not index.isdecimal():
                raise ValueError(f"Invalid Qwen4 PLE shard name {key}")
            files[filename].append((int(index), key))

    if name in weights:
        if files:
            raise ValueError(f"Mixed direct and sharded Qwen4 PLE weights for {name}")
        return None

    parts = []
    for filename, keys in files.items():
        with safe_open(root / filename, framework="pt", device="cpu") as checkpoint:
            for index, key in keys:
                header = checkpoint.get_slice(key)
                parts.append((index, key, tuple(header.get_shape()), header.get_dtype()))
    parts.sort()
    if not parts:
        raise ValueError(f"Missing Qwen4 PLE checkpoint shards for {name} in {root}")
    if expected_parts is not None and len(parts) != expected_parts:
        raise ValueError(f"Expected {expected_parts} Qwen4 PLE shards for {name}, found {len(parts)}")
    rows_per_part = (rows + len(parts) - 1) // len(parts)
    layout = []
    for expected, (index, key, shape, dtype) in enumerate(parts):
        start = expected * rows_per_part
        size = min(rows_per_part, rows - start)
        if index != expected or shape != (size, width) or size <= 0 or dtype != "BF16":
            raise ValueError(f"Invalid Qwen4 PLE checkpoint shard {key}: shape={shape}, dtype={dtype}")
        layout.append((key, start, size))
    return tuple(layout)


def iter_ple_shards(name, param, parts, device):
    """Broadcast only the actor rows needed for one vLLM checkpoint shard at a time."""
    rows, width = param.shape
    group = None
    rank = 0
    world = 1
    local = param
    if isinstance(param, DTensor):
        axes = [i for i, p in enumerate(param.placements) if not p.is_replicate()]
        if axes:
            placement = param.placements[axes[0]]
            if len(axes) != 1 or type(placement) is not Shard or placement.dim != 0:
                raise ValueError(f"Unsupported Qwen4 PLE placements for {name}: {param.placements}")
            group = param.device_mesh.get_group(axes[0])
            rank, world = dist.get_rank(group), dist.get_world_size(group)
        local = param.to_local()
    local = local.detach()
    rank_rows = (rows + world - 1) // world
    expected_rows = max(0, min(rank_rows, rows - rank * rank_rows))
    if tuple(local.shape) != (expected_rows, width):
        raise ValueError(f"Unexpected Qwen4 PLE local shape on rank {rank}: {local.shape}")

    for key, start, size in parts:
        stop = start + size
        chunk = torch.empty((size, width), dtype=torch.bfloat16, device=device)
        for owner in range(start // rank_rows, (stop - 1) // rank_rows + 1):
            base = owner * rank_rows
            left, right = max(start, base), min(stop, base + rank_rows)
            target = chunk.narrow(0, left - start, right - left)
            if rank == owner:
                target.copy_(local.narrow(0, left - base, right - left))
            if world > 1:
                dist.broadcast(target, src=dist.get_global_rank(group, owner), group=group)
        yield key, chunk


def restore_ple_device(model: torch.nn.Module) -> None:
    """Restore non-FSDP PLE shards to their VP mesh after whole-model CPU offload."""
    for name, embedding in model.named_modules():
        if not name.endswith(".ple.ple_embedding.ngram_embedding"):
            continue
        weight = embedding.weight
        # DTensor.to_local() sends gradients to the mesh device, even for a CPU shard.
        if isinstance(weight, DTensor) and weight.device.type != weight.device_mesh.device_type:
            embedding.to(weight.device_mesh.device_type)


@torch.no_grad()
def load_state_dict_with_sharded_ple(model, full_state, *, options, chunk_bytes=64 * 1024**2):
    """Load ordinary weights normally and stream PLE into existing row shards.

    Rank 0 retains the full CPU PLE source. Only one bounded chunk is staged on
    the collective device at a time, in the destination parameter dtype.
    Supports one Shard(0) mesh axis, optionally with replicated axes.
    """
    from dataclasses import replace

    from torch.distributed.checkpoint.state_dict import set_model_state_dict

    # Read live parameters without detach: Ascend DTensors moved from CPU to
    # NPU can fail in detach() while reconstructing their storage wrapper.
    # This loader already runs under no_grad; no autograd graph is retained.
    state = model.state_dict(keep_vars=True)
    names = sorted(name for name in state if name.endswith(".ple.ple_embedding.ngram_embedding.weight"))
    plans = {}
    error = None
    try:
        if not names:
            raise ValueError("No Qwen4 PLE weights found for sharded initialization")
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        if not options.full_state_dict or not options.broadcast_from_rank0:
            raise ValueError("PLE initialization requires full_state_dict and broadcast_from_rank0")
        if dist.get_rank() == 0:
            missing = set(state) - set(full_state)
            unexpected = set(full_state) - set(state)
            if missing or unexpected:
                raise ValueError(f"State dict mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
        for name in names:
            param = state[name]
            if not isinstance(param, DTensor) or param.ndim != 2:
                raise ValueError(f"{name} must be a row-sharded 2D DTensor")
            axes = [i for i, placement in enumerate(param.placements) if not placement.is_replicate()]
            if len(axes) != 1 or type(param.placements[axes[0]]) is not Shard:
                raise ValueError(f"Unsupported PLE placements for {name}: {param.placements}")
            axis = axes[0]
            if param.placements[axis].dim != 0:
                raise ValueError(f"{name} must be sharded along rows")
            coordinate = param.device_mesh.get_coordinate()
            if coordinate is None:
                raise ValueError(f"Current rank is not in the PLE mesh for {name}")
            rows, width = param.shape
            world = param.device_mesh.size(axis)
            rank_rows = (rows + world - 1) // world
            start = min(rows, coordinate[axis] * rank_rows)
            stop = min(rows, start + rank_rows)
            local = param.to_local()
            if local.is_meta or tuple(local.shape) != (stop - start, width):
                raise ValueError(f"Invalid local PLE shard for {name}: {local.shape}")
            row_bytes = width * param.element_size()
            if chunk_bytes < row_bytes:
                raise ValueError(f"chunk_bytes cannot hold one row of {name}")
            if dist.get_rank() == 0:
                source = full_state.get(name)
                if (
                    not isinstance(source, torch.Tensor)
                    or source.is_meta
                    or source.device.type != "cpu"
                    or tuple(source.shape) != tuple(param.shape)
                ):
                    raise ValueError(f"Rank 0 requires a full CPU source for {name}")
            plans[name] = (start, stop, chunk_bytes // row_bytes, local.device)
    except ValueError as exc:
        error = str(exc)
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    if any(errors):
        raise ValueError(f"Invalid sharded PLE initialization: {errors}")

    # Keep ordinary keys strict: only the explicitly streamed PLE keys may be missing.
    regular_state = {name: value for name, value in full_state.items() if name not in plans}
    result = set_model_state_dict(model, regular_state, options=replace(options, strict=False))
    missing = set(result.missing_keys) - set(names)
    if missing or result.unexpected_keys:
        raise RuntimeError(f"State dict mismatch: missing={sorted(missing)}, unexpected={result.unexpected_keys}")

    # set_model_state_dict may replace storage; obtain the actual destination again.
    state = model.state_dict(keep_vars=True)
    for name in names:
        param = state[name]
        local = param.to_local()
        start, stop, chunk_rows, device = plans[name]
        rows, width = param.shape
        for offset in range(0, rows, chunk_rows):
            size = min(chunk_rows, rows - offset)
            chunk = torch.empty((size, width), dtype=param.dtype, device=device)
            if dist.get_rank() == 0:
                chunk.copy_(full_state[name].narrow(0, offset, size))
            dist.broadcast(chunk, src=0)
            left, right = max(start, offset), min(stop, offset + size)
            if left < right:
                local.narrow(0, left - start, right - left).copy_(chunk.narrow(0, left - offset, right - left))
            del chunk
    return result
