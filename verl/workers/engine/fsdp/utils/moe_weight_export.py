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

import math
from collections import defaultdict

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard

from verl.workers.engine.spec import ShardSpec, derive_dtensor_placement

from .fsdp_utils import should_unfuse_moe_param, unfuse_moe_params


def materialize_rollout_params(params, device, model_type):
    """Unpack sharded experts before full_tensor() can gather the entire layer."""
    for name, param in params.items():
        if isinstance(param, DTensor):
            if (
                should_unfuse_moe_param(name, param, model_type)
                and any(isinstance(p, Shard | _StridedShard) for p in param.placements)
                and all(isinstance(p, Shard | _StridedShard | Replicate) for p in param.placements)
            ):
                yield from stream_expert_weights(name, param, device)
                continue
            param = param.to(device, non_blocking=True).full_tensor()
        yield from unfuse_moe_params([(name, param)], model_type)


def _expert_ranges(local, place, group, device):
    """Group row/column blocks by global expert interval, independent of mesh rank order."""
    ranks = dist.get_process_group_ranks(group)
    # Report malformed shards collectively so no peer starts a broadcast alone.
    invalid = tuple(local.shape) != place.local_shape
    info = torch.tensor([*place.global_offset, *place.local_shape, int(invalid)], device=device, dtype=torch.int64)
    gathered = info.new_empty(len(ranks) * info.numel())
    dist.all_gather_into_tensor(gathered, info, group=group)

    ranges = defaultdict(list)
    blocks = gathered.view(len(ranks), -1).tolist()
    for src, (first, row, col, count, rows, cols, invalid) in zip(ranks, blocks, strict=True):
        if invalid:
            raise ValueError("Unexpected local expert shard shape")
        if count:
            ranges[first, count].append((src, row, col, rows, cols))
    return sorted(ranges.items())


@torch.no_grad()
def stream_expert_weights(name, param, device, max_chunk_bytes=None):
    """Broadcast one expert range at a time. An optional byte target always permits one expert."""
    if name.endswith(".gate_up_proj") and param.shape[1] % 2:
        raise ValueError(f"Invalid packed expert parameter {name}: {param.shape}")
    num_experts = param.shape[0]
    limit = num_experts
    if max_chunk_bytes is not None:
        expert_bytes = math.prod(param.shape[1:]) * param.element_size()
        if not expert_bytes or max_chunk_bytes <= 0:
            raise ValueError("Expert size and chunk target must be positive")
        limit = max(1, max_chunk_bytes // expert_bytes)
    place, _, group = derive_dtensor_placement(ShardSpec.from_param(param))
    local = param.to_local() if isinstance(param, DTensor) else param
    if group is None or dist.get_world_size(group) == 1:
        # Already local: no reconstruction or whole-layer staging for CPU offload.
        for idx in range(num_experts):
            yield from unfuse_moe_params([(name, local[idx : idx + 1].to(device))], expert_start=idx)
        return
    assert not isinstance(place, int)

    rank = dist.get_rank()
    for (first, count), sources in _expert_ranges(local, place, group, device):
        # With only row/column sharding every peer holds part of *every* expert.
        # Split that single range so the output is roughly one local shard in size.
        batch_size = math.ceil(count / len(sources)) if count == num_experts else count
        batch_size = min(batch_size, limit)
        for offset in range(0, count, batch_size):
            size = min(batch_size, count - offset)
            # A consumer may still hold views of the previous batch.
            batch = torch.empty((size, *param.shape[1:]), device=device, dtype=param.dtype)
            for src, row, col, rows, cols in sources:
                if not rows or not cols:
                    continue
                view = batch[:, row : row + rows, col : col + cols]
                piece = view if view.is_contiguous() else batch.new_empty(view.shape)
                if rank == src:
                    piece.copy_(local[offset : offset + size])
                dist.broadcast(piece, src=src, group=group)
                if piece is not view:
                    view.copy_(piece)
                del piece, view
            yield from unfuse_moe_params([(name, batch)], expert_start=first + offset)
            del batch
