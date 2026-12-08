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

"""Bounded fragment protocol for packed, unquantized Turbo experts.

Export never reconstructs an EP/E-FSDP tensor. Consumers must copy each yielded
fragment before advancing; its data aliases a reusable communication buffer.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from math import prod

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.distributed.tensor.placement_types import _StridedShard


@dataclass(frozen=True)
class ExpertWeightFragment:
    """A rectangle in one HF expert matrix, valid until the next iterator step."""

    name: str
    full_shape: tuple[int, int]
    offsets: tuple[int, int]
    source_rank: int
    data: torch.Tensor

    def wire_metadata(self) -> dict:
        """Return tensor-free metadata for an internal, trusted weight-sync link."""
        return {
            "format": "expert_fragment_v1",
            "name": self.name,
            "full_shape": self.full_shape,
            "offsets": self.offsets,
            "source_rank": self.source_rank,
            "shape": tuple(self.data.shape),
            "dtype": str(self.data.dtype),
        }

    @property
    def wire_key(self) -> str:
        """Return a unique bucket key so fragments do not overwrite one another."""
        row, column = self.offsets
        return f"{self.name}#expert_fragment_v1:{self.source_rank}:{row}:{column}"


def fragment_from_wire(metadata: dict, data: torch.Tensor) -> ExpertWeightFragment:
    """Decode fragment metadata, checking the received tensor's shape and dtype."""
    if metadata["format"] != "expert_fragment_v1":
        raise ValueError("Unsupported expert fragment format")
    if tuple(data.shape) != tuple(metadata["shape"]) or str(data.dtype) != metadata["dtype"]:
        raise ValueError("Expert fragment payload does not match metadata")
    return ExpertWeightFragment(
        metadata["name"], tuple(metadata["full_shape"]), tuple(metadata["offsets"]), metadata["source_rank"], data
    )


def _local_descriptor(name, parameter, max_chunk_bytes):
    if not isinstance(max_chunk_bytes, int):
        raise ValueError("max_chunk_bytes must be an integer")
    if not isinstance(parameter, DTensor) or parameter.ndim != 3:
        raise ValueError("Expected a packed 3-D expert DTensor")
    if parameter.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Only FP32 and BF16 expert payloads are supported")
    suffix = name.rsplit(".", 1)[-1]
    if suffix not in ("gate_up_proj", "down_proj") or not name.endswith(".mlp.experts." + suffix):
        raise ValueError("Expected an HF packed gate/up or down expert parameter")
    mesh = parameter.device_mesh
    ep_axis = mesh.mesh_dim_names.index("ep")
    if type(parameter.placements[ep_axis]) is not Shard or parameter.placements[ep_axis].dim != 0:
        raise ValueError("Expected EP Shard(0)")
    for axis, placement in enumerate(parameter.placements):
        if axis == ep_axis:
            continue
        if isinstance(placement, Replicate) and mesh.size(axis) == 1:
            continue
        if type(placement) is Shard and placement.dim == 1:
            continue
        if (
            isinstance(placement, _StridedShard)
            and placement.dim == 0
            and axis < ep_axis
            and placement.split_factor == mesh.size(ep_axis)
        ):
            continue
        raise ValueError(f"Unsupported E-FSDP placement: {placement}")
    local_shape, offsets = compute_local_shape_and_global_offset(parameter.shape, mesh, parameter.placements)
    if tuple(parameter.to_local().shape) != tuple(local_shape):
        raise ValueError("Padded or inconsistent local shard shape")
    if suffix == "gate_up_proj" and parameter.shape[1] % 2:
        raise ValueError("gate_up_proj must contain equal gate and up halves")
    if max_chunk_bytes < parameter.element_size():
        raise ValueError("max_chunk_bytes must fit at least one element")
    return {
        "name": name,
        "full_shape": tuple(parameter.shape),
        "shape": tuple(local_shape),
        "offsets": tuple(offsets),
        "dtype": str(parameter.dtype),
        "mesh_ranks": sorted(mesh.mesh.flatten().tolist()),
        "max_chunk_bytes": max_chunk_bytes,
    }


def _check_descriptors(descriptors, group_ranks):
    failures = [item["error"] for item in descriptors if "error" in item]
    if failures:
        raise ValueError("Invalid expert shard on at least one rank: " + "; ".join(failures))
    first = descriptors[0]
    for item in descriptors:
        for key in ("name", "full_shape", "dtype", "max_chunk_bytes"):
            if item[key] != first[key]:
                raise ValueError(f"Rank disagreement for {key}")
        if item["mesh_ranks"] != sorted(group_ranks):
            raise ValueError("The broadcast group must exactly cover the parameter mesh")
        bounds = zip(item["offsets"], item["shape"], first["full_shape"], strict=True)
        if any(o < 0 or s < 0 or o + s > f for o, s, f in bounds):
            raise ValueError("Invalid local shard bounds")
    if sum(prod(item["shape"]) for item in descriptors) != prod(first["full_shape"]):
        raise ValueError("Shard volume does not cover the packed parameter exactly")
    for index, left in enumerate(descriptors):
        for right in descriptors[index + 1 :]:
            overlap = all(
                max(a, b) < min(a + x, b + y)
                for a, x, b, y in zip(left["offsets"], left["shape"], right["offsets"], right["shape"], strict=True)
            )
            if overlap:
                raise ValueError("Overlapping/replicated expert shards are not supported")


def _wait_device(device):
    if device.type != "cpu":
        torch.accelerator.synchronize()


@torch.no_grad()
def iter_expert_weight_fragments(
    name: str,
    parameter: DTensor,
    *,
    device: torch.device | str | int,
    group=None,
    metadata_group=None,
    max_chunk_bytes: int = 4 << 20,
) -> Iterator[ExpertWeightFragment]:
    """Broadcast bounded rectangles directly from EP/E-FSDP local shards.

    Every group rank must call in the same parameter order. Metadata is gathered
    once; only a fixed-size tensor buffer is allocated. ``metadata_group`` may
    be a Gloo group with exactly the payload group's rank order. EDP replication and
    unsupported placements are rejected collectively before payload broadcasts.
    The accelerator's current device must match ``device``. No full parameter
    or complete per-expert matrix is allocated by this iterator.
    """
    if isinstance(device, int):
        device = torch.device(parameter.device_mesh.device_type, device)
    else:
        device = torch.device(device)
    try:
        descriptor = _local_descriptor(name, parameter, max_chunk_bytes)
    except (ValueError, RuntimeError, AttributeError) as error:
        descriptor = {"error": str(error)}
    group_ranks = dist.get_process_group_ranks(group or dist.group.WORLD)
    control_group = metadata_group if metadata_group is not None else group
    control_ranks = dist.get_process_group_ranks(control_group or dist.group.WORLD)
    if control_ranks != group_ranks:
        raise ValueError("Metadata and payload groups must have identical rank order")
    descriptors = [None] * len(group_ranks)
    dist.all_gather_object(descriptors, descriptor, group=control_group)
    _check_descriptors(descriptors, group_ranks)
    local = parameter.to_local().detach()
    capacity = max_chunk_bytes // local.element_size()
    buffer = torch.empty(capacity, dtype=local.dtype, device=device)
    base, packed_projection = name.rsplit(".", 1)
    _, rows, columns = parameter.shape
    projections = (
        (("gate_proj", 0, rows // 2), ("up_proj", rows // 2, rows))
        if packed_projection == "gate_up_proj"
        else (("down_proj", 0, rows),)
    )
    for source_rank, spec in zip(group_ranks, descriptors, strict=True):
        expert_start, row_start, column_start = spec["offsets"]
        experts, local_rows, local_columns = spec["shape"]
        for local_expert in range(experts):
            for projection, begin, end in projections:
                first_row, last_row = max(begin, row_start), min(end, row_start + local_rows)
                if not local_columns or first_row >= last_row:
                    continue
                column_step = min(local_columns, capacity)
                row_step = max(1, capacity // column_step)
                for row in range(first_row, last_row, row_step):
                    height = min(row_step, last_row - row)
                    for column in range(0, local_columns, column_step):
                        width = min(column_step, local_columns - column)
                        payload = buffer[: height * width].view(height, width)
                        if dist.get_rank() == source_rank:
                            source = local[
                                local_expert, row - row_start : row - row_start + height, column : column + width
                            ]
                            payload.copy_(source)
                        _wait_device(device)
                        dist.broadcast(payload, src=source_rank, group=group)
                        _wait_device(device)
                        yield ExpertWeightFragment(
                            f"{base}.{expert_start + local_expert}.{projection}.weight",
                            (end - begin, columns),
                            (row - begin, column_start + column),
                            source_rank,
                            payload,
                        )
                        _wait_device(device)


@torch.no_grad()
def copy_fragment_to_view(fragment: ExpertWeightFragment, destination: torch.Tensor, origin: tuple[int, int]) -> int:
    """Copy the fragment's intersection into an existing logical HF/TP view.

    ``origin`` is the view's top-left coordinate in the full HF matrix. The
    destination can be a transpose view of resident Ascend storage. Returns the
    number of elements copied; no full matrix or replacement storage is created.
    """
    if destination.ndim != 2 or fragment.data.ndim != 2:
        raise ValueError("Expected 2-D fragment and destination")
    for start, size, full in zip(fragment.offsets, fragment.data.shape, fragment.full_shape, strict=True):
        if start < 0 or start + size > full:
            raise ValueError("Fragment lies outside the HF matrix")
    for start, size, full in zip(origin, destination.shape, fragment.full_shape, strict=True):
        if start < 0 or start + size > full:
            raise ValueError("Destination must be an unpadded logical HF view")
    starts = tuple(max(a, b) for a, b in zip(fragment.offsets, origin, strict=True))
    ends = tuple(
        min(a + x, b + y)
        for a, x, b, y in zip(fragment.offsets, fragment.data.shape, origin, destination.shape, strict=True)
    )
    if any(a >= b for a, b in zip(starts, ends, strict=True)):
        return 0
    source_slices = tuple(slice(a - o, b - o) for a, b, o in zip(starts, ends, fragment.offsets, strict=True))
    target_slices = tuple(slice(a - o, b - o) for a, b, o in zip(starts, ends, origin, strict=True))
    destination[target_slices].copy_(fragment.data[source_slices])
    return prod(b - a for a, b in zip(starts, ends, strict=True))


def copy_fragment_to_fused_expert(
    fragment: ExpertWeightFragment,
    parameter: torch.Tensor,
    *,
    local_expert_id: int,
    tp_rank: int,
    tp_size: int,
    transposed: bool,
) -> int:
    """Load a rectangle into resident unquantized, unpadded w13/w2 storage.

    The caller owns global-to-local EP mapping and passes w13 for gate/up, w2
    for down. Quantized/NZ/interleaved/redundant expert layouts need a separate
    validated adapter. Returns zero for an expert not owned by this rank.
    """
    if local_expert_id == -1:
        return 0
    if tp_size < 1 or not 0 <= tp_rank < tp_size or not 0 <= local_expert_id < parameter.shape[0]:
        raise ValueError("Invalid TP or local expert rank")
    projection = fragment.name.rsplit(".", 2)[-2]
    full_rows, full_columns = fragment.full_shape
    storage = parameter[local_expert_id]
    logical = storage.transpose(0, 1) if transposed else storage
    if projection in ("gate_proj", "up_proj"):
        if full_rows % tp_size:
            raise ValueError("Intermediate size must divide TP size")
        part = full_rows // tp_size
        if tuple(logical.shape) != (2 * part, full_columns):
            raise ValueError("Expected unpadded fused w13 shape")
        offset = 0 if projection == "gate_proj" else part
        view, origin = logical[offset : offset + part], (tp_rank * part, 0)
    elif projection == "down_proj":
        if full_columns % tp_size:
            raise ValueError("Intermediate size must divide TP size")
        part = full_columns // tp_size
        if tuple(logical.shape) != (full_rows, part):
            raise ValueError("Expected unpadded w2 shape")
        view, origin = logical, (0, tp_rank * part)
    else:
        raise ValueError("Unsupported expert projection")
    return copy_fragment_to_view(fragment, view, origin)
