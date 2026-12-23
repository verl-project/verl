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

"""Verify local-shard fragments without EP/E-FSDP tensor reconstruction."""

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.placement_types import _StridedShard

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "verl" / "utils"))
from expert_weight_shards import (  # noqa: E402
    copy_fragment_to_fused_expert,
    fragment_from_wire,
    iter_expert_weight_fragments,
)


def make_parameter(full, mesh, dimension):
    efsdp_rank, ep_rank = mesh.get_coordinate()
    if dimension == 1:
        experts = full.shape[0] // mesh["ep"].size()
        rows = full.shape[1] // mesh["efsdp"].size()
        expert_start = ep_rank * experts
        row_start = efsdp_rank * rows
        local = full[expert_start : expert_start + experts, row_start : row_start + rows].clone()
        return DTensor.from_local(
            local, mesh, (Shard(1), Shard(0)), run_check=False, shape=full.shape, stride=full.stride()
        )
    ep_size = mesh["ep"].size()
    efsdp_size = mesh["efsdp"].size()
    count = full.shape[0] // ep_size // efsdp_size
    start = ep_rank * (full.shape[0] // ep_size)
    start += efsdp_rank * count
    return DTensor.from_local(
        full[start : start + count].clone(),
        mesh,
        (_StridedShard(0, split_factor=ep_size), Shard(0)),
        run_check=False,
        shape=full.shape,
        stride=full.stride(),
    )


def exercise(full, parameter, projection, rank, chunk_bytes):
    owned = [expert for expert in range(full.shape[0]) if expert % 2 == rank % 2]
    mapping = {expert: index for index, expert in enumerate(owned)}
    receivers = []
    intermediate, hidden = 4, 8
    for tp_size in (1, 2, 4):
        for transposed in (False, True):
            for dtype in (torch.float32, torch.bfloat16):
                part = intermediate // tp_size
                shape = (2 * part, hidden) if projection == "gate_up_proj" else (hidden, part)
                if transposed:
                    shape = tuple(reversed(shape))
                storage = torch.full((len(owned), *shape), float("nan"), dtype=dtype)
                receivers.append((storage, storage.data_ptr(), tp_size, transposed))
    keys = set()
    copied = [0] * len(receivers)
    count = 0
    name = "model.layers.0.mlp.experts." + projection
    with (
        patch.object(DTensor, "full_tensor", side_effect=AssertionError("full_tensor is forbidden")),
        patch.object(DTensor, "redistribute", side_effect=AssertionError("redistribute is forbidden")),
        patch.object(dist, "all_gather_into_tensor", side_effect=AssertionError("tensor gather is forbidden")),
    ):
        for fragment in iter_expert_weight_fragments(
            name, parameter, device=torch.device("cpu"), max_chunk_bytes=chunk_bytes
        ):
            assert fragment.data.untyped_storage().nbytes() <= chunk_bytes
            assert fragment.wire_key not in keys
            keys.add(fragment.wire_key)
            # Round-trip the protocol metadata. Each destination immediately
            # copies the view; no complete HF expert matrix is assembled.
            metadata = json.loads(json.dumps(fragment.wire_metadata()))
            fragment = fragment_from_wire(metadata, fragment.data)
            expert = int(fragment.name.split(".experts.")[1].split(".")[0])
            for index, (storage, _, tp_size, transposed) in enumerate(receivers):
                copied[index] += copy_fragment_to_fused_expert(
                    fragment,
                    storage,
                    local_expert_id=mapping.get(expert, -1),
                    tp_rank=rank % tp_size,
                    tp_size=tp_size,
                    transposed=transposed,
                )
            count += 1
    assert count > 0
    for index, (storage, pointer, tp_size, transposed) in enumerate(receivers):
        part = intermediate // tp_size
        first = (rank % tp_size) * part
        if projection == "gate_up_proj":
            reference = torch.cat(
                (full[owned, first : first + part], full[owned, intermediate + first : intermediate + first + part]),
                dim=1,
            )
        else:
            reference = full[owned, :, first : first + part]
        if transposed:
            reference = reference.transpose(1, 2)
        assert copied[index] == storage.numel(), (rank, projection, copied[index], storage.numel())
        expected = reference.to(storage.dtype)
        assert torch.equal(storage, expected), (
            rank,
            projection,
            tp_size,
            transposed,
            parameter.placements,
            full.dtype,
            parameter.device_mesh.mesh.tolist(),
            chunk_bytes,
            storage.flatten()[:32].tolist(),
            expected.flatten()[:32].tolist(),
        )
        assert storage.data_ptr() == pointer


def worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=4)
    passed = 0
    for shuffled in (False, True):
        ranks = torch.tensor([2, 0, 3, 1] if shuffled else [0, 1, 2, 3])
        for efsdp_size in (1, 2, 4):
            mesh = DeviceMesh("cpu", ranks.reshape(efsdp_size, 4 // efsdp_size), mesh_dim_names=("efsdp", "ep"))
            for dimension in (1, 0):
                for revision in (0, 1):
                    for projection, shape in (("gate_up_proj", (8, 8, 8)), ("down_proj", (8, 8, 4))):
                        for dtype in (torch.float32, torch.bfloat16):
                            values = torch.arange(torch.tensor(shape).prod().item()).view(shape)
                            full = (values + revision * 1000).to(dtype)
                            parameter = make_parameter(full, mesh, dimension)
                            for chunk_bytes in (16, 64):
                                exercise(full, parameter, projection, rank, chunk_bytes)
                                passed += 1
    # A rank-local bad setting must fail all peers before tensor broadcasts.
    try:
        list(
            iter_expert_weight_fragments(
                "model.layers.0.mlp.experts.down_proj",
                parameter,
                device=torch.device("cpu"),
                max_chunk_bytes=0 if rank == 0 else 16,
            )
        )
    except ValueError as error:
        assert "Invalid expert shard" in str(error)
    else:
        raise AssertionError("Expected collective validation failure")
    dist.barrier()
    if rank == 0:
        print(
            f"PASS: {passed} cases on all 4 CPU ranks; E-FSDP=1/2/4; TP=1/2/4; "
            "FP32/BF16; ND/transposed; shuffled ranks; bounded fragments; "
            "full_tensor/redistribute/tensor-gather forbidden; collective failure checked."
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="verl-expert-fragments-", dir="/tmp") as directory:
        mp.start_processes(worker, args=(str(Path(directory) / "rendezvous"),), nprocs=4, start_method="fork")
