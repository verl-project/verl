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

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Replicate, Shard

from verl.model_merger.base_model_merger import ModelMergerConfig
from verl.model_merger.fsdp_model_merger import FSDPModelMerger

_MESHES = {
    "fsdp": ((2,), ("fsdp",)),
    "dp_shard": ((2,), ("dp_shard",)),
    "ddp_fsdp": ((1, 2), ("ddp", "fsdp")),
}


def _shard_configuration(mesh_dim_names):
    # _calculate_shard_configuration is a pure function of (mesh, mesh_dim_names);
    # bypass __init__ so no checkpoint directory is needed.
    merger = FSDPModelMerger.__new__(FSDPModelMerger)
    return merger._calculate_shard_configuration(np.arange(8, dtype=np.int64), mesh_dim_names)


@pytest.mark.parametrize("mesh_dim_names", [("fsdp",), ("dp_shard",)])
def test_one_dimensional_full_shard_mesh_is_accepted(mesh_dim_names):
    """VeOmni's FSDP2 engine names its single shard dim ``dp_shard``; it is the
    same 1-D full-shard layout the merger already accepts as ``fsdp``."""
    total_shards, mesh_shape = _shard_configuration(mesh_dim_names)
    assert total_shards == 8
    assert mesh_shape == (8,)


def test_unknown_mesh_dim_names_are_still_rejected():
    with pytest.raises(AssertionError, match="Unsupported mesh_dim_names"):
        _shard_configuration(("dp_shard", "tp"))


def test_hybrid_mesh_counts_only_the_shard_dimension():
    merger = FSDPModelMerger.__new__(FSDPModelMerger)
    mesh = torch.arange(6).reshape(2, 3)
    assert merger._calculate_shard_configuration(mesh, ("ddp", "fsdp")) == (3, (3,))


def _write_mixed_checkpoints(rank, root):
    def save(name, state):
        path = root / name
        path.mkdir(exist_ok=True)
        if rank == 0:
            (path / "fsdp_config.json").write_text('{"world_size": 2}', encoding="utf-8")
        torch.save(state, path / f"model_world_size_2_rank_{rank}.pt")

    dist.init_process_group("gloo", init_method=(root / "rdzv").as_uri(), rank=rank, world_size=2)
    try:
        # Create the same groups in the same order on both ranks.
        local_mesh = [DeviceMesh("cpu", [i], mesh_dim_names=("fsdp",)) for i in range(2)][rank]
        replica = DTensor.from_local(torch.ones(2), local_mesh, [Replicate()])
        for layout, (shape, names) in _MESHES.items():
            mesh = init_device_mesh("cpu", shape, mesh_dim_names=names)
            # BatchNorm's replicated buffers sort before the sharded linear weight.
            model = torch.nn.Sequential(torch.nn.BatchNorm1d(2, affine=False), torch.nn.Linear(2, 4, bias=False))
            with torch.no_grad():
                model[1].weight.copy_(torch.arange(8).reshape(4, 2))
            fully_shard(model, mesh=mesh)
            state = model.state_dict()
            save(f"{layout}_plain", state)
            # Isolate insertion order from key order by putting the replica first in only one of them.
            save(f"{layout}_inserted_first", {"z_scale": replica, "1.weight": state["1.weight"]})
            save(f"{layout}_sorted_first", {"1.weight": state["1.weight"], "0.scale": replica})

            # Even without sharded weights, plain buffers must agree across the FSDP group.
            weight = DTensor.from_local(torch.ones(2), mesh, [Replicate()] * len(shape))
            save(f"{layout}_matching", {"weight": weight, "z_buffer": torch.tensor(0)})
            save(f"{layout}_mismatch", {"weight": weight, "z_buffer": torch.tensor(rank)})
            if layout == "fsdp":
                save("replicated_fsdp", {"weight": weight})
                save("local_first_mismatch", {"local": replica, "weight": weight, "z_buffer": torch.tensor(rank)})
                small = DTensor.from_local(torch.ones(2), local_mesh, [Shard(0)])
                save("small_first", {"small": small, "1.weight": state["1.weight"]})
                save("small_last", {"1.weight": state["1.weight"], "small": small})

        dp_mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",))
        save("replicated_dp", {"scale": DTensor.from_local(torch.ones(2), dp_mesh, [Replicate()])})
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def mixed_checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("mixed_checkpoints")
    mp.spawn(_write_mixed_checkpoints, args=(root,), nprocs=2)
    return root


def _merger_for(path):
    merger = FSDPModelMerger.__new__(FSDPModelMerger)
    merger.config = ModelMergerConfig(operation="merge", backend="fsdp", local_dir=str(path))
    return merger


@pytest.mark.parametrize("layout", _MESHES)
@pytest.mark.parametrize(
    ("kind", "buffer_key"),
    [("plain", "0.running_var"), ("inserted_first", "z_scale"), ("sorted_first", "0.scale")],
)
def test_merges_all_shards_with_leading_replicas(mixed_checkpoints, layout, kind, buffer_key, monkeypatch):
    merger = _merger_for(mixed_checkpoints / f"{layout}_{kind}")
    merged = {}
    monkeypatch.setattr(merger, "save_hf_model_and_tokenizer", merged.update)

    merger.merge_and_save()

    torch.testing.assert_close(merged["1.weight"], torch.arange(8, dtype=torch.bfloat16).reshape(4, 2))
    torch.testing.assert_close(merged[buffer_key], torch.ones(2, dtype=torch.bfloat16))


@pytest.mark.parametrize(("case", "key"), [("small_first", "1.weight"), ("small_last", "small")])
def test_incompatible_shard_counts_fail_before_saving(mixed_checkpoints, case, key, monkeypatch):
    merger = _merger_for(mixed_checkpoints / case)
    monkeypatch.setattr(merger, "save_hf_model_and_tokenizer", lambda _: pytest.fail("Saved an invalid model"))

    with pytest.raises(ValueError, match="Shape mismatch") as exc:
        merger.merge_and_save()
    assert key in str(exc.value)


@pytest.mark.parametrize("layout", _MESHES)
def test_merges_matching_plain_buffers_with_replicated_weights(mixed_checkpoints, layout, monkeypatch):
    merger = _merger_for(mixed_checkpoints / f"{layout}_matching")
    merged = {}
    monkeypatch.setattr(merger, "save_hf_model_and_tokenizer", merged.update)
    merger.merge_and_save()
    torch.testing.assert_close(merged["weight"], torch.ones(2, dtype=torch.bfloat16))
    torch.testing.assert_close(merged["z_buffer"], torch.tensor(0, dtype=torch.bfloat16))


@pytest.mark.parametrize("layout", [*_MESHES, "local_first"])
def test_rejects_inconsistent_plain_buffers_with_replicated_weights(mixed_checkpoints, layout, monkeypatch):
    merger = _merger_for(mixed_checkpoints / f"{layout}_mismatch")
    monkeypatch.setattr(merger, "save_hf_model_and_tokenizer", lambda _: pytest.fail("Saved an invalid model"))
    with pytest.raises(ValueError, match="'z_buffer'.*rank 1"):
        merger.merge_and_save()


@pytest.mark.parametrize("layout", ["dp", "fsdp"])
def test_replicated_dtensor_needs_no_shard_mesh(mixed_checkpoints, layout):
    merger = _merger_for(mixed_checkpoints / f"replicated_{layout}")
    state = merger._load_rank_zero_state_dict(world_size=2)
    mesh, names = merger._extract_device_mesh_info(state, world_size=2)
    assert merger._calculate_shard_configuration(mesh, names) == (1, (1,))


def test_plain_tensors_use_one_replicated_copy():
    merger = FSDPModelMerger.__new__(FSDPModelMerger)
    mesh, names = merger._extract_device_mesh_info({"weight": torch.ones(2)}, world_size=4)
    assert merger._calculate_shard_configuration(mesh, names) == (1, (1,))


def test_empty_checkpoint_is_rejected():
    merger = FSDPModelMerger.__new__(FSDPModelMerger)
    with pytest.raises(ValueError, match="empty state dict"):
        merger._extract_device_mesh_info({}, world_size=2)
