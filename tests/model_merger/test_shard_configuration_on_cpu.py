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
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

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


def _write_mixed_checkpoints(rank, root):
    dist.init_process_group("gloo", init_method=(root / "rdzv").as_uri(), rank=rank, world_size=2)
    try:
        for layout, (shape, names) in _MESHES.items():
            mesh = init_device_mesh("cpu", shape, mesh_dim_names=names)
            # BatchNorm's replicated buffers sort before the sharded linear weight.
            model = torch.nn.Sequential(torch.nn.BatchNorm1d(2, affine=False), torch.nn.Linear(2, 4, bias=False))
            with torch.no_grad():
                model[1].weight.copy_(torch.arange(8).reshape(4, 2))
            fully_shard(model, mesh=mesh)
            torch.save(model.state_dict(), root / layout / f"model_world_size_2_rank_{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def mixed_checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("mixed_checkpoints")
    for layout in _MESHES:
        path = root / layout
        path.mkdir()
        (path / "fsdp_config.json").write_text('{"world_size": 2}', encoding="utf-8")
    mp.spawn(_write_mixed_checkpoints, args=(root,), nprocs=2)
    return root


@pytest.mark.parametrize("layout", _MESHES)
def test_merges_all_shards_when_replicated_buffers_sort_first(mixed_checkpoints, layout, monkeypatch):
    merger = FSDPModelMerger.__new__(FSDPModelMerger)
    merger.config = ModelMergerConfig(operation="merge", backend="fsdp", local_dir=str(mixed_checkpoints / layout))
    merged = {}
    monkeypatch.setattr(merger, "save_hf_model_and_tokenizer", merged.update)

    merger.merge_and_save()

    torch.testing.assert_close(merged["1.weight"], torch.arange(8, dtype=torch.bfloat16).reshape(4, 2))
    torch.testing.assert_close(merged["0.running_var"], torch.ones(2, dtype=torch.bfloat16))


def test_plain_tensors_use_one_replicated_copy():
    merger = FSDPModelMerger.__new__(FSDPModelMerger)
    mesh, names = merger._extract_device_mesh_info({"weight": torch.ones(2)}, world_size=4)
    assert merger._calculate_shard_configuration(mesh, names) == (1, (1,))


def test_empty_checkpoint_is_rejected():
    merger = FSDPModelMerger.__new__(FSDPModelMerger)
    with pytest.raises(ValueError, match="empty state dict"):
        merger._extract_device_mesh_info({}, world_size=2)
