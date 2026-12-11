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
"""CPU unit tests for mmap-backed streaming FSDP checkpoint merging."""

import json
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.distributed._tensor import Replicate, Shard

from verl.model_merger import fsdp_model_merger
from verl.model_merger.fsdp_model_merger import FSDPModelMerger, _load_shard_state_dict


class _FakeDeviceMesh:
    def __init__(self, world_size: int, mesh_dim_names: tuple[str, ...] = ("fsdp",)):
        # Match real PyTorch DeviceMesh, whose mesh tensor is serialized inside each shard file.
        self.mesh = torch.arange(world_size, dtype=torch.int64)
        self.mesh_dim_names = mesh_dim_names


class _FakeDTensor:
    def __init__(self, local_tensor: torch.Tensor, placements: tuple, device_mesh: _FakeDeviceMesh):
        self._local_tensor = local_tensor
        self.placements = placements
        self.device_mesh = device_mesh


def _find_mapped_shard_files(checkpoint_dir: Path) -> list[str]:
    maps_path = Path("/proc/self/maps")
    if not maps_path.exists():
        return []
    dir_prefix = str(checkpoint_dir.resolve())
    mapped = {
        Path(line.split()[-1]).name
        for line in maps_path.read_text(encoding="utf-8").splitlines()
        if dir_prefix in line and "model_world_size_" in line
    }
    return sorted(mapped)


def test_mmap_loader_supports_zip_and_legacy_non_zip_checkpoints(tmp_path: Path, monkeypatch):
    zip_ckpt = tmp_path / "zip_shard.pt"
    legacy_ckpt = tmp_path / "legacy_shard.pt"
    payload = {"weight": torch.arange(16, dtype=torch.float32).reshape(4, 4)}

    torch.save(payload, zip_ckpt)
    torch.save(payload, legacy_ckpt, _use_new_zipfile_serialization=False)

    seen_mmap_flags: list[bool] = []
    orig_torch_load = torch.load

    def _spy_torch_load(*args, **kwargs):
        seen_mmap_flags.append(bool(kwargs.get("mmap", False)))
        return orig_torch_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", _spy_torch_load)

    zip_loaded = _load_shard_state_dict(zip_ckpt)
    assert seen_mmap_flags == [True]
    torch.testing.assert_close(zip_loaded["weight"], payload["weight"])

    seen_mmap_flags.clear()
    legacy_loaded = _load_shard_state_dict(legacy_ckpt)
    assert seen_mmap_flags == [True, False]
    torch.testing.assert_close(legacy_loaded["weight"], payload["weight"])


@pytest.mark.parametrize("shard_dtype", [torch.float32, torch.bfloat16])
def test_streaming_fsdp_merger_reuses_rank_zero_and_detaches_mmap(
    tmp_path: Path, monkeypatch, shard_dtype: torch.dtype
):
    world_size = 4
    (tmp_path / "fsdp_config.json").write_text(json.dumps({"world_size": world_size}), encoding="utf-8")

    torch.manual_seed(7)
    full_sharded_a = torch.randn(16, 8, dtype=shard_dtype)
    full_sharded_b = torch.randn(8, 12, dtype=shard_dtype)
    replicated_dtensor = torch.randn(4, 4, dtype=shard_dtype)
    replicated_buffer = torch.tensor([0.125, -0.5], dtype=shard_dtype)
    mesh = _FakeDeviceMesh(world_size)

    a_chunks = full_sharded_a.chunk(world_size, dim=0)
    b_chunks = full_sharded_b.chunk(world_size, dim=1)
    for rank in range(world_size):
        shard_sd = {
            "layers.0.weight": _FakeDTensor(a_chunks[rank].clone(), (Shard(0),), mesh),
            "layers.1.weight": _FakeDTensor(b_chunks[rank].clone(), (Shard(1),), mesh),
            "norm.weight": _FakeDTensor(replicated_dtensor.clone(), (Replicate(),), mesh),
            "scale_buf": replicated_buffer.clone(),
        }
        torch.save(shard_sd, tmp_path / f"model_world_size_{world_size}_rank_{rank}.pt")
    del mesh

    monkeypatch.setattr(fsdp_model_merger, "DTensor", _FakeDTensor)

    loaded_paths: list[str] = []
    shard_mmap_ptrs: set[int] = set()
    mesh_refs: list[weakref.ReferenceType[_FakeDeviceMesh]] = []
    orig_loader = fsdp_model_merger._load_shard_state_dict

    def _tracking_loader(path: Path) -> dict:
        loaded_paths.append(path.name)
        sd = orig_loader(path)
        for val in sd.values():
            if isinstance(val, _FakeDTensor):
                shard_mmap_ptrs.add(val._local_tensor.untyped_storage().data_ptr())
                shard_mmap_ptrs.add(val.device_mesh.mesh.untyped_storage().data_ptr())
                mesh_refs.append(weakref.ref(val.device_mesh))
            else:
                shard_mmap_ptrs.add(val.untyped_storage().data_ptr())
        return sd

    monkeypatch.setattr(fsdp_model_merger, "_load_shard_state_dict", _tracking_loader)

    captured_merged: dict[str, torch.Tensor] = {}
    mapped_on_save_entry: list[str] = []
    live_meshes_on_save_entry: list[int] = []
    merger = FSDPModelMerger.__new__(FSDPModelMerger)
    merger.config = SimpleNamespace(
        local_dir=str(tmp_path),
        target_dir=str(tmp_path / "out"),
        operation="merge",
        hf_upload=False,
    )

    def _on_save_hf_model_and_tokenizer(sd: dict[str, torch.Tensor]) -> None:
        mapped_on_save_entry.extend(_find_mapped_shard_files(tmp_path))
        live_meshes_on_save_entry.append(sum(ref() is not None for ref in mesh_refs))
        captured_merged.update(sd)

    monkeypatch.setattr(merger, "save_hf_model_and_tokenizer", _on_save_hf_model_and_tokenizer)

    merger.merge_and_save()

    # rank_0.pt must be opened once rather than twice.
    assert sorted(loaded_paths) == [f"model_world_size_{world_size}_rank_{r}.pt" for r in range(world_size)]

    # Every shard mmap mapping (including rank 0's device_mesh.mesh) must be released before saving HF weights.
    assert mapped_on_save_entry == []
    assert live_meshes_on_save_entry == [0]

    torch.testing.assert_close(captured_merged["layers.0.weight"], full_sharded_a.bfloat16())
    torch.testing.assert_close(captured_merged["layers.1.weight"], full_sharded_b.bfloat16())
    torch.testing.assert_close(captured_merged["norm.weight"], replicated_dtensor.bfloat16())
    torch.testing.assert_close(captured_merged["scale_buf"], replicated_buffer.bfloat16())

    # Replicated / non-DTensor outputs must not pin rank_0.pt's mmap storage.
    for key, tensor in captured_merged.items():
        assert tensor.untyped_storage().data_ptr() not in shard_mmap_ptrs, f"{key} still shares shard mmap storage"
