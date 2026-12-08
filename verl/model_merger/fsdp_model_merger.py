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

import json
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from accelerate import init_empty_weights
from torch.distributed._tensor import Placement, Shard

try:
    # for torch 2.5+
    from torch.distributed.tensor import DTensor
except ImportError:
    from torch.distributed._tensor import DTensor

from tqdm import tqdm

from .base_model_merger import BaseModelMerger


def _load_shard_file(path: Path) -> dict:
    """Load a per-rank ``.pt`` shard on CPU, preferring ``mmap=True`` when zip-backed."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except RuntimeError:
        return torch.load(path, map_location="cpu", weights_only=False)


def merge_non_dtensor_shards(key: str, shards: list[torch.Tensor]) -> torch.Tensor:
    """Return the single copy of a plain (non-DTensor) checkpoint entry.

    FSDP only produces DTensors for what it actually shards; plain tensors are buffers and
    unwrapped parameters, replicated in full on every rank (or the whole tensor when
    world_size == 1). Concatenating them would give a world_size-times oversized tensor
    and fails outright for 0-d tensors, so keep one copy and fail loudly if the ranks
    disagree, which would mean the checkpoint is malformed.
    """
    for rank, shard in enumerate(shards[1:], start=1):
        if shard.shape != shards[0].shape or not torch.equal(shard, shards[0]):
            raise ValueError(
                f"Non-DTensor entry {key!r} differs between rank 0 and rank {rank}; "
                "expected a replicated buffer/parameter identical on every rank"
            )
    return shards[0]


class FSDPModelMerger(BaseModelMerger):
    """
    Model merger for FSDP (Fully Sharded Data Parallel) checkpoints.

    This class handles the conversion of FSDP distributed checkpoints into HuggingFace format.
    FSDP shards model parameters across multiple processes, and this merger reconstructs
    the full model by loading and concatenating the sharded parameters from all ranks.

    The merger supports various FSDP configurations including:
    - Pure FSDP (single dimension sharding)
    - FSDP + DDP (data parallel + fully sharded data parallel)
    - DTensor-based sharding with custom device meshes

    Key features:
    - Automatic detection of world size from checkpoint filenames
    - Support for DTensor and non-DTensor checkpoints
    - Streaming shard merge with selectable export precision (bf16, fp16, fp32)
    - Validation against reference HuggingFace models

    Example:
        To merge FSDP checkpoints in lossless FP32:
        ```python
        config = ModelMergerConfig(
            operation="merge",
            backend="fsdp",
            local_dir="path/to/fsdp/checkpoints",
            target_dir="path/to/output",
            export_dtype="fp32",
        )
        merger = FSDPModelMerger(config)
        merger.merge_and_save()
        ```
    """

    def _get_world_size(self) -> int:
        """Extract the world size from ``fsdp_config.json``."""
        config_path = Path(self.config.local_dir) / "fsdp_config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Config file {config_path} does not exist.")

        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)

        world_size = config.get("world_size", None)
        if world_size is None:
            raise ValueError("World size not found in the config file.")

        return world_size

    def _load_rank_zero_state_dict(self, world_size: int) -> dict:
        return _load_shard_file(Path(self.config.local_dir) / f"model_world_size_{world_size}_rank_0.pt")

    def _extract_device_mesh_info(self, state_dict: dict, world_size: int) -> tuple[np.ndarray, tuple[str, ...]]:
        """
        Retrieves sharding information (device_mesh, mesh_dim_names) from a DTensor in the state_dict.
        If no DTensor is found, infers a simple FSDP mesh based on world_size.
        """
        pivot_key = sorted(list(state_dict.keys()))[0]
        weight = state_dict[pivot_key]

        if isinstance(weight, DTensor):
            device_mesh = weight.device_mesh
            mesh = device_mesh.mesh
            mesh_dim_names = device_mesh.mesh_dim_names
        else:
            mesh = np.array([world_size], dtype=np.int64)
            mesh_dim_names = ("fsdp",)

        return mesh, mesh_dim_names

    def _calculate_shard_configuration(
        self, mesh: np.ndarray, mesh_dim_names: tuple[str, ...]
    ) -> tuple[int, tuple[int, ...]]:
        """Calculates the total number of shards and the shape of the device mesh."""
        # VeOmni's FSDP2 engine names its single shard dimension "dp_shard"
        # (DeviceMesh((dp_shard=32)), placements (Shard(0),)). Structurally it is
        # the same 1-D full-shard layout the merger already handles as ("fsdp",),
        # so accept it rather than refusing every veomni checkpoint on a name.
        if mesh_dim_names == ("dp_shard",):
            mesh_dim_names = ("fsdp",)
        assert mesh_dim_names in (("fsdp",), ("ddp", "fsdp")), f"Unsupported mesh_dim_names {mesh_dim_names}"

        if "tp" in mesh_dim_names:
            # TODO: "tp" is not supported yet due to the above assert
            total_shards = mesh.shape[-1] * mesh.shape[-2]
            mesh_shape = (mesh.shape[-2], mesh.shape[-1])
        else:
            total_shards = mesh.shape[-1]
            mesh_shape = (mesh.shape[-1],)

        return total_shards, mesh_shape

    def _merge_by_placement(self, tensors: list[torch.Tensor], placement: Placement) -> torch.Tensor:
        """Merges a list of tensors based on their DTensor placement."""
        if placement.is_replicate():
            return tensors[0].detach().clone()
        elif placement.is_partial():
            raise NotImplementedError("Partial placement is not supported yet")
        elif placement.is_shard():
            return torch.cat(tensors, dim=placement.dim).contiguous()

        raise NotImplementedError(f"Unsupported placement: {placement}")

    def _open_shard_state_dicts(
        self, world_size: int, total_shards: int, rank_zero_state_dict: dict | None = None
    ) -> list[dict]:
        model_state_dict_lst = [None] * total_shards
        start_rank = 0
        if rank_zero_state_dict is not None:
            model_state_dict_lst[0] = rank_zero_state_dict
            start_rank = 1

        def process_one_shard(rank: int):
            model_path = Path(self.config.local_dir) / f"model_world_size_{world_size}_rank_{rank}.pt"
            model_state_dict_lst[rank] = _load_shard_file(model_path)

        if start_rank < total_shards:
            max_workers = min(32, os.cpu_count() or 1)
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(process_one_shard, rank) for rank in range(start_rank, total_shards)]
                for future in tqdm(futures, desc=f"Loading {total_shards} FSDP shards", total=len(futures)):
                    future.result()
        return model_state_dict_lst

    def _iter_merged_shard_items(
        self,
        model_state_dict_lst: list[dict],
        mesh_shape: tuple[int, ...],
        mesh_dim_names: tuple[str, ...],
        *,
        target_dtype: torch.dtype | None = None,
        preserved_names: set[str] | None = None,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Merge shard dicts one parameter key at a time without forced BF16 truncation."""
        keep_dtype = preserved_names or set()
        keys = sorted(model_state_dict_lst[0].keys())
        for key in keys:
            shards: list[torch.Tensor] = []
            placements: tuple[Shard, ...] | None = None
            is_dtensor = False
            for model_state_shard in model_state_dict_lst:
                tensor = model_state_shard.pop(key)
                if isinstance(tensor, DTensor):
                    is_dtensor = True
                    shards.append(tensor._local_tensor)
                    cur_placements = tuple(tensor.placements)
                    if mesh_dim_names[0] in ("dp", "ddp"):
                        cur_placements = cur_placements[1:]
                    if placements is None:
                        placements = cur_placements
                    else:
                        assert placements == cur_placements
                else:
                    shards.append(tensor)

            if is_dtensor:
                assert placements is not None
                if len(mesh_shape) == 1:
                    assert len(placements) == 1
                    merged = self._merge_by_placement(shards, placements[0])
                else:
                    raise NotImplementedError("FSDP + TP is not supported yet")
            else:
                merged = merge_non_dtensor_shards(key, shards).detach().clone()

            if (
                target_dtype is not None
                and merged.is_floating_point()
                and merged.dtype != target_dtype
                and key not in keep_dtype
            ):
                merged = merged.to(target_dtype)
            yield key, merged

    def _build_meta_model_and_key_sets(self, available_keys: set[str]):
        """Construct a weightless meta model and compute tied-alias and dtype-preserved key sets."""
        auto_model_class = self.get_transformers_auto_model_class()
        with init_empty_weights():
            model = auto_model_class.from_config(
                self.model_config, torch_dtype=self.export_dtype, trust_remote_code=self.config.trust_remote_code
            )

        preserved_names = {name for name, _ in model.named_buffers()}
        get_ignored_modules = getattr(model, "get_ignore_modules_in_mixed_precision", None)
        ignored_classes = get_ignored_modules() if callable(get_ignored_modules) else None
        if ignored_classes:
            for module_name, module in model.named_modules():
                if isinstance(module, ignored_classes):
                    prefix = f"{module_name}." if module_name else ""
                    preserved_names.update(f"{prefix}{name}" for name, _ in module.named_parameters())

        tied_aliases: set[str] = set()
        if getattr(self.model_config, "tie_word_embeddings", False):
            model.tie_weights()
            canonical_by_id: dict[int, str] = {}
            for name, param in model.named_parameters(remove_duplicate=False):
                pid = id(param)
                if pid not in canonical_by_id:
                    canonical_by_id[pid] = name
                elif canonical_by_id[pid] in available_keys:
                    tied_aliases.add(name)
                else:
                    canonical_by_id[pid] = name

        return model, tied_aliases, preserved_names

    def _load_and_merge_state_dicts(
        self,
        world_size: int,
        total_shards: int,
        mesh_shape: tuple[int, ...],
        mesh_dim_names: tuple[str, ...],
        rank_zero_state_dict: dict | None = None,
    ) -> dict[str, torch.Tensor]:
        model_state_dict_lst = self._open_shard_state_dicts(world_size, total_shards, rank_zero_state_dict)
        available_keys = set(model_state_dict_lst[0].keys())
        _, _, preserved_names = self._build_meta_model_and_key_sets(available_keys)
        return dict(
            self._iter_merged_shard_items(
                model_state_dict_lst,
                mesh_shape,
                mesh_dim_names,
                target_dtype=self.export_dtype,
                preserved_names=preserved_names,
            )
        )

    def iter_hf_tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Stream full HuggingFace-keyed tensors in their native checkpoint precision (e.g. FP32)."""
        world_size = self._get_world_size()
        rank_zero_state_dict = self._load_rank_zero_state_dict(world_size)
        if any("lora_" in key for key in rank_zero_state_dict):
            raise NotImplementedError("Streaming iter_hf_tensors() does not support unmerged LoRA adapter shards")
        mesh, mesh_dim_names = self._extract_device_mesh_info(rank_zero_state_dict, world_size)
        total_shards, mesh_shape = self._calculate_shard_configuration(mesh, mesh_dim_names)
        model_state_dict_lst = self._open_shard_state_dicts(world_size, total_shards, rank_zero_state_dict)
        _, tied_aliases, _ = self._build_meta_model_and_key_sets(set(model_state_dict_lst[0].keys()))
        for name, tensor in self._iter_merged_shard_items(
            model_state_dict_lst,
            mesh_shape,
            mesh_dim_names,
            target_dtype=None,
        ):
            if name not in tied_aliases:
                yield name, tensor

    def merge_and_save(self):
        world_size = self._get_world_size()
        rank_zero_state_dict = self._load_rank_zero_state_dict(world_size)

        mesh, mesh_dim_names = self._extract_device_mesh_info(rank_zero_state_dict, world_size)
        print(f"Got device mesh {mesh}, mesh_dim_names {mesh_dim_names}")

        total_shards, mesh_shape = self._calculate_shard_configuration(mesh, mesh_dim_names)
        print(f"Processing model shards with {total_shards} {mesh_shape} in total")

        if self.config.operation == "test":
            if not self.config.test_hf_dir:
                raise ValueError("test_hf_dir must be provided for test operation")
            merged_state_dict = self._load_and_merge_state_dicts(
                world_size, total_shards, mesh_shape, mesh_dim_names, rank_zero_state_dict
            )
            self._validate_state_dict(merged_state_dict)
        elif self.config.operation == "merge":
            has_lora = any("lora_" in key for key in rank_zero_state_dict)
            if has_lora:
                merged_state_dict = self._load_and_merge_state_dicts(
                    world_size, total_shards, mesh_shape, mesh_dim_names, rank_zero_state_dict
                )
                self.save_hf_model_and_tokenizer(merged_state_dict)
            else:
                model_state_dict_lst = self._open_shard_state_dicts(world_size, total_shards, rank_zero_state_dict)
                meta_model, tied_aliases, preserved_names = self._build_meta_model_and_key_sets(
                    set(model_state_dict_lst[0].keys())
                )
                stream = self._iter_merged_shard_items(
                    model_state_dict_lst,
                    mesh_shape,
                    mesh_dim_names,
                    target_dtype=None,
                )
                self.save_streamed_hf_model_and_tokenizer(
                    stream,
                    model=meta_model,
                    tied_aliases=tied_aliases,
                    preserved_names=preserved_names,
                )
            if self.config.hf_upload:
                self.upload_to_huggingface()
        else:
            raise ValueError(f"Unknown operation: {self.config.operation}")

    def _validate_state_dict(self, state_dict: dict[str, torch.Tensor]):
        auto_model_class = self.get_transformers_auto_model_class()

        hf_model = auto_model_class.from_pretrained(self.config.test_hf_dir, torch_dtype=self.export_dtype)
        hf_state_dict = hf_model.state_dict()
        del hf_model

        hf_model_keys = set(hf_state_dict.keys())
        collected_keys = set(state_dict.keys())

        missing_keys = hf_model_keys - collected_keys
        assert len(missing_keys) == 0, f"Missing keys in collected state dict: {list(sorted(missing_keys))}"

        extra_keys = collected_keys - hf_model_keys
        assert len(extra_keys) == 0, f"Extra keys in collected state dict: {list(sorted(extra_keys))}"

        for key in hf_model_keys:
            hf_shape = hf_state_dict[key].shape
            collected_shape = state_dict[key].shape
            assert hf_shape == collected_shape, (
                f"Shape mismatch for key '{key}': original {hf_shape} vs collected {collected_shape}"
            )

            hf_dtype = hf_state_dict[key].dtype
            collected_dtype = state_dict[key].dtype
            assert hf_dtype == collected_dtype, (
                f"Dtype mismatch for key '{key}': original {hf_dtype} vs collected {collected_dtype}"
            )

            torch.testing.assert_close(hf_state_dict[key], state_dict[key], atol=1e-6, rtol=1e-6)

        print("FSDP checks passed: The merged state_dict matches the hf model saved by FSDPCheckpointManager.")

    def cleanup(self):
        """Cleanup temporary files if needed."""
        pass
