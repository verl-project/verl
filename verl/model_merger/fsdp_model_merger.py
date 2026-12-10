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

import copy
import json
import os
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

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

from verl.utils.tensor.model import convert_weight_keys

from .base_model_merger import BaseModelMerger

_PEFT_BASE_LAYER_RE = re.compile(r"\.base_layer(?=\.|$)")


def _normalize_peft_key(name: str) -> str:
    """Strip PEFT ``base_model.model.`` / ``.base_layer`` wrappers to match base HF module parameter names."""
    stripped = name.removeprefix("base_model.model.").removeprefix("base_model.")
    return _PEFT_BASE_LAYER_RE.sub("", stripped)


def _natural_sort_key(name: str):
    """Natural dotted-key ordering matching ``transformers.core_model_loading.dot_natural_key``."""
    try:
        from transformers.core_model_loading import dot_natural_key

        return dot_natural_key(name)
    except ImportError:
        parts = []
        for part in name.split("."):
            if part.isdigit():
                parts.append((0, int(part)))
            else:
                text_part = part.rstrip("0123456789")
                trailing = part[len(text_part) :]
                parts.append((1, text_part, int(trailing)) if trailing else (1, text_part))
        return parts


def _get_reverse_weight_transforms(meta_model) -> tuple[list[Any], list[Any], dict[str, Any]] | None:
    """Build reversed ``(renamings, converters, pattern_to_converter)`` matching ``revert_weight_conversion``."""
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import WeightConverter, WeightRenaming
    except ImportError:
        return None
    try:
        from transformers.core_model_loading import PrefixChange
    except ImportError:
        PrefixChange = None

    weight_conversions = getattr(meta_model, "_weight_conversions", None)
    if weight_conversions is None:
        weight_conversions = get_model_conversion_mapping(meta_model, add_legacy=False)
        weight_conversions = [
            x for x in weight_conversions if not (PrefixChange is not None and isinstance(x, PrefixChange))
        ]
        weight_conversions = weight_conversions if len(weight_conversions) > 0 else None
    if weight_conversions is None:
        return None

    reverse_weight_conversions = [conv.reverse_transform() for conv in weight_conversions[::-1]]
    renamings = [entry for entry in reverse_weight_conversions if isinstance(entry, WeightRenaming)]
    converters = [entry for entry in reverse_weight_conversions if isinstance(entry, WeightConverter)]
    pattern_to_converter = {k: converter for converter in converters for k in converter.source_patterns}
    return renamings, converters, pattern_to_converter


def _plan_reverse_key(
    orig_key: str,
    renamings: list[Any],
    converters: list[Any],
    *,
    has_reverse_kwarg: bool,
) -> tuple[str, str, str | None]:
    """Return ``(group_key, add_target_key, source_pattern)`` across transformers 5.x releases."""
    from transformers.core_model_loading import rename_source_key

    if has_reverse_kwarg:
        renamed_key, source_pattern = rename_source_key(orig_key, renamings, converters, reverse=True)
        return renamed_key, renamed_key, source_pattern
    converter_key, source_pattern = rename_source_key(orig_key, [], converters)
    checkpoint_key, _ = rename_source_key(converter_key, renamings, [])
    if source_pattern is None:
        return checkpoint_key, checkpoint_key, None
    return converter_key, checkpoint_key, source_pattern


def _realize_reverse_converter(
    conv: Any,
    group_key: str,
    meta_model: Any,
    renamings: list[Any],
    *,
    has_reverse_kwarg: bool,
) -> dict[str, torch.Tensor]:
    from transformers.core_model_loading import rename_source_key

    realized = conv.convert(group_key, model=meta_model, config=meta_model.config)
    out: dict[str, torch.Tensor] = {}
    for target_name, param in realized.items():
        tensor = param[0] if isinstance(param, list) else param
        if not has_reverse_kwarg and renamings:
            target_name, _ = rename_source_key(target_name, renamings, [])
        out[target_name] = tensor
    return out


def _map_internal_keys_to_hf(meta_model, internal_keys: set[str]) -> set[str]:
    """Project internal ``meta_model`` parameter/buffer FQNs into canonical HuggingFace checkpoint keys."""
    if not internal_keys:
        return set()
    transforms = _get_reverse_weight_transforms(meta_model)
    if transforms is None:
        if hasattr(meta_model, "_checkpoint_conversion_mapping"):
            return set(convert_weight_keys({k: None for k in internal_keys}, meta_model).keys())
        return set(internal_keys)

    import inspect

    from transformers.core_model_loading import rename_source_key

    has_reverse_kwarg = "reverse" in inspect.signature(rename_source_key).parameters
    renamings, converters, pattern_to_converter = transforms
    meta_sd = meta_model.state_dict()
    all_keys = sorted(set(meta_sd.keys()) | set(internal_keys), key=_natural_sort_key)

    hf_keys: set[str] = set()
    converter_groups: dict[str, tuple[Any, bool]] = {}
    for orig_key in all_keys:
        group_key, add_key, source_pattern = _plan_reverse_key(
            orig_key, renamings, converters, has_reverse_kwarg=has_reverse_kwarg
        )
        if source_pattern is None:
            if orig_key in internal_keys:
                hf_keys.add(add_key)
            continue
        conv, touched = converter_groups.get(group_key, (None, False))
        if conv is None:
            conv = copy.deepcopy(pattern_to_converter[source_pattern])
        if orig_key in meta_sd:
            conv.add_tensor(add_key, orig_key, source_pattern, meta_sd[orig_key])
        converter_groups[group_key] = (conv, touched or (orig_key in internal_keys))

    for group_key, (conv, touched) in converter_groups.items():
        if not touched:
            continue
        if conv.collected_tensors:
            realized = _realize_reverse_converter(
                conv, group_key, meta_model, renamings, has_reverse_kwarg=has_reverse_kwarg
            )
            hf_keys.update(realized.keys())
        else:
            hf_keys.add(group_key)
    return hf_keys


def _iter_reverted_hf_tensors(
    meta_model,
    items: Iterable[tuple[str, torch.Tensor]],
    available_keys: Iterable[str],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Stream tensors through ``transformers`` v5 reverse weight conversions in bounded memory.

    1-to-1 renamings and 1-to-many ``WeightConverter``s (e.g. ``Qwen3Moe`` / ``DeepseekV3`` / ``Mixtral`` 3D
    ``mlp.experts.{gate_up_proj,down_proj}`` -> per-expert 2D weights) convert and release each tensor immediately
    in ``O(1)`` memory; multi-source reverse converters buffer only their matched sibling tensors before converting.
    """
    transforms = _get_reverse_weight_transforms(meta_model)
    if transforms is None:
        if hasattr(meta_model, "_checkpoint_conversion_mapping"):
            for key, tensor in items:
                mapped_key = next(iter(convert_weight_keys({key: tensor}, meta_model).keys()))
                yield mapped_key, tensor
        else:
            yield from items
        return

    import inspect

    from transformers.core_model_loading import rename_source_key

    has_reverse_kwarg = "reverse" in inspect.signature(rename_source_key).parameters
    renamings, converters, pattern_to_converter = transforms
    key_plan: dict[str, tuple[str, str, str | None]] = {}
    expected_counts: Counter[str] = Counter()
    for orig_key in sorted(available_keys, key=_natural_sort_key):
        group_key, add_key, source_pattern = _plan_reverse_key(
            orig_key, renamings, converters, has_reverse_kwarg=has_reverse_kwarg
        )
        key_plan[orig_key] = (group_key, add_key, source_pattern)
        if source_pattern is not None:
            expected_counts[group_key] += 1

    pending_converters: dict[str, Any] = {}
    remaining_counts: dict[str, int] = dict(expected_counts)
    for orig_key, tensor in items:
        if orig_key in key_plan:
            group_key, add_key, source_pattern = key_plan[orig_key]
        else:
            group_key, add_key, source_pattern = _plan_reverse_key(
                orig_key, renamings, converters, has_reverse_kwarg=has_reverse_kwarg
            )

        if source_pattern is None:
            yield add_key, tensor
            continue

        if expected_counts.get(group_key, 1) <= 1:
            conv = copy.deepcopy(pattern_to_converter[source_pattern])
            conv.add_tensor(add_key, orig_key, source_pattern, tensor)
            del tensor
            realized = _realize_reverse_converter(
                conv, group_key, meta_model, renamings, has_reverse_kwarg=has_reverse_kwarg
            )
            del conv
            yield from realized.items()
            del realized
        else:
            conv = pending_converters.get(group_key)
            if conv is None:
                conv = copy.deepcopy(pattern_to_converter[source_pattern])
                pending_converters[group_key] = conv
            conv.add_tensor(add_key, orig_key, source_pattern, tensor)
            del tensor
            remaining_counts[group_key] -= 1
            if remaining_counts[group_key] <= 0:
                remaining_counts.pop(group_key, None)
                conv = pending_converters.pop(group_key)
                realized = _realize_reverse_converter(
                    conv, group_key, meta_model, renamings, has_reverse_kwarg=has_reverse_kwarg
                )
                del conv
                yield from realized.items()
                del realized

    for group_key, conv in list(pending_converters.items()):
        pending_converters.pop(group_key, None)
        realized = _realize_reverse_converter(
            conv, group_key, meta_model, renamings, has_reverse_kwarg=has_reverse_kwarg
        )
        yield from realized.items()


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
        keys = sorted(model_state_dict_lst[0].keys(), key=_natural_sort_key)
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

            norm_key = _normalize_peft_key(key)
            if (
                target_dtype is not None
                and merged.is_floating_point()
                and merged.dtype != target_dtype
                and key not in keep_dtype
                and norm_key not in keep_dtype
            ):
                merged = merged.to(target_dtype)
            yield key, merged

    def _build_meta_model_and_key_sets(self, available_keys: set[str], *, canonical_hf_keys: bool = True):
        """Construct a weightless meta model and compute tied-alias and dtype-preserved key sets."""
        auto_model_class = self.get_transformers_auto_model_class()
        with init_empty_weights():
            model = auto_model_class.from_config(
                copy.deepcopy(self.model_config),
                torch_dtype=self.export_dtype,
                trust_remote_code=self.config.trust_remote_code,
            )

        preserved_names = {name for name, _ in model.named_buffers()}
        preserved_names.update(name for name, p in model.named_parameters() if p.dtype != self.export_dtype)
        get_dtype_plan = getattr(model, "_get_dtype_plan", None)
        if callable(get_dtype_plan):
            dtype_plan = get_dtype_plan(self.export_dtype) or {}
            keep_patterns = [pat for pat, dt in dtype_plan.items() if dt != self.export_dtype]
            if keep_patterns:
                try:
                    from transformers.core_model_loading import build_glob_alternation

                    keep_re, _, _ = build_glob_alternation(keep_patterns)
                    preserved_names.update(name for name, _ in model.named_parameters() if keep_re.search(name))
                except ImportError:
                    preserved_names.update(
                        name for name, _ in model.named_parameters() if any(pat in name for pat in keep_patterns)
                    )
        get_ignored_modules = getattr(model, "get_ignore_modules_in_mixed_precision", None)
        ignored_classes = get_ignored_modules() if callable(get_ignored_modules) else None
        if ignored_classes:
            for module_name, module in model.named_modules():
                if isinstance(module, ignored_classes):
                    prefix = f"{module_name}." if module_name else ""
                    preserved_names.update(f"{prefix}{name}" for name, _ in module.named_parameters())

        tied_aliases: set[str] = set()
        tie_word_embeddings = getattr(self.model_config, "tie_word_embeddings", False) or getattr(
            getattr(self.model_config, "text_config", None), "tie_word_embeddings", False
        )
        if tie_word_embeddings:
            model.tie_weights()
            normalized_available = {_normalize_peft_key(k) for k in available_keys}
            canonical_by_id: dict[int, str] = {}
            for name, param in model.named_parameters(remove_duplicate=False):
                pid = id(param)
                if pid not in canonical_by_id:
                    canonical_by_id[pid] = name
                else:
                    canon_name = canonical_by_id[pid]
                    canon_present = (
                        not normalized_available
                        or canon_name in normalized_available
                        or bool(_map_internal_keys_to_hf(model, {canon_name}) & normalized_available)
                    )
                    if canon_present:
                        tied_aliases.add(name)
                    else:
                        canonical_by_id[pid] = name

        if canonical_hf_keys:
            tied_aliases = _map_internal_keys_to_hf(model, tied_aliases)
            preserved_names = _map_internal_keys_to_hf(model, preserved_names)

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
        _, _, preserved_names = self._build_meta_model_and_key_sets(available_keys, canonical_hf_keys=False)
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
        available_keys = set(model_state_dict_lst[0].keys())
        meta_model, tied_aliases, _ = self._build_meta_model_and_key_sets(available_keys, canonical_hf_keys=True)
        raw_stream = self._iter_merged_shard_items(
            model_state_dict_lst,
            mesh_shape,
            mesh_dim_names,
            target_dtype=None,
        )
        for name, tensor in _iter_reverted_hf_tensors(meta_model, raw_stream, available_keys):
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
                available_keys = set(model_state_dict_lst[0].keys())
                meta_model, tied_aliases, preserved_names = self._build_meta_model_and_key_sets(
                    available_keys, canonical_hf_keys=True
                )
                raw_stream = self._iter_merged_shard_items(
                    model_state_dict_lst,
                    mesh_shape,
                    mesh_dim_names,
                    target_dtype=None,
                )
                stream = _iter_reverted_hf_tensors(meta_model, raw_stream, available_keys)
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

    @staticmethod
    def _load_local_safetensors_dir(hf_dir: str | Path) -> dict[str, torch.Tensor] | None:
        """Load canonical HF tensors directly from local safetensors without ``from_pretrained`` recasting."""
        from safetensors import safe_open

        from .output_validation import _safe_shard_path

        root = Path(hf_dir)
        if not root.is_dir():
            return None
        index_path = root / "model.safetensors.index.json"
        single_path = root / "model.safetensors"
        if index_path.is_file():
            with open(index_path, encoding="utf-8") as f:
                weight_map = json.load(f).get("weight_map") or {}
            shard_paths: list[Path] = []
            for shard_name in sorted(set(weight_map.values())):
                shard_path = _safe_shard_path(root, shard_name)
                if shard_path is None or not shard_path.is_file():
                    raise FileNotFoundError(f"Invalid or missing safetensors shard {shard_name!r} in {root}")
                shard_paths.append(shard_path)
        elif single_path.is_file():
            shard_paths = [single_path]
        else:
            return None

        tensors: dict[str, torch.Tensor] = {}
        for shard_path in shard_paths:
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for key in f.keys():
                    tensors[key] = f.get_tensor(key)
        return tensors

    def _validate_state_dict(self, state_dict: dict[str, torch.Tensor]):
        hf_state_dict = self._load_local_safetensors_dir(self.config.test_hf_dir)
        if hf_state_dict is not None:
            base_items = [(_normalize_peft_key(k), v) for k, v in state_dict.items() if "lora_" not in k]
            available_keys = {k for k, _ in base_items}
            meta_model, tied_aliases, preserved_names = self._build_meta_model_and_key_sets(
                available_keys, canonical_hf_keys=True
            )
            exported_state_dict: dict[str, torch.Tensor] = {}
            for key, tensor in _iter_reverted_hf_tensors(meta_model, base_items, available_keys):
                if key in tied_aliases and key not in hf_state_dict:
                    continue
                if tensor.is_floating_point() and tensor.dtype != self.export_dtype and key not in preserved_names:
                    tensor = tensor.to(self.export_dtype)
                exported_state_dict[key] = tensor
            state_dict = exported_state_dict
        else:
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
