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
"""Helpers for Engram / PLE n-gram embedding parameter detection and indexed safetensors loading."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterable, Iterator
from itertools import groupby
from operator import itemgetter

import torch

_ENGRAM_TABLE_SCOPES = (
    # Qwen4-Exp PLE n-gram embedding shards and runtime/FP8 scale variants.
    re.compile(
        r"^(?P<scope>(?:.+\.)?ngram_embedding(?:\.shard_\d+)?)\.(?:weight|weight_scale|scale|weight_scale_inv)$"
    ),
    # DeepSeek-V4.1 Engram embedding lookup table and block scale.
    re.compile(
        r"^(?P<scope>(?:.+\.)?engram(?:\.\d+)?\.(?:embed|embed_tokens))\.(?:weight|scale|weight_scale|weight_scale_inv)$"
    ),
    # Standalone n-gram embedding table collection (e.g. ngram_embeddings.tables.{i}.weight).
    re.compile(
        r"^(?P<scope>(?:.+\.)?(?:engram|ngram_embedding|ngram_embeddings)\.tables\.\d+)\.(?:weight|scale|weight_scale|weight_scale_inv)$"
    ),
)

_PLE_HASH_BUFFER_PATTERN = re.compile(
    r"(?:^|\.)ple\.ple_embedding\.(?:layer_multipliers|ngram_heads_offsets|ngram_heads_vocab_sizes)$"
)

_LAYER_ID_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_NATURAL_SPLIT_PATTERN = re.compile(r"(\d+)")
_MID_WRAPPER_SEGMENTS = ("_orig_mod.", "_fsdp_wrapped_module.")


def _strip_wrapper_prefixes(name: str) -> str:
    changed = True
    while changed:
        changed = False
        if name.startswith("module."):
            name = name.removeprefix("module.")
            changed = True
        for seg in _MID_WRAPPER_SEGMENTS:
            if name.startswith(seg):
                name = name[len(seg) :]
                changed = True
            elif f".{seg}" in name:
                name = name.replace(f".{seg}", ".")
                changed = True
    return name


def _engram_table_scope(name: str) -> str | None:
    clean_name = _strip_wrapper_prefixes(name)
    for pattern in _ENGRAM_TABLE_SCOPES:
        match = pattern.match(clean_name)
        if match is not None:
            return match.group("scope")
    return None


def is_engram_table_param(name: str) -> bool:
    """Return whether ``name`` identifies an Engram or PLE n-gram lookup table weight/scale."""
    return _engram_table_scope(name) is not None


def is_engram_safetensors_key(name: str) -> bool:
    """Return whether a checkpoint ``safetensors`` key belongs to an Engram / PLE lookup table."""
    if is_engram_table_param(name):
        return True
    clean_name = _strip_wrapper_prefixes(name)
    return _PLE_HASH_BUFFER_PATTERN.search(clean_name) is not None


def find_model_engram_parameters(
    models: Iterable[torch.nn.Module],
) -> list[tuple[torch.nn.Module, str, torch.nn.Parameter]]:
    """Return ``(model, qualname, param)`` for all Engram / PLE table parameters on ``models``."""
    found: list[tuple[torch.nn.Module, str, torch.nn.Parameter]] = []
    for model in models:
        if model is None:
            continue
        for name, param in model.named_parameters():
            if is_engram_table_param(name):
                found.append((model, name, param))
    return found


def extract_engram_layer_ids(
    engram_params: Iterable[tuple[torch.nn.Module, str, torch.nn.Parameter]],
) -> set[int] | None:
    """Return local layer indices owning Engram/PLE params, or ``None`` if any name is unindexed."""
    layer_ids: set[int] = set()
    saw_any = False
    for _model, name, _param in engram_params:
        saw_any = True
        match = _LAYER_ID_PATTERN.search(name)
        if match is None:
            return None
        layer_ids.add(int(match.group(1)))
    return layer_ids if saw_any else set()


def _natural_sort_key(path: str) -> list[int | str]:
    return [int(part) if part.isdigit() else part for part in _NATURAL_SPLIT_PATTERN.split(os.path.basename(path))]


def _matches_local_layer(key: str, local_layer_ids: set[int] | None) -> bool:
    if local_layer_ids is None:
        return True
    match = _LAYER_ID_PATTERN.search(key)
    if match is None:
        return True
    return int(match.group(1)) in local_layer_ids


def _resolve_safetensors_plan(
    model_name_or_path: str,
    *,
    include: Callable[[str], bool],
) -> list[tuple[str, list[str]]]:
    """Resolve ``(safetensors_file_path, keys)`` for selected tensors from ``model.safetensors.index.json``."""
    index_filename = "model.safetensors.index.json"
    if not os.path.isdir(model_name_or_path):
        raise FileNotFoundError(
            f"Engram/PLE safetensors loading requires a local checkpoint directory, got {model_name_or_path!r}."
        )

    index_path = os.path.join(model_name_or_path, index_filename)
    if not os.path.isfile(index_path):
        raise FileNotFoundError(
            f"Missing {index_filename!r} under {model_name_or_path!r}; Engram/PLE safetensors loading requires "
            f"an indexed safetensors checkpoint."
        )

    with open(index_path) as f:
        weight_map: dict[str, str] = json.load(f).get("weight_map", {})

    keys_by_rel_file: dict[str, list[str]] = {}
    for key, rel_file in weight_map.items():
        if include(key):
            keys_by_rel_file.setdefault(rel_file, []).append(key)

    return [
        (os.path.join(model_name_or_path, rel_file), keys)
        for rel_file, keys in sorted(keys_by_rel_file.items(), key=lambda item: _natural_sort_key(item[0]))
    ]


def load_engram_table_rows(model_name_or_path: str, targets: dict[str, tuple[torch.Tensor, int, int]]) -> None:
    """Fill each (local BF16 tensor, first global row, global row count) from indexed safetensors.

    Each table is either a single weight or consecutive shard_N weights. File order and
    shard sizes are independent of the training mesh. Only read rows owned by this rank.
    """
    from safetensors import safe_open

    parts = {name: [] for name in targets}
    for path, keys in _resolve_safetensors_plan(model_name_or_path, include=is_engram_table_param):
        for key in keys:
            match = re.fullmatch(r"(.+)\.shard_(\d+)\.weight", key)
            name, index = (f"{match[1]}.weight", int(match[2])) if match else (key, 0)
            if name not in parts:
                raise ValueError(f"Unexpected frozen table weight: {key}")
            parts[name].append((index, path, key))

    for name, (local, start, rows) in targets.items():
        if local.ndim != 2 or local.dtype != torch.bfloat16:
            raise ValueError(f"Expected a BF16 matrix for {name}, got {local.shape}, {local.dtype}")
        stop = start + local.size(0)
        if start < 0 or stop > rows:
            raise ValueError(f"Invalid row interval [{start}, {stop}) for {name} with {rows} rows")
        shards = sorted(parts[name])
        if not shards or [i for i, _, _ in shards] != list(range(len(shards))):
            raise ValueError(f"Missing or repeated shard numbers for {name}")
        if len(shards) > 1 and shards[0][2] == name:
            raise ValueError(f"Mixed whole and sharded weights for {name}")

        offset = 0
        for path, group in groupby(shards, key=itemgetter(1)):
            with safe_open(path, framework="pt", device="cpu") as source:
                for _, _, key in group:
                    part = source.get_slice(key)
                    shape = part.get_shape()
                    if part.get_dtype() != "BF16" or len(shape) != 2 or not shape[0] or shape[1] != local.size(1):
                        raise ValueError(f"Invalid frozen table {key}: {shape}, {part.get_dtype()}")
                    end = offset + shape[0]
                    left, right = max(start, offset), min(stop, end)
                    if left < right:
                        local[left - start : right - start].copy_(part[left - offset : right - offset])
                    offset = end
        if offset != rows:
            raise ValueError(f"Expected {rows} rows for {name}, found {offset}")


def iter_engram_safetensors_batches(
    model_name_or_path: str,
    *,
    local_layer_ids: set[int] | None = None,
) -> Iterator[list[tuple[str, torch.Tensor]]]:
    """Stream Engram / PLE tensors from local indexed ``safetensors`` one shard file at a time.

    Each yielded batch stays inside its ``safe_open`` context while the caller
    copies the rank-local slice into the rollout model, so at most one shard
    file's mmap is active at any point in time.
    """
    yield from iter_indexed_safetensors_batches(
        model_name_or_path,
        include=lambda key: is_engram_safetensors_key(key) and _matches_local_layer(key, local_layer_ids),
    )


def iter_indexed_safetensors_batches(
    model_name_or_path: str, *, include: Callable[[str], bool]
) -> Iterator[list[tuple[str, torch.Tensor]]]:
    """Read only the selected keys, grouped by checkpoint file."""
    from safetensors import safe_open

    plan = _resolve_safetensors_plan(model_name_or_path, include=include)
    for st_file, expected_keys in plan:
        with safe_open(st_file, framework="pt", device="cpu") as sf:
            available = set(sf.keys())
            missing_keys = [key for key in expected_keys if key not in available]
            if missing_keys:
                raise KeyError(
                    f"Engram/PLE key(s) {missing_keys} listed in model.safetensors.index.json were not found in "
                    f"{st_file!r}."
                )
            if expected_keys:
                yield [(key, sf.get_tensor(key)) for key in expected_keys]
