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
"""Helpers for Engram / PLE n-gram embedding parameter detection and rollout safetensors loading."""

from __future__ import annotations

import fnmatch
import json
import logging
import os
import re
from collections.abc import Callable, Iterable, Iterator, Sequence

import torch

logger = logging.getLogger(__name__)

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
_ENGRAM_ROW_CHUNK_SUFFIX = re.compile(r"\.__rows_\d+$")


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
    clean_name = _ENGRAM_ROW_CHUNK_SUFFIX.sub("", _strip_wrapper_prefixes(name))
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


def has_unpreserved_device_engram_params(
    models_with_prefix: Iterable[tuple[torch.nn.Module, str]],
    sleep_preserve_parameter_names: Iterable[str] | None = None,
) -> bool:
    """Return True if any Engram/PLE table lives on an accelerator and is cleared by level-2 sleep."""
    preserve_patterns = tuple(sleep_preserve_parameter_names or ())
    for model, prefix in models_with_prefix:
        if model is None:
            continue
        for name, param in model.named_parameters():
            if not is_engram_table_param(name):
                continue
            if param.is_cpu:
                continue
            match_name = f"{prefix}{name}" if prefix else name
            if preserve_patterns and any(fnmatch.fnmatchcase(match_name, pat) for pat in preserve_patterns):
                continue
            return True
    return False


def _iter_bound_engram_checkpoint_modules(
    models: Iterable[torch.nn.Module],
) -> Iterator[torch.nn.Module]:
    """Yield Engram modules exposing a bound streaming checkpoint loader."""
    for model in models:
        if model is None or not hasattr(model, "modules"):
            continue
        for module in model.modules():
            if (
                callable(getattr(module, "load_checkpoint", None))
                and getattr(module, "_checkpoint_path", None) is not None
                and getattr(module, "_checkpoint_key", None) is not None
            ):
                yield module


def sync_engram_weights(
    models: Sequence[torch.nn.Module],
    model_path: str,
    load_batch: Callable[[list[tuple[str, torch.Tensor]]], None],
) -> tuple[bool, Callable[[], None] | None]:
    """Sync frozen Engram / PLE tables from local checkpoint shards.

    Returns ``(loaded_now, post_reload_callback)``:
    - If any module exposes a bound streaming checkpoint loader (``load_checkpoint`` +
      ``_checkpoint_path`` + ``_checkpoint_key``), returns ``(False, callback)`` so the
      caller invokes ``callback()`` after exiting vLLM's weight reload context. This
      avoids materializing full ~92 GiB tables in CPU RAM per worker and avoids running
      module-managed host/shared-memory loading inside layerwise reload hooks.
    - Otherwise streams matching ``safetensors`` shards immediately via ``load_batch``
      inside the active reload context and returns ``(True, None)`` (or ``(False, None)``
      when this rank owns no Engram / PLE parameters).
    """
    bound_modules = list(_iter_bound_engram_checkpoint_modules(models))
    if bound_modules:

        def _load_bound() -> None:
            for module in bound_modules:
                module.load_checkpoint(module._checkpoint_path, module._checkpoint_key)
            logger.info(f"Loaded {len(bound_modules)} Engram table(s) via bound streaming checkpoint loader")

        return False, _load_bound

    engram_params = find_model_engram_parameters(models)
    if not engram_params:
        return False, None

    loaded_count = 0
    for batch in iter_engram_safetensors_batches(
        model_path,
        local_layer_ids=extract_engram_layer_ids(engram_params),
    ):
        load_batch(batch)
        loaded_count += len(batch)

    if loaded_count == 0:
        raise RuntimeError(
            f"Rollout model expects Engram/PLE weights, but no matching tensors were found in safetensors "
            f"under {model_path!r}."
        )

    logger.info(f"Loaded {loaded_count} Engram/PLE tensor(s) from safetensors under {model_path!r}")
    return True, None


def _natural_sort_key(path: str) -> list[int | str]:
    return [int(part) if part.isdigit() else part for part in _NATURAL_SPLIT_PATTERN.split(os.path.basename(path))]


def _matches_local_layer(key: str, local_layer_ids: set[int] | None) -> bool:
    if local_layer_ids is None:
        return True
    match = _LAYER_ID_PATTERN.search(key)
    if match is None:
        return True
    return int(match.group(1)) in local_layer_ids


def _resolve_engram_safetensors_plan(
    model_name_or_path: str,
    *,
    local_layer_ids: set[int] | None = None,
) -> list[tuple[str, list[str]]]:
    """Resolve ``(safetensors_file_path, keys)`` for Engram / PLE tensors from ``model.safetensors.index.json``."""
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
        if is_engram_safetensors_key(key) and _matches_local_layer(key, local_layer_ids):
            keys_by_rel_file.setdefault(rel_file, []).append(key)

    return [
        (os.path.join(model_name_or_path, rel_file), keys)
        for rel_file, keys in sorted(keys_by_rel_file.items(), key=lambda item: _natural_sort_key(item[0]))
    ]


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
    from safetensors import safe_open

    plan = _resolve_engram_safetensors_plan(
        model_name_or_path,
        local_layer_ids=local_layer_ids,
    )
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


def load_dsv41_engram_rows(
    weights: Iterable[tuple[str, torch.Tensor]],
    model: torch.nn.Module,
) -> tuple[list[tuple[str, torch.Tensor]], set[str]]:
    """Refit each vLLM Engram head shard in place from bounded BF16 row chunks."""
    from verl.workers.qat.deepseek_v4 import quantize_fp8_per_row_tiles

    remaining: list[tuple[str, torch.Tensor]] = []
    loaded: set[str] = set()
    for name, weight in weights:
        if ".engram.embed.weight.__rows_" not in name:
            remaining.append((name, weight))
            continue
        base, row_start_str = name.rsplit(".__rows_", 1)
        row_start = int(row_start_str)
        mapper = getattr(model, "hf_to_vllm_mapper", None)
        mapped = mapper.apply_list([base])[0] if mapper is not None else base
        module = model.get_submodule(mapped.removesuffix(".weight"))
        if module.weight.is_meta:
            raise NotImplementedError(
                "Chunked DeepSeek-V4.1 Engram refit requires VLLM_RELOAD_MODE=direct (not layerwise)."
            )
        start = module.weight.engram_vocab_start
        end = start + module.weight.shape[0]
        left, right = max(start, row_start), min(end, row_start + weight.shape[0])
        if left < right:
            value = weight[left - row_start : right - row_start]
            scales = torch.empty(
                (value.shape[0], value.shape[1] // 32), device=value.device, dtype=torch.float8_e8m0fnu
            )
            fp8, scales = quantize_fp8_per_row_tiles(value, scales)
            module.weight.data[left - start : right - start].copy_(fp8)
            module.weight_scale_inv.data[left - start : right - start].copy_(scales.view(torch.uint8))
        loaded.update((mapped, mapped.removesuffix(".weight") + ".weight_scale_inv"))
    return remaining, loaded
