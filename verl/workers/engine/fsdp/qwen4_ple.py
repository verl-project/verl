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

"""Load Qwen4 PLE and describe its live rollout layout."""

import json
import logging
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch.distributed.tensor import DTensor


@lru_cache(maxsize=16)
def _weight_map(model_dir):
    root = Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        weights = json.loads(index_path.read_text())["weight_map"]
    else:
        candidates = list(root.glob("*.safetensors"))
        if len(candidates) != 1:
            raise ValueError(f"Expected a safetensors index or a single weights file in {root}")
        with safe_open(candidates[0], framework="pt", device="cpu") as checkpoint:
            weights = dict.fromkeys(checkpoint.keys(), candidates[0].name)
    if not isinstance(weights, dict):
        raise ValueError("Expected a safetensors weight_map dictionary")
    return weights


class _PLELayout(NamedTuple):
    source: tuple[tuple[str, int, int], ...]
    rollout: tuple[tuple[str, int, int], ...]


@lru_cache(maxsize=16)
def checkpoint_parts(model_dir, name, rows, width, expected_parts):
    """Validate HF headers once for both local loading and live VP export."""
    if type(expected_parts) is not int or expected_parts <= 0:
        raise ValueError(f"Invalid split_ngram_parts for {name}: {expected_parts}")
    chunk = (rows + expected_parts - 1) // expected_parts
    if chunk * (expected_parts - 1) >= rows:
        raise ValueError(f"Empty PLE output part for {rows} rows and split_ngram_parts={expected_parts}")
    prefix = name.removesuffix(".weight") + ".shard_"
    rollout = tuple(
        (f"{prefix}{i}.weight", start, min(chunk, rows - start)) for i, start in enumerate(range(0, rows, chunk))
    )
    weights = _weight_map(model_dir)
    keys = {key for key in weights if key.startswith(prefix) and key.endswith(".weight")}
    direct = name in weights
    if direct and keys:
        raise ValueError(f"Mixed direct and sharded Qwen4 PLE weights for {name}")
    if not direct and keys != {key for key, _, _ in rollout}:
        raise ValueError(f"Expected {expected_parts} consecutively numbered Qwen4 PLE shards for {name}")

    source = ((name, 0, rows),) if direct else rollout
    files = defaultdict(list)
    for key, _, size in source:
        files[weights[key]].append((key, size))
    dtypes = ("BF16", "F32") if direct else ("BF16",)
    for filename, entries in files.items():
        with safe_open(Path(model_dir) / filename, framework="pt", device="cpu") as checkpoint:
            for key, size in entries:
                header = checkpoint.get_slice(key)
                shape, dtype = tuple(header.get_shape()), header.get_dtype()
                if shape != (size, width) or dtype not in dtypes:
                    raise ValueError(f"Invalid Qwen4 PLE weight {key}: shape={shape}, dtype={dtype}")
    return _PLELayout(source, rollout)


def iter_ple_shards(name, param, model_dir, expected_parts, device):
    """Defer VP header reads until Turbo can propagate failures to all ranks."""
    from fsdp_turbo.distributed.vocab_parallel import iter_vocab_weight_parts

    def distributed_parts():
        yield from checkpoint_parts(model_dir, name, *param.shape, expected_parts).rollout

    if isinstance(param, DTensor):
        parts = distributed_parts()
    else:
        parts = checkpoint_parts(model_dir, name, *param.shape, expected_parts).source
        if parts[0][0] == name:
            yield name, param
            return
    yield from iter_vocab_weight_parts(param, parts, device=device, dtype=torch.bfloat16)


def restore_ple_device(model: torch.nn.Module) -> None:
    """Restore non-FSDP PLE shards to their VP mesh after whole-model CPU offload."""
    for name, embedding in model.named_modules():
        if not name.endswith(".ple.ple_embedding.ngram_embedding"):
            continue
        weight = embedding.weight
        # DTensor.to_local() sends gradients to the mesh device, even for a CPU shard.
        if isinstance(weight, DTensor) and weight.device.type != weight.device_mesh.device_type:
            embedding.to(weight.device_mesh.device_type)


_PLE_SUFFIX = ".ple.ple_embedding.ngram_embedding.weight"
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


@contextmanager
def _check_ranks(stage, *, tables=None):
    """Report a local failure on every rank before the next collective."""
    error = None
    try:
        yield
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, (error, tables))
    errors = [message for message, _ in reports]
    if any(errors):
        raise ValueError(f"Qwen4 {stage} failed: {errors}")
    if any(names != tables for _, names in reports):
        raise ValueError(f"Qwen4 {stage} failed: PLE tables differ across ranks")


def load_regular_hf_weights(model, model_dir, dtype):
    """Use Transformers 5.26's normal converters while PLE remains on meta."""
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.modeling_utils import LoadStateDictConfig

    names = {name: param for name, param in model.named_parameters() if name.endswith(_PLE_SUFFIX)}
    if not names or any(not table.is_meta for table in names.values()):
        raise ValueError("Expected deferred meta PLE tables")
    count = model.config.text_config.split_ngram_parts
    deferred = {
        key
        for name, table in names.items()
        for key, _, _ in checkpoint_parts(model_dir, name, *table.shape, count).source
    }
    files = defaultdict(list)
    for key, filename in _weight_map(model_dir).items():
        if key not in deferred:
            files[filename].append(key)
    config = LoadStateDictConfig(
        pretrained_model_name_or_path=str(model_dir),
        dtype=dtype,
        dtype_plan=model._get_dtype_plan(dtype),
        weight_mapping=get_model_conversion_mapping(model, None, None),
        use_safetensors=True,
    )
    with ExitStack() as stack:
        state = {}
        for filename, keys in files.items():
            source = stack.enter_context(safe_open(Path(model_dir) / filename, framework="pt", device="cpu"))
            for key in keys:
                state[key] = source.get_slice(key)
        info, _ = model._load_pretrained_model(model, state, None, config)
    # HF would otherwise allocate and randomize the deferred full parameter.
    if not set(names).issubset(info.missing_keys):
        raise ValueError("A deferred PLE table was unexpectedly loaded by Transformers")
    info.missing_keys.difference_update(names)
    for table in names.values():
        table._is_hf_initialized = True
    info = model._finalize_model_loading(model, config, info)
    if info.missing_keys or info.mismatched_keys or info.conversion_errors or info.error_msgs:
        raise ValueError(f"Incomplete ordinary checkpoint load: {info}")
    if not all(model.get_parameter(name).is_meta for name in names):
        raise RuntimeError("Unexpected full PLE allocation during HF load")
    model.set_use_kernels(False)
    logger.info("[Q4_VP_INIT] rank=0 deferred=%d HF keys, tables=%d on meta", len(deferred), len(names))


def init_ple_model(model_cls, config, model_dir, dtype):
    """Build the same meta model on all ranks and load only regular HF weights on rank zero."""
    with _check_ranks("HF initialization"):
        with torch.device("meta"):
            model = model_cls._from_config(deepcopy(config), dtype=dtype).eval()
        if dist.get_rank() == 0:
            load_regular_hf_weights(model, model_dir, dtype)
    return model


def materialize_ple_shards(model):
    """Materialize rank zero's local meta shards before verl calls model.to(device)."""
    with _check_ranks("VP materialization"):
        tables = [(key, param) for key, param in model.named_parameters() if key.endswith(_PLE_SUFFIX)]
        if not tables:
            raise ValueError("No PLE table after Turbo wrapping")
        for name, param in tables:
            if not isinstance(param, DTensor) or not param.is_meta:
                raise ValueError(f"Expected a meta VP DTensor for {name}")
            if dist.get_rank() == 0:
                model.get_submodule(name.removesuffix(".weight")).to_empty(
                    device=param.device_mesh.device_type, recurse=False
                )


@torch.no_grad()
def load_state_dict_with_sharded_ple(model, full_state, *, options, model_dir, expected_parts):
    """Restore ordinary DCP weights, then read this rank's PLE rows from the original files."""
    from dataclasses import replace

    from fsdp_turbo.distributed.vocab_parallel import load_vocab_weight_
    from torch.distributed.checkpoint.state_dict import set_model_state_dict

    state = model.state_dict(keep_vars=True)
    names = sorted(name for name in state if name.endswith(_PLE_SUFFIX))
    with _check_ranks("ordinary state validation", tables=names):
        if not names or not options.full_state_dict or not options.broadcast_from_rank0:
            raise ValueError("Expected full-state broadcast and PLE tables")
        if dist.get_rank() == 0:
            missing = set(state) - set(full_state)
            unexpected = set(full_state) - set(state)
            if missing or unexpected:
                raise ValueError(f"State dict mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
        if any(not isinstance(state[name], DTensor) for name in names):
            raise ValueError("Expected VP DTensors for all PLE tables")
    regular = {name: value for name, value in full_state.items() if name not in names}
    result = set_model_state_dict(model, regular, options=replace(options, strict=False))
    with _check_ranks("local row loading preparation"):
        missing = set(result.missing_keys) - set(names)
        if missing or result.unexpected_keys:
            raise RuntimeError(f"State dict mismatch: missing={sorted(missing)}, unexpected={result.unexpected_keys}")
        state = model.state_dict(keep_vars=True)
        weights = _weight_map(model_dir)
        # No worker may enter Turbo's VP collective until all headers are available.
        layouts = {name: checkpoint_parts(model_dir, name, *state[name].shape, expected_parts).source for name in names}

    for name, layout in layouts.items():
        with _check_ranks(f"local row loading for {name}"):
            weight = state[name]
            with ExitStack() as stack:
                handles = {}

                def read_rows(key, start, stop, handles=handles, stack=stack):
                    filename = weights[key]
                    if filename not in handles:
                        opened = safe_open(Path(model_dir) / filename, framework="pt", device="cpu")
                        handles[filename] = stack.enter_context(opened)
                    return handles[filename].get_slice(key)[start:stop]

                rows = load_vocab_weight_(weight, layout, read_rows)
                logger.info(
                    "[Q4_VP_INIT] rank=%s table=%s rows=%d files=%d dtype=%s",
                    dist.get_rank(),
                    name,
                    rows,
                    len(handles),
                    weight.dtype,
                )
    return result
