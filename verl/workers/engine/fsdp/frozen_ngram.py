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

"""Frozen Qwen4 n-gram lookup shared by the local FSDP-Turbo ranks."""

import json
import logging
import os
import socket
import tempfile
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch import nn

_SUFFIX = ".ple.ple_embedding.ngram_embedding.weight"
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def _gather(value):
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, value)
    return reports


@contextmanager
def _check_ranks(stage):
    """Surface local I/O failures before peers enter the next collective."""
    error = None
    try:
        yield
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    errors = _gather(error)
    if any(errors):
        raise RuntimeError(f"Frozen n-gram {stage} failed: {errors}")


class FrozenNGramEmbedding(nn.Module):
    """Lookup on the host. Only the selected rows return to the accelerator."""

    def __init__(self, name, shape, num_parts, output_dtype):
        super().__init__()
        if type(num_parts) is not int or num_parts <= 0:
            raise ValueError(f"Invalid split_ngram_parts for {name}: {num_parts}")
        self.shape = shape
        self.output_dtype = output_dtype
        rows = shape[0]
        chunk = (rows + num_parts - 1) // num_parts
        if chunk * (num_parts - 1) >= rows:
            raise ValueError(f"Empty n-gram shard for {name}")
        self.parts = [
            (f"{name.removesuffix('.weight')}.shard_{i}.weight", start, min(start + chunk, rows))
            for i, start in enumerate(range(0, rows, chunk))
        ]
        # Deliberately neither a Parameter nor a buffer: .to(), FSDP, optimizer
        # and rollout sync must never materialize the full table on device.
        self.weight: torch.Tensor

    def forward(self, ids):
        return nn.functional.embedding(ids, self.weight).to(self.output_dtype)

    def map_weight(self, path):
        size = self.shape.numel()
        if os.stat(path).st_size != size * torch.bfloat16.itemsize:
            raise ValueError("Unexpected size for the shared n-gram table")
        self.weight = torch.from_file(path, shared=True, size=size, dtype=torch.bfloat16, device="cpu").view(self.shape)

    def load_shards(self, model_dir, weight_map):
        files = defaultdict(list)
        for key, start, stop in self.parts:
            files[weight_map[key]].append((key, start, stop))
        for filename, parts in files.items():
            with safe_open(Path(model_dir) / filename, framework="pt", device="cpu") as source:
                for key, start, stop in parts:
                    tensor = source.get_tensor(key)
                    if tensor.shape != self.weight[start:stop].shape or tensor.dtype != torch.bfloat16:
                        raise ValueError(f"Invalid n-gram shard {key}: {tensor.shape}, {tensor.dtype}")
                    self.weight[start:stop].copy_(tensor)


def _weight_map(model_dir):
    with (Path(model_dir) / "model.safetensors.index.json").open() as f:
        return json.load(f)["weight_map"]


def _load_regular_weights(model, model_dir, dtype, tables):
    """Let Transformers convert ordinary weights without merging the frozen shards."""
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.modeling_utils import LoadStateDictConfig

    weights = _weight_map(model_dir)
    deferred = {key for table in tables.values() for key, _, _ in table.parts}
    actual = {key for key in weights if ".ple.ple_embedding.ngram_embedding." in key}
    if actual != deferred:
        raise ValueError(f"Unexpected n-gram checkpoint layout: missing={deferred - actual}, extra={actual - deferred}")
    files = defaultdict(list)
    for key, filename in weights.items():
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
    if not tables.keys() <= info.missing_keys:
        raise ValueError("A deferred PLE table was unexpectedly loaded by Transformers")
    info.missing_keys.difference_update(tables)
    for name in tables:
        model.get_parameter(name)._is_hf_initialized = True
    info = model._finalize_model_loading(model, config, info)
    if info.missing_keys or info.mismatched_keys or info.conversion_errors or info.error_msgs:
        raise ValueError(f"Incomplete ordinary checkpoint load: {info}")
    if not all(model.get_parameter(name).is_meta for name in tables):
        raise RuntimeError("Unexpected full PLE allocation during HF load")
    model.set_use_kernels(False)


def init_frozen_ngram_model(model_cls, config, model_dir, dtype, output_dtype):
    """Detach meta embeddings before the ordinary model moves to the accelerator."""
    with _check_ranks("initialization"):
        with torch.device("meta"):
            model = model_cls._from_config(deepcopy(config), dtype=dtype).eval()
        tables = {
            name: FrozenNGramEmbedding(name, p.shape, config.text_config.split_ngram_parts, output_dtype)
            for name, p in model.named_parameters()
            if name.endswith(_SUFFIX)
        }
        if not tables:
            raise ValueError("No PLE lookup table found")
        if dist.get_rank() == 0:
            _load_regular_weights(model, model_dir, dtype, tables)
        for name, table in tables.items():
            model.set_submodule(name.removesuffix(".weight"), table)
    return model


def materialize_frozen_tables(model, model_dir):
    """One local writer per host. Unlink the backing files once every rank has mapped them."""
    host = socket.gethostname()
    owner = _gather(host).index(host)
    directory = os.getenv("VERL_NGRAM_DIR") or ("/dev/shm" if os.path.isdir("/dev/shm") else None)
    tables = [m for m in model.modules() if isinstance(m, FrozenNGramEmbedding)]
    layouts = _gather([(t.parts, t.shape) for t in tables])
    if not tables or any(layout != layouts[0] for layout in layouts):
        raise ValueError("Missing or inconsistent n-gram tables after FSDP wrapping")

    with ExitStack() as stack:
        paths = []
        with _check_ranks("checkpoint read"):
            if dist.get_rank() == owner:
                weights = _weight_map(model_dir)
                for table in tables:
                    file = stack.enter_context(tempfile.NamedTemporaryFile(dir=directory, prefix="verl-ngram-"))
                    paths.append(file.name)
                    size = table.shape.numel()
                    # Reserve space before touching the mapping to avoid SIGBUS on a full tmpfs.
                    if hasattr(os, "posix_fallocate"):
                        os.posix_fallocate(file.fileno(), 0, size * torch.bfloat16.itemsize)
                    else:
                        file.truncate(size * torch.bfloat16.itemsize)
                    table.map_weight(file.name)
                    table.load_shards(model_dir, weights)
        local_paths = _gather(paths)[owner]
        with _check_ranks("mapping"):
            if dist.get_rank() != owner:
                for table, path in zip(tables, local_paths, strict=True):
                    table.map_weight(path)
    logger.info("[Q4_NGRAM] rank=%d owner=%d frozen CPU tables=%d", dist.get_rank(), owner, len(tables))


def iter_frozen_weights(model):
    """Include the original BF16 shard names only in standalone HF exports."""
    for table in model.modules():
        if isinstance(table, FrozenNGramEmbedding):
            for key, start, stop in table.parts:
                yield key, table.weight[start:stop]
