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

"""Checkpoint bridge for immutable embeddings sharded by Turbo Host VP."""

import logging
from contextlib import contextmanager
from copy import deepcopy

import torch
import torch.distributed as dist

from verl.utils.tensor.engram import (
    is_engram_table_param,
    iter_engram_safetensors_batches,
    iter_indexed_safetensors_batches,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


@contextmanager
def _check_ranks(stage):
    """Propagate a local I/O error before peers enter the next collective."""
    error = None
    try:
        yield
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f"Frozen Host VP {stage} failed: {errors}")


def init_host_vp_model(model_cls, config, model_dir, dtype, vp_plan):
    """Use the public HF loader for ordinary weights and defer the large lookup tables."""
    from fsdp_turbo.distributed.vocab_parallel import get_vp_modules

    with _check_ranks("initialization"):
        with torch.device("meta"):
            model = model_cls(deepcopy(config)).eval()
        tables = {name: p.shape for name, p in model.named_parameters() if is_engram_table_param(name)}
        embeddings = {model.get_submodule(key.removesuffix(".weight")) for key in tables}
        if not tables or embeddings != set(get_vp_modules(model, vp_plan)):
            raise ValueError("The Host VP plan must match exactly the frozen embedding tables")

        if dist.get_rank() == 0:
            state = {}
            for batch in iter_indexed_safetensors_batches(model_dir, include=lambda k: not is_engram_table_param(k)):
                state.update(batch)
            # A scalar view with zero strides supplies the expected shape without allocating
            # or randomly initializing the full table. It is replaced before any forward.
            for key, shape in tables.items():
                state[key] = torch.zeros((), dtype=dtype, device="cpu").expand(shape)
            model, info = model_cls.from_pretrained(
                None, config=config, dtype=dtype, state_dict=state, use_kernels=False, output_loading_info=True
            )
            if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"] or info.get("conversion_errors"):
                raise ValueError(f"Incomplete ordinary checkpoint load: {info}")

        for key, shape in tables.items():
            module = model.get_submodule(key.removesuffix(".weight"))
            module.weight = torch.nn.Parameter(torch.empty(shape, device="meta", dtype=dtype), requires_grad=False)
    return model


def iter_frozen_weights(model_dir):
    """Stream immutable HF rows from the original checkpoint, leaving hash buffers to FSDP."""
    for batch in iter_engram_safetensors_batches(model_dir):
        for key, value in batch:
            if is_engram_table_param(key):
                yield key, value


@torch.no_grad()
def load_host_vp_tables(tables, model_dir, num_parts):
    """Copy only file rows owned by the current Host VP rank into Turbo's CPU shards."""
    with _check_ranks("loading"):
        if not tables or type(num_parts) is not int or num_parts <= 0:
            raise ValueError("Expected Host VP lookup tables and a positive split_ngram_parts")
        parts = {}
        for key, embedding in tables.items():
            weight = embedding.weight
            if weight.requires_grad or not weight.is_cpu or not hasattr(embedding, "vp_prefetch"):
                raise ValueError(f"Expected frozen Host VP with prefetch for {key}")
            local = weight.to_local()
            if local.is_meta or local.dtype != torch.bfloat16:
                raise ValueError(f"Expected a materialized BF16 Host VP shard for {key}")
            start = embedding._vp_vocab_start_index
            rows, width = weight.shape
            chunk = (rows + num_parts - 1) // num_parts
            if chunk * (num_parts - 1) >= rows:
                raise ValueError(f"Empty checkpoint shard for {key}")
            for i, offset in enumerate(range(0, rows, chunk)):
                name = f"{key.removesuffix('.weight')}.shard_{i}.weight"
                parts[name] = (local, start, offset, min(chunk, rows - offset), width)
            # Keep Turbo's lookup and prefetch, but exclude the immutable DTensor from
            # .to(), optimizers, training checkpoints and rollout's full_tensor() path.
            del embedding.weight
            embedding.weight = weight.detach()

        for key, source in iter_frozen_weights(model_dir):
            if key not in parts:
                raise ValueError(f"Unexpected Host VP shard: {key}")
            local, start, offset, size, width = parts.pop(key)
            if source.shape != (size, width) or source.dtype != torch.bfloat16:
                raise ValueError(f"Invalid Host VP shard {key}: {source.shape}, {source.dtype}")
            left, right = max(start, offset), min(start + local.size(0), offset + size)
            if left < right:
                local[left - start : right - start].copy_(source[left - offset : right - offset])
        if parts:
            raise ValueError(f"Missing Host VP shards: {list(parts)}")
    logger.info("[Host VP] rank=%d frozen CPU tables=%d", dist.get_rank(), len(tables))
