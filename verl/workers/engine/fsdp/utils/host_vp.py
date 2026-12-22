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
    iter_indexed_safetensors_batches,
    load_engram_table_rows,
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


def _frozen_embeddings(model):
    tables = {}
    for key, _ in model.named_parameters():
        if not is_engram_table_param(key):
            continue
        if not key.endswith(".weight"):
            raise ValueError(f"Frozen Host VP does not support quantized table parameters: {key}")
        tables[key] = model.get_submodule(key.removesuffix(".weight"))
    return tables


def init_host_vp_model(model_cls, config, model_dir, dtype, vp_plan):
    """Use the public HF loader for ordinary weights and defer the large lookup tables."""
    from fsdp_turbo.distributed.vocab_parallel import get_vp_modules

    with _check_ranks("initialization"):
        with torch.device("meta"):
            model = model_cls(deepcopy(config)).eval()
        tables = _frozen_embeddings(model)
        if not tables or set(tables.values()) != set(get_vp_modules(model, vp_plan)):
            raise ValueError("The Host VP plan must match exactly the frozen embedding tables")

        if dist.get_rank() == 0:
            state = {}
            for batch in iter_indexed_safetensors_batches(model_dir, include=lambda k: not is_engram_table_param(k)):
                state.update(batch)
            # A scalar view with zero strides supplies the expected shape without allocating
            # or randomly initializing the full table. It is replaced before any forward.
            for key, embedding in tables.items():
                state[key] = torch.zeros((), dtype=dtype, device="cpu").expand(embedding.weight.shape)
            model, info = model_cls.from_pretrained(
                None, config=config, dtype=dtype, state_dict=state, use_kernels=False, output_loading_info=True
            )
            if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"] or info.get("conversion_errors"):
                raise ValueError(f"Incomplete ordinary checkpoint load: {info}")

        for key, embedding in tables.items():
            module = model.get_submodule(key.removesuffix(".weight"))
            weight = torch.empty(embedding.weight.shape, device="meta", dtype=dtype)
            module.weight = torch.nn.Parameter(weight, requires_grad=False)
    return model


def iter_frozen_weights(model_dir):
    """Stream the frozen tables on the HF writer after all ranks drain the collective weights."""
    # All ranks must learn about a failed read before the checkpoint completion barrier.
    with _check_ranks("HF export"):
        if dist.get_rank() == 0:
            for batch in iter_indexed_safetensors_batches(model_dir, include=is_engram_table_param):
                yield from batch


def prepare_host_vp_tables(model, full_state):
    """Exclude frozen tables from the FSDP broadcast before Turbo allocates CPU shards."""
    tables = _frozen_embeddings(model)
    for key, embedding in tables.items():
        del full_state[key]
        # Restore the checkpoint dtype after the parent's model-wide cast.
        embedding.to(dtype=torch.bfloat16)
    return tables


@torch.no_grad()
def load_host_vp_tables(tables, model_dir):
    """Copy only file rows owned by the current Host VP rank into Turbo's CPU shards."""
    with _check_ranks("loading"):
        targets = {}
        for key, embedding in tables.items():
            weight = embedding.weight
            if weight.requires_grad or not weight.is_cpu or not hasattr(embedding, "vp_prefetch"):
                raise ValueError(f"Expected frozen Host VP with prefetch for {key}")
            local = weight.to_local()
            if local.is_meta:
                raise ValueError(f"Expected a materialized Host VP shard for {key}")
            start = embedding._vp_vocab_start_index
            targets[key] = (local, start, weight.size(0))

        load_engram_table_rows(model_dir, targets)
        for embedding in tables.values():
            # Keep Turbo's lookup and prefetch, but exclude the immutable DTensor from
            # .to(), optimizers, training checkpoints and rollout's full_tensor() path.
            weight = embedding.weight
            del embedding.weight
            embedding.weight = weight.detach()
    logger.info("[Host VP] rank=%d frozen CPU tables=%d", dist.get_rank(), len(tables))
