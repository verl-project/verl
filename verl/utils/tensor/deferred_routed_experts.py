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
"""Deferred CPU packing helpers for Megatron R3 ``routed_experts`` jagged tensors."""

from __future__ import annotations

import logging
import os

import torch
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorData

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_ROUTE_ROWS = "_verl_route_rows"
_ROUTE_SOURCE = "_verl_route_source"


def should_defer_routed_experts(
    *,
    actor_strategy: str,
    router_replay_mode: str,
    defer_requested: bool,
    virtual_pipeline_model_parallel_size: int | None = None,
) -> bool:
    """Return whether Megatron R3 should defer ``routed_experts`` packing until micro-batch transfer.

    Temporarily disabled when VPP (``virtual_pipeline_model_parallel_size > 1``) is active because
    interleaved VPP reuses the same CPU micro-batch across virtual stages, which would repeat
    materialization for non-contiguous micro-batches.
    """
    if actor_strategy != "megatron" or router_replay_mode != "R3" or not defer_requested:
        return False

    if virtual_pipeline_model_parallel_size is not None and virtual_pipeline_model_parallel_size > 1:
        logger.warning(
            "Disabling router_replay.defer_routed_experts because virtual_pipeline_model_parallel_size=%s > 1.",
            virtual_pipeline_model_parallel_size,
        )
        return False

    return True


def defer_routed_experts(batch: TensorDict) -> TensorDict:
    """Keep the packed CPU ``routed_experts`` as shared metadata; only row ids participate in batch splits."""
    routes = batch.get("routed_experts", None)
    if (
        not isinstance(routes, torch.Tensor)
        or routes.layout != torch.jagged
        or routes.device.type != "cpu"
        or routes._ragged_idx != 1
        or routes.lengths() is not None
    ):
        return batch

    indexed = batch.exclude("routed_experts")
    indexed[_ROUTE_SOURCE] = NonTensorData(routes)
    indexed[_ROUTE_ROWS] = torch.arange(len(batch), device="cpu")
    return indexed


def materialize_routed_experts(batch: TensorDict) -> TensorDict:
    """Restore ``routed_experts`` for a micro-batch right before H2D transfer."""
    if _ROUTE_SOURCE not in batch.keys():
        return batch

    source = batch.get(_ROUTE_SOURCE).data
    rows = batch[_ROUTE_ROWS].tolist()
    values, offsets = source.values(), source.offsets()
    if rows and rows == list(range(rows[0], rows[0] + len(rows))):
        bounds = offsets[rows[0] : rows[-1] + 2]
        packed = values[int(bounds[0]) : int(bounds[-1])]
        local_offsets = bounds - bounds[0]
    else:
        starts = offsets[batch[_ROUTE_ROWS]]
        ends = offsets[batch[_ROUTE_ROWS] + 1]
        parts = [values[s:e] for s, e in zip(starts.tolist(), ends.tolist(), strict=True)]
        packed = torch.cat(parts) if parts else values[:0]
        local_offsets = torch.cat((offsets.new_zeros(1), (ends - starts).cumsum(0)))

    ready = batch.exclude(_ROUTE_SOURCE, _ROUTE_ROWS)
    ready["routed_experts"] = torch.nested.nested_tensor_from_jagged(packed, offsets=local_offsets)
    return ready
