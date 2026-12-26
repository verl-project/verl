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
"""Helpers for ``sharded_p2p`` -> SGLang 1.0 weight ownership and bucketed IPC delivery.

Kept free of top-level ``sglang`` / ``uvicorn`` imports so CPU unit tests can exercise the
ownership rules, slab packer, fusion-group staging, and lockstep bucket dispatch directly.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from functools import partial
from typing import Any, Optional

import torch
import torch.distributed as dist

from verl.utils.misc.py_functional import ensure_async_iterator
from verl.workers.rollout.base import RolloutLayout

logger = logging.getLogger(__name__)


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    return cfg.get(key, default) if isinstance(cfg, Mapping) else getattr(cfg, key, default)


def _positive_int(val: Any) -> Optional[int]:
    return int(val) if isinstance(val, int) and not isinstance(val, bool) and val > 0 else None


def validate_sglang_sharded_p2p_config(config: Any) -> None:
    """Check the rollout topology and SGLang overrides before launching the server."""
    engine_kwargs = _cfg_get(config, "engine_kwargs", None) or {}
    kwargs = _cfg_get(engine_kwargs, "sglang", None) or {}
    norm = {str(k).replace("-", "_"): v for k, v in kwargs.items()}
    # SGLang 1.0 indexes IPC payloads by TP rank only and rejects DP replicas.
    if _cfg_get(config, "pipeline_model_parallel_size", 1) != 1 or norm.get("pp_size", 1) != 1:
        raise NotImplementedError("sharded_p2p with SGLang requires pipeline_model_parallel_size=1 (pp_size=1)")
    if _cfg_get(config, "data_parallel_size", 1) != 1 or norm.get("dp_size", 1) != 1:
        raise NotImplementedError("sharded_p2p with SGLang requires data_parallel_size=1 (dp_size=1)")
    if _cfg_get(_cfg_get(config, "disaggregation"), "enabled", False):
        raise NotImplementedError("sharded_p2p does not support SGLang PD disaggregation")
    tp_size = _cfg_get(config, "tensor_model_parallel_size", 1)
    ep_size = _cfg_get(config, "expert_parallel_size", 1)
    if ep_size not in (1, tp_size):
        raise NotImplementedError("sharded_p2p requires expert_parallel_size=1 or tensor_model_parallel_size")
    for key, size in (("tp_size", tp_size), ("ep_size", ep_size)):
        if norm.get(key, size) != size:
            raise ValueError(f"engine_kwargs.sglang.{key} must match rollout topology ({size})")

    if bool(norm.get("enable_eplb", False)):
        raise NotImplementedError(
            "sharded_p2p with SGLang does not support EPLB (enable_eplb=True): "
            "dynamic expert rebalancing is incompatible with static RolloutLayout ownership"
        )
    redundant = norm.get("ep_num_redundant_experts", 0)
    if redundant is not None and int(redundant) > 0:
        raise NotImplementedError(f"sharded_p2p with SGLang does not support ep_num_redundant_experts={redundant}")
    init_loc = norm.get("init_expert_location", None)
    if init_loc is not None and str(init_loc).strip() not in ("", "trivial"):
        raise NotImplementedError(
            f"sharded_p2p with SGLang requires trivial expert placement, got init_expert_location={init_loc!r}"
        )


def compute_sglang_weight_ownership(config: Any, model_config: Any, rollout_rank: int) -> RolloutLayout:
    """SGLang 1.0 with static EP owns a contiguous range of experts on each TP rank."""
    validate_sglang_sharded_p2p_config(config)
    tp_size = int(_cfg_get(config, "tensor_model_parallel_size", 1))
    ep_size = int(_cfg_get(config, "expert_parallel_size", 1))
    if not (0 <= rollout_rank < tp_size):
        raise ValueError(f"rollout_rank={rollout_rank} out of bounds for tp_size={tp_size}")
    ep_rank = rollout_rank if ep_size > 1 else 0

    hf_config = _cfg_get(model_config, "hf_config", None)
    text_config = _cfg_get(hf_config, "text_config", None) or hf_config
    num_hidden_layers = _positive_int(_cfg_get(text_config, "num_hidden_layers", None))

    num_experts = None
    for attr in ("num_experts", "num_local_experts", "n_routed_experts"):
        num_experts = _positive_int(_cfg_get(text_config, attr, None))
        if num_experts is not None:
            break

    local_experts: dict[int, list[int]] = {}
    if ep_size > 1 and num_experts is not None:
        if num_experts % ep_size != 0:
            raise ValueError(f"num_experts={num_experts} must be divisible by ep_size={ep_size}")
        if num_hidden_layers is None:
            raise ValueError("num_hidden_layers is required in hf_config when expert_parallel_size > 1")
        n_local = num_experts // ep_size
        local_ids = list(range(ep_rank * n_local, (ep_rank + 1) * n_local))
        local_experts = {layer: list(local_ids) for layer in range(num_hidden_layers)}

    return RolloutLayout(
        tp_size=tp_size,
        tp_rank=rollout_rank,
        ep_size=ep_size,
        ep_rank=ep_rank,
        local_experts=local_experts,
        wire_formats=["named_tensors"],
    )


def _align_up(x: int, align: int) -> int:
    return (x + align - 1) // align * align


def pack_tensors_into_slab(
    named_tensors: list[tuple[str, torch.Tensor]],
    device: torch.device | int | str,
    align: int = 256,
) -> tuple[Optional[torch.Tensor], list[tuple[str, torch.Tensor]]]:
    """Copy a bucket's tensors into one contiguous PyTorch-owned ``uint8`` slab.

    Packing into a single PyTorch GPU allocation ensures CUDA IPC export works even when
    inputs are views over CuPy-backed or external P2P staging buffers or CPU tensors, and reduces
    IPC handle count from O(num_tensors) to 1 per bucket.
    """
    if not named_tensors:
        return None, []

    detached = [(name, t.detach()) for name, t in named_tensors]
    total_bytes = 0
    for _name, t in detached:
        nbytes = t.numel() * t.element_size()
        if nbytes > 0:
            total_bytes += _align_up(nbytes, align)

    if total_bytes == 0:
        return None, [(name, t.to(device=device)) for name, t in detached]

    slab = torch.empty(total_bytes, dtype=torch.uint8, device=device)
    packed: list[tuple[str, torch.Tensor]] = []
    offset = 0
    for name, t in detached:
        nbytes = t.numel() * t.element_size()
        if nbytes == 0:
            packed.append((name, t.to(device=device)))
            continue
        src_u8 = t.contiguous().view(-1).view(torch.uint8)
        dst_u8 = slab[offset : offset + nbytes]
        dst_u8.copy_(src_u8, non_blocking=True)
        packed.append((name, dst_u8.view(t.dtype).view(t.shape)))
        offset += _align_up(nbytes, align)

    if slab.device.type != "cpu":
        from verl.utils.distributed.device import get_torch_device

        get_torch_device().synchronize()
    return slab, packed


def _fusion_key(name: str, groups: tuple[tuple[str, ...], ...]):
    matches = [
        (index, suffix, len(group)) for index, group in enumerate(groups) for suffix in group if name.endswith(suffix)
    ]
    if len(matches) > 1:
        raise ValueError(f"{name!r} matches multiple fusion groups: {matches}")
    if not matches:
        return None
    index, suffix, size = matches[0]
    return name[: -len(suffix)], index, size


def stage_fusion_groups(
    items: list[tuple[str, torch.Tensor]],
    staged: dict[tuple[str, int], list[tuple[str, torch.Tensor]]],
    fusion_groups: tuple[tuple[str, ...], ...],
) -> list[tuple[str, torch.Tensor]]:
    """Hold incomplete fusion-group members across buckets without pinning staging buffers."""
    if not fusion_groups:
        return items

    ready: list[tuple[str, torch.Tensor]] = []
    for name, tensor in items:
        match = _fusion_key(name, fusion_groups)
        if match is None:
            ready.append((name, tensor))
            continue
        prefix, group_index, expected_size = match
        key = (prefix, group_index)
        # Clone views before the bucket ends so P2P can safely reuse its staging buffer.
        held = tensor.clone()
        slot = staged.setdefault(key, [])
        slot.append((name, held))
        if len(slot) >= expected_size:
            ready.extend(staged.pop(key))
    return ready


async def run_on_tp_leader(operation: Callable[[], Awaitable[Any]], *, group: Any, leader_rank: int) -> None:
    """Keep all TP ranks in the same session phase, including on HTTP failure."""
    status = [None]
    if dist.get_rank() == leader_rank:
        try:
            await operation()
        except (Exception, asyncio.CancelledError) as exc:
            status[0] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(status, src=leader_rank, group=group)
    if status[0] is not None:
        raise RuntimeError(f"SGLang sharded weight update failed: {status[0]}")


async def run_tp_leader_session(
    *,
    begin_fn: Callable[[], Awaitable[Any]],
    body_fn: Callable[[], Awaitable[Any]],
    end_fn: Callable[[], Awaitable[Any]],
    group: Any,
    leader_rank: int,
) -> Any:
    """Run a leader-managed weight-update session, closing best-effort on failure.

    Opening inside ``try`` ensures that a ``begin_fn`` timeout/retry failure which left a
    server-side session open still attempts ``end_fn`` without masking the original error,
    while preserving strict error propagation from ``end_fn`` on the success path.
    """

    async def _best_effort_end() -> None:
        try:
            await end_fn()
        except Exception as exc:  # noqa: BLE001
            logger.warning("SGLang sharded weight update best-effort end failed after error: %s", exc)

    succeeded = False
    try:
        await run_on_tp_leader(begin_fn, group=group, leader_rank=leader_rank)
        result = await body_fn()
        succeeded = True
        return result
    finally:
        await run_on_tp_leader(end_fn if succeeded else _best_effort_end, group=group, leader_rank=leader_rank)


async def dispatch_sharded_weight_buckets(
    buckets: Any,
    *,
    leader_rank: int,
    group: Any,
    device: torch.device | int | str,
    serialize_fn: Callable[[list[tuple[str, torch.Tensor]]], bytes],
    send_fn: Callable[[list[bytes]], Awaitable[Any]],
    fusion_groups: tuple[tuple[str, ...], ...] = (),
    strip_name_fn: Optional[Callable[[str], str]] = None,
    preprocess_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> int:
    """Post one heterogeneous TP payload per nonempty bucket, keeping IPC slabs alive until HTTP completes."""
    group_size = dist.get_world_size(group)
    is_leader = dist.get_rank() == leader_rank
    staged: dict[tuple[str, int], list[tuple[str, torch.Tensor]]] = {}
    posted_buckets = 0
    iterator = ensure_async_iterator(buckets)

    async def post_bucket(gathered):
        for rank, (failure, _) in enumerate(gathered):
            if failure is not None:
                raise RuntimeError(f"TP rank {rank} failed serializing weight bucket: {failure}")
        await send_fn([blob for _, blob in gathered])

    while True:
        # Advancing the iterator ACKs the preceding bucket and verifies this rank's
        # next P2P slices. A peer may fail here while others have a valid bucket.
        error = None
        done = False
        slab, packed = None, []
        try:
            raw_bucket = await anext(iterator, None)
            done = raw_bucket is None
            if done:
                if staged:
                    raise ValueError(f"fused parameter groups never completed in this sync: {sorted(staged)}")
            else:
                items = [(strip_name_fn(n), t) for n, t in raw_bucket] if strip_name_fn else raw_bucket
                ready = stage_fusion_groups(items, staged, fusion_groups)
                if preprocess_fn:
                    ready = [(name, preprocess_fn(t)) for name, t in ready]
                slab, packed = pack_tensors_into_slab(ready, device=device)
        except (Exception, asyncio.CancelledError) as exc:
            error = f"{type(exc).__name__}: {exc}"

        # Do not export CUDA IPC handles until all ranks can participate. A handle
        # that is never opened by a consumer can pin its producer allocation.
        states = [None] * group_size
        dist.all_gather_object(states, (error, done, bool(packed)), group=group)
        for rank, (failure, _, _) in enumerate(states):
            if failure is not None:
                raise RuntimeError(f"SGLang TP rank {rank} failed preparing weight bucket: {failure}")
        if any(end for _, end, _ in states):
            if not all(end for _, end, _ in states):
                raise RuntimeError("SGLang TP ranks received different numbers of weight buckets")
            return posted_buckets
        if not any(has_data for _, _, has_data in states):
            continue

        try:
            payload = (None, serialize_fn(packed))
        except (Exception, asyncio.CancelledError) as exc:
            payload = (f"{type(exc).__name__}: {exc}", None)

        gathered = [None] * group_size if is_leader else None
        dist.gather_object(payload, object_gather_list=gathered, dst=leader_rank, group=group)

        await run_on_tp_leader(partial(post_bucket, gathered), group=group, leader_rank=leader_rank)
        posted_buckets += 1
        del packed, slab, payload, gathered
