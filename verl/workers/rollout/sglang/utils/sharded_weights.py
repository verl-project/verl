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
"""Helpers for ``sharded_nixl`` -> SGLang 1.0 weight ownership and bucketed IPC delivery.

Kept free of top-level ``sglang`` / ``uvicorn`` imports so CPU unit tests can exercise the
ownership rules, slab packer, fusion-group staging, and lockstep bucket dispatch directly.
"""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Optional

import torch
import torch.distributed as dist

from verl.utils.misc.py_functional import ensure_async_iterator
from verl.workers.rollout.base import RolloutLayout


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    # DictConfig supports .get and getattr; dataclasses support getattr.
    if hasattr(cfg, "get"):
        try:
            return cfg.get(key, default)
        except Exception:  # noqa: BLE001
            pass
    return getattr(cfg, key, default)


def _positive_int(val: Any) -> Optional[int]:
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return int(val)
    return None


def validate_sglang_sharded_nixl_config(engine_kwargs: Optional[Mapping[str, Any]]) -> None:
    """Fail fast when SGLang EPLB or non-trivial expert placement is enabled.

    With EPLB off, SGLang places routed experts contiguously across EP ranks
    (``[ep_rank * n_local, (ep_rank + 1) * n_local)``). EPLB or redundant experts
    break that static mapping, so reject them at startup.
    """
    if not engine_kwargs:
        return
    norm = {str(k).replace("-", "_"): v for k, v in engine_kwargs.items()}
    if bool(norm.get("enable_eplb", False)):
        raise NotImplementedError(
            "sharded_nixl with SGLang does not support EPLB (enable_eplb=True): "
            "dynamic expert rebalancing is incompatible with static RolloutLayout ownership"
        )
    redundant = norm.get("ep_num_redundant_experts", 0)
    if redundant is not None and int(redundant) > 0:
        raise NotImplementedError(f"sharded_nixl with SGLang does not support ep_num_redundant_experts={redundant}")
    init_loc = norm.get("init_expert_location", None)
    if init_loc is not None and str(init_loc).strip() not in ("", "trivial"):
        raise NotImplementedError(
            f"sharded_nixl with SGLang requires trivial expert placement, got init_expert_location={init_loc!r}"
        )


def get_sglang_pp_layer_range(
    num_hidden_layers: int,
    pp_rank: int,
    pp_size: int,
    pp_layer_partition: Optional[str] = None,
) -> tuple[int, int]:
    """Return ``(start_layer, end_layer)`` matching SGLang's ``get_pp_indices``."""
    if num_hidden_layers <= 0 or pp_size <= 0 or not (0 <= pp_rank < pp_size):
        raise ValueError(
            f"invalid PP arguments: num_hidden_layers={num_hidden_layers}, pp_rank={pp_rank}, pp_size={pp_size}"
        )
    if pp_layer_partition:
        parts = [int(x.strip()) for x in pp_layer_partition.split(",") if x.strip()]
        if len(parts) != pp_size or sum(parts) != num_hidden_layers:
            raise ValueError(
                f"invalid SGLANG_PP_LAYER_PARTITION={pp_layer_partition!r} for "
                f"pp_size={pp_size}, num_hidden_layers={num_hidden_layers}"
            )
        start = sum(parts[:pp_rank])
        return start, start + parts[pp_rank]

    base_layers = num_hidden_layers // pp_size
    remainder = num_hidden_layers % pp_size
    if pp_rank >= pp_size - remainder:
        without_extra = pp_size - remainder
        start = pp_rank * (base_layers + 1) - without_extra
        return start, start + base_layers + 1
    start = pp_rank * base_layers
    return start, start + base_layers


def compute_sglang_weight_ownership(
    config: Any,
    model_config: Any,
    rollout_rank: int,
    *,
    pd_role: Optional[str] = None,
) -> Optional[RolloutLayout]:
    """Compute a SGLang worker's :class:`RolloutLayout` from verl rollout/model config.

    Returns ``None`` when PD disaggregation is enabled (falling back to full ownership),
    matching the vLLM adapter's behavior.
    """
    if pd_role is not None:
        return None

    engine_kwargs = _cfg_get(config, "engine_kwargs", None) or {}
    sglang_kwargs = _cfg_get(engine_kwargs, "sglang", None) or {}
    validate_sglang_sharded_nixl_config(sglang_kwargs)

    tp_size = int(_cfg_get(config, "tensor_model_parallel_size", 1)) * int(_cfg_get(config, "data_parallel_size", 1))
    pp_size = int(_cfg_get(config, "pipeline_model_parallel_size", 1) or 1)
    ep_size = int(_cfg_get(config, "expert_parallel_size", 1) or 1)
    world_size = tp_size * pp_size
    if not (0 <= rollout_rank < world_size):
        raise ValueError(f"rollout_rank={rollout_rank} out of bounds for tp_size={tp_size}, pp_size={pp_size}")

    tp_rank = rollout_rank % tp_size
    pp_rank = rollout_rank // tp_size
    if ep_size > 1:
        if tp_size % ep_size != 0:
            raise ValueError(f"tp_size={tp_size} must be divisible by ep_size={ep_size}")
        ep_rank = tp_rank // (tp_size // ep_size)
    else:
        ep_rank = 0

    hf_config = _cfg_get(model_config, "hf_config", None)
    text_config = _cfg_get(hf_config, "text_config", None) or hf_config
    num_hidden_layers = _positive_int(_cfg_get(text_config, "num_hidden_layers", None))

    layer_range: Optional[tuple[int, int]] = None
    if pp_size > 1:
        if num_hidden_layers is None:
            raise ValueError("num_hidden_layers is required in hf_config when pipeline_model_parallel_size > 1")
        layer_range = get_sglang_pp_layer_range(
            num_hidden_layers,
            pp_rank,
            pp_size,
            pp_layer_partition=os.environ.get("SGLANG_PP_LAYER_PARTITION"),
        )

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
        start_layer, end_layer = layer_range if layer_range is not None else (0, num_hidden_layers)
        local_experts = {layer: list(local_ids) for layer in range(start_layer, end_layer)}

    return RolloutLayout(
        tp_size=tp_size,
        tp_rank=tp_rank,
        pp_size=pp_size,
        pp_rank=pp_rank,
        ep_size=ep_size,
        ep_rank=ep_rank,
        layer_range=layer_range,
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
    inputs are views over CuPy-backed NIXL staging buffers or CPU tensors, and reduces
    IPC handle count from O(num_tensors) to 1 per bucket.
    """
    if align <= 0 or align % 16 != 0:
        raise ValueError(f"align must be a positive multiple of 16, got {align}")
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
        # Clone views before the bucket ends so NIXL can safely reuse its staging buffer.
        held = tensor.clone() if tensor._base is not None else tensor
        slot = staged.setdefault(key, [])
        slot.append((name, held))
        if len(slot) >= expected_size:
            ready.extend(staged.pop(key))
    return ready


async def dispatch_sharded_weight_buckets(
    buckets: Any,
    *,
    is_leader: bool,
    leader_rank: int,
    group: Any,
    group_size: int,
    device: torch.device | int | str,
    serialize_fn: Callable[[list[tuple[str, torch.Tensor]]], bytes],
    send_fn: Callable[[list[bytes]], Awaitable[Any]],
    fusion_groups: tuple[tuple[str, ...], ...] = (),
    strip_name_fn: Optional[Callable[[str], str]] = None,
    preprocess_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    gather_object_fn: Optional[Callable[..., Any]] = None,
    broadcast_object_list_fn: Optional[Callable[..., Any]] = None,
) -> int:
    """Gather per-rank serialized slabs in bucket lockstep and post to the SGLang server.

    Every rank must iterate the exact same number of buckets; a bucket with no owned
    tensors still participates in ``gather_object`` and the post-HTTP status broadcast so
    no rank releases its IPC slab or ACKs NIXL before SGLang finishes loading the bucket.
    """
    gather_fn = gather_object_fn or dist.gather_object
    bcast_fn = broadcast_object_list_fn or dist.broadcast_object_list

    staged: dict[tuple[str, int], list[tuple[str, torch.Tensor]]] = {}
    posted_buckets = 0

    async for raw_bucket in ensure_async_iterator(buckets):
        items = [(strip_name_fn(name), t) for name, t in raw_bucket] if strip_name_fn is not None else list(raw_bucket)
        ready = stage_fusion_groups(items, staged, fusion_groups)
        if preprocess_fn is not None and ready:
            ready = [(name, preprocess_fn(t)) for name, t in ready]

        slab, packed = pack_tensors_into_slab(ready, device=device)
        serialized_local = serialize_fn(packed)
        has_data = len(packed) > 0

        gathered = [None for _ in range(group_size)] if is_leader else None
        gather_fn(
            obj=(has_data, serialized_local),
            object_gather_list=gathered,
            dst=leader_rank,
            group=group,
        )

        err: Optional[str] = None
        if is_leader and any(flag for flag, _ in gathered):
            try:
                await send_fn([blob for _, blob in gathered])
                posted_buckets += 1
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"

        # Keep slab alive until SGLang finishes loading this bucket and propagate any HTTP error.
        status = [err] if is_leader else [None]
        bcast_fn(status, src=leader_rank, group=group)
        del packed, slab, serialized_local
        if status[0] is not None:
            raise RuntimeError(f"SGLang sharded update_weights_from_tensor failed: {status[0]}")

    if staged:
        raise ValueError(f"fused parameter groups never completed in this sync: {sorted(staged)}")

    return posted_buckets
