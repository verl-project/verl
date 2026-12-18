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
"""Bounded-memory FP32 master-weight streaming export for Megatron-Core.

In mixed-precision Megatron training (``params_dtype=bfloat16`` / ``float16``),
``self.module`` holds narrowed working weights while the optimizer owns the true
FP32 master weights (sharded across ``dp_cp`` / ``expt_dp`` in
``DistributedOptimizer``, or replicated per rank in
``Float16OptimizerWithFloat16Params``).  Matching ``FSDPEngine`` and
``VeOmniEngine``, ``MegatronEngine`` exports FP32 master weights by default for
rollout weight refit (both full-precision/BF16 rollouts where FP32 layers such
as MoE routers stay exact, and quantized rollouts where ``FP32 -> BF16 -> Quant``
double rounding is avoided).

This module reconstructs local model-parallel parameter shards directly in FP32
from the optimizer's master weights in bounded-memory coalesced blocks (default
128 MiB) and binds them lazily onto Megatron-Bridge ``WeightConversionTask``
entries with ``weight_dtype=None``.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass, fields, is_dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from verl.utils.distributed.device import get_device_id, get_device_name, get_nccl_backend

logger = logging.getLogger(__name__)

DEFAULT_MASTER_STAGING_BYTES = 128 << 20


@dataclass(frozen=True)
class _ParamShardSlices:
    """Per-DP-rank ``(start, end)`` element offsets within a flattened local parameter."""

    param: torch.nn.Parameter
    ranks: tuple[tuple[int, int], ...]
    local_master: torch.Tensor | None = None


@dataclass(frozen=True)
class _MasterGatherBlock:
    """Contiguous slice ``tasks[start:stop]`` whose selected params share one optimizer owner."""

    start: int
    stop: int
    owner: Any
    plans: tuple[_ParamShardSlices, ...]
    staging_bytes: int


def _iter_sub_optimizers(optimizer: Any) -> tuple[Any, ...]:
    if optimizer is None:
        return ()
    chained = getattr(optimizer, "chained_optimizers", None)
    if chained is not None:
        return tuple(chained)
    return (optimizer,)


def _is_distrib_optimizer(candidate: Any) -> bool:
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    return isinstance(candidate, DistributedOptimizer)


def _is_float16_optimizer(candidate: Any) -> bool:
    from megatron.core.optimizer.optimizer import Float16OptimizerWithFloat16Params

    return isinstance(candidate, Float16OptimizerWithFloat16Params)


def _is_layer_wise_optimizer(candidate: Any) -> bool:
    if candidate is None:
        return False
    try:
        from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer

        if isinstance(candidate, LayerWiseDistributedOptimizer):
            return True
    except ImportError:
        pass
    return any(cls.__name__ == "LayerWiseDistributedOptimizer" for cls in type(candidate).__mro__)


def _supports_fp32_master_sub_optimizer(candidate: Any) -> bool:
    if _is_layer_wise_optimizer(candidate):
        return False
    if getattr(candidate, "is_stub_optimizer", False):
        return True
    cfg = getattr(candidate, "config", None)
    if cfg is None:
        return False
    # Note: OptimizerConfig.store_param_remainders defaults to True in Megatron-Core >=0.13
    # even when use_precision_aware_optimizer=False (where Megatron ignores it and allocates
    # full FP32 master weights). Gate on the actual precision-aware / offload / layer-wise mode flags.
    if (
        getattr(cfg, "use_precision_aware_optimizer", False)
        or getattr(cfg, "use_precision_aware_optimizer_no_fp8_or_ds_fp8", False)
        or getattr(cfg, "optimizer_cpu_offload", False)
        or getattr(cfg, "use_layer_wise_distributed_optimizer", False)
    ):
        return False
    ddp_cfg = getattr(candidate, "ddp_config", None)
    if ddp_cfg is not None and (
        getattr(ddp_cfg, "use_megatron_fsdp", False) or getattr(ddp_cfg, "use_layer_wise_param_layout", False)
    ):
        return False
    return _is_distrib_optimizer(candidate) or _is_float16_optimizer(candidate)


def can_export_fp32_master_weights(optimizer: Any, *, allow_all_stub: bool = False) -> bool:
    """Return True when ``optimizer`` exposes conventional FP32 master weights."""
    if optimizer is None or _is_layer_wise_optimizer(optimizer):
        return False
    outer_cfg = getattr(optimizer, "config", None)
    if outer_cfg is not None and getattr(outer_cfg, "use_layer_wise_distributed_optimizer", False):
        return False
    subs = _iter_sub_optimizers(optimizer)
    if not subs:
        return False
    has_live = False
    for sub in subs:
        if not _supports_fp32_master_sub_optimizer(sub):
            return False
        if not getattr(sub, "is_stub_optimizer", False):
            has_live = True
    return True if allow_all_stub else has_live


def world_can_export_fp32_master_weights(optimizer: Any, device: torch.device | None = None) -> bool:
    """Resolve WORLD-consistent FP32 master export eligibility across pipeline/expert ranks.

    All ranks must carry only supported conventional/stub sub-optimizers, and at least one rank
    in WORLD must hold a live (non-stub) optimizer so stub-only pipeline stages stay in lockstep.
    """
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return can_export_fp32_master_weights(optimizer)
    all_supported = can_export_fp32_master_weights(optimizer, allow_all_stub=True)
    has_live = can_export_fp32_master_weights(optimizer, allow_all_stub=False)
    backend = dist.get_backend()
    if backend == get_nccl_backend():
        flag_device = (
            device
            if device is not None and device.type == get_device_name()
            else torch.device(get_device_name(), get_device_id())
        )
    else:
        flag_device = torch.device("cpu")
    flags = torch.tensor([int(not all_supported), int(has_live)], dtype=torch.int32, device=flag_device)
    dist.all_reduce(flags, op=dist.ReduceOp.MAX)
    return int(flags[0].item()) == 0 and int(flags[1].item()) > 0


def _copy_mp_attrs(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    for attr in ("tensor_model_parallel", "partition_dim", "partition_stride", "allreduce", "sequence_parallel"):
        if hasattr(src, attr):
            setattr(dst, attr, getattr(src, attr))
    return dst


def _index_distrib_buffers(optim: Any) -> dict[torch.nn.Parameter, tuple[int, int, Any]]:
    """Map every model parameter in ``optim.buffers`` to ``(start, end, bucket)``."""
    index: dict[torch.nn.Parameter, tuple[int, int, Any]] = {}
    for buffer in optim.buffers:
        if buffer.data_parallel_group is not optim.data_parallel_group:
            raise ValueError("DistributedOptimizer and ParamAndGradBuffer have different data_parallel_group")
        for param, (start, end, bucket_id) in buffer.param_index_map.items():
            if param in index:
                raise ValueError("Model parameter occurs in multiple DistributedOptimizer buffers")
            index[param] = (start, end, buffer.buckets[bucket_id])
    return index


def _index_distrib_local_masters(optim: Any) -> dict[torch.nn.Parameter, torch.Tensor] | None:
    """Map local model parameters to their 1-to-1 local FP32 master shards on ``DistributedOptimizer``.

    ``DistributedOptimizer._build_model_and_main_param_groups`` reorders ``orig_group["params"]``
    as ``[*shard_fp32_params_this_group, *shard_fp32_from_float16_params_this_group]``, whereas
    ``model_param_group_index_map`` records buffer-order indices before that split.  Indexing
    ``(model_float16_groups, shard_fp32_from_float16_groups)`` and
    ``(model_fp32_groups, shard_fp32_groups)`` directly avoids mixed-dtype group mis-indexing and
    tracks ``offload_megatron_copy_params`` in-place ``.data`` transfers.
    """
    model_f16_groups = getattr(optim, "model_float16_groups", None)
    shard_fp32_from_f16_groups = getattr(optim, "shard_fp32_from_float16_groups", None)
    if model_f16_groups is None or shard_fp32_from_f16_groups is None:
        return None
    index: dict[torch.nn.Parameter, torch.Tensor] = {}
    for model_group, master_group in zip(model_f16_groups, shard_fp32_from_f16_groups, strict=True):
        for model_param, master_shard in zip(model_group, master_group, strict=True):
            if model_param in index:
                raise ValueError("Duplicate parameter in DistributedOptimizer.model_float16_groups")
            index[model_param] = master_shard
    model_fp32_groups = getattr(optim, "model_fp32_groups", None)
    shard_fp32_groups = getattr(optim, "shard_fp32_groups", None)
    if model_fp32_groups is not None and shard_fp32_groups is not None:
        for model_group, master_group in zip(model_fp32_groups, shard_fp32_groups, strict=True):
            for model_param, master_shard in zip(model_group, master_group, strict=True):
                if model_param in index:
                    raise ValueError("Duplicate parameter in DistributedOptimizer.model_fp32_groups")
                index[model_param] = master_shard
    return index


def _index_float16_optimizer(optim: Any) -> dict[torch.nn.Parameter, torch.Tensor]:
    """Map every wrapped float16/bfloat16 parameter to its local FP32 master copy."""
    index: dict[torch.nn.Parameter, torch.Tensor] = {}
    for f16_group, fp32_group in zip(optim.float16_groups, optim.fp32_from_float16_groups, strict=True):
        for model_param, main_param in zip(f16_group, fp32_group, strict=True):
            if main_param is None or main_param.dtype != torch.float32 or main_param.shape != model_param.shape:
                raise ValueError("Float16OptimizerWithFloat16Params main_param has unexpected dtype or shape")
            index[model_param] = main_param
    for fp32_group in getattr(optim, "fp32_from_fp32_groups", ()):
        for param in fp32_group:
            index[param] = param
    return index


def _group_world_size(group: Any) -> int:
    if not dist.is_available() or not dist.is_initialized():
        return 1
    return dist.get_world_size(group)


def _group_rank(group: Any) -> int:
    if not dist.is_available() or not dist.is_initialized():
        return 0
    return dist.get_rank(group)


def _compute_distrib_slices(
    param: torch.nn.Parameter,
    group: Any,
    buffer_entry: tuple[int, int, Any],
) -> _ParamShardSlices:
    start, end, bucket = buffer_entry
    world_size = _group_world_size(group)
    bucket_data = getattr(bucket, "param_data", None)
    bucket_numel = bucket_data.numel() if bucket_data is not None else bucket.grad_data.numel()
    if (
        end - start != param.numel()
        or not param.is_contiguous()
        or bucket_numel % world_size != 0
        or start < bucket.offset
        or end > bucket.offset + bucket_numel
    ):
        raise ValueError("Unexpected Megatron parameter or DistributedOptimizer bucket geometry")
    shard_width = bucket_numel // world_size
    ranges: list[tuple[int, int]] = []
    for rank in range(world_size):
        span_start = bucket.offset + rank * shard_width
        left = max(start, span_start)
        right = min(end, span_start + shard_width)
        ranges.append((left - start, right - start) if right > left else (0, 0))
    if sum(right - left for left, right in ranges) != param.numel():
        raise ValueError("DistributedOptimizer shard ranges do not cover the complete local parameter")
    return _ParamShardSlices(param=param, ranks=tuple(ranges))


def _local_distrib_master_shard(
    optim: Any,
    plan: _ParamShardSlices,
    master_map: dict[torch.nn.Parameter, torch.Tensor] | None = None,
) -> torch.Tensor | None:
    rank = _group_rank(optim.data_parallel_group)
    param = plan.param
    left, right = plan.ranks[rank]
    if master_map is not None and (param in master_map or param.dtype != torch.float32):
        master = master_map.get(param)
        if (master is None) != (left == right):
            raise ValueError("DistributedOptimizer local master ownership disagrees with buffer shard geometry")
        if master is None:
            return None
        if hasattr(optim, "_get_model_param_range_map"):
            native_range = optim._get_model_param_range_map(param)["param"]
            if (native_range.start, native_range.end) != (left, right):
                raise ValueError("DistributedOptimizer FP32 master shard range disagrees with buffer geometry")
        if master.dtype != torch.float32 or master.numel() != right - left:
            raise ValueError("DistributedOptimizer FP32 master shard has unexpected dtype or numel")
        return master

    if param.dtype == torch.float32:
        return param.detach().reshape(-1)[left:right] if right > left else None
    where = optim.model_param_group_index_map.get(param)
    if (where is None) != (left == right):
        raise ValueError("DistributedOptimizer local master ownership disagrees with buffer shard geometry")
    if where is None:
        return None
    native_range = optim._get_model_param_range_map(param)["param"]
    group_index, param_index = where
    master = optim.optimizer.param_groups[group_index]["params"][param_index]
    if (
        (native_range.start, native_range.end) != (left, right)
        or master is None
        or master.dtype != torch.float32
        or master.numel() != right - left
    ):
        raise ValueError("DistributedOptimizer FP32 master shard has unexpected offsets, dtype, or numel")
    return master


def _copy_master_into_slice(dst_slice: torch.Tensor, master: torch.Tensor, staging_limit_bytes: int) -> None:
    flat_master = master.reshape(-1)
    if flat_master.numel() != dst_slice.numel():
        raise ValueError("FP32 master shard element count does not match destination parameter slice")
    if flat_master.device.type == "cpu":
        chunk_elems = max(1, staging_limit_bytes // 4)
        for offset in range(0, flat_master.numel(), chunk_elems):
            end = min(offset + chunk_elems, flat_master.numel())
            dst_slice[offset:end].copy_(flat_master[offset:end])
    else:
        dst_slice.copy_(flat_master)


def _broadcast_from_group_peer(tensor: torch.Tensor, peer: int, group: Any) -> None:
    try:
        dist.broadcast(tensor, group=group, group_src=peer)
    except TypeError:
        global_src = dist.get_global_rank(group, peer) if group is not None else peer
        dist.broadcast(tensor, src=global_src, group=group)


@torch.no_grad()
def _materialize_master_block(
    block: _MasterGatherBlock,
    device: torch.device,
    *,
    staging_limit_bytes: int = DEFAULT_MASTER_STAGING_BYTES,
) -> dict[torch.nn.Parameter, torch.Tensor]:
    """Reconstruct FP32 local parameters for ``block`` without mutating optimizer or module state."""
    if not block.plans:
        return {}
    owner = block.owner
    if not _is_distrib_optimizer(owner):
        f16_map: dict[torch.nn.Parameter, torch.Tensor] | None = None
        outputs: dict[torch.nn.Parameter, torch.Tensor] = {}
        for plan in block.plans:
            master = plan.local_master
            if master is None:
                if f16_map is None:
                    f16_map = _index_float16_optimizer(owner)
                master = f16_map[plan.param]
            staged = master.detach().to(device=device, dtype=torch.float32, copy=True).reshape(plan.param.shape)
            outputs[plan.param] = _copy_mp_attrs(staged, plan.param)
        return outputs

    group = owner.data_parallel_group
    world_size = _group_world_size(group)
    rank = _group_rank(group)
    if world_size == 1:
        outputs = {}
        for plan in block.plans:
            master = plan.local_master if plan.local_master is not None else _local_distrib_master_shard(owner, plan)
            if master is None:
                raise ValueError("Single-rank DistributedOptimizer missing local FP32 master tensor")
            staged = torch.empty(plan.param.shape, device=device, dtype=torch.float32)
            _copy_master_into_slice(staged.view(-1), master, staging_limit_bytes)
            outputs[plan.param] = _copy_mp_attrs(staged, plan.param)
        return outputs

    chunks = [sum(plan.ranks[r][1] - plan.ranks[r][0] for plan in block.plans) for r in range(world_size)]
    active_peers = [r for r, c in enumerate(chunks) if c > 0]
    if block.staging_bytes > staging_limit_bytes or len(active_peers) <= 1:
        outputs = {
            plan.param: _copy_mp_attrs(torch.empty(plan.param.shape, device=device, dtype=torch.float32), plan.param)
            for plan in block.plans
        }
        if not active_peers:
            return outputs
        for plan in block.plans:
            local_master: torch.Tensor | None = None
            left_me, right_me = plan.ranks[rank]
            if right_me > left_me:
                local_master = (
                    plan.local_master if plan.local_master is not None else _local_distrib_master_shard(owner, plan)
                )
                if local_master is None:
                    raise ValueError("DistributedOptimizer missing local FP32 master tensor for active slice")
            flat_out = outputs[plan.param].view(-1)
            for peer, (left, right) in enumerate(plan.ranks):
                if right <= left:
                    continue
                dst_slice = flat_out[left:right]
                if rank == peer:
                    assert local_master is not None
                    _copy_master_into_slice(dst_slice, local_master, staging_limit_bytes)
                _broadcast_from_group_peer(dst_slice, peer, group)
        return outputs

    stride = max(chunks)
    send = torch.zeros(stride, device=device, dtype=torch.float32)
    cursor = 0
    for plan in block.plans:
        left, right = plan.ranks[rank]
        master = plan.local_master if plan.local_master is not None else _local_distrib_master_shard(owner, plan)
        if master is None:
            continue
        # Copy directly from CPU (optimizer_offload=True) or GPU into the compact block buffer.
        send[cursor : cursor + (right - left)].copy_(master.reshape(-1))
        cursor += right - left
    if cursor != chunks[rank]:
        raise ValueError("Packed FP32 master shard element count mismatch")

    gathered = torch.empty(world_size * stride, device=device, dtype=torch.float32)
    dist.all_gather_into_tensor(gathered, send, group=group)
    del send

    outputs = {
        plan.param: _copy_mp_attrs(torch.empty(plan.param.shape, device=device, dtype=torch.float32), plan.param)
        for plan in block.plans
    }
    for peer in range(world_size):
        cursor = peer * stride
        for plan in block.plans:
            left, right = plan.ranks[peer]
            if right > left:
                outputs[plan.param].view(-1)[left:right].copy_(gathered[cursor : cursor + (right - left)])
                cursor += right - left
        if cursor != peer * stride + chunks[peer]:
            raise ValueError("Unpacked FP32 master shard element count mismatch")
    del gathered
    return outputs


def _synchronized_error(error: BaseException | None, device: torch.device, group: Any = None) -> None:
    if not dist.is_available() or not dist.is_initialized():
        if error is not None:
            raise RuntimeError("Megatron FP32 master export preflight failed") from error
        return
    backend = dist.get_backend(group)
    flag_device = device if backend == get_nccl_backend() and device.type == get_device_name() else torch.device("cpu")
    failed = torch.tensor(int(error is not None), dtype=torch.int32, device=flag_device)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=group)
    if failed.item():
        raise RuntimeError("Megatron FP32 master export preflight failed on an actor rank") from error


def _same_plan(description: Any, device: torch.device, group: Any = None) -> bool:
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size(group) == 1:
        return True
    encoded = json.dumps(description, separators=(",", ":")).encode("utf-8")
    backend = dist.get_backend(group)
    buf_device = device if backend == get_nccl_backend() and device.type == get_device_name() else torch.device("cpu")
    fingerprint = torch.tensor(list(sha256(encoded).digest()), device=buf_device, dtype=torch.uint8)
    results = torch.empty(fingerprint.numel() * dist.get_world_size(group), device=buf_device, dtype=torch.uint8)
    dist.all_gather_into_tensor(results, fingerprint, group=group)
    return bool(torch.all(results.view(-1, fingerprint.numel()).eq(fingerprint)).item())


def _estimate_block_bytes(counts: list[int], peer_count: int) -> int:
    if peer_count <= 1:
        return 4 * sum(counts)
    return 4 * (sum(counts) + max(counts) * (peer_count + 1))


def _build_master_blocks(
    tasks: list[Any],
    optimizer: Any,
    staging_limit_bytes: int,
) -> tuple[list[_MasterGatherBlock], dict[int, tuple[Any, list[Any]]]]:
    if staging_limit_bytes <= 0:
        raise ValueError(f"staging_limit_bytes must be positive, got {staging_limit_bytes}")
    allow_stub_stage = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if not can_export_fp32_master_weights(optimizer, allow_all_stub=allow_stub_stage):
        raise ValueError("Optimizer does not support conventional FP32 master export")

    owners: dict[torch.nn.Parameter, tuple[int, Any, Any]] = {}
    distrib_master_maps: dict[int, dict[torch.nn.Parameter, torch.Tensor] | None] = {}
    owner_list: list[Any] = []
    for sub_idx, candidate in enumerate(_iter_sub_optimizers(optimizer)):
        owner_list.append(candidate)
        if getattr(candidate, "is_stub_optimizer", False):
            continue
        if _is_distrib_optimizer(candidate):
            buf_index = _index_distrib_buffers(candidate)
            if owners.keys() & buf_index.keys():
                raise ValueError("Model parameter is owned by multiple sub-optimizers")
            distrib_master_maps[sub_idx] = _index_distrib_local_masters(candidate)
            for param, entry in buf_index.items():
                owners[param] = (sub_idx, candidate, entry)
        elif _is_float16_optimizer(candidate):
            f16_index = _index_float16_optimizer(candidate)
            if owners.keys() & f16_index.keys():
                raise ValueError("Model parameter is owned by multiple sub-optimizers")
            for param, main_param in f16_index.items():
                owners[param] = (sub_idx, candidate, main_param)
        else:
            raise ValueError(f"Unsupported optimizer type {type(candidate).__name__}")

    blocks: list[_MasterGatherBlock] = []
    first = 0
    cur_sub_idx: int | None = None
    cur_owner: Any = None
    cur_plans: list[_ParamShardSlices] = []
    cur_counts: list[int] = []
    cur_bytes = 0
    seen_params: set[torch.nn.Parameter] = set()

    def flush(stop: int) -> None:
        nonlocal first, cur_sub_idx, cur_owner, cur_plans, cur_counts, cur_bytes
        if stop > first:
            blocks.append(
                _MasterGatherBlock(
                    start=first,
                    stop=stop,
                    owner=cur_owner,
                    plans=tuple(cur_plans),
                    staging_bytes=cur_bytes,
                )
            )
            first = stop
            cur_sub_idx = None
            cur_owner = None
            cur_plans = []
            cur_counts = []
            cur_bytes = 0

    for pos, task in enumerate(tasks):
        if task is None:
            continue
        param = task.param_weight
        if param is None:
            # Non-owning pipeline stage placeholder; keep in current span without DP collectives.
            continue
        if not isinstance(param, torch.nn.Parameter):
            continue
        if param not in owners:
            if not param.requires_grad or param.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                continue
            raise ValueError(f"Trainable parameter {getattr(task, 'global_param_name', pos)!r} missing from optimizer")
        if param in seen_params:
            # Duplicate reference (e.g. shared embedding in unusual task list): flush so it gathers cleanly.
            flush(pos)
            seen_params.clear()

        sub_idx, owner, entry = owners[param]
        if _is_distrib_optimizer(owner):
            peer_count = _group_world_size(owner.data_parallel_group)
            raw_plan = _compute_distrib_slices(param, owner.data_parallel_group, entry)
            local_master = _local_distrib_master_shard(owner, raw_plan, distrib_master_maps.get(sub_idx))
            plan = replace(raw_plan, local_master=local_master)
            contrib = [right - left for left, right in plan.ranks]
        else:
            peer_count = 1
            plan = _ParamShardSlices(param=param, ranks=((0, param.numel()),), local_master=entry)
            contrib = [param.numel()]

        if cur_plans:
            if sub_idx != cur_sub_idx:
                flush(pos)
                seen_params.clear()
            else:
                merged_counts = [a + b for a, b in zip(cur_counts, contrib, strict=True)]
                merged_bytes = _estimate_block_bytes(merged_counts, peer_count)
                if merged_bytes > staging_limit_bytes:
                    flush(pos)
                    seen_params.clear()

        if not cur_plans:
            cur_sub_idx = sub_idx
            cur_owner = owner
            cur_counts = list(contrib)
            cur_bytes = _estimate_block_bytes(cur_counts, peer_count)
        else:
            cur_counts = [a + b for a, b in zip(cur_counts, contrib, strict=True)]
            cur_bytes = _estimate_block_bytes(cur_counts, peer_count)

        cur_plans.append(plan)
        seen_params.add(param)

    flush(len(tasks))

    subgroup_schedules: dict[int, tuple[Any, list[Any]]] = {}
    for sub_idx, candidate in enumerate(owner_list):
        if _is_distrib_optimizer(candidate) and not getattr(candidate, "is_stub_optimizer", False):
            subgroup_schedules[sub_idx] = (candidate.data_parallel_group, [])
    for block in blocks:
        if block.plans and _is_distrib_optimizer(block.owner):
            sub_idx = owner_list.index(block.owner)
            use_broadcast = block.staging_bytes > staging_limit_bytes
            subgroup_schedules[sub_idx][1].append(
                (block.start, block.stop, use_broadcast, [list(p.ranks) for p in block.plans])
            )
    return blocks, subgroup_schedules


def _iter_mapping_tree(mapping: Any) -> Iterator[Any]:
    seen: set[int] = set()
    stack = [mapping]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        yield cur
        for attr in ("_base_mapping", "_mapping", "_tp_mapping", "_gated_mapping"):
            child = getattr(cur, attr, None)
            if child is not None:
                stack.append(child)


def _ensure_mapping_spec_mode(mapping: Any, mode: str) -> None:
    for cur in _iter_mapping_tree(mapping):
        if getattr(cur, "_verl_spec_cache_mode", None) != mode:
            if hasattr(cur, "clear_tensor_spec_output_cache"):
                cur.clear_tensor_spec_output_cache()
            cur._verl_spec_cache_mode = mode


def ensure_tasks_mapping_spec_mode(tasks: Iterable[Any] | None, mode: str) -> None:
    """Ensure PP tensor-spec caches on ``tasks`` match ``mode``, clearing only on mode transitions."""
    if tasks is None:
        return
    for task in tasks:
        if task is None:
            continue
        mapping = getattr(task, "mapping", None)
        if mapping is not None and getattr(mapping, "pp_size", 1) > 1:
            _ensure_mapping_spec_mode(mapping, mode)


def invalidate_tasks_mapping_caches(tasks: Iterable[Any] | None) -> None:
    """Reset ``_verl_spec_cache_mode`` and clear PP tensor-spec caches across ``tasks``."""
    if tasks is None:
        return
    seen: set[int] = set()
    for task in tasks:
        if task is None:
            continue
        mapping = getattr(task, "mapping", None)
        if mapping is None:
            continue
        has_pp = getattr(mapping, "pp_size", 1) > 1
        for cur in _iter_mapping_tree(mapping):
            if id(cur) in seen:
                continue
            seen.add(id(cur))
            if has_pp or getattr(cur, "pp_size", 1) > 1 or getattr(cur, "_verl_spec_cache_mode", None) is not None:
                if hasattr(cur, "clear_tensor_spec_output_cache"):
                    cur.clear_tensor_spec_output_cache()
                cur._verl_spec_cache_mode = None


_TASK_HAS_WEIGHT_DTYPE_CACHE: dict[type, bool] = {}


def _task_supports_weight_dtype(task: Any) -> bool:
    """Return True when ``task`` is a dataclass with an init ``weight_dtype`` field (megatron-bridge >=0.6)."""
    cls = type(task)
    cached = _TASK_HAS_WEIGHT_DTYPE_CACHE.get(cls)
    if cached is None:
        cached = is_dataclass(cls) and any(f.name == "weight_dtype" and f.init for f in fields(cls))
        _TASK_HAS_WEIGHT_DTYPE_CACHE[cls] = cached
    return cached


def _canonical_world_task_name(task: Any) -> str:
    """Return an EP-rank-invariant canonical parameter key for WORLD lockstep verification.

    Megatron-Bridge's ``_megatron_local_name_to_global`` embeds each EP rank's global expert ID
    into ``task.global_param_name`` (e.g. ``...experts.linear_fc1.weight0`` on EP rank 0 vs
    ``...experts.linear_fc1.weight16`` on EP rank 1, or ``...experts.local_experts.0...`` vs
    ``...experts.local_experts.16...``), while sorting tasks in identical per-layer, per-local-expert
    slot order across all ranks.
    """
    if task is None:
        return "<none>"
    raw = str(getattr(task, "global_param_name", getattr(task, "param_name", "")))
    if ".experts.local_experts." in raw:
        return re.sub(r"\.local_experts\.\d+\.", ".local_experts.*.", raw, count=1)
    if ".experts.linear_fc" in raw:
        return re.sub(r"\.(weight|bias)\d+(?=$|\.)", r".\1*", raw, count=1)
    return raw


def _prepare_task_for_fp32_stream(task: Any, gathered: dict[torch.nn.Parameter, torch.Tensor]) -> Any:
    mapping = getattr(task, "mapping", None)
    if mapping is not None and getattr(mapping, "pp_size", 1) > 1:
        _ensure_mapping_spec_mode(mapping, "fp32")
    changes: dict[str, Any] = {}
    if _task_supports_weight_dtype(task) and getattr(task, "weight_dtype", None) is not None:
        changes["weight_dtype"] = None
    param = task.param_weight
    if param is not None and param in gathered:
        changes["param_weight"] = gathered[param]
    return replace(task, **changes) if changes else task


def _collect_optimizer_owned_param_ids(optimizer: Any) -> set[int]:
    owned: set[int] = set()
    for candidate in _iter_sub_optimizers(optimizer):
        if getattr(candidate, "is_stub_optimizer", False):
            continue
        if _is_distrib_optimizer(candidate):
            for buffer in getattr(candidate, "buffers", ()) or ():
                owned.update(id(p) for p in (getattr(buffer, "param_index_map", ()) or ()))
            owned.update(id(p) for p in (getattr(candidate, "model_param_group_index_map", ()) or ()))
            for group in getattr(candidate, "model_float16_groups", ()) or ():
                owned.update(id(p) for p in group)
            for group in getattr(candidate, "model_fp32_groups", ()) or ():
                owned.update(id(p) for p in group)
        elif _is_float16_optimizer(candidate):
            for group in getattr(candidate, "float16_groups", ()) or ():
                owned.update(id(p) for p in group)
            for group in getattr(candidate, "fp32_from_fp32_groups", ()) or ():
                owned.update(id(p) for p in group)
    return owned


def iter_prestep_fp32_conversion_tasks(tasks: Iterable[Any], optimizer: Any) -> Iterator[Any]:
    """Yield pre-step ``WeightConversionTask`` entries whose dtypes match post-step FP32 master export.

    When ``optimizer`` is present, optimizer-owned (and trainable floating-point) module parameters are
    lazily widened to ``torch.float32`` per task with ``weight_dtype=None`` (and ``weight_dtype=None`` is
    also cleared on already-FP32 module parameters such as ``moe_router_dtype="fp32"`` routers and remote PP
    placeholders) so step-0 and post-step exports emit identical per-tensor dtypes without mutating
    ``self.module``.  When ``optimizer`` is ``None`` (e.g. ``forward_only``), module dtypes are left as-is
    (clearing ``weight_dtype=None`` only on already-FP32 module parameters).
    """
    owned_param_ids = _collect_optimizer_owned_param_ids(optimizer) if optimizer is not None else set()
    spec_mode = "fp32" if optimizer is not None else "prestep_no_opt"

    for task in tasks:
        if task is None:
            continue
        mapping = getattr(task, "mapping", None)
        if mapping is not None and getattr(mapping, "pp_size", 1) > 1:
            _ensure_mapping_spec_mode(mapping, spec_mode)
        param = task.param_weight
        changes: dict[str, Any] = {}
        if optimizer is not None:
            if _task_supports_weight_dtype(task) and getattr(task, "weight_dtype", None) is not None:
                changes["weight_dtype"] = None
            should_widen = isinstance(param, torch.nn.Parameter) and (
                id(param) in owned_param_ids
                or (param.requires_grad and param.dtype in (torch.bfloat16, torch.float16, torch.float32))
            )
            if should_widen:
                changes["param_weight"] = _copy_mp_attrs(param.detach().to(dtype=torch.float32), param)
        elif (
            isinstance(param, torch.Tensor)
            and param.dtype == torch.float32
            and _task_supports_weight_dtype(task)
            and getattr(task, "weight_dtype", None) is not None
        ):
            changes["weight_dtype"] = None
        yield replace(task, **changes) if changes else task


def iter_fp32_master_conversion_tasks(
    tasks: Iterable[Any],
    optimizer: Any,
    device: torch.device,
    *,
    staging_limit_bytes: int = DEFAULT_MASTER_STAGING_BYTES,
) -> Iterator[Any]:
    """Yield ``WeightConversionTask`` entries backed by coalesced FP32 optimizer master weights."""
    task_list = list(tasks)
    error: BaseException | None = None
    blocks: list[_MasterGatherBlock] = []
    subgroup_schedules: dict[int, tuple[Any, list[Any]]] = {}
    try:
        blocks, subgroup_schedules = _build_master_blocks(task_list, optimizer, staging_limit_bytes)
    except Exception as exc:
        error = exc
    _synchronized_error(error, device)

    global_task_sig = [_canonical_world_task_name(t) for t in task_list]
    if not _same_plan(global_task_sig, device):
        raise RuntimeError("Actor ranks disagree on Megatron-Bridge global conversion task order")

    bad_subgroups = [
        sub_idx
        for sub_idx, (dp_group, schedule) in sorted(subgroup_schedules.items())
        if not _same_plan(schedule, device, group=dp_group)
    ]
    _synchronized_error(
        ValueError("Data-parallel subgroup ranks disagree on FP32 master gather blocks") if bad_subgroups else None,
        device,
    )

    def _emit() -> Iterator[Any]:
        for block in blocks:
            gathered = _materialize_master_block(block, device, staging_limit_bytes=staging_limit_bytes)
            for task in task_list[block.start : block.stop]:
                if task is not None:
                    yield _prepare_task_for_fp32_stream(task, gathered)
            del gathered

    return _emit()


def overlay_fp32_checkpoint_weights(
    per_tensor_param: Iterable[tuple[str, torch.Tensor]],
    local_path: str | Path | None,
    *,
    allow_dtype_promotion: bool = True,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Overlay exact F32 tensors from local safetensors shards onto pre-step exported weights.

    Used on ``forward_only`` / ``val_only`` engines (``self.optimizer is None``) where no optimizer
    master state exists so exact F32 checkpoint slices are preserved rather than narrowed through
    ``self.module``.  Checkpoints stored in BF16/FP16 only inspect the safetensors header dtype and
    perform zero extra tensor reads.
    """
    from safetensors import safe_open

    if not local_path:
        yield from per_tensor_param
        return
    ckpt_dir = Path(local_path)
    if not ckpt_dir.is_dir():
        yield from per_tensor_param
        return

    index_path = ckpt_dir / "model.safetensors.index.json"
    single_path = ckpt_dir / "model.safetensors"
    weight_map: dict[str, str] | None = None
    default_shard_name: str | None = None
    if index_path.is_file():
        weight_map = json.loads(index_path.read_bytes()).get("weight_map", {})
    elif single_path.is_file():
        default_shard_name = single_path.name
    else:
        safetensor_files = sorted(ckpt_dir.glob("*.safetensors"))
        if len(safetensor_files) == 1:
            default_shard_name = safetensor_files[0].name
        else:
            yield from per_tensor_param
            return

    shard_cache: dict[str, tuple[ExitStack, Any, set[str]]] = {}
    shard_order: list[str] = []
    replaced = 0

    def _get_handle(shard_name: str) -> tuple[Any, set[str]] | None:
        entry = shard_cache.get(shard_name)
        if entry is not None:
            return entry[1], entry[2]
        shard_file = ckpt_dir / shard_name
        if not shard_file.is_file():
            return None
        if len(shard_order) >= 2:
            oldest = shard_order.pop(0)
            old_stack, _, _ = shard_cache.pop(oldest)
            old_stack.close()
        stack = ExitStack()
        handle = stack.enter_context(safe_open(str(shard_file), framework="pt", device="cpu"))
        cached_keys = set(handle.keys())
        shard_cache[shard_name] = (stack, handle, cached_keys)
        shard_order.append(shard_name)
        return handle, cached_keys

    eligible_dtypes = (torch.bfloat16, torch.float16, torch.float32) if allow_dtype_promotion else (torch.float32,)
    try:
        for name, tensor in per_tensor_param:
            if tensor.dtype in eligible_dtypes:
                shard_name = weight_map.get(name) if weight_map is not None else default_shard_name
                if shard_name is not None:
                    cached = _get_handle(shard_name)
                    if cached is not None:
                        handle, cached_keys = cached
                        if name in cached_keys and handle.get_slice(name).get_dtype() == "F32":
                            fp32_cpu = handle.get_tensor(name)
                            if tuple(fp32_cpu.shape) == tuple(tensor.shape):
                                tensor = fp32_cpu.to(device=tensor.device, dtype=torch.float32)
                                replaced += 1
            yield name, tensor
        if replaced:
            logger.info(
                "Overlayed %d FP32 tensors from checkpoint %s during pre-step weight export", replaced, ckpt_dir
            )
    finally:
        for stack, _, _ in shard_cache.values():
            stack.close()
