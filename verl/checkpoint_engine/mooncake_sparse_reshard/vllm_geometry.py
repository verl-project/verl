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
"""Discover canonical weight boxes from the live vLLM model.

The framework adapter reads vLLM's own TP/EP attributes and fused parameter
storage.  It does not guess a destination shape from the trainer layout.  Each
returned view is both the logical HF tensor box Mooncake plans against and the
exact physical view the reader will update.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass(frozen=True)
class TargetView:
    """A canonical tensor box backed by a live vLLM parameter."""

    tensor: torch.Tensor
    global_offset: tuple[int, ...]
    global_shape: tuple[int, ...]
    owner: Optional[torch.Tensor] = None
    logical_dtype: Optional[torch.dtype] = None

    def __post_init__(self) -> None:
        if len(self.global_offset) != self.tensor.dim() or len(self.global_shape) != self.tensor.dim():
            raise ValueError("target view geometry rank differs from its tensor")
        if any(offset < 0 for offset in self.global_offset):
            raise ValueError("target view offset must be non-negative")
        if any(
            offset + local > total
            for offset, local, total in zip(self.global_offset, self.tensor.shape, self.global_shape, strict=True)
        ):
            raise ValueError("target view exceeds its global tensor")
        if not self.tensor.is_contiguous() and not (
            self.tensor.dim() == 2 and self.tensor.stride(1) == 1 and self.tensor.stride(0) >= self.tensor.shape[1]
        ):
            raise ValueError("target view requires contiguous columns and non-overlapping rows")
        owner = self.physical
        if (
            not owner.is_contiguous()
            or owner.dtype != self.tensor.dtype
            or owner.device != self.tensor.device
            or owner.untyped_storage().data_ptr() != self.tensor.untyped_storage().data_ptr()
        ):
            raise ValueError("target view must share contiguous owner storage and dtype")

    @property
    def physical(self) -> torch.Tensor:
        return self.tensor if self.owner is None else self.owner

    @property
    def element_offset(self) -> int:
        owner = self.physical
        byte_offset = self.tensor.data_ptr() - owner.data_ptr()
        if byte_offset < 0 or byte_offset % self.tensor.element_size():
            raise ValueError("target view is not element aligned inside its owner")
        return byte_offset // self.tensor.element_size()


def _tp(module) -> tuple[int, int]:
    return int(getattr(module, "tp_rank", 0) or 0), int(getattr(module, "tp_size", 1) or 1)


def _shard_axis(parameter, module) -> Optional[int]:
    if module is None:
        return None
    class_names = {cls.__name__ for cls in type(module).__mro__}
    # vLLM 0.34 column-parallel layers expose both partition attributes.
    # Their sharded axis is the output axis. Row-parallel layers use the input axis.
    if class_names & {"ColumnParallelLinear", "MergedColumnParallelLinear", "QKVParallelLinear"}:
        return getattr(parameter, "output_dim", None)
    if "RowParallelLinear" in class_names:
        return getattr(parameter, "input_dim", None)
    has_input = hasattr(module, "input_size_per_partition")
    has_output = hasattr(module, "output_size_per_partition")
    if has_input and not has_output:
        return getattr(parameter, "input_dim", None)
    if has_output and not has_input:
        return getattr(parameter, "output_dim", None)
    return None


def _add_vocab(views, claimed, module_name, module) -> None:
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return
    claimed.add(id(weight))
    axis = getattr(weight, "output_dim", None)
    indices = getattr(module, "shard_indices", None)
    if axis is None or indices is None:
        views[f"{module_name}.weight"] = TargetView(weight, (0,) * weight.dim(), tuple(weight.shape), owner=weight)
        return
    start = int(indices.org_vocab_start_index)
    size = int(indices.org_vocab_end_index) - start
    if size <= 0:
        return
    tensor = weight if size == weight.shape[axis] else weight.narrow(axis, 0, size)
    offset = [0] * weight.dim()
    shape = list(weight.shape)
    offset[axis] = start
    shape[axis] = int(module.org_vocab_size)
    views[f"{module_name}.weight"] = TargetView(tensor, tuple(offset), tuple(shape), owner=weight)


def _add_fused(views, claimed, base: str, module, packed, hidden: int) -> None:
    for attribute in ("weight", "bias"):
        parameter = getattr(module, attribute, None)
        if not isinstance(parameter, torch.Tensor):
            continue
        claimed.add(id(parameter))
        storage = parameter.data
        vector = storage.dim() == 1
        for suffix, start, size, global_size, shard in packed:
            source = f"{suffix.removesuffix('.weight')}.{attribute}"
            tensor = storage.narrow(0, start, size)
            if vector:
                views[f"{base}.{source}"] = TargetView(tensor, (shard * size,), (global_size,), owner=storage)
            else:
                views[f"{base}.{source}"] = TargetView(tensor, (shard * size, 0), (global_size, hidden), owner=storage)


def _add_qkv(views, claimed, module_name, module) -> None:
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor) or not module_name.endswith(".qkv_proj"):
        return
    tp_rank, tp_size = _tp(module)
    head = int(module.head_size)
    value_head = int(getattr(module, "v_head_size", None) or head)
    q_local = int(module.num_heads) * head
    kv_local = int(module.num_kv_heads) * head
    value_local = int(module.num_kv_heads) * value_head
    kv_global = int(module.total_num_kv_heads) * head
    value_global = int(module.total_num_kv_heads) * value_head
    kv_replicas = max(1, tp_size // max(1, int(module.total_num_kv_heads)))
    kv_shard = tp_rank // kv_replicas
    packed = (
        ("q_proj.weight", 0, q_local, int(module.total_num_heads) * head, tp_rank),
        ("k_proj.weight", q_local, kv_local, kv_global, kv_shard),
        ("v_proj.weight", q_local + kv_local, value_local, value_global, kv_shard),
    )
    _add_fused(
        views,
        claimed,
        module_name.removesuffix(".qkv_proj"),
        module,
        packed,
        int(weight.shape[1]),
    )


def _add_merged(views, claimed, module_name, module) -> None:
    weight = getattr(module, "weight", None)
    output_sizes = getattr(module, "output_sizes", None)
    if (
        not isinstance(weight, torch.Tensor)
        or not module_name.endswith(".gate_up_proj")
        or not output_sizes
        or len(output_sizes) != 2
    ):
        return
    tp_rank, tp_size = _tp(module)
    packed, start = [], 0
    for suffix, global_size in zip(("gate_proj.weight", "up_proj.weight"), output_sizes, strict=True):
        size = int(global_size) // tp_size
        packed.append((suffix, start, size, int(global_size), tp_rank))
        start += size
    _add_fused(
        views,
        claimed,
        module_name.removesuffix(".gate_up_proj"),
        module,
        packed,
        int(weight.shape[1]),
    )


def _expert_inverse(module) -> dict[int, int]:
    mapper = getattr(module, "_map_global_expert_id_to_local_expert_id", None)
    total = int(getattr(module, "global_num_experts", 0) or 0)
    inverse: dict[int, int] = {}
    if not callable(mapper) or total <= 0:
        return inverse
    for global_id in range(total):
        local_id = mapper(global_id)
        item = getattr(local_id, "item", None)
        local_id = item() if callable(item) else local_id
        if isinstance(local_id, int) and local_id >= 0:
            inverse.setdefault(local_id, global_id)
    return inverse


def _experts_prefix(module_name: str) -> str:
    """Keep fused expert weights under the enclosing HF `.experts` module."""

    if module_name == "experts" or module_name.startswith("experts."):
        return "experts"
    marker = ".experts"
    index = module_name.rfind(marker)
    if index < 0:
        return module_name
    end = index + len(marker)
    if end == len(module_name) or module_name[end] == ".":
        return module_name[:end]
    return module_name


def _add_moe(views, claimed, module_name, module) -> None:
    w13 = getattr(module, "w13_weight", None)
    w2 = getattr(module, "w2_weight", None)
    if not isinstance(w13, torch.Tensor) or not isinstance(w2, torch.Tensor):
        return
    if w13.dim() != 3 or w2.dim() != 3:
        return
    claimed.update((id(w13), id(w2)))
    parallel = getattr(getattr(module, "moe_config", None), "moe_parallel_config", None)
    tp_rank, tp_size = (parallel.tp_rank, parallel.tp_size) if parallel is not None else _tp(module)
    tp_rank, tp_size = int(tp_rank or 0), int(tp_size or 1)
    local_experts, gate_up_rows, hidden = (int(value) for value in w13.shape)
    inter_local = gate_up_rows // 2
    inter_global = inter_local * tp_size
    _, w2_hidden, w2_inter_local = (int(value) for value in w2.shape)
    inverse = _expert_inverse(module)
    for local_id in range(local_experts):
        global_id = inverse.get(local_id)
        if global_id is None:
            continue
        prefix = f"{_experts_prefix(module_name)}.{global_id}"
        views[f"{prefix}.gate_proj.weight"] = TargetView(
            w13[local_id].narrow(0, 0, inter_local),
            (tp_rank * inter_local, 0),
            (inter_global, hidden),
            owner=w13,
        )
        views[f"{prefix}.up_proj.weight"] = TargetView(
            w13[local_id].narrow(0, inter_local, inter_local),
            (tp_rank * inter_local, 0),
            (inter_global, hidden),
            owner=w13,
        )
        views[f"{prefix}.down_proj.weight"] = TargetView(
            w2[local_id],
            (0, tp_rank * w2_inter_local),
            (w2_hidden, w2_inter_local * tp_size),
            owner=w2,
        )


_SPECIALIZED = {
    "VocabParallelEmbedding": _add_vocab,
    "ParallelLMHead": _add_vocab,
    "QKVParallelLinear": _add_qkv,
    "MergedColumnParallelLinear": _add_merged,
    "FusedMoE": _add_moe,
    "RoutedExperts": _add_moe,
}


def build_target_views(model: torch.nn.Module) -> dict[str, TargetView]:
    """Map canonical HF names to the actual local vLLM parameter views."""

    views: dict[str, TargetView] = {}
    claimed: set[int] = set()
    owner_of: dict[int, object] = {}
    for module_name, module in model.named_modules():
        for parameter in module._parameters.values():
            if parameter is not None:
                owner_of.setdefault(id(parameter), module)
        handler = _SPECIALIZED.get(type(module).__name__)
        if handler is not None:
            handler(views, claimed, module_name, module)

    for name, parameter in model.named_parameters():
        if id(parameter) in claimed:
            continue
        tensor = parameter.data
        axis = _shard_axis(parameter, owner_of.get(id(parameter)))
        if axis is None:
            views[name] = TargetView(tensor, (0,) * tensor.dim(), tuple(tensor.shape), owner=tensor)
            continue
        tp_rank, tp_size = _tp(owner_of.get(id(parameter)))
        shape = list(tensor.shape)
        offset = [0] * tensor.dim()
        offset[axis] = tp_rank * int(shape[axis])
        shape[axis] *= tp_size
        views[name] = TargetView(tensor, tuple(offset), tuple(shape), owner=tensor)
    return views
