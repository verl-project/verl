# Copyright 2026 Individual Contributor
# Copyright 2026 verl contributors (original coordinate layout prototype)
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
"""Record Bridge layout operations without allocating weight or position tensors.

A plan is one path per HF output from the same local shard. Each operation
translates or filters sparse, row-major indices. Concatenations with multiple
local inputs and value-changing operations deliberately stay on the NaN path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch.utils._python_dispatch import TorchDispatchMode

_ATEN = torch.ops.aten
_MAX_SELECTOR_SIZE = 4096


class UnsupportedLayout(Exception):
    """This conversion cannot be replayed as a single-source layout."""


class _LayoutTrace(TorchDispatchMode):
    """Only allow layout tensors and small CPU index constants (used by QKV)."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if _LayoutTensor in types:
            return func(*args, **kwargs)
        if func in (_ATEN.arange.default, _ATEN.arange.start, _ATEN.arange.start_step):
            start, end, step = {1: (0, args[0], 1), 2: (*args, 1), 3: args}[len(args)]
            device = kwargs.get("device") or "cpu"
            dtype = kwargs.get("dtype") or torch.int64
            if (
                torch.device(device).type == "cpu"
                and dtype == torch.int64
                and all(isinstance(n, int) for n in (start, end, step))
                and step > 0
                and len(range(start, end, step)) <= _MAX_SELECTOR_SIZE
            ):
                return func(*args, **kwargs)
        if func == _ATEN.cat.default and all(_is_selector(t) for t in args[0]):
            if sum(t.numel() for t in args[0]) <= _MAX_SELECTOR_SIZE:
                return func(*args, **kwargs)
        raise UnsupportedLayout(f"untracked tensor operation: {func}")


def _is_selector(t):
    return type(t) is torch.Tensor and t.device.type == "cpu" and t.dtype == torch.int64 and t.ndim == 1


def _axis(dim, ndim):
    if not -ndim <= dim < ndim:
        raise UnsupportedLayout(f"dimension {dim} outside rank {ndim}")
    return dim % ndim


@dataclass(frozen=True)
class _Step:
    op: str
    args: tuple


class _LayoutTensor(torch.Tensor):
    """Logical tensor metadata and a trace, with no backing storage.

    ``steps=None`` means there are no local values in this tensor. Shape-only
    views preserve flattened logical order, so they need no replay step.
    """

    @staticmethod
    def __new__(cls, shape, dtype, device, steps):
        result = torch.Tensor._make_wrapper_subclass(cls, shape, dtype=dtype, device=device, requires_grad=False)
        result.steps = steps
        return result

    def placeholder(self):
        return _LayoutTensor(self.shape, self.dtype, self.device, None)

    def _output(self, shape, op=None, args=()):
        steps = self.steps
        if op is not None and steps is not None:
            steps = (*steps, _Step(op, args))
        return _LayoutTensor(shape, self.dtype, self.device, steps)

    def _slice(self, dim, start, end, step):
        start, end, step = slice(start, end, step).indices(self.shape[dim])
        if step <= 0:
            raise UnsupportedLayout("nonpositive slice step")
        shape = list(self.shape)
        size = shape[dim]
        shape[dim] = len(range(start, end, step))
        if (start, end, step) == (0, size, 1):
            return self._output(shape)
        inner = math.prod(shape[dim + 1 :])
        return self._output(shape, "slice", (inner, size, shape[dim], start, end, step))

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func == _ATEN.cat.default:
            tensors = args[0]
            if not tensors or any(not isinstance(t, cls) for t in tensors):
                raise UnsupportedLayout("concatenation with a dense input")
            first = tensors[0]
            dim = _axis(args[1] if len(args) > 1 else kwargs.get("dim", 0), first.ndim)
            shape = list(first.shape)
            offset, active = 0, None
            for tensor in tensors:
                if (
                    tensor.ndim != first.ndim
                    or tensor.dtype != first.dtype
                    or tensor.device != first.device
                    or any(tensor.shape[d] != size for d, size in enumerate(shape) if d != dim)
                ):
                    raise UnsupportedLayout("incompatible concatenation")
                if tensor.steps is not None:
                    if active is not None:
                        raise UnsupportedLayout("concatenation with multiple local inputs")
                    active = (tensor, offset)
                offset += tensor.shape[dim]
            shape[dim] = offset
            if active is None:
                return cls(shape, first.dtype, first.device, None)
            tensor, offset = active
            inner = math.prod(shape[dim + 1 :])
            gap = (shape[dim] - tensor.shape[dim]) * inner if math.prod(shape[:dim]) > 1 else 0
            return tensor._output(shape, "embed", (tensor.shape[dim] * inner, gap, offset * inner))

        source = args[0]
        if not isinstance(source, cls):
            raise UnsupportedLayout(f"layout operation on a dense input: {func}")
        if func in (_ATEN.detach.default, _ATEN.alias.default, _ATEN.clone.default):
            return source._output(source.shape)
        if func in (_ATEN.view.default, _ATEN.reshape.default, _ATEN._unsafe_view.default):
            shape = list(args[1])
            if -1 in shape:
                known = math.prod(n for n in shape if n != -1)
                if shape.count(-1) != 1 or known <= 0 or source.numel() % known:
                    raise UnsupportedLayout("invalid inferred reshape")
                shape[shape.index(-1)] = source.numel() // known
            if any(n < 0 for n in shape) or math.prod(shape) != source.numel():
                raise UnsupportedLayout("invalid reshape")
            return source._output(shape)
        if func in (_ATEN.permute.default, _ATEN.transpose.int, _ATEN.t.default):
            if func == _ATEN.permute.default:
                dims = tuple(_axis(d, source.ndim) for d in args[1])
            elif func == _ATEN.t.default and source.ndim <= 2:
                dims = tuple(reversed(range(source.ndim)))
            elif func == _ATEN.transpose.int:
                dims = list(range(source.ndim))
                a, b = (_axis(d, source.ndim) for d in args[1:3])
                dims[a], dims[b] = dims[b], dims[a]
                dims = tuple(dims)
            else:
                raise UnsupportedLayout("invalid transpose")
            if sorted(dims) != list(range(source.ndim)):
                raise UnsupportedLayout("invalid permutation")
            shape = [source.shape[d] for d in dims]
            significant = [d for d in dims if source.shape[d] > 1]
            if significant == sorted(significant):
                return source._output(shape)
            return source._output(shape, "permute", (tuple(source.shape), dims))
        if func == _ATEN.slice.Tensor:
            dim, start, end, step = (*args[1:], *(0, None, None, 1)[len(args) - 1 :])
            return source._slice(_axis(dim, source.ndim), start, end, step)
        if func in (_ATEN.split.Tensor, _ATEN.split_with_sizes.default):
            dim = _axis(args[2] if len(args) > 2 else 0, source.ndim)
            size = source.shape[dim]
            if func == _ATEN.split.Tensor:
                chunk = args[1]
                if chunk <= 0:
                    raise UnsupportedLayout("nonpositive split size")
                sizes = [min(chunk, size - start) for start in range(0, size, chunk)] or [0]
            else:
                sizes = args[1]
            if any(n < 0 for n in sizes) or sum(sizes) != size:
                raise UnsupportedLayout("invalid split sizes")
            result, start = [], 0
            for n in sizes:
                result.append(source._slice(dim, start, start + n, 1))
                start += n
            return result
        if func == _ATEN.index.Tensor and len(args[1]) == 1:
            (selector,) = args[1]
            if not _is_selector(selector) or not 0 < selector.numel() <= _MAX_SELECTOR_SIZE:
                raise UnsupportedLayout("expected a small static index on the first axis")
            positions = tuple(selector.tolist())
            if (
                positions[0] < 0
                or positions[-1] >= source.shape[0]
                or any(a >= b for a, b in zip(positions, positions[1:], strict=False))
            ):
                raise UnsupportedLayout("expected an ascending, unique index")
            inner = math.prod(source.shape[1:])
            shape = (len(positions), *source.shape[1:])
            return source._output(shape, "index", (inner, positions))
        raise UnsupportedLayout(f"unsupported layout operation: {func}")


@dataclass
class _HeadLookup:
    block_size: int
    rows: tuple[tuple[int, int], ...]
    device_tables: dict[torch.device, torch.Tensor] = field(default_factory=dict, repr=False)

    @classmethod
    def from_steps(cls, outputs, numel):
        """Recognize a disjoint partition of local heads from Bridge's static indices.

        Every output must end in a first-axis selector, with only an optional
        shared TP offset before it. Reshapes do not change flattened order.
        Keep the generic executor for overlaps, holes, or other layouts.
        """
        steps = tuple(outputs.values())
        if len(steps) < 2 or any(not s or len(s) > 2 or s[-1].op != "index" for s in steps):
            return None
        prefix = steps[0][:-1]
        if any(s[:-1] != prefix for s in steps):
            return None
        offset = 0
        if prefix:
            if prefix[0].op != "embed":
                return None
            _, gap, offset = prefix[0].args
            if gap:
                return None
        block_size = steps[0][-1].args[0]
        if not block_size or offset % block_size or numel % block_size:
            return None
        num_heads = numel // block_size
        if not 0 < num_heads <= _MAX_SELECTOR_SIZE:
            return None

        first_head = offset // block_size
        rows: list[tuple[int, int] | None] = [None] * num_heads
        for slot, path in enumerate(steps):
            inner, heads = path[-1].args
            if inner != block_size:
                return None
            for target_head, head in enumerate(heads):
                local_head = head - first_head
                if 0 <= local_head < num_heads:
                    if rows[local_head] is not None:
                        return None
                    rows[local_head] = (slot, (target_head - local_head) * block_size)
        covered = tuple(row for row in rows if row is not None)
        if len(covered) != num_heads:
            return None
        return cls(block_size, covered)

    def execute(self, names, indices, values):
        if not indices.numel():
            return {name: (indices, values) for name in names}
        device = indices.device
        if device not in self.device_tables:
            self.device_tables[device] = torch.tensor(self.rows, dtype=torch.int64, device=device)
        # One indexed lookup gives both the output slot and the flat index shift.
        # Each selector was increasing, so grouping in input order preserves HF order.
        slots, shifts = self.device_tables[device].index_select(0, indices // self.block_size).unbind(dim=1)
        mapped = indices + shifts
        outputs = {}
        for slot, name in enumerate(names):
            keep = (slots == slot).nonzero(as_tuple=True)[0]
            outputs[name] = mapped.index_select(0, keep), values.index_select(0, keep)
        return outputs


@dataclass
class CoordinatePlan:
    shape: tuple[int, ...]
    outputs: dict[str, tuple[_Step, ...] | None]
    selectors: dict[tuple, torch.Tensor] = field(default_factory=dict, repr=False)
    head_lookup: _HeadLookup | None = field(default=None, repr=False)

    @classmethod
    def compile(cls, convert, shape, dtype, device, local_slots):
        source = _LayoutTensor(shape, dtype, device, ())
        with _LayoutTrace():
            outputs = convert(source)
        if (
            not isinstance(outputs, dict)
            or not outputs
            or any(not isinstance(t, _LayoutTensor) for t in outputs.values())
        ):
            raise UnsupportedLayout("expected named layout tensors")
        if {name: tuple(t.shape) for name, t in outputs.items()} != dict(local_slots):
            raise UnsupportedLayout("output layout differs from the frozen local slot table")
        steps = {name: tensor.steps for name, tensor in outputs.items()}
        return cls(tuple(shape), steps, head_lookup=_HeadLookup.from_steps(steps, math.prod(shape)))

    def execute(self, indices, values, *, sort_order=None):
        """Use the unique, ascending indices emitted by the shard diff."""
        # The reference NaN probe also drops changed values that are themselves NaN.
        keep = (~torch.isnan(values)).nonzero(as_tuple=True)[0]
        indices, values = indices.index_select(0, keep).to(torch.int64), values.index_select(0, keep)
        if self.head_lookup is not None:
            return self.head_lookup.execute(self.outputs, indices, values)
        empty = indices[:0], values[:0]
        outputs = {}
        for name, steps in self.outputs.items():
            if steps is None:
                outputs[name] = empty
                continue
            idx, val = indices, values
            reorder = False
            for step in steps:
                if idx.numel() == 0:
                    break
                if step.op == "embed":
                    block, gap, offset = step.args
                    if gap:
                        idx = idx + (idx // block) * gap
                    if offset:
                        idx = idx + offset
                elif step.op == "permute":
                    shape, dims = step.args
                    old_strides = [math.prod(shape[d + 1 :]) for d in range(len(shape))]
                    out = torch.zeros_like(idx)
                    for d in dims:
                        out = out * shape[d] + (idx // old_strides[d]) % shape[d]
                    idx = out
                    reorder = True
                elif step.op == "index":
                    inner, positions = step.args
                    key = (idx.device, positions)
                    if key not in self.selectors:
                        self.selectors[key] = torch.tensor(positions, device=idx.device, dtype=torch.int64)
                    selector = self.selectors[key]
                    coord = idx // inner
                    dest = torch.searchsorted(selector, coord).clamp(max=len(positions) - 1)
                    keep = (selector[dest] == coord).nonzero(as_tuple=True)[0]
                    idx, val = dest[keep] * inner + idx[keep] % inner, val[keep]
                else:
                    assert step.op == "slice"
                    inner, size, out_size, start, end, stride = step.args
                    coord = (idx // inner) % size
                    mask = (coord >= start) & (coord < end)
                    if stride != 1:
                        mask &= (coord - start) % stride == 0
                    keep = mask.nonzero(as_tuple=True)[0]
                    idx, val = idx[keep], val[keep]
                    idx = ((idx // (size * inner)) * out_size + (coord[keep] - start) // stride) * inner + idx % inner
            if reorder and idx.numel():
                order = torch.argsort(idx) if sort_order is None else sort_order(name, idx)
                idx, val = idx[order], val[order]
            outputs[name] = idx, val
        return outputs
