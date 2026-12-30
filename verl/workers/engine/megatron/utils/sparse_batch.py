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
"""Bounded, synchronous batches of local Megatron sparse coordinate conversions."""

import logging
import math
from dataclasses import dataclass
from types import SimpleNamespace

import torch

_LIMIT = 1 << 31  # The historical kernel evaluates live coordinates as signed int32.
_FLOAT32_EXACT_BOUND = 1 << 24
_MAX_SELECTOR = 64


@dataclass(frozen=True)
class _FusedPlan:
    _npu_programs: dict
    outputs: dict
    _output_bounds: dict


def _lower(plan):
    if plan is None:
        return None
    n = math.prod(plan.shape)
    if not 0 < n < _LIMIT or len(plan.outputs) > 64:
        return None
    programs, outputs, bounds = {}, {}, {}
    for name, steps in plan.outputs.items():
        if steps is None:
            continue  # the packer retains zero-count slots even if there is no kernel segment
        if len(steps) > 32:
            return None
        bound = n
        signature, constants = [], []
        ordered = True
        for step in steps:
            if step.op == "embed":
                block, gap, offset = step.args
                if not block:
                    return None
                op, args = 2, (block, gap, offset)
                bound += (bound - 1) // block * gap + offset
            elif step.op == "slice":
                inner, extent, out, start, end, stride = step.args
                if min(inner, extent, out) <= 0 or inner * extent >= _LIMIT:
                    return None
                op, args = 4, (inner, extent, start, end, stride, out)
                bound = ((bound - 1) // (inner * extent) + 1) * inner * out
            elif step.op == "permute":
                shape, dims = step.args
                permuted = tuple(shape[d] for d in dims)
                args = tuple(
                    v
                    for i, d in enumerate(dims)
                    for v in (math.prod(shape[d + 1 :]), shape[d], math.prod(permuted[i + 1 :]))
                )
                if not all(args):
                    return None
                op, bound, ordered = 3, math.prod(shape), False
            elif step.op == "index":
                inner, heads = step.args
                if not inner or not 0 < len(heads) <= _MAX_SELECTOR:
                    return None
                # This trace selects the FIRST axis. Set extent high enough that
                # the r04 kernel's generic axis calculation never wraps a live head.
                extent = max((bound + inner - 1) // inner, heads[-1] + 1)
                if extent * inner >= _LIMIT:
                    return None
                op, args = 6, (inner, extent, len(heads), *heads)
                bound = len(heads) * inner
            else:
                return None
            if not 0 < bound < _LIMIT or any(not 0 <= arg < _LIMIT for arg in args):
                return None
            signature.append((op, len(args)))
            constants.extend(args)
        if len(constants) > 256:
            return None
        programs[name] = ((tuple(signature), tuple(constants)),)
        outputs[name] = SimpleNamespace(ordered=ordered)
        bounds[name] = bound
    return _FusedPlan(programs, outputs, bounds) if programs else None


def _exact_sort(idx, bound):
    """r04's stable sort by exactly representable float32 key portions on Ascend."""
    if idx.device.type != "npu" or bound > _LIMIT:
        return torch.argsort(idx, stable=True)
    if bound <= _FLOAT32_EXACT_BOUND:
        return torch.argsort(idx.to(torch.float32), stable=True)
    keys = idx.to(torch.int32)
    low = torch.bitwise_and(keys, 65535).to(torch.float32)
    high = torch.bitwise_right_shift(keys, 16).to(torch.float32)
    first = torch.argsort(low, stable=True)
    return first.index_select(0, torch.argsort(high.index_select(0, first), stable=True))


def _needs_wide_sort(plan):
    return any(
        not slot.ordered and plan._output_bounds[name] > _FLOAT32_EXACT_BOUND for name, slot in plan.outputs.items()
    )


def _workspace_bytes(plan, changed, block=256):
    """Estimate visible tensors for admitted fused work, not total allocator peak."""
    if plan is None or not changed:
        return 0
    # CHUNK is a multiple of BLOCK, so only the last segment needs padding.
    padded = ((changed + block - 1) // block) * block
    # Reserve for the packed buffers and inputs, plus the float32 keys, int64
    # order, and rearranged outputs of a single-pass sort where applicable.
    # Wide two-pass sorts are excluded before admission.
    ordered_cost = 32 * len(plan._npu_programs) + 16
    sort_cost = 32 * sum(not slot.ordered for slot in plan.outputs.values())
    return (ordered_cost + sort_cost) * padded


logger = logging.getLogger(__name__)


def _fused_entry(rec, indices, values, output):
    from .delta_export import _slot_idx_dtype

    slots = rec.slots
    dtype = _slot_idx_dtype(slots)
    idx_parts, val_parts, counts = [], [], []
    for name, _ in slots:
        pair = output.get(name)
        count = pair[0].numel() if pair is not None else 0
        counts.append(count)
        if count:
            idx_parts.append(pair[0].to(dtype))
            val_parts.append(pair[1])
    return (
        slots,
        "bfloat16",
        torch.tensor(counts, dtype=torch.int64, device="cpu"),
        torch.cat(idx_parts) if idx_parts else indices[:0].to(dtype),
        torch.cat(val_parts) if val_parts else values[:0],
    )


class NpuSparseDeltaBatch:
    """Execute local deltas in original order, without I/O, collectives or another stream.

    The window is bounded both by rows and estimated scratch bytes. Its length
    may vary across ranks: the caller still yields the exact same directory rows
    and the checkpoint engine decides collective batching independently.
    """

    def __init__(self, index, submit, *, max_rows=128, max_bytes=32 << 20, compile_errors=()):
        self._plans = {}
        for rec in index:
            plan = _lower(rec.coordinate_plan)
            if plan is not None and not _needs_wide_sort(plan):
                self._plans[id(rec)] = plan
        self._submit = submit
        self._compile_errors = compile_errors
        self._fusion_enabled = True
        self.max_rows = max_rows
        self.max_bytes = max_bytes

    def _fused_work(self, rec, indices, values):
        if not self._fusion_enabled or not indices.numel() or values.dtype != torch.bfloat16:
            return None, 0
        plan = self._plans.get(id(rec))
        size = _workspace_bytes(plan, indices.numel())
        return (plan, size) if size <= self.max_bytes else (None, 0)

    def export(self, rows, slot_cache, *, metrics=None):
        from .delta_export import mcore_hf_delta_entry

        def flush(window):
            fused = [(plan, i, v) for (_, _, i, v, _), plan in window if plan is not None]
            outputs = None
            if fused and self._fusion_enabled:
                try:
                    outputs = iter(
                        self._submit(fused, index_dtype=torch.int32, metrics=metrics, sort_order=_exact_sort).finish()
                    )
                except self._compile_errors as exc:
                    # No row has been yielded. Replay the held deltas without
                    # the kernel, and do not keep trying a failed compiler.
                    self._fusion_enabled = False
                    logger.warning("Ascend sparse delta compilation failed; disabling fusion on this worker: %s", exc)
                else:
                    if metrics is not None:
                        metrics["max_fused_rows"] = max(metrics.get("max_fused_rows", 0), len(fused))
            for (rec, place, indices, values, pg), plan in window:
                if plan is None or outputs is None:
                    entry = mcore_hf_delta_entry(
                        rec, place, indices, values, slot_cache, use_coordinate_plan=True, coordinate_sort=_exact_sort
                    )
                else:
                    entry = _fused_entry(rec, indices, values, next(outputs))
                yield (*entry, pg)

        window = []
        work_bytes = 0
        for row in rows:
            rec, place, indices, values, pg, *extra = row
            retained = extra[0] if extra else 0
            row5 = (rec, place, indices, values, pg)
            plan, size = self._fused_work(rec, indices, values)
            row_bytes = size + retained
            if window and (work_bytes + row_bytes > self.max_bytes or plan is None and indices.numel()):
                yield from flush(window)
                window, work_bytes = [], 0
            if plan is None and (indices.numel() or not window):
                # An ordinary conversion can itself need substantial scratch.
                # Never run it alongside the preceding window's packed outputs,
                # and do not buffer empty rows before any fused work is queued.
                yield from flush([(row5, None)])
            else:
                window.append((row5, plan))
                work_bytes += row_bytes
                if len(window) == self.max_rows or work_bytes >= self.max_bytes:
                    yield from flush(window)
                    window, work_bytes = [], 0
        if window:
            yield from flush(window)


def prepare_npu_sparse_delta_batch(index, slot_cache):
    """Return None on non-Ascend devices or without an installed Ascend Triton backend."""
    if not any(rec.param is not None and rec.param.device.type == "npu" for rec in index):
        return None
    try:
        from triton.backends import backends
        from triton.compiler import errors as compiler_errors
        from triton.runtime import driver

        ascend = backends.get("ascend")
        if ascend is None or not isinstance(driver.active, ascend.driver):
            logger.info("Megatron sparse delta export requires an active Ascend Triton driver; keeping the NaN path")
            return None
        from .sparse_batch_ascend import submit_batch
    except (ImportError, OSError, RuntimeError) as exc:
        logger.info("Ascend sparse delta backend could not be initialized; keeping the NaN path: %s", exc)
        return None

    from .delta_export import prepare_sparse_delta_plans

    compile_errors = tuple(
        cls for name in ("CompilationError", "MLIRCompilationError") if (cls := getattr(compiler_errors, name, None))
    )
    prepare_sparse_delta_plans(index, slot_cache)
    return NpuSparseDeltaBatch(index, submit_batch, compile_errors=compile_errors)
