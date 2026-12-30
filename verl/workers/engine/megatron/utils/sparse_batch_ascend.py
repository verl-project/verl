# Copyright 2026 Individual Contributor
# Copyright 2026 verl contributors (original Ascend fused sparse executor)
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
"""Ascend kernels for traced sparse coordinate programs.

Each program consumes shard-local sparse positions and values. All shape,
range and offset constants are metadata, not model/rank-specific formulas.
Tile compaction is stable; no atomic output reservation or dense NaN buffers.
"""

from collections import defaultdict
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

BLOCK = 256
CHUNK = 65536


@triton.jit
def _compact(
    Indices,
    Values,
    Meta,
    TmpI,
    TmpV,
    Mask,
    STRIDE: tl.constexpr,
    PROGRAM: tl.constexpr,
    BLOCK: tl.constexpr,
    BITS: tl.constexpr,
    MAGNITUDE: tl.constexpr,
    NON_NAN: tl.constexpr,
):
    tile, segment = tl.program_id(0), tl.program_id(1)
    row = Meta + segment * STRIDE
    start = tl.load(row)
    length = tl.load(row + 1)
    scratch = tl.load(row + 2)
    tiles = tl.load(row + 4)
    if tile < tiles:
        lane = tl.arange(0, BLOCK)
        position = tile * BLOCK + lane
        idx = tl.load(Indices + start + position, position < length, 0).to(tl.int32)
        if BITS == 16:
            raw_input = Values.to(tl.pointer_type(tl.int16))
            raw_output = TmpV.to(tl.pointer_type(tl.int16))
        else:
            raw_input = Values.to(tl.pointer_type(tl.int32))
            raw_output = TmpV.to(tl.pointer_type(tl.int32))
        bits = tl.load(raw_input + start + position, position < length, 0)
        # IEEE bit test retains infinities and excludes every NaN payload.
        # Raw stores preserve signed zero and subnormals without FP conversion.
        keep = (position < length) & ((bits.to(tl.int32) & MAGNITUDE) <= NON_NAN)
        arg = 5
        for operation in tl.static_range(len(PROGRAM)):
            if PROGRAM[operation][0] == 1:  # interval and constant shift
                lo = tl.load(row + arg).to(tl.int32)
                hi = tl.load(row + arg + 1).to(tl.int32)
                shift = tl.load(row + arg + 2).to(tl.int32)
                keep = keep & (idx >= lo) & (idx < hi)
                idx = idx + shift
            elif PROGRAM[operation][0] == 2:  # regular block embedding
                block = tl.load(row + arg).to(tl.int32)
                gap = tl.load(row + arg + 1).to(tl.int32)
                shift = tl.load(row + arg + 2).to(tl.int32)
                idx = idx + (idx // block) * gap + shift
            elif PROGRAM[operation][0] == 3:
                transformed = tl.full((BLOCK,), 0, tl.int32)
                for dimension in tl.static_range(PROGRAM[operation][1] // 3):
                    stride = tl.load(row + arg + dimension * 3).to(tl.int32)
                    extent = tl.load(row + arg + dimension * 3 + 1).to(tl.int32)
                    output_stride = tl.load(row + arg + dimension * 3 + 2).to(tl.int32)
                    transformed += ((idx // stride) % extent) * output_stride
                idx = transformed
            elif PROGRAM[operation][0] == 4 or PROGRAM[operation][0] == 5 or PROGRAM[operation][0] == 6:
                inner = tl.load(row + arg).to(tl.int32)
                extent = tl.load(row + arg + 1).to(tl.int32)
                prefix, coordinate, suffix = idx // (inner * extent), (idx // inner) % extent, idx % inner
                if PROGRAM[operation][0] == 4:
                    lo, hi = tl.load(row + arg + 2).to(tl.int32), tl.load(row + arg + 3).to(tl.int32)
                    step = tl.load(row + arg + 4).to(tl.int32)
                    output_extent = tl.load(row + arg + 5).to(tl.int32)
                    keep = keep & (coordinate >= lo) & (coordinate < hi) & ((coordinate - lo) % step == 0)
                    idx = (prefix * output_extent + (coordinate - lo) // step) * inner + suffix
                elif PROGRAM[operation][0] == 5:
                    selected = tl.load(row + arg + 2).to(tl.int32)
                    keep = keep & (coordinate == selected)
                    idx = prefix * inner + suffix
                else:
                    output_extent = tl.load(row + arg + 2).to(tl.int32)
                    mapped = tl.full((BLOCK,), -1, tl.int32)
                    for choice in tl.static_range(PROGRAM[operation][1] - 3):
                        selected = tl.load(row + arg + 3 + choice).to(tl.int32)
                        mapped = tl.where(coordinate == selected, choice, mapped)
                    keep = keep & (mapped >= 0)
                    idx = (prefix * output_extent + mapped) * inner + suffix
            arg += PROGRAM[operation][1]
        # Contiguous stores are important on 910B: scattered tile compaction
        # lowered to slow scalar loops. One vendor compaction handles the batch.
        output = scratch + tile * BLOCK + lane
        tl.store(TmpI + output, idx)
        tl.store(raw_output + output, bits)
        tl.store(Mask + output, keep)


@dataclass
class PendingBatch:
    indices: torch.Tensor
    values: torch.Tensor
    totals: torch.Tensor
    mask: torch.Tensor
    segments: list
    outputs: list
    keepalive: tuple
    metrics: dict | None
    sort_order: object = None

    def finish(self):
        positions = self.mask.nonzero(as_tuple=False).view(-1)
        packed_i = torch.index_select(self.indices, 0, positions)
        packed_v = torch.index_select(self.values, 0, positions)
        # One device-to-host quantity transfer for the entire submitted batch.
        counts = self.totals.cpu().tolist()
        starts, start = [], 0
        for count in counts:
            starts.append(start)
            start += count
        if start != packed_i.numel():
            raise RuntimeError("fused sparse quantities disagree with compaction")
        if self.metrics is not None:
            self.metrics["count_d2h_batches"] += 1
        result = []
        for names in self.outputs:
            record = {}
            for name, (segment_ids, ordered, bound) in names.items():
                ip, vp = [], []
                for segment in segment_ids:
                    start = starts[segment]
                    count = counts[segment]
                    if count:
                        ip.append(packed_i[start : start + count])
                        vp.append(packed_v[start : start + count])
                idx = ip[0] if len(ip) == 1 else torch.cat(ip) if ip else packed_i[:0]
                val = vp[0] if len(vp) == 1 else torch.cat(vp) if vp else packed_v[:0]
                if not ordered and idx.numel():
                    order = (
                        self.sort_order(idx, bound) if self.sort_order is not None else torch.argsort(idx, stable=True)
                    )
                    idx, val = idx[order], val[order]
                record[name] = (idx, val)
            result.append(record)
        return result


def submit_batch(records, *, index_dtype=torch.int64, metrics=None, sort_order=None):
    """records: (plan, indices, values); returns a deferred quantity transfer.

    Groups share an operation signature; their constants are per-segment data.
    Tile/chunk counts derive only from sparse input sizes, never full weights.
    """
    if not records:
        raise ValueError("empty fused batch")
    device, dtype = records[0][1].device, records[0][2].dtype
    formats = {
        torch.bfloat16: (16, 0x7FFF, 0x7F80),
        torch.float16: (16, 0x7FFF, 0x7C00),
        torch.float32: (32, 0x7FFFFFFF, 0x7F800000),
    }
    if dtype not in formats:
        raise ValueError("unsupported fused sparse value dtype")
    if device.type != "npu":
        raise ValueError("Ascend sparse executor requires NPU inputs")
    if any(
        idx.device != device
        or val.device != device
        or val.dtype != dtype
        or idx.ndim != 1
        or val.ndim != 1
        or idx.numel() != val.numel()
        for _, idx, val in records
    ):
        raise ValueError("inconsistent sparse batch tensors")
    inputs_i = torch.cat([row[1] for row in records]) if len(records) > 1 else records[0][1]
    inputs_v = torch.cat([row[2] for row in records]) if len(records) > 1 else records[0][2]
    groups = defaultdict(list)
    segments, outputs = [], []
    input_start = capacity = count_capacity = 0
    for plan, indices, values in records:
        names = {}
        for name, programs in plan._npu_programs.items():
            ids = []
            for signature, constants in programs:
                for start in range(0, indices.numel(), CHUNK):
                    length = min(CHUNK, indices.numel() - start)
                    tiles = triton.cdiv(length, BLOCK)
                    segment = len(segments)
                    row = [input_start + start, length, capacity, count_capacity, tiles]
                    segments.append(row)
                    ids.append(segment)
                    # Similar lengths share a launch, avoiding a huge padded grid.
                    groups[(signature, triton.next_power_of_2(tiles))].append((segment, [*row, *constants]))
                    capacity += tiles * BLOCK
                    count_capacity += tiles
            names[name] = (ids, plan.outputs[name].ordered, plan._output_bounds[name])
        outputs.append(names)
        input_start += indices.numel()
    output_i = torch.empty(capacity, device=device, dtype=index_dtype)
    output_v = torch.empty(capacity, device=device, dtype=dtype)
    mask = torch.empty(capacity, device=device, dtype=torch.bool)
    if not segments:
        totals = torch.empty(0, device=device, dtype=torch.int32)
        return PendingBatch(output_i, output_v, totals, mask, segments, outputs, (), metrics, sort_order)
    grouped_meta = []
    for (signature, max_tiles), items in groups.items():
        rows = [row for _, row in items]
        metadata = torch.tensor(rows, dtype=torch.int64, device=device)
        # Tile count locations are global; prefix/pack metadata preserves order.
        _compact[(max_tiles, len(rows))](
            inputs_i, inputs_v, metadata, output_i, output_v, mask, len(rows[0]), signature, BLOCK, *formats[dtype]
        )
        grouped_meta.append(metadata)
    # Vendor scan avoids concurrent sub-line scalar counter writes on 910B.
    # Both quantities and compaction use exactly the same predicate buffer.
    cumulative = torch.cumsum(mask, 0, dtype=torch.int32)
    endpoints = torch.tensor([row[2] + row[4] * BLOCK - 1 for row in segments], dtype=torch.int64, device=device)
    ends = torch.index_select(cumulative, 0, endpoints)
    totals = ends - torch.cat((ends.new_zeros(1), ends[:-1]))
    if metrics is not None:
        metrics["fused_batches"] += 1
        metrics["fused_records"] += len(records)
        metrics["fused_launches"] += len(groups)
    keepalive = (inputs_i, inputs_v, cumulative, endpoints, *grouped_meta)
    return PendingBatch(output_i, output_v, totals, mask, segments, outputs, keepalive, metrics, sort_order)
