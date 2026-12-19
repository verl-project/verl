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

"""Worker-side validation and zero-copy slicing for controller-planned micro-batches."""

from collections.abc import Sequence
from itertools import accumulate, pairwise
from numbers import Integral

import torch
import torch.distributed as dist
from tensordict import TensorDict

from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.microbatch_packing import (
    LOCAL_PREPACKED_SIZES_KEY,
    PREPACKED_GLOBAL_TOKEN_NUMS_KEY,
    PREPACKED_SIZES_KEY,
    PackingSpec,
)
from verl.utils.tensor.seqlen_balancing import align_token_budget

SIZES = PREPACKED_SIZES_KEY
_LOCAL_ADMISSION = object()


def _integer(value, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _sequence(raw, name: str):
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes | bytearray) or not raw:
        raise ValueError(f"{name} must be a non-empty sequence")
    return raw


def _token_lengths(data: TensorDict) -> list[int]:
    """Count actual input tokens from ``input_ids`` (and ``attention_mask`` if padded)."""
    ids = data["input_ids"]
    if ids.ndim != 2:
        raise ValueError("input_ids must have shape [batch, sequence]")
    if ids.is_nested:
        if ids.layout == torch.jagged:
            lengths = ids.lengths()
            return (ids.offsets().diff() if lengths is None else lengths).tolist()
        return [row.numel() for row in ids.unbind()]
    mask = data["attention_mask"]
    if mask.is_nested or mask.shape != ids.shape:
        raise ValueError("padded attention_mask must have the same [batch, sequence] shape as input_ids")
    if mask.dtype != torch.bool and not ((mask == 0) | (mask == 1)).all().item():
        raise ValueError("padded attention_mask must be binary")
    return mask.sum(dim=1, dtype=torch.int64).tolist()


def _row_sizes(raw, length: int, group_size: int) -> tuple[int, ...]:
    sizes = tuple(_integer(size, SIZES) for size in _sequence(raw, SIZES))
    if sum(sizes) != length:
        raise ValueError(f"{SIZES} must cover all {length} local samples, got {sizes}")
    if any(size % group_size for size in sizes):
        raise ValueError(f"{SIZES} splits an atomic force_group_size={group_size} group: {sizes}")
    return sizes


def _check_budget(bounds, lengths: list[int], cap: int, window: int | None = None) -> None:
    for i, (start, end) in enumerate(bounds):
        tokens = sum(lengths[start:end])
        if tokens > cap:
            where = "" if window is None else f"optimizer window {window}: "
            raise ValueError(f"{where}prepacked row {i} has {tokens} actual tokens, exceeding token cap {cap}")


def _jagged_span(offsets: torch.Tensor, start: int, stop: int):
    sliced = offsets[start : stop + 1]
    lo, hi = sliced[0].item(), sliced[-1].item()
    max_len = hi - lo if stop - start == 1 else sliced.diff().max().item()
    return lo, hi, sliced - lo, max_len


def _slice_rows(data: TensorDict, start: int, stop: int, *, spans: dict | None = None) -> TensorDict:
    """Slice consecutive samples without unbinding/copying the full jagged batch per row."""
    if spans is None:
        spans = {}
    parts = {}
    for key, value in data.items():
        if isinstance(value, torch.Tensor) and value.is_nested:
            if value.layout != torch.jagged or value.lengths() is not None:
                return tu.index_select_tensor_dict(data, list(range(start, stop)))
            offsets = value.offsets()
            span_key = (offsets, start, stop)
            if span_key not in spans:
                spans[span_key] = _jagged_span(offsets, start, stop)
            lo, hi, rebased, max_len = spans[span_key]
            axis = value._ragged_idx
            values = value.values().narrow(axis - 1, lo, hi - lo)
            parts[key] = torch.nested.nested_tensor_from_jagged(
                values.contiguous(), rebased, jagged_dim=axis, max_seqlen=max_len
            )
        else:
            parts[key] = value[start:stop] if value.shape else value
    return TensorDict(parts, batch_size=[stop - start])


def _vote_max(values: list[int]) -> list[int]:
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return values
    devices = [pair.split(":")[0] for pair in dist.get_backend_config().split(",")]
    vote = torch.tensor(values, dtype=torch.int64, device="cpu" if "cpu" in devices else devices[0])
    dist.all_reduce(vote, op=dist.ReduceOp.MAX)
    return vote.tolist()


def _prepare_local(
    data: TensorDict, divisor, min_rows, sequence_length_alignment, batch_length_alignment
) -> list[TensorDict]:
    group_size = _integer(tu.get_non_tensor_data(data, "force_group_size", 1), "force_group_size")
    if tu.get_non_tensor_data(data, "use_dynamic_bsz", True) is not True:
        raise ValueError("prepacked plans require use_dynamic_bsz=True; static batching has its own splitter")

    sizes = _row_sizes(tu.get_non_tensor_data(data, SIZES, None), len(data), group_size)
    div = _integer(divisor, "num_batches_divided_by") if divisor is not None else 1
    min_r = _integer(min_rows, "min_num_micro_batch", 0) if min_rows is not None else 1
    if len(sizes) < max(1, min_r) or len(sizes) % div != 0:
        raise ValueError(f"{len(sizes)} micro-batches violate divisor={div}, min_num_micro_batch={min_r}")

    bounds = list(pairwise(accumulate(sizes, initial=0)))
    per_gpu = _integer(tu.get_non_tensor_data(data, "max_token_len_per_gpu", None), "max_token_len_per_gpu")
    sp_size = _integer(tu.get_non_tensor_data(data, "sp_size", 1), "sp_size")
    lengths = _token_lengths(data)
    if any(length < 0 for length in lengths):
        raise ValueError("input_ids lengths must be non-negative")
    lengths, cap = align_token_budget(lengths, per_gpu * sp_size, sequence_length_alignment, batch_length_alignment)
    _check_budget(bounds, lengths, cap)

    spans: dict = {}
    return [_slice_rows(data, a, b, spans=spans) for a, b in bounds]


def prepare_prepacked(
    data: TensorDict, *, divisor=None, min_rows=None, sequence_length_alignment=1, batch_length_alignment=1
) -> tuple[list[TensorDict], None]:
    """Validate and slice prepacked micro-batches before any rank enters model collectives.

    Returns ``indices=None`` because slices already preserve the exact contiguous ``0..N-1`` order.
    """
    admission = vars(data).get("_verl_update_admission")
    if type(admission) is tuple and len(admission) == 3 and admission[0] is _LOCAL_ADMISSION:
        _, bounds, spans = admission
        return [_slice_rows(data, a, b, spans=spans) for a, b in bounds], None

    error = None
    micro_batches = None
    try:
        micro_batches = _prepare_local(data, divisor, min_rows, sequence_length_alignment, batch_length_alignment)
    except Exception as exc:
        error = exc

    if dist.is_initialized() and dist.get_world_size() > 1:
        rows = len(micro_batches) if micro_batches is not None else 0
        max_rows, neg_min_rows, bad_rank = _vote_max([rows, -rows, dist.get_rank() if error is not None else -1])
        if bad_rank >= 0:
            detail = f": {error}" if dist.get_rank() == bad_rank else ""
            raise ValueError(f"Invalid prepacked plan on worker rank {bad_rank}{detail}") from error
        if max_rows != -neg_min_rows:
            raise ValueError(f"Prepacked row counts disagree across ranks: min={-neg_min_rows}, max={max_rows}")
    if error is not None:
        raise ValueError(f"Invalid prepacked plan: {error}") from error
    assert micro_batches is not None
    return micro_batches, None


def is_prepacked_update(data: TensorDict) -> bool:
    return LOCAL_PREPACKED_SIZES_KEY in data.keys()


def _prepare_update_local(worker, data: TensorDict):
    """Validate all optimizer windows on this shard before the single WORLD admission vote."""

    def get(key, default=None):
        return tu.get_non_tensor_data(data, key, default=default)

    info = worker._query_dispatch_info("train")
    spec = info.bwd_packing_spec
    if not isinstance(spec, PackingSpec) or not spec.can_pack:
        raise ValueError("this worker did not publish a packable update contract")
    config = worker.engine_config
    if config.forward_only or not config.use_dynamic_bsz or get("use_dynamic_bsz", True) is not True:
        raise ValueError("prepacked update requires a dynamic training engine")
    sp_size = _integer(get("sp_size", spec.sp_size), "sp_size")
    if sp_size != spec.sp_size:
        raise ValueError(f"sp_size={sp_size} disagrees with published update sp_size={spec.sp_size}")
    per_gpu = _integer(get("max_token_len_per_gpu", config.max_token_len_per_gpu), "max_token_len_per_gpu")
    cap = min(spec.max_token_len, per_gpu * sp_size)
    group_size = _integer(get("force_group_size", 1), "force_group_size")

    def integers(name: str, minimum: int = 1) -> tuple[int, ...]:
        return tuple(_integer(v, name, minimum) for v in _sequence(get(name), name))

    global_sizes = integers("global_mini_batch_sizes")
    pads = integers("global_mini_batch_padding_counts", minimum=0)
    raw_cells = _sequence(get(LOCAL_PREPACKED_SIZES_KEY), LOCAL_PREPACKED_SIZES_KEY)
    global_lengths = get(PREPACKED_GLOBAL_TOKEN_NUMS_KEY)
    epochs = _integer(get("epochs", 1), "epochs")
    if get("mini_batch_size") is not None or get(tu.PADDING_MASK_KEY) is not None:
        raise ValueError("prepacked update conflicts with worker-owned mini-batching")
    if not (len(global_sizes) == len(pads) == len(raw_cells)):
        raise ValueError("prepacked update window metadata lengths disagree")
    if global_lengths is not None and len(_sequence(global_lengths, PREPACKED_GLOBAL_TOKEN_NUMS_KEY)) != len(
        global_sizes
    ):
        raise ValueError(f"{PREPACKED_GLOBAL_TOKEN_NUMS_KEY} length disagrees with global_mini_batch_sizes")

    parsed_rows = [tuple(_integer(size, SIZES) for size in _sequence(raw, SIZES)) for raw in raw_cells]
    local_sizes = [sum(rows) for rows in parsed_rows]

    clean = data.exclude(
        PREPACKED_GLOBAL_TOKEN_NUMS_KEY,
        "global_mini_batch_sizes",
        "global_mini_batch_padding_counts",
        LOCAL_PREPACKED_SIZES_KEY,
        tu.PADDING_MASK_KEY,
        "epochs",
        "seed",
        "dataloader_kwargs",
        "disable_auto_offload",
    )
    actual, cap = align_token_budget(
        _token_lengths(data), cap, spec.sequence_length_alignment, spec.batch_length_alignment
    )
    if sum(local_sizes) != len(data):
        raise ValueError(f"{LOCAL_PREPACKED_SIZES_KEY} must cover all actual input lengths")

    windows = []
    row_counts: list[int] = []
    start = 0
    for i, (n, pad, size, rows) in enumerate(zip(global_sizes, pads, local_sizes, parsed_rows, strict=True)):
        if pad > n:
            raise ValueError(f"padding count {pad} exceeds global window size {n} in window {i}")
        if any(r % group_size for r in rows):
            raise ValueError(f"{SIZES} splits an atomic force_group_size={group_size} group: {rows}")
        if not spec.is_valid_num_rows(len(rows)):
            raise ValueError(f"{len(rows)} execution rows in optimizer window {i} violate published row limits")
        bounds = list(pairwise(accumulate(rows, initial=start)))
        _check_budget(bounds, actual, cap, window=i)

        window = _slice_rows(clean, start, start + size)
        tu.assign_non_tensor_data(window, "global_batch_size", max(1, n - pad))
        if global_lengths is not None:
            tokens = [int(t) for t in _sequence(global_lengths[i], "window lengths")]
            if len(tokens) != n:
                raise ValueError(f"global token list length {len(tokens)} != window size {n} in window {i}")
            tu.assign_non_tensor_data(window, "global_token_num", tokens)
        tu.assign_non_tensor_data(window, SIZES, list(rows))
        windows.append((window, tuple((a - start, b - start) for a, b in bounds)))
        row_counts.append(len(rows))
        start += size

    return windows, epochs, row_counts


def prepare_prepacked_update(worker, data: TensorDict):
    """Validate all optimizer windows with one collective admission vote across WORLD."""
    error = None
    windows, epochs, row_counts = [], 1, []
    try:
        windows, epochs, row_counts = _prepare_update_local(worker, data)
    except Exception as exc:
        error = exc

    rank = dist.get_rank() if dist.is_initialized() else 0
    row_sig = 0
    for rc in row_counts:
        row_sig = (row_sig * 10007 + rc) % ((1 << 61) - 1)
    bad_rank, max_ep, neg_min_ep, max_w, neg_min_w, max_sig, neg_min_sig = _vote_max(
        [
            rank if error is not None else -1,
            epochs,
            -epochs,
            len(row_counts),
            -len(row_counts),
            row_sig,
            -row_sig,
        ]
    )
    if bad_rank >= 0:
        detail = f": {error}" if bad_rank == rank else ""
        raise ValueError(f"Invalid prepacked update on worker rank {bad_rank}{detail}") from error
    if max_ep != -neg_min_ep or max_w != -neg_min_w or max_sig != -neg_min_sig:
        raise ValueError("Prepacked update ranks disagree on epochs, window count, or execution row counts")

    def batches():
        spans = [{} for _ in windows]
        for _ in range(epochs):
            for (window, bounds), cache in zip(windows, spans, strict=True):
                item = window.clone(recurse=False)
                item._verl_update_admission = (_LOCAL_ADMISSION, bounds, cache)
                yield item

    return batches(), len(windows) * epochs
