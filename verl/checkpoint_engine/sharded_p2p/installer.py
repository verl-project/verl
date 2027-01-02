# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Framework-agnostic typed ``LoadPlan`` and incremental ``WeightInstaller`` for ``sharded_p2p``.

Depends only on PyTorch and ``verl.checkpoint_engine.sharded_p2p.layout``, so vLLM, SGLang, and
custom inference backends share the exact same direct-scatter, batched-untranspose, stacked-MoE
unstacking, and fallback whole-tensor reassembly path across both ``stream`` and ``snapshot`` modes.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import torch

from verl.utils.distributed.device import get_torch_device
from verl.workers.engine.hf_shard import Box
from verl.workers.rollout import rank_local_bake

from .layout import SKIP, WHOLE, Segment, intersect
from .transport import _E8M0_DTYPE, copy_tensor_bytes

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

__all__ = [
    "BoxSource",
    "CompiledBatchInstallPlan",
    "LoadAction",
    "RankLocalBakeSource",
    "SKIP_ACTION",
    "Scatter",
    "ScatterTarget",
    "Skip",
    "WHOLE_ACTION",
    "WeightInstaller",
    "Whole",
]

UNTRANSPOSE_BATCH_BYTES = 256 << 20
"""Device scratch ceiling for column-major boxes staged from CPU before on-device transpose."""

LOAD_BATCH_BYTES = 512 << 20
"""Device scratch ceiling for whole fallback tensors handed to ``on_fallback``."""


@dataclass(frozen=True, slots=True)
class Skip:
    """This rank does not own the tensor; read 0 bytes."""


@dataclass(frozen=True, slots=True)
class Whole:
    """Read the full tensor and pass it to the fallback loader (e.g. ``model.load_weights`` / buffers)."""


@dataclass(frozen=True, slots=True)
class ScatterTarget:
    """One destination view for a box of a checkpoint tensor."""

    box: Box
    dst: torch.Tensor


@dataclass(frozen=True, slots=True)
class Scatter:
    """Read the union of target boxes and copy each directly into its live parameter view(s)."""

    targets: tuple[ScatterTarget, ...]


LoadAction = Skip | Whole | Scatter

SKIP_ACTION = Skip()
WHOLE_ACTION = Whole()


def _rel_slices(inner_offset: Sequence[int], outer_offset: Sequence[int], shape: Sequence[int]) -> tuple[slice, ...]:
    if not shape:
        return ()
    return tuple(slice(i - o, i - o + s) for i, o, s in zip(inner_offset, outer_offset, shape, strict=True))


def _swap_slices(slices: tuple[slice, ...]) -> tuple[slice, ...]:
    return slices[:-2] + (slices[-1], slices[-2])


def _dtypes_raw_byte_compatible(dst_dtype: torch.dtype, src_dtype: torch.dtype) -> bool:
    if dst_dtype == src_dtype:
        return True
    if _E8M0_DTYPE is not None and {dst_dtype, src_dtype} == {torch.uint8, _E8M0_DTYPE}:
        return True
    return False


def _contiguous_box_byte_span(
    seg: Segment,
    inter_off: tuple[int, ...],
    inter_shp: tuple[int, ...],
) -> Optional[tuple[int, int]]:
    """Return ``(buf_start, buf_end)`` if ``(inter_off, inter_shp)`` is one contiguous span of ``seg``."""
    itemsize = seg.dtype.itemsize
    if inter_off == seg.offset and inter_shp == seg.shape:
        return seg.start, seg.start + seg.nbytes
    # A sub-box of a row-major C-contiguous tensor is contiguous iff every dimension strictly
    # inner to the first sliced/partial dimension is full-width (after any leading size-1 dims).
    ndim = len(seg.shape)
    first_partial = -1
    for d in range(ndim):
        if inter_off[d] != seg.offset[d] or inter_shp[d] != seg.shape[d]:
            first_partial = d
            break
    if first_partial < 0:
        return seg.start, seg.start + seg.nbytes
    # All dims > first_partial must be full width; all dims < first_partial must have inter_shp == 1.
    for d in range(first_partial):
        if inter_shp[d] != 1:
            return None
    for d in range(first_partial + 1, ndim):
        if inter_off[d] != seg.offset[d] or inter_shp[d] != seg.shape[d]:
            return None
    elem_off = 0
    stride = 1
    for d in range(ndim - 1, -1, -1):
        elem_off += (inter_off[d] - seg.offset[d]) * stride
        stride *= seg.shape[d]
    nbytes = math.prod(inter_shp) * itemsize
    start = seg.start + elem_off * itemsize
    return start, start + nbytes


def _flat_u8_view(tensor: torch.Tensor) -> Optional[torch.Tensor]:
    """Return a zero-copy 1-D ``uint8`` view of a contiguous tensor, or ``None`` if non-contiguous."""
    if not tensor.is_contiguous():
        return None
    itemsize = tensor.element_size()
    nbytes = tensor.numel() * itemsize
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        tensor.untyped_storage(),
        tensor.storage_offset() * itemsize,
        (nbytes,),
        (1,),
    )


@dataclass(frozen=True, slots=True)
class CompiledBatchInstallPlan:
    """Pre-resolved direct-scatter copy table for one ``ReadBatch`` (zero per-round Python/alloc overhead)."""

    fast_copies: tuple[tuple[int, int, torch.Tensor], ...]
    """Coalesced ``(buf_byte_start, buf_byte_end, dst_u8_flat)`` contiguous byte copies."""
    slow_segments: tuple[Segment, ...]
    """Segments requiring transpose, strided copy, dtype conversion, or Whole fallback assembly."""
    seen_names: frozenset[str]
    boxed_names: frozenset[str]


class BoxSource:
    """Per-rank load plan: which boxes to pull and where each lands in live model parameters.

    Names omitted from ``plans`` default to :class:`Whole`.
    """

    name: str = "none"

    def __init__(self) -> None:
        self.plans: dict[str, LoadAction] = {}
        self.targets_version: int = 0

    def layout_boxes(self) -> Optional[dict[str, Any]]:
        """Convert ``self.plans`` into the ``boxes`` mapping expected by ``layout.compile_read_batches``."""
        if not self.plans:
            return None
        boxes: dict[str, Any] = {}
        for name, action in self.plans.items():
            if isinstance(action, Skip):
                boxes[name] = SKIP
            elif isinstance(action, Whole):
                boxes[name] = WHOLE
            else:
                unique_boxes = tuple(dict.fromkeys(t.box for t in action.targets))
                boxes[name] = unique_boxes[0] if len(unique_boxes) == 1 else unique_boxes
        return boxes

    def scatter_targets(self) -> dict[str, tuple[ScatterTarget, ...]]:
        """Return live ``{hf_name: (ScatterTarget, ...)}`` views for the current install.

        Called once at install start so implementations whose parameter storage may be remapped
        across sleep/wake cycles can refresh their views.
        """
        return {name: action.targets for name, action in self.plans.items() if isinstance(action, Scatter)}

    def is_valid(self) -> bool:
        """Return False if cached parameter views have been invalidated (e.g. across sleep/wake)."""
        return True

    def refresh(self) -> bool:
        """Validate or rebind cached destination views without changing read boxes.

        Return ``False`` if the source must be rebuilt. Subclasses that rebind views in-place
        must increment :attr:`targets_version` so downstream install-plan caches recompile.
        """
        return self.is_valid()

    def mark_loaded(self, names: Sequence[str]) -> None:  # noqa: B027
        """Optional hook called after direct-scatter writes complete."""

    def summary(self, total_names: int) -> tuple[int, int, int]:
        """Return ``(scattered, skipped, whole)`` counts across ``total_names`` checkpoint tensors."""
        scattered = sum(1 for a in self.plans.values() if isinstance(a, Scatter))
        skipped = sum(1 for a in self.plans.values() if isinstance(a, Skip))
        whole = max(total_names - scattered - skipped, 0)
        return scattered, skipped, whole


class RankLocalBakeSource(BoxSource):
    """Generic box tracer that dry-runs ``model.load_weights`` using pure PyTorch fake tensors.

    Preserves both TP sub-box scatters and full-tensor scatters (e.g. routed MoE experts, norms,
    biases), skips unowned names, and keeps model buffers on the ``Whole`` fallback path.
    """

    name: str = "rank_local_bake"

    def __init__(
        self,
        model: torch.nn.Module,
        shapes: Mapping[str, Sequence[int]],
        *,
        model_type: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.plan = rank_local_bake.bake(model, shapes, model_type=model_type)
        buffer_names = {n for n, _ in model.named_buffers()}
        live_targets = rank_local_bake.targets(model, self.plan)

        for name in self.plan.skip:
            if name not in buffer_names:
                self.plans[name] = SKIP_ACTION
        for name, dst in live_targets.items():
            box = self.plan.boxes.get(name)
            if box is None:
                # Full-tensor scatter (e.g. routed MoE expert, norm, bias).
                shape = tuple(int(d) for d in dst.shape)
                box = ((0,) * len(shape), shape)
            self.plans[name] = Scatter(targets=(ScatterTarget(box=box, dst=dst),))
        for name in buffer_names:
            if name in shapes and name not in self.plans:
                self.plans[name] = WHOLE_ACTION

    def scatter_targets(self) -> dict[str, tuple[ScatterTarget, ...]]:
        live_targets = rank_local_bake.targets(self.model, self.plan)
        out: dict[str, tuple[ScatterTarget, ...]] = {}
        for name, action in self.plans.items():
            if not isinstance(action, Scatter):
                continue
            dst = live_targets.get(name)
            if dst is not None:
                out[name] = (ScatterTarget(box=action.targets[0].box, dst=dst),)
        return out

    def mark_loaded(self, names: Sequence[str]) -> None:
        try:
            from vllm.model_executor.model_loader.reload.direct import mark_loaded
        except ImportError:
            return
        for name in names:
            sc = self.plan.scatters.get(name)
            if sc is not None:
                mark_loaded(self.model, sc.param)


class WeightInstaller:
    """Incremental installer consuming received :class:`Segment`s from ``stream`` or ``snapshot`` mode.

    Call :meth:`install_segments` once per ``ReadBatch`` (streaming / bounded sync install) or once
    with the full prefetched host mirror (async snapshot), then call :meth:`finish` to flush
    batched untransposes and any remaining fallback tensors.
    """

    def __init__(
        self,
        box_source: BoxSource,
        device: torch.device | str,
        on_fallback: Callable[[list[tuple[str, torch.Tensor]]], None],
        *,
        clone_device_views: bool = False,
        untranspose_batch_bytes: int = UNTRANSPOSE_BATCH_BYTES,
        load_batch_bytes: int = LOAD_BATCH_BYTES,
    ) -> None:
        self.box_source = box_source
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            dev = torch.device("cuda", torch.cuda.current_device())
        elif dev.type == "npu" and dev.index is None and hasattr(torch, "npu") and torch.npu.is_available():
            dev = torch.device("npu", torch.npu.current_device())
        self.device = dev
        self.on_fallback = on_fallback
        self.clone_device_views = bool(clone_device_views)
        self.untranspose_batch_bytes = int(untranspose_batch_bytes)
        self.load_batch_bytes = int(load_batch_bytes)

        self._targets = box_source.scatter_targets()
        self._boxed_names: set[str] = set()
        self._seen_names: set[str] = set()
        self._transposed_count: int = 0
        self._untranspose_s: float = 0.0
        self._loaded_fallback_names: int = 0

        # Pending host-staged transposed copies batched into bounded device scratch.
        self._pending_transposed: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._pending_transposed_bytes: int = 0

        # Partial Whole-tensor assembly (only allocated when a Whole tensor arrives in >1 segment).
        self._whole_staging: dict[str, torch.Tensor] = {}
        self._whole_received: dict[str, int] = {}
        self._whole_expected: dict[str, int] = {}

        # Completed Whole tensors waiting to flush to `on_fallback`.
        self._fallback_batch: list[tuple[str, torch.Tensor]] = []
        self._fallback_batch_bytes: int = 0

    @property
    def seen_names(self) -> set[str]:
        return self._seen_names

    def _synchronize(self, device: Optional[torch.device] = None) -> None:
        dev = self.device if device is None else device
        if dev.type != "cpu":
            get_torch_device().synchronize(dev)

    def _to_device(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device == self.device:
            return tensor.clone() if self.clone_device_views else tensor
        return tensor.to(self.device, non_blocking=(self.device.type != "cpu"))

    @torch.no_grad()
    def _flush_transposed(self, *, synchronize: bool = True) -> None:
        if not self._pending_transposed:
            return
        start = time.perf_counter()
        non_blocking = self.device.type != "cpu"
        staged: list[tuple[torch.Tensor, torch.Tensor]] = []
        for dst, stored in self._pending_transposed:
            src_dev = stored if stored.device == self.device else stored.to(self.device, non_blocking=non_blocking)
            staged.append((dst, src_dev))
        for dst, src_dev in staged:
            copy_tensor_bytes(dst, src_dev.transpose(-1, -2))
        if synchronize:
            self._synchronize()
        self._untranspose_s += time.perf_counter() - start
        self._pending_transposed.clear()
        self._pending_transposed_bytes = 0

    @torch.no_grad()
    def _flush_fallback(self) -> None:
        if not self._fallback_batch:
            return
        batch = self._fallback_batch
        self._fallback_batch = []
        self._fallback_batch_bytes = 0
        self.on_fallback(batch)
        self._loaded_fallback_names += len(batch)

    def _enqueue_fallback(self, name: str, tensor: torch.Tensor, *, detached: bool = False) -> None:
        dev_tensor = tensor if (detached and tensor.device == self.device) else self._to_device(tensor)
        nbytes = dev_tensor.numel() * dev_tensor.element_size()
        self._fallback_batch.append((name, dev_tensor))
        self._fallback_batch_bytes += nbytes
        if self._fallback_batch_bytes >= self.load_batch_bytes:
            self._flush_fallback()

    @torch.no_grad()
    def _install_whole_segment(self, seg: Segment, buffer: torch.Tensor) -> None:
        non_blocking = self.device.type != "cpu"
        is_full = seg.offset == (0,) * len(seg.global_shape) and seg.shape == seg.global_shape
        if is_full and seg.name not in self._whole_staging:
            t = seg.tensor(buffer)
            if seg.transposed:
                # Materialize row-major on target device into fresh storage: for singleton dims
                # (e.g. [1, K] small scales), transpose(-1, -2).contiguous() returns a view
                # aliasing the receive ring buffer, which would be overwritten before flush.
                stored_dev = t.transpose(-1, -2)
                if stored_dev.device != self.device:
                    stored_dev = stored_dev.to(self.device, non_blocking=non_blocking)
                out = torch.empty(seg.global_shape, dtype=seg.dtype, device=self.device)
                copy_tensor_bytes(out, stored_dev.transpose(-1, -2), non_blocking=non_blocking)
                self._enqueue_fallback(seg.name, out, detached=True)
                return
            if t.device == self.device:
                # Buffer may be reused by the next ReadBatch before on_fallback completes.
                out = torch.empty(seg.global_shape, dtype=seg.dtype, device=self.device)
                copy_tensor_bytes(out, t, non_blocking=non_blocking)
                self._enqueue_fallback(seg.name, out, detached=True)
                return
            self._enqueue_fallback(seg.name, t)
            return

        expected = math.prod(seg.global_shape)
        buf = self._whole_staging.get(seg.name)
        if buf is None:
            buf = torch.empty(seg.global_shape, dtype=seg.dtype, device=self.device)
            self._whole_staging[seg.name] = buf
            self._whole_received[seg.name] = 0
            self._whole_expected[seg.name] = expected

        dst_view = buf if not seg.shape else buf[_rel_slices(seg.offset, (0,) * len(seg.shape), seg.shape)]
        if seg.transposed:
            stored = seg.view(buffer)
            src_dev = stored if stored.device == self.device else stored.to(self.device, non_blocking=non_blocking)
            copy_tensor_bytes(dst_view, src_dev.transpose(-1, -2))
        else:
            copy_tensor_bytes(dst_view, seg.tensor(buffer), non_blocking=non_blocking)

        self._whole_received[seg.name] += math.prod(seg.shape)
        if self._whole_received[seg.name] >= expected:
            full_tensor = self._whole_staging.pop(seg.name)
            self._whole_received.pop(seg.name)
            self._whole_expected.pop(seg.name)
            self._fallback_batch.append((seg.name, full_tensor))
            self._fallback_batch_bytes += full_tensor.numel() * full_tensor.element_size()
            if self._fallback_batch_bytes >= self.load_batch_bytes:
                self._flush_fallback()

    @torch.no_grad()
    def compile_batch_plan(self, segments: Sequence[Segment]) -> CompiledBatchInstallPlan:
        """Pre-resolve a ``ReadBatch``'s segments into coalesced flat ``uint8`` copies + slow fallbacks."""
        fast_copies: list[tuple[int, int, torch.Tensor]] = []
        slow_segments: list[Segment] = []
        seen_names: set[str] = set()
        boxed_names: set[str] = set()

        for raw_seg in segments:
            for seg in raw_seg.unstack():
                seen_names.add(seg.name)
                targets = self._targets.get(seg.name)
                if targets is None:
                    slow_segments.append(seg)
                    continue

                boxed_names.add(seg.name)
                if seg.transposed:
                    slow_segments.append(seg)
                    continue

                seg_box: Box = (seg.offset, seg.shape)
                seg_fast: list[tuple[int, int, torch.Tensor]] = []
                all_fast = True
                for target in targets:
                    inter = intersect(seg_box, target.box)
                    if inter is None:
                        continue
                    inter_off, inter_shp = inter
                    dst_sl = _rel_slices(inter_off, target.box[0], inter_shp)
                    dst_view = target.dst if not dst_sl else target.dst[dst_sl]
                    if not _dtypes_raw_byte_compatible(dst_view.dtype, seg.dtype):
                        all_fast = False
                        break
                    span = _contiguous_box_byte_span(seg, inter_off, inter_shp)
                    if span is None:
                        all_fast = False
                        break
                    dst_u8 = _flat_u8_view(dst_view)
                    if dst_u8 is None:
                        all_fast = False
                        break
                    seg_fast.append((span[0], span[1], dst_u8))

                if all_fast:
                    fast_copies.extend(seg_fast)
                else:
                    slow_segments.append(seg)

        # Coalesce adjacent (buffer_span, dst_storage_span) copies into single device copy_ calls.
        coalesced: list[tuple[int, int, torch.Tensor]] = []
        for start, end, dst_u8 in fast_copies:
            if start == end:
                continue
            if coalesced:
                p_start, p_end, p_dst = coalesced[-1]
                if (
                    p_end == start
                    and p_dst.device == dst_u8.device
                    and p_dst.untyped_storage().data_ptr() == dst_u8.untyped_storage().data_ptr()
                    and p_dst.storage_offset() + p_dst.numel() == dst_u8.storage_offset()
                ):
                    merged_len = (end - p_start)
                    merged_dst = torch.empty(0, dtype=torch.uint8, device=p_dst.device).set_(
                        p_dst.untyped_storage(),
                        p_dst.storage_offset(),
                        (merged_len,),
                        (1,),
                    )
                    coalesced[-1] = (p_start, end, merged_dst)
                    continue
            coalesced.append((start, end, dst_u8))

        return CompiledBatchInstallPlan(
            fast_copies=tuple(coalesced),
            slow_segments=tuple(slow_segments),
            seen_names=frozenset(seen_names),
            boxed_names=frozenset(boxed_names),
        )

    @torch.no_grad()
    def install_compiled_batch(
        self,
        buffer: torch.Tensor,
        plan: CompiledBatchInstallPlan,
        *,
        synchronize: bool = True,
    ) -> None:
        """Execute a pre-compiled ``CompiledBatchInstallPlan`` with minimal Python/allocator overhead."""
        self._seen_names.update(plan.seen_names)
        self._boxed_names.update(plan.boxed_names)
        non_blocking = self.device.type != "cpu"
        if plan.fast_copies:
            buf_u8 = buffer.view(-1)
            for start, end, dst_u8 in plan.fast_copies:
                dst_u8.copy_(buf_u8[start:end], non_blocking=non_blocking)
        if plan.slow_segments:
            self.install_segments(buffer, plan.slow_segments, synchronize=synchronize)
            return
        if synchronize:
            self._synchronize()
            if buffer.device.type != "cpu" and buffer.device != self.device:
                self._synchronize(buffer.device)

    @torch.no_grad()
    def install_segments(
        self,
        buffer: torch.Tensor,
        segments: Sequence[Segment],
        *,
        synchronize: bool = True,
    ) -> None:
        """Install one batch of received segments out of ``buffer`` into live model weights.

        When ``synchronize=True`` (default), synchronizes before returning so the caller may
        immediately reuse ``buffer`` for the next ``ReadBatch``. Pass ``synchronize=False`` when
        pipelining across multiple receive buffers guarded by accelerator ``Event``s.
        """
        for raw_seg in segments:
            for seg in raw_seg.unstack():
                self._seen_names.add(seg.name)
                targets = self._targets.get(seg.name)
                if targets is None:
                    self._install_whole_segment(seg, buffer)
                    continue

                self._boxed_names.add(seg.name)
                seg_box: Box = (seg.offset, seg.shape)
                for target in targets:
                    inter = intersect(seg_box, target.box)
                    if inter is None:
                        continue
                    inter_off, inter_shp = inter
                    dst_sl = _rel_slices(inter_off, target.box[0], inter_shp)
                    dst_view = target.dst if not dst_sl else target.dst[dst_sl]
                    seg_sl = _rel_slices(inter_off, seg.offset, inter_shp)

                    if seg.transposed:
                        stored = seg.view(buffer)
                        stored_part = stored if not seg_sl else stored[_swap_slices(seg_sl)]
                        if stored_part.device == self.device:
                            copy_tensor_bytes(dst_view, stored_part.transpose(-1, -2))
                        else:
                            # Copy into a contiguous slice only if needed, then batch H2D + transpose.
                            self._pending_transposed.append((dst_view, stored_part))
                            self._pending_transposed_bytes += stored_part.numel() * stored_part.element_size()
                            if self._pending_transposed_bytes >= self.untranspose_batch_bytes:
                                self._flush_transposed(synchronize=synchronize)
                        self._transposed_count += 1
                    else:
                        src = seg.tensor(buffer)
                        src_part = src if not seg_sl else src[seg_sl]
                        copy_tensor_bytes(dst_view, src_part, non_blocking=(self.device.type != "cpu"))

        # Flush pending reads referencing `buffer`.
        self._flush_transposed(synchronize=synchronize)
        if synchronize:
            self._synchronize()
            if buffer.device.type != "cpu" and buffer.device != self.device:
                self._synchronize(buffer.device)

    @torch.no_grad()
    def finish(self) -> dict[str, Any]:
        """Flush all pending work, verify completeness of assembled Whole tensors, and return metrics."""
        self._flush_transposed()
        self._flush_fallback()
        if self._whole_staging:
            incomplete = {
                name: (self._whole_received[name], self._whole_expected[name]) for name in sorted(self._whole_staging)
            }
            raise RuntimeError(
                f"sharded_p2p WeightInstaller finished with {len(incomplete)} incomplete Whole tensor(s): "
                f"{list(incomplete.items())[:5]}"
            )
        if self._boxed_names:
            self.box_source.mark_loaded(sorted(self._boxed_names))
        self._synchronize()
        return {
            "box_source": self.box_source.name,
            "boxed_names": len(self._boxed_names),
            "transposed_boxes": self._transposed_count,
            "untranspose_s": self._untranspose_s,
            "loaded_names": self._loaded_fallback_names,
        }
