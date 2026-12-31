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
"""Stage-1/2 block quantization for sharded weight export.

All supported block-quantized formats share one parameterized descriptor
:class:`BlockQuantRecipe` ``(block_rows, block_cols, pack_factor, ...)``:

* ``MXFP8``: ``(1, 32)``, ``pack=1``, ``float8_e4m3fn`` + ``uint8`` E8M0 scale
* ``MXFP4``: ``(1, 32)``, ``pack=2``, ``uint8`` (2xE2M1) + ``uint8`` E8M0 scale
* ``FP8_BLOCK``: ``(B_r, B_c)`` (e.g. ``(128, 128)``), ``pack=1``, ``float8_e4m3fn`` + ``float32`` scale
* DeepSeek-V4 / V4.1 native: dense ``(32, 32)`` (or ``(128, 128)``) FP8 + UE8M0 ``.scale``;
  routed experts ``(1, 32)`` FP4 + E8M0 ``.scale``

Stage 1 enforces strict local-rank alignment on every sharded backend (Megatron
TP/ETP, VeOmni MoE ``ep_fsdp``, and aligned DTensor shards) with zero cross-rank
communication. Stage 2 extends VeOmni/FSDP2 dense ``Shard(0)`` (including HSDP
``(Replicate(), Shard(0))``) 2D FP8 weights to cross ``B_r`` row boundaries via
a tiny boundary-block ``all_reduce(MAX)`` over the FSDP shard group and
deterministic single-owner scale emission, while keeping Megatron TP/ETP and
VeOmni MoE ``ep_fsdp`` strictly aligned fail-fast.

``meta_only=True`` derives exact output names, wire dtypes, full shapes, and
placements (returning zero-byte ``meta`` tensors with exact ``numel()``) without
running quantization kernels or collectives -- used by layout/window compilation
on both P2P WRITE (``_build_layout``) and RDMA READ paths.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Optional

import torch

from verl.workers.engine.spec import (
    BlockPlacement,
    IndexedPlacement,
    ShardSpec,
    _shard_dim,
    derive_dtensor_placement,
    index_runs_1d,
    runs_to_block_placement,
)

__all__ = [
    "BlockQuantRecipe",
    "FP4_SHIFTED_SCALE_DIVISOR",
    "FP8_SHIFTED_SCALE_DIVISOR",
    "index_runs_1d",
    "quantize_2d_tensor",
    "quantize_2d_tensor_group",
    "quantize_param_shard",
    "quantize_shard_stream",
    "resolve_fp4_scale_divisor",
    "resolve_fp8_scale_divisor",
]

_DEFAULT_MAX_GROUP_SHARDS = 64
_DEFAULT_MAX_GROUP_BYTES = 256 * 1024 * 1024

_FP8_E4M3_MAX = 448.0
_FP8_MIN_AMAX = 1e-4
_FP4_E2M1_MAX = 6.0
# Anti-cliff UE8M0 scale divisors for direct FP32 weight quantization (without
# BF16 intermediate rounding), matching VeOmni PR #1708 (veomni/ops/qat/scale.py).
FP4_SHIFTED_SCALE_DIVISOR = 7.0
FP8_SHIFTED_SCALE_DIVISOR = 464.0
# Positive E2M1 representable magnitudes indexed by 3-bit code 0..7.
_E2M1_POS_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def resolve_fp4_scale_divisor(dtype: torch.dtype) -> float:
    """Resolve the UE8M0 scale divisor for MXFP4 weight quantization."""
    return FP4_SHIFTED_SCALE_DIVISOR if dtype == torch.float32 else _FP4_E2M1_MAX


def resolve_fp8_scale_divisor(dtype: torch.dtype, scale_fmt: Optional[str]) -> float:
    """Resolve the scale divisor for blockwise FP8 weight quantization."""
    if dtype == torch.float32 and scale_fmt in ("e8m0", "ue8m0"):
        return FP8_SHIFTED_SCALE_DIVISOR
    return _FP8_E4M3_MAX


@dataclass(frozen=True)
class BlockQuantRecipe:
    """Parameterized 2D block-quantization descriptor for one HF weight tensor."""

    block_rows: int
    block_cols: int
    pack_factor: int
    weight_dtype: torch.dtype
    scale_dtype: torch.dtype
    scale_fmt: Optional[str]
    weight_key: str
    scale_key: str
    is_fp4: bool = False


def _e8m0_from_fp32_scale(scale_fp32: torch.Tensor, target_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Upward power-of-two E8M0 rounding matching DeepSeek / TileLang ``e8m0``/``ue8m0`` bitwise."""
    bits = scale_fp32.float().contiguous().view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    e8m0 = (exponent + (mantissa != 0).to(torch.int32)).clamp(0, 254)
    pow2 = (e8m0 << 23).view(torch.float32)
    raw_u8 = e8m0.to(torch.uint8)
    if target_dtype == torch.uint8:
        return pow2, raw_u8
    if target_dtype == torch.float8_e8m0fnu:
        return pow2, raw_u8.view(torch.float8_e8m0fnu)
    return pow2, pow2.to(target_dtype)


def _fp8_scales_from_amax(
    amax: torch.Tensor,
    recipe: BlockQuantRecipe,
    *,
    in_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP8 ``(scale_fp32, stored_scale)`` matching TileLang ``fp8_cuda``/``fp8_asc`` bitwise."""
    scale_divisor = resolve_fp8_scale_divisor(in_dtype, recipe.scale_fmt)
    raw_scale = amax.float().clamp(min=_FP8_MIN_AMAX) * (1.0 / scale_divisor)
    if recipe.scale_fmt in ("e8m0", "ue8m0"):
        return _e8m0_from_fp32_scale(raw_scale, recipe.scale_dtype)
    return raw_scale, raw_scale.to(recipe.scale_dtype)


def _quantize_2d_cpu_reference(tensor_2d: torch.Tensor, recipe: BlockQuantRecipe) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch CPU reference for block FP8 / MXFP8 / MXFP4 (used in CPU CI tests)."""
    rows, cols = tensor_2d.shape
    br, bc = recipe.block_rows, recipe.block_cols
    x = tensor_2d.float()
    if recipe.is_fp4:
        assert br == 1 and bc == 32 and recipe.pack_factor == 2
        scale_divisor = resolve_fp4_scale_divisor(tensor_2d.dtype)
        min_amax = max(_FP4_E2M1_MAX, scale_divisor) * (2.0**-126)
        groups = x.view(rows, cols // bc, bc)
        amax = groups.abs().amax(dim=-1).clamp(min=min_amax)
        pow2, scales = _e8m0_from_fp32_scale(amax * (1.0 / scale_divisor), recipe.scale_dtype)
        norm = (groups / pow2.unsqueeze(-1)).clamp(-_FP4_E2M1_MAX, _FP4_E2M1_MAX)
        sign = (norm < 0).to(torch.uint8) << 3
        mag = norm.abs()
        # Round-to-nearest-even (matches fp4_asc.py / fp4_cuda.py):
        # ties at 0.25, 1.25, 2.5, 5.0 go to even codes (0, 2, 4, 6);
        # ties at 0.75, 1.75, 3.5 also go to even codes (2, 4, 6).
        code = (
            (mag > 0.25).to(torch.uint8)
            + (mag >= 0.75).to(torch.uint8)
            + (mag > 1.25).to(torch.uint8)
            + (mag >= 1.75).to(torch.uint8)
            + (mag > 2.5).to(torch.uint8)
            + (mag >= 3.5).to(torch.uint8)
            + (mag > 5.0).to(torch.uint8)
        )
        nibbles = (sign | code).view(rows, cols // 2, 2)
        packed = (nibbles[..., 0] | (nibbles[..., 1] << 4)).contiguous()
        return packed.view(recipe.weight_dtype), scales.contiguous()

    tiles = x.view(rows // br, br, cols // bc, bc)
    amax = tiles.abs().amax(dim=(1, 3))
    scale_fp32, scales = _fp8_scales_from_amax(amax, recipe, in_dtype=tensor_2d.dtype)
    q = (tiles / scale_fp32[:, None, :, None]).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    q = q.to(recipe.weight_dtype).reshape(rows, cols).contiguous()
    return q, scales.contiguous()


def quantize_2d_tensor(tensor_2d: torch.Tensor, recipe: BlockQuantRecipe) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D high-precision tensor according to ``recipe``.

    CUDA and NPU tensors use the shared TileLang ``fp8_quant`` / ``fp4_quant``
    kernels (bitwise identical to QAT and full-tensor export); CPU tensors use
    the pure-PyTorch reference implementation.
    """
    if tensor_2d.ndim != 2:
        raise ValueError(f"Expected 2D tensor for block quantization, got shape {tuple(tensor_2d.shape)}")
    rows, cols = tensor_2d.shape
    if rows % recipe.block_rows or cols % recipe.block_cols:
        raise ValueError(
            f"Tensor shape {(rows, cols)} is not divisible by block_shape {(recipe.block_rows, recipe.block_cols)}"
        )

    if tensor_2d.device.type not in ("cuda", "npu"):
        return _quantize_2d_cpu_reference(tensor_2d, recipe)

    if recipe.is_fp4:
        from verl.workers.qat.kernel.fp4 import fp4_quant

        q, s = fp4_quant(tensor_2d, scale_divisor=resolve_fp4_scale_divisor(tensor_2d.dtype))
        q_out = q.view(recipe.weight_dtype) if q.dtype != recipe.weight_dtype else q
        if recipe.scale_dtype == torch.uint8 and s.dtype == torch.float8_e8m0fnu:
            s_out = s.view(torch.uint8)
        elif s.dtype != recipe.scale_dtype:
            s_out = s.to(recipe.scale_dtype)
        else:
            s_out = s
        return q_out, s_out

    from verl.workers.qat.kernel.fp8 import fp8_quant

    kernel_scale_dtype = (
        torch.float32
        if recipe.scale_dtype == torch.float32 or recipe.scale_fmt not in ("e8m0", "ue8m0")
        else torch.float8_e8m0fnu
    )
    q, s = fp8_quant(
        tensor_2d,
        (recipe.block_rows, recipe.block_cols),
        scale_dtype=kernel_scale_dtype,
        scale_fmt=recipe.scale_fmt,
        scale_divisor=resolve_fp8_scale_divisor(tensor_2d.dtype, recipe.scale_fmt),
    )
    if recipe.scale_dtype == torch.uint8 and s.dtype == torch.float8_e8m0fnu:
        s_out = s.view(torch.uint8)
    elif s.dtype != recipe.scale_dtype:
        s_out = s.to(recipe.scale_dtype)
    else:
        s_out = s
    return q, s_out


def quantize_2d_tensor_group(
    tensors_2d: Sequence[torch.Tensor],
    recipe: BlockQuantRecipe,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a group of same-shape 2D tensors with ``recipe`` in a single grouped kernel launch.

    Returns ``(q_group, s_group)`` with leading batch dimension ``len(tensors_2d)``.
    Bitwise identical to calling :func:`quantize_2d_tensor` on each tensor individually.
    """
    if not tensors_2d:
        raise ValueError("quantize_2d_tensor_group expects at least one 2D tensor")
    first = tensors_2d[0]
    if len(tensors_2d) == 1:
        q, s = quantize_2d_tensor(first, recipe)
        return q.unsqueeze(0), s.unsqueeze(0)
    if first.ndim != 2:
        raise ValueError(f"Expected 2D tensors for block quantization, got shape {tuple(first.shape)}")
    rows, cols = first.shape
    if rows % recipe.block_rows or cols % recipe.block_cols:
        raise ValueError(
            f"Tensor shape {(rows, cols)} is not divisible by block_shape {(recipe.block_rows, recipe.block_cols)}"
        )
    if any(t.shape != first.shape or t.dtype != first.dtype or t.device != first.device for t in tensors_2d):
        raise ValueError("quantize_2d_tensor_group requires tensors with identical shapes, dtypes, and devices")

    if first.device.type not in ("cuda", "npu"):
        pairs = [_quantize_2d_cpu_reference(t, recipe) for t in tensors_2d]
        return torch.stack([p[0] for p in pairs], dim=0), torch.stack([p[1] for p in pairs], dim=0)

    contig = [t if t.is_contiguous() else t.contiguous() for t in tensors_2d]
    if recipe.is_fp4:
        from verl.workers.qat.kernel.fp4 import fp4_grouped_quant

        q, s = fp4_grouped_quant(contig, scale_divisor=resolve_fp4_scale_divisor(first.dtype))
        q_out = q.view(recipe.weight_dtype) if q.dtype != recipe.weight_dtype else q
        if recipe.scale_dtype == torch.uint8 and s.dtype == torch.float8_e8m0fnu:
            s_out = s.view(torch.uint8)
        elif s.dtype != recipe.scale_dtype:
            s_out = s.to(recipe.scale_dtype)
        else:
            s_out = s
        return q_out, s_out

    from verl.workers.qat.kernel.fp8 import fp8_grouped_quant

    kernel_scale_dtype = (
        torch.float32
        if recipe.scale_dtype == torch.float32 or recipe.scale_fmt not in ("e8m0", "ue8m0")
        else torch.float8_e8m0fnu
    )
    q, s = fp8_grouped_quant(
        contig,
        (recipe.block_rows, recipe.block_cols),
        scale_dtype=kernel_scale_dtype,
        scale_fmt=recipe.scale_fmt,
        scale_divisor=resolve_fp8_scale_divisor(first.dtype, recipe.scale_fmt),
    )
    if recipe.scale_dtype == torch.uint8 and s.dtype == torch.float8_e8m0fnu:
        s_out = s.view(torch.uint8)
    elif s.dtype != recipe.scale_dtype:
        s_out = s.to(recipe.scale_dtype)
    else:
        s_out = s
    return q, s_out


def _derived_names(name: str, recipe: BlockQuantRecipe) -> tuple[str, str]:
    if not name.endswith(".weight"):
        raise ValueError(f"Expected '*.weight' tensor for block quantization, got {name!r}")
    prefix = name[: -len("weight")]
    return prefix + recipe.weight_key, prefix + recipe.scale_key


def _assert_block_aligned(
    name: str,
    full_shape: tuple[int, int],
    local_shape: tuple[int, int],
    global_offset: tuple[int, int],
    recipe: BlockQuantRecipe,
) -> None:
    br, bc = recipe.block_rows, recipe.block_cols
    r0, c0 = global_offset
    nr, nc = local_shape
    if r0 % br or nr % br or c0 % bc or nc % bc:
        raise ValueError(
            f"Stage-1 sharded quantization does not allow shards to cross ({br}, {bc}) block boundaries "
            f"for {name!r}: full_shape={full_shape}, local_shape={local_shape}, global_offset={global_offset}"
        )


def _dtensor_row_shard_size(spec: ShardSpec) -> Optional[int]:
    """Return the dim-0 FSDP shard group size for pure DTensor ``Shard(0)`` (or HSDP), else ``None``.

    Explicit-place specs (Megatron TP/ETP, VeOmni MoE ``ep_fsdp``) return ``None`` and stay
    strictly local-rank aligned.
    """
    if spec.place is not None or spec.mesh is None or spec.placements is None:
        return None
    shard_dims = [d for d, p in enumerate(spec.placements) if _shard_dim(p) is not None]
    if len(shard_dims) != 1 or _shard_dim(spec.placements[shard_dims[0]]) != 0:
        return None
    return int(spec.mesh.size(shard_dims[0]))


def _all_reduce_max_inplace(buf: torch.Tensor, pg) -> torch.Tensor:
    """``all_reduce(MAX)`` over ``pg``, staging CPU-offloaded tensors onto the accelerator for NCCL/HCCL."""
    import torch.distributed as dist

    orig_device = buf.device
    if orig_device.type == "cpu" and dist.get_backend(pg) != "gloo":
        from verl.utils.distributed.device import get_device_id

        dev_buf = buf.to(get_device_id())
        dist.all_reduce(dev_buf, op=dist.ReduceOp.MAX, group=pg)
        return dev_buf.to(orig_device)
    dist.all_reduce(buf, op=dist.ReduceOp.MAX, group=pg)
    return buf


def _empty_shard_pair(
    w_name: str,
    s_name: str,
    w_full: tuple[int, int],
    s_full: tuple[int, int],
    place: int | BlockPlacement | IndexedPlacement,
    pg,
    recipe: BlockQuantRecipe,
    device: torch.device | str,
) -> list[tuple[str, torch.Tensor, ShardSpec]]:
    if isinstance(place, IndexedPlacement):
        empty_w_place: BlockPlacement | IndexedPlacement = IndexedPlacement(full_shape=w_full, runs=(), indices=None)
        empty_s_place: BlockPlacement | IndexedPlacement = IndexedPlacement(full_shape=s_full, runs=(), indices=None)
    else:
        empty_w_place = BlockPlacement((0, w_full[1]), (0, 0), w_full)
        empty_s_place = BlockPlacement((0, s_full[1]), (0, 0), s_full)
    return [
        (
            w_name,
            torch.empty(0, dtype=recipe.weight_dtype, device=device),
            ShardSpec(full_shape=w_full, place=empty_w_place, gather_group=pg, contributes=False, preserve_dtype=True),
        ),
        (
            s_name,
            torch.empty(0, dtype=recipe.scale_dtype, device=device),
            ShardSpec(full_shape=s_full, place=empty_s_place, gather_group=pg, contributes=False, preserve_dtype=True),
        ),
    ]


def _quantize_row_cross_boundary(
    w_name: str,
    s_name: str,
    local: torch.Tensor,
    full_shape: tuple[int, int],
    w_full: tuple[int, int],
    s_full: tuple[int, int],
    r0: int,
    nr: int,
    pg,
    recipe: BlockQuantRecipe,
    *,
    meta_only: bool = False,
) -> list[tuple[str, torch.Tensor, ShardSpec]]:
    """Quantize a DTensor ``Shard(0)`` 2D FP8 dense shard whose row cuts cross ``B_r`` boundaries.

    Every rank in the active ``pg`` (including ``nr == 0`` tail ranks when ``full_rows < shard_size``)
    enters the ``all_reduce(MAX)`` together so the reduction is strictly deadlock-free.
    Each global block row ``b`` is written by the unique rank owning its first row ``b * B_r``,
    yielding a single contiguous scale range ``[ceil(r0 / B_r), ceil((r0 + nr) / B_r))``.
    """
    full_rows, full_cols = full_shape
    br, bc = recipe.block_rows, recipe.block_cols
    scale_rows, scale_cols = full_rows // br, full_cols // bc

    if nr > 0:
        own_b_start = (r0 + br - 1) // br
        own_b_end = (r0 + nr + br - 1) // br
        own_nb = own_b_end - own_b_start
    else:
        own_b_start = own_b_end = own_nb = 0

    w_place = (
        BlockPlacement((nr, full_cols), (r0, 0), w_full) if nr > 0 else BlockPlacement((0, w_full[1]), (0, 0), w_full)
    )
    s_place = (
        BlockPlacement((own_nb, scale_cols), (own_b_start, 0), s_full)
        if own_nb > 0
        else BlockPlacement((0, scale_cols), (0, 0), s_full)
    )

    if meta_only:
        return [
            (
                w_name,
                torch.empty((nr * full_cols,), dtype=recipe.weight_dtype, device="meta"),
                ShardSpec(full_shape=w_full, place=w_place, gather_group=pg, contributes=(nr > 0), preserve_dtype=True),
            ),
            (
                s_name,
                torch.empty((own_nb * scale_cols,), dtype=recipe.scale_dtype, device="meta"),
                ShardSpec(
                    full_shape=s_full, place=s_place, gather_group=pg, contributes=(own_nb > 0), preserve_dtype=True
                ),
            ),
        ]

    # Partition local rows [r0, r0 + nr) into:
    # - interior complete blocks [mid_start, mid_end) -> existing TileLang fp8_quant fast path
    # - at most 2 partial boundary segments (head and/or tail) -> cross-rank amax all_reduce(MAX)
    partial_segments: list[tuple[int, int, int]] = []
    mid_start = mid_end = 0
    x_2d: Optional[torch.Tensor] = None
    if nr > 0:
        x_2d = local.detach().reshape(nr, full_cols)
        r_end = r0 + nr
        mid_start = ((r0 + br - 1) // br) * br
        mid_end = (r_end // br) * br
        if mid_start <= mid_end:
            if r0 < mid_start:
                partial_segments.append((0, mid_start - r0, r0 // br))
            if mid_end < r_end:
                partial_segments.append((mid_end - r0, nr, mid_end // br))
        else:
            b_head = r0 // br
            b_last = (r_end - 1) // br
            if b_head == b_last:
                partial_segments.append((0, nr, b_head))
            else:
                split_local = (b_head + 1) * br - r0
                partial_segments.append((0, split_local, b_head))
                partial_segments.append((split_local, nr, b_last))

    amax_buf = torch.zeros((scale_rows, scale_cols), dtype=torch.float32, device=local.device)
    if x_2d is not None:
        for loc_lo, loc_hi, b_row in partial_segments:
            seg_amax = x_2d[loc_lo:loc_hi].float().abs().view(loc_hi - loc_lo, scale_cols, bc).amax(dim=(0, 2))
            amax_buf[b_row] = seg_amax
    amax_buf = _all_reduce_max_inplace(amax_buf, pg)

    if nr == 0:
        return [
            (
                w_name,
                torch.empty(0, dtype=recipe.weight_dtype, device=local.device),
                ShardSpec(full_shape=w_full, place=w_place, gather_group=pg, contributes=False, preserve_dtype=True),
            ),
            (
                s_name,
                torch.empty(0, dtype=recipe.scale_dtype, device=local.device),
                ShardSpec(full_shape=s_full, place=s_place, gather_group=pg, contributes=False, preserve_dtype=True),
            ),
        ]

    assert x_2d is not None
    q_2d = torch.empty((nr, full_cols), dtype=recipe.weight_dtype, device=local.device)
    s_own = (
        torch.empty((own_nb, scale_cols), dtype=recipe.scale_dtype, device=local.device)
        if own_nb > 0
        else torch.empty(0, dtype=recipe.scale_dtype, device=local.device)
    )

    if mid_start < mid_end:
        q_mid, s_mid = quantize_2d_tensor(x_2d[mid_start - r0 : mid_end - r0].contiguous(), recipe)
        q_2d[mid_start - r0 : mid_end - r0] = q_mid
        b_mid_start = mid_start // br
        b_mid_end = mid_end // br
        s_own[b_mid_start - own_b_start : b_mid_end - own_b_start] = s_mid

    for loc_lo, loc_hi, b_row in partial_segments:
        scale_fp32, scale_stored = _fp8_scales_from_amax(amax_buf[b_row], recipe, in_dtype=local.dtype)
        seg = x_2d[loc_lo:loc_hi].float().view(loc_hi - loc_lo, scale_cols, bc)
        q_seg = (seg / scale_fp32.view(1, scale_cols, 1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(recipe.weight_dtype)
        q_2d[loc_lo:loc_hi] = q_seg.reshape(loc_hi - loc_lo, full_cols)
        if own_b_start <= b_row < own_b_end:
            s_own[b_row - own_b_start] = scale_stored

    return [
        (
            w_name,
            q_2d.reshape(-1),
            ShardSpec(full_shape=w_full, place=w_place, gather_group=pg, contributes=True, preserve_dtype=True),
        ),
        (
            s_name,
            s_own.reshape(-1),
            ShardSpec(full_shape=s_full, place=s_place, gather_group=pg, contributes=(own_nb > 0), preserve_dtype=True),
        ),
    ]


@dataclass(frozen=True, slots=True)
class _PendingLocalBlockShard:
    """Validated Stage-1 rank-local 2D shard queued for grouped quantization."""

    w_name: str
    s_name: str
    tensor_2d: torch.Tensor
    w_spec: ShardSpec
    s_spec: ShardSpec
    recipe: BlockQuantRecipe


def _resolve_param_shard(
    name: str,
    local: torch.Tensor,
    spec: ShardSpec,
    recipe: BlockQuantRecipe,
    *,
    meta_only: bool = False,
):
    """Validate and classify one HF-mapped 2D parameter shard without running kernels or collectives."""
    if len(spec.full_shape) != 2:
        raise ValueError(f"Block quantization expects 2D full_shape for {name!r}, got {spec.full_shape}")
    full_rows, full_cols = int(spec.full_shape[0]), int(spec.full_shape[1])
    br, bc, pack = recipe.block_rows, recipe.block_cols, recipe.pack_factor
    if full_rows % br or full_cols % bc or full_cols % pack:
        raise ValueError(
            f"Full shape {(full_rows, full_cols)} for {name!r} is not divisible by "
            f"block_shape={(br, bc)} / pack_factor={pack}"
        )

    w_name, s_name = _derived_names(name, recipe)
    w_full = (full_rows, full_cols // pack)
    s_full = (full_rows // br, full_cols // bc)

    if spec.place is not None:
        place, contributes, pg = spec.place, spec.contributes, spec.gather_group
    else:
        place, contributes, pg = derive_dtensor_placement(spec)

    empty_dev: torch.device | str = "meta" if meta_only else local.device
    if not contributes:
        return "empty", _empty_shard_pair(w_name, s_name, w_full, s_full, place, pg, recipe, empty_dev)

    # Stage 2: VeOmni / FSDP2 dense DTensor Shard(0) (including HSDP) with 2D FP8 block_rows > 1.
    # Evaluated BEFORE checking local.numel() == 0 so nr == 0 tail ranks (when full_rows < shard_size)
    # still participate in the shard-group all_reduce(MAX) without deadlocking.
    row_shard_size = _dtensor_row_shard_size(spec)
    if (
        row_shard_size is not None
        and row_shard_size > 1
        and br > 1
        and not recipe.is_fp4
        and pack == 1
        and pg is not None
        and isinstance(place, BlockPlacement)
        and int(place.global_offset[1]) == 0
        and int(place.local_shape[1]) == full_cols
    ):
        chunk = (full_rows + row_shard_size - 1) // row_shard_size
        if chunk % br != 0:
            return (
                "cross_boundary",
                (
                    w_name,
                    s_name,
                    local,
                    (full_rows, full_cols),
                    w_full,
                    s_full,
                    int(place.global_offset[0]),
                    int(place.local_shape[0]),
                    pg,
                    recipe,
                ),
            )

    if local.numel() == 0:
        return "empty", _empty_shard_pair(w_name, s_name, w_full, s_full, place, pg, recipe, empty_dev)

    # Normalize int (replicated / whole tensor) -> BlockPlacement.
    if isinstance(place, int):
        if place != 0 or local.numel() != full_rows * full_cols:
            raise ValueError(
                f"Unexpected flat offset placement {place} with local numel={local.numel()} "
                f"for 2D tensor {name!r} shape {(full_rows, full_cols)}"
            )
        place = BlockPlacement((full_rows, full_cols), (0, 0), (full_rows, full_cols))

    # Promote rectangular IndexedPlacement (TP ColumnParallel / RowParallel / EP) to BlockPlacement.
    if isinstance(place, IndexedPlacement):
        runs = place.runs if place.runs is not None else index_runs_1d(place.indices)
        promoted = runs_to_block_placement(runs, (full_rows, full_cols))
        if promoted is not None:
            place = promoted
        else:
            return (
                "indexed",
                (
                    name,
                    w_name,
                    s_name,
                    local,
                    (full_rows, full_cols),
                    w_full,
                    s_full,
                    runs,
                    pg,
                    recipe,
                ),
            )

    assert isinstance(place, BlockPlacement), type(place)
    local_shape = (int(place.local_shape[0]), int(place.local_shape[1]))
    global_offset = (int(place.global_offset[0]), int(place.global_offset[1]))
    _assert_block_aligned(name, (full_rows, full_cols), local_shape, global_offset, recipe)

    nr, nc = local_shape
    r0, c0 = global_offset
    w_place = BlockPlacement((nr, nc // pack), (r0, c0 // pack), w_full)
    s_place = BlockPlacement((nr // br, nc // bc), (r0 // br, c0 // bc), s_full)
    w_spec = ShardSpec(full_shape=w_full, place=w_place, gather_group=pg, contributes=True, preserve_dtype=True)
    s_spec = ShardSpec(full_shape=s_full, place=s_place, gather_group=pg, contributes=True, preserve_dtype=True)
    if meta_only:
        q_flat = torch.empty((nr * (nc // pack),), dtype=recipe.weight_dtype, device="meta")
        s_flat = torch.empty(((nr // br) * (nc // bc),), dtype=recipe.scale_dtype, device="meta")
        return "ready", [(w_name, q_flat, w_spec), (s_name, s_flat, s_spec)]

    tensor_2d = local.detach().reshape(nr, nc)
    if not tensor_2d.is_contiguous():
        tensor_2d = tensor_2d.contiguous()
    return "local_block", _PendingLocalBlockShard(
        w_name=w_name,
        s_name=s_name,
        tensor_2d=tensor_2d,
        w_spec=w_spec,
        s_spec=s_spec,
        recipe=recipe,
    )


def quantize_param_shard(
    name: str,
    local: torch.Tensor,
    spec: ShardSpec,
    recipe: BlockQuantRecipe,
    *,
    meta_only: bool = False,
) -> list[tuple[str, torch.Tensor, ShardSpec]]:
    """Quantize one HF-mapped 2D parameter shard into ``[(weight_shard), (scale_shard)]``.

    Supports:
    - Stage 1 (all backends): strict local-rank alignment to ``(block_rows, block_cols)``.
    - Stage 2 (VeOmni / FSDP2 dense DTensor ``Shard(0)`` / HSDP): cross-boundary 2D FP8
      row cuts via ``all_reduce(MAX)`` over the shard group with single-owner scale emission.
    - ``meta_only=True``: validates shapes/alignment and emits exact placements with zero-byte
      ``meta`` tensors (no quantization kernels or collectives).
    """
    kind, payload = _resolve_param_shard(name, local, spec, recipe, meta_only=meta_only)
    if kind in ("empty", "ready"):
        return payload
    if kind == "cross_boundary":
        return _quantize_row_cross_boundary(*payload, meta_only=meta_only)
    if kind == "indexed":
        return _quantize_indexed_shard(*payload, meta_only=meta_only)
    assert kind == "local_block" and isinstance(payload, _PendingLocalBlockShard)
    q_2d, s_2d = quantize_2d_tensor(payload.tensor_2d, payload.recipe)
    return [
        (payload.w_name, q_2d.reshape(-1), payload.w_spec),
        (payload.s_name, s_2d.reshape(-1), payload.s_spec),
    ]


def _quantize_indexed_shard(
    name: str,
    w_name: str,
    s_name: str,
    local: torch.Tensor,
    full_shape: tuple[int, int],
    w_full: tuple[int, int],
    s_full: tuple[int, int],
    runs: tuple[tuple[int, int, int], ...],
    pg,
    recipe: BlockQuantRecipe,
    *,
    meta_only: bool = False,
) -> list[tuple[str, torch.Tensor, ShardSpec]]:
    """Quantize a non-rectangular ``IndexedPlacement`` when every run aligns to ``(B_r, B_c)``."""
    _full_rows, full_cols = full_shape
    br, bc, pack = recipe.block_rows, recipe.block_cols, recipe.pack_factor
    if br == 1:
        for hf, val, n in runs:
            if hf % bc or val % bc or n % bc:
                raise ValueError(
                    f"Stage-1 sharded quantization does not allow indexed runs to cross (1, {bc}) "
                    f"boundaries for {name!r}: run={(hf, val, n)}, full_shape={full_shape}"
                )
        w_runs = tuple((hf // pack, val // pack, n // pack) for hf, val, n in runs)
        s_runs = tuple((hf // bc, val // bc, n // bc) for hf, val, n in runs)
        if meta_only:
            q_flat = torch.empty((sum(n for _, _, n in w_runs),), dtype=recipe.weight_dtype, device="meta")
            s_flat = torch.empty((sum(n for _, _, n in s_runs),), dtype=recipe.scale_dtype, device="meta")
        else:
            q_2d, s_2d = quantize_2d_tensor(local.detach().reshape(-1, bc), recipe)
            q_flat = q_2d.reshape(-1)
            s_flat = s_2d.reshape(-1)
    else:
        row_block_elems = br * full_cols
        block_elems = br * bc
        for hf, val, n in runs:
            if hf % row_block_elems or val % row_block_elems or n % row_block_elems:
                raise ValueError(
                    f"Stage-1 sharded quantization does not allow non-rectangular indexed runs to cross "
                    f"({br}, {bc}) block boundaries for {name!r}: run={(hf, val, n)}, full_shape={full_shape}"
                )
        w_runs = tuple((hf // pack, val // pack, n // pack) for hf, val, n in runs)
        s_runs = tuple((hf // block_elems, val // block_elems, n // block_elems) for hf, val, n in runs)
        if meta_only:
            q_flat = torch.empty((sum(n for _, _, n in w_runs),), dtype=recipe.weight_dtype, device="meta")
            s_flat = torch.empty((sum(n for _, _, n in s_runs),), dtype=recipe.scale_dtype, device="meta")
        else:
            q_2d, s_2d = quantize_2d_tensor(local.detach().reshape(-1, full_cols), recipe)
            q_flat = q_2d.reshape(-1)
            s_flat = s_2d.reshape(-1)

    return [
        (
            w_name,
            q_flat,
            ShardSpec(
                full_shape=w_full,
                place=IndexedPlacement(full_shape=w_full, runs=w_runs),
                gather_group=pg,
                contributes=True,
                preserve_dtype=True,
            ),
        ),
        (
            s_name,
            s_flat,
            ShardSpec(
                full_shape=s_full,
                place=IndexedPlacement(full_shape=s_full, runs=s_runs),
                gather_group=pg,
                contributes=True,
                preserve_dtype=True,
            ),
        ),
    ]


def quantize_shard_stream(
    shards: Iterable[tuple[str, torch.Tensor, ShardSpec]],
    recipe_fn: Callable[[str, tuple[int, ...], torch.dtype], Optional[BlockQuantRecipe]],
    *,
    meta_only: bool = False,
    max_group_shards: int = _DEFAULT_MAX_GROUP_SHARDS,
    max_group_bytes: int = _DEFAULT_MAX_GROUP_BYTES,
) -> Iterator[tuple[str, torch.Tensor, ShardSpec]]:
    """Apply Stage-1/2 block quantization to an HF-mapped ``(name, local, ShardSpec)`` stream.

    Rank-local Stage-1 ``BlockPlacement`` shards (including VeOmni ``EP + FSDP`` and Megatron
    ``EP + ETP`` MoE experts, which are guaranteed local-rank aligned) are batched by
    ``(recipe, local_shape, dtype, device)`` into bounded FIFO-preserving windows so each bucket
    executes in a single grouped kernel launch while preserving exact original stream order.
    Empty ``contributes=False`` shards do not break an open batch; any cross-boundary dense
    Stage-2 shard flushes the pending window before entering its collective.
    """
    if meta_only or max_group_shards <= 1:
        for name, local, spec in shards:
            recipe = recipe_fn(name, tuple(int(d) for d in spec.full_shape), local.dtype)
            if recipe is None:
                yield name, local, spec
                continue
            yield from quantize_param_shard(name, local, spec, recipe, meta_only=meta_only)
        return

    pending: list[Optional[list[tuple[str, torch.Tensor, ShardSpec]]]] = []
    buckets: dict[
        tuple[BlockQuantRecipe, int, int, torch.dtype, torch.device],
        list[tuple[int, _PendingLocalBlockShard]],
    ] = {}
    pending_quant_shards = 0
    pending_quant_bytes = 0
    # Empty (contributes=False) EP placeholders carry 0 device bytes; allow enough
    # slots so high-EP MoE streams (e.g. EP=64) still batch a full window of active experts.
    max_pending_slots = max(max_group_shards * 64, 4096)

    def _flush() -> Iterator[tuple[str, torch.Tensor, ShardSpec]]:
        nonlocal pending_quant_shards, pending_quant_bytes
        if not pending:
            return
        for key, entries in buckets.items():
            bucket_recipe = key[0]
            q_group, s_group = quantize_2d_tensor_group([item.tensor_2d for _, item in entries], bucket_recipe)
            for idx, (slot_idx, item) in enumerate(entries):
                pending[slot_idx] = [
                    (item.w_name, q_group[idx].reshape(-1), item.w_spec),
                    (item.s_name, s_group[idx].reshape(-1), item.s_spec),
                ]
        for pair in pending:
            assert pair is not None
            yield from pair
        pending.clear()
        buckets.clear()
        pending_quant_shards = 0
        pending_quant_bytes = 0

    for name, local, spec in shards:
        recipe = recipe_fn(name, tuple(int(d) for d in spec.full_shape), local.dtype)
        if recipe is None:
            if pending:
                yield from _flush()
            yield name, local, spec
            continue

        kind, payload = _resolve_param_shard(name, local, spec, recipe, meta_only=False)
        if kind == "empty":
            if not pending:
                yield from payload
                continue
            if len(pending) >= max_pending_slots:
                yield from _flush()
                yield from payload
                continue
            pending.append(payload)
            continue

        if kind == "cross_boundary":
            if pending:
                yield from _flush()
            yield from _quantize_row_cross_boundary(*payload, meta_only=False)
            continue

        if kind == "indexed":
            if pending:
                yield from _flush()
            yield from _quantize_indexed_shard(*payload, meta_only=False)
            continue

        if kind == "ready":
            if pending:
                yield from _flush()
            yield from payload
            continue

        assert kind == "local_block" and isinstance(payload, _PendingLocalBlockShard)
        nr, nc = payload.tensor_2d.shape
        nbytes = payload.tensor_2d.numel() * payload.tensor_2d.element_size()
        if pending_quant_shards >= max_group_shards or (
            pending_quant_shards > 0 and pending_quant_bytes + nbytes > max_group_bytes
        ):
            yield from _flush()

        slot_idx = len(pending)
        pending.append(None)
        key = (payload.recipe, nr, nc, payload.tensor_2d.dtype, payload.tensor_2d.device)
        buckets.setdefault(key, []).append((slot_idx, payload))
        pending_quant_shards += 1
        pending_quant_bytes += nbytes

    if pending:
        yield from _flush()
