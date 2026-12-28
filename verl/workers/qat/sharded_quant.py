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
"""Stage-1 rank-local block quantization for sharded weight export.

All supported block-quantized formats share one parameterized descriptor
:class:`BlockQuantRecipe` ``(block_rows, block_cols, pack_factor, ...)``:

* ``MXFP8``: ``(1, 32)``, ``pack=1``, ``float8_e4m3fn`` + ``uint8`` E8M0 scale
* ``MXFP4``: ``(1, 32)``, ``pack=2``, ``uint8`` (2xE2M1) + ``uint8`` E8M0 scale
* ``FP8_BLOCK``: ``(B_r, B_c)`` (e.g. ``(128, 128)``), ``pack=1``, ``float8_e4m3fn`` + ``float32`` scale
* DeepSeek-V4 / V4.1 native: dense ``(32, 32)`` (or ``(128, 128)``) FP8 + UE8M0 ``.scale``;
  routed experts ``(1, 32)`` FP4 + E8M0 ``.scale``

Stage 1 enforces the strict non-crossing invariant: every local shard must align
to ``(block_rows, block_cols)`` boundaries so quantization is strictly rank-local
with zero cross-rank communication and bitwise identical to full-tensor export.
Unaligned cuts raise :class:`ValueError` fail-fast.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Optional

import torch

from verl.workers.engine.spec import (
    BlockPlacement,
    IndexedPlacement,
    ShardSpec,
    derive_dtensor_placement,
    runs_to_block_placement,
)

__all__ = [
    "BlockQuantRecipe",
    "index_runs_1d",
    "quantize_2d_tensor",
    "quantize_param_shard",
    "quantize_shard_stream",
]

_FP8_E4M3_MAX = 448.0
_FP4_E2M1_MAX = 6.0
# Positive E2M1 representable magnitudes indexed by 3-bit code 0..7.
_E2M1_POS_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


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


def index_runs_1d(indices: Optional[torch.Tensor]) -> tuple[tuple[int, int, int], ...]:
    """Compress a 1D flat HF index tensor into contiguous ``(hf_elem, val_elem, n)`` runs."""
    if indices is None or indices.numel() == 0:
        return ()
    idx = indices.reshape(-1)
    n = idx.numel()
    if n == 1:
        return ((int(idx[0].item()), 0, 1),)
    breaks = (idx[1:] != idx[:-1] + 1).nonzero(as_tuple=False).view(-1).cpu().tolist()
    starts = [0, *(b + 1 for b in breaks)]
    ends = [*(b + 1 for b in breaks), n]
    firsts = idx[starts].cpu().tolist()
    return tuple((int(h), int(s), int(e - s)) for h, s, e in zip(firsts, starts, ends, strict=True))


def _e8m0_from_fp32_scale(scale_fp32: torch.Tensor, target_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Upward power-of-two E8M0 rounding matching DeepSeek / TileLang ``e8m0``/``ue8m0``."""
    exp = torch.ceil(torch.log2(scale_fp32.clamp(min=2.0**-127)))
    exp_i32 = exp.to(torch.int32).clamp(-127, 127)
    pow2 = torch.exp2(exp_i32.float())
    raw_u8 = (exp_i32 + 127).to(torch.uint8)
    if target_dtype == torch.uint8:
        return pow2, raw_u8
    if target_dtype == torch.float8_e8m0fnu:
        return pow2, raw_u8.view(torch.float8_e8m0fnu)
    return pow2, pow2.to(target_dtype)


def _quantize_2d_cpu_reference(tensor_2d: torch.Tensor, recipe: BlockQuantRecipe) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch CPU reference for block FP8 / MXFP8 / MXFP4 (used in CPU CI tests)."""
    rows, cols = tensor_2d.shape
    br, bc = recipe.block_rows, recipe.block_cols
    x = tensor_2d.float()
    if recipe.is_fp4:
        assert br == 1 and bc == 32 and recipe.pack_factor == 2
        groups = x.view(rows, cols // bc, bc)
        amax = groups.abs().amax(dim=-1).clamp(min=1e-12)
        pow2, scales = _e8m0_from_fp32_scale(amax / _FP4_E2M1_MAX, recipe.scale_dtype)
        norm = groups / pow2.unsqueeze(-1)
        sign = (norm < 0).to(torch.uint8) << 3
        mag = norm.abs()
        mids = torch.tensor(_E2M1_MIDPOINTS, dtype=torch.float32, device=x.device)
        code = torch.bucketize(mag, mids).to(torch.uint8)
        nibbles = (sign | code).view(rows, cols // 2, 2)
        packed = (nibbles[..., 0] | (nibbles[..., 1] << 4)).contiguous()
        return packed.view(recipe.weight_dtype), scales.contiguous()

    tiles = x.view(rows // br, br, cols // bc, bc)
    amax = tiles.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    if recipe.scale_fmt in ("e8m0", "ue8m0"):
        scale_fp32, scales = _e8m0_from_fp32_scale(amax / _FP8_E4M3_MAX, recipe.scale_dtype)
    else:
        scale_fp32 = amax / _FP8_E4M3_MAX
        scales = scale_fp32.to(recipe.scale_dtype)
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

        q, s = fp4_quant(tensor_2d)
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


def quantize_param_shard(
    name: str,
    local: torch.Tensor,
    spec: ShardSpec,
    recipe: BlockQuantRecipe,
) -> list[tuple[str, torch.Tensor, ShardSpec]]:
    """Quantize one HF-mapped 2D parameter shard into ``[(weight_shard), (scale_shard)]``.

    Enforces Stage-1 strict block alignment: any shard whose placement crosses a
    ``(recipe.block_rows, recipe.block_cols)`` tile boundary raises ``ValueError``.
    """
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

    if not contributes or local.numel() == 0:
        if isinstance(place, IndexedPlacement):
            empty_w_place = IndexedPlacement(full_shape=w_full, runs=(), indices=None)
            empty_s_place = IndexedPlacement(full_shape=s_full, runs=(), indices=None)
        else:
            empty_w_place = BlockPlacement((0, w_full[1]), (0, 0), w_full)
            empty_s_place = BlockPlacement((0, s_full[1]), (0, 0), s_full)
        return [
            (
                w_name,
                torch.empty(0, dtype=recipe.weight_dtype, device=local.device),
                ShardSpec(
                    full_shape=w_full, place=empty_w_place, gather_group=pg, contributes=False, preserve_dtype=True
                ),
            ),
            (
                s_name,
                torch.empty(0, dtype=recipe.scale_dtype, device=local.device),
                ShardSpec(
                    full_shape=s_full, place=empty_s_place, gather_group=pg, contributes=False, preserve_dtype=True
                ),
            ),
        ]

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
            return _quantize_indexed_shard(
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
            )

    assert isinstance(place, BlockPlacement), type(place)
    local_shape = (int(place.local_shape[0]), int(place.local_shape[1]))
    global_offset = (int(place.global_offset[0]), int(place.global_offset[1]))
    _assert_block_aligned(name, (full_rows, full_cols), local_shape, global_offset, recipe)

    nr, nc = local_shape
    r0, c0 = global_offset
    q_2d, s_2d = quantize_2d_tensor(local.detach().reshape(nr, nc), recipe)
    w_place = BlockPlacement((nr, nc // pack), (r0, c0 // pack), w_full)
    s_place = BlockPlacement((nr // br, nc // bc), (r0 // br, c0 // bc), s_full)
    return [
        (
            w_name,
            q_2d.reshape(-1),
            ShardSpec(full_shape=w_full, place=w_place, gather_group=pg, contributes=True, preserve_dtype=True),
        ),
        (
            s_name,
            s_2d.reshape(-1),
            ShardSpec(full_shape=s_full, place=s_place, gather_group=pg, contributes=True, preserve_dtype=True),
        ),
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
        q_2d, s_2d = quantize_2d_tensor(local.detach().reshape(-1, bc), recipe)
        w_runs = tuple((hf // pack, val // pack, n // pack) for hf, val, n in runs)
        s_runs = tuple((hf // bc, val // bc, n // bc) for hf, val, n in runs)
    else:
        row_block_elems = br * full_cols
        block_elems = br * bc
        for hf, val, n in runs:
            if hf % row_block_elems or val % row_block_elems or n % row_block_elems:
                raise ValueError(
                    f"Stage-1 sharded quantization does not allow non-rectangular indexed runs to cross "
                    f"({br}, {bc}) block boundaries for {name!r}: run={(hf, val, n)}, full_shape={full_shape}"
                )
        q_2d, s_2d = quantize_2d_tensor(local.detach().reshape(-1, full_cols), recipe)
        w_runs = tuple((hf // pack, val // pack, n // pack) for hf, val, n in runs)
        s_runs = tuple((hf // block_elems, val // block_elems, n // block_elems) for hf, val, n in runs)

    return [
        (
            w_name,
            q_2d.reshape(-1),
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
            s_2d.reshape(-1),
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
) -> Iterator[tuple[str, torch.Tensor, ShardSpec]]:
    """Apply Stage-1 block quantization to an HF-mapped ``(name, local, ShardSpec)`` stream."""
    for name, local, spec in shards:
        recipe = recipe_fn(name, tuple(int(d) for d in spec.full_shape), local.dtype)
        if recipe is None:
            yield name, local, spec
            continue
        yield from quantize_param_shard(name, local, spec, recipe)
