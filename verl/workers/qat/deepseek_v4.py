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
"""DeepSeek-V4 / V4.1 BF16-to-checkpoint FP8/MXFP4 re-quantization helpers.

Pure-PyTorch quantization routines (inlined from Megatron-Bridge without a
Megatron or vLLM import) used when a BF16 training engine such as AutoModel
refits a rollout expecting DeepSeek-V4's private mixed FP8/MXFP4 layout.
"""

from collections.abc import Callable, Iterable, Iterator

import torch
import torch.nn.functional as F

# Default FP8 weight block size for DeepSeek-V4-Flash (128x128). DeepSeek-V4.1-Flash
# uses 32x32; pass the correct value via iter_deepseek_v4_weights(block_size=...).
_DSV4_DEFAULT_BLOCK_SIZE = 128
_DSV4_SUPPORTED_EXPERT_DTYPES = ("fp4", "fp8")
_DSV4_UNQUANTIZED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_FP8_E4M3_MAX = 448.0
_MXFP4_SF_BLOCK = 32
_FP4_E2M1_MAX = 6.0

_DSV4_FP8_LINEAR_LEAVES = frozenset(
    {
        "wq_a",
        "wkv",
        "wq_b",
        "wo_a",
        "wo_b",
        "w1",
        "w2",
        "w3",
    }
)

# w1/w2/w3 are shared-expert leaves; routed experts use the same names but are
# matched by the ``.experts.`` branch in ``iter_deepseek_v4_weights`` (MXFP4).
_DSV4_FP8_LINEAR_PARENTS = frozenset({"shared_experts", "indexer", "attn"})


def _is_float8_e8m0_dtype(dtype: torch.dtype) -> bool:
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    return e8m0 is not None and dtype == e8m0


def _scale_from_amax(amax: torch.Tensor, max_quantized_value: float, scale_dtype: torch.dtype) -> torch.Tensor:
    """Compute per-block quantization scales from block absolute maxima."""
    scale = torch.where(amax > 0, amax / max_quantized_value, torch.ones_like(amax))
    if _is_float8_e8m0_dtype(scale_dtype):
        scale = scale.clamp(min=2.0**-127, max=2.0**127)
        return torch.exp2(torch.ceil(torch.log2(scale)))
    return scale


def _quantize_fp8_2d_blocks(
    weight: torch.Tensor,
    source_scale: torch.Tensor,
    *,
    name: str = "",
    block_size: int = _DSV4_DEFAULT_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D weight to FP8 E4M3 with 2-D block scales matching ``source_scale``."""
    rows, cols = weight.shape
    scale_rows, scale_cols = source_scale.shape
    expected_shape = (
        (rows + block_size - 1) // block_size,
        (cols + block_size - 1) // block_size,
    )
    if (scale_rows, scale_cols) != expected_shape:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(
            f"Unsupported FP8 scale geometry{label}: "
            f"weight={tuple(weight.shape)} scale={tuple(source_scale.shape)} expected={expected_shape}"
        )
    weight_f32 = weight.to(torch.float32)
    pad_rows = scale_rows * block_size - rows
    pad_cols = scale_cols * block_size - cols
    if pad_rows or pad_cols:
        weight_f32 = F.pad(weight_f32, (0, pad_cols, 0, pad_rows))
    blocks = weight_f32.view(scale_rows, block_size, scale_cols, block_size).transpose(1, 2)
    scale_f32 = _scale_from_amax(blocks.abs().amax(dim=(-1, -2)), _FP8_E4M3_MAX, source_scale.dtype)
    q_blocks = (blocks / scale_f32[:, :, None, None]).to(torch.float8_e4m3fn)
    q_weight = q_blocks.transpose(1, 2).reshape(scale_rows * block_size, scale_cols * block_size)[:rows, :cols]
    return q_weight.contiguous(), scale_f32.to(dtype=source_scale.dtype)


def quantize_fp8_per_row_tiles(
    weight: torch.Tensor,
    source_scale: torch.Tensor,
    *,
    name: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D weight to FP8 E4M3 using per-row column tiles matching ``source_scale``."""
    rows, cols = weight.shape
    scale_rows, scale_cols = source_scale.shape
    if scale_rows != rows or scale_cols <= 0 or cols % scale_cols != 0:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(
            f"Unsupported per-row FP8 scale geometry{label}: "
            f"weight={tuple(weight.shape)} scale={tuple(source_scale.shape)}"
        )
    tile_cols = cols // scale_cols
    grouped = weight.to(torch.float32).reshape(rows, scale_cols, tile_cols)
    scale_f32 = _scale_from_amax(grouped.abs().amax(dim=-1), _FP8_E4M3_MAX, source_scale.dtype)
    q_weight = (grouped / scale_f32[:, :, None]).to(torch.float8_e4m3fn).reshape(rows, cols)
    return q_weight.contiguous(), scale_f32.to(dtype=source_scale.dtype)


def dsv4_fp8_linear_leaf(name: str) -> str | None:
    """Return the FP8 linear leaf of a checkpoint-layout stream key, or ``None``."""
    if not name.endswith(".weight"):
        return None
    base = name[: -len(".weight")]
    if ".experts." in base:  # routed experts are MXFP4, handled separately
        return None
    if base.endswith(".base_layer"):  # strip LoRA wrapper segment
        base = base[: -len(".base_layer")]
    parts = base.split(".")
    if len(parts) < 2:
        return None
    leaf = parts[-1]
    parent = parts[-2]
    if parent == "engram" and leaf == "wkv":
        return leaf
    # ``indexer.wq_b`` -> parent ``indexer``; ``attn.wq_a`` -> parent ``attn``;
    # ``shared_experts.w1`` -> parent ``shared_experts``.
    if leaf in _DSV4_FP8_LINEAR_LEAVES and parent in _DSV4_FP8_LINEAR_PARENTS:
        return leaf
    return None


def quantize_dsv4_fp8_linear(
    weight: torch.Tensor,
    leaf: str,
    block_size: int = _DSV4_DEFAULT_BLOCK_SIZE,
    scale_dtype: torch.dtype = torch.float8_e8m0fnu,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Re-quantize a BF16 FP8 linear (or FP8 expert) weight to FP8 E4M3 + block scale.

    ``block_size`` is the checkpoint's FP8 weight block size (e.g. 128 for
    DeepSeek-V4-Flash, 32 for DeepSeek-V4.1-Flash). ``scale_dtype`` is
    ``torch.float8_e8m0fnu`` for ``expert_dtype="fp4"`` checkpoints and
    ``torch.float32`` for ``expert_dtype="fp8"`` checkpoints (Flash-Base).
    """
    rows, cols = weight.shape
    src_scale = torch.empty(
        (rows + block_size - 1) // block_size,
        (cols + block_size - 1) // block_size,
        dtype=scale_dtype,
        device=weight.device,
    )
    return _quantize_fp8_2d_blocks(weight, src_scale, name=f"dsv4_fp8_{leaf}", block_size=block_size)


def _quantize_mxfp4_e2m1_like_scale(
    weight: torch.Tensor,
    source_scale: torch.Tensor,
    *,
    name: str = "",
    block_size: int = _MXFP4_SF_BLOCK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D weight to packed MXFP4 E2M1 with E8M0 (uint8) scales of ``source_scale``'s geometry."""
    if weight.ndim != 2:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(f"MXFP4 quantized export expects a 2-D weight{label}, got {weight.ndim}D")
    rows, cols = weight.shape
    if cols % 2 != 0 or cols % block_size != 0 or source_scale.shape != (rows, cols // block_size):
        label = f" for {name!r}" if name else ""
        raise RuntimeError(
            f"Unsupported MXFP4 geometry{label}: weight={tuple(weight.shape)} scale={tuple(source_scale.shape)}"
        )
    weight_f32 = weight.to(torch.float32)
    packed = torch.empty((rows, cols // 2), dtype=torch.uint8, device=weight.device)
    scale_f32 = torch.empty(tuple(source_scale.shape), dtype=torch.float32, device=weight.device)
    boundaries = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32, device=weight.device)
    max_chunk_elements = 16_000_000
    rows_per_chunk = max(1, min(rows, max_chunk_elements // max(cols, 1)))
    scale_cols = source_scale.shape[1]
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, rows)
        chunk = weight_f32[row_start:row_end].reshape(-1, scale_cols, block_size)
        chunk_amax = chunk.abs().amax(dim=-1)
        unrounded_scale = torch.where(chunk_amax > 0, chunk_amax / _FP4_E2M1_MAX, torch.ones_like(chunk_amax))
        chunk_scale = torch.exp2(torch.ceil(torch.log2(unrounded_scale)).clamp(min=-127, max=127))
        scale_f32[row_start:row_end] = chunk_scale
        normalized = chunk / chunk_scale[:, :, None]
        abs_norm = normalized.abs()
        codes = torch.bucketize(abs_norm, boundaries).to(torch.uint8)
        # Round-to-nearest-even at odd FP4 midpoints (0.75 -> 2, 1.75 -> 4, 3.5 -> 6).
        tie_up = ((codes & 1) == 1) & (abs_norm == boundaries[codes.clamp(max=6).long()])
        codes = ((codes + tie_up.to(torch.uint8)) | ((normalized < 0).to(torch.uint8) * 8)).reshape(
            row_end - row_start, cols
        )
        lo = codes[:, 0::2].to(torch.int16)
        hi = codes[:, 1::2].to(torch.int16)
        packed[row_start:row_end] = (lo | (hi << 4)).to(torch.uint8)
    output_scale = (torch.log2(scale_f32).round() + 127).clamp(min=0, max=254).to(torch.uint8)
    return packed.contiguous().view(torch.int8), output_scale


def _quantize_expert_to_mxfp4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D BF16 expert weight to packed MXFP4 E2M1 + E8M0 scale."""
    rows, cols = weight.shape
    scale_geom = torch.empty(rows, cols // _MXFP4_SF_BLOCK, dtype=torch.uint8, device=weight.device)
    return _quantize_mxfp4_e2m1_like_scale(weight, scale_geom, name="dsv4_expert")


def _module_name_from_weight_key(name: str) -> str:
    base = name[: -len(".weight")] if name.endswith(".weight") else name
    if base.endswith(".base_layer"):
        base = base[: -len(".base_layer")]
    return base


def iter_deepseek_v4_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    block_size: int = _DSV4_DEFAULT_BLOCK_SIZE,
    *,
    expert_dtype: str = "fp4",
    is_ignored: Callable[[str], bool] | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Re-quantize a BF16 DeepSeek-V4 refit stream into the checkpoint's FP8/MXFP4 layout.

    For ``expert_dtype="fp4"``, BF16 routed experts become MXFP4 + E8M0 scales
    and BF16 FP8 linears become FP8 + E8M0 scales. For ``expert_dtype="fp8"``
    (e.g. DeepSeek-V4-Flash-Base), both BF16 routed experts and BF16 FP8 linears
    become FP8 + FP32 block scales. Ignored layers and already-quantized tensors
    pass through unchanged.
    """
    expert_dtype_norm = str(expert_dtype).lower()
    if expert_dtype_norm not in _DSV4_SUPPORTED_EXPERT_DTYPES:
        raise NotImplementedError(
            f"Unsupported DeepSeek-V4 expert_dtype={expert_dtype!r}; expected one of {_DSV4_SUPPORTED_EXPERT_DTYPES}"
        )
    linear_scale_dtype = torch.float8_e8m0fnu if expert_dtype_norm == "fp4" else torch.float32

    for name, weight in weights:
        is_unquantized = weight.dtype in _DSV4_UNQUANTIZED_DTYPES
        if is_unquantized and is_ignored is not None:
            mod = _module_name_from_weight_key(name)
            if is_ignored(mod):
                yield name, weight
                continue
        if ".experts." in name and name.endswith(".weight") and is_unquantized:
            if expert_dtype_norm == "fp4":
                q_weight, scale = _quantize_expert_to_mxfp4(weight)
            else:
                q_weight, scale = quantize_dsv4_fp8_linear(
                    weight, "expert", block_size=block_size, scale_dtype=torch.float32
                )
            yield name, q_weight
            yield name[: -len(".weight")] + ".scale", scale
            continue
        fp8_leaf = dsv4_fp8_linear_leaf(name)
        if fp8_leaf is not None and is_unquantized:
            fp8_weight, scale = quantize_dsv4_fp8_linear(
                weight, fp8_leaf, block_size=block_size, scale_dtype=linear_scale_dtype
            )
            yield name, fp8_weight
            yield name[: -len(".weight")] + ".scale", scale
            continue
        yield name, weight
