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
"""Host flow of the Triton Gluon ``linear_cross_entropy`` implementation (AMD CDNA4 / gfx950), dispatched to by
``impl_backend="triton"`` on gfx950 for supported inputs (see ``use_rocm_gluon``).

Forward: fused MFMA GEMM + online-softmax partials per 256-wide vocab tile, with the target logits
captured from the same fp32 logits tile in the epilogue (any topk, any TP size; labels outside this
rank's vocab shard stay 0 and are combined by the TP all_reduce) -> split merge/finalize (TP: local
reduce -> all_reduce MAX -> rescale+pack -> all_reduce SUM -> finalize). The row statistics are kept
as separate (max, sum_exp, mean - max): logprobs = min(z_t - max, 0) - log(sum_exp) and
entropy = log(sum_exp) - (mean - max), never forming lse = max + log(sum_exp) (catastrophic fp32
cancellation under large logit offsets). Full [M, V] logits are never materialized.

Backward: per vocab chunk (7168 wide at large M, see ``_LARGE_M_VOCAB_CHUNK``), the Gluon kernel
recomputes the logits tile and writes bf16 dlogits into one reused [M, chunk] scratch; the one-hot
label columns are then overwritten with their complete fp32 dlogit (one-hot term + softmax/entropy
term from the forward target logit and the saved (max, sum_exp, mean - max)) by a per-row dedup +
scatter kernel pair, so ``1 - p_t`` survives the bf16 cast on confident tokens (``_FUSED_DENSE_LABELS``
folds the one-hot term into the fp32 epilogue instead for topk <= 8). dH accumulates in fp32 through
rocBLAS (row-major accumulator by default), dW = dlogits^T @ hidden through hipBLASLt. Any hidden_size:
the Gluon GEMMs consume K in 128-wide slices, so an unaligned H is zero-padded for them only (see ``_pad_k``).
"""

import contextlib
import functools
import importlib.util
import logging
import math
import os
import warnings

import torch
import triton
import triton.language as tl

from verl.utils.distributed.device import get_device_name


def _env_flag(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    return default if v is None else v not in ("0", "", "false", "False")


# Vocabulary chunk of the backward at large M (> 32768 tokens): 7168 = 28 x 256 dlogits tiles. The bf16
# dlogits scratch is M x chunk x 2 B. Default = the low-memory configuration (chunk 7168 together with
# _DW_HT_COPY off), measured on MI350X at M=65536, V=129280, H=5120, topk 1 / 129:
#   chunk 16384 + hidden^T copy (fastest):  7.32 / 7.54 GiB peak, 317.3 / 325.1 ms fwd+bwd
#   chunk  7168, no hidden^T copy (default): 5.49 / 5.71 GiB peak, 325.5 / 330.6 ms (+2.6% / +1.7%)
# i.e. -1.8 GiB at M=65536 (the saving scales with M). Set VERL_LCE_GLUON_BWD_CHUNK=16384 and
# VERL_LCE_GLUON_DW_HT_COPY=1 for the faster, higher-memory configuration (keep them together: chunk 7168
# with the hidden^T copy is ~9% slower).
_LARGE_M_VOCAB_CHUNK = int(os.environ.get("VERL_LCE_GLUON_BWD_CHUNK", "7168"))
# Accumulate dH in a transposed ([H, M]) fp32 buffer at large M: rocBLAS then runs
# C^T += W^T . dlogits^T, ~15-30% faster than the row-major [M, H] accumulate on these shapes.
_DH_TRANSPOSED_ACCUM = _env_flag("VERL_LCE_GLUON_DH_TRANSPOSED", False)
# Route the fp32-output dH GEMM through rocBLAS (hipBLASLt blocks the host on bf16 x bf16 -> fp32).
_FP32_OUT_ROCBLAS = _env_flag("VERL_LCE_GLUON_DH_ROCBLAS", True)

# Backward logits recompute at large M: "fused" = Gluon GEMM tile + softmax-grad epilogue
# (_bwd_dlogits_kernel), "vendor" = per-sub-chunk vendor fp32-out GEMM (torch.mm) into a reused fp32
# scratch + Gluon element-wise epilogue (_bwd_dlogits_epilogue_kernel).
_BWD_RECOMPUTE = os.environ.get("VERL_LCE_GLUON_BWD_RECOMPUTE", "fused")
# Vendor path: dH/dW vocab chunk and fp32 logits sub-chunk widths.
_BWD_VENDOR_SUB = int(os.environ.get("VERL_LCE_GLUON_BWD_SUB", "8192"))
# Vendor logits GEMM through rocBLAS (else torch default = hipBLASLt).
_LOGITS_ROCBLAS = _env_flag("VERL_LCE_GLUON_LOGITS_ROCBLAS", True)
# dH B operand from a contiguous [H, chunk] transposed copy of the weight chunk.
_DH_WT_COPY = _env_flag("VERL_LCE_GLUON_DH_WT_COPY", True)
# Vendor logits GEMM reads its B operand from that transposed weight copy too.
_LOGITS_FROM_WT = _env_flag("VERL_LCE_GLUON_LOGITS_FROM_WT", False)
# dW = dlogits^T @ (hidden^T contiguous)^T at large M: an extra [H, M] bf16 copy of hidden (M x H x 2 B,
# ~0.6 GiB at M=65536, H=5120). Off by default (see _LARGE_M_VOCAB_CHUNK for the measured trade-off).
_DW_HT_COPY = _env_flag("VERL_LCE_GLUON_DW_HT_COPY", False)
# dW GEMM through rocBLAS (else hipBLASLt).
_DW_ROCBLAS = _env_flag("VERL_LCE_GLUON_DW_ROCBLAS", False)
# dW of chunk i on a side stream (double-buffered dlogits) overlapping chunk i+1 recompute.
_BWD_SIDE_STREAM = _env_flag("VERL_LCE_GLUON_BWD_SIDE_STREAM", False)
# topk > 8 label term: per-row dedup entries filtered per chunk by the scatter kernel (no global sort /
# searchsorted / host sync) instead of chunk-sorted entries.
_SCATTER_ROWS = _env_flag("VERL_LCE_GLUON_SCATTER_ROWS", True)
# ... with the per-row dedup done by one Gluon kernel (O(topk^2) compares, no sort) instead of torch ops.
_DEDUP_KERNEL = _env_flag("VERL_LCE_GLUON_DEDUP_KERNEL", True)
# Multi-chunk dH at large M: each chunk's dH runs as a bf16-output vendor GEMM into a bf16 [M, H]
# partial; every second chunk one fused pass folds both partials into the fp32 accumulator (the last
# pass writes the bf16 dH directly). hipBLASLt's bf16->fp32-output kernel family on gfx950 has no tuned
# MT256x256 variants and runs ~12% slower than the bf16-output family on these shapes (exhaustive
# getAllAlgos sweep: the heuristic pick is already the fastest fp32-output solution), which outweighs
# the fold passes. The odd chunk's partial lives in the fp32 logits scratch (free between the chunk's
# epilogue and the next chunk's recompute), so only one extra [M, H] bf16 buffer is allocated.
# Off by default: the bf16 partials are ~2% faster end to end but raise d_hidden RelL2 from 2.34e-3 to
# 2.86e-3 vs the fp32 reference; the default keeps d_hidden bit-identical in accuracy to the TileLang backend.
_DH_BF16_PARTIAL = _env_flag("VERL_LCE_GLUON_DH_BF16_PARTIAL", False)
# Large-M vocab chunks: spread the 256-wide vocab tiles evenly over cdiv(V, chunk) chunks (e.g. V=129280:
# 7 x 16128 + 1 x 16384 instead of 7 x 16384 + a 14592 tail). The vendor dW GEMM runs the 14592-wide
# tail as slowly as a ~16k chunk (tile-count quantization).
_BWD_EVEN_CHUNKS = _env_flag("VERL_LCE_GLUON_BWD_EVEN_CHUNKS", False)
# Fused dlogits: fold the one-hot label term (topk <= 8) into the GEMM epilogue. Off: the label term
# goes through the per-row dedup + scatter kernels (~1 ms total) instead, because the in-epilogue
# compare costs the fused kernel ~2.4 ms per pass (register pressure next to the fp32 tile).
_FUSED_DENSE_LABELS = _env_flag("VERL_LCE_GLUON_FUSED_DENSE_LABELS", False)
# Number of bf16 dH partials folded per fp32 accumulator pass (2: the vendor-path layout above; up to 4
# with the fused recompute, whose freed fp32 logits scratch pays for the extra [M, H] bf16 partials).
_DH_FOLD_WAYS = int(os.environ.get("VERL_LCE_GLUON_DH_FOLD_WAYS", "4"))
# Diagnostics: set to a dict to accumulate per-stage backward ms (synchronizing CUDA events).
_STAGE_TIMES = None

_NULL_CTX = contextlib.nullcontext()
_SIDE_STREAMS: dict = {}


def _side_stream(device):
    key = torch.device(device).index
    if key not in _SIDE_STREAMS:
        _SIDE_STREAMS[key] = torch.cuda.Stream(device=device)
    return _SIDE_STREAMS[key]


class _StageTimer:
    """Records a CUDA event per ``mark`` and accumulates the ms between consecutive marks per stage."""

    __slots__ = ("store", "events")

    def __init__(self, store):
        self.store = store
        self.events = []
        if store is not None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self.events.append(("start", ev))

    def mark(self, name):
        if self.store is not None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self.events.append((name, ev))

    def finish(self):
        if self.store is None:
            return
        torch.cuda.synchronize()
        for (_, a), (name, b) in zip(self.events[:-1], self.events[1:], strict=False):
            self.store[name] = self.store.get(name, 0.0) + a.elapsed_time(b)
        self.store["_calls"] = self.store.get("_calls", 0) + 1


class _PreferRocblas:
    """Temporarily prefer rocBLAS (torch's ``Cublas`` backend enum on ROCm)."""

    __slots__ = ("enabled", "prev")

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.prev = None

    def __enter__(self):
        if self.enabled:
            self.prev = torch._C._get_blas_preferred_backend()
            if self.prev != torch._C._BlasBackend.Cublas:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    torch._C._set_blas_preferred_backend(torch._C._BlasBackend.Cublas)
            else:
                self.prev = None
        return self

    def __exit__(self, *exc):
        if self.prev is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                torch._C._set_blas_preferred_backend(self.prev)
            self.prev = None
        return False


@triton.jit
def _dh_fold_kernel(acc_ptr, a_ptr, b_ptr, out_ptr, n, HAS_ACC: tl.constexpr, HAS_B: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_B:
        x += tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_ACC:
        x += tl.load(acc_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _dh_foldn_kernel(acc_ptr, p0, p1, p2, p3, out_ptr, n, HAS_ACC: tl.constexpr, NP: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(p0 + offs, mask=mask, other=0.0).to(tl.float32)
    if NP > 1:
        x += tl.load(p1 + offs, mask=mask, other=0.0).to(tl.float32)
    if NP > 2:
        x += tl.load(p2 + offs, mask=mask, other=0.0).to(tl.float32)
    if NP > 3:
        x += tl.load(p3 + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_ACC:
        x += tl.load(acc_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x.to(out_ptr.dtype.element_ty), mask=mask)


def _dh_foldn(acc, parts, out):
    """``out = (acc or 0) + sum(parts)`` (1..4 same-shape contiguous partials, fp32 math)."""
    n = parts[0].numel()
    block = 4096
    ps = list(parts) + [parts[0]] * (4 - len(parts))
    _dh_foldn_kernel[(triton.cdiv(n, block),)](
        acc if acc is not None else parts[0],
        *ps,
        out,
        n,
        HAS_ACC=acc is not None,
        NP=len(parts),
        BLOCK=block,
        num_warps=8,
    )
    return out


def _dh_fold(acc, a, b, out):
    """``out = (acc or 0) + a + (b or 0)`` elementwise over contiguous same-shape tensors (fp32 math)."""
    n = a.numel()
    block = 4096
    _dh_fold_kernel[(triton.cdiv(n, block),)](
        acc if acc is not None else a,
        a,
        b if b is not None else a,
        out,
        n,
        HAS_ACC=acc is not None,
        HAS_B=b is not None,
        BLOCK=block,
        num_warps=8,
    )
    return out


# The NUM_BUFFERS=6 ping-pong main loop consumes K in 2 x BLOCK_K = 128 slices
# (gl.static_assert(K % (2 * BLOCK_K) == 0) in lce_rocm.py).
_K_ALIGN = 128


def _pad_k(t: torch.Tensor, k_pad: int) -> torch.Tensor:
    """Zero-pad the last (hidden) dim by ``k_pad`` columns for the Gluon GEMM kernels.

    Zero columns contribute exactly 0 to every dot product, so logits (and everything derived from
    them) are bit-identical to an unpadded K-loop. Only the Gluon kernels see the padded copies; the
    BLAS dH / dW GEMMs and the saved tensors use the original [.., H] tensors, so the padded copies are
    transient (forward: freed after the main loop; backward: freed when backward returns).
    """
    return torch.nn.functional.pad(t, (0, k_pad)) if k_pad else t


def _is_rocm_cuda(device: torch.device) -> bool:
    return device.type == "cuda" and getattr(torch.version, "hip", None) is not None


logger = logging.getLogger(__name__)

# Opt-out for the impl_backend="triton" dispatch to this implementation on gfx950 (``0`` -> Triton kernels).
GLUON_ENV = "VERL_LCE_TRITON_ROCM_GLUON"
_SUPPORTED_ARCH = "gfx950"
_LOGGED = set()


def _log_once(msg: str) -> None:
    if msg not in _LOGGED:
        _LOGGED.add(msg)
        logger.info(msg)


@functools.cache
def _device_arch(index: int) -> str:
    return getattr(torch.cuda.get_device_properties(index), "gcnArchName", "")


def _arch(device: torch.device) -> str:
    return _device_arch(device.index if device.index is not None else torch.cuda.current_device())


@functools.cache
def _gluon_available() -> bool:
    try:
        return importlib.util.find_spec("triton.experimental.gluon") is not None
    except ModuleNotFoundError:
        return False


def use_rocm_gluon(hidden: torch.Tensor, weight: torch.Tensor, reduction) -> bool:
    """Whether ``impl_backend="triton"`` should run this Gluon implementation for these inputs.

    True only on ROCm gfx950 (MI350X / MI355X) with Triton Gluon available, bfloat16 hidden / weight and
    ``reduction="none"``, unless ``VERL_LCE_TRITON_ROCM_GLUON=0``. Everything else (gfx942 / MI300, fp16 /
    fp32, ``"sum"`` / ``"mean"``, CUDA, NPU) keeps the Triton kernels in ``lce_cuda.py`` / ``lce_asc.py``.
    """
    if not _is_rocm_cuda(hidden.device):
        return False
    if not _env_flag(GLUON_ENV, True):
        _log_once(f"linear_cross_entropy: {GLUON_ENV}=0, using the Triton kernels on ROCm")
        return False
    arch = _arch(hidden.device)
    if not arch.startswith(_SUPPORTED_ARCH):
        _log_once(
            f"linear_cross_entropy: Gluon implementation targets {_SUPPORTED_ARCH}, using the Triton kernels on {arch}"
        )
        return False
    if not _gluon_available():
        _log_once("linear_cross_entropy: triton.experimental.gluon unavailable, using the Triton kernels")
        return False
    reasons = []
    if str(reduction or "none").lower() != "none":
        reasons.append(f"reduction={reduction!r}")
    if hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        reasons.append(f"dtype={hidden.dtype}/{weight.dtype}")
    if reasons:
        _log_once(
            "linear_cross_entropy: Gluon implementation supports bfloat16 with reduction='none' only "
            f"({', '.join(reasons)}), using the Triton kernels"
        )
        return False
    return True


def _get_backend_kernels(device_type: str):
    """Return the Gluon kernel module for an accelerator type (only ``"cuda"``, i.e. ROCm, is supported)."""
    if device_type == "cuda":
        # Gluon kernels (``lce_rocm.py``); imported only once this implementation is selected.
        from . import lce_rocm

        return lce_rocm
    raise ValueError(f"Unsupported device type: {device_type}")


def _bucket_target_entries(labels, vocab_size, block_m, block_n, num_splits):
    """Bucket the (row, k) target entries by forward (row tile, vocab tile) for the fused capture.

    One segmented sort per ``block_m``-row tile of the ``[M, topk]`` labels by vocab tile. Returns
    ``(tile_offsets int64 [num_row_tiles, num_splits + 1], perm int64 [num_row_tiles, block_m * topk])``:
    the entries of tile ``(t, j)`` are ``perm[t, tile_offsets[t, j]:tile_offsets[t, j + 1]]``, indices
    into the row tile's flattened ``[block_m, topk]`` label block. ``labels`` are LOCAL vocab ids (global
    id minus the shard's ``vocab_start``); labels outside ``[0, vocab_size)`` are dropped (target logit stays 0).
    """
    num_tokens, topk = labels.shape
    num_row_tiles = (num_tokens + block_m - 1) // block_m
    key = torch.where((labels >= 0) & (labels < vocab_size), labels // block_n, num_splits)
    key = key.to(torch.int16 if num_splits < 2**15 - 1 else torch.int32)
    pad = num_row_tiles * block_m - num_tokens
    if pad:
        key = torch.cat([key, key.new_full((pad, topk), num_splits)])
    sorted_key, perm = torch.sort(key.view(num_row_tiles, block_m * topk), dim=1)
    bounds = torch.arange(num_splits + 1, device=labels.device, dtype=key.dtype).expand(num_row_tiles, -1)
    tile_offsets = torch.searchsorted(sorted_key, bounds.contiguous())
    return tile_offsets, perm


def _complete_label_dlogits(g, z, row_stats, temperature, softcap):
    """Complete fp32 dlogits of label columns: ``(g + p_t * (-sum_q g_q + g_ent * (mean - z_t))) * dz/draw``.

    ``g`` [M, k] = summed grad_logprobs of each (deduplicated) label column, ``z`` [M, k] its forward
    target logit; ``row_stats = (max_logits, sum_exp, mean_shift, grad_logprobs_sum, grad_entropy or None)``.
    These values overwrite the bf16 dense dlogits of the label columns (adding ``+g`` to a bf16-rounded
    ``-p * g`` would lose ``1 - p_t`` on confident tokens).
    """
    max_logits, sum_exp, mean_shift, grad_logprobs_sum, grad_entropy = row_stats
    d = (z - max_logits[:, None]).clamp(max=0.0)
    e = torch.exp(d)
    inv_sum = 1.0 / sum_exp
    a = -grad_logprobs_sum
    if grad_entropy is not None:
        a = a + grad_entropy * mean_shift
        vals = g + e * ((a * inv_sum)[:, None] - (grad_entropy * inv_sum)[:, None] * d)
    else:
        vals = g + e * (a * inv_sum)[:, None]
    if softcap is not None:
        t = z * (temperature / softcap)
        return vals * ((1.0 - t * t) / temperature)
    return vals * (1.0 / temperature)


def _dedup_label_rows(labels, grad_logprobs, target_logits, vocab_start, vocab_size, temperature, softcap, row_stats):
    """Per-row sort-based dedup: (int64 local cols [M, topk] with ``vocab_size`` for unused / other-rank
    slots, fp32 complete label-column dlogits [M, topk])."""
    local = labels - vocab_start
    valid = (local >= 0) & (local < vocab_size)
    local = torch.where(valid, local, vocab_size)
    sorted_cols, order = torch.sort(local, dim=1)
    g = torch.gather(grad_logprobs, 1, order)
    z = torch.gather(target_logits, 1, order)
    head = torch.ones_like(sorted_cols, dtype=torch.bool)
    torch.ne(sorted_cols[:, 1:], sorted_cols[:, :-1], out=head[:, 1:])
    seg = torch.cumsum(head, dim=1) - 1
    dedup_g = torch.zeros_like(g).scatter_add_(1, seg, g)
    dedup_z = torch.zeros_like(z).scatter_(1, seg, z)
    dedup_cols = torch.full_like(sorted_cols, vocab_size).scatter_(1, seg, sorted_cols)
    return dedup_cols, _complete_label_dlogits(dedup_g, dedup_z, row_stats, temperature, softcap)


def _build_label_scatter_entries(
    labels,
    grad_logprobs,
    target_logits,
    vocab_start,
    vocab_size,
    vocab_chunk,
    num_chunks,
    temperature,
    softcap,
    row_stats,
):
    """Deduplicated (row, local col, value) label-column entries grouped by backward vocab chunk.

    ``value`` = complete fp32 dlogit of the column (see ``_complete_label_dlogits``). Returns int32
    rows, int32 cols, fp32 values sorted by chunk and the host list of per-chunk ``[start, end)`` offsets.
    """
    num_tokens, topk = labels.shape
    dedup_cols, dedup_vals = _dedup_label_rows(
        labels, grad_logprobs, target_logits, vocab_start, vocab_size, temperature, softcap, row_stats
    )
    keep = dedup_cols < vocab_size
    chunk_id = torch.where(keep, dedup_cols // vocab_chunk, num_chunks).reshape(-1)
    sorted_chunk, perm = torch.sort(chunk_id)
    rows = torch.arange(num_tokens, device=labels.device, dtype=torch.int32).unsqueeze(1).expand(-1, topk)
    rows = rows.reshape(-1)[perm].contiguous()
    cols = dedup_cols.reshape(-1)[perm].to(torch.int32).contiguous()
    vals = dedup_vals.reshape(-1)[perm].contiguous()
    bounds = torch.arange(num_chunks + 1, device=labels.device, dtype=sorted_chunk.dtype)
    offsets = torch.searchsorted(sorted_chunk, bounds).tolist()
    return rows, cols, vals, offsets


def _build_label_scatter_rows(
    labels, grad_logprobs, target_logits, vocab_start, vocab_size, temperature, softcap, row_stats
):
    """Per-row deduplicated label-column entries, kept in the [M, topk] row layout.

    Returns int32 local cols (``vocab_size`` marks unused / other-rank slots) and fp32 complete
    dlogits, both [M, topk] contiguous (same values as ``_build_label_scatter_entries`` without the chunk sort).
    """
    dedup_cols, dedup_vals = _dedup_label_rows(
        labels, grad_logprobs, target_logits, vocab_start, vocab_size, temperature, softcap, row_stats
    )
    return dedup_cols.to(torch.int32), dedup_vals


class LinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        temperature: float = 1.0,
        dist_process_group: torch.distributed.ProcessGroup = None,
        bias: torch.Tensor | None = None,
        softcap: float | None = None,
    ):
        """Forward pass.

        Args:
            hidden: hidden states of shape (..., h).
            weight: lm head weights of shape (vocab_size/tp_size, h).
            labels: target tokens of shape (...) or (..., topk).
            temperature: temperature for logits scaling.
            dist_process_group: ColumnParallelLinear process group, megatron only.
            bias: optional lm head bias of shape (vocab_size/tp_size,).
            softcap: optional positive finite logit softcapping value.

        Returns:
            logprobs: logprobs tensor matching labels.
            entropy: entropy tensor matching hidden.shape[:-1].
        """
        if isinstance(temperature, bool) or not isinstance(temperature, int | float) or temperature <= 0.0:
            raise ValueError(f"temperature must be a positive float, but got {temperature!r}")
        if softcap is not None:
            if (
                isinstance(softcap, bool)
                or not isinstance(softcap, int | float)
                or not math.isfinite(softcap)
                or softcap <= 0.0
            ):
                raise ValueError(f"softcap must be a positive finite float, but got {softcap!r}")
            softcap = float(softcap)
        if hidden.ndim < 2 or weight.ndim != 2 or hidden.shape[-1] != weight.shape[-1]:
            raise ValueError(
                "hidden and weight must have shapes [..., K] and [N, K], "
                f"got {tuple(hidden.shape)} and {tuple(weight.shape)}"
            )
        if hidden.dtype != weight.dtype:
            raise ValueError("hidden and weight must have the same dtype")
        if hidden.dtype != torch.bfloat16:
            # The Gluon kernels are tuned and verified for bf16 only: fp32 tiles would not fit the gfx950 LDS
            # (160 KiB) and fail to compile; casting here would silently change numerics.
            raise ValueError(
                f"The Gluon linear cross entropy backend requires bfloat16 hidden and weight, got {hidden.dtype} "
                "(e.g. use bf16 mixed precision / param_dtype=bf16, or another impl_backend)"
            )
        if hidden.device.type != get_device_name() or weight.device != hidden.device or labels.device != hidden.device:
            raise ValueError("hidden, weight, and labels must be on the same accelerator device")
        # Architecture guard: the tiles / LDS budget (160 KiB) and CDNA4 instructions are gfx950-only.
        if not _is_rocm_cuda(hidden.device) or not _arch(hidden.device).startswith(_SUPPORTED_ARCH):
            arch = _arch(hidden.device) if _is_rocm_cuda(hidden.device) else hidden.device.type
            raise RuntimeError(
                f"The Gluon linear cross entropy implementation requires an AMD {_SUPPORTED_ARCH} GPU "
                f"(MI350X / MI355X), got {arch!r}; use impl_backend='triton', which falls back to the Triton kernels"
            )
        if labels.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"labels must have dtype torch.int32 or torch.int64, got {labels.dtype}")
        if bias is not None:
            if not isinstance(bias, torch.Tensor):
                raise TypeError(f"bias must be a torch.Tensor or None, got {type(bias)}")
            if bias.ndim != 1 or bias.shape[0] != weight.shape[0]:
                raise ValueError(f"bias must have shape [{weight.shape[0]}], got {tuple(bias.shape)}")
            if bias.device != hidden.device:
                raise ValueError("hidden, weight, labels, and bias must be on the same accelerator device")
            if not bias.is_floating_point():
                raise ValueError(f"bias must have a floating-point dtype, got {bias.dtype}")

        temperature = float(temperature)
        has_bias = bias is not None
        has_softcap = softcap is not None
        softcap_val = softcap if has_softcap else 0.0
        inv_softcap_val = (1.0 / softcap) if has_softcap else 0.0
        bias_dtype = bias.dtype if has_bias else None
        original_hidden_shape = hidden.shape
        original_labels_shape = labels.shape
        num_tokens = hidden.numel() // hidden.shape[-1]
        valid_labels_shape = (
            original_labels_shape == original_hidden_shape[:-1]
            or (labels.ndim == hidden.ndim and original_labels_shape[:-1] == original_hidden_shape[:-1])
            or (labels.ndim == 1 and labels.numel() == num_tokens)
        )
        if not valid_labels_shape:
            raise ValueError(
                f"labels shape {tuple(original_labels_shape)} is incompatible with "
                f"hidden shape {tuple(original_hidden_shape)}"
            )

        hidden = hidden.reshape(num_tokens, hidden.shape[-1]).contiguous()
        weight = weight.contiguous()
        labels = labels.reshape(num_tokens, -1).to(torch.int64).contiguous()
        if num_tokens == 0 or weight.shape[0] == 0 or labels.shape[1] == 0:
            raise ValueError("M, N, and topk must be positive")
        bias_fp32 = (
            bias.to(torch.float32).contiguous()
            if has_bias
            else torch.empty((1,), dtype=torch.float32, device=hidden.device)
        )
        kernels = _get_backend_kernels(hidden.device.type)

        tp_rank = 0 if dist_process_group is None else torch.distributed.get_rank(dist_process_group)
        tp_world_size = 1 if dist_process_group is None else torch.distributed.get_world_size(dist_process_group)
        num_tokens, hidden_size = hidden.shape
        local_vocab_size = weight.shape[0]
        vocab_start = tp_rank * local_vocab_size
        topk = labels.shape[1]
        k_pad = -hidden_size % _K_ALIGN
        inv_temperature = 1.0 / temperature

        # 1) Fused GEMM + per-(row, vocab tile) online-softmax partials. The target logits z(label) of
        # every (row, k) are captured in the same epilogue from the same fp32 tile as the row max/sum
        # (entries bucketed by (row tile, local vocab tile) on the host), so z_t <= max exactly; labels
        # outside this rank's vocab shard keep 0 (the TP all_reduce SUM combines the shards).
        num_splits = (local_vocab_size + kernels.fwd_vocab_tile() - 1) // kernels.fwd_vocab_tile()
        target_logits = torch.zeros((num_tokens, topk), dtype=torch.float32, device=hidden.device)
        capture = _bucket_target_entries(
            labels - vocab_start if vocab_start else labels,
            local_vocab_size,
            kernels.fwd_capture_row_tile(topk),
            kernels.fwd_vocab_tile(),
            num_splits,
        ) + (labels, target_logits, vocab_start)
        partial_max = torch.empty((num_tokens, num_splits), dtype=torch.float32, device=hidden.device)
        partial_sum = torch.empty_like(partial_max)
        partial_weighted_sum = torch.empty_like(partial_max)
        kernels.linear_cross_entropy_fwd_mainloop(
            local_vocab_size, hidden_size + k_pad, HAS_BIAS=has_bias, HAS_SOFTCAP=has_softcap
        )(
            _pad_k(hidden, k_pad),
            _pad_k(weight, k_pad),
            bias_fp32,
            inv_temperature,
            inv_softcap_val,
            softcap_val,
            partial_max,
            partial_sum,
            partial_weighted_sum,
            capture=capture,
        )
        del capture

        # 2) Merge the splits (and the TP ranks) into (max, sum_exp, mean - max).
        logprobs = torch.empty_like(target_logits)
        entropy = torch.empty((num_tokens,), dtype=torch.float32, device=hidden.device)
        sum_exp = torch.empty_like(entropy)
        mean_shift = torch.empty_like(entropy)
        if tp_world_size == 1:
            max_logits = torch.empty_like(entropy)
            kernels.linear_cross_entropy_fwd_finalize_local(num_splits, topk)(
                partial_max,
                partial_sum,
                partial_weighted_sum,
                target_logits,
                logprobs,
                entropy,
                max_logits,
                sum_exp,
                mean_shift,
            )
        else:
            local_max = torch.empty((num_tokens,), dtype=torch.float32, device=hidden.device)
            local_sum = torch.empty_like(local_max)
            local_weighted_sum = torch.empty_like(local_max)
            kernels.linear_cross_entropy_fwd_local_reduce(num_splits)(
                partial_max, partial_sum, partial_weighted_sum, local_max, local_sum, local_weighted_sum
            )
            global_max = local_max.clone()
            torch.distributed.all_reduce(global_max, op=torch.distributed.ReduceOp.MAX, group=dist_process_group)
            reduced = torch.empty((num_tokens, topk + 2), dtype=torch.float32, device=hidden.device)
            kernels.linear_cross_entropy_fwd_prepare_reduce(topk)(
                local_max, global_max, local_sum, local_weighted_sum, target_logits, reduced
            )
            torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.SUM, group=dist_process_group)
            kernels.linear_cross_entropy_fwd_finalize(topk)(global_max, reduced, logprobs, entropy, sum_exp, mean_shift)
            max_logits = global_max
        del partial_max, partial_sum, partial_weighted_sum

        ctx.set_materialize_grads(False)
        ctx.save_for_backward(hidden, weight, labels, max_logits, sum_exp, mean_shift, bias_fp32, target_logits)
        ctx.temperature = temperature
        ctx.dist_process_group = dist_process_group
        ctx.has_bias = has_bias
        ctx.bias_dtype = bias_dtype
        ctx.softcap = softcap
        ctx.original_hidden_shape = original_hidden_shape
        ctx.original_labels_shape = original_labels_shape
        return logprobs.reshape(original_labels_shape), entropy.reshape(original_hidden_shape[:-1])

    @staticmethod
    def backward(ctx, grad_logprobs: torch.Tensor, grad_entropy: torch.Tensor):
        """Backward pass.

        Args:
            grad_logprobs: gradient matching the forward logprobs, or None.
            grad_entropy: gradient matching hidden.shape[:-1], or None if entropy loss is not used.

        Returns:
            grad_hidden: gradient matching the forward hidden shape.
            grad_weight: gradient of the lm head weights tensor of shape (vocab_size/tp_size, h).
            grad_bias: gradient of the optional lm head bias tensor of shape (vocab_size/tp_size,), or None.
        """
        if grad_logprobs is None and grad_entropy is None:
            return None, None, None, None, None, None, None

        hidden, weight, labels, max_logits, sum_exp, mean_shift, bias_fp32, target_logits = ctx.saved_tensors
        temperature = ctx.temperature
        dist_process_group = ctx.dist_process_group
        has_bias = ctx.has_bias
        softcap = ctx.softcap
        has_softcap = softcap is not None
        softcap_val = softcap if has_softcap else 0.0
        inv_softcap_val = (1.0 / softcap) if has_softcap else 0.0
        compute_bias_grad = has_bias and ctx.needs_input_grad[5]
        kernels = _get_backend_kernels(hidden.device.type)

        num_tokens, hidden_size = hidden.shape
        local_vocab_size = weight.shape[0]
        topk = labels.shape[1]
        tp_rank = 0 if dist_process_group is None else torch.distributed.get_rank(dist_process_group)
        vocab_start = tp_rank * local_vocab_size

        has_logprobs_grad = grad_logprobs is not None
        has_entropy_grad = grad_entropy is not None
        if has_logprobs_grad:
            if grad_logprobs.shape != ctx.original_labels_shape:
                raise ValueError(
                    f"grad_logprobs must have shape {tuple(ctx.original_labels_shape)}, "
                    f"got {tuple(grad_logprobs.shape)}"
                )
            grad_logprobs = grad_logprobs.reshape(num_tokens, topk).float().contiguous()
            grad_logprobs_sum = grad_logprobs[:, 0].contiguous() if topk == 1 else grad_logprobs.sum(dim=-1)
        else:
            grad_logprobs = max_logits  # not read
            grad_logprobs_sum = max_logits  # not read
        if has_entropy_grad:
            if grad_entropy.shape != ctx.original_hidden_shape[:-1]:
                raise ValueError(
                    f"grad_entropy must have shape {tuple(ctx.original_hidden_shape[:-1])}, "
                    f"got {tuple(grad_entropy.shape)}"
                )
            grad_entropy = grad_entropy.reshape(num_tokens).float().contiguous()
        else:
            grad_entropy = max_logits  # not read

        block_n = kernels.bwd_vocab_tile()
        aligned_local_vocab_size = (local_vocab_size + block_n - 1) // block_n * block_n
        large_m = num_tokens > 32768
        vendor = (
            large_m
            and _BWD_RECOMPUTE == "vendor"
            and _is_rocm_cuda(hidden.device)
            and hidden.dtype in (torch.bfloat16, torch.float16)
        )
        if aligned_local_vocab_size <= 32768 and num_tokens <= 8192:
            max_vocab_chunk = 32768
        elif large_m:
            # The scratch is allocated vocab_chunk wide while kernel chunks are rounded up to block_n, so the
            # user-configurable width must itself be a positive multiple of block_n (default 7168 = 28 * 256).
            if _LARGE_M_VOCAB_CHUNK <= 0 or _LARGE_M_VOCAB_CHUNK % block_n:
                raise ValueError(
                    f"VERL_LCE_GLUON_BWD_CHUNK must be a positive multiple of {block_n}, got {_LARGE_M_VOCAB_CHUNK}"
                )
            max_vocab_chunk = _LARGE_M_VOCAB_CHUNK
        else:
            max_vocab_chunk = 16384
        vocab_chunk = min(max_vocab_chunk, aligned_local_vocab_size)
        num_chunks = (local_vocab_size + vocab_chunk - 1) // vocab_chunk
        chunk_bounds = [min(i * vocab_chunk, local_vocab_size) for i in range(num_chunks + 1)]
        if (
            _BWD_EVEN_CHUNKS
            and large_m
            and num_chunks > 1
            and not (has_logprobs_grad and topk > kernels.BWD_DENSE_LABEL_MAX_TOPK and not _SCATTER_ROWS)
        ):
            n_tiles = aligned_local_vocab_size // block_n
            base, extra = divmod(n_tiles, num_chunks)
            # Wider chunks last (the final chunk also absorbs the partial vocab tile).
            widths = [(base + (1 if i >= num_chunks - extra else 0)) * block_n for i in range(num_chunks)]
            chunk_bounds = [0]
            for wdt in widths:
                chunk_bounds.append(min(chunk_bounds[-1] + wdt, local_vocab_size))
            assert chunk_bounds[-1] == local_vocab_size and max(widths) <= vocab_chunk
        sub_width = min(_BWD_VENDOR_SUB or vocab_chunk, vocab_chunk) if vendor else vocab_chunk

        dense_labels = has_logprobs_grad and topk <= kernels.BWD_DENSE_LABEL_MAX_TOPK
        if not vendor and not _FUSED_DENSE_LABELS:
            dense_labels = False
        sparse_labels = has_logprobs_grad and not dense_labels
        st = _StageTimer(_STAGE_TIMES)
        if vendor:
            epilogue_kernel = kernels.linear_cross_entropy_bwd_dlogits_epilogue(
                topk,
                has_logprobs_grad,
                has_entropy_grad,
                HAS_BIAS=has_bias,
                HAS_SOFTCAP=has_softcap,
                DENSE_LABELS=dense_labels,
            )
        else:
            k_pad = -hidden_size % _K_ALIGN
            hidden_k, weight_k = _pad_k(hidden, k_pad), _pad_k(weight, k_pad)
            dlogits_kernel = kernels.linear_cross_entropy_bwd_dlogits(
                local_vocab_size,
                hidden_size + k_pad,
                topk,
                has_logprobs_grad,
                has_entropy_grad,
                HAS_BIAS=has_bias,
                HAS_SOFTCAP=has_softcap,
                DENSE_LABELS=dense_labels,
            )
        # Label columns: complete fp32 dlogits stored over the dense bf16 values (see _complete_label_dlogits).
        row_stats = (max_logits, sum_exp, mean_shift, grad_logprobs_sum, grad_entropy if has_entropy_grad else None)
        if sparse_labels and _SCATTER_ROWS:
            build = kernels.label_dedup_rows if _DEDUP_KERNEL else _build_label_scatter_rows
            scatter_cols, scatter_vals = build(
                labels, grad_logprobs, target_logits, vocab_start, local_vocab_size, temperature, softcap, row_stats
            )
            scatter_rows_kernel = kernels.linear_cross_entropy_bwd_label_scatter_rows(topk)
        elif sparse_labels:
            scatter_rows, scatter_cols, scatter_vals, scatter_offsets = _build_label_scatter_entries(
                labels,
                grad_logprobs,
                target_logits,
                vocab_start,
                local_vocab_size,
                vocab_chunk,
                num_chunks,
                temperature,
                softcap,
                row_stats,
            )
            scatter_kernel = kernels.linear_cross_entropy_bwd_label_scatter()
        st.mark("prep")

        single_chunk = num_chunks == 1
        overlap = _BWD_SIDE_STREAM and not single_chunk and large_m
        dlogits_bufs = [
            torch.empty((num_tokens, vocab_chunk), dtype=hidden.dtype, device=hidden.device)
            for _ in range(2 if overlap else 1)
        ]
        logits_buf = (
            torch.empty((num_tokens * sub_width,), dtype=torch.float32, device=hidden.device) if vendor else None
        )
        dh_transposed = not single_chunk and large_m and _DH_TRANSPOSED_ACCUM
        dh_partial = dh_partial_odd = None
        fold_ways = 2 if (vendor or _DH_FOLD_WAYS < 2) else min(_DH_FOLD_WAYS, 4)
        dh_parts = None
        if _DH_BF16_PARTIAL and large_m and not single_chunk and not dh_transposed and fold_ways > 2:
            dh_parts = [torch.empty_like(hidden, memory_format=torch.contiguous_format) for _ in range(fold_ways)]
        elif _DH_BF16_PARTIAL and large_m and not single_chunk and not dh_transposed:
            dh_partial = torch.empty_like(hidden, memory_format=torch.contiguous_format)
            if logits_buf is not None and logits_buf.numel() * 4 >= hidden.numel() * hidden.element_size():
                dh_partial_odd = logits_buf.view(torch.uint8)[: hidden.numel() * hidden.element_size()]
                dh_partial_odd = dh_partial_odd.view(hidden.dtype).view(num_tokens, hidden_size)
            else:
                dh_partial_odd = torch.empty_like(dh_partial)
        grad_hidden = None
        if single_chunk:
            grad_hidden_2d = torch.empty_like(hidden)
        elif dh_transposed:
            grad_hidden_accum = torch.empty((hidden_size, num_tokens), dtype=torch.float32, device=hidden.device).T
        else:
            grad_hidden_accum = torch.empty_like(hidden, dtype=torch.float32)
        weight_t_buf = (
            torch.empty((hidden_size * vocab_chunk,), dtype=weight.dtype, device=hidden.device)
            if (_DH_WT_COPY and large_m and not single_chunk)
            else None
        )
        hidden_t = (
            kernels.transpose_into(
                hidden, torch.empty((hidden_size, num_tokens), dtype=hidden.dtype, device=hidden.device)
            )
            if (_DW_HT_COPY and large_m)
            else None
        )
        grad_weight = torch.empty_like(weight)
        grad_bias = (
            torch.empty((local_vocab_size,), dtype=ctx.bias_dtype, device=hidden.device) if compute_bias_grad else None
        )
        on_rocm = _is_rocm_cuda(hidden.device)
        fp32_out_rocblas = not single_chunk and _FP32_OUT_ROCBLAS and on_rocm
        logits_rocblas = _LOGITS_ROCBLAS and on_rocm
        inv_temperature = 1.0 / temperature
        main_stream = torch.cuda.current_stream(hidden.device) if overlap else None
        side_stream = _side_stream(hidden.device) if overlap else None
        buf_free = [None, None]
        if overlap:
            side_stream.wait_stream(main_stream)

        for chunk_idx in range(num_chunks):
            vocab_offset = chunk_bounds[chunk_idx]
            valid_vocab = chunk_bounds[chunk_idx + 1] - vocab_offset
            num_cols = valid_vocab if vendor else (valid_vocab + block_n - 1) // block_n * block_n
            slot = chunk_idx % len(dlogits_bufs)
            dlogits = dlogits_bufs[slot]
            if buf_free[slot] is not None:
                main_stream.wait_event(buf_free[slot])
            # A narrower last chunk writes a compact [M, num_cols] view of the scratch.
            chunk_dlogits = (
                dlogits
                if num_cols == vocab_chunk
                else dlogits.view(-1)[: num_tokens * num_cols].view(num_tokens, num_cols)
            )
            wt_view = None
            if weight_t_buf is not None and vendor and _LOGITS_FROM_WT:
                wt_view = weight_t_buf[: hidden_size * valid_vocab].view(hidden_size, valid_vocab)
                kernels.transpose_into(weight[vocab_offset : vocab_offset + valid_vocab], wt_view)
                st.mark("w_transpose")
            if vendor:
                for sub_off in range(0, valid_vocab, sub_width):
                    w = min(sub_width, valid_vocab - sub_off)
                    logits_view = logits_buf[: num_tokens * w].view(num_tokens, w)
                    with _PreferRocblas(logits_rocblas):
                        torch.mm(
                            hidden,
                            weight[vocab_offset + sub_off : vocab_offset + sub_off + w].T
                            if wt_view is None
                            else wt_view[:, sub_off : sub_off + w],
                            out_dtype=torch.float32,
                            out=logits_view,
                        )
                    st.mark("logits_gemm")
                    epilogue_kernel(
                        logits_view,
                        labels,
                        bias_fp32,
                        max_logits,
                        sum_exp,
                        mean_shift,
                        grad_logprobs,
                        grad_logprobs_sum,
                        grad_entropy,
                        inv_temperature,
                        inv_softcap_val,
                        softcap_val,
                        vocab_start,
                        vocab_offset + sub_off,
                        chunk_dlogits[:, sub_off : sub_off + w],
                    )
                    st.mark("epilogue")
            else:
                dlogits_kernel(
                    hidden_k,
                    weight_k,
                    labels,
                    bias_fp32,
                    max_logits,
                    sum_exp,
                    mean_shift,
                    grad_logprobs,
                    grad_logprobs_sum,
                    grad_entropy,
                    inv_temperature,
                    inv_softcap_val,
                    softcap_val,
                    vocab_start,
                    vocab_offset,
                    num_cols,
                    chunk_dlogits,
                )
                st.mark("dlogits_fused")
            if sparse_labels and _SCATTER_ROWS:
                scatter_rows_kernel(scatter_cols, scatter_vals, vocab_offset, vocab_offset + valid_vocab, chunk_dlogits)
                st.mark("scatter")
            elif sparse_labels:
                scatter_kernel(
                    scatter_rows,
                    scatter_cols,
                    scatter_vals,
                    scatter_offsets[chunk_idx],
                    scatter_offsets[chunk_idx + 1],
                    vocab_offset,
                    chunk_dlogits,
                )
                st.mark("scatter")
            dlogits_valid = chunk_dlogits if valid_vocab == num_cols else chunk_dlogits[:, :valid_vocab]
            weight_chunk = weight[vocab_offset : vocab_offset + valid_vocab]

            if single_chunk:
                torch.mm(dlogits_valid, weight_chunk, out=grad_hidden_2d)
            else:
                if wt_view is not None:
                    weight_chunk = wt_view.T
                elif weight_t_buf is not None:
                    wt_view = weight_t_buf[: hidden_size * valid_vocab].view(hidden_size, valid_vocab)
                    kernels.transpose_into(weight_chunk, wt_view)
                    weight_chunk = wt_view.T
                    st.mark("w_transpose")
                if dh_parts is not None:
                    slot_p = chunk_idx % fold_ways
                    last = chunk_idx == num_chunks - 1
                    with _PreferRocblas(fp32_out_rocblas):
                        torch.mm(dlogits_valid, weight_chunk, out=dh_parts[slot_p])
                    if slot_p == fold_ways - 1 or last:
                        first = chunk_idx < fold_ways
                        _dh_foldn(
                            None if first else grad_hidden_accum,
                            dh_parts[: slot_p + 1],
                            # The last fold writes the bf16 dH in place over partial 0.
                            dh_parts[0] if last else grad_hidden_accum,
                        )
                        if last:
                            grad_hidden = dh_parts[0]
                elif dh_partial is not None:
                    odd = chunk_idx % 2 == 1
                    last = chunk_idx == num_chunks - 1
                    with _PreferRocblas(fp32_out_rocblas):
                        torch.mm(dlogits_valid, weight_chunk, out=dh_partial_odd if odd else dh_partial)
                    if odd or last:
                        _dh_fold(
                            grad_hidden_accum if chunk_idx > 1 else None,
                            dh_partial,
                            dh_partial_odd if odd else None,
                            # The last fold writes the bf16 dH in place over the even partial.
                            dh_partial if last else grad_hidden_accum,
                        )
                        if last:
                            grad_hidden = dh_partial
                else:
                    with _PreferRocblas(fp32_out_rocblas):
                        torch.addmm(
                            grad_hidden_accum,
                            dlogits_valid,
                            weight_chunk,
                            beta=int(vocab_offset != 0),
                            out_dtype=torch.float32,
                            out=grad_hidden_accum,
                        )
            st.mark("dH")
            if overlap:
                side_stream.wait_stream(main_stream)
                ctx_stream = torch.cuda.stream(side_stream)
            else:
                ctx_stream = _NULL_CTX
            with ctx_stream, _PreferRocblas(_DW_ROCBLAS and on_rocm):
                torch.mm(
                    dlogits_valid.T,
                    hidden if hidden_t is None else hidden_t.T,
                    out=grad_weight[vocab_offset : vocab_offset + valid_vocab],
                )
                if grad_bias is not None:
                    grad_bias[vocab_offset : vocab_offset + valid_vocab] = dlogits_valid.sum(
                        dim=0, dtype=torch.float32
                    ).to(ctx.bias_dtype)
                if overlap:
                    ev = torch.cuda.Event()
                    ev.record(side_stream)
                    buf_free[slot] = ev
            st.mark("dW")

        if overlap:
            main_stream.wait_stream(side_stream)
        # Drop every view of the dlogits scratch so it is freed before the final dH cast.
        del (
            dlogits,
            dlogits_valid,
            chunk_dlogits,
            dlogits_bufs,
            logits_buf,
            weight_t_buf,
            hidden_t,
            dh_partial,
            dh_partial_odd,
            dh_parts,
        )
        if grad_hidden is not None:
            del grad_hidden_accum
        elif single_chunk:
            grad_hidden = grad_hidden_2d
        elif dh_transposed:
            grad_hidden = torch.empty((num_tokens, hidden_size), dtype=hidden.dtype, device=hidden.device)
            kernels.transpose_cast(grad_hidden_accum.T, grad_hidden)
        else:
            grad_hidden = grad_hidden_accum.to(hidden.dtype)
        st.mark("dH_cast")
        st.finish()
        return grad_hidden.reshape(ctx.original_hidden_shape), grad_weight, None, None, None, grad_bias, None


linear_cross_entropy = LinearCrossEntropy.apply
