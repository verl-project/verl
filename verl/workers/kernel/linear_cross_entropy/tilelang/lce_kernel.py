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
import math
from functools import lru_cache

import torch

from verl.utils.distributed.device import get_device_name


@lru_cache(maxsize=16)
def _get_cuda_sm_major(device_index: int) -> int:
    major, _ = torch.cuda.get_device_capability(device_index)
    return major


def _cuda_arch_tier(device: torch.device, hidden_size: int, dtype: torch.dtype) -> str:
    if device.type != "cuda" or hidden_size % 8 != 0 or dtype not in (torch.float16, torch.bfloat16):
        return "generic"
    device_index = torch.cuda.current_device() if device.index is None else device.index
    major = _get_cuda_sm_major(device_index)
    if major == 10:
        return "sm100"
    if major == 9:
        return "sm90"
    return "generic"


def _get_backend_kernels(device_type: str):
    """Return the TileLang kernel module for an accelerator type.

    Args:
        device_type: Accelerator type, either ``"cuda"`` or ``"npu"``.

    Returns:
        The device-specific TileLang kernel module.

    Raises:
        ValueError: If the device type is unsupported.
    """
    if device_type == "cuda":
        from . import lce_cuda

        return lce_cuda
    if device_type == "npu":
        from . import lce_asc

        return lce_asc
    raise ValueError(f"Unsupported device type: {device_type}")


_GENERIC_ROWS = 64
_GENERIC_COLS = 128
_SM90_ROWS = 64
_SM90_COLS = 128
_SM100_ROWS = 128
_SM100_COLS = 256


def _use_int32_query_index(vocab_size: int, topk: int, block_m: int, block_n: int) -> bool:
    num_edges = (vocab_size + block_n - 1) // block_n + 1
    return (
        vocab_size < (1 << 31) and (num_edges + block_m * topk) < (1 << 31) and (block_m * topk * block_n) < (1 << 31)
    )


def _index_queries_by_tile(
    labels: torch.Tensor,
    vocab_start: int,
    vocab_size: int,
    block_m: int = _GENERIC_ROWS,
    block_n: int = _GENERIC_COLS,
) -> torch.Tensor:
    """Index local queries once per row block for both CUDA passes.

    Each block starts with offsets for its vocabulary tiles. The remaining entries
    encode (original query position, column in tile). Searching shard boundaries
    excludes other ranks and padding without dropping duplicate queries.
    """
    rows, topk = labels.shape
    use_int32 = _use_int32_query_index(vocab_size, topk, block_m, block_n)
    index_dtype = torch.int32 if use_int32 else torch.int64
    local_ids = labels.sub(vocab_start)
    local_ids = torch.where((local_ids >= 0) & (local_ids < vocab_size), local_ids, vocab_size).to(index_dtype)
    padding = -rows % block_m
    if padding:
        local_ids = torch.nn.functional.pad(local_ids, (0, 0, 0, padding), value=vocab_size)
    ids, positions = local_ids.view(-1, block_m * topk).sort(dim=1)
    edges = torch.arange(0, vocab_size + block_n, block_n, device=labels.device, dtype=index_dtype)
    edges.clamp_max_(vocab_size)
    offsets = torch.searchsorted(ids, edges.expand(ids.size(0), -1).contiguous(), out_int32=use_int32)
    columns = ids.remainder_(block_n)
    entries = positions.to(index_dtype).mul_(block_n).add_(columns)
    return torch.cat((offsets.add_(edges.numel()), entries), dim=1)


def _sort_local_labels_npu(labels: torch.Tensor, vocab_start: int, vocab_size: int) -> torch.Tensor:
    """Sort shard-local labels per row once for both NPU TileLang passes.

    Returns a ``(2, M, topk)`` ``int32`` tensor holding sorted shard-local label IDs
    (with out-of-shard entries mapped to ``vocab_size``) and their original query
    indices. Duplicate labels are preserved in order and storage matches ``int64`` labels.
    """
    if vocab_size >= (1 << 31):
        raise ValueError(f"local vocab_size={vocab_size} exceeds int32 range")
    local = labels - vocab_start
    in_shard = (local >= 0) & (local < vocab_size)
    local_i32 = torch.where(in_shard, local, vocab_size).to(torch.int32)
    sorted_ids, sorted_pos = local_i32.sort(dim=1)
    return torch.stack((sorted_ids, sorted_pos.to(torch.int32)), dim=0).contiguous()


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
        ignore_index: int = -100,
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
            ignore_index: target index skipped from projection, softmax, and backward gradients.

        Returns:
            logprobs: logprobs tensor matching labels.
            entropy: entropy tensor matching hidden.shape[:-1].
        """
        if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
            raise TypeError(f"ignore_index must be an int, but got {type(ignore_index)}")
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
        if hidden.device.type != get_device_name() or weight.device != hidden.device or labels.device != hidden.device:
            raise ValueError("hidden, weight, and labels must be on the same accelerator device")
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

        total_num_tokens = num_tokens
        hidden = hidden.reshape(total_num_tokens, hidden.shape[-1]).contiguous()
        weight = weight.contiguous()
        labels = labels.reshape(total_num_tokens, -1).to(torch.int64).contiguous()
        topk = labels.shape[1]
        if total_num_tokens == 0 or weight.shape[0] == 0 or topk == 0:
            raise ValueError("M, N, and topk must be positive")

        active_idx = torch.nonzero(labels[:, 0] != ignore_index, as_tuple=False).squeeze(-1)
        num_active = active_idx.numel()
        is_compacted = 0 < num_active < total_num_tokens

        ctx.set_materialize_grads(False)
        ctx.temperature = temperature
        ctx.dist_process_group = dist_process_group
        ctx.has_bias = has_bias
        ctx.bias_dtype = bias_dtype
        ctx.softcap = softcap
        ctx.original_hidden_shape = original_hidden_shape
        ctx.original_labels_shape = original_labels_shape
        ctx.total_num_tokens = total_num_tokens
        ctx.topk = topk
        ctx.all_ignored = num_active == 0
        ctx.is_compacted = is_compacted

        if num_active == 0:
            ctx.hidden_dtype = hidden.dtype
            ctx.weight_shape = weight.shape
            ctx.weight_dtype = weight.dtype
            ctx.device = hidden.device
            ctx.save_for_backward()
            return (
                torch.zeros(original_labels_shape, dtype=torch.float32, device=hidden.device),
                torch.zeros(original_hidden_shape[:-1], dtype=torch.float32, device=hidden.device),
            )

        if is_compacted:
            hidden = hidden.index_select(0, active_idx)
            labels = labels.index_select(0, active_idx)

        bias_fp32 = (
            bias.to(torch.float32).contiguous()
            if has_bias
            else torch.empty((1,), dtype=torch.float32, device=hidden.device)
        )
        backend_kernels = _get_backend_kernels(hidden.device.type)

        tp_rank = 0 if dist_process_group is None else torch.distributed.get_rank(dist_process_group)
        tp_world_size = 1 if dist_process_group is None else torch.distributed.get_world_size(dist_process_group)
        num_tokens, hidden_size = hidden.shape
        local_vocab_size = weight.shape[0]
        vocab_start = tp_rank * local_vocab_size

        arch_tier = _cuda_arch_tier(hidden.device, hidden_size, hidden.dtype)
        if arch_tier == "sm90":
            # Keep 4 vocab tiles per CTA (512 cols) across 2 consumer warpgroups so
            # ping-pong epilogue work overlaps with WGMMA and partial_* shrinks 4x.
            vocab_per_cta = 512
        elif arch_tier == "sm100":
            # Keep 4 vocab tiles per CTA (1024 cols) so warp-specialized 2-stage TMEM
            # overlaps epilogue work with the next tile's tcgen05 GEMM.
            vocab_per_cta = 1024
        elif arch_tier == "generic" and hidden.device.type == "cuda" and topk > 8:
            # Keep a single vocab tile per CTA so logits_s aliases the GEMM shared-memory
            # buffers instead of adding 32 KB per CTA and lowering occupancy.
            vocab_per_cta = _GENERIC_COLS
        elif hidden.device.type == "cuda":
            vocab_per_cta = 1024 if local_vocab_size > 262144 else 512
        else:
            vocab_per_cta = 1024 if num_tokens >= 8192 else 512
        num_splits = (local_vocab_size + vocab_per_cta - 1) // vocab_per_cta

        partial_shape = (num_tokens, num_splits)
        partial_max = torch.empty(partial_shape, dtype=torch.float32, device=hidden.device)
        partial_sum = torch.empty_like(partial_max)
        partial_weighted_sum = torch.empty_like(partial_max)
        target_logits = torch.zeros((num_tokens, topk), dtype=torch.float32, device=hidden.device)

        if arch_tier == "sm100":
            if topk > 8:
                labels = _index_queries_by_tile(labels, vocab_start, local_vocab_size, _SM100_ROWS, _SM100_COLS)
            mainloop = backend_kernels.linear_cross_entropy_fwd_mainloop_sm100(
                local_vocab_size,
                hidden_size,
                topk,
                dtype=hidden.dtype,
                VOCAB_PER_CTA=vocab_per_cta,
                HAS_BIAS=has_bias,
                HAS_SOFTCAP=has_softcap,
            )
        elif arch_tier == "sm90":
            if topk > 8:
                labels = _index_queries_by_tile(labels, vocab_start, local_vocab_size, _SM90_ROWS, _SM90_COLS)
            mainloop = backend_kernels.linear_cross_entropy_fwd_mainloop_sm90(
                local_vocab_size,
                hidden_size,
                topk,
                dtype=hidden.dtype,
                VOCAB_PER_CTA=vocab_per_cta,
                HAS_BIAS=has_bias,
                HAS_SOFTCAP=has_softcap,
            )
        else:
            if hidden.device.type == "cuda" and topk > 8:
                labels = _index_queries_by_tile(labels, vocab_start, local_vocab_size)
            elif hidden.device.type == "npu" and topk > 1:
                labels = _sort_local_labels_npu(labels, vocab_start, local_vocab_size)
            mainloop = backend_kernels.linear_cross_entropy_fwd_mainloop(
                local_vocab_size,
                hidden_size,
                topk,
                dtype=hidden.dtype,
                BLOCK_M=_GENERIC_ROWS,
                BLOCK_N=_GENERIC_COLS if hidden.device.type == "cuda" else 256,
                BLOCK_K=64,
                VOCAB_PER_CTA=vocab_per_cta,
                num_threads=128,
                num_stages=2,
                min_blocks_per_sm=1,
                HAS_BIAS=has_bias,
                HAS_SOFTCAP=has_softcap,
            )
        mainloop(
            hidden,
            weight,
            labels,
            bias_fp32,
            1.0 / temperature,
            inv_softcap_val,
            softcap_val,
            vocab_start,
            partial_max,
            partial_sum,
            partial_weighted_sum,
            target_logits,
        )

        logprobs = torch.empty_like(target_logits)
        entropy = torch.empty((num_tokens,), dtype=torch.float32, device=hidden.device)
        sum_exp = torch.empty_like(entropy)
        mean_logits = torch.empty_like(entropy)
        if tp_world_size == 1:
            max_logits = torch.empty_like(entropy)
            finalize_local = backend_kernels.linear_cross_entropy_fwd_finalize_local(
                num_splits,
                topk,
            )
            finalize_local(
                partial_max,
                partial_sum,
                partial_weighted_sum,
                target_logits,
                logprobs,
                entropy,
                max_logits,
                sum_exp,
                mean_logits,
            )
        else:
            local_max = torch.empty(
                (num_tokens,),
                dtype=torch.float32,
                device=hidden.device,
            )
            local_sum = torch.empty_like(local_max)
            local_weighted_sum = torch.empty_like(local_max)
            local_reduce = backend_kernels.linear_cross_entropy_fwd_local_reduce(num_splits)
            local_reduce(
                partial_max,
                partial_sum,
                partial_weighted_sum,
                local_max,
                local_sum,
                local_weighted_sum,
            )

            global_max = local_max.clone()
            torch.distributed.all_reduce(global_max, op=torch.distributed.ReduceOp.MAX, group=dist_process_group)

            reduced = torch.empty(
                (num_tokens, topk + 2),
                dtype=torch.float32,
                device=hidden.device,
            )
            prepare_reduce = backend_kernels.linear_cross_entropy_fwd_prepare_reduce(topk)
            prepare_reduce(
                local_max,
                global_max,
                local_sum,
                local_weighted_sum,
                target_logits,
                reduced,
            )
            torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.SUM, group=dist_process_group)

            finalize = backend_kernels.linear_cross_entropy_fwd_finalize(topk)
            finalize(
                global_max,
                reduced,
                logprobs,
                entropy,
                sum_exp,
                mean_logits,
            )
            max_logits = global_max

        if is_compacted:
            ctx.save_for_backward(hidden, weight, labels, max_logits, sum_exp, mean_logits, bias_fp32, active_idx)
            logprobs_full = torch.zeros((total_num_tokens, topk), dtype=torch.float32, device=hidden.device)
            logprobs_full.index_copy_(0, active_idx, logprobs)
            entropy_full = torch.zeros((total_num_tokens,), dtype=torch.float32, device=hidden.device)
            entropy_full.index_copy_(0, active_idx, entropy)
            return logprobs_full.reshape(original_labels_shape), entropy_full.reshape(original_hidden_shape[:-1])

        ctx.save_for_backward(hidden, weight, labels, max_logits, sum_exp, mean_logits, bias_fp32)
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
            return None, None, None, None, None, None, None, None

        if grad_logprobs is not None and grad_logprobs.shape != ctx.original_labels_shape:
            raise ValueError(
                f"grad_logprobs must have shape {tuple(ctx.original_labels_shape)}, got {tuple(grad_logprobs.shape)}"
            )
        if grad_entropy is not None and grad_entropy.shape != ctx.original_hidden_shape[:-1]:
            raise ValueError(
                f"grad_entropy must have shape {tuple(ctx.original_hidden_shape[:-1])}, got {tuple(grad_entropy.shape)}"
            )

        if ctx.all_ignored:
            grad_hidden = (
                torch.zeros(ctx.original_hidden_shape, dtype=ctx.hidden_dtype, device=ctx.device)
                if ctx.needs_input_grad[0]
                else None
            )
            grad_weight = (
                torch.zeros(ctx.weight_shape, dtype=ctx.weight_dtype, device=ctx.device)
                if ctx.needs_input_grad[1]
                else None
            )
            grad_bias = (
                torch.zeros((ctx.weight_shape[0],), dtype=ctx.bias_dtype, device=ctx.device)
                if (ctx.has_bias and ctx.needs_input_grad[5])
                else None
            )
            return grad_hidden, grad_weight, None, None, None, grad_bias, None, None

        saved = ctx.saved_tensors
        hidden, weight, labels, max_logits, sum_exp, mean_logits, bias_fp32 = saved[:7]
        active_idx = saved[7] if ctx.is_compacted else None
        temperature = ctx.temperature
        dist_process_group = ctx.dist_process_group
        has_bias = ctx.has_bias
        softcap = ctx.softcap
        has_softcap = softcap is not None
        softcap_val = softcap if has_softcap else 0.0
        inv_softcap_val = (1.0 / softcap) if has_softcap else 0.0
        compute_bias_grad = has_bias and ctx.needs_input_grad[5]
        backend_kernels = _get_backend_kernels(hidden.device.type)

        num_tokens, hidden_size = hidden.shape
        local_vocab_size = weight.shape[0]
        topk = ctx.topk
        tp_rank = 0 if dist_process_group is None else torch.distributed.get_rank(dist_process_group)
        vocab_start = tp_rank * local_vocab_size

        has_logprobs_grad = grad_logprobs is not None
        has_entropy_grad = grad_entropy is not None
        if has_logprobs_grad:
            if active_idx is not None:
                grad_logprobs = (
                    grad_logprobs.reshape(ctx.total_num_tokens, topk).index_select(0, active_idx).float().contiguous()
                )
            else:
                grad_logprobs = grad_logprobs.reshape(num_tokens, topk).float().contiguous()
        else:
            grad_logprobs = torch.empty((num_tokens, topk), dtype=torch.float32, device=hidden.device)
        if has_entropy_grad:
            if active_idx is not None:
                grad_entropy = (
                    grad_entropy.reshape(ctx.total_num_tokens).index_select(0, active_idx).float().contiguous()
                )
            else:
                grad_entropy = grad_entropy.reshape(num_tokens).float().contiguous()
        else:
            # The no-entropy specialization does not read this argument.
            grad_entropy = max_logits

        arch_tier = _cuda_arch_tier(hidden.device, hidden_size, hidden.dtype)
        if arch_tier == "sm100":
            block_n = _SM100_COLS
        elif arch_tier == "sm90":
            block_n = _SM90_COLS
        elif num_tokens >= 8192 and topk <= 8 and hidden.device.type != "cuda":
            block_m, block_n, block_k = 128, 256, 64
            num_threads, num_stages, min_blocks_per_sm = 256, 2, 1
        else:
            block_m, block_n, block_k = _GENERIC_ROWS, _GENERIC_COLS, 64
            num_threads, num_stages = 128, 3
            min_blocks_per_sm = 1 if (hidden.device.type == "cuda" and topk > 8) else 2

        aligned_local_vocab_size = (local_vocab_size + block_n - 1) // block_n * block_n
        if hidden.device.type == "cuda":
            if aligned_local_vocab_size <= 32768 and num_tokens <= 8192:
                max_vocab_chunk = 32768
            elif num_tokens > 32768:
                max_vocab_chunk = 4096
            else:
                max_vocab_chunk = 16384
        else:
            max_vocab_chunk = 4096 if num_tokens > 32768 else 8192
        vocab_chunk = min(max_vocab_chunk, aligned_local_vocab_size)

        if hidden.device.type == "cuda":
            dlogits = torch.empty(
                (num_tokens, vocab_chunk),
                dtype=hidden.dtype,
                device=hidden.device,
            )
        else:
            # Flat workspace reused as contiguous (num_tokens, valid_vocab) views across chunks,
            # avoiding an extra tail-chunk `.contiguous()` copy on NPU (cf. CUDA #9207).
            dlogits = torch.empty(
                (num_tokens * vocab_chunk,),
                dtype=hidden.dtype,
                device=hidden.device,
            )
        single_chunk = hidden.device.type == "cuda" and vocab_chunk >= local_vocab_size
        if single_chunk:
            grad_hidden_2d = torch.empty_like(hidden)
        else:
            grad_hidden_accum = torch.empty_like(hidden, dtype=torch.float32)
        grad_weight = torch.empty_like(weight)
        grad_bias = (
            torch.empty((local_vocab_size,), dtype=ctx.bias_dtype, device=hidden.device) if compute_bias_grad else None
        )

        use_fast_cuda_bwd = arch_tier in ("sm100", "sm90")
        grad_logprobs_sum = max_logits
        if has_logprobs_grad and (use_fast_cuda_bwd or (hidden.device.type == "cuda" and topk > 8)):
            # Every shard needs the softmax correction from all queries, including nonlocal ones.
            grad_logprobs_sum = grad_logprobs[:, 0].contiguous() if topk == 1 else grad_logprobs.sum(dim=-1)
        if use_fast_cuda_bwd:
            bwd_fn = (
                backend_kernels.linear_cross_entropy_bwd_dlogits_sm100
                if arch_tier == "sm100"
                else backend_kernels.linear_cross_entropy_bwd_dlogits_sm90
            )
            dlogits_kernel = bwd_fn(
                local_vocab_size,
                hidden_size,
                topk,
                vocab_chunk,
                has_logprobs_grad,
                has_entropy_grad,
                dtype=hidden.dtype,
                HAS_BIAS=has_bias,
                HAS_SOFTCAP=has_softcap,
            )
        else:
            dlogits_kernel = backend_kernels.linear_cross_entropy_bwd_dlogits(
                local_vocab_size,
                hidden_size,
                topk,
                vocab_chunk,
                has_logprobs_grad,
                has_entropy_grad,
                dtype=hidden.dtype,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_threads=num_threads,
                num_stages=num_stages,
                min_blocks_per_sm=min_blocks_per_sm,
                HAS_BIAS=has_bias,
                HAS_SOFTCAP=has_softcap,
            )

        inv_temperature = 1.0 / temperature
        dlogits_valid = dlogits
        for vocab_offset in range(0, local_vocab_size, vocab_chunk):
            valid_vocab = min(vocab_chunk, local_vocab_size - vocab_offset)
            if hidden.device.type == "cuda":
                dlogits_kernel(
                    hidden,
                    weight,
                    labels,
                    bias_fp32,
                    max_logits,
                    sum_exp,
                    mean_logits,
                    grad_logprobs,
                    grad_logprobs_sum,
                    grad_entropy,
                    inv_temperature,
                    inv_softcap_val,
                    softcap_val,
                    vocab_start,
                    vocab_offset,
                    dlogits,
                )
                dlogits_valid = dlogits if valid_vocab == vocab_chunk else dlogits[:, :valid_vocab]
            else:
                dlogits_valid = dlogits[: num_tokens * valid_vocab].view(num_tokens, valid_vocab)
                dlogits_kernel(
                    hidden,
                    weight,
                    labels,
                    bias_fp32,
                    max_logits,
                    sum_exp,
                    mean_logits,
                    grad_logprobs,
                    grad_entropy,
                    inv_temperature,
                    inv_softcap_val,
                    softcap_val,
                    vocab_start,
                    vocab_offset,
                    dlogits_valid,
                )

            weight_chunk = weight[vocab_offset : vocab_offset + valid_vocab]

            if single_chunk:
                torch.mm(dlogits_valid, weight_chunk, out=grad_hidden_2d)
            else:
                torch.addmm(
                    grad_hidden_accum,
                    dlogits_valid,
                    weight_chunk,
                    beta=int(vocab_offset != 0),
                    out_dtype=torch.float32,
                    out=grad_hidden_accum,
                )
            torch.mm(
                dlogits_valid.T,
                hidden,
                out=grad_weight[vocab_offset : vocab_offset + valid_vocab],
            )
            if grad_bias is not None:
                grad_bias[vocab_offset : vocab_offset + valid_vocab] = dlogits_valid.sum(dim=0, dtype=torch.float32).to(
                    ctx.bias_dtype
                )

        del dlogits, dlogits_valid
        grad_hidden_exec = grad_hidden_2d if single_chunk else grad_hidden_accum.to(hidden.dtype)
        if active_idx is not None:
            grad_hidden_full = grad_hidden_exec.new_zeros((ctx.total_num_tokens, hidden_size))
            grad_hidden_full.index_copy_(0, active_idx, grad_hidden_exec)
            grad_hidden = grad_hidden_full.reshape(ctx.original_hidden_shape)
        else:
            grad_hidden = grad_hidden_exec.reshape(ctx.original_hidden_shape)
        return grad_hidden, grad_weight, None, None, None, grad_bias, None, None


linear_cross_entropy = LinearCrossEntropy.apply
