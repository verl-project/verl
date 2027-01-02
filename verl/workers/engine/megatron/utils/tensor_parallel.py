# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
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
"""
Utilities for using tensor_parallel in megatron
"""

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from megatron.core import parallel_state as mpu
from torch.nn import init

if TYPE_CHECKING:
    from megatron.core import ModelParallelConfig


def update_kwargs_with_config(dictionary: dict, config: "ModelParallelConfig"):
    dictionary["config"] = config
    return dictionary


def get_default_kwargs_for_model_parallel_config():
    model_parallel_config_kwargs = {
        "params_dtype": torch.float32,
        "use_cpu_initialization": False,
        "perform_initialization": True,
        "gradient_accumulation_fusion": False,
        "sequence_parallel": False,
    }
    return model_parallel_config_kwargs


def get_default_model_parallel_config():
    from megatron.core import ModelParallelConfig

    return ModelParallelConfig(**get_default_kwargs_for_model_parallel_config())


def get_common_default_kwargs_for_parallel_linear():
    default_model_parallel_config = get_default_model_parallel_config()
    common_default_kwargs = {
        "init_method": init.xavier_normal_,
        "stride": 1,
        "keep_master_weight_for_test": False,
        "config": default_model_parallel_config,
    }
    return common_default_kwargs


def get_default_kwargs_for_column_parallel_linear():
    from megatron.core import ModelParallelConfig

    model_parallel_config_kwargs = get_default_kwargs_for_model_parallel_config()
    column_parallel_config_kwargs = {
        "async_tensor_model_parallel_allreduce": False,
    }
    model_parallel_config_kwargs.update(column_parallel_config_kwargs)
    column_default_kwargs = {
        "config": ModelParallelConfig(**model_parallel_config_kwargs),
    }
    common_default_kwargs = get_common_default_kwargs_for_parallel_linear()
    common_default_kwargs.update(column_default_kwargs)
    return common_default_kwargs


def get_default_kwargs_for_row_parallel_linear():
    common_default_kwargs = get_common_default_kwargs_for_parallel_linear()
    return common_default_kwargs


def get_default_kwargs_for_parallel_embedding():
    from megatron.core import ModelParallelConfig

    model_parallel_config_kwargs = get_default_kwargs_for_model_parallel_config()
    embedding_default_kwargs = {
        "init_method": init.xavier_normal_,
        "config": ModelParallelConfig(**model_parallel_config_kwargs),
    }
    return embedding_default_kwargs


def is_tensor_parallel_param(param):
    return hasattr(param, "tensor_model_parallel") and param.tensor_model_parallel


def get_tensor_parallel_partition_dim(param):
    assert is_tensor_parallel_param(param)
    return param.partition_dim


def get_tensor_parallel_partition_stride(param):
    assert is_tensor_parallel_param(param)
    return param.partition_stride


class _VocabParallelEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vocab_parallel_logits: torch.Tensor, inplace_backward: bool = True) -> torch.Tensor:
        @torch.compile(dynamic=True)
        def mul_reduce(a, b):
            return (a * b).sum(dim=-1, keepdim=True)

        logits_max = vocab_parallel_logits.max(dim=-1, keepdim=True).values
        dist.all_reduce(logits_max, op=dist.ReduceOp.MAX, group=mpu.get_tensor_model_parallel_group())
        normalized_vocab_parallel_logits = vocab_parallel_logits - logits_max
        normalized_exp_logits = normalized_vocab_parallel_logits.exp_()
        normalized_sum_exp_logits = normalized_exp_logits.sum(dim=-1, keepdim=True)
        dist.all_reduce(normalized_sum_exp_logits, group=mpu.get_tensor_model_parallel_group())
        softmax_logits = normalized_exp_logits.div_(normalized_sum_exp_logits)
        sum_softmax_times_logits = mul_reduce(softmax_logits, vocab_parallel_logits)
        dist.all_reduce(sum_softmax_times_logits, group=mpu.get_tensor_model_parallel_group())
        entropy = logits_max + normalized_sum_exp_logits.log() - sum_softmax_times_logits
        ctx.save_for_backward(vocab_parallel_logits, softmax_logits, sum_softmax_times_logits)
        ctx.inplace_backward = inplace_backward
        return entropy.squeeze(dim=-1)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        vocab_parallel_logits, softmax_logits, sum_softmax_times_logits = ctx.saved_tensors
        # reuse softmax_logits as grad
        if ctx.inplace_backward:
            vocab_parallel_logits.sub_(sum_softmax_times_logits)
            softmax_logits.mul_(vocab_parallel_logits)
            # recover vocab_parallel_logits
            vocab_parallel_logits.add_(sum_softmax_times_logits)
        else:
            softmax_logits.mul_(vocab_parallel_logits - sum_softmax_times_logits)
        softmax_logits.mul_(grad_output.unsqueeze(dim=-1))
        softmax_logits.mul_(-1)
        return softmax_logits, None


def vocab_parallel_entropy(vocab_parallel_logits: torch.Tensor) -> torch.Tensor:
    """Compute entropy when the logits are sharded in tp ranks

    Args:
        vocab_parallel_logits: (total_nnz, vocab_size // tp_size)

    Returns: (total_nnz,)

    """
    return _VocabParallelEntropy.apply(vocab_parallel_logits)


def vocab_parallel_entropy_with_chunking(vocab_parallel_logits: torch.Tensor, chunk_size: int = 2048) -> torch.Tensor:
    """Memory-efficient entropy calculation using chunked processing when logits are sharded in tp ranks.
    Args:
        vocab_parallel_logits: (batch_size, seq_len, vocab_size // tp_size) or (total_nnz, vocab_size // tp_size)
        chunk_size: Number of sequence tokens to process at once. Defaults to 2048.
    Returns: (batch_size, seq_len)
    """

    output_shape = list(vocab_parallel_logits.shape[:-1])
    entropy = torch.zeros(output_shape, device=vocab_parallel_logits.device)

    for i in range(0, vocab_parallel_logits.shape[1], chunk_size):
        logits_chunk = vocab_parallel_logits[:, i : i + chunk_size, :]
        # Chunks are views of one tensor: an in-place backward on one invalidates the others.
        entropy_chunk = _VocabParallelEntropy.apply(logits_chunk, False)
        entropy[:, i : i + chunk_size] = entropy_chunk

    return entropy


class _VocabParallelSumPiSquared(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vocab_parallel_logits: torch.Tensor, chunk_size: int = 2048) -> torch.Tensor:
        tp_group = mpu.get_tensor_model_parallel_group()
        compute_dtype = (
            torch.float32
            if (
                not vocab_parallel_logits.is_floating_point()
                or vocab_parallel_logits.dtype in (torch.float16, torch.bfloat16)
            )
            else vocab_parallel_logits.dtype
        )
        orig_shape = vocab_parallel_logits.shape[:-1]
        v_local = vocab_parallel_logits.shape[-1]
        flat = vocab_parallel_logits.reshape(-1, v_local)
        n_rows = flat.shape[0]

        flat_max = flat.detach().amax(dim=-1, keepdim=True).to(compute_dtype)
        dist.all_reduce(flat_max, op=dist.ReduceOp.MAX, group=tp_group)

        packed = torch.empty((n_rows, 2), dtype=compute_dtype, device=vocab_parallel_logits.device)
        for i in range(0, n_rows, chunk_size):
            buf = flat[i : i + chunk_size].to(dtype=compute_dtype, copy=True)
            buf.sub_(flat_max[i : i + chunk_size])
            buf.exp_()
            packed[i : i + chunk_size, 0] = buf.sum(dim=-1)
            buf.square_()
            packed[i : i + chunk_size, 1] = buf.sum(dim=-1)

        dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=tp_group)
        sum_exp = packed[:, 0:1]
        sum_exp_sq = packed[:, 1:2]
        out_flat = sum_exp_sq / sum_exp.square()

        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(vocab_parallel_logits, flat_max, sum_exp, out_flat)
            ctx.compute_dtype = compute_dtype
            ctx.chunk_size = chunk_size
        return out_flat.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        vocab_parallel_logits, flat_max, sum_exp, out_flat = ctx.saved_tensors
        v_local = vocab_parallel_logits.shape[-1]
        flat = vocab_parallel_logits.reshape(-1, v_local)
        n_rows = flat.shape[0]
        g = grad_output.reshape(-1, 1).to(ctx.compute_dtype)
        grad_flat = torch.empty_like(flat)
        bwd_chunk = max(1, ctx.chunk_size // 2)
        for i in range(0, n_rows, bwd_chunk):
            pi = flat[i : i + bwd_chunk].to(dtype=ctx.compute_dtype, copy=True)
            pi.sub_(flat_max[i : i + bwd_chunk]).exp_()
            pi.div_(sum_exp[i : i + bwd_chunk])
            diff = pi - out_flat[i : i + bwd_chunk]
            pi.mul_(diff).mul_(2.0 * g[i : i + bwd_chunk])
            grad_flat[i : i + bwd_chunk] = pi.to(vocab_parallel_logits.dtype)
        return grad_flat.reshape(vocab_parallel_logits.shape), None


def vocab_parallel_sum_pi_squared(vocab_parallel_logits: torch.Tensor, chunk_size: int = 2048) -> torch.Tensor:
    """Compute Σπ² (sum of squared probabilities) when logits are sharded across tp ranks.

    Used by ``optimal_token_baseline`` advantage estimators as the path-variance proxy:
    ``w_t = 1 - 2*π_t + Σπ²``.

    Args:
        vocab_parallel_logits: (..., vocab_size // tp_size)
        chunk_size: Number of flattened token rows processed per chunk to bound
            temporary fp32 workspace. Defaults to 2048.

    Returns: (...,) in at least float32 precision (preserving float64 inputs).

    Implementation is non-destructive (does not mutate ``vocab_parallel_logits``) so it
    can be safely called before ``vocab_parallel_entropy`` / ``vocab_parallel_log_probs``
    which would otherwise consume the same tensor.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if vocab_parallel_logits.ndim == 0 or vocab_parallel_logits.shape[-1] == 0:
        raise ValueError("vocab_parallel_logits must have non-zero local vocabulary dimension")
    compute_dtype = (
        torch.float32
        if (
            not vocab_parallel_logits.is_floating_point()
            or vocab_parallel_logits.dtype in (torch.float16, torch.bfloat16)
        )
        else vocab_parallel_logits.dtype
    )
    if vocab_parallel_logits.numel() == 0:
        return vocab_parallel_logits.to(compute_dtype).sum(dim=-1)
    return _VocabParallelSumPiSquared.apply(vocab_parallel_logits, chunk_size)


def vocab_parallel_log_probs_from_logits(logits, labels):
    """TODO(zhangchi.usc1992): We may change the implementation later"""
    from megatron.core import tensor_parallel

    return -tensor_parallel.vocab_parallel_cross_entropy(vocab_parallel_logits=logits, target=labels)


def vocab_parallel_log_probs_from_logits_response_rmpad(input_ids, attention_mask, logits_rmpad, response_length):
    """Similar to log_probs_from_logits_response_rmpad, but the logits_rmpad is now spliited across tensor parallel
    region.
    This will further reduce the peak memory usage during training

    Args:
        input_ids: [batch_size, seqlen]
        attention_mask: [batch_size, seqlen]
        logits_rmpad: [total_nnz, vocab_size // tp_size]
        response_length: int

    """
    from flash_attn.bert_padding import pad_input, unpad_input

    batch_size, seqlen = input_ids.shape
    input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask=attention_mask)
    input_ids_rmpad = input_ids_rmpad.squeeze(-1)
    input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=0)
    full_log_probs_rmpad = vocab_parallel_log_probs_from_logits(
        logits=logits_rmpad, labels=input_ids_rmpad_rolled
    )  # (total_nnz,)
    full_output = pad_input(
        hidden_states=full_log_probs_rmpad.unsqueeze(-1), indices=indices, batch=batch_size, seqlen=seqlen
    )
    output = full_output.squeeze(-1)[:, -response_length - 1 : -1]  # [batch_size, response_length]
    return output
