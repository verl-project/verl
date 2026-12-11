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

from typing import Callable

import torch
import torch.nn.functional as F
from einops import rearrange as _einops_rearrange
from einops import repeat as _einops_repeat
from tensordict import TensorDict

from verl.utils.distributed.device import get_device_id, get_device_name
from verl.utils.tensor import tensordict_utils as tu


# Copied from https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/bert_padding.py
class IndexFirstAxis(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, indices):
        ctx.save_for_backward(indices)
        assert input.ndim >= 2
        ctx.first_axis_dim, other_shape = input.shape[0], input.shape[1:]
        second_dim = other_shape.numel()
        # TD [2022-03-04] For some reason torch.gather is a bit faster than indexing.
        # return input[indices]
        return torch.gather(
            _einops_rearrange(input, "b ... -> b (...)"), 0, _einops_repeat(indices, "z -> z d", d=second_dim)
        ).reshape(-1, *other_shape)

    @staticmethod
    def backward(ctx, grad_output):
        (indices,) = ctx.saved_tensors
        assert grad_output.ndim >= 2
        other_shape = grad_output.shape[1:]
        grad_output = _einops_rearrange(grad_output, "b ... -> b (...)")
        grad_input = torch.zeros(
            [ctx.first_axis_dim, grad_output.shape[1]],
            device=grad_output.device,
            dtype=grad_output.dtype,
        )
        # TD [2022-03-04] For some reason torch.scatter is a bit faster than indexing.
        # grad_input[indices] = grad_output
        grad_input.scatter_(0, _einops_repeat(indices, "z -> z d", d=grad_output.shape[1]), grad_output)
        return grad_input.reshape(ctx.first_axis_dim, *other_shape), None


torch_index_first_axis = IndexFirstAxis.apply


# Copied from https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/bert_padding.py
class IndexPutFirstAxis(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, indices, first_axis_dim):
        ctx.save_for_backward(indices)
        assert indices.ndim == 1
        assert values.ndim >= 2
        output = torch.zeros(first_axis_dim, *values.shape[1:], device=values.device, dtype=values.dtype)
        # TD [2022-03-04] For some reason torch.scatter is a bit faster than indexing.
        output[indices] = values
        # output.scatter_(0, repeat(indices, 'z -> z d', d=values.shape[1]), values)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (indices,) = ctx.saved_tensors
        # TD [2022-03-04] For some reason torch.gather is a bit faster than indexing.
        grad_values = grad_output[indices]
        # grad_values = torch.gather(grad_output, 0, repeat(indices, 'z -> z d', d=grad_output.shape[1]))
        return grad_values, None, None


index_put_first_axis = IndexPutFirstAxis.apply


# Copied from https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/bert_padding.py
def torch_pad_input(hidden_states, indices, batch, seqlen):
    """
    Arguments:
        hidden_states: (total_nnz, ...), where total_nnz = number of tokens in selected in attention_mask.
        indices: (total_nnz), the indices that represent the non-masked tokens of the original padded input sequence.
        batch: int, batch size for the padded sequence.
        seqlen: int, maximum sequence length for the padded sequence.
    Return:
        hidden_states: (batch, seqlen, ...)
    """
    output = index_put_first_axis(hidden_states, indices, batch * seqlen)
    return _einops_rearrange(output, "(b s) ... -> b s ...", b=batch)


# Copied from https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/bert_padding.py
def torch_unpad_input(hidden_states, attention_mask, unused_mask=None):
    """
    Arguments:
        hidden_states: (batch, seqlen, ...)
        attention_mask: (batch, seqlen), bool / int, 1 means valid and 0 means not valid.
        unused_mask: (batch, seqlen), bool / int, 1 means the element is allocated but unused.
    Return:
        hidden_states: (total_nnz, ...), where total_nnz = number of tokens selected in attention_mask + unused_mask.
        indices: (total_nnz), the indices of masked tokens from the flattened input sequence.
        cu_seqlens: (batch + 1), the cumulative sequence lengths, used to index into hidden_states.
        max_seqlen_in_batch: int
        seqused: (batch), returns the number of tokens selected in attention_mask + unused_mask.
    """
    all_masks = (attention_mask + unused_mask) if unused_mask is not None else attention_mask
    seqlens_in_batch = all_masks.sum(dim=-1, dtype=torch.int32)
    used_seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(all_masks.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
    return (
        torch_index_first_axis(_einops_rearrange(hidden_states, "b s ... -> (b s) ..."), indices),
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
        used_seqlens_in_batch,
    )


_index_first_axis, _pad_input, _rearrange, _unpad_input = None, None, None, None


def _get_attention_functions() -> tuple[Callable, Callable, Callable, Callable]:
    """Dynamically import attention padding functions based on available hardware."""
    from verl.utils.distributed.device import is_torch_npu_available

    global _index_first_axis, _pad_input, _rearrange, _unpad_input

    # flash-attn only ships CUDA wheels, so every other backend -- NPU, and any
    # device without a flash-attn build -- as well as CPU-only installs (unit
    # tests, dev boxes) use the pure-torch port above.
    use_flash_attn = not is_torch_npu_available(check_device=False)
    if use_flash_attn:
        try:
            from flash_attn.bert_padding import (
                index_first_axis as _fa_index_first_axis,
            )
            from flash_attn.bert_padding import (
                pad_input as _fa_pad_input,
            )
            from flash_attn.bert_padding import (
                rearrange as _fa_rearrange,
            )
            from flash_attn.bert_padding import (
                unpad_input as _fa_unpad_input,
            )

            _index_first_axis, _pad_input, _rearrange, _unpad_input = (
                _fa_index_first_axis,
                _fa_pad_input,
                _fa_rearrange,
                _fa_unpad_input,
            )
        except ImportError:
            use_flash_attn = False

    if not use_flash_attn:
        _index_first_axis, _pad_input, _rearrange, _unpad_input = (
            torch_index_first_axis,
            torch_pad_input,
            _einops_rearrange,
            torch_unpad_input,
        )

    return _index_first_axis, _pad_input, _rearrange, _unpad_input


def index_first_axis(*args, **kwargs):
    """Unified entry point for `index_first_axis` across backends."""
    func, *_ = _get_attention_functions()
    return func(*args, **kwargs)


def pad_input(*args, **kwargs):
    """Unified entry point for `pad_input` across backends."""
    _, func, *_ = _get_attention_functions()
    return func(*args, **kwargs)


def rearrange(*args, **kwargs):
    """Unified entry point for `rearrange` across backends."""
    *_, func, _ = _get_attention_functions()
    return func(*args, **kwargs)


def unpad_input(*args, **kwargs):
    """Unified entry point for `unpad_input` across backends."""
    *_, func = _get_attention_functions()
    return func(*args, **kwargs)


def left_right_2_no_padding(data: TensorDict) -> TensorDict:
    """
    Convert TensorDict from left-right padding to no-padding format.

    Args:
        data: TensorDict with "input_ids", "attention_mask", "response_mask", "position_ids"

    Returns:
        data: TensorDict with
        - Tensor includes NestedTensors like "input_ids", "loss_mask", "position_ids"
        - NonTensorData includes "max_seq_len", "max_response_len", "indices"

    Note:
    1. the return input_ids/position_ids/loss_mask are nested tensor.
    2. we will remove "attention_mask", "response" in the return data, but "response_mask" is kept.
    """
    assert "input_ids" in data, "input_ids is required in left-right padding data"
    assert "attention_mask" in data, "attention_mask is required in left-right padding data"
    assert "response_mask" in data, "response_mask is required in left-right padding data"
    assert "position_ids" in data, "position_ids is required in left-right padding data"

    input_ids = data.pop("input_ids")
    attention_mask = data["attention_mask"]
    response_mask = data["response_mask"]
    position_ids = data["position_ids"]  # (bs, seq_len) or # (bs, 4, seq_len)

    max_seq_len, max_response_len = input_ids.shape[1], response_mask.shape[1]
    tu.assign_non_tensor_data(data, "max_seq_len", max_seq_len)
    tu.assign_non_tensor_data(data, "max_response_len", max_response_len)

    input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)
    tu.assign_non_tensor_data(data, "indices", indices)

    input_ids_nested = torch.nested.nested_tensor_from_jagged(input_ids_rmpad.squeeze(-1), offsets=cu_seqlens)

    position_ids_list = []
    for i in range(attention_mask.shape[0]):
        curr_mask = attention_mask[i].bool()
        curr_pos_ids = position_ids[i]
        if curr_pos_ids.dim() == 1:  # (seq_len,)
            valid_ids = curr_pos_ids[curr_mask]
        else:  # (4, seq_len)
            valid_ids = curr_pos_ids[:, curr_mask]
        position_ids_list.append(valid_ids)
    # Pack along the token axis explicitly: equal-length mRoPE samples can make
    # as_nested_tensor infer the component axis as the jagged dimension instead.
    position_ids_nested = torch.nested.nested_tensor_from_jagged(
        torch.cat(position_ids_list, dim=-1),
        offsets=cu_seqlens,
        jagged_dim=position_ids.dim() - 1,
    )

    data["input_ids"] = input_ids_nested
    data["position_ids"] = position_ids_nested
    data["loss_mask"] = data["response_mask"]

    routed_experts = data.get("routed_experts", None)
    if routed_experts is not None and not routed_experts.is_nested:
        routed_experts_rmpad = index_first_axis(routed_experts.unsqueeze(-1).flatten(0, 1), indices)
        routed_experts_nested = torch.nested.nested_tensor_from_jagged(
            routed_experts_rmpad.squeeze(-1), offsets=cu_seqlens
        )
        data["routed_experts"] = routed_experts_nested

    # (bsz, seqlen, topk)
    teacher_logprobs = data.get("teacher_logprobs", None)
    teacher_ids = data.get("teacher_ids", None)
    if teacher_logprobs is not None and teacher_ids is not None:
        teacher_logprobs_rmpad = index_first_axis(teacher_logprobs.unsqueeze(-1).flatten(0, 1), indices)
        teacher_ids_rmpad = index_first_axis(teacher_ids.unsqueeze(-1).flatten(0, 1), indices)
        teacher_logprobs_nested = torch.nested.nested_tensor_from_jagged(
            teacher_logprobs_rmpad.squeeze(-1), offsets=cu_seqlens
        )
        teacher_ids_nested = torch.nested.nested_tensor_from_jagged(teacher_ids_rmpad.squeeze(-1), offsets=cu_seqlens)
        data["teacher_logprobs"] = teacher_logprobs_nested
        data["teacher_ids"] = teacher_ids_nested

    return data


def no_padding_2_padding(tensor: torch.Tensor, data: TensorDict) -> torch.Tensor:
    """Slice response from unpad model output.

    Args:
        tensor: a nested tensor or a tensor of shape (total_nnz,*),
            total_nnz is the total number of tokens across all sequences in the batch

        data: TensorDict with "prompts", "responses", "attention_mask"

    Returns:
        tensor: sliced response tensor of shape [bsz, max_response_len, *]
    """
    values = tensor.values() if tensor.is_nested else tensor
    prompt_ids = data["prompts"]
    response_ids = data["responses"]

    max_response_len = tu.get_non_tensor_data(data=data, key="max_response_len", default=-1)

    if prompt_ids.is_nested:
        prompt_lens = prompt_ids.offsets().diff()
        response_lens = response_ids.offsets().diff()
        if max_response_len < 0:
            max_response_len = response_lens.max().item()
    else:
        attention_mask = data["attention_mask"]
        assert not attention_mask.is_nested
        prompt_lens = attention_mask[:, : prompt_ids.shape[1]].sum(dim=1)
        response_lens = attention_mask[:, prompt_ids.shape[1] :].sum(dim=1)
        max_response_len = response_ids.shape[1]

    sequence_lens = prompt_lens + response_lens
    sequence_offsets = sequence_lens.cumsum(dim=0)
    assert sequence_offsets[-1].item() == values.shape[0]
    assert not prompt_lens.eq(0).any(), f"seq_offset - resp_len - 1 assumes prompt_len > 0. Got {prompt_lens}"

    response_list = []
    # Skip padding dimensions after sequence dimensions, if any.
    skip_padding = (0, 0) * (values.ndim - 1)
    for resp_len, seq_offset in zip(response_lens, sequence_offsets, strict=True):
        pad_size = max_response_len - resp_len
        # left-shift model output by one token for log_probs/values
        response_list.append(F.pad(values[seq_offset - resp_len - 1 : seq_offset - 1], (*skip_padding, 0, pad_size)))

    output = torch.stack(response_list, dim=0)
    return output


def build_attention_mask_from_nested(input_ids: torch.Tensor, max_seq_len: int | None = None) -> torch.Tensor:
    """Build a padded full-sequence attention mask from nested input ids."""
    assert input_ids.is_nested, "input_ids must be a nested tensor"
    device = input_ids.values().device
    seq_lens = input_ids.offsets().diff().to(device=device)
    if max_seq_len is None:
        max_seq_len = int(seq_lens.max().item())
    positions = torch.arange(max_seq_len, device=device).unsqueeze(0)
    return (positions < seq_lens.unsqueeze(1)).to(torch.int32)


def embeds_padding_2_no_padding(data: TensorDict) -> TensorDict:
    """
    Convert TensorDict from prompt embeds with padding to no-padding format.

    Currently we expect the prompt embedding mask to be [1111000...] format,
    which means the valid tokens are continuous and start from the left.

    Args:
        data: TensorDict with "prompt_embeds", "prompt_embeds_mask",
              "negative_prompt_embeds", "negative_prompt_embeds_mask"

    Returns:
        data: TensorDict with
        - Tensor includes NestedTensors "prompt_embeds", "prompt_embeds_mask",
          "negative_prompt_embeds", "negative_prompt_embeds_mask"
    """

    def _to_nested(embeds: torch.Tensor, mask: torch.Tensor):
        """Strip padding from (bs, seq_len, dim) embeds using the boolean mask and return nested tensors."""
        embeds_list, mask_list = [], []
        for i in range(mask.shape[0]):
            curr_mask = mask[i].bool()
            embeds_list.append(embeds[i, curr_mask, :])
            mask_list.append(curr_mask[curr_mask])
        return (
            torch.nested.as_nested_tensor(embeds_list, layout=torch.jagged),
            torch.nested.as_nested_tensor(mask_list, layout=torch.jagged),
        )

    data["prompt_embeds"], data["prompt_embeds_mask"] = _to_nested(data["prompt_embeds"], data["prompt_embeds_mask"])

    if isinstance(data.get("negative_prompt_embeds", None), torch.Tensor):
        data["negative_prompt_embeds"], data["negative_prompt_embeds_mask"] = _to_nested(
            data["negative_prompt_embeds"], data["negative_prompt_embeds_mask"]
        )

    return data


def response_from_nested(tensor: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    """Extract response from nested model output.

    Args:
        tensor: a nested tensor with shape (bsz, prompt_len + response_len)
        response_mask: a nested tensor with shape (bsz, response_len)

    Returns:
        tensor: a nested tensor with shape (bsz, response_len)
    """
    values, offsets = tensor.values(), tensor.offsets()
    response_lens = response_mask.offsets().diff()
    response_list = []
    for resp_len, seq_offset in zip(response_lens, offsets[1:], strict=True):
        # left-shift model output by one token for log_probs/values
        response_list.append(values[seq_offset - resp_len - 1 : seq_offset - 1])
    return torch.nested.as_nested_tensor(response_list, layout=torch.jagged)


def response_to_nested(tensor: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    """Convert padded response tensor to nested tensor.

    Args:
        tensor: a tensor with shape (bsz, response_len)
        response_mask: a nested tensor with shape (bsz, response_len)

    Returns:
        tensor: a nested tensor with shape (bsz, response_len)
    """
    assert response_mask.is_nested
    response_lens = response_mask.offsets().diff()
    response_list = []
    for i in range(tensor.shape[0]):
        response_list.append(tensor[i, : response_lens[i]])

    return torch.nested.as_nested_tensor(response_list, layout=torch.jagged)


def _has_compatible_jagged_layout(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    return (
        lhs.is_nested
        and rhs.is_nested
        and lhs.layout == torch.jagged
        and rhs.layout == torch.jagged
        and lhs.values().shape == rhs.values().shape
        and torch.equal(lhs.offsets(), rhs.offsets())
    )


def _resolve_dp_reduction(device: torch.device, dp_group) -> tuple[torch.device, bool]:
    """Return ``(reduce_device, use_fp32_reduction)`` for ``dp_group`` all-reduce."""
    reduce_device = device
    backend = ""
    if torch.distributed.is_initialized() and hasattr(torch.distributed, "get_backend"):
        try:
            backend = str(torch.distributed.get_backend(dp_group)).lower()
        except Exception:
            backend = "gloo"
        if reduce_device.type == "cpu" and "gloo" not in backend:
            device_name = get_device_name()
            if device_name != "cpu":
                device_id = get_device_id()
                reduce_device = (
                    torch.device(device_name, device_id) if isinstance(device_id, int) else torch.device(device_id)
                )
    # Ascend A2/A3 HCCL all_reduce does not support float64 (only int8/16/32/64 and fp16/bf16/fp32).
    use_fp32_reduction = reduce_device.type in ("npu", "mps") or ("hccl" in backend and "gloo" not in backend)
    return reduce_device, use_fp32_reduction


def whiten_advantages(data: TensorDict, dp_group=None, eps: float = 1e-8) -> TensorDict:
    """Whiten ``data["advantages"]`` over valid tokens selected by ``data["response_mask"]``."""
    if "advantages" not in data or "response_mask" not in data:
        return data

    advantages = data["advantages"]
    response_mask = data["response_mask"]
    adv_is_nested = advantages.is_nested
    use_packed_nested = _has_compatible_jagged_layout(advantages, response_mask)

    if use_packed_nested:
        adv_work = advantages.values()
        mask_work = response_mask.values().to(device=adv_work.device, dtype=torch.bool)
    else:
        adv_work = advantages.to_padded_tensor(0.0) if adv_is_nested else advantages
        mask_work = (response_mask.to_padded_tensor(0) if response_mask.is_nested else response_mask).to(
            device=adv_work.device, dtype=torch.bool
        )
        if mask_work.shape[-1] > adv_work.shape[-1]:
            mask_work = mask_work[..., : adv_work.shape[-1]]
        elif mask_work.shape[-1] < adv_work.shape[-1]:
            mask_work = F.pad(mask_work, (0, adv_work.shape[-1] - mask_work.shape[-1]), value=False)

    stats_dtype = torch.float32 if adv_work.device.type == "mps" else torch.float64
    adv_f = adv_work.to(dtype=stats_dtype)
    valid_values = torch.where(mask_work, adv_f, 0.0)

    if dp_group is None:
        total_count = mask_work.sum(dtype=torch.int64)
        if int(total_count.item()) <= 1:
            whitened = torch.zeros_like(adv_work)
        else:
            count_f = total_count.to(dtype=stats_dtype)
            mean = valid_values.sum() / count_f
            centered = torch.where(mask_work, adv_f - mean, 0.0)
            var = torch.clamp(centered.square().sum() / (count_f - 1.0), min=0.0)
            whitened_f = (adv_f - mean) * torch.rsqrt(var + eps)
            whitened = torch.where(mask_work, whitened_f, 0.0).to(dtype=adv_work.dtype)
    else:
        reduce_device, use_fp32_reduction = _resolve_dp_reduction(adv_work.device, dp_group)
        if use_fp32_reduction:
            # Two-pass reduction with HCCL-supported dtypes (int64 count + float32 moments):
            # int64 keeps large token counts exact (> 2^24) and centering before squaring
            # avoids catastrophic cancellation in float32 variance.
            local_count = mask_work.sum(dtype=torch.int64).reshape(1).to(device=reduce_device)
            torch.distributed.all_reduce(local_count, op=torch.distributed.ReduceOp.SUM, group=dp_group)
            total_count_val = int(local_count.item())
            if total_count_val <= 1:
                whitened = torch.zeros_like(adv_work)
            else:
                local_sum = valid_values.sum().reshape(1).to(device=reduce_device, dtype=torch.float32)
                torch.distributed.all_reduce(local_sum, op=torch.distributed.ReduceOp.SUM, group=dp_group)
                count_f = torch.tensor(total_count_val, device=adv_work.device, dtype=stats_dtype)
                mean = local_sum.squeeze(0).to(device=adv_work.device, dtype=stats_dtype) / count_f
                centered = torch.where(mask_work, adv_f - mean, 0.0)
                local_sq_diff = centered.square().sum().reshape(1).to(device=reduce_device, dtype=torch.float32)
                torch.distributed.all_reduce(local_sq_diff, op=torch.distributed.ReduceOp.SUM, group=dp_group)
                var = torch.clamp(
                    local_sq_diff.squeeze(0).to(device=adv_work.device, dtype=stats_dtype) / (count_f - 1.0),
                    min=0.0,
                )
                whitened_f = (adv_f - mean) * torch.rsqrt(var + eps)
                whitened = torch.where(mask_work, whitened_f, 0.0).to(dtype=adv_work.dtype)
        else:
            local_sum = valid_values.sum()
            local_sumsq = valid_values.square().sum()
            local_count = mask_work.sum(dtype=stats_dtype)
            stats = torch.stack([local_sum, local_sumsq, local_count]).to(device=reduce_device)
            torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.SUM, group=dp_group)
            stats = stats.to(device=adv_work.device)
            total_sum, total_sumsq, total_count = stats[0], stats[1], stats[2]
            if float(total_count.item()) <= 1.0:
                whitened = torch.zeros_like(adv_work)
            else:
                mean = total_sum / total_count
                var = torch.clamp((total_sumsq - total_sum * mean) / (total_count - 1.0), min=0.0)
                whitened_f = (adv_f - mean) * torch.rsqrt(var + eps)
                whitened = torch.where(mask_work, whitened_f, 0.0).to(dtype=adv_work.dtype)

    if use_packed_nested:
        offsets = advantages.offsets()
        min_seqlen = getattr(advantages, "_min_seqlen", None)
        max_seqlen = getattr(advantages, "_max_seqlen", None)
        if max_seqlen is None and offsets.numel() > 1:
            seq_lens = offsets.diff()
            min_seqlen = int(seq_lens.min().item())
            max_seqlen = int(seq_lens.max().item())
        whitened = torch.nested.nested_tensor_from_jagged(
            whitened,
            offsets=offsets,
            min_seqlen=min_seqlen,
            max_seqlen=max_seqlen,
        )
    elif adv_is_nested:
        lengths = advantages.offsets().diff().tolist()
        whitened = torch.nested.as_nested_tensor(
            [whitened[i, :length] for i, length in enumerate(lengths)],
            layout=torch.jagged,
        )

    data["advantages"] = whitened
    return data
