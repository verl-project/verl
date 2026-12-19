# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import logging
import os
from importlib import import_module
from inspect import signature
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

from verl.workers.engine.fsdp.utils.ulysses import (
    get_ulysses_sequence_parallel_group,
    get_ulysses_sequence_parallel_world_size,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _get_closure_var(fn, name: str):
    closure = getattr(fn, "__closure__", None)
    code = getattr(fn, "__code__", None)
    if not closure or code is None or name not in code.co_freevars:
        return None, False
    try:
        return closure[code.co_freevars.index(name)].cell_contents, True
    except ValueError:
        return None, False


def _is_hub_kernel_fallback(fn) -> bool:
    """Return True when ``fn`` is a Transformers hub-kernel PyTorch fallback without packed support."""
    seen: set[int] = set()
    cur = fn
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        is_new_impl, found = _get_closure_var(cur, "is_new_implementation")
        if found:
            return not bool(is_new_impl)

        wrapped_func, found_func = _get_closure_var(cur, "func")
        if found_func and callable(wrapped_func) and id(wrapped_func) not in seen:
            cur = wrapped_func
            continue

        next_fn = None
        for attr in ("forward", "__func__", "__wrapped__", "func"):
            candidate = getattr(cur, attr, None)
            if callable(candidate) and id(candidate) not in seen:
                next_fn = candidate
                break
        cur = next_fn
    return False


def _call_accepts_kwarg(fn, name: str) -> bool:
    if name in ("cu_seqlens", "cu_seqlens_cpu", "seq_idx") and _is_hub_kernel_fallback(fn):
        return False
    target = fn.forward if isinstance(fn, torch.nn.Module) else fn
    params = signature(target).parameters
    return name in params or any(param.kind == param.VAR_KEYWORD for param in params.values())


def _prepare_packed_seq_idx(cu_seqlens: torch.LongTensor, cu_seqlens_cpu: Optional[torch.LongTensor]):
    try:
        from fla.ops.utils import prepare_sequence_ids

        return prepare_sequence_ids(cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu).to(torch.int32).unsqueeze(0)
    except Exception:
        offsets = (cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens.detach().cpu()).tolist()
        seq_idx = [
            torch.full((end - start,), i, device=cu_seqlens.device, dtype=torch.int32)
            for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True))
        ]
        return torch.cat(seq_idx, dim=0).unsqueeze(0)


def _split_packed_args(
    cu_seqlens: torch.LongTensor,
    tensors: tuple[torch.Tensor, ...],
    cu_seqlens_cpu: Optional[torch.LongTensor] = None,
    dim: int = 1,
):
    offsets = (cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens.detach().cpu()).tolist()
    for start, end in zip(offsets[:-1], offsets[1:], strict=True):
        chunks = []
        for tensor in tensors:
            split_dim = dim if dim >= 0 else tensor.ndim + dim
            slices = [slice(None)] * tensor.ndim
            slices[split_dim] = slice(start, end)
            chunks.append(tensor[tuple(slices)])
        yield tuple(chunks)


class _ConvPrefixExchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tails: torch.Tensor, group: dist.ProcessGroup):
        from fla.ops.cp.comm import conv_cp_send_recv_fwd

        ctx.group = group
        return conv_cp_send_recv_fwd(tails.contiguous(), group)

    @staticmethod
    def backward(ctx, grad_prefix: torch.Tensor):
        from fla.ops.cp.comm import conv_cp_send_recv_bwd

        return conv_cp_send_recv_bwd(grad_prefix.contiguous(), ctx.group), None


def _build_fla_cp_context(
    cu_seqlens: torch.LongTensor,
    cu_seqlens_cpu: Optional[torch.LongTensor],
    conv_kernel_size: int,
):
    group = get_ulysses_sequence_parallel_group()
    if group is None:
        return None
    from fla.ops.cp.context import build_cp_context

    return build_cp_context(
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        group=group,
        conv1d_kernel_size=conv_kernel_size,
    )


def _prepend_cp_conv_prefix(mixed_qkv: torch.Tensor, cp_context) -> tuple[torch.Tensor, int]:
    prefix_len = max(int(cp_context.conv1d_kernel_size or 0) - 1, 0)
    if prefix_len == 0:
        return mixed_qkv, 0

    if mixed_qkv.shape[-1] >= prefix_len:
        tails = mixed_qkv[..., -prefix_len:]
    else:
        tails = F.pad(mixed_qkv, (prefix_len - mixed_qkv.shape[-1], 0))

    prefix = _ConvPrefixExchange.apply(tails, cp_context.group)
    valid_prefix_len = min(prefix_len, int(cp_context.pre_num_conv_tokens or 0))
    if valid_prefix_len < prefix_len:
        prefix = prefix.clone()
        prefix[..., : prefix_len - valid_prefix_len] = 0
    return torch.cat((prefix, mixed_qkv), dim=-1), prefix_len


def _as_channel_last_conv1d_input(x: torch.Tensor) -> torch.Tensor:
    if x.stride(1) == 1:
        return x
    return x.transpose(1, 2).contiguous().transpose(1, 2)


def _prepare_cp_conv_seq_idx(
    cu_seqlens: torch.LongTensor,
    cu_seqlens_cpu: Optional[torch.LongTensor],
    prefix_len: int,
):
    seq_idx = _prepare_packed_seq_idx(cu_seqlens, cu_seqlens_cpu)
    if prefix_len == 0:
        return seq_idx
    prefix_idx = seq_idx[:, :1].expand(seq_idx.shape[0], prefix_len)
    return torch.cat((prefix_idx, seq_idx), dim=1)


def _packed_causal_conv1d_fallback(
    self,
    mixed_qkv: torch.Tensor,
    cu_seqlens: torch.LongTensor,
    cu_seqlens_cpu: Optional[torch.LongTensor] = None,
):
    kernel_size = int(self.conv1d.kernel_size[0])
    dilation = int(self.conv1d.dilation[0])
    stride = int(self.conv1d.stride[0])
    padding = int(self.conv1d.padding[0])
    gap = max((kernel_size - 1) * dilation, 0)

    if stride != 1 or padding != gap or self.conv1d.padding_mode != "zeros":
        outputs = []
        for (segment,) in _split_packed_args(cu_seqlens, (mixed_qkv,), cu_seqlens_cpu=cu_seqlens_cpu, dim=2):
            outputs.append(F.silu(self.conv1d(segment)[:, :, : segment.shape[-1]]))
        return torch.cat(outputs, dim=-1)

    if gap == 0:
        return F.silu(self.conv1d(mixed_qkv)[:, :, : mixed_qkv.shape[-1]])

    offsets = (cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens.detach().cpu()).tolist()
    if len(offsets) <= 2:
        return F.silu(self.conv1d(mixed_qkv)[:, :, : mixed_qkv.shape[-1]])

    batch_size, channels, _ = mixed_qkv.shape
    zeros_gap = mixed_qkv.new_zeros((batch_size, channels, gap))
    parts = []
    lengths = []
    for start, end in zip(offsets[:-1], offsets[1:], strict=True):
        length = int(end) - int(start)
        if length <= 0:
            continue
        if parts:
            parts.append(zeros_gap)
        parts.append(mixed_qkv[:, :, int(start) : int(end)])
        lengths.append(length)

    if len(lengths) == 0:
        return mixed_qkv[:, :, :0]
    if len(lengths) == 1:
        return F.silu(self.conv1d(mixed_qkv)[:, :, : mixed_qkv.shape[-1]])

    buf = torch.cat(parts, dim=-1)
    conv_out = self.conv1d(buf)[:, :, : buf.shape[-1]]
    outputs = []
    cursor = 0
    for length in lengths:
        outputs.append(conv_out[:, :, cursor : cursor + length])
        cursor += length + gap
    return F.silu(torch.cat(outputs, dim=-1))


def _packed_chunk_gated_delta_rule(
    chunk_gated_delta_rule, query, key, value, g, beta, cu_seqlens, cu_seqlens_cpu, cp_context=None
):
    kwargs = {
        "g": g,
        "beta": beta,
        "initial_state": None,
        "output_final_state": False,
        "use_qk_l2norm_in_kernel": True,
    }
    if cu_seqlens is None:
        return chunk_gated_delta_rule(query, key, value, **kwargs)

    if cp_context is not None:
        if not _call_accepts_kwarg(chunk_gated_delta_rule, "cp_context"):
            raise NotImplementedError("Qwen3.5 Ulysses SP requires FLA chunk_gated_delta_rule cp_context support.")
        kwargs["cp_context"] = cp_context
        return chunk_gated_delta_rule(query, key, value, **kwargs)

    if _call_accepts_kwarg(chunk_gated_delta_rule, "cu_seqlens"):
        kwargs["cu_seqlens"] = cu_seqlens
        if _call_accepts_kwarg(chunk_gated_delta_rule, "cu_seqlens_cpu"):
            kwargs["cu_seqlens_cpu"] = cu_seqlens_cpu
        return chunk_gated_delta_rule(query, key, value, **kwargs)

    outputs = []
    for q_i, k_i, v_i, g_i, beta_i in _split_packed_args(
        cu_seqlens, (query, key, value, g, beta), cu_seqlens_cpu=cu_seqlens_cpu
    ):
        split_kwargs = dict(kwargs)
        split_kwargs["g"] = g_i
        split_kwargs["beta"] = beta_i
        out_i, _ = chunk_gated_delta_rule(q_i, k_i, v_i, **split_kwargs)
        outputs.append(out_i)
    return torch.cat(outputs, dim=1), None


def qwen3_5_gated_delta_net_forward(
    self,
    hidden_states: torch.Tensor,
    cache_params=None,
    attention_mask: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.LongTensor] = None,
    cu_seqlens_cpu: Optional[torch.LongTensor] = None,
):
    if cu_seqlens is not None and cache_params is not None:
        raise NotImplementedError("Packed Qwen3.5 linear attention does not support cached forward.")

    module = import_module(self.__class__.__module__)
    hidden_states = module.apply_mask_to_padding_states(hidden_states, attention_mask)
    causal_conv1d_fn = self.causal_conv1d_fn if hasattr(self, "causal_conv1d_fn") else module.causal_conv1d_fn
    causal_conv1d_update = (
        self.causal_conv1d_update if hasattr(self, "causal_conv1d_update") else module.causal_conv1d_update
    )
    chunk_gated_delta_rule = (
        self.chunk_gated_delta_rule if hasattr(self, "chunk_gated_delta_rule") else module.torch_chunk_gated_delta_rule
    )
    recurrent_gated_delta_rule = (
        self.recurrent_gated_delta_rule
        if hasattr(self, "recurrent_gated_delta_rule")
        else module.torch_recurrent_gated_delta_rule
    )

    batch_size, seq_len, _ = hidden_states.shape
    cp_context = None
    model_cu_seqlens = cu_seqlens
    model_cu_seqlens_cpu = cu_seqlens_cpu
    if cu_seqlens is not None:
        if batch_size != 1:
            raise ValueError("Packed Qwen3.5 linear attention expects batch size 1.")
        total_seq_len = int(cu_seqlens[-1].item())
        ulysses_sp_size = get_ulysses_sequence_parallel_world_size()
        if total_seq_len != seq_len:
            if (
                ulysses_sp_size <= 1
                or total_seq_len % ulysses_sp_size != 0
                or seq_len != total_seq_len // ulysses_sp_size
            ):
                raise ValueError(f"Packed cu_seqlens end {total_seq_len} does not match seq_len {seq_len}.")
            cp_context = _build_fla_cp_context(cu_seqlens, cu_seqlens_cpu, self.conv_kernel_size)
            model_cu_seqlens = cp_context.cu_seqlens
            model_cu_seqlens_cpu = cp_context.cu_seqlens_cpu

    use_precomputed_states = cache_params is not None and cache_params.has_previous_state and seq_len == 1
    if cache_params is not None:
        conv_state = cache_params.conv_states[self.layer_idx]
        recurrent_state = cache_params.recurrent_states[self.layer_idx]

    mixed_qkv = self.in_proj_qkv(hidden_states)
    mixed_qkv = mixed_qkv.transpose(1, 2)

    z = self.in_proj_z(hidden_states)
    z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)

    b = self.in_proj_b(hidden_states)
    a = self.in_proj_a(hidden_states)

    if use_precomputed_states:
        mixed_qkv = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            self.conv1d.weight.squeeze(1),
            self.conv1d.bias,
            self.activation,
        )
    else:
        if cache_params is not None:
            conv_state = F.pad(mixed_qkv, (self.conv_kernel_size - mixed_qkv.shape[-1], 0))
            cache_params.conv_states[self.layer_idx] = conv_state
        if causal_conv1d_fn is not None and (model_cu_seqlens is None or not _is_hub_kernel_fallback(causal_conv1d_fn)):
            conv_prefix_len = 0
            conv_input = mixed_qkv
            if cp_context is not None:
                conv_input, conv_prefix_len = _prepend_cp_conv_prefix(mixed_qkv, cp_context)
            if model_cu_seqlens is not None:
                conv_input = _as_channel_last_conv1d_input(conv_input)
            seq_idx = (
                _prepare_cp_conv_seq_idx(model_cu_seqlens, model_cu_seqlens_cpu, conv_prefix_len)
                if model_cu_seqlens is not None
                else None
            )
            conv_output = causal_conv1d_fn(
                conv_input,
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                activation=self.activation,
                seq_idx=seq_idx,
            )
            mixed_qkv = conv_output[..., conv_prefix_len:] if conv_prefix_len else conv_output
        elif model_cu_seqlens is not None:
            if cp_context is not None:
                mixed_qkv, conv_prefix_len = _prepend_cp_conv_prefix(mixed_qkv, cp_context)
                model_cu_seqlens = model_cu_seqlens + conv_prefix_len
                model_cu_seqlens[0] = 0
                if model_cu_seqlens_cpu is not None:
                    model_cu_seqlens_cpu = model_cu_seqlens_cpu + conv_prefix_len
                    model_cu_seqlens_cpu[0] = 0
                mixed_qkv = _packed_causal_conv1d_fallback(self, mixed_qkv, model_cu_seqlens, model_cu_seqlens_cpu)[
                    ..., conv_prefix_len:
                ]
            else:
                mixed_qkv = _packed_causal_conv1d_fallback(self, mixed_qkv, model_cu_seqlens, model_cu_seqlens_cpu)
        else:
            mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len])

    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(
        mixed_qkv,
        [
            self.key_dim,
            self.key_dim,
            self.value_dim,
        ],
        dim=-1,
    )

    query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

    beta = b.sigmoid()
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    if self.num_v_heads // self.num_k_heads > 1:
        query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

    if not use_precomputed_states:
        core_attn_out, last_recurrent_state = _packed_chunk_gated_delta_rule(
            chunk_gated_delta_rule,
            query,
            key,
            value,
            g,
            beta,
            model_cu_seqlens,
            model_cu_seqlens_cpu,
            cp_context,
        )
    else:
        core_attn_out, last_recurrent_state = recurrent_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=recurrent_state,
            output_final_state=cache_params is not None,
            use_qk_l2norm_in_kernel=True,
        )

    if cache_params is not None:
        cache_params.recurrent_states[self.layer_idx] = last_recurrent_state

    core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
    z = z.reshape(-1, self.head_v_dim)
    core_attn_out = self.norm(core_attn_out, z)
    core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

    output = self.out_proj(core_attn_out)
    return output


def qwen3_5_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values=None,
    **kwargs,
):
    cu_seqlens = kwargs.pop("cu_seqlens", None)
    cu_seqlens_cpu = kwargs.pop("cu_seqlens_cpu", None)
    residual = hidden_states

    hidden_states = self.input_layernorm(hidden_states)

    block_type = getattr(self, "block_type", None)
    if block_type is None:
        block_type = self.layer_type

    if block_type == "linear_attention":
        hidden_states = self.linear_attn(
            hidden_states=hidden_states,
            cache_params=past_key_values,
            attention_mask=attention_mask,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
        )
    elif block_type == "full_attention":
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            position_embeddings=position_embeddings,
            **kwargs,
        )

    hidden_states = residual + hidden_states

    residual = hidden_states
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    if isinstance(hidden_states, tuple):
        hidden_states, _ = hidden_states
    hidden_states = residual + hidden_states

    return hidden_states


QWEN3_5_MODEL_TYPES = ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text")


def patch_qwen3_5_linear_attention(model_type: str) -> bool:
    """Patch Qwen3.5 / Qwen3.5-MoE decoder layers and GatedDeltaNet for packed/CP execution."""
    if model_type in ("qwen3_5", "qwen3_5_text"):
        hf_mod = import_module("transformers.models.qwen3_5.modeling_qwen3_5")
        prefix = "Qwen3_5"
    elif model_type in ("qwen3_5_moe", "qwen3_5_moe_text"):
        hf_mod = import_module("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
        prefix = "Qwen3_5Moe"
    else:
        return False

    getattr(hf_mod, f"{prefix}DecoderLayer").forward = qwen3_5_decoder_layer_forward
    getattr(hf_mod, f"{prefix}GatedDeltaNet").forward = qwen3_5_gated_delta_net_forward
    return True
