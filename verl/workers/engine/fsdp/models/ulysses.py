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
"""DeepSpeed-Ulysses sequence parallelism patches for Hugging Face transformers."""

from functools import wraps
from typing import Optional

import torch
from transformers.modeling_flash_attention_utils import (
    _flash_attention_forward,
    _is_packed_sequence,
    prepare_fa_kwargs_from_position_ids,
)

from verl.workers.engine.fsdp.utils.ulysses import (
    gather_heads_scatter_seq,
    gather_seq_scatter_heads,
    get_ulysses_sequence_parallel_group,
    get_ulysses_sequence_parallel_rank,
    get_ulysses_sequence_parallel_world_size,
    slice_input_tensor,
)

_VARLEN_FA_KWARG_KEYS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")


def _has_precomputed_varlen_kwargs(kwargs: dict) -> bool:
    return all(kwargs.get(key) is not None for key in _VARLEN_FA_KWARG_KEYS)


def prepare_flash_attention_kwargs_from_position_ids(
    position_ids: Optional[torch.Tensor],
) -> dict[str, torch.Tensor | int]:
    """Derive packed varlen FlashAttention kwargs from full global ``position_ids``.

    Supports standard 2D ``(1, total_nnz)`` packed position IDs and 3D 4-row mRoPE
    ``(4, 1, total_nnz)`` position IDs whose leading row holds 1D text positions.
    Returns an empty dict for non-packed or unsupported shapes.
    """
    if position_ids is None or position_ids.numel() == 0:
        return {}

    if position_ids.dim() == 2 and position_ids.shape[0] == 1:
        fa_position_ids = position_ids
    elif position_ids.dim() == 3 and position_ids.shape[0] == 4 and position_ids.shape[1] == 1:
        fa_position_ids = position_ids[0]
    else:
        return {}

    if not _is_packed_sequence(fa_position_ids, batch_size=1):
        return {}

    (cu_seq_lens_q, cu_seq_lens_k), (max_length_q, max_length_k) = prepare_fa_kwargs_from_position_ids(fa_position_ids)
    max_length_q_int = int(max_length_q.item()) if isinstance(max_length_q, torch.Tensor) else int(max_length_q)
    if max_length_k is max_length_q:
        max_length_k_int = max_length_q_int  # to avoid device sync
    else:
        max_length_k_int = int(max_length_k.item()) if isinstance(max_length_k, torch.Tensor) else int(max_length_k)

    return {
        "cu_seq_lens_q": cu_seq_lens_q,
        "cu_seq_lens_k": cu_seq_lens_k,
        "max_length_q": max_length_q_int,
        "max_length_k": max_length_k_int,
    }


def validate_ulysses_heads(config, ulysses_sp_size: int) -> None:
    """Validate that attention and KV head counts are compatible with ``ulysses_sp_size``."""
    try:
        num_attention_heads, num_key_value_heads = config.num_attention_heads, config.num_key_value_heads
    except AttributeError:
        # Some multimodal configs nest text_config differently; fall back to get_text_config().
        text_config = getattr(config, "text_config", None) or config.get_text_config()
        num_attention_heads, num_key_value_heads = (
            text_config.num_attention_heads,
            text_config.num_key_value_heads,
        )

    assert num_attention_heads % ulysses_sp_size == 0, (
        f"num_attention_heads {num_attention_heads} must be divisible by ulysses_sp_size {ulysses_sp_size}"
    )
    assert num_key_value_heads % ulysses_sp_size == 0 or ulysses_sp_size % num_key_value_heads == 0, (
        f"num_key_value_heads {num_key_value_heads} must be divisible by ulysses_sp_size "
        f"{ulysses_sp_size} or vice versa. Upon ulysses_sp_size % num_key_value_heads == 0, "
        f"kv heads are repeated to ensure correctness."
    )


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Equivalent to ``torch.repeat_interleave(x, dim=2, repeats=n_rep)``.

    Transforms ``(batch, seqlen, num_key_value_heads, head_dim)`` to
    ``(batch, seqlen, num_attention_heads, head_dim)``.
    """
    batch, slen, num_key_value_heads, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, :, None, :].expand(batch, slen, num_key_value_heads, n_rep, head_dim)
    return hidden_states.reshape(batch, slen, num_key_value_heads * n_rep, head_dim)


def _ulysses_flash_attention_forward(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    query_length: int,
    *args,
    position_ids: Optional[torch.Tensor] = None,
    **kwargs,
):
    """Insert all-to-all before and after flash attention.

    DeepSpeed-Ulysses: https://arxiv.org/pdf/2309.14509

    For transformers>=4.55, the flash attention api has changed,
    we need to pass the query_length after doing ulysses all2all.
    See https://github.com/huggingface/transformers/issues/40399

    Args:
        query_states (torch.Tensor): (batch_size, seqlen/sp_size, nheads, head_dim)
        key_states (torch.Tensor): (batch_size, seqlen/sp_size, nheads_k, head_dim)
        value_states (torch.Tensor): (batch_size, seqlen/sp_size, nheads_k, head_dim)
        position_ids (torch.Tensor, optional): (batch_size, seqlen/sp_size)

    Returns:
        torch.Tensor: (batch_size, seqlen/sp_size, nheads, head_dim)
    """
    ulysses_sp_size = get_ulysses_sequence_parallel_world_size()
    has_varlen_kwargs = _has_precomputed_varlen_kwargs(kwargs)
    use_ulysses_sp = ulysses_sp_size > 1 and position_ids is not None

    ########## AlltoAll for Ulysses ##########
    # TODO: Disable sp for ViT, there's no elegant way to determine whether it's ViT or not.
    # Use `position_ids` as condition since ViT doesn't pass it to flash attention.
    if use_ulysses_sp:
        # Repeat kv heads so they are divisible by sequence parallel size. Instead of repeating
        # nheads_q // nheads_k, repeat sp_size // nheads_k since flash_attention supports MQA/GQA.
        repeats = max(ulysses_sp_size // key_states.size(2), 1)
        key_states = repeat_kv(key_states, repeats)
        value_states = repeat_kv(value_states, repeats)

        # (bsz, seq_len/n, n_head, head_dim) -> (bsz, seq_len, n_head/n, head_dim)
        query_states = gather_seq_scatter_heads(query_states, seq_dim=1, head_dim=2)
        key_states = gather_seq_scatter_heads(key_states, seq_dim=1, head_dim=2)
        value_states = gather_seq_scatter_heads(value_states, seq_dim=1, head_dim=2)

        if not has_varlen_kwargs:
            position_ids_list = [torch.empty_like(position_ids) for _ in range(ulysses_sp_size)]
            torch.distributed.all_gather(position_ids_list, position_ids, group=get_ulysses_sequence_parallel_group())
            position_ids = torch.concat(position_ids_list, dim=-1)

    # (bsz, seq_len, n_head/n, head_dim)
    query_length = query_states.size(1)
    fa_position_ids = None if (has_varlen_kwargs and attention_mask is None) else position_ids
    attn_output = _flash_attention_forward(
        query_states,
        key_states,
        value_states,
        attention_mask,
        query_length,
        *args,
        position_ids=fa_position_ids,
        **kwargs,
    )

    ########## AlltoAll for Ulysses ##########
    if use_ulysses_sp:
        # (bsz, seq_len, n_head/n, head_dim) -> (bsz, seq_len/n, n_head, head_dim)
        attn_output = gather_heads_scatter_seq(attn_output, seq_dim=1, head_dim=2)

    return attn_output


def patch_flash_attention_for_ulysses() -> None:
    """Patch HF's global flash attention entrypoint for Ulysses SP and remove-padding."""
    from transformers.integrations import flash_attention

    flash_attention._flash_attention_forward = _ulysses_flash_attention_forward
    print(f"Monkey patch _flash_attention_forward in {flash_attention.__name__}")


def patch_vlm_for_ulysses_input_slicing(model_class: type) -> None:
    """Wrap a VLM text decoder's ``forward`` to slice multimodal inputs across Ulysses SP ranks."""
    if getattr(model_class.forward, "_verl_ulysses_sliced", False):
        return

    original_forward = model_class.forward

    @wraps(original_forward)
    def ulysses_wrapped_decoder_forward(self, *args, **kwargs):
        inputs_embeds = kwargs.get("inputs_embeds")
        position_ids = kwargs.get("position_ids")
        visual_pos_masks = kwargs.get("visual_pos_masks")
        deepstack_visual_embeds = kwargs.get("deepstack_visual_embeds")
        call_kwargs = kwargs.copy()

        current_ulysses_sp_size = get_ulysses_sequence_parallel_world_size()

        slice_now = (
            inputs_embeds is not None and current_ulysses_sp_size > 1 and getattr(self, "_needs_initial_slice", True)
        )
        if slice_now:
            if position_ids is None:
                past_key_values = kwargs.get("past_key_values")
                past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
                position_ids = (
                    (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens)
                    .unsqueeze(0)
                    .expand(inputs_embeds.shape[0], -1)
                )
            if (
                not _has_precomputed_varlen_kwargs(call_kwargs)
                and call_kwargs.get("attention_mask") is None
                and call_kwargs.get("past_key_values") is None
            ):
                call_kwargs.update(prepare_flash_attention_kwargs_from_position_ids(position_ids))
            call_kwargs["inputs_embeds"] = slice_input_tensor(inputs_embeds, dim=1, padding=False)
            call_kwargs["position_ids"] = slice_input_tensor(position_ids, dim=-1, padding=False)
            # Also slice visual_pos_masks and deepstack_visual_embeds (e.g. Qwen3-VL)
            if visual_pos_masks is not None:
                original_visual_mask = visual_pos_masks
                sliced_visual_mask = slice_input_tensor(visual_pos_masks, dim=1, padding=False)
                call_kwargs["visual_pos_masks"] = sliced_visual_mask

                if deepstack_visual_embeds is not None:
                    sliced_embeds = []

                    num_visual_before = original_visual_mask.sum().item()
                    num_visual_in_shard = sliced_visual_mask.sum().item()

                    if num_visual_in_shard > 0 and num_visual_before > 0:
                        rank = get_ulysses_sequence_parallel_rank()
                        seq_len = original_visual_mask.shape[1]
                        local_seq_len = seq_len // current_ulysses_sp_size
                        start_idx = rank * local_seq_len
                        end_idx = start_idx + local_seq_len

                        visual_start = original_visual_mask[:, :start_idx].sum().item() if start_idx > 0 else 0
                        visual_end = original_visual_mask[:, :end_idx].sum().item()

                        for embed in deepstack_visual_embeds:
                            sliced_embeds.append(embed[visual_start:visual_end])
                    else:
                        # No visual tokens in this shard; keep empty slices to preserve gradient flow
                        for embed in deepstack_visual_embeds:
                            sliced_embeds.append(embed[:0])
                    call_kwargs["deepstack_visual_embeds"] = sliced_embeds

            self._needs_initial_slice = False
        try:
            return original_forward(self, *args, **call_kwargs)
        finally:
            if slice_now:
                self._needs_initial_slice = True

    ulysses_wrapped_decoder_forward._verl_ulysses_sliced = True
    model_class.forward = ulysses_wrapped_decoder_forward
    print(f"Monkey patch {model_class.__name__}.forward for Ulysses SP input slicing.")
