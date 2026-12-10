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
"""
Token-Split (Tool-Token Gradient Detachment) forward/backward execution for FSDP/FSDP2.

For long multi-turn agentic RL trajectories where tool observation tokens account for 60%–93% of
the sequence length, standard RL actor updates still materialize activations and backpropagate
through every tool token even though tool tokens receive zero policy-gradient loss.

This module splits each packed micro-batch into:
  - Active tokens (``detach_mask == False``): full autograd through projections, attention, MLP,
    and LM head.
  - Detached tokens (``detach_mask == True``): computed under ``torch.no_grad()`` so zero
    intermediate activations are saved and no backward pass runs on their MLP/Q/K/V/O projections;
    their K/V states are detached and concatenated into the causal KV context so active tokens
    attend to the exact full history.

Key engineering properties:
  1. **Memory-Efficient SDPA (no ``enable_gqa=True`` + ``attn_mask`` fallback)**:
     In PyTorch 2.6, ``F.scaled_dot_product_attention(..., attn_mask=mask, enable_gqa=True)``
     silently falls back to Math SDPA and materializes ``[B, H, L_act, L]``. We expand K/V via
     ``repeat_interleave`` and invoke ``SDPBackend.EFFICIENT_ATTENTION`` (CUTLASS) on CUDA.
  2. **Boundary prediction preservation**:
     If an assistant token at position ``t`` immediately follows a detached token at ``t - 1``,
     position ``t - 1`` predicts token ``t`` in the shifted LM objective. Keeping ``t - 1`` active
     ensures 100% exact logits and gradients for every assistant target.
  3. **FSDP2-native hook execution**:
     Every ``FSDPModule`` (root model, ``embed_tokens``, each decoder layer, ``lm_head``) is
     invoked through ``nn.Module.__call__`` in the exact same order and count as standard forward,
     so FSDP2 ``unshard`` / ``reshard`` / backward ``reduce_scatter`` hooks fire identically across
     all ranks (and gradient checkpointing with ``use_reentrant=False`` works seamlessly).
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict
from torch.utils.checkpoint import checkpoint


@dataclass
class TokenSplitPlan:
    """Precomputed index layout for a packed micro-batch."""

    detach_mask_flat: torch.Tensor  # [total_nnz] bool
    act_idx: torch.Tensor  # [total_act] long, indices into [0, total_nnz)
    det_idx: torch.Tensor  # [total_det] long, indices into [0, total_nnz)
    cu_seqlens: torch.Tensor  # [B + 1] long, offsets in full packed sequence
    cu_seqlens_act: torch.Tensor  # [B + 1] long, offsets in active packed sequence
    cu_seqlens_det: torch.Tensor  # [B + 1] long, offsets in detached packed sequence
    per_sample_act_pos: list[torch.Tensor]  # length B, each [L_act_b] local positions in [0, L_b)
    per_sample_det_pos: list[torch.Tensor]  # length B, each [L_det_b] local positions in [0, L_b)
    total_nnz: int
    total_act: int
    total_det: int
    detach_ratio: float


def ensure_pred_positions_active(detach_mask: torch.Tensor, asst_mask: torch.Tensor) -> torch.Tensor:
    """Keep predicting position ``t - 1`` active whenever token ``t`` is an active assistant target.

    Args:
        detach_mask: ``[L]`` bool tensor, True for tokens to detach.
        asst_mask: ``[L]`` bool tensor, True for assistant tokens that receive RL loss.

    Returns:
        Updated ``[L]`` bool detach mask (cloned).
    """
    out = detach_mask.clone()
    if out.numel() <= 1:
        return out
    pred_needed = asst_mask[1:]
    out[:-1] = out[:-1] & ~pred_needed
    return out


def _extract_per_sample_masks(micro_batch: TensorDict) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    """Extract per-sample ``(asst_mask_b, tool_mask_b)`` boolean tensors aligned with ``input_ids``.

    Supports both jagged NestedTensors (standard ``DatasetPadMode.NO_PADDING``) and padded tensors.
    If ``tool_mask`` is present in ``micro_batch``, it is used directly; otherwise tool tokens are
    derived as valid response tokens where ``response_mask == 0``.
    """
    input_ids = micro_batch["input_ids"]
    prompts = micro_batch["prompts"]
    responses = micro_batch["responses"]
    response_mask = micro_batch["response_mask"]
    explicit_tool_mask = micro_batch.get("tool_mask", None)

    assert input_ids.is_nested, "TokenSplit requires nested (NO_PADDING) input_ids"
    cu_seqlens = input_ids.offsets().to(dtype=torch.long)
    seq_lens = cu_seqlens.diff()
    device = input_ids.values().device
    bsz = int(seq_lens.numel())

    if prompts.is_nested:
        prompt_lens = prompts.offsets().diff().to(device=device, dtype=torch.long)
        resp_lens = responses.offsets().diff().to(device=device, dtype=torch.long)
    else:
        attention_mask = micro_batch["attention_mask"]
        prompt_lens = attention_mask[:, : prompts.shape[1]].sum(dim=1).to(device=device, dtype=torch.long)
        resp_lens = attention_mask[:, prompts.shape[1] :].sum(dim=1).to(device=device, dtype=torch.long)

    resp_mask_list: list[torch.Tensor]
    if response_mask.is_nested:
        resp_mask_list = [t.to(device=device, dtype=torch.bool) for t in response_mask.unbind()]
    else:
        resp_mask_list = [
            response_mask[b, : int(resp_lens[b].item())].to(device=device, dtype=torch.bool) for b in range(bsz)
        ]

    explicit_tool_list: Optional[list[torch.Tensor]] = None
    if explicit_tool_mask is not None:
        if explicit_tool_mask.is_nested:
            explicit_tool_list = [t.to(device=device, dtype=torch.bool) for t in explicit_tool_mask.unbind()]
        else:
            # Padded [bsz, prompt_width + resp_width]: slice valid tokens via attention_mask if available
            attention_mask = micro_batch.get("attention_mask", None)
            if attention_mask is not None and not attention_mask.is_nested:
                explicit_tool_list = [
                    explicit_tool_mask[b][attention_mask[b].bool()].to(device=device, dtype=torch.bool)
                    for b in range(bsz)
                ]

    asst_masks: list[torch.Tensor] = []
    tool_masks: list[torch.Tensor] = []

    for b in range(bsz):
        seq_len = int(seq_lens[b].item())
        p_len = int(prompt_lens[b].item())
        r_len = int(resp_lens[b].item())
        if p_len + r_len != seq_len:
            raise ValueError(
                f"Sample {b}: prompt_len ({p_len}) + response_len ({r_len}) != input_ids len ({seq_len})."
            )

        asst_b = torch.zeros(seq_len, dtype=torch.bool, device=device)
        rm_b = resp_mask_list[b]
        if r_len > 0:
            asst_b[p_len : p_len + r_len] = rm_b[:r_len]

        if explicit_tool_list is not None and explicit_tool_list[b].numel() == seq_len:
            tool_b = explicit_tool_list[b]
        else:
            tool_b = torch.zeros(seq_len, dtype=torch.bool, device=device)
            if r_len > 0:
                tool_b[p_len : p_len + r_len] = ~rm_b[:r_len]

        asst_masks.append(asst_b)
        tool_masks.append(tool_b)

    return asst_masks, tool_masks, cu_seqlens.to(device=device)


def build_detach_mask_for_micro_batch(
    micro_batch: TensorDict,
    mode: str,
    keep_pred_boundary_active: bool = True,
) -> TokenSplitPlan:
    """Build a :class:`TokenSplitPlan` for a packed micro-batch.

    Args:
        micro_batch: Packed TensorDict with nested ``input_ids`` and ``prompts``/``responses``/``response_mask``
            (plus optional ``tool_mask``).
        mode: ``'tool_detached'`` (keep prompt + assistant active, detach tool tokens) or
            ``'non_asst_detached'`` (detach prompt + tool tokens, keep only assistant active).
        keep_pred_boundary_active: Keep predicting position ``t - 1`` active for every assistant token ``t``.
    """
    if mode not in ("tool_detached", "non_asst_detached"):
        raise ValueError(f"Unsupported token_split mode for plan construction: {mode!r}")

    asst_masks, tool_masks, cu_seqlens = _extract_per_sample_masks(micro_batch)
    device = cu_seqlens.device
    bsz = len(asst_masks)

    detach_per_sample: list[torch.Tensor] = []
    act_pos_list: list[torch.Tensor] = []
    det_pos_list: list[torch.Tensor] = []
    act_lens: list[int] = []
    det_lens: list[int] = []

    for b in range(bsz):
        asst_b = asst_masks[b]
        tool_b = tool_masks[b]
        if mode == "tool_detached":
            det_b = tool_b.clone()
        else:  # non_asst_detached
            det_b = ~asst_b

        if keep_pred_boundary_active:
            det_b = ensure_pred_positions_active(det_b, asst_b)

        act_pos = torch.nonzero(~det_b, as_tuple=False).squeeze(-1)
        det_pos = torch.nonzero(det_b, as_tuple=False).squeeze(-1)
        detach_per_sample.append(det_b)
        act_pos_list.append(act_pos)
        det_pos_list.append(det_pos)
        act_lens.append(int(act_pos.numel()))
        det_lens.append(int(det_pos.numel()))

    detach_mask_flat = torch.cat(detach_per_sample, dim=0)
    act_idx = torch.nonzero(~detach_mask_flat, as_tuple=False).squeeze(-1)
    det_idx = torch.nonzero(detach_mask_flat, as_tuple=False).squeeze(-1)

    cu_seqlens_act = F.pad(torch.tensor(act_lens, dtype=torch.long, device=device).cumsum(0), (1, 0))
    cu_seqlens_det = F.pad(torch.tensor(det_lens, dtype=torch.long, device=device).cumsum(0), (1, 0))

    total_nnz = int(detach_mask_flat.numel())
    total_act = int(act_idx.numel())
    total_det = int(det_idx.numel())
    detach_ratio = float(total_det) / float(max(total_nnz, 1))

    return TokenSplitPlan(
        detach_mask_flat=detach_mask_flat,
        act_idx=act_idx,
        det_idx=det_idx,
        cu_seqlens=cu_seqlens,
        cu_seqlens_act=cu_seqlens_act,
        cu_seqlens_det=cu_seqlens_det,
        per_sample_act_pos=act_pos_list,
        per_sample_det_pos=det_pos_list,
        total_nnz=total_nnz,
        total_act=total_act,
        total_det=total_det,
        detach_ratio=detach_ratio,
    )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to ``x`` of shape ``[B, H, S, D_h]``."""
    return (x * cos.unsqueeze(1)) + (_rotate_half(x) * sin.unsqueeze(1))


def token_split_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Memory-efficient SDPA with explicit GQA head expansion.

    Avoids ``enable_gqa=True`` together with ``attn_mask`` because PyTorch 2.6 silently falls back
    to Math SDPA (materializing ``[B, H, L_q, L_k]``). Instead, K/V are expanded with
    ``repeat_interleave`` and executed under ``SDPBackend.EFFICIENT_ATTENTION`` on CUDA.
    """
    n_heads = q.shape[1]
    n_kv_heads = k.shape[1]
    if n_heads != n_kv_heads:
        repeat = n_heads // n_kv_heads
        k_attn = k.repeat_interleave(repeat, dim=1)
        v_attn = v.repeat_interleave(repeat, dim=1)
    else:
        k_attn, v_attn = k, v

    if q.is_cuda:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        ctx = sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
    else:
        ctx = nullcontext()

    with ctx:
        return F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=attn_mask, is_causal=is_causal)


def _project_qkv(
    attn: nn.Module,
    h_norm: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Q/K/V projections, optional Qwen3 QK-Norm, and RoPE on ``[1, S, D]``."""
    bsz, seq_len, _ = h_norm.shape
    q = attn.q_proj(h_norm).view(bsz, seq_len, n_heads, head_dim)
    k = attn.k_proj(h_norm).view(bsz, seq_len, n_kv_heads, head_dim)
    v = attn.v_proj(h_norm).view(bsz, seq_len, n_kv_heads, head_dim)
    if getattr(attn, "q_norm", None) is not None:
        q = attn.q_norm(q)
    if getattr(attn, "k_norm", None) is not None:
        k = attn.k_norm(k)
    q = q.transpose(1, 2)  # [1, n_heads, S, head_dim]
    k = k.transpose(1, 2)  # [1, n_kv_heads, S, head_dim]
    v = v.transpose(1, 2)
    q = _apply_rope_single(q, cos, sin)
    k = _apply_rope_single(k, cos, sin)
    return q, k, v


def _token_split_decoder_layer_forward(
    layer: nn.Module,
    h_act: torch.Tensor,
    h_det: torch.Tensor,
    cos_act: torch.Tensor,
    sin_act: torch.Tensor,
    cos_det: torch.Tensor,
    sin_det: torch.Tensor,
    plan: TokenSplitPlan,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token-split forward for a single HF decoder layer (Qwen2/Qwen3/Llama family).

    When invoked via ``layer(...)``, FSDP2 has already unsharded ``layer``'s parameters before this
    function runs and will attach backward hooks to ``h_act_out`` and reshard afterward.
    """
    attn = layer.self_attn
    device = h_act.device
    hidden_size = h_act.shape[-1]
    bsz = len(plan.per_sample_act_pos)

    # 1. Detached Q/K/V (zero saved activations)
    with torch.no_grad():
        h_det_norm = layer.input_layernorm(h_det)
        q_det, k_det, v_det = _project_qkv(attn, h_det_norm, cos_det, sin_det, n_heads, n_kv_heads, head_dim)

    # 2. Active Q/K/V (full autograd)
    h_act_norm = layer.input_layernorm(h_act)
    q_act, k_act, v_act = _project_qkv(attn, h_act_norm, cos_act, sin_act, n_heads, n_kv_heads, head_dim)

    # 3. Assemble full K/V [1, n_kv_heads, total_nnz, head_dim] via differentiable out-of-place index_copy
    with torch.no_grad():
        k_base = torch.empty((1, n_kv_heads, plan.total_nnz, head_dim), device=device, dtype=k_act.dtype)
        v_base = torch.empty((1, n_kv_heads, plan.total_nnz, head_dim), device=device, dtype=v_act.dtype)
        k_base.index_copy_(2, plan.det_idx, k_det.to(k_act.dtype))
        v_base.index_copy_(2, plan.det_idx, v_det.to(v_act.dtype))
    k_full = k_base.index_copy(2, plan.act_idx, k_act)
    v_full = v_base.index_copy(2, plan.act_idx, v_act)

    # 4. Per-sample causal attention (prevents cross-sample leakage in packed micro-batches)
    act_attn_chunks: list[torch.Tensor] = []
    det_attn_chunks: list[torch.Tensor] = []

    for b in range(bsz):
        s0 = int(plan.cu_seqlens[b].item())
        s1 = int(plan.cu_seqlens[b + 1].item())
        seq_len_b = s1 - s0
        k_b = k_full[:, :, s0:s1, :]
        v_b = v_full[:, :, s0:s1, :]
        k_pos = torch.arange(seq_len_b, device=device).unsqueeze(0)  # [1, L_b]

        a0 = int(plan.cu_seqlens_act[b].item())
        a1 = int(plan.cu_seqlens_act[b + 1].item())
        if a1 > a0:
            q_act_b = q_act[:, :, a0:a1, :]
            act_pos_b = plan.per_sample_act_pos[b].unsqueeze(1)  # [L_act_b, 1]
            mask_act = (k_pos <= act_pos_b).unsqueeze(0).unsqueeze(0)  # [1, 1, L_act_b, L_b]
            out_act_b = token_split_sdpa(q_act_b, k_b, v_b, attn_mask=mask_act, is_causal=False)
            act_attn_chunks.append(out_act_b.transpose(1, 2).reshape(1, a1 - a0, n_heads * head_dim))

        d0 = int(plan.cu_seqlens_det[b].item())
        d1 = int(plan.cu_seqlens_det[b + 1].item())
        if d1 > d0:
            with torch.no_grad():
                q_det_b = q_det[:, :, d0:d1, :]
                det_pos_b = plan.per_sample_det_pos[b].unsqueeze(1)  # [L_det_b, 1]
                mask_det = (k_pos <= det_pos_b).unsqueeze(0).unsqueeze(0)  # [1, 1, L_det_b, L_b]
                out_det_b = token_split_sdpa(
                    q_det_b, k_b.detach(), v_b.detach(), attn_mask=mask_det, is_causal=False
                )
                det_attn_chunks.append(out_det_b.transpose(1, 2).reshape(1, d1 - d0, n_heads * head_dim))

    # 5. Output projection + MLP on active tokens (full autograd)
    attn_out_act = torch.cat(act_attn_chunks, dim=1) if len(act_attn_chunks) > 1 else act_attn_chunks[0]
    h_act = h_act + attn.o_proj(attn_out_act)
    h_act = h_act + layer.mlp(layer.post_attention_layernorm(h_act))

    # 6. Output projection + MLP on detached tokens (zero saved activations)
    with torch.no_grad():
        if det_attn_chunks:
            attn_out_det = torch.cat(det_attn_chunks, dim=1) if len(det_attn_chunks) > 1 else det_attn_chunks[0]
            h_det = h_det + attn.o_proj(attn_out_det)
            h_det = h_det + layer.mlp(layer.post_attention_layernorm(h_det))
        else:
            h_det = h_det.new_empty((1, 0, hidden_size))

    return h_act, h_det.detach()


def unwrap_causal_lm(module: nn.Module) -> nn.Module:
    """Resolve the underlying HF ``*ForCausalLM`` module through FSDP/PEFT wrappers."""
    cur = module
    # FSDP1 wrapper attribute
    if hasattr(cur, "_fsdp_wrapped_module"):
        cur = cur._fsdp_wrapped_module
    # PEFT PeftModel -> LoraModel -> CausalLM
    if hasattr(cur, "base_model") and hasattr(cur.base_model, "model"):
        cur = cur.base_model.model
    return cur


def is_model_supported_for_token_split(module: nn.Module) -> bool:
    """Check whether ``module`` exposes the standard HF CausalLM structure required by token-split."""
    lm = unwrap_causal_lm(module)
    backbone = getattr(lm, "model", None)
    if backbone is None:
        return False
    if not (
        hasattr(backbone, "embed_tokens")
        and hasattr(backbone, "layers")
        and hasattr(backbone, "norm")
        and hasattr(backbone, "rotary_emb")
        and hasattr(lm, "lm_head")
    ):
        return False
    if len(backbone.layers) == 0:
        return False
    layer0 = backbone.layers[0]
    attn0 = getattr(layer0, "self_attn", None)
    if attn0 is None or not all(hasattr(attn0, attr) for attr in ("q_proj", "k_proj", "v_proj", "o_proj")):
        return False
    if not (hasattr(layer0, "input_layernorm") and hasattr(layer0, "post_attention_layernorm") and hasattr(layer0, "mlp")):
        return False
    return True


def run_token_split_lm_forward(
    module: nn.Module,
    input_ids_rmpad: torch.Tensor,
    position_ids_rmpad: torch.Tensor,
    plan: TokenSplitPlan,
    use_gradient_checkpointing: bool = False,
) -> SimpleNamespace:
    """Execute token-split CausalLM forward through ``module.__call__`` so all FSDP2 hooks fire.

    Args:
        module: Root model (plain HF CausalLM, PEFT-wrapped, or FSDP2 ``FSDPModule``).
        input_ids_rmpad: ``[1, total_nnz]`` packed token ids.
        position_ids_rmpad: ``[1, total_nnz]`` (or ``[4, 1, total_nnz]``) packed position ids.
        plan: Precomputed :class:`TokenSplitPlan`.
        use_gradient_checkpointing: Whether to checkpoint each decoder layer with ``use_reentrant=False``.

    Returns:
        ``SimpleNamespace(logits_act=...)`` where ``logits_act`` has shape ``[total_act, vocab_size]``.
    """
    lm = unwrap_causal_lm(module)
    backbone = lm.model
    cfg = lm.config
    n_heads = int(cfg.num_attention_heads)
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", n_heads))
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_heads))

    if position_ids_rmpad.dim() == 3:
        pos_1d = position_ids_rmpad[0]
    else:
        pos_1d = position_ids_rmpad

    # Temporarily bind token-split forward on each decoder layer inside `_call_layer_with_hooks`
    # (and on root `module.forward` around `module()`) so that BOTH forward AND gradient-checkpoint
    # backward recomputation invoke `nn.Module.__call__` (firing every FSDP2 pre/post hook) while
    # always restoring the original `forward` method immediately afterward.
    layers = list(backbone.layers)
    saved_root_forward = module.__dict__.get("forward", None)
    had_root_forward = "forward" in module.__dict__

    def _make_layer_fwd(target_layer: nn.Module):
        def _layer_fwd(h_act, h_det, cos_act, sin_act, cos_det, sin_det):
            return _token_split_decoder_layer_forward(
                target_layer,
                h_act,
                h_det,
                cos_act,
                sin_act,
                cos_det,
                sin_det,
                plan=plan,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
            )

        return _layer_fwd

    def _call_layer_with_hooks(target_layer: nn.Module, layer_fwd, h_act, h_det, cos_act, sin_act, cos_det, sin_det):
        had_fwd = "forward" in target_layer.__dict__
        orig_fwd = target_layer.__dict__.get("forward", None)
        target_layer.forward = layer_fwd
        try:
            return target_layer(h_act, h_det, cos_act, sin_act, cos_det, sin_det)
        finally:
            if had_fwd:
                target_layer.forward = orig_fwd
            else:
                target_layer.__dict__.pop("forward", None)

    def _root_token_split_forward():
        # Single embed_tokens call preserves 1:1 FSDP2 collective count with standard forward.
        h_all = backbone.embed_tokens(input_ids_rmpad)  # [1, total_nnz, D]
        with torch.no_grad():
            cos_full, sin_full = backbone.rotary_emb(h_all, pos_1d)
            cos_act = cos_full[:, plan.act_idx, :]
            sin_act = sin_full[:, plan.act_idx, :]
            cos_det = cos_full[:, plan.det_idx, :]
            sin_det = sin_full[:, plan.det_idx, :]

        h_act = h_all[:, plan.act_idx, :]
        h_det = h_all[:, plan.det_idx, :].detach()

        for layer in layers:
            layer_fwd = _make_layer_fwd(layer)
            if use_gradient_checkpointing and torch.is_grad_enabled():
                h_act, h_det = checkpoint(
                    _call_layer_with_hooks,
                    layer,
                    layer_fwd,
                    h_act,
                    h_det,
                    cos_act,
                    sin_act,
                    cos_det,
                    sin_det,
                    use_reentrant=False,
                )
            else:
                h_act, h_det = _call_layer_with_hooks(
                    layer, layer_fwd, h_act, h_det, cos_act, sin_act, cos_det, sin_det
                )

        h_act_norm = backbone.norm(h_act)
        logits_act = lm.lm_head(h_act_norm).squeeze(0)  # [total_act, vocab_size]
        return SimpleNamespace(logits_act=logits_act)

    try:
        module.forward = _root_token_split_forward
        return module()
    finally:
        if had_root_forward:
            module.forward = saved_root_forward
        else:
            module.__dict__.pop("forward", None)
