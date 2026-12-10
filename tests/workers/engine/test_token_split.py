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

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import left_right_2_no_padding, no_padding_2_padding
from verl.utils.tensor.torch_functional import entropy_from_logits, logprobs_from_logits, logprobs_from_logits_v2
from verl.workers.config.engine import FSDPEngineConfig, TokenSplitConfig
from verl.workers.engine.fsdp.token_split import (
    _apply_rope_single,
    build_detach_mask_for_micro_batch,
    ensure_pred_positions_active,
    is_model_supported_for_token_split,
    run_token_split_lm_forward,
)
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead


# ---------------------------------------------------------------------------
# Synthetic Qwen3-like CausalLM (GQA + QK-Norm + RoPE + SwiGLU) for CPU/GPU tests
# ---------------------------------------------------------------------------


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class _RotaryEmb(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [1, S]
        freqs = torch.einsum("bs,d->bsd", position_ids.float(), self.inv_freq.to(position_ids.device))
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class _SelfAttn(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int, n_kv_heads: int, head_dim: int, use_qk_norm: bool = True):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden_size, bias=False)
        self.q_norm = _RMSNorm(head_dim) if use_qk_norm else None
        self.k_norm = _RMSNorm(head_dim) if use_qk_norm else None

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        detach_mask_flat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, total_nnz, _ = h.shape
        q = self.q_proj(h).view(bsz, total_nnz, self.n_heads, self.head_dim)
        k = self.k_proj(h).view(bsz, total_nnz, self.n_kv_heads, self.head_dim)
        v = self.v_proj(h).view(bsz, total_nnz, self.n_kv_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        q = _apply_rope_single(q.transpose(1, 2), cos, sin)
        k = _apply_rope_single(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        if detach_mask_flat is not None:
            m = detach_mask_flat.view(1, 1, -1, 1)
            k = torch.where(m, k.detach(), k)
            v = torch.where(m, v.detach(), v)

        repeat = self.n_heads // self.n_kv_heads
        k_exp = k.repeat_interleave(repeat, dim=1) if repeat > 1 else k
        v_exp = v.repeat_interleave(repeat, dim=1) if repeat > 1 else v

        chunks = []
        for b in range(cu_seqlens.numel() - 1):
            s0, s1 = int(cu_seqlens[b].item()), int(cu_seqlens[b + 1].item())
            out_b = F.scaled_dot_product_attention(
                q[:, :, s0:s1, :], k_exp[:, :, s0:s1, :], v_exp[:, :, s0:s1, :], is_causal=True
            )
            chunks.append(out_b.transpose(1, 2).reshape(1, s1 - s0, self.n_heads * self.head_dim))
        return self.o_proj(torch.cat(chunks, dim=1))


class _SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _DecoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = _RMSNorm(cfg.hidden_size)
        self.self_attn = _SelfAttn(
            cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, use_qk_norm=True
        )
        self.post_attention_layernorm = _RMSNorm(cfg.hidden_size)
        self.mlp = _SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, h, cos, sin, cu_seqlens, detach_mask_flat=None):
        h = h + self.self_attn(self.input_layernorm(h), cos, sin, cu_seqlens, detach_mask_flat=detach_mask_flat)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class _Backbone(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.rotary_emb = _RotaryEmb(cfg.head_dim)
        self.layers = nn.ModuleList([_DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = _RMSNorm(cfg.hidden_size)


class _MiniCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 32,
        intermediate_size: int = 64,
        num_hidden_layers: int = 2,
        num_attention_heads: int = 4,
        num_key_value_heads: int = 2,
    ):
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=hidden_size // num_attention_heads,
        )
        self.model = _Backbone(self.config)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def full_forward_reference(
        self,
        input_ids_rmpad: torch.Tensor,
        position_ids_rmpad: torch.Tensor,
        cu_seqlens: torch.Tensor,
        detach_mask_flat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Standard full forward; when ``detach_mask_flat`` is given, detaches those tokens at every layer."""
        h = self.model.embed_tokens(input_ids_rmpad)
        cos, sin = self.model.rotary_emb(h, position_ids_rmpad)

        def _mask_detach(t: torch.Tensor) -> torch.Tensor:
            if detach_mask_flat is None:
                return t
            m = detach_mask_flat.view(1, -1, 1)
            return torch.where(m, t.detach(), t)

        h = _mask_detach(h)
        for layer in self.model.layers:
            h = layer(h, cos, sin, cu_seqlens, detach_mask_flat=detach_mask_flat)
            h = _mask_detach(h)
        return self.lm_head(self.model.norm(h)).squeeze(0)


def _make_packed_micro_batch(
    include_explicit_tool_mask: bool = True,
    device: torch.device | str = "cpu",
    vocab_size: int = 64,
) -> TensorDict:
    """Create a 2-sample packed (NO_PADDING) multi-turn micro-batch."""
    g = torch.Generator().manual_seed(42)

    # Sample 0: prompt=5, response=13 (asst 3, tool 6, asst 4) -> total 18
    p0 = torch.randint(1, vocab_size, (5,), generator=g)
    r0 = torch.randint(1, vocab_size, (13,), generator=g)
    rm0 = torch.tensor([1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int64)
    tm0 = torch.cat([torch.zeros(5, dtype=torch.int64), (rm0 == 0).to(torch.int64)])

    # Sample 1: prompt=4, response=10 (asst 2, tool 5, asst 3) -> total 14
    p1 = torch.randint(1, vocab_size, (4,), generator=g)
    r1 = torch.randint(1, vocab_size, (10,), generator=g)
    rm1 = torch.tensor([1, 1, 0, 0, 0, 0, 0, 1, 1, 1], dtype=torch.int64)
    tm1 = torch.cat([torch.zeros(4, dtype=torch.int64), (rm1 == 0).to(torch.int64)])

    inp0 = torch.cat([p0, r0])
    inp1 = torch.cat([p1, r1])
    pos0 = torch.arange(inp0.numel(), dtype=torch.int64)
    pos1 = torch.arange(inp1.numel(), dtype=torch.int64)

    fields = {
        "prompts": torch.nested.as_nested_tensor([p0, p1], layout=torch.jagged).to(device),
        "responses": torch.nested.as_nested_tensor([r0, r1], layout=torch.jagged).to(device),
        "response_mask": torch.nested.as_nested_tensor([rm0, rm1], layout=torch.jagged).to(device),
        "input_ids": torch.nested.as_nested_tensor([inp0, inp1], layout=torch.jagged).to(device),
        "position_ids": torch.nested.as_nested_tensor([pos0, pos1], layout=torch.jagged).to(device),
    }
    if include_explicit_tool_mask:
        fields["tool_mask"] = torch.nested.as_nested_tensor([tm0, tm1], layout=torch.jagged).to(device)

    td = TensorDict(fields, batch_size=[2])
    tu.assign_non_tensor(td, pad_mode=DatasetPadMode.NO_PADDING, use_remove_padding=True, temperature=1.0)
    return td


# ---------------------------------------------------------------------------
# 1. Config Validation Tests
# ---------------------------------------------------------------------------


def test_token_split_config_validation():
    for mode in ("disabled", "tool_detached", "non_asst_detached"):
        cfg = TokenSplitConfig(mode=mode)
        assert cfg.mode == mode

    with pytest.raises(ValueError, match="token_split.mode"):
        TokenSplitConfig(mode="invalid_mode")

    with pytest.raises(ValueError, match="full_backprop_every_n_steps"):
        TokenSplitConfig(mode="tool_detached", full_backprop_every_n_steps=-1)

    with pytest.raises(ValueError, match="min_detach_ratio"):
        TokenSplitConfig(mode="tool_detached", min_detach_ratio=1.1)

    with pytest.raises(ValueError, match="min_detach_ratio"):
        TokenSplitConfig(mode="tool_detached", min_detach_ratio=-0.1)

    # FSDPEngineConfig rejects Ulysses SP > 1 with active token_split
    with pytest.raises(ValueError, match="ulysses_sequence_parallel_size == 1"):
        FSDPEngineConfig(ulysses_sequence_parallel_size=2, token_split=TokenSplitConfig(mode="tool_detached"))

    # Allowed when disabled
    cfg_ok = FSDPEngineConfig(ulysses_sequence_parallel_size=2, token_split=TokenSplitConfig(mode="disabled"))
    assert cfg_ok.token_split.mode == "disabled"


# ---------------------------------------------------------------------------
# 2. AgentLoopOutput & Padding Propagation Tests
# ---------------------------------------------------------------------------


def test_agent_loop_output_as_dict_builds_tool_mask():
    from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput

    out = AgentLoopOutput(
        prompt_ids=[10, 11, 12],
        response_ids=[20, 21, 30, 31, 32, 22],
        response_mask=[1, 1, 0, 0, 0, 1],
        metrics=AgentLoopMetrics(),
    )
    d = out.as_dict()
    assert "tool_mask" in d
    assert d["tool_mask"].tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 0]


def test_left_right_2_no_padding_propagates_tool_mask():
    # Batch of 2 with left-padded prompts (width 4) and right-padded responses (width 6)
    prompts = torch.tensor([[0, 0, 10, 11], [0, 12, 13, 14]], dtype=torch.int64)
    responses = torch.tensor([[20, 30, 31, 21, 0, 0], [22, 32, 23, 0, 0, 0]], dtype=torch.int64)
    attention_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1, 1, 1, 0, 0],
            [0, 1, 1, 1, 1, 1, 1, 0, 0, 0],
        ],
        dtype=torch.int64,
    )
    response_mask = torch.tensor([[1, 0, 0, 1, 0, 0], [1, 0, 1, 0, 0, 0]], dtype=torch.int64)
    tool_mask = torch.tensor(
        [
            [0, 0, 0, 0, 0, 1, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
        ],
        dtype=torch.int64,
    )
    input_ids = torch.cat([prompts, responses], dim=1)
    position_ids = torch.cumsum(attention_mask, dim=1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)

    td = TensorDict(
        {
            "prompts": prompts,
            "responses": responses,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "response_mask": response_mask,
            "tool_mask": tool_mask,
        },
        batch_size=[2],
    )
    nested = left_right_2_no_padding(td)
    assert nested["tool_mask"].is_nested
    t0, t1 = nested["tool_mask"].unbind()
    assert t0.tolist() == [0, 0, 0, 1, 1, 0]
    assert t1.tolist() == [0, 0, 0, 0, 1, 0]


# ---------------------------------------------------------------------------
# 3. Mask & Boundary Construction Tests
# ---------------------------------------------------------------------------


def test_ensure_pred_positions_active_boundary():
    # Positions: [P, P, A, A, T, T, T, A, A]
    asst_mask = torch.tensor([0, 0, 1, 1, 0, 0, 0, 1, 1], dtype=torch.bool)
    det_tool = torch.tensor([0, 0, 0, 0, 1, 1, 1, 0, 0], dtype=torch.bool)
    fixed = ensure_pred_positions_active(det_tool, asst_mask)
    # Position 6 is the last tool token predicting assistant token 7 -> must become active (False)
    assert fixed.tolist() == [False, False, False, False, True, True, False, False, False]

    # non_asst_detached: positions 1 (last prompt) and 6 (last tool) predict assistant tokens 2 and 7
    det_non_asst = ~asst_mask
    fixed_na = ensure_pred_positions_active(det_non_asst, asst_mask)
    assert fixed_na.tolist() == [True, False, False, False, True, True, False, False, False]


@pytest.mark.parametrize("include_explicit_tool_mask", [True, False])
def test_build_detach_mask_for_micro_batch(include_explicit_tool_mask: bool):
    mb = _make_packed_micro_batch(include_explicit_tool_mask=include_explicit_tool_mask)

    plan_td = build_detach_mask_for_micro_batch(mb, mode="tool_detached", keep_pred_boundary_active=True)
    # Sample 0: 6 tool tokens, last one predicts asst -> 5 detached; Sample 1: 5 tool tokens -> 4 detached
    assert plan_td.total_nnz == 32
    assert plan_td.total_det == 9
    assert plan_td.total_act == 23
    assert plan_td.act_idx.numel() + plan_td.det_idx.numel() == plan_td.total_nnz

    plan_na = build_detach_mask_for_micro_batch(mb, mode="non_asst_detached", keep_pred_boundary_active=True)
    # Prompt tokens (5 + 4 = 9) minus 2 boundary prompt tokens = 7 extra detached -> 9 + 7 = 16 detached
    assert plan_na.total_det == 16
    assert plan_na.total_act == 16


# ---------------------------------------------------------------------------
# 4. Numerical & Gradient Equivalence Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["tool_detached", "non_asst_detached"])
@pytest.mark.parametrize("use_gc", [False, True])
def test_token_split_forward_and_backward_equivalence(mode: str, use_gc: bool):
    torch.manual_seed(0)
    model_ts = _MiniCausalLM()
    model_ref = _MiniCausalLM()
    model_ref.load_state_dict(model_ts.state_dict())

    assert is_model_supported_for_token_split(model_ts)

    mb = _make_packed_micro_batch(include_explicit_tool_mask=True)
    plan = build_detach_mask_for_micro_batch(mb, mode=mode, keep_pred_boundary_active=True)

    input_ids_rmpad = mb["input_ids"].values().unsqueeze(0)
    position_ids_rmpad = mb["position_ids"].values().unsqueeze(0)
    cu_seqlens = mb["input_ids"].offsets()
    labels_full = torch.roll(input_ids_rmpad.squeeze(0), shifts=-1, dims=0)

    # --- Token-Split forward + scattered log_probs / entropy ---
    ts_out = run_token_split_lm_forward(
        module=model_ts,
        input_ids_rmpad=input_ids_rmpad,
        position_ids_rmpad=position_ids_rmpad,
        plan=plan,
        use_gradient_checkpointing=use_gc,
    )
    logits_act = ts_out.logits_act
    assert logits_act.shape == (plan.total_act, model_ts.config.vocab_size)

    lp_fn = (
        (lambda lg, lb: logprobs_from_logits(lg, lb, inplace_backward=False))
        if logits_act.is_cuda
        else logprobs_from_logits_v2
    )
    lp_act = lp_fn(logits_act, labels_full[plan.act_idx])
    ent_act = entropy_from_logits(logits_act)

    lp_full_ts = logits_act.new_zeros((plan.total_nnz,), dtype=lp_act.dtype).index_copy(0, plan.act_idx, lp_act)
    ent_full_ts = logits_act.new_zeros((plan.total_nnz,), dtype=ent_act.dtype).index_copy(0, plan.act_idx, ent_act)

    lp_nested_ts = torch.nested.nested_tensor_from_jagged(lp_full_ts, cu_seqlens)
    ent_nested_ts = torch.nested.nested_tensor_from_jagged(ent_full_ts, cu_seqlens)

    # --- Reference full forward with hook-equivalent hidden-state detachment ---
    logits_ref = model_ref.full_forward_reference(
        input_ids_rmpad=input_ids_rmpad,
        position_ids_rmpad=position_ids_rmpad,
        cu_seqlens=cu_seqlens,
        detach_mask_flat=plan.detach_mask_flat,
    )
    lp_full_ref = lp_fn(logits_ref, labels_full)
    ent_full_ref = entropy_from_logits(logits_ref)
    lp_nested_ref = torch.nested.nested_tensor_from_jagged(lp_full_ref, cu_seqlens)
    ent_nested_ref = torch.nested.nested_tensor_from_jagged(ent_full_ref, cu_seqlens)

    # 1. Exact forward logits match at all active positions
    torch.testing.assert_close(logits_act, logits_ref[plan.act_idx], atol=1e-5, rtol=1e-5)

    # 2. Exact log_probs and entropy match after veRL's no_padding_2_padding response slicing
    lp_resp_ts = no_padding_2_padding(lp_nested_ts, mb)
    lp_resp_ref = no_padding_2_padding(lp_nested_ref, mb)
    ent_resp_ts = no_padding_2_padding(ent_nested_ts, mb)
    ent_resp_ref = no_padding_2_padding(ent_nested_ref, mb)

    # Build padded response_mask to match no_padding_2_padding output shape
    resp_lens = mb["responses"].offsets().diff()
    max_resp = int(resp_lens.max().item())
    rm_padded = torch.nested.to_padded_tensor(mb["response_mask"], padding=0, output_size=(2, max_resp)).bool()

    torch.testing.assert_close(lp_resp_ts[rm_padded], lp_resp_ref[rm_padded], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ent_resp_ts[rm_padded], ent_resp_ref[rm_padded], atol=1e-5, rtol=1e-5)

    # 3. Backward gradient match against hook-detached reference
    loss_ts = -(lp_resp_ts[rm_padded].mean()) - 0.01 * ent_resp_ts[rm_padded].mean()
    loss_ref = -(lp_resp_ref[rm_padded].mean()) - 0.01 * ent_resp_ref[rm_padded].mean()
    loss_ts.backward()
    loss_ref.backward()

    for (name, p_ts), (_, p_ref) in zip(model_ts.named_parameters(), model_ref.named_parameters(), strict=True):
        assert p_ts.grad is not None, f"Missing grad for {name}"
        assert p_ref.grad is not None, f"Missing ref grad for {name}"
        torch.testing.assert_close(p_ts.grad, p_ref.grad, atol=1e-4, rtol=1e-4, msg=f"Grad mismatch on {name}")

    # 4. Module forwards cleanly restored
    assert "forward" not in model_ts.__dict__
    for layer in model_ts.model.layers:
        assert "forward" not in layer.__dict__


# ---------------------------------------------------------------------------
# 5. Calibration Scheduling & Guard Tests on FSDPEngineWithLMHead
# ---------------------------------------------------------------------------


def test_engine_should_use_token_split_guards_and_calibration():
    engine = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
    engine.module = _MiniCausalLM()
    engine.use_ulysses_sp = False
    engine.pad_to_length = False
    engine._token_split_fallback_logged = False
    engine.model_config = SimpleNamespace(enable_gradient_checkpointing=False)
    engine.engine_config = FSDPEngineConfig(
        token_split=TokenSplitConfig(mode="tool_detached", full_backprop_every_n_steps=4, min_detach_ratio=0.1)
    )

    mb = _make_packed_micro_batch(include_explicit_tool_mask=True)

    # Never active on forward_only (compute_log_prob / ref / eval)
    engine._current_token_split_step = 1
    assert engine._should_use_token_split(mb, forward_only=True) is False

    # Active on steps 1, 2, 3, 5; disabled on calibration steps 4, 8
    expected = {1: True, 2: True, 3: True, 4: False, 5: True, 8: False}
    for step, want in expected.items():
        engine._current_token_split_step = step
        assert engine._should_use_token_split(mb, forward_only=False) is want

    # Fallback when min_detach_ratio exceeds actual detach ratio
    engine._current_token_split_step = 1
    engine.engine_config = FSDPEngineConfig(
        token_split=TokenSplitConfig(mode="tool_detached", min_detach_ratio=0.95)
    )
    output_args = {
        "temperature_is_one": True,
        "temperature_rmpad": torch.ones(mb["input_ids"].values().shape[0]),
        "input_ids_rmpad_rolled": torch.roll(mb["input_ids"].values(), shifts=-1, dims=0),
    }
    model_output, plan = engine._forward_token_split(mb, output_args)
    assert model_output is None
    assert plan.detach_ratio < 0.95
