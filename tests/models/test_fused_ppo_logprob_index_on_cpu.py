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
"""Unit tests for response-only vocabulary projection in fused PPO kernels (issue #8649)."""

from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from tensordict import TensorDict

from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import (
    compute_response_logprob_index,
    left_right_2_no_padding,
    no_padding_2_padding,
    response_from_nested,
)
from verl.workers.config import ActorConfig
from verl.workers.engine.fsdp.models.fused_kernel import fused_causal_lm_forward
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead, FSDPEngineWithValueHead
from verl.workers.engine.fused_lm_head import (
    LMHeadPostprocessSpec,
    fused_linear_cross_entropy_forward,
)
from verl.workers.utils.losses import ppo_loss, sft_loss

HIDDEN_SIZE = 16
VOCAB_SIZE = 64


def _make_nested_ppo_micro_batch(
    prompt_lens: list[int],
    response_lens: list[int],
    vocab_size: int = VOCAB_SIZE,
    calculate_entropy: bool = True,
) -> TensorDict:
    torch.manual_seed(123)
    bsz = len(prompt_lens)
    max_resp = max(max(response_lens), 1)
    prompts = [torch.randint(0, vocab_size, (plen,)) for plen in prompt_lens]
    responses = [torch.randint(0, vocab_size, (rlen,)) for rlen in response_lens]
    seqs = [torch.cat([p, r], dim=0) for p, r in zip(prompts, responses, strict=True)]
    positions = [torch.arange(s.numel()) for s in seqs]
    resp_masks = [torch.ones(rlen, dtype=torch.long) for rlen in response_lens]
    old_lps = [-torch.rand(rlen, dtype=torch.float32) for rlen in response_lens]
    advantages = [torch.randn(rlen, dtype=torch.float32) for rlen in response_lens]

    td = TensorDict(
        {
            "input_ids": torch.nested.as_nested_tensor(seqs, layout=torch.jagged),
            "position_ids": torch.nested.as_nested_tensor(positions, layout=torch.jagged),
            "prompts": torch.nested.as_nested_tensor(prompts, layout=torch.jagged),
            "responses": torch.nested.as_nested_tensor(responses, layout=torch.jagged),
            "response_mask": torch.nested.as_nested_tensor(resp_masks, layout=torch.jagged),
            "loss_mask": torch.nested.as_nested_tensor(resp_masks, layout=torch.jagged),
            "old_log_probs": torch.nested.as_nested_tensor(old_lps, layout=torch.jagged),
            "advantages": torch.nested.as_nested_tensor(advantages, layout=torch.jagged),
        },
        batch_size=[bsz],
    )
    tu.assign_non_tensor(
        td,
        use_remove_padding=True,
        use_fused_kernels=True,
        pad_mode=DatasetPadMode.NO_PADDING,
        temperature=1.0,
        calculate_entropy=calculate_entropy,
        dp_size=1,
        batch_num_tokens=max(sum(response_lens), 1),
        global_batch_size=bsz,
        max_response_len=max_resp,
    )
    return td


def _reference_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
    reduction: str = "none",
    dist_process_group=None,
    *,
    bias: torch.Tensor | None = None,
    softcap: float | None = None,
    impl_backend: str = "triton",
) -> tuple[torch.Tensor, torch.Tensor]:
    del reduction, dist_process_group, impl_backend
    logits = F.linear(
        hidden.to(torch.float32), weight.to(torch.float32), bias.to(torch.float32) if bias is not None else None
    )
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    logits = logits / float(temperature)
    log_probs_vocab = F.log_softmax(logits, dim=-1)
    probs = log_probs_vocab.exp()
    entropy = -(probs * log_probs_vocab).sum(dim=-1)
    if labels.ndim == hidden.ndim:
        selected = torch.gather(log_probs_vocab, dim=-1, index=labels.long())
    else:
        selected = torch.gather(log_probs_vocab, dim=-1, index=labels.long().unsqueeze(-1)).squeeze(-1)
    return selected, entropy


# ---------------------------------------------------------------------------
# 1. Index builder & NaN-canary verification
# ---------------------------------------------------------------------------


def test_compute_response_logprob_index_nested_and_nan_canary():
    prompt_lens = [13, 5, 29, 7]
    response_lens = [6, 11, 4, 9]
    td = _make_nested_ppo_micro_batch(prompt_lens, response_lens)

    idx = compute_response_logprob_index(td)
    assert idx is not None
    assert idx.dtype == torch.long

    expected = []
    cursor = 0
    for plen, rlen in zip(prompt_lens, response_lens, strict=True):
        seq_end = cursor + plen + rlen
        expected.extend(range(seq_end - rlen - 1, seq_end - 1))
        cursor = seq_end
    assert idx.tolist() == expected

    # Canary test: fill every non-indexed token with NaN and verify downstream
    # response extractors never read outside `idx`.
    total_nnz = td["input_ids"].values().numel()
    full_values = torch.randn(total_nnz, dtype=torch.float32)
    canary_values = torch.full((total_nnz,), float("nan"), dtype=torch.float32)
    canary_values[idx] = full_values[idx]

    offsets = td["input_ids"].offsets()
    full_nested = torch.nested.nested_tensor_from_jagged(full_values, offsets)
    canary_nested = torch.nested.nested_tensor_from_jagged(canary_values, offsets)

    padded_ref = no_padding_2_padding(full_nested, td)
    padded_canary = no_padding_2_padding(canary_nested, td)
    assert torch.isfinite(padded_canary).all()
    torch.testing.assert_close(padded_canary, padded_ref)

    nested_ref = response_from_nested(full_nested, td["response_mask"])
    nested_canary = response_from_nested(canary_nested, td["response_mask"])
    assert torch.isfinite(nested_canary.values()).all()
    torch.testing.assert_close(nested_canary.values(), nested_ref.values())


def test_compute_response_logprob_index_padded_prompts_responses():
    batch_size = 3
    max_prompt_len = 12
    max_resp_len = 8
    max_seq_len = max_prompt_len + max_resp_len
    prompt_lens = [7, 12, 4]
    resp_lens = [5, 3, 8]

    input_ids = torch.randint(1, VOCAB_SIZE, (batch_size, max_seq_len))
    attention_mask = torch.zeros(batch_size, max_seq_len, dtype=torch.long)
    response_mask = torch.zeros(batch_size, max_resp_len, dtype=torch.long)
    for i, (plen, rlen) in enumerate(zip(prompt_lens, resp_lens, strict=True)):
        attention_mask[i, max_prompt_len - plen : max_prompt_len] = 1
        attention_mask[i, max_prompt_len : max_prompt_len + rlen] = 1
        response_mask[i, :rlen] = 1

    td = TensorDict(
        {
            "input_ids": input_ids,
            "prompts": input_ids[:, :max_prompt_len],
            "responses": input_ids[:, max_prompt_len:],
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "position_ids": torch.arange(max_seq_len).unsqueeze(0).expand(batch_size, -1),
        },
        batch_size=[batch_size],
    )
    td_no_pad = left_right_2_no_padding(td)
    # Keep 2D padded prompts/responses + attention_mask to exercise the non-nested branch.
    td_no_pad["prompts"] = input_ids[:, :max_prompt_len]
    td_no_pad["responses"] = input_ids[:, max_prompt_len:]
    td_no_pad["attention_mask"] = attention_mask

    idx = compute_response_logprob_index(td_no_pad)
    assert idx is not None

    expected = []
    cursor = 0
    for plen, rlen in zip(prompt_lens, resp_lens, strict=True):
        seq_end = cursor + plen + rlen
        expected.extend(range(seq_end - rlen - 1, seq_end - 1))
        cursor = seq_end
    assert idx.tolist() == expected


def test_compute_response_logprob_index_edge_cases():
    # Mixed empty and non-empty responses
    td_mixed = _make_nested_ppo_micro_batch(prompt_lens=[6, 4, 5], response_lens=[3, 0, 2])
    idx_mixed = compute_response_logprob_index(td_mixed)
    assert idx_mixed is not None
    # Sample 0: len=9, [5,6,7]; Sample 1: len=4, []; Sample 2: start=13, len=7, end=20 -> [17,18]
    assert idx_mixed.tolist() == [5, 6, 7, 17, 18]

    # All-empty responses -> empty index tensor
    td_empty = _make_nested_ppo_micro_batch(prompt_lens=[5, 7], response_lens=[0, 0])
    idx_empty = compute_response_logprob_index(td_empty)
    assert idx_empty is not None
    assert idx_empty.numel() == 0

    # Zero-length prompt -> unsafe to index seq_end - resp_len - 1, must return None
    td_zero_prompt = _make_nested_ppo_micro_batch(prompt_lens=[0, 5], response_lens=[3, 2])
    assert compute_response_logprob_index(td_zero_prompt) is None

    # Missing prompts/responses -> None
    td_missing = _make_nested_ppo_micro_batch(prompt_lens=[4], response_lens=[2])
    td_missing.pop("prompts")
    assert compute_response_logprob_index(td_missing) is None


# ---------------------------------------------------------------------------
# 2. Unified fused LM-head routing, shape preservation, and gradients
# ---------------------------------------------------------------------------


class _FakeConfig:
    output_attentions = False
    output_hidden_states = False


class _FakeBaseOutput:
    def __init__(self, hidden: torch.Tensor):
        self._hidden = hidden
        self.hidden_states = None
        self.past_key_values = None
        self.attentions = None

    def __getitem__(self, idx):
        if idx == 0:
            return self._hidden
        raise IndexError(idx)


def _make_fake_lm(capture_model_kwargs: dict[str, Any] | None = None, *, bias: bool = False) -> torch.nn.Module:
    class FakeBaseModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE)

        def forward(self, input_ids=None, **kwargs):
            if capture_model_kwargs is not None:
                capture_model_kwargs.update(kwargs)
            return _FakeBaseOutput(self.embed(input_ids).to(torch.float32))

    class FakeLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _FakeConfig()
            self.model = FakeBaseModel()
            self.lm_head = torch.nn.Linear(HIDDEN_SIZE, VOCAB_SIZE, bias=bias)

    torch.manual_seed(7)
    return FakeLM()


def test_fused_causal_lm_forward_slices_response_tokens_and_does_not_leak_kwarg():
    total_nnz = 20
    input_ids = torch.randint(0, VOCAB_SIZE, (1, total_nnz))
    position_ids = torch.arange(total_nnz).unsqueeze(0)
    shift_labels = torch.arange(100, 100 + total_nnz, dtype=torch.long).unsqueeze(0)
    logprob_index = torch.tensor([3, 4, 5, 14, 15, 16, 17], dtype=torch.long)

    model_kwargs_seen: dict[str, Any] = {}
    captured: dict[str, Any] = {}
    model = _make_fake_lm(capture_model_kwargs=model_kwargs_seen)

    def fake_linear_ce(hidden_states, weight, labels, temperature, reduction, dist_pg, **kwargs):
        del weight, temperature, reduction, dist_pg, kwargs
        captured["hidden_shape"] = tuple(hidden_states.shape)
        captured["labels"] = labels.detach().clone()
        vals = (hidden_states.sum(dim=-1) * 0.0) + labels.to(torch.float32) + 0.5
        return vals, vals * 0.1

    with mock.patch("verl.workers.kernel.linear_cross_entropy.linear_cross_entropy", new=fake_linear_ce):
        out = fused_causal_lm_forward(
            model,
            input_ids=input_ids,
            position_ids=position_ids,
            shift_labels=shift_labels,
            logprob_index=logprob_index,
            temperature=1.0,
            return_dict=True,
        )

    assert "logprob_index" not in model_kwargs_seen, "logprob_index leaked into self.model **kwargs"
    assert captured["hidden_shape"] == (1, logprob_index.numel(), HIDDEN_SIZE)
    torch.testing.assert_close(captured["labels"], shift_labels.index_select(-1, logprob_index))

    assert out.log_probs.shape == (1, total_nnz)
    assert out.entropy.shape == (1, total_nnz)

    lp_flat = out.log_probs.squeeze(0)
    ent_flat = out.entropy.squeeze(0)
    torch.testing.assert_close(lp_flat[logprob_index], shift_labels[0, logprob_index].to(torch.float32) + 0.5)
    torch.testing.assert_close(ent_flat[logprob_index], (shift_labels[0, logprob_index].to(torch.float32) + 0.5) * 0.1)

    outside_mask = torch.ones(total_nnz, dtype=torch.bool)
    outside_mask[logprob_index] = False
    assert torch.all(lp_flat[outside_mask] == 0)
    assert torch.all(ent_flat[outside_mask] == 0)


def test_fused_lce_batched_1d_kernel_output_restores_batch_before_scatter():
    batch_size, seq_len = 2, 8
    hidden_states = torch.randn((batch_size, seq_len, HIDDEN_SIZE), requires_grad=True)
    weight = torch.randn((VOCAB_SIZE, HIDDEN_SIZE), requires_grad=True)
    shift_labels = torch.arange(10, 10 + batch_size * seq_len, dtype=torch.long).reshape(batch_size, seq_len)
    logprob_index = torch.tensor([1, 4], dtype=torch.long)

    captured: dict[str, Any] = {}

    def fake_flat_kernel(hidden, w, labels, temperature, reduction, dist_pg, **kwargs):
        del w, temperature, reduction, dist_pg, kwargs
        captured["hidden_shape"] = tuple(hidden.shape)
        vals = (hidden.sum(dim=-1).reshape(-1) * 0.0) + labels.reshape(-1).to(torch.float32) + 0.5
        return vals, vals * 0.1

    log_probs, topk_log_probs, entropy = fused_linear_cross_entropy_forward(
        hidden_states,
        weight,
        shift_labels,
        1.0,
        "triton",
        kernel_fn=fake_flat_kernel,
        logprob_index=logprob_index,
    )

    assert captured["hidden_shape"] == (batch_size, logprob_index.numel(), HIDDEN_SIZE)
    assert topk_log_probs is None
    assert log_probs.shape == (batch_size * seq_len,)
    assert entropy.shape == (batch_size * seq_len,)

    lp_2d = log_probs.reshape(batch_size, seq_len)
    ent_2d = entropy.reshape(batch_size, seq_len)
    expected_sel = shift_labels[:, logprob_index].to(torch.float32) + 0.5
    torch.testing.assert_close(lp_2d[:, logprob_index], expected_sel)
    torch.testing.assert_close(ent_2d[:, logprob_index], expected_sel * 0.1)

    outside_cols = [c for c in range(seq_len) if c not in (1, 4)]
    assert torch.all(lp_2d[:, outside_cols] == 0)
    assert torch.all(ent_2d[:, outside_cols] == 0)

    (log_probs.sum() + entropy.sum()).backward()
    assert hidden_states.grad is not None


def test_fused_lce_handles_empty_logprob_index_with_bias_and_topk():
    total_nnz = 12
    input_ids = torch.randint(0, VOCAB_SIZE, (1, total_nnz))
    position_ids = torch.arange(total_nnz).unsqueeze(0)
    shift_labels = torch.roll(input_ids, shifts=-1, dims=-1)
    topk_labels = torch.randint(0, VOCAB_SIZE, (1, total_nnz, 3))
    empty_index = torch.empty(0, dtype=torch.long)

    model = _make_fake_lm(bias=True)
    model.train()

    kernel_called = False

    def fail_if_called(*_args, **_kwargs):
        nonlocal kernel_called
        kernel_called = True
        raise AssertionError("Kernel should not be called when logprob_index is empty")

    with mock.patch("verl.workers.kernel.linear_cross_entropy.linear_cross_entropy", new=fail_if_called):
        out = fused_causal_lm_forward(
            model,
            input_ids=input_ids,
            position_ids=position_ids,
            shift_labels=shift_labels,
            topk_labels=topk_labels,
            logprob_index=empty_index,
            temperature=1.0,
            return_dict=True,
        )

    assert not kernel_called
    assert out.log_probs.shape == (1, total_nnz)
    assert out.topk_log_probs is not None and out.topk_log_probs.shape == (1, total_nnz, 3)
    assert out.entropy.shape == (1, total_nnz)
    assert torch.all(out.log_probs == 0)
    assert torch.all(out.topk_log_probs == 0)
    assert torch.all(out.entropy == 0)
    assert out.log_probs.requires_grad

    (out.log_probs.sum() + out.topk_log_probs.sum() + out.entropy.sum()).backward()
    assert model.model.embed.weight.grad is not None
    assert model.lm_head.weight.grad is not None
    assert model.lm_head.bias.grad is not None


def test_fused_lce_non_empty_logprob_index_with_topk_labels():
    batch_size, seq_len, topk = 2, 7, 4
    torch.manual_seed(19)
    hidden = torch.randn((batch_size, seq_len, HIDDEN_SIZE), requires_grad=True)
    weight = torch.randn((VOCAB_SIZE, HIDDEN_SIZE), requires_grad=True)
    target_labels = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len))
    topk_labels = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len, topk))
    logprob_index = torch.tensor([2, 5, 6], dtype=torch.long)

    ref_lp, ref_topk, ref_ent = fused_linear_cross_entropy_forward(
        hidden,
        weight,
        target_labels,
        1.1,
        "triton",
        topk_labels=topk_labels,
        kernel_fn=_reference_linear_cross_entropy,
        logprob_index=None,
    )
    opt_lp, opt_topk, opt_ent = fused_linear_cross_entropy_forward(
        hidden,
        weight,
        target_labels,
        1.1,
        "triton",
        topk_labels=topk_labels,
        kernel_fn=_reference_linear_cross_entropy,
        logprob_index=logprob_index,
    )

    assert opt_lp.shape == ref_lp.shape == (batch_size, seq_len)
    assert opt_topk is not None and ref_topk is not None and opt_topk.shape == (batch_size, seq_len, topk)
    assert opt_ent.shape == ref_ent.shape == (batch_size, seq_len)
    torch.testing.assert_close(opt_lp[:, logprob_index], ref_lp[:, logprob_index], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(opt_topk[:, logprob_index], ref_topk[:, logprob_index], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(opt_ent[:, logprob_index], ref_ent[:, logprob_index], atol=1e-6, rtol=1e-6)
    outside_cols = [c for c in range(seq_len) if c not in (2, 5, 6)]
    assert torch.all(opt_lp[:, outside_cols] == 0)
    assert torch.all(opt_topk[:, outside_cols] == 0)
    assert torch.all(opt_ent[:, outside_cols] == 0)


def test_fused_lce_flattened_1d_target_labels_forward_and_backward():
    batch_size, seq_len = 2, 7
    torch.manual_seed(23)
    hidden_ref = torch.randn((batch_size, seq_len, HIDDEN_SIZE), requires_grad=True)
    weight_ref = torch.randn((VOCAB_SIZE, HIDDEN_SIZE), requires_grad=True)
    hidden_opt = hidden_ref.detach().clone().requires_grad_(True)
    weight_opt = weight_ref.detach().clone().requires_grad_(True)
    target_labels_2d = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len))
    target_labels_flat = target_labels_2d.reshape(-1)
    logprob_index = torch.tensor([2, 5, 6], dtype=torch.long)

    def strict_triton_like_kernel(hidden, weight, labels, temperature, reduction, dist_pg, **kwargs):
        num_tokens = hidden.numel() // hidden.shape[-1]
        valid = labels.shape == hidden.shape[:-1] or (labels.ndim == 1 and labels.numel() == num_tokens)
        if not valid:
            raise ValueError(f"labels shape {tuple(labels.shape)} is incompatible with hidden {tuple(hidden.shape)}")
        lp, ent = _reference_linear_cross_entropy(
            hidden,
            weight,
            labels.reshape(hidden.shape[:-1]),
            temperature,
            reduction,
            dist_pg,
            **kwargs,
        )
        return lp.reshape(labels.shape), ent

    ref_lp, ref_topk, ref_ent = fused_linear_cross_entropy_forward(
        hidden_ref,
        weight_ref,
        target_labels_flat,
        1.0,
        "triton",
        kernel_fn=strict_triton_like_kernel,
        logprob_index=None,
    )
    opt_lp, opt_topk, opt_ent = fused_linear_cross_entropy_forward(
        hidden_opt,
        weight_opt,
        target_labels_flat,
        1.0,
        "triton",
        kernel_fn=strict_triton_like_kernel,
        logprob_index=logprob_index,
    )

    assert ref_topk is None and opt_topk is None
    assert opt_lp.shape == ref_lp.shape == (batch_size * seq_len,)
    assert opt_ent.shape == ref_ent.shape == (batch_size, seq_len)

    opt_lp_2d = opt_lp.reshape(batch_size, seq_len)
    ref_lp_2d = ref_lp.reshape(batch_size, seq_len)
    torch.testing.assert_close(opt_lp_2d[:, logprob_index], ref_lp_2d[:, logprob_index], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(opt_ent[:, logprob_index], ref_ent[:, logprob_index], atol=1e-6, rtol=1e-6)
    outside_cols = [c for c in range(seq_len) if c not in (2, 5, 6)]
    assert torch.all(opt_lp_2d[:, outside_cols] == 0)
    assert torch.all(opt_ent[:, outside_cols] == 0)

    weights = torch.randn((batch_size, logprob_index.numel()))
    (ref_lp_2d[:, logprob_index] * weights).sum().backward()
    (opt_lp_2d[:, logprob_index] * weights).sum().backward()
    torch.testing.assert_close(hidden_opt.grad, hidden_ref.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(weight_opt.grad, weight_ref.grad, atol=1e-6, rtol=1e-6)

    # Direct fused_causal_lm_forward caller passing flattened 1D shift_labels with batched input_ids.
    model = _make_fake_lm()
    input_ids = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len))
    with mock.patch("verl.workers.kernel.linear_cross_entropy.linear_cross_entropy", new=strict_triton_like_kernel):
        out = fused_causal_lm_forward(
            model,
            input_ids=input_ids,
            shift_labels=target_labels_flat,
            logprob_index=logprob_index,
            temperature=1.0,
            return_dict=True,
        )
    assert out.log_probs.shape == (batch_size * seq_len,)
    assert out.entropy.shape == (batch_size, seq_len)


@pytest.mark.parametrize(
    "hidden_shape,label_k",
    [
        ((2, 7, HIDDEN_SIZE), 1),
        ((7, HIDDEN_SIZE), 1),
        ((2, 7, HIDDEN_SIZE), 3),
    ],
)
def test_fused_lce_trailing_label_axis_forward_and_backward(hidden_shape, label_k):
    torch.manual_seed(29)
    hidden_ref = torch.randn(hidden_shape, requires_grad=True)
    weight_ref = torch.randn((VOCAB_SIZE, HIDDEN_SIZE), requires_grad=True)
    hidden_opt = hidden_ref.detach().clone().requires_grad_(True)
    weight_opt = weight_ref.detach().clone().requires_grad_(True)
    token_shape = hidden_shape[:-1]
    seq_len = hidden_shape[-2]
    target_labels = torch.randint(0, VOCAB_SIZE, (*token_shape, label_k))
    logprob_index = torch.tensor([2, 5, 6], dtype=torch.long)

    def strict_triton_like_kernel(hidden, weight, labels, temperature, reduction, dist_pg, **kwargs):
        num_tokens = hidden.numel() // hidden.shape[-1]
        valid = (
            labels.shape == hidden.shape[:-1]
            or (labels.ndim == hidden.ndim and labels.shape[:-1] == hidden.shape[:-1])
            or (labels.ndim == 1 and labels.numel() == num_tokens)
        )
        if not valid:
            raise ValueError(f"labels shape {tuple(labels.shape)} is incompatible with hidden {tuple(hidden.shape)}")
        lp, ent = _reference_linear_cross_entropy(
            hidden,
            weight,
            labels,
            temperature,
            reduction,
            dist_pg,
            **kwargs,
        )
        return lp.reshape(labels.shape), ent

    ref_lp, ref_topk, ref_ent = fused_linear_cross_entropy_forward(
        hidden_ref,
        weight_ref,
        target_labels,
        1.0,
        "triton",
        kernel_fn=strict_triton_like_kernel,
        logprob_index=None,
    )
    opt_lp, opt_topk, opt_ent = fused_linear_cross_entropy_forward(
        hidden_opt,
        weight_opt,
        target_labels,
        1.0,
        "triton",
        kernel_fn=strict_triton_like_kernel,
        logprob_index=logprob_index,
    )

    assert ref_topk is None and opt_topk is None
    assert opt_lp.shape == ref_lp.shape == (*token_shape, label_k)
    assert opt_ent.shape == ref_ent.shape == token_shape

    torch.testing.assert_close(
        opt_lp.index_select(-2, logprob_index),
        ref_lp.index_select(-2, logprob_index),
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(
        opt_ent.index_select(-1, logprob_index),
        ref_ent.index_select(-1, logprob_index),
        atol=1e-6,
        rtol=1e-6,
    )
    outside_cols = torch.tensor([c for c in range(seq_len) if c not in (2, 5, 6)], dtype=torch.long)
    assert torch.all(opt_lp.index_select(-2, outside_cols) == 0)
    assert torch.all(opt_ent.index_select(-1, outside_cols) == 0)

    weights = torch.randn((*token_shape[:-1], logprob_index.numel(), label_k))
    (ref_lp.index_select(-2, logprob_index) * weights).sum().backward()
    (opt_lp.index_select(-2, logprob_index) * weights).sum().backward()
    torch.testing.assert_close(hidden_opt.grad, hidden_ref.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(weight_opt.grad, weight_ref.grad, atol=1e-6, rtol=1e-6)

    # Direct fused_causal_lm_forward caller with trailing singleton shift_labels (B, S, 1).
    if len(hidden_shape) == 3 and label_k == 1:
        model = _make_fake_lm()
        input_ids = torch.randint(0, VOCAB_SIZE, token_shape)
        with mock.patch("verl.workers.kernel.linear_cross_entropy.linear_cross_entropy", new=strict_triton_like_kernel):
            out = fused_causal_lm_forward(
                model,
                input_ids=input_ids,
                shift_labels=target_labels,
                logprob_index=logprob_index,
                temperature=1.0,
                return_dict=True,
            )
        assert out.log_probs.shape == (*token_shape, 1)
        assert out.entropy.shape == token_shape


@pytest.mark.parametrize(
    "raw_index,expected_unique",
    [
        ([1, 1], [1]),
        ([5, 1, 5, 2, 1], [1, 2, 5]),
        ([6, -1, 2, -5], [2, 6]),
    ],
)
def test_fused_lce_deduplicates_repeated_logprob_index_gradients(raw_index, expected_unique):
    batch_size, seq_len = 2, 7
    torch.manual_seed(31)
    hidden_ref = torch.randn((batch_size, seq_len, HIDDEN_SIZE), requires_grad=True)
    weight_ref = torch.randn((VOCAB_SIZE, HIDDEN_SIZE), requires_grad=True)
    hidden_dup = hidden_ref.detach().clone().requires_grad_(True)
    weight_dup = weight_ref.detach().clone().requires_grad_(True)
    target_labels = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len))

    unique_index = torch.tensor(expected_unique, dtype=torch.long)
    dup_index = torch.tensor(raw_index, dtype=torch.long)

    ref_lp, _, ref_ent = fused_linear_cross_entropy_forward(
        hidden_ref,
        weight_ref,
        target_labels,
        1.0,
        "triton",
        kernel_fn=_reference_linear_cross_entropy,
        logprob_index=unique_index,
    )
    dup_lp, _, dup_ent = fused_linear_cross_entropy_forward(
        hidden_dup,
        weight_dup,
        target_labels,
        1.0,
        "triton",
        kernel_fn=_reference_linear_cross_entropy,
        logprob_index=dup_index,
    )

    torch.testing.assert_close(dup_lp, ref_lp, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dup_ent, ref_ent, atol=1e-6, rtol=1e-6)

    weights = torch.randn((batch_size, seq_len))
    (ref_lp * weights + 0.1 * ref_ent * weights).sum().backward()
    (dup_lp * weights + 0.1 * dup_ent * weights).sum().backward()
    torch.testing.assert_close(hidden_dup.grad, hidden_ref.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(weight_dup.grad, weight_ref.grad, atol=1e-6, rtol=1e-6)

    with pytest.raises(ValueError, match="1D"):
        fused_linear_cross_entropy_forward(
            hidden_ref.detach(),
            weight_ref.detach(),
            target_labels,
            1.0,
            "triton",
            kernel_fn=_reference_linear_cross_entropy,
            logprob_index=torch.tensor([[1, 2]], dtype=torch.long),
        )


@pytest.mark.parametrize("with_bias", [False, True])
def test_fused_ppo_forward_backward_numerical_equivalence(with_bias):
    prompt_lens = [11, 7, 15]
    response_lens = [5, 8, 4]
    td = _make_nested_ppo_micro_batch(prompt_lens, response_lens, calculate_entropy=True)
    idx = compute_response_logprob_index(td)
    assert idx is not None

    input_ids_rmpad = td["input_ids"].values().unsqueeze(0)
    position_ids_rmpad = td["position_ids"].values().unsqueeze(0)
    rolled_labels = torch.cat([torch.roll(seq, shifts=-1, dims=0) for seq in td["input_ids"].unbind()]).unsqueeze(0)
    offsets = td["input_ids"].offsets()
    actor_cfg = ActorConfig(strategy="fsdp2", rollout_n=1, ppo_micro_batch_size_per_gpu=3, entropy_coeff=0.02)
    head_spec = LMHeadPostprocessSpec(softcap=30.0) if with_bias else None

    def run_pass(logprob_index):
        model = _make_fake_lm(bias=with_bias)
        model._verl_lm_head_spec = head_spec
        model.train()
        with mock.patch(
            "verl.workers.kernel.linear_cross_entropy.linear_cross_entropy",
            new=_reference_linear_cross_entropy,
        ):
            out = fused_causal_lm_forward(
                model,
                input_ids=input_ids_rmpad,
                position_ids=position_ids_rmpad,
                shift_labels=rolled_labels,
                logprob_index=logprob_index,
                temperature=1.2,
                return_dict=True,
            )
        model_output = {
            "log_probs": torch.nested.nested_tensor_from_jagged(out.log_probs.squeeze(0), offsets),
            "entropy": torch.nested.nested_tensor_from_jagged(out.entropy.squeeze(0), offsets),
        }
        loss, _ = ppo_loss(config=actor_cfg, model_output=model_output, data=td, dp_group=None)
        loss.backward()
        return (
            loss.detach(),
            no_padding_2_padding(model_output["log_probs"], td).detach(),
            no_padding_2_padding(model_output["entropy"], td).detach(),
            model.model.embed.weight.grad.detach().clone(),
            model.lm_head.weight.grad.detach().clone(),
            model.lm_head.bias.grad.detach().clone() if with_bias else None,
        )

    loss_ref, lp_ref, ent_ref, dembed_ref, dhead_ref, dbias_ref = run_pass(logprob_index=None)
    loss_opt, lp_opt, ent_opt, dembed_opt, dhead_opt, dbias_opt = run_pass(logprob_index=idx)

    torch.testing.assert_close(loss_opt, loss_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(lp_opt, lp_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ent_opt, ent_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dembed_opt, dembed_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dhead_opt, dhead_ref, atol=1e-6, rtol=1e-6)
    if with_bias:
        torch.testing.assert_close(dbias_opt, dbias_ref, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 3. FSDPEngineWithLMHead & FSDPEngineWithValueHead safety-gate tests
# ---------------------------------------------------------------------------


def _make_test_fsdp_engine(
    module: torch.nn.Module,
    engine_cls=FSDPEngineWithLMHead,
    use_ulysses_sp: bool = False,
    pad_to_length: bool = False,
):
    engine = engine_cls.__new__(engine_cls)
    engine.module = module
    engine.pad_to_length = pad_to_length
    engine.use_ulysses_sp = use_ulysses_sp
    engine.ulysses_sequence_parallel_size = 2 if use_ulysses_sp else 1
    engine._autocast_dtype = torch.float32
    engine.engine_config = SimpleNamespace(
        batch_invariant=False,
        entropy_checkpointing=False,
        entropy_from_logits_with_chunking=False,
    )
    engine.get_data_parallel_group = lambda: None
    engine._get_packed_pad_size = lambda _n: 0
    engine._gather_and_unpad_packed = lambda x, pad_size: x[: x.shape[0] - pad_size] if pad_size else x
    return engine


class _RecordingPatchedModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.last_kwargs: dict[str, Any] = {}

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask=None,
        position_ids=None,
        shift_labels=None,
        logprob_index=None,
        **kwargs,
    ):
        self.last_kwargs = {
            "shift_labels": shift_labels,
            "logprob_index": logprob_index,
            **kwargs,
        }
        seq_len = input_ids.shape[-1]
        z = torch.zeros((1, seq_len), dtype=torch.float32, requires_grad=True)
        return SimpleNamespace(log_probs=z, entropy=z.clone(), logits=torch.zeros((1, seq_len, 1), requires_grad=True))


class _RecordingGenericKwargsModule(torch.nn.Module):
    """Simulates a non-patched or VeOmni module whose forward only has **kwargs."""

    def __init__(self):
        super().__init__()
        self.last_kwargs: dict[str, Any] = {}

    def forward(self, input_ids: torch.LongTensor, **kwargs):
        self.last_kwargs = dict(kwargs)
        seq_len = input_ids.shape[-1]
        z = torch.zeros((1, seq_len), dtype=torch.float32, requires_grad=True)
        return SimpleNamespace(log_probs=z, entropy=z.clone())


def test_fsdp_engine_enables_logprob_index_for_ppo_and_logprob_inference(monkeypatch):
    monkeypatch.setattr("verl.workers.engine.fsdp.transformer_impl.get_device_id", lambda: "cpu")
    monkeypatch.setattr("verl.workers.engine.fsdp.transformer_impl.get_device_name", lambda: "cpu")

    base_mod = _RecordingPatchedModule()

    # Wrap inside FSDP1-style + PEFT-style shells to test _supports_logprob_index unwrapping
    class _PeftShell(torch.nn.Module):
        def get_base_model(self):
            return base_mod

        def forward(self, *args, **kwargs):
            return base_mod(*args, **kwargs)

    class _FsdpShell(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._fsdp_wrapped_module = _PeftShell()

        def forward(self, *args, **kwargs):
            return self._fsdp_wrapped_module(*args, **kwargs)

    engine = _make_test_fsdp_engine(_FsdpShell())
    td = _make_nested_ppo_micro_batch(prompt_lens=[8, 6], response_lens=[3, 4])
    expected_idx = compute_response_logprob_index(td)

    actor_cfg = ActorConfig(strategy="fsdp2", rollout_n=1, ppo_micro_batch_size_per_gpu=2)
    ppo_loss_fn = partial(ppo_loss, config=actor_cfg)

    engine.forward_step(micro_batch=td, loss_function=ppo_loss_fn, forward_only=False)
    assert base_mod.last_kwargs["logprob_index"] is not None
    torch.testing.assert_close(base_mod.last_kwargs["logprob_index"], expected_idx)

    # Forward-only log-prob / ref-log-prob inference (loss_function=None, forward_only=True)
    base_mod.last_kwargs.clear()
    engine.forward_step(micro_batch=td, loss_function=None, forward_only=True)
    assert base_mod.last_kwargs["logprob_index"] is not None
    torch.testing.assert_close(base_mod.last_kwargs["logprob_index"], expected_idx)


@pytest.mark.parametrize(
    "gate_case",
    [
        "sft_loss",
        "distillation_use_topk",
        "distillation_only",
        "score_centering",
        "return_model_output",
        "ulysses_sp",
        "sp_size_gt_1",
        "pad_to_length",
        "no_fused_kernels",
        "generic_kwargs_model",
        "value_head_engine",
    ],
)
def test_fsdp_engine_disables_logprob_index_when_unsafe(monkeypatch, gate_case):
    monkeypatch.setattr("verl.workers.engine.fsdp.transformer_impl.get_device_id", lambda: "cpu")
    monkeypatch.setattr("verl.workers.engine.fsdp.transformer_impl.get_device_name", lambda: "cpu")

    td = _make_nested_ppo_micro_batch(prompt_lens=[6, 5], response_lens=[3, 2])
    actor_cfg = ActorConfig(strategy="fsdp2", rollout_n=1, ppo_micro_batch_size_per_gpu=2)
    loss_fn: Any = partial(ppo_loss, config=actor_cfg)
    forward_only = False

    if gate_case == "generic_kwargs_model":
        mod: torch.nn.Module = _RecordingGenericKwargsModule()
    else:
        mod = _RecordingPatchedModule()

    engine_cls = FSDPEngineWithValueHead if gate_case == "value_head_engine" else FSDPEngineWithLMHead
    engine = _make_test_fsdp_engine(
        mod,
        engine_cls=engine_cls,
        use_ulysses_sp=(gate_case == "ulysses_sp"),
        pad_to_length=(gate_case == "pad_to_length"),
    )

    if gate_case == "sft_loss":
        loss_fn = partial(sft_loss, config=SimpleNamespace())
        forward_only = True
    elif gate_case == "distillation_use_topk":
        tu.assign_non_tensor(td, distillation_use_topk=True)
    elif gate_case == "distillation_only":
        tu.assign_non_tensor(td, distillation_only=True)
    elif gate_case == "score_centering":
        tu.assign_non_tensor(td, score_centering=True)
    elif gate_case == "return_model_output":
        tu.assign_non_tensor(td, return_model_output=True)
    elif gate_case == "sp_size_gt_1":
        tu.assign_non_tensor(td, sp_size=2)
    elif gate_case == "no_fused_kernels":
        tu.assign_non_tensor(td, use_fused_kernels=False)
    elif gate_case == "value_head_engine":
        loss_fn = None
        forward_only = True

    idx = engine._maybe_build_response_logprob_index(micro_batch=td, loss_function=loss_fn, forward_only=forward_only)
    assert idx is None

    if gate_case in ("return_model_output", "generic_kwargs_model", "value_head_engine"):
        engine.forward_step(micro_batch=td, loss_function=loss_fn, forward_only=forward_only)
        assert mod.last_kwargs.get("logprob_index") is None
