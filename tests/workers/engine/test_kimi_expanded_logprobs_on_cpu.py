# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026
# Licensed under the Apache License, Version 2.0.
"""Tensor-only reference cases; no model or checkpoint is instantiated."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from tensordict import TensorDict

from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor import torch_functional as verl_F
from verl.workers.engine.fsdp import transformer_impl as impl
from verl.workers.engine.fsdp.transformer_impl import (
    _kimi_expanded_next_token_labels,
    _pack_kimi_raw_token_values,
    _select_raw_token_logits,
)


def test_expanded_targets_preserve_raw_logprobs_and_gradients():
    # Multiple image spans, variable raw lengths, and an offset in row two.
    torch.manual_seed(13)
    indices = torch.tensor([[0, 3, 5, 8, 11], [2, 4, 7, 8, 9]])
    cu_seqlens = torch.tensor([0, 5, 8], dtype=torch.int64)
    raw_labels = torch.tensor([2, 3, 4, 5, 6, 1, 0, 2])
    raw_mask = torch.arange(5)[None, :] < cu_seqlens.diff()[:, None]
    reference_logits = torch.randn(2, 12, 7, dtype=torch.float64, requires_grad=True)
    expanded_logits = reference_logits.detach().clone().requires_grad_(True)

    selected = _select_raw_token_logits(reference_logits, indices)[raw_mask]
    reference = -F.cross_entropy(selected, raw_labels, reduction="none")
    labels, mapping, mask = _kimi_expanded_next_token_labels(expanded_logits, indices, raw_labels, cu_seqlens)
    expanded = -F.cross_entropy(expanded_logits.reshape(-1, 7), labels.reshape(-1), reduction="none")
    actual = _pack_kimi_raw_token_values(expanded.reshape(2, 12), mapping, mask, cu_seqlens)
    torch.testing.assert_close(actual.values(), reference)
    torch.testing.assert_close(actual.offsets(), cu_seqlens)

    # A response-only loss must not introduce gradients at discarded image rows.
    loss_mask = torch.tensor([0, 0, 0, 1, 1, 0, 1, 1], dtype=torch.float64)
    (reference * loss_mask).sum().backward()
    (actual.values() * loss_mask).sum().backward()
    torch.testing.assert_close(expanded_logits.grad, reference_logits.grad)


def test_expanded_scalar_alignment_preserves_padding_and_token_order():
    indices = torch.tensor([[0, 2, 4, 7], [1, 3, 5, 6]])
    cu_seqlens = torch.tensor([0, 4, 6], dtype=torch.int64)
    raw_mask = torch.arange(4)[None, :] < cu_seqlens.diff()[:, None]
    expanded_values = torch.arange(16, dtype=torch.float64).reshape(2, 8)
    actual = _pack_kimi_raw_token_values(expanded_values, indices, raw_mask, cu_seqlens)
    torch.testing.assert_close(actual.values(), torch.tensor([0, 2, 4, 7, 9, 11], dtype=torch.float64))
    torch.testing.assert_close(actual.offsets(), cu_seqlens)


@pytest.mark.parametrize("unit_temperature", [True, False])
def test_packed_outputs_match_legacy_with_multiple_documents_and_padding(monkeypatch, unit_temperature):
    torch.manual_seed(26)
    old = torch.randn(1, 15, 9, dtype=torch.float64, requires_grad=True)
    new = old.detach().clone().requires_grad_(True)
    indices = torch.tensor([[0, 2, 4, 6, 9, 11, 14]])
    labels = torch.tensor([1, 3, 5, 2, 4, 6, 0])
    temperatures = (
        torch.ones(7, dtype=torch.float64)
        if unit_temperature
        else torch.tensor([0.7, 0.7, 0.7, 1.3, 1.3, 1.3, 1.0], dtype=torch.float64)
    )
    selected = old[torch.arange(1)[:, None], indices].squeeze(0) / temperatures[:, None]
    expected = {
        "log_probs": impl.logprobs_from_logits(selected, labels, inplace_backward=False)[:-1],
        "entropy": verl_F.entropy_from_logits(selected)[:-1],
        "sum_pi_squared": verl_F.calculate_sum_pi_squared_from_logits(selected)[:-1],
    }
    inputs = torch.nested.nested_tensor([torch.tensor([7, 8, 4]), torch.tensor([1, 2, 3])], layout=torch.jagged)
    batch = TensorDict({"input_ids": inputs}, batch_size=[2])
    tu.assign_non_tensor(
        batch, use_remove_padding=True, use_fused_kernels=False, calculate_entropy=True, calculate_sum_pi_squared=True
    )
    engine = SimpleNamespace(
        engine_config=SimpleNamespace(entropy_checkpointing=False, entropy_from_logits_with_chunking=False),
        compute_entropy_from_logits=verl_F.entropy_from_logits,
        _gather_and_unpad_packed=lambda value, pad: value[:-pad] if pad else value,
    )
    args = dict(
        input_ids_rmpad_rolled=labels,
        temperature_rmpad=temperatures,
        temperature_is_one=unit_temperature,
        logits_to_input_indices=indices,
        pad_size=1,
    )

    def forbid_full_vocab_selection(*args, **kwargs):
        raise AssertionError("ordinary packed PPO must not select vocabulary-sized logits")

    monkeypatch.setattr(impl, "_select_raw_token_logits", forbid_full_vocab_selection)
    actual = impl.FSDPEngineWithLMHead._kimi_prepare_model_outputs(
        engine, SimpleNamespace(logits=new), args, batch, logits_processor_func=object()
    )
    for key in expected:
        torch.testing.assert_close(actual[key].values(), expected[key], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(actual[key].offsets(), inputs.offsets())
    mask = torch.tensor([0.0, 0.0, 1.0, 0.0, 1.0, 1.0], dtype=torch.float64)
    old_loss = sum(
        (expected[key] * mask).sum() * weight
        for key, weight in [("log_probs", 1.0), ("entropy", 0.1), ("sum_pi_squared", 0.3)]
    )
    new_loss = sum(
        (actual[key].values() * mask).sum() * weight
        for key, weight in [("log_probs", 1.0), ("entropy", 0.1), ("sum_pi_squared", 0.3)]
    )
    old_loss.backward()
    new_loss.backward()
    torch.testing.assert_close(new.grad, old.grad, rtol=1e-12, atol=1e-12)
