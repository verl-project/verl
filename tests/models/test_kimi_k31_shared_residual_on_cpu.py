# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Shared Kimi residual history: block boundaries, gradients and retained storage."""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import PretrainedConfig


@pytest.fixture(scope="module")
def adapter():
    source = Path(__file__).parents[2] / "verl/models/transformers/kimi_k31_r3.py"
    spec = importlib.util.spec_from_file_location("kimi_shared_residual_adapter", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def attention_residual(prefix, history, projection, norm, epsilon):
    values = torch.cat((history, prefix.unsqueeze(1)), dim=1)
    normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + epsilon)
    scores = torch.nn.functional.linear(normalized * norm, projection).squeeze(-1)
    return (scores.softmax(dim=1).unsqueeze(-1) * values).sum(dim=1)


class ToyAttention(nn.Linear):
    def forward(self, hidden_states, **kwargs):
        return super().forward(hidden_states)


class ToyNorm(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.variance_epsilon = 1e-5

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.variance_epsilon) * self.weight


def make_original(layers, shared):
    root = nn.Module()
    root.config = PretrainedConfig(share_attention_residuals=shared)
    root.padding_idx = 0
    root.vocab_size = 16
    root.use_attn_residuals = True
    root.attn_res_fn = attention_residual
    root._use_flash_attention_2 = False
    root.gradient_checkpointing = False
    root.layers = nn.ModuleList()
    root.output_attn_res_proj = nn.Linear(8, 1, bias=False)
    root.output_attn_res_norm = ToyNorm(8)
    for i in range(layers):
        layer = nn.Module()
        layer.config = root.config
        layer.hidden_size = 8
        layer.layer_idx = i
        layer.is_linear_attn = False
        layer.use_attn_residuals = True
        layer.attn_res_block_size = 12
        layer.attn_res_fn = attention_residual
        layer.self_attention_res_proj = nn.Linear(8, 1, bias=False)
        layer.mlp_res_proj = nn.Linear(8, 1, bias=False)
        layer.self_attention_res_norm = ToyNorm(8)
        layer.mlp_res_norm = ToyNorm(8)
        layer.input_layernorm = ToyNorm(8)
        layer.post_attention_layernorm = ToyNorm(8)
        layer.self_attn = ToyAttention(8, 8, bias=False)
        layer.mlp = nn.Sequential(nn.Linear(8, 12), nn.Tanh(), nn.Linear(12, 8))
        root.layers.append(layer)
    return root.double()


def key(t):
    storage = t.untyped_storage()
    return storage.data_ptr(), storage.nbytes()


def run(root, x, recompute):
    history = x.new_empty((x.shape[1], 0, x.shape[2]))
    versions = []
    entries = set()
    for layer in root.layers:
        entries.add(key(x))
        if recompute:
            x, history = checkpoint(layer, x, block_residual=history, use_reentrant=False)
        else:
            x, history = layer(x, block_residual=history)
        versions.append(history)
    return root._apply_output_attn_res(x, history), versions, entries


@pytest.mark.parametrize("layers", [4, 26, 93])
@pytest.mark.parametrize("recompute", [False, True])
def test_output_and_all_gradients_match_across_block_boundaries(adapter, layers, recompute):
    torch.manual_seed(438)
    legacy = adapter.KimiK31ReplayModel(make_original(layers, False))
    shared = adapter.KimiK31ReplayModel(make_original(layers, True))
    shared.load_state_dict(legacy.state_dict(), strict=True)
    x = torch.randn(1, 5, 8, dtype=torch.float64, requires_grad=True)
    other_x = x.detach().clone().requires_grad_()
    expected, old_versions, _ = run(legacy, x, recompute)
    actual, versions, entries = run(shared, other_x, recompute)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    expected.square().mean().backward()
    actual.square().mean().backward()
    torch.testing.assert_close(other_x.grad, x.grad, rtol=1e-8, atol=1e-10)
    old_parameters = dict(legacy.named_parameters())
    for name, parameter in shared.named_parameters():
        old = old_parameters[name]
        assert (parameter.grad is None) == (old.grad is None), name
        if old.grad is not None:
            torch.testing.assert_close(parameter.grad, old.grad, rtol=1e-8, atol=1e-10, msg=name)
    assert [len(v) for v in versions] == [i // 12 + 1 for i in range(layers)]
    # Each tuple is an immutable prefix, and previously created states are reused.
    for earlier, later in zip(versions, versions[1:], strict=False):
        assert all(a is b for a, b in zip(earlier, later, strict=False))
    chunks = (layers + 11) // 12
    old_storages = {key(v) for v in old_versions}
    new_storages = {key(t) for v in versions for t in v}
    one_state_bytes = 5 * 8 * 8  # T * H * float64 bytes
    assert sum(size for _, size in old_storages) == chunks * (chunks + 1) // 2 * one_state_bytes
    assert sum(size for _, size in new_storages) == chunks * one_state_bytes
    # New residual views alias existing layer checkpoint inputs: no new backing allocation.
    assert new_storages <= entries
    if layers == 93:
        assert len(old_storages) == 8
        assert len(new_storages) == 8
        assert sum(size for _, size in old_storages) == 36 * one_state_bytes


def test_final_fusion_recomputes_packed_history_and_preserves_first_state_gradient(adapter):
    torch.manual_seed(39)
    model = adapter.KimiK31ReplayModel(make_original(1, True))
    prefix = torch.randn(1, 5, 8, dtype=torch.float64, requires_grad=True)
    history = tuple(torch.randn(5, 8, dtype=torch.float64, requires_grad=True) for _ in range(8))
    saved_shapes = []

    def pack(t):
        saved_shapes.append(tuple(t.shape))
        return t.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        actual = model._apply_output_attn_res(prefix, history)
    expected = attention_residual(
        prefix.view(-1, 8),
        torch.stack(history, dim=1),
        model.output_attn_res_proj.weight,
        model.output_attn_res_norm.weight,
        1e-5,
    ).view_as(prefix)
    torch.testing.assert_close(actual, expected)
    assert (5, 8, 8) not in saved_shapes  # Packed history is not a checkpoint input.
    actual.square().mean().backward()
    assert history[0].grad is not None and history[0].grad.abs().sum() > 0
    with torch.no_grad():
        torch.testing.assert_close(model._apply_output_attn_res(prefix, history), expected)


def test_wrapper_keeps_parameter_objects_and_state_dict_keys(adapter):
    original = make_original(26, True)
    before = {name: id(p) for name, p in original.named_parameters()}
    keys = set(original.state_dict())
    wrapped = adapter.KimiK31ReplayModel(original)
    assert {name: id(p) for name, p in wrapped.named_parameters()} == before
    assert set(wrapped.state_dict()) == keys
