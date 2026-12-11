# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Actual controlled-view components: forced routes, gradients and recomputation."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


@pytest.fixture(scope="module")
def adapter(tmp_path_factory):
    source = Path(__file__).parents[2] / "verl/models/transformers/kimi_k31_r3.py"
    spec = importlib.util.spec_from_file_location("kimi_full_r3_native_adapter", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_gate(adapter):
    config = SimpleNamespace(
        num_experts_per_token=2,
        num_experts=4,
        routed_scaling_factor=1.0,
        moe_router_activation_func="sigmoid",
        num_expert_group=1,
        topk_group=1,
        moe_renormalize=True,
        hidden_size=8,
    )
    original = adapter.KimiMoEGate(config)
    with torch.no_grad():
        original.weight.copy_(torch.arange(32).reshape(4, 8) / 32)
        original.e_score_correction_bias.zero_()
    return adapter.KimiK31ReplayGate(original)


def test_exact_replay_values_keep_selected_score_gradients_and_padding(adapter):
    gate = make_gate(adapter)
    hidden = torch.linspace(-1, 1, 48).reshape(2, 3, 8).requires_grad_()
    ids = torch.tensor([[[3, 0], [2, 0], [3, 1]], [[2, 1], [0, 2], [3, 0]]])
    weights = torch.tensor([0.234, 0.766]).bfloat16().float().expand(2, 3, 2)
    mask = torch.ones(2, 3, dtype=torch.bool)
    mask[-1, -1] = False
    natural_ids, natural_weights = gate(hidden)
    actual_ids, actual_weights = gate(hidden, ids, weights, mask)
    torch.testing.assert_close(actual_ids[:-1], ids.reshape(-1, 2)[:-1])
    torch.testing.assert_close(actual_weights[:-1], weights.reshape(-1, 2)[:-1], rtol=0, atol=0)
    torch.testing.assert_close(actual_ids[-1], natural_ids[-1])
    torch.testing.assert_close(actual_weights[-1], natural_weights[-1])
    (actual_weights * torch.tensor([1.0, 2.0])).sum().backward()
    assert torch.isfinite(gate.weight.grad).all()
    assert gate.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="captured expert weights"):
        gate(hidden, ids)


class ZeroAttention(nn.Module):
    def forward(self, hidden_states, **kwargs):
        return hidden_states * 0


class RecordingExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, hidden, ids, weights):
        self.calls.append((ids.detach().clone(), weights.detach().clone()))
        return hidden * (weights * (ids + 1)).sum(-1, keepdim=True)


@pytest.mark.parametrize("attention_residual", [False, True])
def test_decoder_replays_its_layer_routes_during_backward_recomputation(adapter, attention_residual):
    gate = make_gate(adapter)
    experts = RecordingExperts()
    moe = nn.Module()
    moe.config = SimpleNamespace(num_shared_experts=None)
    moe.use_latent_moe = False
    moe.moe_hidden_size = 8
    moe.latent_moe_use_norm = False
    moe.gate = gate
    moe.experts = experts
    original = nn.Module()
    original.config = SimpleNamespace()
    original.hidden_size = 8
    original.layer_idx = 1
    original.is_linear_attn = False
    original.use_attn_residuals = attention_residual
    if attention_residual:
        original.attn_res_block_size = 2
        original.attn_res_fn = lambda prefix, blocks, projection, norm, epsilon: prefix + blocks.sum(dim=1)
        original.self_attention_res_proj = nn.Linear(8, 1, bias=False)
        original.mlp_res_proj = nn.Linear(8, 1, bias=False)
        original.self_attention_res_norm = adapter.KimiDecoderLayer.__init__.__globals__["KimiRMSNorm"](8)
        original.mlp_res_norm = adapter.KimiDecoderLayer.__init__.__globals__["KimiRMSNorm"](8)
    original.input_layernorm = nn.Identity()
    original.post_attention_layernorm = nn.Identity()
    original.self_attn = ZeroAttention()
    original.block_sparse_moe = moe
    layer = adapter.KimiK31ReplayDecoderLayer(original)
    ids = torch.tensor([[[[0, 1], [3, 0]], [[1, 2], [2, 0]], [[0, 2], [3, 1]]]])
    weights = torch.tensor([0.25, 0.75]).expand_as(ids).float()
    mask = torch.ones(1, 3, dtype=torch.bool)
    hidden = torch.linspace(-1, 1, 24).reshape(1, 3, 8).requires_grad_()
    kwargs = dict(routed_experts=ids, routed_expert_weights=weights, router_replay_mask=mask)
    if attention_residual:
        kwargs["block_residual"] = torch.zeros(3, 0, 8)
    raw_output = layer(hidden, **kwargs)
    output = raw_output[0] if attention_residual else raw_output
    output.square().sum().backward()
    expected_hidden_grad = hidden.grad.clone()
    expected_gate_grad = layer.block_sparse_moe.gate.weight.grad.clone()
    hidden.grad = None
    layer.zero_grad(set_to_none=True)
    raw_actual = checkpoint(layer, hidden, use_reentrant=False, **kwargs)
    actual = raw_actual[0] if attention_residual else raw_actual
    actual.square().sum().backward()
    torch.testing.assert_close(actual, output)
    torch.testing.assert_close(hidden.grad, expected_hidden_grad)
    torch.testing.assert_close(layer.block_sparse_moe.gate.weight.grad, expected_gate_grad)
    assert len(experts.calls) >= 2
    for actual_ids, actual_weights in experts.calls:
        torch.testing.assert_close(actual_ids, ids[:, :, 1].reshape(-1, 2))
        torch.testing.assert_close(actual_weights, weights[:, :, 1].reshape(-1, 2), rtol=0, atol=0)


@pytest.mark.parametrize("with_image", [False, True])
def test_multimodal_wrapper_forwards_routes_after_image_expansion(adapter, with_image):
    class Language(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(10, 8)
            self.lm_head = nn.Linear(8, 10, bias=False)
            self.seen = None

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def forward(self, inputs_embeds, **kwargs):
            self.seen = kwargs
            return SimpleNamespace(hidden_states=inputs_embeds, past_key_values=None, attentions=None)

    class Multimodal(adapter.KimiK31ReplayForConditionalGeneration):
        def __init__(self):
            nn.Module.__init__(self)
            self.config = SimpleNamespace(output_attentions=False, output_hidden_states=False, use_return_dict=True)
            self.vision_tower = nn.Identity()
            self.mm_projector = nn.Identity()
            self.language_model = Language()

        def _extract_image_features(self, pixel_values, grid_thws):
            return pixel_values

        def _merge_input_ids_with_image_features(self, features, embeddings, input_ids, attention_mask, labels):
            expanded = torch.cat((embeddings[:, :1], features[0].unsqueeze(0), embeddings[:, 2:]), dim=1)
            return expanded, torch.ones(expanded.shape[:2]), labels, torch.arange(expanded.shape[1]).unsqueeze(0)

    model = Multimodal()
    rows = 4 if with_image else 3
    routes = torch.zeros(1, rows - 1, 2, 2, dtype=torch.long)
    weights = torch.full_like(routes, 0.5, dtype=torch.float32)
    mask = torch.ones(1, rows - 1, dtype=torch.bool)
    kwargs = dict(
        input_ids=torch.tensor([[0, 1, 2]]),
        routed_experts=routes,
        routed_expert_weights=weights,
        router_replay_mask=mask,
        r3_full_model_rows=True,
    )
    if with_image:
        kwargs["pixel_values"] = [torch.ones(2, 8)]
    output = model(**kwargs)
    assert output.logits.shape == (1, rows, 10)
    seen = model.language_model.seen
    torch.testing.assert_close(seen["routed_experts"][:, :-1], routes)
    torch.testing.assert_close(seen["routed_expert_weights"][:, :-1], weights)
    assert seen["router_replay_mask"][:, :-1].all()
    assert not seen["router_replay_mask"][:, -1].any()
    kwargs["r3_full_model_rows"] = False
    with pytest.raises(ValueError, match="expanded multimodal model rows"):
        model(**kwargs)
    kwargs["r3_full_model_rows"] = True
    kwargs["routed_experts"] = routes[:, :-1]
    kwargs["routed_expert_weights"] = weights[:, :-1]
    kwargs["router_replay_mask"] = mask[:, :-1]
    with pytest.raises(ValueError, match="executed causal row count"):
        model(**kwargs)


def test_causal_routes_align_with_left_and_right_padding_without_replaying_uncomputed_token(adapter):
    routes = torch.arange(2 * 4 * 2 * 2).reshape(2, 4, 2, 2)
    weights = routes.float() / 64
    source_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
    model_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0]], dtype=torch.bool)
    ids, probs, replay = adapter._align_replay_to_model_rows(routes, weights, source_mask, model_mask)
    torch.testing.assert_close(replay, torch.tensor([[0, 0, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]], dtype=torch.bool))
    torch.testing.assert_close(ids[0, 2:5], routes[0, :3])
    torch.testing.assert_close(probs[0, 2:5], weights[0, :3])
    torch.testing.assert_close(ids[1, :4], routes[1, :4])
