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
"""Regression tests: which layers an MXFP8 rollout keeps in BF16.

Both contracts below are the trainer-side exporter's default ignore list, which the
rollout's compressed-tensors config carries as well; a preset or a user ``ignore``
list adds to it and cannot remove it. Both failures were silent on 2xB200:

- Quantizing ``lm_head`` makes the rollout logits ``nan`` (Qwen3-8B / gsm8k: reward
  0.0 for all 20 steps, every ``rollout_corr/*`` metric ``nan``, exit code 0).
- vLLM 0.24's ModelOpt MXFP8 config matched the router exclusion ``mlp.gate`` as a
  prefix of ``mlp.gate_up_proj``, so the dense MLPs were served in BF16 while training
  ran them in FP8 (56 of 311 parameters of Qwen3-1.7B).
"""

import importlib.util

import pytest
import torch

from verl.workers.qat.compressed_tensors import DEFAULT_IGNORE, _matches

requires_ct = pytest.mark.skipif(
    importlib.util.find_spec("compressed_tensors") is None, reason="compressed-tensors is not installed"
)


@pytest.mark.parametrize(
    "module", ["lm_head", "model.embed_tokens", "model.language_model.lm_head", "model.language_model.embed_tokens"]
)
def test_default_ignore_keeps_lm_head_and_the_embedding(module):
    assert _matches(module, DEFAULT_IGNORE)


def test_default_ignore_keeps_routers_but_not_gate_up_proj():
    # The router (mlp.gate) and the shared-expert gate stay in BF16; the gated MLP projections do not.
    assert _matches("model.layers.0.mlp.gate", DEFAULT_IGNORE)
    assert _matches("model.layers.0.mlp.shared_expert_gate", DEFAULT_IGNORE)
    assert not _matches("model.layers.0.mlp.gate_up_proj", DEFAULT_IGNORE)
    assert not _matches("model.layers.0.mlp.gate_proj", DEFAULT_IGNORE)
    assert not _matches("model.layers.0.mlp.shared_expert.gate_proj", DEFAULT_IGNORE)


@pytest.mark.parametrize("prefix", ["model.layers.1", "model.language_model.layers.1"])
def test_default_ignore_keeps_block_sparse_moe_routers(prefix):
    # Mixtral, MiniMax and Kimi-Linear name the router ``block_sparse_moe.gate``; vLLM builds it with
    # ``GateLinear`` and no quant config, so it must stay in BF16 like ``mlp.gate``.
    assert _matches(f"{prefix}.block_sparse_moe.gate", DEFAULT_IGNORE)
    assert not _matches(f"{prefix}.block_sparse_moe.experts.0.w1", DEFAULT_IGNORE)
    assert not _matches(f"{prefix}.block_sparse_moe.gate_up_proj", DEFAULT_IGNORE)


@requires_ct
@pytest.mark.parametrize(("linear", "moe"), [("MXFP8", "MXFP8"), ("MXFP8", None)])
def test_mxfp8_export_leaves_lm_head_and_the_embedding_in_bf16(linear, moe):
    from verl.workers.qat.compressed_tensors import (
        CompressedTensorsWeightQuantizer,
        build_compressed_tensors_config,
    )

    config = build_compressed_tensors_config(linear=linear, moe=moe, ignore=[r"re:.*layers\.0\..*"], config_file=None)
    assert config["ignore"][: len(DEFAULT_IGNORE)] == DEFAULT_IGNORE  # the user list is added, not substituted
    weights = [
        ("lm_head.weight", torch.randn(256, 64, dtype=torch.bfloat16)),
        ("model.embed_tokens.weight", torch.randn(256, 64, dtype=torch.bfloat16)),
    ]
    out = dict(CompressedTensorsWeightQuantizer(config)(weights))
    assert set(out) == {"lm_head.weight", "model.embed_tokens.weight"}
    assert all(tensor.dtype == torch.bfloat16 for tensor in out.values())


@requires_ct
def test_mxfp8_export_leaves_the_block_sparse_moe_router_in_bf16():
    from verl.workers.qat.compressed_tensors import (
        CompressedTensorsWeightQuantizer,
        build_compressed_tensors_config,
    )

    config = build_compressed_tensors_config(linear="MXFP8", moe="MXFP8", ignore=[], config_file=None)
    router = torch.randn(8, 64, dtype=torch.bfloat16)
    out = dict(CompressedTensorsWeightQuantizer(config)([("model.layers.1.block_sparse_moe.gate.weight", router)]))
    assert set(out) == {"model.layers.1.block_sparse_moe.gate.weight"}
    assert torch.equal(out["model.layers.1.block_sparse_moe.gate.weight"], router)


@pytest.mark.parametrize(
    ("name", "module", "ignored"),
    [
        # A name covers the module and everything under it, on whole path parts.
        ("self_attn", "model.layers.0.self_attn.o_proj", True),
        ("model.layers.1.self_attn", "model.layers.1.self_attn.q_proj", True),
        ("model.layers.1.self_attn", "model.layers.10.self_attn.q_proj", False),
        ("model.layers.1.self_attn", "model.language_model.layers.1.self_attn.q_proj", True),
        ("model.layers.1.", "model.layers.1.self_attn.q_proj", True),
        ("mlp.gate", "model.layers.0.mlp.gate_proj", False),
        ("down_proj", "model.layers.0.mlp.down_proj", True),
        # SGLang builds all experts of a layer as one module, so a name covers all of them or none.
        ("mlp.experts", "model.layers.0.mlp.experts.3.gate_proj", True),
        ("model.layers.0.mlp.experts.3.gate_proj", "model.layers.0.mlp.experts.5.down_proj", True),
        ("model.layers.0.mlp.experts.3.gate_proj", "model.layers.1.mlp.experts.3.gate_proj", False),
        ("mlp.experts.3", "model.layers.0.mlp.experts.5.down_proj", True),
        ("model.layers.0.mlp.experts.gate_up_proj", "model.layers.0.mlp.experts.3.gate_proj", True),
        ("down_proj", "model.layers.0.mlp.experts.3.down_proj", False),
        ("mlp.shared_experts.down_proj", "model.layers.0.mlp.shared_experts.gate_proj", False),
        # On a text-only model, SGLang applies a name copied from a multimodal one to the experts, but to nothing else.
        ("model.language_model.layers.0.mlp.experts", "model.layers.0.mlp.experts.3.gate_proj", True),
        ("model.language_model.layers.0.self_attn.o_proj", "model.layers.0.self_attn.o_proj", False),
    ],
)
def test_sglang_export_reads_an_ignore_name_like_sglang(name, module, ignored):
    from verl.workers.qat.compressed_tensors import _sglang_ignore_matcher

    assert _sglang_ignore_matcher([name])(module) == ignored


@requires_ct
@pytest.mark.parametrize(
    ("ignore", "environment"),
    [(["self_attn"], ""), (["model.layers.0.self_attn"], ""), ([], "self_attn")],
)
def test_sglang_export_leaves_an_ignored_module_in_bf16(monkeypatch, ignore, environment):
    # SGLang builds these layers in BF16. MXFP8 weights would load into them without their scales.
    from verl.workers.qat.compressed_tensors import SGLangMxfp8WeightQuantizer, build_compressed_tensors_config

    monkeypatch.setenv("SGLANG_FP8_IGNORED_LAYERS", environment)
    config = build_compressed_tensors_config(linear="MXFP8", moe="MXFP8", ignore=ignore, config_file=None)
    names = ["model.layers.0.self_attn.o_proj.weight", "model.layers.0.mlp.down_proj.weight"]
    out = dict(SGLangMxfp8WeightQuantizer(config)([(name, torch.randn(64, 64).bfloat16()) for name in names]))
    assert [out[name].dtype for name in names] == [torch.bfloat16, torch.float8_e4m3fn]


@pytest.mark.parametrize(
    ("name", "translated"),
    [
        ("model.language_model.layers.0.mlp.experts.3.gate_proj", "model.language_model.layers.0.mlp.experts"),
        ("model.language_model.layers.0.mlp.experts.gate_up_proj", "model.language_model.layers.0.mlp.experts"),
        ("mlp.shared_experts.down_proj", "mlp.shared_experts.down_proj"),
    ],
)
def test_sglang_config_names_the_experts_of_a_layer_as_one_module(name, translated):
    # For Qwen3-VL-MoE, SGLang finds no module for a name below ``experts``.
    from verl.workers.rollout.sglang.utils.quant_utils import _translate_ignored_layers

    assert _translate_ignored_layers([name]) == [translated]


@requires_ct
def test_sglang_config_lists_the_names_from_the_environment(monkeypatch):
    # SGLang tries a name with and without ``model.`` only when it comes from the config, not from the variable.
    from verl.workers.qat.compressed_tensors import build_compressed_tensors_config
    from verl.workers.rollout.sglang.utils.quant_utils import prepare_sglang_quantization

    monkeypatch.setenv("SGLANG_FP8_IGNORED_LAYERS", "model.layers.0.self_attn, model.layers.0.mlp.experts.3")
    config = build_compressed_tensors_config(linear="MXFP8", moe="MXFP8", ignore=["o_proj"], config_file=None)
    ignored_layers = prepare_sglang_quantization(config, [], {})["ignored_layers"]
    assert {"model.layers.0.self_attn", "model.layers.0.mlp.experts", "o_proj", "lm_head"} <= set(ignored_layers)


@requires_ct
def test_vllm_export_matches_ignore_names_exactly():
    # vLLM compares a plain name with the whole module name, so ``self_attn`` ignores nothing there.
    from verl.workers.qat.compressed_tensors import CompressedTensorsWeightQuantizer, build_compressed_tensors_config

    config = build_compressed_tensors_config(linear="MXFP8", moe="MXFP8", ignore=["self_attn"], config_file=None)
    name = "model.layers.0.self_attn.o_proj.weight"
    out = dict(CompressedTensorsWeightQuantizer(config)([(name, torch.randn(64, 64).bfloat16())]))
    assert out[name].dtype == torch.float8_e4m3fn


def test_sglang_translates_every_default_ignore_pattern():
    # SGLang's native MXFP8 config only takes plain names, and rejects a regex it cannot translate.
    from verl.workers.rollout.sglang.utils.quant_utils import _translate_ignored_layers

    assert "block_sparse_moe.gate" in _translate_ignored_layers(DEFAULT_IGNORE)
