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

from verl.workers.qat.compressed_tensors import DEFAULT_IGNORE, MOE_TARGET, _matches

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


def test_sglang_translates_every_default_ignore_pattern():
    # SGLang's native MXFP8 config only takes plain names, and rejects a regex it cannot translate.
    from verl.workers.rollout.sglang.utils.quant_utils import _translate_ignored_layers

    assert "block_sparse_moe.gate" in _translate_ignored_layers(DEFAULT_IGNORE)


# docs/low_precision/qat.md recommends this for MXFP8 on Qwen3.5. It keeps no whole dense layer in BF16.
QWEN35_IGNORE = r"re:.*linear_attn\.in_proj_[ab]$"
DENSE_LAYERS = ["self_attn", "shared_experts", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


@pytest.mark.parametrize(
    ("target", "ignored_layers", "rejected"),
    [
        (MOE_TARGET, ["lm_head", "mlp.gate"], True),
        (MOE_TARGET, ["in_proj_ba", "mlp.down_proj"], True),
        (MOE_TARGET, ["self_attn"], False),
        (MOE_TARGET, ["model.layers.0.attention.dense"], False),
        ("Linear", ["lm_head", "mlp.gate"], False),
        ("re:.*", ["lm_head", "mlp.gate"], False),
        # A config_file can spell its targets in any way: what counts is whether they cover attention.
        (r"re:.*\.expert[s]\..*", ["lm_head", "mlp.gate"], True),
        (r"re:.*\.expert\..*", ["lm_head", "mlp.gate"], True),  # matches no layer at all
        ("re:.*|.*experts.*", ["lm_head", "mlp.gate"], False),
        (r"re:.*(self_attn|experts)\..*", ["lm_head", "mlp.gate"], False),
        (r"re:model\.language_model\..*", ["lm_head", "mlp.gate"], False),
        (r"re:language_model\.model\..*", ["lm_head", "mlp.gate"], False),
    ],
)
def test_sglang_mxfp8_needs_attention_targeted_or_ignored(target, ignored_layers, rejected):
    # The trainer sends attention in BF16 when no target covers it, but SGLang builds it as MXFP8
    # unless it is ignored. Every model has attention, so an ignore list without it is incomplete.
    from verl.workers.rollout.sglang.utils.quant_utils import _check_dense_layers_ignored

    config = {"config_groups": {"group_0": {"targets": [target]}}}
    if rejected:
        with pytest.raises(ValueError, match="rollout.quantization.ignore"):
            _check_dense_layers_ignored(config, ignored_layers)
    else:
        _check_dense_layers_ignored(config, ignored_layers)


@requires_ct
@pytest.mark.parametrize("ignore", [[], [QWEN35_IGNORE]])
def test_sglang_rejects_moe_only_mxfp8(monkeypatch, ignore):
    from verl.workers.qat.compressed_tensors import build_compressed_tensors_config
    from verl.workers.rollout.sglang.utils.quant_utils import prepare_sglang_quantization

    # prepare_sglang_quantization writes this variable; setting it here restores it after the test.
    monkeypatch.setenv("SGLANG_FP8_IGNORED_LAYERS", "")
    config = build_compressed_tensors_config(linear=None, moe="MXFP8", ignore=ignore, config_file=None)
    with pytest.raises(ValueError, match="rollout.quantization.ignore"):
        prepare_sglang_quantization(config, [], {})


@requires_ct
@pytest.mark.parametrize(("linear", "ignore"), [(None, DENSE_LAYERS), ("MXFP8", []), ("MXFP8", [QWEN35_IGNORE])])
def test_sglang_accepts_mxfp8_when_both_sides_agree(monkeypatch, linear, ignore):
    from verl.workers.qat.compressed_tensors import build_compressed_tensors_config
    from verl.workers.rollout.sglang.utils.quant_utils import prepare_sglang_quantization

    monkeypatch.setenv("SGLANG_FP8_IGNORED_LAYERS", "")
    config = build_compressed_tensors_config(linear=linear, moe="MXFP8", ignore=ignore, config_file=None)
    assert prepare_sglang_quantization(config, [], {})["quant_method"] == "mxfp8"


@requires_ct
def test_sglang_moe_only_mxfp8_counts_layers_ignored_through_the_environment(monkeypatch):
    # verl passes entries already in SGLang's own variable on to SGLang, so they count as ignored too.
    from verl.workers.qat.compressed_tensors import build_compressed_tensors_config
    from verl.workers.rollout.sglang.utils.quant_utils import prepare_sglang_quantization

    monkeypatch.setenv("SGLANG_FP8_IGNORED_LAYERS", ",".join(DENSE_LAYERS))
    config = build_compressed_tensors_config(linear=None, moe="MXFP8", ignore=[], config_file=None)
    assert prepare_sglang_quantization(config, [], {})["quant_method"] == "mxfp8"
