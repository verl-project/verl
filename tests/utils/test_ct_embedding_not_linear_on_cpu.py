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
"""A ``Linear`` config group does not quantize embeddings.

Native compressed-tensors checkpoints and ``rollout.quantization.config_file`` configs
do not get the default ignore list, and llm-compressor configs usually ignore only
``lm_head``. vLLM keeps the embedding unquantized and rejects an ``embed_tokens.weight_scale``.
"""

import importlib.util

import pytest
import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("compressed_tensors") is None, reason="compressed-tensors is not installed"
)


def _llm_compressor_config(targets):
    from compressed_tensors.quantization import QuantizationConfig, preset_name_to_scheme

    return QuantizationConfig(
        config_groups={"group_0": preset_name_to_scheme("FP8_BLOCK", targets)},
        ignore=["lm_head"],
        format="float-quantized",
        quantization_status="compressed",
    ).model_dump(mode="json", exclude_none=True)


def _export(config, weights):
    from verl.workers.qat.compressed_tensors import CompressedTensorsWeightQuantizer

    return {name: tensor for name, tensor in CompressedTensorsWeightQuantizer(config)(weights)}


@pytest.mark.parametrize(
    "embedding",
    [
        "model.embed_tokens",
        "model.language_model.embed_tokens",
        "transformer.wte",
        "transformer.word_embeddings",
        "model.visual.pos_embed",
        "model.vision_tower.embeddings.position_embedding",
    ],
)
def test_linear_target_keeps_the_embedding_unquantized(embedding):
    weight = torch.randn(256, 128, dtype=torch.bfloat16)
    linear = torch.randn(128, 128, dtype=torch.bfloat16)
    exported = _export(
        _llm_compressor_config(["Linear"]),
        [(f"{embedding}.weight", weight), ("model.layers.0.self_attn.q_proj.weight", linear)],
    )

    assert f"{embedding}.weight_scale" not in exported
    assert torch.equal(exported[f"{embedding}.weight"], weight)
    assert exported["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float8_e4m3fn
    assert "model.layers.0.self_attn.q_proj.weight_scale" in exported


def test_explicit_name_target_still_quantizes_the_embedding():
    exported = _export(
        _llm_compressor_config(["re:.*embed_tokens$"]),
        [("model.embed_tokens.weight", torch.randn(256, 128, dtype=torch.bfloat16))],
    )
    assert exported["model.embed_tokens.weight"].dtype == torch.float8_e4m3fn


@pytest.mark.parametrize("config_cls", ["Qwen3VLConfig", "Gemma3Config"])
def test_every_embedding_module_of_a_vlm_is_recognized(config_cls):
    import transformers

    from verl.workers.qat.compressed_tensors import _EMBEDDINGS, _matches

    text = dict(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=128,
        head_dim=32,
    )
    vision = {
        "Qwen3VLConfig": dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64),
        "Gemma3Config": dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            image_size=28,
            patch_size=14,
        ),
    }[config_cls]
    with torch.device("meta"):
        model = transformers.AutoModelForImageTextToText.from_config(
            getattr(transformers, config_cls)(text_config=text, vision_config=vision)
        )
    embeddings = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Embedding)]
    linears = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)]

    assert embeddings and all(_matches(name, _EMBEDDINGS) for name in embeddings)
    assert not any(_matches(name, _EMBEDDINGS) for name in linears)
