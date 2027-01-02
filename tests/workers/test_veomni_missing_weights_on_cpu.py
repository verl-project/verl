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
"""The VeOmni engine refuses a checkpoint that leaves parameters without a value.

``veomni.*`` is stubbed as in ``test_router_replay_engine_helpers_on_cpu.py`` when VeOmni is not
installed. The stand-in for its loaders takes a tensor if the name matches and passes the names of
all other parameters to ``post_process_after_weight_loading``, which gives them random values.
"""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from transformers import (
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3ForTokenClassification,
)

for _mod in (
    "veomni",
    "veomni.arguments",
    "veomni.distributed",
    "veomni.distributed.offloading",
    "veomni.distributed.torch_parallelize",
    "veomni.models",
    "veomni.models.auto",
    "veomni.models.checkpoint",
    "veomni.optim",
    "veomni.utils",
    "veomni.utils.moe_router_replay",
    "veomni.utils.seqlen_pos_transform_utils",
):
    sys.modules.setdefault(_mod, MagicMock())

from veomni.models.checkpoint import weights as veomni_weights  # noqa: E402

from verl.workers.config import VeOmniEngineConfig  # noqa: E402
from verl.workers.engine.veomni import transformer_impl  # noqa: E402
from verl.workers.engine.veomni.transformer_impl import VeOmniEngine  # noqa: E402

TINY = dict(
    vocab_size=32,
    hidden_size=16,
    intermediate_size=16,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=2,
)


def _post_process_after_weight_loading(model, buffer_dict, parameter_names_left=None, *args, **kwargs):
    for name in parameter_names_left:
        torch.nn.init.normal_(model.get_parameter(name))
    if model.config.tie_word_embeddings:
        model.get_output_embeddings()._parameters["weight"] = model.get_input_embeddings()._parameters["weight"]


def _build_model(module, checkpoint, model_type="language_model"):
    def build_parallelize_model(module, **kwargs):
        left = {name for name, _ in module.named_parameters()} - checkpoint.keys()
        veomni_weights.post_process_after_weight_loading(module, {}, left)
        return module

    engine = VeOmniEngine.__new__(VeOmniEngine)
    engine.engine_config = VeOmniEngineConfig(forward_only=True)
    engine.model_config = SimpleNamespace(
        model_type=model_type,
        local_path="",
        local_hf_config_path="",
        override_config={},
        use_fused_kernels=False,
        fused_kernel_options=None,
        enable_gradient_checkpointing=False,
    )
    with (
        patch.object(veomni_weights, "post_process_after_weight_loading", _post_process_after_weight_loading),
        patch.object(transformer_impl, "_build_ops_implementation_config"),
        patch.object(transformer_impl, "log_gpu_memory_usage"),
        patch.object(transformer_impl, "build_foundation_model", return_value=module),
        patch.object(transformer_impl, "build_parallelize_model", build_parallelize_model),
    ):
        engine._build_model_optimizer()
        assert veomni_weights.post_process_after_weight_loading is _post_process_after_weight_loading
    return engine.module


def test_unrecognized_checkpoint_names_raise():
    config = Qwen2_5_VLConfig(
        text_config=TINY | {"rope_parameters": {"rope_type": "default", "rope_theta": 1e4, "mrope_section": [2, 1, 1]}},
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=16),
        tie_word_embeddings=False,
    )
    model = Qwen2_5_VLForConditionalGeneration(config)
    # The names that Qwen/Qwen2.5-VL-*-Instruct is published with.
    published = {
        name.replace("model.visual.", "visual.").replace("model.language_model.", "model."): tensor
        for name, tensor in model.state_dict().items()
    }
    with pytest.raises(RuntimeError, match="does not provide .* parameters of Qwen2_5_VLForConditionalGeneration"):
        _build_model(model, published)


def test_tied_lm_head_may_be_absent():
    model = Qwen3ForCausalLM(Qwen3Config(**TINY, tie_word_embeddings=True))
    checkpoint = {name: tensor for name, tensor in model.state_dict().items() if name != "lm_head.weight"}
    # Materializing a meta model splits the pair, and VeOmni ties it again after loading.
    model.lm_head.weight = torch.nn.Parameter(torch.zeros_like(model.lm_head.weight))
    built = _build_model(model, checkpoint)
    assert built.lm_head.weight is built.model.embed_tokens.weight


def test_tied_embedding_must_be_loaded():
    model = Qwen3ForCausalLM(Qwen3Config(**TINY, tie_word_embeddings=True))
    checkpoint = {name: tensor for name, tensor in model.state_dict().items() if name != "model.embed_tokens.weight"}
    with pytest.raises(RuntimeError, match="embed_tokens"):
        _build_model(model, checkpoint)


def test_value_head_is_new_but_its_backbone_must_be_loaded():
    model = Qwen3ForTokenClassification(Qwen3Config(**TINY, num_labels=1, tie_word_embeddings=False))
    checkpoint = {name: tensor for name, tensor in model.state_dict().items() if not name.startswith("score")}
    _build_model(model, checkpoint, model_type="value_model")

    del checkpoint["model.layers.1.mlp.up_proj.weight"]
    with pytest.raises(RuntimeError, match="does not provide 1 parameters"):
        _build_model(model, checkpoint, model_type="value_model")
