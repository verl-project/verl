# Copyright 2026 Individual Contributor: ccuuy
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

import copy
from unittest.mock import Mock

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from verl.workers.config import FSDPEngineConfig
from verl.workers.engine.fsdp.utils.activation_checkpoint import enable_gradient_checkpointing


@pytest.mark.parametrize("dropout", [0.0, 0.2])
def test_interval_preserves_hf_loss_gradients_and_dropout_rng(dropout):
    """Exercise actual HF block checkpointing, including recomputation and dropout replay."""
    torch.manual_seed(11)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
        attention_dropout=dropout,
        use_cache=False,
        attn_implementation="sdpa",
    )
    reference = Qwen3ForCausalLM(config).train()
    tokens = torch.randint(0, 64, (2, 9))
    expected = None
    for interval in [None, 1, 2, 4, 8]:
        model = copy.deepcopy(reference)
        calls = [0] * 4

        def record_call(index, counters):
            def hook(module, args):
                counters[index] += 1

            return hook

        for index, layer in enumerate(model.model.layers):
            layer.register_forward_pre_hook(record_call(index, calls))
        if interval is not None:
            enable_gradient_checkpointing(model, interval)
            assert [layer.gradient_checkpointing for layer in model.model.layers] == [
                index % interval == 0 for index in range(4)
            ]
        torch.manual_seed(97)
        loss = model(input_ids=tokens, labels=tokens).loss
        loss.backward()
        result = [loss.detach(), *[param.grad for param in model.parameters()]]
        assert calls == [1 + int(interval is not None and index % interval == 0) for index in range(4)]
        if expected is None:
            expected = result
        else:
            for actual, wanted in zip(result, expected, strict=True):
                torch.testing.assert_close(actual, wanted, rtol=1e-5, atol=1e-6)


def test_default_preserves_legacy_checkpoint_kwargs():
    model = Mock()
    enable_gradient_checkpointing(model)
    model.gradient_checkpointing_enable.assert_called_once_with(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert FSDPEngineConfig().gradient_checkpointing_interval == 1


@pytest.mark.parametrize("interval", [0, -1, 1.5, True, None, "2"])
def test_invalid_interval_is_rejected(interval):
    with pytest.raises(ValueError, match="positive integer"):
        enable_gradient_checkpointing(Mock(), interval)
    with pytest.raises(ValueError, match="positive integer"):
        FSDPEngineConfig(gradient_checkpointing_interval=interval)


def test_legacy_layer_api_cannot_silently_ignore_interval():
    with pytest.raises(ValueError, match="GradientCheckpointingLayer"):
        enable_gradient_checkpointing(torch.nn.Sequential(torch.nn.Linear(8, 8)), 2)


def test_partial_checkpointing_requires_native_fsdp():
    with pytest.raises(ValueError, match="native fsdp"):
        FSDPEngineConfig(strategy="fsdp_turbo", gradient_checkpointing_interval=2)
