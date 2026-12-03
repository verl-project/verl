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

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from verl.workers.config import FSDPActorConfig, FSDPEngineConfig, HFModelConfig
from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine


@pytest.fixture
def model_path(tmp_path):
    """Use a real local HF checkpoint, without network downloads or fake model factories."""
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
        use_cache=False,
        attn_implementation="sdpa",
    )
    Qwen3ForCausalLM(config).save_pretrained(tmp_path)
    return str(tmp_path)


def build_engine(model_path, strategy="fsdp2", interval=2, checkpointing=True, offload=False):
    engine = FSDPEngine.__new__(FSDPEngine)
    engine.model_config = HFModelConfig(
        path=model_path,
        load_tokenizer=False,
        use_remove_padding=False,
        use_fused_kernels=False,
        enable_gradient_checkpointing=checkpointing,
        enable_activation_offload=offload,
        override_config={"attn_implementation": "sdpa"},
    )
    engine.engine_config = FSDPEngineConfig(strategy=strategy, gradient_checkpointing_interval=interval)
    engine.device_mesh = None
    engine.use_remove_padding = False
    engine.ulysses_sequence_parallel_size = 1
    return engine


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2"])
@pytest.mark.parametrize("interval", [1, 2, 4])
def test_engine_build_module_applies_interval(model_path, strategy, interval):
    """Execute the actual config -> pretrained loading -> FSDPEngine -> HF call chain."""
    model = build_engine(model_path, strategy, interval)._build_module().train()
    assert [layer.gradient_checkpointing for layer in model.model.layers] == [
        index % interval == 0 for index in range(4)
    ]
    tokens = torch.randint(0, 64, (2, 9))
    model(input_ids=tokens, labels=tokens).loss.backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_engine_rejects_partial_interval_without_checkpointing(model_path):
    with pytest.raises(ValueError, match="enable_gradient_checkpointing"):
        build_engine(model_path, checkpointing=False)._build_module()


def test_engine_rejects_partial_interval_with_activation_offload(model_path):
    with pytest.raises(ValueError, match="activation offloading"):
        build_engine(model_path, offload=True)._build_module()


def test_actor_strategy_sync_cannot_bypass_backend_validation():
    actor = FSDPActorConfig(
        strategy="fsdp_turbo", rollout_n=1, fsdp_config=FSDPEngineConfig(gradient_checkpointing_interval=2)
    )
    assert actor.engine.strategy == "fsdp_turbo"
    # The runtime guard must run before distributed initialization or importing fsdp_turbo.
    with pytest.raises(ValueError, match="native fsdp"):
        FSDPTurboEngineWithLMHead(None, actor.engine, None, None)
