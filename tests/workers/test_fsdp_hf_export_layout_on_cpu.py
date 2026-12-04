# Copyright 2026 Amazon.com Inc and/or its affiliates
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
import torch.distributed as dist
import transformers
from safetensors.torch import load_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from transformers import AutoModelForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from verl.workers.config import CheckpointConfig, FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
from verl.workers.engine.fsdp.utils.checkpoint_manager import FSDPCheckpointManager


@pytest.fixture
def process_group(tmp_path):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'gloo'}", rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def _model(kind):
    common = dict(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=2,
        num_experts_per_tok=1,
        max_position_embeddings=32,
    )
    if kind == "ergo":
        if not hasattr(transformers, "ErgoConfig"):
            pytest.skip("Native Ergo requires Transformers >= 5.25")
        config = transformers.ErgoConfig(
            **common,
            first_dense_intermediate_size=32,
            num_dense_blocks=1,
            moe_intermediate_size=8,
            shared_intermediate_size=16,
            sliding_window=4,
        )
        return transformers.ErgoForCausalLM(config)
    return Qwen3MoeForCausalLM(Qwen3MoeConfig(**common, intermediate_size=32, moe_intermediate_size=8))


def _export_engine(model, tmp_path, monkeypatch):
    model.save_pretrained(tmp_path / "source")
    config = HFModelConfig(
        path=str(tmp_path / "source"),
        load_tokenizer=False,
        use_remove_padding=False,
        use_fused_kernels=False,
        override_config={"attn_implementation": "eager"},
    )
    engine = FSDPEngine(
        config,
        FSDPEngineConfig(strategy="fsdp2", use_torch_compile=False),
        FSDPOptimizerConfig(),
        CheckpointConfig(),
    )
    # Exercise the real export path with CPU DTensors. This does not run engine.initialize().
    fully_shard(model, mesh=init_device_mesh("cpu", (1,)))
    engine.module = model
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(transformer_impl, "log_gpu_memory_usage", lambda *args, **kwargs: None)
    return engine


@pytest.mark.parametrize("kind", ["qwen3_moe", "ergo"])
def test_hf_export_preserves_checkpoint_layout(tmp_path, monkeypatch, process_group, kind):
    torch.manual_seed(0)
    model = _model(kind).eval()
    expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    ids = torch.tensor([[3, 4, 5]])
    with torch.no_grad():
        expected_logits = model(ids).logits
    engine = _export_engine(model, tmp_path, monkeypatch)
    if kind == "qwen3_moe":
        # Qwen's original-format checkpoint uses per-expert keys.
        expected = {}
        for shard in (tmp_path / "source").glob("*.safetensors"):
            expected.update(load_file(shard))
    manager = FSDPCheckpointManager(
        model=engine.module,
        checkpoint_config=CheckpointConfig(save_contents=["hf_model"]),
        per_tensor_param_fn=engine._get_hf_export_per_tensor_param,
    )
    output = tmp_path / "export"
    output.mkdir()
    model.config.save_pretrained(output)
    manager._save_hf_weights_from_per_tensor_param(str(output), max_shard_bytes=1024)

    saved = {}
    for shard in output.glob("*.safetensors"):
        saved.update(load_file(shard))
    assert saved.keys() == expected.keys()
    for name, tensor in expected.items():
        torch.testing.assert_close(saved[name], tensor, rtol=0, atol=0)
    reloaded, info = AutoModelForCausalLM.from_pretrained(output, output_loading_info=True)
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    with torch.no_grad():
        torch.testing.assert_close(reloaded(ids).logits, expected_logits, rtol=0, atol=0)


def test_rollout_still_unfuses_qwen_experts(tmp_path, monkeypatch, process_group):
    engine = _export_engine(_model("qwen3_moe"), tmp_path, monkeypatch)
    weights, _ = engine.get_per_tensor_param()
    names = dict(weights)
    assert "model.layers.0.mlp.experts.0.down_proj.weight" in names
    assert "model.layers.0.mlp.experts.gate_up_proj" not in names


def test_rollout_preserves_ergo_packed_experts(tmp_path, monkeypatch, process_group):
    model = _model("ergo")
    expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    engine = _export_engine(model, tmp_path, monkeypatch)
    weights, _ = engine.get_per_tensor_param()
    actual = dict(weights)
    assert actual.keys() == expected.keys()
    for name, tensor in expected.items():
        torch.testing.assert_close(actual[name], tensor, rtol=0, atol=0)
