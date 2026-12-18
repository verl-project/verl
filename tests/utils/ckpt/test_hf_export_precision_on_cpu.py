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
from safetensors.torch import load_file
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers import LlamaConfig, LlamaForCausalLM

from verl.workers.config import CheckpointConfig
from verl.workers.engine.fsdp.utils.checkpoint_manager import FSDPCheckpointManager
from verl.workers.engine.fsdp.utils.fsdp_utils import get_fsdp_wrap_policy, normalize_peft_param_name


class KeepFP32Llama(LlamaForCausalLM):
    _keep_in_fp32_modules = ["lm_head"]
    _keep_in_fp32_modules_strict = ["model.norm", "model.layers.*.self_attn.q_proj"]


@pytest.fixture
def process_group(tmp_path):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'rdzv'}", rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("dtype", [None, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_peft", [False, True])
@pytest.mark.parametrize("use_orig_params", [None, False, True])
def test_hf_export_keeps_declared_precision(tmp_path, process_group, dtype, use_peft, use_orig_params):
    torch.manual_seed(0)
    model = KeepFP32Llama(
        LlamaConfig(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=True,
        )
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.uniform_(-0.2, 0.2)
    if use_peft:
        peft = pytest.importorskip("peft")
        model = peft.get_peft_model(model, peft.LoraConfig(r=2, target_modules=["q_proj"]))
    if use_orig_params is not None:
        model = FSDP(
            model,
            device_id=torch.device("cpu"),
            use_orig_params=use_orig_params,
            auto_wrap_policy=get_fsdp_wrap_policy(model, is_lora=use_peft),
        )
    # This test covers the writer's HF-format iterator contract, independently of LoRA merging.
    source = normalize_peft_param_name(model.state_dict())
    manager = FSDPCheckpointManager(
        model,
        checkpoint_config=CheckpointConfig(save_contents=["hf_model"]),
        per_tensor_param_fn=lambda: (iter(source.items()), None),
        hf_export_dtype=dtype,
    )
    manager._save_hf_weights_from_per_tensor_param(str(tmp_path), max_shard_bytes=128)
    saved = {}
    for shard in tmp_path.glob("*.safetensors"):
        saved.update(load_file(shard))
    assert "lm_head.weight" not in saved
    assert set(saved) == set(source) - {"lm_head.weight"}
    for name, tensor in saved.items():
        strict = name in {"model.norm.weight", "model.layers.0.self_attn.q_proj.weight"}
        # The regular declaration names lm_head, but the tied embedding is the alias actually saved.
        regular = name == "model.embed_tokens.weight" and dtype == torch.float16
        expected = source[name] if dtype is None or strict or regular else source[name].to(dtype)
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0)


def test_hf_export_without_precision_declarations(tmp_path, process_group):
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
        )
    )
    assert not model._get_dtype_plan(torch.bfloat16)
    source = model.state_dict()
    manager = FSDPCheckpointManager(
        model,
        checkpoint_config=CheckpointConfig(save_contents=["hf_model"]),
        per_tensor_param_fn=lambda: (iter(source.items()), None),
        hf_export_dtype=torch.bfloat16,
    )
    manager._save_hf_weights_from_per_tensor_param(str(tmp_path))
    saved = load_file(next(tmp_path.glob("*.safetensors")))
    for name, tensor in saved.items():
        torch.testing.assert_close(tensor, source[name].to(torch.bfloat16), rtol=0, atol=0)
