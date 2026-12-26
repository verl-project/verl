# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, LlamaConfig

from verl.utils.distributed import device
from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.utils import hf_checkpoint


@pytest.fixture
def config():
    return LlamaConfig(
        vocab_size=17,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        tie_word_embeddings=True,
    )


@pytest.mark.parametrize("persistent", [True, False])
def test_meta_buffer_requires_checkpoint_data(tmp_path, persistent):
    model = torch.nn.Linear(1, 1, bias=False)
    scale = torch.tensor([3.0])
    model.register_buffer("scale", scale, persistent=persistent)
    save_file(model.state_dict(), tmp_path / "model.safetensors")
    model.to_empty(device="meta")
    if persistent:
        # HF prefers the single file even if the directory still has a stale index.
        (tmp_path / "model.safetensors.index.json").write_text("{}")
        hf_checkpoint.load_hf_checkpoint(model, tmp_path, device="cpu", cpu_offload=True)
        torch.testing.assert_close(model.scale, scale)
    else:
        with pytest.raises(ValueError, match="Nonpersistent buffer scale"):
            hf_checkpoint.load_hf_checkpoint(model, tmp_path, device="cpu", cpu_offload=True)


def test_reject_checkpoint_with_both_aliases(tmp_path):
    model = torch.nn.Linear(1, 1, bias=False, device="meta")
    model.alias = model.weight
    save_file({"weight": torch.ones(1, 1), "alias": torch.zeros(1, 1)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="tied weights"):
        hf_checkpoint.load_hf_checkpoint(model, tmp_path, device="cpu", cpu_offload=False)


def test_reject_same_name_hf_conversion(config, monkeypatch):
    from transformers import conversion_mapping
    from transformers.core_model_loading import Transpose, WeightConverter

    key = "self_attn.q_proj.weight"  # A transpose of this square weight preserves its shape.
    conversion = WeightConverter(key, key, [Transpose(0, 1)])
    monkeypatch.setattr(conversion_mapping, "get_model_conversion_mapping", lambda model: [conversion])
    cfg = SimpleNamespace(hf_config=config, trust_remote_code=False)
    with pytest.raises(ValueError, match="HF conversion"):
        hf_checkpoint.build_meta_model(AutoModelForCausalLM, cfg, torch.float32)


def _check_load(checkpoint_dir, reference, enabled):
    model_config = HFModelConfig(
        path=str(checkpoint_dir),
        load_tokenizer=False,
        override_config={"attn_implementation": "eager"},
        enable_gradient_checkpointing=False,
        use_fused_kernels=False,
    )
    overrides = {"load_checkpoint_after_shard": True} if enabled else {}
    engine_config = FSDPEngineConfig(
        strategy="fsdp2", use_torch_compile=False, mixed_precision={"param_dtype": "fp32"}, **overrides
    )
    load_checkpoint = hf_checkpoint.load_hf_checkpoint

    def load_shards(model, *args, **kwargs):
        assert all(param.to_local().is_meta for param in model.parameters())
        load_checkpoint(model, *args, **kwargs)

    def unexpected(*args, **kwargs):
        raise AssertionError(f"Unexpected loading path with load_checkpoint_after_shard={enabled}")

    with pytest.MonkeyPatch.context() as patch:
        cpu = SimpleNamespace(device_name="cpu", device_module=torch.cpu, current_device=lambda: "cpu")
        patch.setattr(device, "get_platform", lambda: cpu)
        patch.setattr(transformer_impl, "apply_monkey_patch", lambda **kw: None)
        engine = transformer_impl.FSDPEngineWithLMHead(model_config, engine_config, FSDPOptimizerConfig(), None)
        if enabled:
            patch.setattr(hf_checkpoint, "load_hf_checkpoint", load_shards)
            patch.setattr(type(reference), "state_dict", unexpected)
            patch.setattr(transformer_impl, "fsdp2_load_full_state_dict", unexpected)
        else:
            patch.setattr(hf_checkpoint, "build_meta_model", unexpected)
            patch.setattr(hf_checkpoint, "load_hf_checkpoint", unexpected)
        engine._build_model_optimizer()

    model = engine.module
    embedding = model.get_input_embeddings().weight
    assert embedding is model.get_output_embeddings().weight
    assert embedding.to_local().shape[0] == (9 if engine.rank == 0 else 8)
    for name, param in reference.named_parameters():
        torch.testing.assert_close(model.get_parameter(name).full_tensor(), param, rtol=0, atol=0)
    for name, buffer in reference.named_buffers():
        torch.testing.assert_close(model.get_buffer(name), buffer, rtol=0, atol=0)
    ids = torch.tensor([[1, 5, 2]])
    torch.testing.assert_close(model(ids).logits, reference(ids).logits, rtol=0, atol=0)


def _load_two_ranks(rank, checkpoint_dir):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(checkpoint_dir / "rdzv").as_uri(), rank=rank, world_size=2)
    try:
        reference = AutoModelForCausalLM.from_pretrained(checkpoint_dir, attn_implementation="eager")
        for enabled in (False, True):
            _check_load(checkpoint_dir, reference, enabled)
    finally:
        dist.destroy_process_group()


def test_load_after_shard_is_opt_in(config, tmp_path):
    AutoModelForCausalLM.from_config(config).save_pretrained(tmp_path, max_shard_size="1KB")
    assert (tmp_path / "model.safetensors.index.json").is_file()
    torch.multiprocessing.spawn(_load_two_ranks, args=(tmp_path,), nprocs=2)
