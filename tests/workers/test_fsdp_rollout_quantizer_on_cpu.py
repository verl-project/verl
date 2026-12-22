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

from types import SimpleNamespace

import pytest
import torch

from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

WEIGHTS = {"model.layers.0.mlp.down_proj.weight": torch.ones(2, 2), "model.norm.weight": torch.ones(2)}


def _engine(peft_config=None, is_lora=False):
    """An FSDPEngine whose export is stubbed, so only the rollout quantizer wiring runs."""
    engine = FSDPEngine.__new__(FSDPEngine)
    engine._rollout_weight_quantizer = None
    engine._is_lora = is_lora
    engine._get_per_tensor_param = lambda **kwargs: (iter(WEIGHTS.items()), peft_config)
    return engine


def _tag_quantizer(weights):
    for name, tensor in weights:
        yield f"quantized.{name}", tensor


def test_weights_pass_through_without_quantizer():
    weights, peft_config = _engine().get_per_tensor_param()
    assert dict(weights).keys() == WEIGHTS.keys()
    assert peft_config is None


def test_quantizer_applies_to_rollout_sync():
    engine = _engine()
    engine.set_rollout_weight_quantizer(_tag_quantizer)
    weights, _ = engine.get_per_tensor_param()
    assert list(dict(weights)) == [f"quantized.{name}" for name in WEIGHTS]


def test_checkpoint_export_skips_quantizer():
    engine = _engine()
    engine.set_rollout_weight_quantizer(_tag_quantizer)
    weights, _ = engine._get_hf_export_per_tensor_param()
    assert dict(weights).keys() == WEIGHTS.keys()


def test_unmerged_lora_adapter_sync_is_rejected():
    engine = _engine(peft_config={"r": 8}, is_lora=True)
    engine.set_rollout_weight_quantizer(_tag_quantizer)
    with pytest.raises(NotImplementedError, match="lora.merge=True"):
        engine.get_per_tensor_param(base_sync_done=True)


def test_kimi_vocab_transport_cast_preserves_masters_and_checkpoint(tmp_path, monkeypatch):
    """Gather vocabulary weights in rollout precision without rounding FP32 training state."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Replicate

    from verl.workers.engine.fsdp import transformer_impl

    dist.init_process_group("gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1)
    try:
        mesh = DeviceMesh("cpu", [0])
        model = torch.nn.Module()
        model.embed_tokens = torch.nn.Embedding(4, 4)
        model.lm_head = torch.nn.Linear(4, 4, bias=False)
        for module in (model.embed_tokens, model.lm_head):
            module.weight = torch.nn.Parameter(
                DTensor.from_local(torch.full((4, 4), 1.001), mesh, [Replicate()], run_check=False)
            )
        model.A_log = torch.nn.Parameter(torch.tensor([1.001]))
        engine = FSDPEngine.__new__(FSDPEngine)
        engine.module = model
        engine.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k31"), lora={})
        engine._uses_fsdp2_cpu_offload_policy = True
        engine._is_offload_param = False
        engine._is_lora = False
        engine._rollout_weight_quantizer = None
        monkeypatch.setattr(transformer_impl, "fsdp_version", lambda _module: 2)
        monkeypatch.setattr(transformer_impl, "get_device_id", lambda: torch.device("cpu"))
        monkeypatch.setattr(transformer_impl, "log_gpu_memory_usage", lambda *args, **kwargs: None)
        gathered_dtypes = []
        original_full_tensor = DTensor.full_tensor

        def record_gather(tensor, *args, **kwargs):
            gathered_dtypes.append(tensor.dtype)
            return original_full_tensor(tensor, *args, **kwargs)

        monkeypatch.setattr(DTensor, "full_tensor", record_gather)
        with torch.no_grad():
            weights, _ = engine.get_per_tensor_param(rollout_layout={"dtype": "bfloat16"})
            rollout = dict(weights)
            assert gathered_dtypes == [torch.bfloat16, torch.bfloat16]
            assert rollout["embed_tokens.weight"].dtype == torch.bfloat16
            assert rollout["lm_head.weight"].dtype == torch.bfloat16
            assert rollout["A_log"].dtype == torch.float32
            weights, _ = engine._get_hf_export_per_tensor_param()
            checkpoint = dict(weights)
            assert all(value.dtype == torch.float32 for value in checkpoint.values())
            torch.testing.assert_close(checkpoint["embed_tokens.weight"], torch.full((4, 4), 1.001), rtol=0, atol=0)
            assert model.embed_tokens.weight.dtype == torch.float32
            engine.set_rollout_weight_quantizer(_tag_quantizer)
            weights, _ = engine.get_per_tensor_param(rollout_layout={"dtype": "bfloat16"})
            assert all(value.dtype == torch.float32 for value in dict(weights).values())
    finally:
        dist.destroy_process_group()
