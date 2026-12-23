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

from contextlib import ExitStack
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import load_file, save_file
from tensordict import TensorDict
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard

from verl.utils.model_adapters import KimiK31Adapter
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine, FSDPEngineWithLMHead


def _packed_export_worker(rank, store, output):
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        mesh = DeviceMesh("cpu", [0, 1])
        experts = torch.nn.Module()
        packed = {
            "gate_up_proj": torch.arange(48, dtype=torch.float32).reshape(4, 3, 4) / 10,
            "down_proj": torch.arange(24, dtype=torch.float32).reshape(4, 2, 3) / 10,
        }
        for name, full in packed.items():
            local = full.chunk(2, dim=0)[rank].clone()
            experts.register_parameter(name, torch.nn.Parameter(DTensor.from_local(local, mesh, [Shard(0)])))
        layer = torch.nn.Module()
        layer.block_sparse_moe = torch.nn.Module()
        layer.block_sparse_moe.experts = experts
        model = torch.nn.Module()
        model.language_model = torch.nn.Module()
        model.language_model.model = torch.nn.Module()
        model.language_model.model.layers = torch.nn.ModuleList([layer])
        model.register_buffer("checkpoint_buffer", torch.tensor([0.125]))
        engine = FSDPEngine.__new__(FSDPEngine)
        engine.module = model
        engine.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k31"), lora={})
        engine._uses_fsdp2_cpu_offload_policy = True
        engine._is_offload_param = False
        engine._is_lora = False
        engine._rollout_weight_quantizer = None
        with ExitStack() as stack, torch.no_grad():
            stack.enter_context(patch.object(transformer_impl, "fsdp_version", return_value=2))
            stack.enter_context(patch.object(transformer_impl, "get_device_id", return_value=torch.device("cpu")))
            stack.enter_context(patch.object(transformer_impl, "log_gpu_memory_usage"))
            layout = dict(
                expert_parallel_size=2, tensor_parallel_size=2, data_parallel_size=1, pipeline_model_parallel_size=1
            )
            weights, _ = engine.get_per_tensor_param(rollout_layout=layout)
            rollout = dict(weights)
            weights, _ = engine._get_hf_export_per_tensor_param()
            checkpoint = dict(weights)
        prefix = "language_model.model.layers.0.block_sparse_moe.experts"
        expected = {}
        for expert in range(4):
            expected[f"{prefix}.{expert}.w1.weight"] = packed["gate_up_proj"][expert, :, :2].t().contiguous()
            expected[f"{prefix}.{expert}.w3.weight"] = packed["gate_up_proj"][expert, :, 2:].t().contiguous()
            expected[f"{prefix}.{expert}.w2.weight"] = packed["down_proj"][expert].t().contiguous()
        assert set(rollout) == {key for key in expected if int(key.split(".experts.")[1].split(".")[0]) // 2 == rank}
        for key, tensor in rollout.items():
            torch.testing.assert_close(tensor, expected[key], rtol=0, atol=0)
        expected["checkpoint_buffer"] = torch.tensor([0.125])
        assert checkpoint.keys() == expected.keys()
        for key, tensor in checkpoint.items():
            torch.testing.assert_close(tensor, expected[key], rtol=0, atol=0)
        if rank == 0:
            save_file(checkpoint, output)
    finally:
        dist.destroy_process_group()


def test_kimi_hf_export_contains_every_expert_independent_of_rollout(tmp_path):
    output = tmp_path / "model.safetensors"
    mp.spawn(_packed_export_worker, args=((tmp_path / "store").as_uri(), str(output)), nprocs=2, join=True)
    weights = load_file(output)
    assert len(weights) == 13
    assert all("__verl_packed_local__" not in key for key in weights)


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("expanded", [True, False])
@pytest.mark.parametrize("temperature", [0.7, 1.0, 0.0])
def test_kimi_batch_invariant_matches_fp32_sampler(packed, expanded, temperature):
    engine = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
    engine.engine_config = SimpleNamespace(batch_invariant=True)
    engine.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k31"))
    engine._gather_and_unpad_packed = lambda value, pad_size: value
    ids = torch.nested.as_nested_tensor([torch.tensor([1, 2, 3])], layout=torch.jagged)
    batch = TensorDict({"input_ids": ids}, batch_size=[1])
    tu.assign_non_tensor(batch, use_remove_padding=packed)
    torch.manual_seed(7)
    size = 5 if expanded else 3
    logits = (torch.randn(1, size, 7) * 3).to(torch.bfloat16).requires_grad_()
    labels = torch.tensor([2, 3, 1])
    temperatures = torch.full((3,), temperature)
    output_args = {
        "temperature_is_one": temperature == 1.0,
        "input_ids_rmpad_rolled": labels,
        "temperature_rmpad": temperatures,
        "temperature": torch.tensor([temperature]),
        "pad_size": 0,
    }
    positions = torch.tensor([0, 3, 4]) if expanded else torch.arange(3)
    if expanded:
        output_args["logits_to_input_indices"] = positions.unsqueeze(0)
    result = engine.prepare_model_outputs(SimpleNamespace(logits=logits), output_args, batch, None)[
        "log_probs"
    ].values()
    divisor = temperature if temperature >= 1e-5 else 1.0
    expected = (logits[0, positions].float() / divisor).log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    result.sum().backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("policy", [True, False])
def test_forward_only_kimi_residency_respects_cpu_offload_policy(policy, monkeypatch):
    engine = FSDPEngine.__new__(FSDPEngine)
    engine.engine_config = SimpleNamespace(forward_only=True)
    engine.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k31"))
    engine._uses_fsdp2_cpu_offload_policy = policy
    engine.module = torch.nn.Linear(2, 2)
    loaded, offloaded = [], []
    monkeypatch.setattr(transformer_impl, "get_device_name", lambda: "cuda")
    monkeypatch.setattr(transformer_impl, "load_fsdp_model_to_gpu", lambda module: loaded.append(module))
    monkeypatch.setattr(transformer_impl, "offload_fsdp_model_to_cpu", lambda module, **kw: offloaded.append(module))
    engine.to("cuda", model=True, optimizer=False, grad=False)
    engine.to("cpu", model=True, optimizer=False, grad=False)
    assert len(loaded) == (0 if policy else 1)
    assert offloaded == [engine.module]


def test_kimi_processor_template_assignment_reaches_native_processor():
    class NativeProcessor:
        chat_template = "old"

        def apply_chat_template(self):
            return self.chat_template

    native = NativeProcessor()
    adapter = KimiK31Adapter(native)
    adapter.chat_template = "custom"
    assert native.chat_template == "custom"
    assert adapter.apply_chat_template() == "custom"
