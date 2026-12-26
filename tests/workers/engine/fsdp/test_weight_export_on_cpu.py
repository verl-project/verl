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

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine


def _check_weight_export(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        full = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        module = torch.nn.Linear(4, 6, bias=False)
        module.weight = torch.nn.Parameter(full.clone())
        module.alias = module.weight
        module.register_buffer("scale", torch.tensor(0.5))
        module.register_buffer("scratch", torch.zeros(1), persistent=False)
        fully_shard(module, mesh=mesh)

        engine = FSDPEngine.__new__(FSDPEngine)
        engine.module = module
        engine.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="test"), lora={})
        engine._rollout_weight_quantizer = None
        engine._is_offload_param = engine._uses_fsdp2_cpu_offload_policy = False
        device = torch.device("cpu")
        with (
            patch.object(transformer_impl, "get_device_id", return_value=device),
            patch.object(transformer_impl, "log_gpu_memory_usage"),
        ):
            stream, _ = engine.get_per_tensor_param()
            weights = dict(stream)
            torch.testing.assert_close(weights["weight"], full)
            torch.testing.assert_close(weights["alias"], full)
            assert "scratch" not in weights

            def export(state, *, device):
                assert device == torch.device("cpu")
                assert state.keys() == {"weight", "alias", "scale"}
                assert state["weight"] is state["alias"] is module.weight
                torch.testing.assert_close(state["weight"].to_local(), full.chunk(2)[rank])
                assert state["scale"] is module.scale
                yield "exported.scale", state["scale"]

            module.iter_checkpoint_weights = export
            stream, _ = engine.get_per_tensor_param()
            [(name, tensor)] = stream
            assert name == "exported.scale" and tensor is module.scale
    finally:
        dist.destroy_process_group()


def test_fsdp2_exports_full_weights_or_delegates_local_shards(tmp_path):
    torch.multiprocessing.spawn(_check_weight_export, args=(str(tmp_path / "weight_export"),), nprocs=2)


@pytest.mark.parametrize("native", [False, True])
def test_merged_lora_export_owns_weights_after_restore(monkeypatch, native):
    module = torch.nn.Module()
    module.layer = torch.nn.Module()
    module.layer.mlp = torch.nn.Module()
    module.layer.mlp.experts = torch.nn.Module()
    packed = torch.nn.Parameter(torch.ones(2, 4, 3))
    module.layer.mlp.experts.gate_up_proj = packed
    key = "layer.mlp.experts.gate_up_proj"
    if native:
        module.iter_checkpoint_weights = lambda state, *, device: [("exported.weight", state[key])]
    engine = object.__new__(FSDPEngine)
    engine.module = module
    engine._is_lora = True
    engine._is_offload_param = False
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: torch.device("cpu"))
    monkeypatch.setattr(transformer_impl, "merged_lora_context", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(transformer_impl, "log_gpu_memory_usage", lambda *args, **kwargs: None)

    stream, _ = engine._get_hf_export_per_tensor_param()
    weights = dict(stream)
    torch.nn.init.zeros_(packed)  # Restore the base weights before a bucket flush.
    name = "exported.weight" if native else key
    assert weights.keys() == {name}
    torch.testing.assert_close(weights[name], torch.ones_like(packed))
