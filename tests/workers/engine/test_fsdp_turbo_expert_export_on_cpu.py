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

"""Exercise the real Turbo getter without restoring packed experts."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.placement_types import _StridedShard

from verl.utils.expert_weight_shards import ExpertWeightFragment, copy_fragment_to_view
from verl.workers.engine.fsdp import fsdp_turbo_impl, transformer_impl


def _parameter(full, mesh, dim):
    fsdp_rank, ep_rank = mesh.get_coordinate()
    count = full.shape[0] // mesh["ep"].size()
    if dim == 1:
        rows = full.shape[1] // mesh["efsdp"].size()
        local = full[ep_rank * count : (ep_rank + 1) * count, fsdp_rank * rows : (fsdp_rank + 1) * rows]
        placements = (Shard(1), Shard(0))
    else:
        part = count // mesh["efsdp"].size()
        start = ep_rank * count + fsdp_rank * part
        local = full[start : start + part]
        placements = (_StridedShard(0, split_factor=mesh["ep"].size()), Shard(0))
    return DTensor.from_local(local.clone(), mesh, placements, run_check=False, shape=full.shape, stride=full.stride())


def _engine(params):
    engine = object.__new__(fsdp_turbo_impl.FSDPTurboEngineWithLMHead)
    engine.module = SimpleNamespace(state_dict=lambda: params, named_parameters=lambda: params.items())
    engine.model_config = SimpleNamespace(lora={}, hf_config=SimpleNamespace(model_type="deepseek_v4"))
    engine._uses_fsdp2_cpu_offload_policy = False
    engine._is_offload_param = True
    engine._is_lora = False
    engine._rollout_weight_quantizer = None
    return engine


def _worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=4)
    try:
        with (
            patch.object(transformer_impl, "fsdp_version", lambda module: 2),
            patch.object(transformer_impl, "log_gpu_memory_usage", lambda *args, **kwargs: None),
            patch.object(transformer_impl, "convert_weight_keys", lambda params, module: params),
            patch.object(transformer_impl, "get_device_id", lambda: "cpu"),
            patch.object(fsdp_turbo_impl, "get_device_id", lambda: "cpu"),
            patch.object(fsdp_turbo_impl, "get_device_name", lambda: "npu"),
        ):
            for efsdp in (1, 2, 4):
                mesh = init_device_mesh("cpu", (efsdp, 4 // efsdp), mesh_dim_names=("efsdp", "ep"))
                for dim in (1, 0):
                    for dtype in (torch.float32, torch.bfloat16):
                        gate_up = torch.arange(512).reshape(8, 8, 8).to(dtype)
                        down = torch.arange(256).reshape(8, 8, 4).to(dtype)
                        base = "model.layers.0.mlp.experts"
                        params = {
                            base + ".gate_up_proj": _parameter(gate_up, mesh, dim),
                            base + ".down_proj": _parameter(down, mesh, dim),
                        }
                        engine = _engine(params)
                        expected = {}
                        for expert in range(8):
                            expected[f"{base}.{expert}.gate_proj.weight"] = gate_up[expert, :4]
                            expected[f"{base}.{expert}.up_proj.weight"] = gate_up[expert, 4:]
                            expected[f"{base}.{expert}.down_proj.weight"] = down[expert]
                        target = {name: torch.zeros_like(value) for name, value in expected.items()}
                        with (
                            patch.object(DTensor, "full_tensor", side_effect=AssertionError("Full expert gather")),
                            patch.object(DTensor, "redistribute", side_effect=AssertionError("E-FSDP restore")),
                        ):
                            weights, peft_config = engine.get_per_tensor_param(expert_fragments=True)
                            assert peft_config is None
                            for name, fragment in weights:
                                assert isinstance(fragment, ExpertWeightFragment)
                                assert fragment.data.untyped_storage().nbytes() <= 4 << 20
                                copy_fragment_to_view(fragment, target[name], (0, 0))
                        for name in expected:
                            torch.testing.assert_close(target[name], expected[name], rtol=0, atol=0)
                        # The checkpoint/HF export must still produce complete tensors.
                        if dim == 1:
                            weights, _ = engine._get_hf_export_per_tensor_param()
                            for name, tensor in weights:
                                assert isinstance(tensor, torch.Tensor)
                                torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_real_turbo_getter_streams_fragments_and_preserves_hf_export(tmp_path):
    mp.start_processes(_worker, args=(str(tmp_path / "rdzv"),), nprocs=4, start_method="fork")


@pytest.mark.parametrize("reason", ["model", "device", "peft", "quantized", "no_experts", "plain_tensor", "no_ep"])
def test_fragment_capability_rejects_incompatible_actors(monkeypatch, reason):
    class EPParameter:
        device_mesh = SimpleNamespace(mesh_dim_names=("efsdp", "ep"))

    params = {"model.layers.0.mlp.experts.gate_up_proj": EPParameter()}
    engine = _engine(params)
    monkeypatch.setattr(fsdp_turbo_impl, "get_device_name", lambda: "npu")
    monkeypatch.setattr(fsdp_turbo_impl, "DTensor", EPParameter)
    assert engine.supports_expert_weight_fragments()
    if reason == "model":
        engine.model_config.hf_config.model_type = "qwen3_moe"
    elif reason == "device":
        monkeypatch.setattr(fsdp_turbo_impl, "get_device_name", lambda: "cuda")
    elif reason == "peft":
        engine.module.peft_config = {}
    elif reason == "quantized":
        engine._rollout_weight_quantizer = object()
    elif reason == "no_experts":
        params.clear()
    elif reason == "plain_tensor":
        params["model.layers.0.mlp.experts.gate_up_proj"] = torch.zeros(2, 8, 8)
    elif reason == "no_ep":
        EPParameter.device_mesh = SimpleNamespace(mesh_dim_names=("fsdp",))
    assert not engine.supports_expert_weight_fragments()
    with pytest.raises(ValueError, match="require unquantized NPU"):
        list(engine._iter_rollout_parameters({}, expert_fragments=True))


def test_turbo_export_converts_only_ordinary_weights():
    def convert(weights):
        for name, tensor in weights:
            yield name, tensor + 1

    fragment = ExpertWeightFragment("expert.weight", (2, 2), (0, 0), 0, torch.ones(2, 2))
    stream = [("before", torch.tensor(1)), (fragment.name, fragment), ("after", torch.tensor(2))]
    result = list(_engine({})._export_fragment_stream(iter(stream), convert))
    assert result == [("before", 2), (fragment.name, fragment), ("after", 3)]
