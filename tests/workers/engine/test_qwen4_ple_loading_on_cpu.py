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

"""CPU distributed regression tests for opt-in PLE initialization."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import StateDictOptions
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard


def _load_helper():
    path = Path(__file__).resolve().parents[3] / "verl/workers/engine/fsdp/qwen4_ple.py"
    spec = importlib.util.spec_from_file_location("ple_loader_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _worker(rank, world, rendezvous):
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world)
    try:
        mesh = init_device_mesh("cpu", (2, 2))
        ple = _load_helper()
        loader = ple.load_state_dict_with_sharded_ple
        name = "layer.ple.ple_embedding.ngram_embedding.weight"
        options = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, cpu_offload=True)
        original_broadcast = dist.broadcast
        from torch.distributed.checkpoint.state_dict import set_model_state_dict

        for rows in (7, 1):
            for dtype in (torch.float32, torch.bfloat16):
                source = torch.arange(rows * 3, dtype=torch.float32).reshape(rows, 3)
                shard_rows = (rows + 1) // 2
                start = min(rows, mesh.get_coordinate()[1] * shard_rows)
                stop = min(rows, start + shard_rows)
                local = torch.full((stop - start, 3), -1, dtype=dtype)
                param = DTensor.from_local(
                    local, mesh, [Replicate(), Shard(0)], shape=source.shape, stride=source.stride()
                )
                model = torch.nn.Module()
                model.layer = torch.nn.Module()
                model.layer.ple = torch.nn.Module()
                model.layer.ple.ple_embedding = torch.nn.Module()
                model.layer.ple.ple_embedding.ngram_embedding = torch.nn.Module()
                model.layer.ple.ple_embedding.ngram_embedding.register_parameter("weight", torch.nn.Parameter(param))
                model.register_parameter("ordinary", torch.nn.Parameter(torch.zeros(2)))
                full = {name: source, "ordinary": torch.tensor([5.0, 9.0])} if rank == 0 else {}
                seen = []

                def broadcast(tensor, *args, seen=seen, **kwargs):
                    seen.append(tensor.numel() * tensor.element_size())
                    return original_broadcast(tensor, *args, **kwargs)

                def regular_load(module, state, **kwargs):
                    assert name not in state
                    return set_model_state_dict(module, state, **kwargs)

                with (
                    patch.object(dist, "broadcast", broadcast),
                    # Simulate the Ascend DTensor detach failure after device migration.
                    patch.object(DTensor, "detach", side_effect=RuntimeError("DTensor detach device mismatch")),
                    patch("torch.distributed.checkpoint.state_dict.set_model_state_dict", regular_load),
                ):
                    loader(model, full, options=options, chunk_bytes=24)
                actual = dict(model.named_parameters())[name].to_local()
                torch.testing.assert_close(actual, source[start:stop].to(dtype))
                assert actual.dtype == dtype
                torch.testing.assert_close(model.ordinary, torch.tensor([5.0, 9.0]))
                assert seen and max(seen) <= 24

                if rows == 7:
                    # VP splits rows 4+3, while the three checkpoint parts use 3+3+1.
                    # The second part therefore needs live data from two owners.
                    with torch.no_grad():
                        actual.add_(1)
                    parts = list(
                        ple.iter_ple_shards(
                            name, dict(model.named_parameters())[name], str(Path(rendezvous).parent), "cpu"
                        )
                    )
                    prefix = name.removesuffix(".weight")
                    assert [key for key, _ in parts] == [f"{prefix}.shard_{i}.weight" for i in range(3)]
                    torch.testing.assert_close(torch.cat([part for _, part in parts]), (source + 1).bfloat16())

                # A missing CPU source must fail on all ranks before tensor broadcasts.
                with pytest.raises(ValueError, match="State dict mismatch"):
                    loader(model, {}, options=options, chunk_bytes=24)

                # Ordinary missing keys must not be silently swallowed by strict=False.
                missing_regular = {name: source} if rank == 0 else {}
                with pytest.raises(ValueError, match="ordinary"):
                    loader(model, missing_regular, options=options, chunk_bytes=24)

        # Replicated PLE is explicitly unsupported: there is no bounded local shard.
        model.layer.ple.ple_embedding.ngram_embedding.weight = torch.nn.Parameter(torch.zeros(1, 3))
        with pytest.raises(ValueError, match="row-sharded"):
            loader(model, {}, options=options)
    finally:
        dist.destroy_process_group()


def test_ple_streaming_distributed(tmp_path):
    keys = {
        f"layer.ple.ple_embedding.ngram_embedding.shard_{i}.weight": torch.zeros(rows, 3, dtype=torch.bfloat16)
        for i, rows in enumerate((3, 3, 1))
    }
    save_file(keys, tmp_path / "weights.safetensors")
    index = {"weight_map": dict.fromkeys(keys, "weights.safetensors")}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    mp.spawn(_worker, args=(4, str(tmp_path / "rendezvous")), nprocs=4, join=True)
