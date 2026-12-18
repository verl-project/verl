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

"""Exercise a trainable device VP shard after the FSDP2 whole-model CPU move."""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard


def _worker(rank, rendezvous):
    import torch_npu  # noqa: F401

    from verl.workers.engine.fsdp.qwen4_ple import restore_ple_device

    torch.npu.set_device(rank)
    dist.init_process_group("hccl", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("npu", (2,))
        model = nn.Module()
        model.layer = nn.Module()
        model.layer.ple = nn.Module()
        model.layer.ple.ple_embedding = nn.Module()
        table = nn.Embedding(32, 8, device="meta")
        model.layer.ple.ple_embedding.ngram_embedding = table
        source = torch.arange(128, dtype=torch.float32).view(16, 8) + rank * 128
        table.weight = nn.Parameter(DTensor.from_local(source.to("npu"), mesh, [Shard(0)]))
        model.ordinary = nn.Embedding(32, 8, device="meta")
        model.ordinary.weight = nn.Parameter(DTensor.from_local(source.to("npu"), mesh, [Shard(0)]))

        model.to("cpu")
        assert table.weight.device.type == "cpu" and table.weight.device_mesh.device_type == "npu"
        restore_ple_device(model)
        assert model.ordinary.weight.device.type == "cpu"
        assert table.weight.device == torch.device("npu", rank)
        assert table.weight.device_mesh == mesh and table.weight.placements == (Shard(0),)
        torch.testing.assert_close(table.weight.to_local().cpu(), source)

        optimizer = torch.optim.AdamW(table.parameters(), lr=0.01, weight_decay=0.0, foreach=False)
        ids = torch.tensor([2, 2, 4, 8], device="npu")
        nn.functional.embedding(ids, table.weight.to_local()).sum().backward()
        expected = torch.zeros_like(source)
        expected[2] = 2
        expected[4] = expected[8] = 1
        torch.testing.assert_close(table.weight.grad.to_local().cpu(), expected)
        optimizer.step()
        torch.testing.assert_close(table.weight.to_local().cpu(), source - 0.01 * expected.sign())
    finally:
        dist.destroy_process_group()


def test_ple_device_after_offload(tmp_path):
    pytest.importorskip("torch_npu")
    if torch.npu.device_count() < 2:
        pytest.skip("Requires two Ascend NPUs")
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True)
