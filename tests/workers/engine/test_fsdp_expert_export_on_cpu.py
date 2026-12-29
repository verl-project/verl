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

import math
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.distributed.tensor.placement_types import _StridedShard

from verl.workers.engine.fsdp.utils.fsdp_utils import unfuse_moe_params
from verl.workers.engine.fsdp.utils.moe_weight_export import materialize_rollout_params, stream_expert_weights


def _check_weights(name, param, full, batch_size, model_type="qwen3_moe"):
    # Keep the outputs alive to catch accidental reuse of a previous batch.
    with patch.object(DTensor, "full_tensor", side_effect=AssertionError("gathered a whole layer")):
        actual = list(materialize_rollout_params({name: param}, "cpu", model_type))
    expected = unfuse_moe_params([(name, full)], model_type)
    for (key, weight), (ref_key, ref) in zip(actual, expected, strict=True):
        assert key == ref_key
        assert weight.untyped_storage().nbytes() <= batch_size * full[0].nbytes
        torch.testing.assert_close(weight, ref, rtol=0, atol=0)


def _check_export(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4)
    try:
        mesh = DeviceMesh("cpu", [[2, 0], [3, 1]], mesh_dim_names=("efsdp", "ep"))
        fsdp, ep = mesh.get_coordinate()
        row_mesh = DeviceMesh("cpu", [[0], [1], [2], [3]], mesh_dim_names=("efsdp", "ep"))
        for suffix, shape in [("gate_up_proj", (8, 6, 5)), ("down_proj", (8, 5, 3))]:
            name = f"model.layers.0.mlp.experts.{suffix}"
            dtype = torch.bfloat16 if suffix == "down_proj" else torch.float32
            full = torch.arange(math.prod(shape), dtype=dtype).reshape(shape)
            owned = full.chunk(2)[ep]
            for placements, local, batch_size in [
                ((Shard(1), Shard(0)), owned.chunk(2, dim=1)[fsdp], 4),
                ((Shard(2), Shard(0)), owned.chunk(2, dim=2)[fsdp], 4),
                ((_StridedShard(0, split_factor=2), Shard(0)), owned.chunk(2)[fsdp], 2),
                ((Replicate(), Shard(0)), owned, 4),
                ((Shard(1), Replicate()), full.chunk(2, dim=1)[fsdp], 4),
                ((Shard(1), Shard(2)), full.chunk(2, dim=1)[fsdp].chunk(2, dim=2)[ep], 2),
            ]:
                param = DTensor.from_local(local.clone(), mesh, placements, shape=full.shape, stride=full.stride())
                with patch.object(dist, "broadcast", wraps=dist.broadcast) as broadcast:
                    _check_weights(name, param, full, batch_size)
                if placements == (Shard(1), Shard(0)):
                    assert broadcast.call_count == 4  # one broadcast per rank, not per expert

            # EP=1. Four peers, seven experts: 2 + 2 + 2 + 1, including empty tail shards.
            data = full[:7]
            for dim in (1, 2):
                param = distribute_tensor(data, row_mesh, (Shard(dim), Shard(0)))
                with patch.object(dist, "broadcast", wraps=dist.broadcast) as broadcast:
                    _check_weights(name, param, data, 2, "deepseek_v4")
                width = math.ceil(data.size(dim) / 4)
                assert broadcast.call_count == 4 * math.ceil(data.size(dim) / width)

            layout = (Shard(1), Replicate())
            local = full.chunk(2, dim=1)[fsdp].clone()
            param = DTensor.from_local(local, mesh, layout, shape=full.shape, stride=full.stride())
            for key, model in [(name, "gpt_oss"), ("model.dense.weight", "qwen3_moe")]:
                [(out_name, packed)] = materialize_rollout_params({key: param}, "cpu", model)
                assert out_name == key
                torch.testing.assert_close(packed, full)
            first = next(stream_expert_weights(name, param, "cpu", max_chunk_bytes=1))
            assert first[1].untyped_storage().nbytes() == full[0].nbytes
            # One malformed shard stops its entire group before the first payload broadcast.
            bad = DTensor.from_local(local[:0] if fsdp else local, mesh, layout, shape=full.shape, stride=full.stride())
            with pytest.raises(ValueError, match="shard shape"):
                list(stream_expert_weights(name, bad, "cpu"))
    finally:
        dist.destroy_process_group()


def test_stream_experts(tmp_path):
    mp.start_processes(_check_export, args=((tmp_path / "init").as_uri(),), nprocs=4, start_method="fork")
