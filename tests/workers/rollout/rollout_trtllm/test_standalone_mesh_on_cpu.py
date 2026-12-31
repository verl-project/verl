# Copyright 2026 Individual Contributor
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

import asyncio
import importlib.util
import sys
import time
from datetime import timedelta
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, call

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from verl.workers.config.rollout import CheckpointEngineConfig, RolloutConfig

# The CPU environment has no NVML bindings. Device UUIDs are stubbed below.
with pytest.MonkeyPatch.context() as patch:
    if importlib.util.find_spec("pynvml") is None:
        patch.setitem(sys.modules, "pynvml", ModuleType("pynvml"))
    from verl.workers.rollout.trtllm import trtllm_rollout as trtllm


def _make_adapter(monkeypatch, rank, *, vlm=True, free_cache_engine=True, device_mesh=None):
    monkeypatch.setenv("RANK", str(rank))
    ray = Mock()
    ray.get_gpu_ids.return_value = [rank]
    ray.util.get_node_ip_address.return_value = "127.0.0.1"
    actor = ray.get_actor.return_value
    actor.get_server_address.remote = AsyncMock(return_value=("127.0.0.1", 8000))
    # Give the two replicas different answers to detect cross-replica broadcasts.
    actor.supports_partial_loading.remote = AsyncMock(return_value=rank < 2)
    monkeypatch.setattr(trtllm, "ray", ray)
    monkeypatch.setattr(trtllm, "AsyncTRTLLMHttpAdapter", Mock(return_value=AsyncMock()))
    monkeypatch.setattr(trtllm, "get_device_uuid", lambda gpu: f"gpu-{gpu}")
    monkeypatch.setattr(trtllm, "get_torch_device", Mock())
    monkeypatch.setattr(trtllm, "reduce_tensor", lambda tensor: tensor.numel())

    config = RolloutConfig(
        name="trtllm",
        tensor_model_parallel_size=2,
        free_cache_engine=free_cache_engine,
        checkpoint_engine=CheckpointEngineConfig(update_weights_bucket_megabytes=1),
    )
    model = SimpleNamespace(hf_config=SimpleNamespace(vision_config={}) if vlm else SimpleNamespace())
    return trtllm.ServerAdapter(config, model, device_mesh, replica_rank=rank // 2)


def _weights():
    # Only partial loading splits these weights across two 1 MiB buckets.
    return [("a", torch.empty(1024 * 1024, dtype=torch.uint8)), ("b", torch.empty(1))]


def _assert_server_init(rank):
    if rank % 2 == 0:
        trtllm.ray.get_actor.assert_called_once_with(f"trtllm_server_{rank // 2}")
        trtllm.AsyncTRTLLMHttpAdapter.assert_called_once()
    else:
        trtllm.ray.get_actor.assert_not_called()
        trtllm.AsyncTRTLLMHttpAdapter.assert_not_called()


def _mock_mesh(monkeypatch, rank):
    mesh = MagicMock(mesh_dim_names=("dp", "infer_tp", "infer_pp"))
    dims = {key: Mock() for key in ("dp", "exclude_dp", ("infer_tp", "infer_pp"))}
    mesh.__getitem__.side_effect = dims.__getitem__
    mesh["dp"].get_local_rank.return_value = rank // 2
    mesh["exclude_dp"].get_local_rank.return_value = rank % 2
    monkeypatch.setattr(trtllm, "init_device_mesh", Mock(return_value=mesh))
    monkeypatch.setattr(trtllm, "dist", Mock())
    trtllm.dist.is_initialized.return_value = True
    trtllm.dist.get_world_size.return_value = 4
    trtllm.dist.get_global_rank.return_value = rank // 2 * 2
    return mesh


@pytest.mark.asyncio
@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("vlm", [True, False])
async def test_standalone_update_weights(monkeypatch, rank, vlm):
    mesh = _mock_mesh(monkeypatch, rank)
    adapter = _make_adapter(monkeypatch, rank, vlm=vlm)
    replica_group = mesh["exclude_dp"].get_group.return_value
    leader = rank % 2 == 0
    supports_partial_loading = rank < 2

    def broadcast(flag, src, group):
        assert src == rank // 2 * 2
        assert group is replica_group
        if leader:
            assert flag.item() == supports_partial_loading
        else:
            flag.fill_(supports_partial_loading)

    trtllm.dist.broadcast.side_effect = broadcast
    adapter.update_weights_from_ipc_handles = AsyncMock()
    for _ in range(2):
        await adapter.update_weights(_weights())

    assert adapter.hybrid_device_mesh is mesh
    assert adapter.is_leader_rank is leader
    trtllm.init_device_mesh.assert_called_once_with(
        "cpu", mesh_shape=(2, 2, 1), mesh_dim_names=("dp", "infer_tp", "infer_pp")
    )
    _assert_server_init(rank)
    buckets = 2 if not vlm or supports_partial_loading else 1
    assert adapter.update_weights_from_ipc_handles.await_count == 2 * buckets
    assert trtllm.dist.broadcast.call_count == (2 if vlm else 0)
    assert trtllm.dist.barrier.call_args_list == [call(group=replica_group)] * 2
    query = trtllm.ray.get_actor.return_value.supports_partial_loading.remote
    assert query.await_count == int(leader and vlm)


@pytest.mark.asyncio
@pytest.mark.parametrize("rank", [2, 3])
@pytest.mark.parametrize("operation", ["weights", "kv_cache", "release"])
async def test_standalone_cache_management_before_update(monkeypatch, rank, operation):
    mesh = _mock_mesh(monkeypatch, rank)
    adapter = _make_adapter(monkeypatch, rank)
    http = trtllm.AsyncTRTLLMHttpAdapter.return_value
    if operation == "release":
        await adapter.release()
    else:
        await adapter.resume([operation])

    assert adapter.hybrid_device_mesh is mesh
    _assert_server_init(rank)
    if operation == "kv_cache":
        trtllm.dist.barrier.assert_called_once_with(group=mesh["exclude_dp"].get_group.return_value)
    else:
        trtllm.dist.barrier.assert_not_called()
    if rank == 2:
        if operation == "release":
            http.release_memory_occupation.assert_awaited_once_with(tags=adapter.get_full_tags())
        else:
            tags = adapter._WEIGHTS_TAGS if operation == "weights" else ["kv_cache"]
            http.resume_memory_occupation.assert_awaited_once_with(tags=tags)


@pytest.mark.asyncio
async def test_standalone_mesh_is_lazy(monkeypatch):
    _mock_mesh(monkeypatch, rank=0)
    adapter = _make_adapter(monkeypatch, rank=0, free_cache_engine=False)
    assert adapter.hybrid_device_mesh is None
    await adapter.resume(["kv_cache"])
    await adapter.release()
    trtllm.init_device_mesh.assert_not_called()
    trtllm.dist.barrier.assert_not_called()
    trtllm.ray.get_actor.assert_not_called()


@pytest.mark.asyncio
async def test_leader_query_is_not_collective(monkeypatch):
    _mock_mesh(monkeypatch, rank=0)
    adapter = _make_adapter(monkeypatch, rank=0)
    assert adapter.hybrid_device_mesh is None
    assert await adapter.get_supports_partial_loading()
    trtllm.init_device_mesh.assert_not_called()


@pytest.mark.asyncio
async def test_hybrid_reuses_cpu_mesh(monkeypatch):
    mesh = _mock_mesh(monkeypatch, rank=2)
    device_mesh = Mock(mesh_dim_names=mesh.mesh_dim_names)
    device_mesh.mesh.shape = (2, 2, 1)
    adapter = _make_adapter(monkeypatch, rank=2, device_mesh=device_mesh)
    assert adapter.hybrid_device_mesh is mesh
    await adapter.update_weights([])
    trtllm.init_device_mesh.assert_called_once()
    trtllm.ray.get_actor.assert_called_once_with("trtllm_server_1")


@pytest.mark.asyncio
async def test_invalid_standalone_world_size(monkeypatch):
    _mock_mesh(monkeypatch, rank=0)
    trtllm.dist.get_world_size.return_value = 3
    adapter = _make_adapter(monkeypatch, rank=0)
    with pytest.raises(AssertionError, match="world_size.*3.*divisible.*infer_tp.*2.*infer_pp.*1"):
        await adapter.update_weights([])
    trtllm.init_device_mesh.assert_not_called()
    trtllm.ray.get_actor.assert_not_called()


def _gloo_worker(rank, world_size, rendezvous):
    torch.set_num_threads(1)
    with pytest.MonkeyPatch.context() as monkeypatch:
        adapter = _make_adapter(monkeypatch, rank)
        dist.init_process_group(
            "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=30)
        )
        try:
            asyncio.run(adapter.update_weights(_weights()))
            assert adapter.is_leader_rank == (rank % 2 == 0)
            _assert_server_init(rank)
            if adapter.is_leader_rank:
                *buckets, finalize = adapter._adapter.update_weights.await_args_list
                assert len(buckets) == (2 if rank == 0 else 1)
                for bucket in buckets:
                    assert set(bucket.args[0]) == {f"gpu-{rank}", f"gpu-{rank + 1}"}
                assert finalize == call(None)
        finally:
            dist.destroy_process_group()


def test_standalone_vlm_update_with_gloo(tmp_path):
    """Two TP ranks per replica must gather weights only to their own leader."""
    world_size = 4
    rendezvous = (tmp_path / "gloo").as_uri()
    context = mp.spawn(_gloo_worker, args=(world_size, rendezvous), nprocs=world_size, join=False)
    # DeviceMesh subgroups can have a longer timeout than the default process group.
    deadline = time.monotonic() + 90
    while not context.join(timeout=max(0.0, deadline - time.monotonic())):
        if time.monotonic() >= deadline:
            for process in context.processes:
                if process.is_alive():
                    process.kill()
                process.join()
            pytest.fail("Timed out waiting for standalone Gloo weight sync")
