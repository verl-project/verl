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
"""Standalone rollout startup with rank-zero TCPStore ownership."""

import asyncio
import errno
import socket
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import ray
import torch
import torch.distributed as dist

from verl.single_controller.base.worker import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, base
from verl.utils.distributed.distributed import initialize_global_process_group_ray
from verl.workers.config import RolloutConfig
from verl.workers.rollout import replica as replica_module
from verl.workers.rollout.replica import RolloutReplica


class _Replica(RolloutReplica):
    def __init__(self, rank=0, worker_cls=None):
        self.config = RolloutConfig(name="vllm")
        self.replica_rank = rank
        self.worker_cls = worker_cls
        self.name_suffix = ""
        self.is_reward_model = self.is_teacher_model = False
        self.nnodes = self.gpus_per_replica_node = 1
        self.workers = []

    def get_ray_class_with_init_args(self):
        return RayClassWithInitArgs(self.worker_cls, self.replica_rank)

    async def launch_servers(self):
        raise AssertionError("prepare_standalone must not launch servers")


def test_standalone_subpools_bind_independent_stores(monkeypatch):
    """Two concurrent replicas must each use their own rank-zero listener for Gloo."""

    @ray.remote
    class GlooWorker(Worker):
        def __init__(self, replica_rank):
            super().__init__()
            addr, port = self.get_master_addr_port()
            if self.rank == 0:
                assert self.master_tcp_store.port == int(port) > 0
                family = socket.AF_INET6 if ":" in addr else socket.AF_INET
                with socket.socket(family) as competitor, pytest.raises(OSError) as exc:
                    competitor.bind((addr, int(port)))
                assert exc.value.errno == errno.EADDRINUSE
            initialize_global_process_group_ray(timeout_second=60, backend="cpu:gloo")
            try:
                value = torch.tensor(10 * replica_rank + self.rank + 1)
                dist.all_reduce(value)
                self.result = (addr, port, value.item())
            finally:
                dist.destroy_process_group()

        def read(self):
            return self.result

    monkeypatch.setattr(
        replica_module, "get_platform", lambda: SimpleNamespace(supports_colocated_worker_groups=lambda: False)
    )
    ray.init(num_cpus=4, include_dashboard=False)
    try:
        pools = base.split_resource_pool(RayResourcePool([4], use_gpu=False, max_colocate_count=1), 2)
        replicas = [_Replica(rank, GlooWorker) for rank in range(2)]

        async def prepare():
            await asyncio.gather(
                *(replica.prepare_standalone(pool) for replica, pool in zip(replicas, pools, strict=True))
            )

        asyncio.run(prepare())
        results = ray.get([worker.read.remote() for replica in replicas for worker in replica.workers], timeout=30)
        assert [item[2] for item in results] == [3, 3, 23, 23]
        assert results[0] == results[1] and results[2] == results[3]
        assert results[0][:2] != results[2][:2]
    finally:
        ray.shutdown()


@pytest.mark.parametrize("owned", [True, False])
@pytest.mark.parametrize("outcome", ["cancel", "discovery-error", "constructor-error", "constructor-timeout"])
def test_standalone_startup_cleanup(monkeypatch, owned, outcome):
    """Hold rank-zero discovery open until the event loop schedules cancellation or failure."""
    replica = _Replica()
    pool = RayResourcePool([2], use_gpu=False)
    pool.pgs = [SimpleNamespace(bundle_count=2)]
    manager = Mock(resource_pool_dict={"rollout_pool_0": pool})
    monkeypatch.setattr(replica_module, "ResourcePoolManager", lambda **kwargs: manager)
    monkeypatch.setattr(
        replica_module, "get_platform", lambda: SimpleNamespace(supports_colocated_worker_groups=lambda: False)
    )
    monkeypatch.setattr(base, "sort_placement_group_by_node_ip", lambda groups: groups)
    monkeypatch.setattr(base, "MasterEndpointMetadata", Mock())
    monkeypatch.setattr(ray, "get_runtime_context", lambda: SimpleNamespace(namespace="test"))
    submitted, cleaned = [], []
    monkeypatch.setattr(ray, "kill", cleaned.append)
    monkeypatch.setattr(replica_module, "remove_placement_group", cleaned.append)

    def submit(self, **kwargs):
        worker = Mock()
        submitted.append(worker)
        return worker

    def get(ref, **kwargs):
        if isinstance(ref, list):
            # Worker setup and Gloo initialization can outlast endpoint discovery.
            assert kwargs["timeout"] == dist.default_pg_timeout.total_seconds() + 300
            if outcome == "constructor-timeout":
                raise ray.exceptions.GetTimeoutError(outcome)
            if outcome == "constructor-error":
                raise RuntimeError(outcome)
        return "localhost", "12345"

    monkeypatch.setattr(RayClassWithInitArgs, "__call__", submit)
    monkeypatch.setattr(ray, "get", get)

    async def scenario():
        loop = asyncio.get_running_loop()
        waiting = asyncio.Event()
        resume = threading.Event()

        def wait(refs, **kwargs):
            loop.call_soon_threadsafe(waiting.set)
            assert kwargs["timeout"] == 300
            assert resume.wait(timeout=10), "the event loop was blocked during endpoint discovery"
            if outcome == "discovery-error":
                raise RuntimeError(outcome)
            return refs[:1], refs[1:]

        monkeypatch.setattr(ray, "wait", wait)
        task = asyncio.create_task(replica.prepare_standalone(None if owned else pool))
        try:
            await asyncio.wait_for(waiting.wait(), timeout=5)
            assert len(submitted) == 1 and not task.done()
            if outcome == "cancel":
                for _ in range(2):
                    task.cancel()
                    await asyncio.sleep(0)
                    assert not task.done() and not cleaned
        finally:
            resume.set()
        if outcome == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            error = ray.exceptions.GetTimeoutError if outcome == "constructor-timeout" else RuntimeError
            with pytest.raises(error, match=outcome):
                await task

    pg = pool.pgs[0]
    asyncio.run(scenario())
    assert len(submitted) == (1 if outcome == "discovery-error" else 2)
    assert cleaned == submitted + ([pg] if owned else [])
    assert pool.pgs == (None if owned else [pg])
    assert replica.workers == []
