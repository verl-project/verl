# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import concurrent.futures

import pytest
import ray
import torch

from tests.checkpoint_engine.d2h_checkpoint_engine import TestD2HCheckpointEngine
from verl.checkpoint_engine import CheckpointEngineManager
from verl.checkpoint_engine import base as checkpoint_engine_base


class _FakeTicket:
    def __init__(self):
        self.committed_waited = False

    async def wait_published(self):
        return [{"d2h_publish_seconds": 1.0}]

    async def wait_committed(self):
        self.committed_waited = True
        return {"rollout_commit_seconds": 2.0}


class _StrongSyncBackend:
    support_publish_weights = False


@pytest.mark.asyncio
async def test_manager_returns_after_d2h_publish_without_waiting_for_rollout():
    manager = object.__new__(CheckpointEngineManager)
    manager.backend = "test_d2h"
    manager.backend_cls = TestD2HCheckpointEngine
    manager._update_ticket = None
    ticket = _FakeTicket()

    async def submit_update(global_steps):
        assert global_steps == 3
        return ticket

    manager.submit_update = submit_update

    metrics = await manager.update_weights(global_steps=3)

    assert metrics == {"d2h_publish_seconds": 1.0}
    assert not ticket.committed_waited


@pytest.mark.asyncio
async def test_manager_waits_for_strong_sync_commit():
    manager = object.__new__(CheckpointEngineManager)
    manager.backend = "nccl"
    manager.backend_cls = _StrongSyncBackend
    manager._update_ticket = None
    ticket = _FakeTicket()

    async def submit_update(global_steps):
        assert global_steps == 4
        return ticket

    manager.submit_update = submit_update

    metrics = await manager.update_weights(global_steps=4)

    assert metrics == {"rollout_commit_seconds": 2.0}
    assert ticket.committed_waited


@pytest.mark.asyncio
async def test_strong_sync_retry_after_failed_commit():
    """A failed coupled update raises to its caller once; a retry of the same step must not raise it
    again while waiting for the previous update."""

    class FailedTicket(_FakeTicket):
        async def wait_committed(self):
            raise RuntimeError("commit failed")

    manager = object.__new__(CheckpointEngineManager)
    manager.backend = "nccl"
    manager.backend_cls = _StrongSyncBackend
    manager._update_ticket = None
    tickets = [FailedTicket(), _FakeTicket()]

    async def submit_update(global_steps):
        return tickets.pop(0)

    manager.submit_update = submit_update

    with pytest.raises(RuntimeError, match="commit failed"):
        await manager.update_weights(global_steps=5)
    assert await manager.update_weights(global_steps=5) == {"rollout_commit_seconds": 2.0}


@pytest.mark.asyncio
async def test_strong_sync_quiesces_rollout_before_build_and_publish(monkeypatch):
    calls = []

    class FakeRayWorkerGroup:
        def __init__(self, **kwargs):
            calls.append("create_rollout_group")

        def fetch_rollout_layout(self):
            calls.append("fetch_rollout_layout")

    class FakeActorWorkerGroup:
        world_size = 1

        def update_weights(self, global_steps, mode):
            calls.append("publish")
            return ["published"]

    manager = object.__new__(CheckpointEngineManager)
    manager.backend = "nccl"
    manager.backend_cls = _StrongSyncBackend
    manager.actor_wg = FakeActorWorkerGroup()
    manager.replicas = [type("Replica", (), {"workers": ["worker"]})()]
    manager._background_loop = object()

    async def abort_replicas():
        calls.append("abort")

    async def release_kv_cache_replicas():
        calls.append("release_kv_cache")

    def build_process_group(rollout):
        calls.append("build_process_group")

    def run_coroutine_threadsafe(coro, loop):
        calls.append("schedule_commit")
        coro.close()
        return concurrent.futures.Future()

    manager.abort_replicas = abort_replicas
    manager.release_kv_cache_replicas = release_kv_cache_replicas
    manager.build_process_group = build_process_group
    monkeypatch.setattr(checkpoint_engine_base, "RayWorkerGroup", FakeRayWorkerGroup)
    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", run_coroutine_threadsafe)

    ticket = await manager.submit_update(global_steps=4)

    assert ticket.trainer_published == ["published"]
    assert calls == [
        "create_rollout_group",
        "abort",
        "release_kv_cache",
        "build_process_group",
        "fetch_rollout_layout",
        "publish",
        "schedule_commit",
    ]


@pytest.mark.asyncio
async def test_d2h_snapshot_is_published_before_rollout_consumes_it():
    ray.init(num_cpus=2)
    try:
        sender = TestD2HCheckpointEngine(bucket_size=1, is_master=True)
        receiver = TestD2HCheckpointEngine(bucket_size=1)
        metadata = [sender.prepare(), receiver.prepare()]
        actor_kwargs, rollout_kwargs = TestD2HCheckpointEngine.build_topology(1, 1, metadata)
        sender.init_process_group(**{name: values[0] for name, values in actor_kwargs.items()})
        receiver.init_process_group(**{name: values[0] for name, values in rollout_kwargs.items()})

        async def receive():
            return {name: weight async for name, weight in receiver.receive_weights(global_steps=1)}

        receive_task = asyncio.create_task(receive())
        await asyncio.sleep(0)
        assert not receive_task.done()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        source = torch.arange(8, dtype=torch.float32, device=device)
        expected = source.cpu().clone()
        await sender.send_weights(iter([("weight", source)]), global_steps=1)

        # Publishing owns an immutable CPU snapshot; later trainer mutations
        # must not alter what rollout reads.
        source.zero_()
        received = await receive_task
        assert received["weight"].device.type == "cpu"
        torch.testing.assert_close(received["weight"], expected)
    finally:
        ray.shutdown()


@pytest.mark.asyncio
async def test_delta_sharded_retry_after_failed_commit_reseeds_densely():
    """When _commit_update fails with _weights_dirty=True, the next update_weights
    call must invalidate the trainer's delta baseline so the rollout receives a full seed."""
    from collections import deque
    from types import SimpleNamespace as NS

    from verl.checkpoint_engine import delta_checkpoint_engine as delta
    from verl.workers.engine.spec import ShardSpec
    from verl.workers.engine.utils import _hf_entry_identity, hf_delta_export, prime_delta_snapshots
    from verl.workers.rollout.sglang.utils.delta_loader import apply_delta

    Delta = delta.DeltaShardedCheckpointEngine
    orig_dev = delta.get_device_name
    delta.get_device_name = lambda: "cpu"
    try:
        w = torch.zeros(4, dtype=torch.bfloat16)
        live = torch.full_like(w, -1)
        snaps = {}

        def shards():
            yield "proj.weight", w, ShardSpec(full_shape=w.shape)

        actor = NS(
            get_per_tensor_param=lambda: (iter([("proj.weight", w)]), None),
            prime_delta_snapshots=lambda: prime_delta_snapshots(shards(), snaps, pin=False),
            get_per_tensor_param_delta_shard=lambda: (hf_delta_export(shards(), snaps, _hf_entry_identity), None),
        )
        meta, data = deque(), deque()
        tx, rx = object.__new__(Delta), object.__new__(Delta)
        tx.rank, tx.is_master, tx._shard_seeded = 0, True, False
        tx.batch_gather, tx.bucket_size, tx.verify_every = 1, 1024, 0
        tx.topic, tx.encoding, tx.rollout_dtype = "cpu", "indices", w.dtype
        tx.socket = NS(send_string=lambda *a, **kw: None, send_pyobj=meta.append)
        tx._bcast_send = lambda t: data.append(t.clone())
        tx._release_staging_pool = lambda *_: None
        rx.rank = 1
        rx.socket = NS(recv_string=lambda: tx.topic, recv_pyobj=meta.popleft)
        rx._bcast_recv = lambda t: t.copy_(data.popleft())

        fail = False
        resumes = []

        def load_weights(pairs):
            for name, tensor in pairs:
                assert name == "proj.weight"
                if fail:
                    raise RuntimeError("injected apply failure")
                live.copy_(tensor)

        async def receive(step):
            for named, _ in rx.receive_weights(step):
                apply_delta(NS(load_weights=load_weights), named)

        async def resume():
            resumes.append(live.clone())

        async def noop():
            pass

        def execute_checkpoint_engine(methods):
            if methods == ["invalidate_delta_baseline"]:
                tx.invalidate_delta_baseline()
                f = asyncio.get_running_loop().create_future()
                f.set_result(None)
                return [f]
            return []

        group = NS(
            world_size=1,
            execute_checkpoint_engine=execute_checkpoint_engine,
            update_weights=lambda global_steps: [receive(global_steps)],
            resume_generation=resume,
            resume_kv_cache=noop,
        )
        m = object.__new__(CheckpointEngineManager)
        m.backend, m.backend_cls, m._update_ticket = "delta_sharded", Delta, None
        m.replicas, m.actor_wg = [group], group
        m._weights_dirty, m._applied_global_steps = False, None

        async def submit(global_steps):
            sent = asyncio.get_running_loop().create_future()
            sent.set_result(await tx.send_weights(actor, global_steps=global_steps))
            task = asyncio.create_task(m._commit_update(group, [sent], global_steps))
            return NS(wait_committed=lambda: task)

        m.submit_update = submit
        await m.update_weights(global_steps=0)
        assert torch.equal(live, w) and len(resumes) == 1

        w[1], fail = 7, True
        with pytest.raises(RuntimeError, match="injected apply failure"):
            await m.update_weights(global_steps=1)
        assert m._weights_dirty and m._applied_global_steps == 0

        fail = False
        metrics = await m.update_weights(global_steps=1)
        assert metrics["checkpoint_engine/flushes"] >= 1
        assert not m._weights_dirty
        assert m._applied_global_steps == 1
        assert len(resumes) == 2 and torch.equal(resumes[-1], w)
    finally:
        delta.get_device_name = orig_dev
