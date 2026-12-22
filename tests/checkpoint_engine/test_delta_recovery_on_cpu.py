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
"""Exercise the real manager, delta wire format and SGLang loader without accelerators."""

import asyncio
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from verl.checkpoint_engine import base
from verl.checkpoint_engine import delta_checkpoint_engine as delta
from verl.workers.engine.spec import ShardSpec
from verl.workers.engine.utils import _hf_entry_identity, hf_delta_export, prime_delta_snapshots
from verl.workers.rollout.sglang.utils.delta_loader import apply_delta
from verl.workers.rollout.sglang.utils.sglang_utils import DeltaFlushError, apply_delta_flushes, gather_delta_handles


@pytest.mark.parametrize("fail_step, retry_step", [(0, 0), (1, 1), (1, 2)])
@pytest.mark.asyncio
async def test_failed_apply_reseeds_before_resume(monkeypatch, fail_step, retry_step):
    # Three parameters, one per flush. Fail on the second after the first landed.
    weights = {name: torch.zeros(4, dtype=torch.bfloat16) for name in "abc"}
    live = {name: torch.full_like(w, -1) for name, w in weights.items()}
    snapshots = {}

    def shards():
        for name, w in weights.items():
            yield name, w, ShardSpec(full_shape=w.shape)

    actor = SimpleNamespace(
        get_per_tensor_param=lambda: (iter(weights.items()), None),
        prime_delta_snapshots=lambda: prime_delta_snapshots(shards(), snapshots, pin=False),
        get_per_tensor_param_delta_shard=lambda: (hf_delta_export(shards(), snapshots, _hf_entry_identity), None),
    )
    meta, data = deque(), deque()
    monkeypatch.setattr(delta, "get_device_name", lambda: "cpu")
    tx, rx = (delta.DeltaShardedCheckpointEngine(bucket_size=1) for _ in range(2))
    tx.rank, rx.rank, tx.is_master = 0, 1, True
    tx.socket = SimpleNamespace(send_string=lambda *a, **kw: None, send_pyobj=meta.append)
    tx._bcast_send = lambda t: data.append(t.clone())
    tx._release_staging_pool = Mock()
    rx.socket = SimpleNamespace(recv_string=lambda: tx.topic, recv_pyobj=meta.popleft)
    rx._bcast_recv = lambda t: t.copy_(data.popleft())
    failed = False
    attempts, resumed = [], []

    def load_weights(pairs):
        for name, tensor in pairs:
            if failed and name == "b":
                raise RuntimeError("injected apply failure")
            live[name].copy_(tensor)

    async def apply(named):
        apply_delta(SimpleNamespace(load_weights=load_weights), named)

    server = SimpleNamespace(
        begin_weight_update=AsyncMock(), end_weight_update=AsyncMock(), update_weights_from_tensor=apply
    )

    def receive(global_steps):
        return apply_delta_flushes(rx.receive_weights(global_steps), lambda named, flush_cache: named, server)

    async def resume():
        torch.testing.assert_close(live, weights, rtol=0, atol=0)
        resumed.append(manager._applied_global_steps)

    async def send(global_steps):
        metrics = await tx.send_weights(actor, global_steps)
        attempts.append([m["encoding"] for m in meta if not m["terminal_empty"]])
        return metrics

    def publish(global_steps, mode):
        return [send(global_steps)]

    def group(engine, update):
        def execute(method):
            assert len(method) == 1
            return [asyncio.to_thread(getattr(engine, method[0]))]

        engine.finalize = Mock()
        return SimpleNamespace(
            world_size=1, execute_checkpoint_engine=execute, update_weights=update, fetch_rollout_layout=Mock()
        )

    rollout = group(rx, lambda global_steps: [receive(global_steps)])
    monkeypatch.setattr(base, "RayWorkerGroup", lambda **kw: rollout)
    replica = SimpleNamespace(
        workers=[],
        config=SimpleNamespace(external_kv_cache_invalidation=None),
        abort_all_requests=AsyncMock(),
        release_kv_cache=AsyncMock(),
        resume_kv_cache=AsyncMock(),
        resume_generation=resume,
    )
    manager = base.CheckpointEngineManager(
        config=SimpleNamespace(backend="delta_sharded", custom_backend_module=None),
        actor_wg=group(tx, publish),
        replicas=[replica],
    )
    manager.build_process_group = Mock()
    try:
        if fail_step:
            await manager.update_weights(global_steps=0)
        for w in weights.values():
            w[1] = 7
        failed = True
        for _ in range(2):  # The first recovery attempt also fails.
            with pytest.raises(RuntimeError, match="injected apply failure"):
                await manager.update_weights(global_steps=fail_step)
            assert manager._weights_dirty and manager._applied_global_steps == (0 if fail_step else None)
            assert len(resumed) == fail_step
            assert torch.equal(live["a"], weights["a"]) and not torch.equal(live["b"], weights["b"])
            assert not meta and not data  # Drained c's broadcast but did not apply it.
            assert not torch.equal(live["c"], weights["c"])
            with pytest.raises(RuntimeError, match="mixed"):
                await manager.resume_generation_replicas()
        failed = False
        if retry_step != fail_step:
            weights["c"][2] = 9
        await manager.update_weights(global_steps=retry_step)
        assert attempts[-2:] == [["dense"] * 3] * 2
        assert not manager._weights_dirty and resumed[-1] == retry_step
        await manager.update_weights(global_steps=retry_step + 1)
        assert attempts[-1] == []
        weights["b"][0] = 3
        await manager.update_weights(global_steps=retry_step + 2)
        assert attempts[-1] == ["indices"]
    finally:
        manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["begin", "apply", "end", "nonleader"])
async def test_delta_session_drains_collectives_without_further_writes(failure):
    server = AsyncMock()
    gather = Mock(side_effect=lambda named, flush_cache: named)
    flushes = [(i, i == 2) for i in range(3)]
    if failure == "nonleader":
        assert await apply_delta_flushes(flushes, gather, None) == 3
    else:
        if failure == "begin":
            server.begin_weight_update.side_effect = RuntimeError("begin")
        elif failure == "apply":
            server.update_weights_from_tensor.return_value = {"success": False, "message": "apply"}
        else:
            server.end_weight_update.side_effect = RuntimeError("end")
        with pytest.raises(RuntimeError, match=failure):
            await apply_delta_flushes(flushes, gather, server)
        assert server.update_weights_from_tensor.await_count == {"begin": 0, "apply": 1, "end": 3}[failure]
        assert server.end_weight_update.await_count == int(failure != "begin")
    assert [call.kwargs["flush_cache"] for call in gather.call_args_list] == [False, False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["leader", "peer", "request"])
async def test_delta_serialization_failure_keeps_one_gather_per_flush(monkeypatch, fault):
    server = AsyncMock()
    flushes = [(i, i == 2) for i in range(3)]
    payloads = [[], []]
    mesh = Mock(mesh=torch.tensor([2, 3]))

    def gather(obj, object_gather_list, dst, group):
        assert dst == 2
        rank = mesh.get_local_rank()
        payloads[rank].append(obj)
        if rank == 0:
            object_gather_list[:] = [obj, payloads[1][len(payloads[0]) - 1]]

    def serialize(i):
        rank = mesh.get_local_rank()
        if i == 1 and fault == ("peer" if rank else "leader"):
            raise ValueError("bad IPC handle")
        return [("w", i)]

    def gather_flush(i, flush_cache):
        parts = gather_delta_handles(mesh, i, serialize)
        if parts is not None and i == 1 and fault == "request":
            raise DeltaFlushError("bad request")
        return parts

    monkeypatch.setattr(torch.distributed, "gather_object", gather)
    mesh.get_local_rank.return_value = 1
    await apply_delta_flushes(flushes, gather_flush, None)
    mesh.get_local_rank.return_value = 0
    with pytest.raises(DeltaFlushError, match={"peer": "rank 1", "leader": "rank 0", "request": "bad request"}[fault]):
        await apply_delta_flushes(flushes, gather_flush, server)
    for messages in payloads:
        assert len(messages) == 3 and messages[-1] == [("w", 2)]
    server.update_weights_from_tensor.assert_awaited_once_with([[("w", 0)], [("w", 0)]])
    server.end_weight_update.assert_awaited_once()


@pytest.mark.asyncio
async def test_delta_collective_error_is_not_retried():
    server = AsyncMock()
    gather = Mock(side_effect=RuntimeError("collective failed"))
    with pytest.raises(RuntimeError, match="collective failed"):
        await apply_delta_flushes([(0, False), (1, True)], gather, server)
    gather.assert_called_once()
    server.update_weights_from_tensor.assert_not_awaited()
    server.end_weight_update.assert_awaited_once()


@pytest.mark.asyncio
async def test_delta_session_preserves_first_error_when_cleanup_fails(caplog):
    server = AsyncMock()
    failure = RuntimeError("apply failed")
    server.update_weights_from_tensor.side_effect = failure
    server.end_weight_update.side_effect = RuntimeError("cleanup failed")
    with pytest.raises(RuntimeError) as caught:
        await apply_delta_flushes([(1, True)], Mock(), server)
    assert caught.value is failure
    assert "cleanup failed" in caplog.text


@pytest.mark.asyncio
async def test_delta_recovery_fences_pending_workers_and_resets_every_rank(monkeypatch):
    # One worker reports an error before a sibling has finished the previous attempt.
    blocker = asyncio.Event()
    manager = object.__new__(base.CheckpointEngineManager)
    manager.backend = "delta_sharded"
    manager.backend_cls = delta.DeltaShardedCheckpointEngine
    manager._weights_dirty = False
    manager._applied_global_steps = 4
    manager.replicas = []
    manager.actor_wg = Mock(world_size=3)
    rollout = Mock(world_size=2)
    monkeypatch.setattr(base, "RayWorkerGroup", lambda **kwargs: rollout)
    rollout.update_weights.return_value = [AsyncMock(side_effect=RuntimeError("apply"))(), blocker.wait()]
    with pytest.raises(RuntimeError, match="apply"):
        await manager._commit_update(rollout, [asyncio.sleep(0)], 5)
    with pytest.raises(RuntimeError, match="still running"):
        await manager.submit_update(global_steps=5)
    manager.actor_wg.execute_checkpoint_engine.assert_not_called()
    blocker.set()
    await asyncio.gather(*manager._pending_delta_workers)
    manager.actor_wg.execute_checkpoint_engine.return_value = [asyncio.sleep(0) for _ in range(3)]
    rollout.execute_checkpoint_engine.return_value = [asyncio.sleep(0), AsyncMock(side_effect=RuntimeError("reset"))()]
    manager.build_process_group = Mock()
    with pytest.raises(RuntimeError, match="reset"):
        await manager.submit_update(global_steps=5)
    manager.actor_wg.execute_checkpoint_engine.assert_called_once_with(["reset_after_failure"] * 3)
    rollout.execute_checkpoint_engine.assert_called_once_with(["reset_after_failure"] * 2)
    manager.build_process_group.assert_not_called()
    manager.actor_wg.update_weights.assert_not_called()
    assert manager._weights_dirty and manager._applied_global_steps == 4


@pytest.mark.asyncio
async def test_delta_finalize_failure_keeps_last_committed_step():
    manager = object.__new__(base.CheckpointEngineManager)
    manager.backend, manager.backend_cls = "delta_sharded", delta.DeltaShardedCheckpointEngine
    manager._applied_global_steps = 3
    manager.actor_wg = Mock(world_size=1)
    manager.actor_wg.execute_checkpoint_engine.return_value = [asyncio.sleep(0)]
    rollout = Mock(world_size=1)
    rollout.update_weights.return_value = [asyncio.sleep(0)]
    rollout.execute_checkpoint_engine.return_value = [AsyncMock(side_effect=RuntimeError("finalize"))()]
    manager.resume_generation_replicas = AsyncMock()
    with pytest.raises(RuntimeError, match="finalize"):
        await manager._commit_update(rollout, [asyncio.sleep(0)], 4)
    assert manager._weights_dirty and manager._applied_global_steps == 3
    manager.resume_generation_replicas.assert_not_awaited()


def test_reset_hccl_releases_cached_group(monkeypatch):
    monkeypatch.setattr(delta, "get_torch_device", Mock())
    engine = delta.HCCLDeltaShardedCheckpointEngine(bucket_size=1)
    handle = Mock()
    engine.rank, engine.pyhccl, engine._shard_seeded = 0, handle, True
    engine.reset_after_failure()
    handle.close.assert_called_once_with()
    assert engine.pyhccl is None and not engine._shard_seeded and not engine.rebuild_group


@pytest.mark.parametrize("rank", [-1, 0, 1])
@pytest.mark.parametrize("rebuild_group", [False, True])
def test_reset_invalidates_snapshots_and_destroys_only_joined_groups(monkeypatch, rank, rebuild_group):
    from verl.checkpoint_engine import nccl_checkpoint_engine as nccl

    collective = Mock()
    monkeypatch.setattr(nccl, "collective", collective, raising=False)
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    engine = delta.DeltaShardedCheckpointEngine(bucket_size=1, rebuild_group=rebuild_group)
    engine.rank, engine._shard_seeded, engine._steady_count = rank, True, 3
    engine.reset_after_failure()
    engine.reset_after_failure()  # Retrying a partial reset must also be safe.
    assert not engine._shard_seeded and engine._steady_count == 0
    assert engine.rebuild_group == rebuild_group
    assert collective.destroy_collective_group.call_count == int(rank >= 0)
