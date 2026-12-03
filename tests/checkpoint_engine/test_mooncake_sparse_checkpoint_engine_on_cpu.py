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

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("mooncake.reshard.weight")

from verl.checkpoint_engine.base import CheckpointEngineManager
from verl.checkpoint_engine.mooncake_sparse_reshard.store import create_store_and_transfer
from verl.checkpoint_engine.mooncake_sparse_reshard_checkpoint_engine import (
    MooncakeSparseReshardCheckpointEngine,
)
from verl.workers.engine.spec import ShardGeometry


class _ModelEngine:
    def __init__(self, *, fail_prime=False, fail_commit=False):
        self.current = torch.arange(8, dtype=torch.bfloat16)
        self.primes = 0
        self.commits = 0
        self.fail_prime = fail_prime
        self.fail_commit = fail_commit

    @staticmethod
    def _geometry():
        return ShardGeometry(global_shape=(4, 4), global_offset=(2, 0), local_shape=(2, 4))

    def get_per_tensor_dense_record_shard(self):
        return iter((("weight", "bfloat16", self._geometry(), self.current),)), None

    def get_per_tensor_sparse_record_shard(self):
        return (
            iter(
                (
                    (
                        "weight",
                        "bfloat16",
                        self._geometry(),
                        torch.tensor([1, 6], dtype=torch.int32),
                        self.current[[1, 6]],
                    ),
                )
            ),
            None,
        )

    def prime_sparse_record_snapshots(self):
        if self.fail_prime:
            raise RuntimeError("prime failed")
        self.primes += 1

    def commit_sparse_record_snapshots(self, packed=None):
        if self.fail_commit:
            raise RuntimeError("commit failed")
        assert packed is not None
        self.commits += 1


class _Publisher:
    def __init__(self, fail=False):
        self.fail = fail
        self.published = []
        self.released = []

    def publish(self, packed, **kwargs):
        if self.fail:
            raise RuntimeError("publish failed")
        self.published.append((packed, kwargs))
        return SimpleNamespace(payload_bytes=sum(tensor.nbytes for tensor in packed.members().values()))

    def release(self, **kwargs):
        self.released.append(kwargs)


def _engine():
    engine = MooncakeSparseReshardCheckpointEngine(
        1,
        namespace="test/job",
        store_options={"client_mode": "dummy"},
        tile_shape=(2, 2),
        sparse_threshold=1.0,
    )
    engine.init_process_group(is_trainer=True, writer_rank=1, writer_world_size=4)
    engine._publisher = _Publisher()
    return engine


def _done(result=None):
    future = asyncio.get_running_loop().create_future()
    future.set_result(result)
    return future


def test_topology_keeps_every_fsdp_writer_and_all_rollout_readers():
    actor, rollout = MooncakeSparseReshardCheckpointEngine.build_topology(4, 8, [{}] * 12)
    assert actor["writer_rank"] == [0, 1, 2, 3]
    assert actor["writer_world_size"] == [4] * 4
    assert rollout["writer_world_size"] == [4] * 8
    assert rollout["is_trainer"] == [False] * 8


def test_reader_metrics_are_flattened_without_rank_collisions():
    metrics = CheckpointEngineManager._merge_reader_metrics(
        [None, [{"total_seconds": 0.4}, {"total_seconds": 0.5}], None]
    )

    assert metrics == {
        "mooncake_sparse_reshard/reader_0/total_seconds": 0.4,
        "mooncake_sparse_reshard/reader_1/total_seconds": 0.5,
    }


def test_store_configuration_rejects_missing_and_unknown_options_before_setup():
    with pytest.raises(ValueError, match="dummy client options are missing"):
        create_store_and_transfer({"client_mode": "dummy"})
    with pytest.raises(ValueError, match="unknown Mooncake dummy client options"):
        create_store_and_transfer(
            {
                "client_mode": "dummy",
                "segment_size": 1,
                "local_buffer_size": 1,
                "real_client_addr": "unused",
                "typo": True,
            }
        )


def test_bootstrap_then_sparse_publish_and_release_after_commit(caplog):
    caplog.set_level("INFO", logger="verl.checkpoint_engine.mooncake_sparse_reshard_checkpoint_engine")
    engine = _engine()
    model = _ModelEngine()

    first = asyncio.run(engine.send_weights(model, global_steps=7))
    engine.finalize()
    second = asyncio.run(engine.send_weights(model, global_steps=8))

    assert first["is_full"] is True
    assert second["is_full"] is False
    assert model.primes == 1
    assert model.commits == 1
    assert len(engine._publisher.published) == 2
    assert "Mooncake sparse publish metrics" in caplog.text
    assert "'generation': 8" in caplog.text
    assert engine._publisher.published[0][0].layout is engine._publisher.published[1][0].layout
    engine.finalize()
    assert engine._publisher.released == [
        {"generation": 7, "writer_rank": 1},
        {"generation": 8, "writer_rank": 1},
    ]


def test_failed_sparse_publish_does_not_advance_baseline():
    engine = _engine()
    model = _ModelEngine()
    asyncio.run(engine.send_weights(model, global_steps=7))
    engine.finalize()
    engine._publisher = _Publisher(fail=True)

    with pytest.raises(RuntimeError, match="publish failed"):
        asyncio.run(engine.send_weights(model, global_steps=8))

    assert model.commits == 0


def test_previous_generation_must_be_finalized_before_next_publish():
    engine = _engine()
    model = _ModelEngine()
    asyncio.run(engine.send_weights(model, global_steps=7))

    with pytest.raises(RuntimeError, match="previous sparse generation"):
        asyncio.run(engine.send_weights(model, global_steps=8))


@pytest.mark.parametrize(("fail_prime", "fail_commit", "generation"), ((True, False, 7), (False, True, 8)))
def test_snapshot_failure_releases_published_generation(fail_prime, fail_commit, generation):
    engine = _engine()
    model = _ModelEngine(fail_prime=fail_prime)
    if fail_commit:
        asyncio.run(engine.send_weights(model, global_steps=7))
        engine.finalize()
        model.fail_commit = True

    with pytest.raises(RuntimeError, match="failed"):
        asyncio.run(engine.send_weights(model, global_steps=generation))

    assert engine._published is None
    assert engine._publisher.released[-1] == {"generation": generation, "writer_rank": 1}


def test_rollout_control_contains_no_weight_payload():
    engine = MooncakeSparseReshardCheckpointEngine(
        1,
        namespace="test/job",
        store_options={"client_mode": "dummy", "real_client_addr": "unused"},
    )
    engine.init_process_group(is_trainer=False, writer_rank=-1, writer_world_size=4)

    async def collect():
        return [item async for item in engine.receive_weights(global_steps=9)]

    assert asyncio.run(collect()) == [
        {
            "generation": 9,
            "writer_world_size": 4,
            "namespace": "test/job",
            "store_options": {"client_mode": "dummy", "real_client_addr": "unused"},
            "destination_staging": "cpu",
        }
    ]


def test_direct_transport_staging_is_rejected():
    with pytest.raises(ValueError, match="transport_staging must be 'cpu'"):
        MooncakeSparseReshardCheckpointEngine(
            1,
            namespace="test/job",
            store_options={"client_mode": "dummy"},
            transport_staging="direct",
        )


def test_failed_rollout_commit_releases_generation_and_republishes_dense():
    engine = _engine()
    model = _ModelEngine()
    asyncio.run(engine.send_weights(model, global_steps=7))

    engine.abandon_failed_generation()
    republished = asyncio.run(engine.send_weights(model, global_steps=8))

    assert engine._publisher.released == [{"generation": 7, "writer_rank": 1}]
    assert republished["is_full"] is True
    assert model.primes == 2


def test_step_less_generations_cannot_collide_with_training_steps():
    engine = MooncakeSparseReshardCheckpointEngine(
        1,
        namespace="test/job",
        store_options={"client_mode": "dummy"},
    )

    assert engine._generation(None) == -1
    assert engine._generation(None) == -2
    assert engine._generation(0) == 0
    assert engine._generation(7) == 7
    with pytest.raises(ValueError, match="non-negative"):
        engine._generation(-1)


def test_dense_fallback_is_writer_local_and_keeps_actual_change_count():
    engine = MooncakeSparseReshardCheckpointEngine(
        1,
        namespace="test/job",
        store_options={"client_mode": "dummy"},
        tile_shape=(2, 2),
        sparse_threshold=0.002,
    )
    engine.init_process_group(is_trainer=True, writer_rank=1, writer_world_size=4)
    engine._publisher = _Publisher()
    model = _ModelEngine()
    asyncio.run(engine.send_weights(model, global_steps=7))
    engine.finalize()

    result = asyncio.run(engine.send_weights(model, global_steps=8))

    assert result["is_full"] is True
    assert result["fallback_to_dense"] is True
    assert result["sparse_changed_elements"] == 2
    assert result["changed_elements"] == 8


def test_merge_sync_metrics_flattens_worker_group_results():
    assert CheckpointEngineManager._merge_sync_metrics(
        [
            [{"mooncake_sparse_reshard/writer_0/payload_bytes": 128}],
            ({"mooncake_sparse_reshard/writer_1/payload_bytes": 256},),
        ]
    ) == {
        "mooncake_sparse_reshard/writer_0/payload_bytes": 128,
        "mooncake_sparse_reshard/writer_1/payload_bytes": 256,
    }


def test_manager_applies_sparse_generation_through_live_replicas():
    calls = []

    class ActorWorkerGroup:
        world_size = 2

        def execute_checkpoint_engine(self, methods):
            calls.append(("finalize", methods))
            futures = []
            for _ in methods:
                future = asyncio.get_running_loop().create_future()
                future.set_result(None)
                futures.append(future)
            return futures

    def _set_global_steps(step):
        calls.append(("set_global_steps", step))
        future = asyncio.get_running_loop().create_future()
        future.set_result(None)
        return future

    class Replica:
        def get_weight_transfer_targets(self):
            return [(SimpleNamespace(set_global_steps=SimpleNamespace(remote=_set_global_steps)), 2)]

        async def update_mooncake_sparse_weights(self, **control):
            calls.append(("apply", control))
            return [{"total_seconds": 0.25}]

    async def run():
        manager = object.__new__(CheckpointEngineManager)
        manager.backend = "mooncake_sparse_reshard"
        manager.actor_wg = ActorWorkerGroup()
        manager.replicas = [Replica()]
        manager.config = SimpleNamespace(
            engine_kwargs={
                "mooncake_sparse_reshard": {
                    "namespace": "test/job",
                    "store_options": {"client_mode": "dummy"},
                    "transport_staging": "cpu",
                }
            }
        )

        async def record(name):
            calls.append(name)

        manager.abort_replicas = lambda: record("abort")
        manager.release_kv_cache_replicas = lambda: record("release")
        manager.resume_kv_cache_replicas = lambda: record("resume_cache")
        manager.resume_generation_replicas = lambda: record("resume_generation")
        published = asyncio.get_running_loop().create_future()
        published.set_result({"mooncake_sparse_reshard/writer_0/payload_bytes": 128})

        return await manager._commit_sparse_update([published], generation=5, global_steps=5)

    metrics = asyncio.run(run())
    assert (
        "apply",
        {
            "generation": 5,
            "writer_world_size": 2,
            "namespace": "test/job",
            "store_options": {"client_mode": "dummy"},
            "destination_staging": "cpu",
        },
    ) in calls
    assert ("finalize", ["finalize", "finalize"]) in calls
    assert ("set_global_steps", 5) in calls
    assert metrics == {
        "mooncake_sparse_reshard/writer_0/payload_bytes": 128,
        "mooncake_sparse_reshard/reader_0/total_seconds": 0.25,
    }


def test_failed_sparse_commit_abandons_the_published_generation():
    calls = []

    class ActorWorkerGroup:
        world_size = 1

        def execute_checkpoint_engine(self, methods):
            calls.append(tuple(methods))
            future = asyncio.get_running_loop().create_future()
            future.set_result(None)
            return [future]

    class Replica:
        async def update_mooncake_sparse_weights(self, **_control):
            raise RuntimeError("reader failed")

    async def run():
        manager = object.__new__(CheckpointEngineManager)
        manager.backend = "mooncake_sparse_reshard"
        manager.actor_wg = ActorWorkerGroup()
        manager.replicas = [Replica()]
        manager.config = SimpleNamespace(
            engine_kwargs={
                "mooncake_sparse_reshard": {
                    "namespace": "test/job",
                    "store_options": {"client_mode": "dummy"},
                }
            }
        )

        async def noop():
            return None

        async def resume(name):
            calls.append(name)

        manager.abort_replicas = noop
        manager.release_kv_cache_replicas = noop
        manager.resume_kv_cache_replicas = lambda: resume("resume_cache")
        manager.resume_generation_replicas = lambda: resume("resume_generation")
        manager._weights_dirty = False
        published = asyncio.get_running_loop().create_future()
        published.set_result({})
        await manager._commit_sparse_update([published], generation=5, global_steps=5)
        return manager

    with pytest.raises(RuntimeError, match="reader failed"):
        asyncio.run(run())

    assert calls == [("abandon_failed_generation",)]


def test_failed_publication_waits_for_writers_and_resumes_clean_rollout():
    order = []
    holder = {}

    class ActorWorkerGroup:
        world_size = 2

        def execute_checkpoint_engine(self, methods):
            order.append(tuple(methods))
            return [_done() for _ in methods]

    async def run():
        manager = object.__new__(CheckpointEngineManager)
        manager.backend = "mooncake_sparse_reshard"
        manager.actor_wg = ActorWorkerGroup()
        manager.replicas = []
        manager.config = SimpleNamespace(engine_kwargs={"mooncake_sparse_reshard": {}})
        manager._weights_dirty = False
        holder["manager"] = manager

        async def mark(name):
            order.append(name)

        manager.abort_replicas = lambda: mark("abort")
        manager.release_kv_cache_replicas = lambda: mark("release")
        manager.resume_kv_cache_replicas = lambda: mark("resume_cache")
        manager.resume_generation_replicas = lambda: mark("resume_generation")
        loop = asyncio.get_running_loop()
        failed = loop.create_future()
        failed.set_exception(RuntimeError("writer failed"))
        slow = loop.create_future()

        async def finish_writer():
            await asyncio.sleep(0.05)
            order.append("writer-finished")
            slow.set_result({})

        asyncio.create_task(finish_writer())
        await manager._commit_sparse_update([failed, slow], generation=5, global_steps=5)

    with pytest.raises(RuntimeError, match="writer failed"):
        asyncio.run(run())

    assert holder["manager"]._weights_dirty is False
    assert order.index("writer-finished") < order.index(("abandon_failed_generation", "abandon_failed_generation"))
    assert order[-2:] == ["resume_cache", "resume_generation"]


def test_failed_reader_waits_for_the_other_replica_before_release():
    order = []

    class ActorWorkerGroup:
        world_size = 1

        def execute_checkpoint_engine(self, methods):
            order.append("abandon")
            return [_done()]

    class FailReplica:
        async def update_mooncake_sparse_weights(self, **_control):
            order.append("fail")
            raise RuntimeError("reader failed")

    class SlowReplica:
        async def update_mooncake_sparse_weights(self, **_control):
            order.append("slow-start")
            await asyncio.sleep(0.05)
            order.append("slow-done")

    async def run():
        manager = object.__new__(CheckpointEngineManager)
        manager.backend = "mooncake_sparse_reshard"
        manager.actor_wg = ActorWorkerGroup()
        manager.replicas = [FailReplica(), SlowReplica()]
        manager.config = SimpleNamespace(
            engine_kwargs={
                "mooncake_sparse_reshard": {
                    "namespace": "test/job",
                    "store_options": {"client_mode": "dummy"},
                }
            }
        )
        manager._weights_dirty = False

        async def mark(name):
            order.append(name)

        manager.abort_replicas = lambda: mark("abort")
        manager.release_kv_cache_replicas = lambda: mark("release")
        manager.resume_kv_cache_replicas = lambda: mark("resume_cache")
        manager.resume_generation_replicas = lambda: mark("resume_generation")
        published = _done({})
        await manager._commit_sparse_update([published], generation=5, global_steps=None)

    with pytest.raises(RuntimeError, match="reader failed"):
        asyncio.run(run())

    assert order.index("slow-done") < order.index("abandon")
    assert "resume_generation" not in order
