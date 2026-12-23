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
"""Retry the real exporters, senders and manager with in-memory transport faults.

Ray RPCs and device transports are replaced; this does not qualify communicator
recovery or concurrent execution in separate worker processes.
"""

import asyncio
from types import SimpleNamespace

import pytest
import torch

from tests.checkpoint_engine.test_vllm_weight_transfer_on_cpu import (
    _FakeReplica,
    _install_fake_vllm_weight_transfer,
)
from verl.checkpoint_engine import CheckpointEngineManager, CheckpointEngineRegistry
from verl.checkpoint_engine import base as checkpoint_base
from verl.checkpoint_engine.delta_checkpoint_engine import DeltaShardedCheckpointEngine
from verl.workers.config import CheckpointEngineConfig
from verl.workers.engine.spec import ShardSpec
from verl.workers.engine.utils import _hf_entry_identity, hf_delta_export, prime_delta_snapshots
from verl.workers.rollout.sglang.utils.delta_loader import _decode_indices


class _TensorEngine:
    def __init__(self, fault, rank):
        self.weights = {f"w{i}": torch.arange(4, dtype=torch.float32) for i in range(2)}
        self.snaps = {}
        self.primes = 0
        self.fault = fault
        self.rank = rank

    def shards(self):
        return ((name, value, ShardSpec(full_shape=value.shape)) for name, value in self.weights.items())

    def get_per_tensor_param(self, **kwargs):
        return iter(self.weights.items()), None

    def prime_delta_snapshots(self):
        prime_delta_snapshots(self.shards(), self.snaps, pin=False)
        self.primes += 1

    def get_per_tensor_param_delta_shard(self):
        def entry(name, *args):
            if self.rank == 0 and name == "w0":
                self.fault.raise_at("export_before_start")
            if self.rank == 0 and name == "w1":
                self.fault.raise_at("export")
            return _hf_entry_identity(name, *args)

        return hf_delta_export(self.shards(), self.snaps, entry), None


class _Fault:
    stage = None

    def raise_at(self, stage):
        if self.stage == stage:
            self.stage = None
            raise RuntimeError(f"injected {stage} failure")


class _ActorGroup:
    def __init__(self, engines, senders, monkeypatch, fault):
        self.world_size = len(engines)
        self.engines, self.senders = engines, senders
        self.monkeypatch, self.fault = monkeypatch, fault

    def execute_checkpoint_engine(self, methods, **kwargs):
        async def execute(rank):
            with self.monkeypatch.context() as patch:
                patch.setattr(
                    "verl.checkpoint_engine.vllm_weight_transfer._dist_rank_world",
                    lambda: (rank, self.world_size),
                )
                return getattr(self.senders[rank], methods[rank])(**{k: v[rank] for k, v in kwargs.items()})

        return [execute(rank) for rank in range(self.world_size)]

    def update_weights(self, global_steps=None, mode=None):
        self.done = asyncio.Event()
        remaining = self.world_size

        async def send(rank):
            nonlocal remaining
            try:
                # These senders do not suspend inside send_weights. Rank 1 finishes
                # first, including its snapshot updates, before rank 0 can fail.
                with self.monkeypatch.context() as patch:
                    patch.setattr(
                        "verl.checkpoint_engine.vllm_weight_transfer._dist_rank_world",
                        lambda: (rank, self.world_size),
                    )
                    return await self.senders[rank].send_weights(self.engines[rank], global_steps)
            finally:
                remaining -= 1
                if not remaining:
                    self.done.set()

        return [send(rank) for rank in reversed(range(self.world_size))]


@pytest.fixture
def retry_runtime(monkeypatch):
    managers = []

    def make(backend, skip_seed=False):
        fault = _Fault()
        engines = [_TensorEngine(fault, rank) for rank in range(2)]
        received = {name: value.clone() for name, value in engines[0].weights.items()}

        def apply(name, indices, values):
            if name == "w1":
                fault.raise_at("flush")
                # The receiver fails after another tensor has already been installed.
                if fault.stage in {"receiver", "finish"}:
                    return
            received[name].view(-1).index_copy_(0, indices.long(), values.float())

        if backend == "vllm_sparse_nccl":
            _install_fake_vllm_weight_transfer(monkeypatch)
            monkeypatch.setattr("verl.checkpoint_engine.vllm_weight_transfer.ray.get", lambda refs: list(refs))
            monkeypatch.setattr(
                "verl.checkpoint_engine.vllm_weight_transfer._broadcast_rendezvous_endpoint",
                lambda rank: ("127.0.0.1", 29501),
            )
            from vllm.distributed.weight_transfer import WeightTransferTrainerFactory

            from verl.checkpoint_engine.vllm_weight_transfer import VerlRayVLLMWeightSyncClient

            class Transport:
                def send_weight_chunk(self, patches):
                    for patch in patches:
                        apply(patch.name, patch.indices, patch.values)

                def shutdown(self):
                    pass

            monkeypatch.setattr(WeightTransferTrainerFactory, "trainer_init", lambda **kwargs: Transport())
            monkeypatch.setattr(
                VerlRayVLLMWeightSyncClient, "finish_weight_update", lambda self: fault.raise_at("finish")
            )
            senders = [
                CheckpointEngineRegistry.new(
                    backend, bucket_size=48, is_master=rank == 0, rollout_dtype="float32", skip_seed=skip_seed
                )
                for rank in range(2)
            ]
        else:
            senders = []
            for rank in range(2):
                # Only the device/Ray constructor is bypassed. Use real delta
                # export, gathering, buckets, wire assembly and send_weights.
                sender = object.__new__(DeltaShardedCheckpointEngine)
                sender.rank = 0 if rank == 0 else -1
                sender.is_master = rank == 0
                sender.bucket_size = 48
                sender.batch_gather = 1
                sender.rollout_dtype = torch.float32
                sender.encoding = "indices"
                sender.verify_every = 0
                sender._shard_seeded = False

                def publish(flush, **kwargs):
                    for param in flush.params:
                        indices = _decode_indices(flush.positions_cpu, vars(param))
                        apply(param.name, indices, flush.values_gpu[param.val_start : param.val_end])

                def publish_full(params, values, **kwargs):
                    for param in params:
                        apply(
                            param.name,
                            torch.arange(param.val_end - param.val_start),
                            values[param.val_start : param.val_end],
                        )

                sender._publish_flush = publish
                sender._publish_values_flush = publish_full
                sender._publish_terminal = lambda *args: None
                sender._publish_abort = lambda: None
                sender._release_staging_pool = lambda *args: None
                sender.finalize = lambda: None
                senders.append(sender)

        actors = _ActorGroup(engines, senders, monkeypatch, fault)
        manager = CheckpointEngineManager(
            config=CheckpointEngineConfig(backend=backend),
            actor_wg=actors,
            replicas=[_FakeReplica([], [], "rollout", 1)],
        )
        managers.append(manager)

        class RolloutGroup:
            world_size = 1

            def __init__(self, **kwargs):
                pass

            def fetch_rollout_layout(self):
                pass

            def update_weights(self, **kwargs):
                async def receive():
                    await actors.done.wait()
                    fault.raise_at("receiver")

                return [receive()]

            def execute_checkpoint_engine(self, methods):
                async def finalize():
                    pass

                return [finalize()]

        monkeypatch.setattr("verl.checkpoint_engine.base.RayWorkerGroup", RolloutGroup)
        manager.build_process_group = lambda rollout: None
        return SimpleNamespace(manager=manager, actors=actors, engines=engines, received=received, fault=fault)

    yield make
    for manager in managers:
        manager.close()


@pytest.mark.parametrize(
    "backend,stage",
    [
        ("delta_sharded", "export"),
        ("delta_sharded", "flush"),
        ("delta_sharded", "receiver"),
        ("vllm_sparse_nccl", "export_before_start"),
    ],
)
@pytest.mark.parametrize("revert", [False, True])
def test_failed_delta_update_resends_full_weights_on_every_rank(retry_runtime, backend, stage, revert):
    runtime = retry_runtime(backend, skip_seed=True)
    runtime.manager.update_weights(global_steps=0)
    for engine in runtime.engines:
        for value in engine.weights.values():
            value.add_(10)
    runtime.fault.stage = stage
    with pytest.raises(RuntimeError, match=f"injected {stage} failure"):
        runtime.manager.update_weights(global_steps=1)
    with pytest.raises(RuntimeError, match="weights are mixed"):
        runtime.manager.resume_generation_replicas()

    if revert:
        for engine in runtime.engines:
            engine.weights["w0"].sub_(10)
    runtime.manager.update_weights(global_steps=1)
    for name, expected in runtime.engines[0].weights.items():
        torch.testing.assert_close(runtime.received[name], expected, rtol=0, atol=0)
    assert [engine.primes for engine in runtime.engines] == [2, 2]

    # The successful retry establishes a new base; unchanged weights are sparse again.
    metrics = runtime.manager.update_weights(global_steps=2)
    assert metrics["checkpoint_engine/changed_elems"] == 0
    assert [engine.primes for engine in runtime.engines] == [2, 2]


def test_failed_sharded_seed_is_repeated_on_every_rank(retry_runtime):
    runtime = retry_runtime("delta_sharded")
    for engine in runtime.engines:
        for value in engine.weights.values():
            value.add_(10)
    runtime.fault.stage = "flush"
    with pytest.raises(RuntimeError, match="injected flush failure"):
        runtime.manager.update_weights(global_steps=0)
    runtime.manager.update_weights(global_steps=0)
    for name, expected in runtime.engines[0].weights.items():
        torch.testing.assert_close(runtime.received[name], expected, rtol=0, atol=0)
    assert runtime.engines[1].primes == 2


@pytest.mark.parametrize("failure", ["export", "receiver"])
def test_settled_delta_failure_finalizes_both_sides_before_rebuilding(retry_runtime, monkeypatch, failure):
    runtime = retry_runtime("delta_sharded")
    registered = set()
    events = []
    attempts = 0
    rollout_type = checkpoint_base.RayWorkerGroup

    def build(rollout):
        nonlocal attempts
        attempts += 1
        # Ray rejects a duplicate group name; emulate its registry on each worker.
        assert not registered, "collective group is already initialized"
        registered.update(["trainer0", "trainer1", "receiver"])
        events.append("build")

    for rank, sender in enumerate(runtime.actors.senders):

        def finalize(rank=rank):
            events.append(f"trainer{rank}")
            registered.remove(f"trainer{rank}")

        sender.finalize = finalize

    def receiver_finalize(self, methods):
        async def finalize():
            events.append("receiver")
            registered.remove("receiver")

        return [finalize()]

    monkeypatch.setattr(rollout_type, "execute_checkpoint_engine", receiver_finalize)
    runtime.manager.build_process_group = build
    runtime.manager.update_weights(global_steps=0)
    for engine in runtime.engines:
        for value in engine.weights.values():
            value.add_(10)
    runtime.fault.stage = failure
    with pytest.raises(RuntimeError, match=f"injected {failure} failure"):
        runtime.manager.update_weights(global_steps=1)
    assert not registered, "failed transfer left the old collective registered"
    assert runtime.manager._weights_dirty
    runtime.manager.update_weights(global_steps=1)
    assert attempts == 3
    assert len(events) == 12
    for name, expected in runtime.engines[0].weights.items():
        torch.testing.assert_close(runtime.received[name], expected, rtol=0, atol=0)


@pytest.mark.parametrize("transfer_failed", [False, True])
def test_failed_delta_finalization_refuses_retry_and_generation(retry_runtime, transfer_failed):
    runtime = retry_runtime("delta_sharded")
    runtime.manager.update_weights(global_steps=0)
    for engine in runtime.engines:
        for value in engine.weights.values():
            value.add_(10)
    if transfer_failed:
        runtime.fault.stage = "export"
    finalized = []

    for rank, sender in enumerate(runtime.actors.senders):

        def finalize(rank=rank):
            finalized.append(rank)
            if rank == 0:
                raise RuntimeError("injected finalization failure")

        sender.finalize = finalize

    expected_error = "injected export failure" if transfer_failed else "injected finalization failure"
    with pytest.raises(RuntimeError, match=expected_error) as error:
        runtime.manager.update_weights(global_steps=1)
    if transfer_failed:
        assert str(error.value.__cause__) == "injected finalization failure"
    assert sorted(finalized) == [0, 1]
    with pytest.raises(RuntimeError, match="weights are mixed"):
        runtime.manager.resume_generation_replicas()
    with pytest.raises(RuntimeError, match="cleanup failed.*Recreate"):
        runtime.manager.update_weights(global_steps=1)
    assert sorted(finalized) == [0, 1]


def test_failed_attempt_cleanup_also_has_a_deadline(retry_runtime, monkeypatch):
    runtime = retry_runtime("delta_sharded")
    runtime.manager.config = SimpleNamespace(delta_settle_timeout_s=0.05)
    execute = runtime.actors.execute_checkpoint_engine

    def execute_with_stuck_cleanup(methods, **kwargs):
        if methods[0] != "finalize":
            return execute(methods, **kwargs)

        async def stuck():
            await asyncio.Event().wait()

        return [stuck() for _ in methods]

    monkeypatch.setattr(runtime.actors, "execute_checkpoint_engine", execute_with_stuck_cleanup)
    runtime.fault.stage = "receiver"

    async def run():
        with pytest.raises(RuntimeError, match="injected receiver failure"):
            await asyncio.wait_for(runtime.manager.update_weights(global_steps=0), timeout=0.75)
        assert runtime.manager._delta_transfer_cancelled
        assert runtime.manager._delta_cleanup_failed
        assert runtime.manager._weights_dirty

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["delta_sharded", "vllm_sparse_nccl"])
def test_delta_failure_waits_for_other_workers_to_settle(retry_runtime, backend):
    runtime = retry_runtime(backend)

    async def run():
        peer_started, release_peer = asyncio.Event(), asyncio.Event()

        async def failed():
            await peer_started.wait()
            raise RuntimeError("first worker failed")

        async def peer():
            peer_started.set()
            await release_peer.wait()

        transfer = asyncio.create_task(runtime.manager._wait_for_transfer(failed(), peer()))
        try:
            await peer_started.wait()
            # Give the failure time to propagate through gather and its caller.
            for _ in range(3):
                await asyncio.sleep(0)
            assert not transfer.done()
        finally:
            release_peer.set()
        with pytest.raises(RuntimeError, match="first worker failed"):
            await transfer

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["delta_sharded", "vllm_sparse_nccl"])
def test_cancelled_delta_wait_refuses_unsafe_retry(retry_runtime, backend):
    runtime = retry_runtime(backend)

    async def run():
        started = asyncio.Event()

        async def peer():
            started.set()
            await asyncio.Event().wait()

        transfer = asyncio.create_task(runtime.manager._wait_for_transfer(peer()))
        await started.wait()
        transfer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await transfer
        with pytest.raises(RuntimeError, match="remote workers.*Recreate"):
            await runtime.manager.update_weights(global_steps=1)

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["delta_sharded", "vllm_sparse_nccl"])
def test_cancelled_worker_refuses_retry_even_when_another_worker_failed(retry_runtime, backend):
    runtime = retry_runtime(backend)

    async def run():
        async def failed():
            raise RuntimeError("first worker failed")

        async def cancelled():
            raise asyncio.CancelledError

        with pytest.raises(RuntimeError, match="first worker failed"):
            await runtime.manager._wait_for_transfer(failed(), cancelled())
        with pytest.raises(RuntimeError, match="remote workers.*Recreate"):
            await runtime.manager.update_weights(global_steps=1)

    asyncio.run(run())
