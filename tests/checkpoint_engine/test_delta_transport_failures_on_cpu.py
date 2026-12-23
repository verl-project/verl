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
"""Exercise metadata sockets and RPC failure ordering without device transport."""

import asyncio
from concurrent.futures import FIRST_EXCEPTION, Future, ThreadPoolExecutor, wait
from queue import Queue
from threading import Event
from types import SimpleNamespace

import pytest
import torch
import zmq

from tests.checkpoint_engine.test_vllm_weight_transfer_on_cpu import _install_fake_vllm_weight_transfer
from verl.checkpoint_engine import CheckpointEngineManager, CheckpointEngineRegistry
from verl.checkpoint_engine.delta_checkpoint_engine import DeltaShardedCheckpointEngine
from verl.workers.config import CheckpointEngineConfig
from verl.workers.engine.spec import ShardSpec
from verl.workers.engine.utils import _hf_entry_identity, hf_delta_export, prime_delta_snapshots


@pytest.fixture
def metadata_stream(monkeypatch):
    context = zmq.Context()
    publisher = context.socket(zmq.XPUB)
    subscriber = context.socket(zmq.SUB)
    publisher.bind("inproc://delta-retry")
    subscriber.setsockopt_string(zmq.SUBSCRIBE, "weights")
    # Test guard only: production has no metadata receive timeout.
    subscriber.setsockopt(zmq.RCVTIMEO, 1000)
    subscriber.connect("inproc://delta-retry")
    assert publisher.poll(1000), "metadata subscription did not become ready"
    assert publisher.recv() == b"\x01weights"
    payloads = Queue()
    sender = object.__new__(DeltaShardedCheckpointEngine)
    sender.rank, sender.is_master = 0, True
    sender.socket, sender.topic = publisher, "weights"
    sender.bucket_size, sender.batch_gather = 4, 1
    sender.rollout_dtype, sender.encoding = torch.float32, "indices"
    sender.verify_every, sender._shard_seeded = 0, False
    sender._release_staging_pool = lambda phase: None
    sender._bcast_send = lambda tensor: payloads.put(tensor.clone())
    receiver = object.__new__(DeltaShardedCheckpointEngine)
    receiver.rank, receiver.socket = 1, subscriber
    receiver._bcast_recv = lambda tensor: tensor.copy_(payloads.get(timeout=2))
    monkeypatch.setattr("verl.checkpoint_engine.delta_checkpoint_engine.get_device_name", lambda: "cpu")
    try:
        yield sender, receiver
    finally:
        publisher.close(linger=0)
        subscriber.close(linger=0)
        context.term()


@pytest.mark.parametrize("phase", ["seed", "steady"])
@pytest.mark.parametrize("after_flush", [False, True])
def test_export_failure_releases_metadata_receiver(metadata_stream, phase, after_flush):
    sender, receiver = metadata_stream
    weights = {f"w{i}": torch.tensor([float(i)]) for i in range(3)}
    snaps = {}

    def shards():
        return ((name, value, ShardSpec(full_shape=value.shape)) for name, value in weights.items())

    prime_delta_snapshots(shards(), snaps, pin=False)
    for value in weights.values():
        value.add_(10)

    def broken_items():
        for i, item in enumerate(weights.items()):
            if i == (2 if after_flush else 0):
                raise RuntimeError("injected export failure")
            yield item

    def broken_shards():
        for name, value in broken_items():
            yield name, value, ShardSpec(full_shape=value.shape)

    engine = SimpleNamespace(
        get_per_tensor_param=lambda: (broken_items(), None),
        get_per_tensor_param_delta_shard=lambda: (hf_delta_export(broken_shards(), snaps, _hf_entry_identity), None),
    )
    sender._shard_seeded = phase == "steady"
    manager = object.__new__(CheckpointEngineManager)
    manager.backend_cls = DeltaShardedCheckpointEngine
    manager.config = CheckpointEngineConfig(backend="delta_sharded")
    manager._delta_transfer_cancelled = False
    received, receiver_errors = [], []

    def receive():
        try:
            received.extend(receiver.receive_weights())
        except Exception as error:
            receiver_errors.append(error)
            raise

    async def transfer():
        loop = asyncio.get_running_loop()
        callback_errors = []
        previous_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda loop, context: callback_errors.append(context))
        try:
            with pytest.raises(RuntimeError, match="injected export failure"):
                await manager._wait_for_transfer(sender.send_weights(engine), asyncio.to_thread(receive))
            assert not callback_errors
        finally:
            loop.set_exception_handler(previous_handler)

    asyncio.run(transfer())
    assert len(received) == int(after_flush)
    assert len(receiver_errors) == 1
    assert isinstance(receiver_errors[0], RuntimeError)
    assert "Delta weight export failed" in str(receiver_errors[0])

    # Reuse the metadata stream after the abort, including the partially applied
    # case. The recovery seed must contain every current value with no stale end.
    sender.reset_delta_state()
    healthy_engine = SimpleNamespace(
        get_per_tensor_param=lambda: (iter(weights.items()), None),
        prime_delta_snapshots=lambda: prime_delta_snapshots(shards(), snaps, pin=False),
    )
    asyncio.run(sender.send_weights(healthy_engine))
    retried = list(receiver.receive_weights())
    assert [is_last for _, is_last in retried] == [False, False, True]
    actual = torch.cat([dict(named)["__values__"] for named, _ in retried])
    torch.testing.assert_close(actual, torch.cat(list(weights.values())), rtol=0, atol=0)


@pytest.mark.parametrize("empty", [False, True])
def test_snapshot_failure_does_not_append_abort_after_stream_end(metadata_stream, empty):
    sender, receiver = metadata_stream

    def failed_prime():
        raise RuntimeError("snapshot failure")

    engine = SimpleNamespace(
        get_per_tensor_param=lambda: (iter([] if empty else [("w", torch.ones(1))]), None),
        prime_delta_snapshots=failed_prime,
    )
    with pytest.raises(RuntimeError, match="snapshot failure"):
        asyncio.run(sender.send_weights(engine))
    assert len(list(receiver.receive_weights())) == int(not empty)
    assert not receiver.socket.poll(0), "completed stream must not leave a stale abort for the next update"


@pytest.mark.parametrize("backend", ["vllm_sparse_nccl", "vllm_nccl"])
@pytest.mark.parametrize("failed_first", [True, False])
@pytest.mark.parametrize(
    "method,args",
    [
        ("start_weight_update", ()),
        ("finish_weight_update", ("step-1",)),
        ("update_weights", ({},)),
        ("shutdown_weight_transfer_engine", ()),
        ("init_weight_transfer_engine", ({"rank_offset": 1},)),
        ("init_weight_transfer_engine", ({"num_consumers": 2},)),
        ("init_weight_transfer_engine", ({"packed": True},)),
    ],
)
def test_native_fanout_error_policy(monkeypatch, caplog, method, args, failed_first, backend):
    failed, peer = Future(), Future()
    failed.set_exception(RuntimeError("receiver failed"))
    waiting = Event()

    def get(refs):
        if refs == [peer]:
            waiting.set()
        # Match Ray's batch get: any ready task error is raised without
        # waiting for other references, regardless of submission order.
        done, pending = wait(refs, timeout=3, return_when=FIRST_EXCEPTION)
        for ref in refs:
            if ref in done and ref.exception() is not None:
                raise ref.exception()
        assert not pending, "test RPC did not complete"
        return [ref.result() for ref in refs]

    monkeypatch.setattr("verl.checkpoint_engine.vllm_weight_transfer.ray.get", get)
    refs = [failed, peer] if failed_first else [peer, failed]
    handles = [SimpleNamespace(**{method: SimpleNamespace(remote=lambda *args, ref=ref: ref)}) for ref in refs]
    sender = CheckpointEngineRegistry.new(backend, bucket_size=4)
    sender.configure_targets(handles, [1, 1])
    client = sender._client
    with ThreadPoolExecutor(max_workers=1) as pool:
        call = pool.submit(getattr(client, method), *args)
        try:
            if backend == "vllm_sparse_nccl":
                assert waiting.wait(1), "failure returned before waiting for the sibling RPC"
                assert not call.done()
                assert "no deadline" in caplog.text
            else:
                with pytest.raises(RuntimeError, match="receiver failed"):
                    call.result(timeout=1)
                assert not peer.done(), "non-sparse failure waited for the sibling RPC"
                assert not waiting.is_set()
                assert "Recreate" in caplog.text
            assert "receiver failed" in caplog.text
        finally:
            peer.set_result(None)
        with pytest.raises(RuntimeError, match="receiver failed"):
            call.result(timeout=3)
    if backend != "vllm_sparse_nccl":
        # Completing the old peer does not establish a consistent native session.
        with pytest.raises(RuntimeError, match="RPC failed.*Recreate"):
            client.start_weight_update()


@pytest.mark.parametrize("backend", ["vllm_sparse_nccl", "vllm_nccl"])
def test_native_fanout_submission_error_policy(monkeypatch, caplog, backend):
    peer = Future()
    waiting = Event()

    def get(refs):
        waiting.set()
        return [ref.result(timeout=3) for ref in refs]

    def reject_submission():
        raise RuntimeError("submission failed")

    monkeypatch.setattr("verl.checkpoint_engine.vllm_weight_transfer.ray.get", get)
    sender = CheckpointEngineRegistry.new(backend, bucket_size=4)
    sender.configure_targets(
        [
            SimpleNamespace(start_weight_update=SimpleNamespace(remote=lambda: peer)),
            SimpleNamespace(start_weight_update=SimpleNamespace(remote=reject_submission)),
        ],
        [1, 1],
    )
    client = sender._client
    with ThreadPoolExecutor(max_workers=1) as pool:
        call = pool.submit(client.start_weight_update)
        try:
            if backend == "vllm_sparse_nccl":
                assert waiting.wait(1), "submission failure abandoned an already launched RPC"
                assert not call.done()
                assert "no deadline" in caplog.text
            else:
                with pytest.raises(RuntimeError, match="submission failed"):
                    call.result(timeout=1)
                assert not peer.done()
                assert not waiting.is_set()
                assert "Recreate" in caplog.text
            assert "submission failed" in caplog.text
        finally:
            peer.set_result(None)
        with pytest.raises(RuntimeError, match="submission failed"):
            call.result(timeout=3)
    if backend != "vllm_sparse_nccl":
        with pytest.raises(RuntimeError, match="RPC failed.*Recreate"):
            client.start_weight_update()


@pytest.mark.parametrize("backend", ["vllm_ipc", "vllm_nccl", "vllm_sharded_rdt", "vllm_nccl_m2n"])
def test_failed_nonsparse_update_refuses_reuse(monkeypatch, backend):
    sender = CheckpointEngineRegistry.new(backend, bucket_size=4, rebuild_group=True)
    attempts = []
    failure = RuntimeError("native update failed")

    def get(refs):
        raise failure

    def submit():
        attempts.append("start")
        return object()

    monkeypatch.setattr("verl.checkpoint_engine.vllm_weight_transfer.ray.get", get)
    handles = [SimpleNamespace(start_weight_update=SimpleNamespace(remote=submit))]
    sender.configure_targets(handles, [1])
    trainer = SimpleNamespace(
        send_weights=lambda: sender._client.start_weight_update(),
        shutdown=lambda: attempts.append("shutdown"),
    )
    sender._trainer_engine = trainer
    with pytest.raises(RuntimeError, match="native update failed") as caught:
        asyncio.run(sender.send_weights(object()))
    assert caught.value is failure
    for targets in (handles, [object()]):
        with pytest.raises(RuntimeError, match="update or cleanup failed.*Recreate"):
            sender.configure_targets(targets, [1])
    with pytest.raises(RuntimeError, match="update or cleanup failed.*Recreate"):
        asyncio.run(sender.send_weights(object()))
    with pytest.raises(RuntimeError, match="update or cleanup failed.*Recreate"):
        sender.finalize()
    assert sender._trainer_engine is trainer
    assert attempts == ["start"]


@pytest.mark.parametrize("failure", ["trainer", "receiver"])
def test_failed_native_shutdown_refuses_reset_and_reinitialization(monkeypatch, failure):
    monkeypatch.setattr("verl.checkpoint_engine.vllm_weight_transfer._dist_rank_world", lambda: (0, 1))
    sender = CheckpointEngineRegistry.new("vllm_sparse_nccl", bucket_size=4)
    calls = []

    def shutdown(stage):
        calls.append(stage)
        if stage == failure:
            raise RuntimeError(f"{stage} cleanup failure")

    trainer = SimpleNamespace(shutdown=lambda: shutdown("trainer"))
    sender._trainer_engine = trainer
    sender._client = SimpleNamespace(shutdown_weight_transfer_engine=lambda: shutdown("receiver"))
    with pytest.raises(RuntimeError, match=f"{failure} cleanup failure"):
        sender.reset_delta_state()
    assert sender._trainer_engine is trainer
    attempted = list(calls)
    with pytest.raises(RuntimeError, match="cleanup failed.*Recreate"):
        sender.reset_delta_state()
    with pytest.raises(RuntimeError, match="cleanup failed.*Recreate"):
        sender._ensure_trainer_engine(object())
    assert calls == attempted


def test_failed_native_initialization_refuses_reset_and_reinitialization(monkeypatch):
    _install_fake_vllm_weight_transfer(monkeypatch)
    from vllm.distributed.weight_transfer import WeightTransferTrainerFactory

    monkeypatch.setattr("verl.checkpoint_engine.vllm_weight_transfer._dist_rank_world", lambda: (0, 1))
    monkeypatch.setattr(
        "verl.checkpoint_engine.vllm_weight_transfer._build_trainer_init_info", lambda *args, **kwargs: None
    )
    sender = CheckpointEngineRegistry.new("vllm_sparse_nccl", bucket_size=4)
    sender._client = object()
    attempts = []

    def failed_init(**kwargs):
        attempts.append(kwargs)
        # Factory initialization may have already allocated remote state before
        # raising, without returning a trainer object that owns its cleanup.
        raise RuntimeError("partial initialization failure")

    monkeypatch.setattr(WeightTransferTrainerFactory, "trainer_init", failed_init)
    with pytest.raises(RuntimeError, match="partial initialization failure"):
        sender._ensure_trainer_engine(object())
    assert sender._trainer_engine is None
    with pytest.raises(RuntimeError, match="initialization, update or cleanup failed.*Recreate"):
        sender.reset_delta_state()
    with pytest.raises(RuntimeError, match="initialization, update or cleanup failed.*Recreate"):
        sender._ensure_trainer_engine(object())
    assert len(attempts) == 1


@pytest.mark.parametrize("failure", ["start", "export", "flush", "finish"])
def test_incomplete_native_session_refuses_reuse_before_teardown(monkeypatch, failure):
    _install_fake_vllm_weight_transfer(monkeypatch)
    monkeypatch.setattr("verl.checkpoint_engine.vllm_weight_transfer._dist_rank_world", lambda: (0, 1))
    sender = CheckpointEngineRegistry.new("vllm_sparse_nccl", bucket_size=4, rebuild_group=True)
    calls = []
    active = False

    def step(name):
        nonlocal active
        calls.append(name)
        if name == "start":
            # A partial fanout can open one replica's session before another fails.
            active = True
        if name == failure:
            raise RuntimeError(f"injected {failure} failure")
        if name == "finish":
            active = False

    def receiver_shutdown():
        calls.append("receiver_shutdown")
        # vLLM 0.35.0 Worker.shutdown_weight_transfer_engine has this guard.
        if active:
            raise RuntimeError("Cannot release a trainer connection during a weight update")

    trainer = SimpleNamespace(
        send_weight_chunk=lambda patches: step("flush"),
        shutdown=lambda: step("trainer_shutdown"),
    )
    sender._trainer_engine = trainer
    sender._client = SimpleNamespace(
        start_weight_update=lambda: step("start"),
        finish_weight_update=lambda: step("finish"),
        shutdown_weight_transfer_engine=receiver_shutdown,
    )
    handle = object()
    sender._target_sig = ((id(handle), 1),)

    def weights():
        yield "w0", torch.ones(1)
        step("export")

    engine = SimpleNamespace(
        get_per_tensor_param=lambda **kwargs: (weights(), None),
        prime_delta_snapshots=lambda: None,
    )
    with pytest.raises(RuntimeError, match=f"injected {failure} failure"):
        asyncio.run(sender.send_weights(engine))
    attempted = list(calls)
    for operation in [
        sender.reset_delta_state,
        sender.finalize,
        lambda: sender.configure_targets([handle], [1]),
        lambda: sender.configure_targets([object()], [1]),
        lambda: sender._ensure_trainer_engine(engine),
    ]:
        with pytest.raises(RuntimeError, match="update session.*Recreate"):
            operation()
    assert calls == attempted
    assert sender._trainer_engine is trainer


def test_trainer_failure_bounds_wait_for_unreleased_metadata_reader(metadata_stream, caplog):
    sender, receiver = metadata_stream
    receiver.socket.setsockopt(zmq.RCVTIMEO, -1)  # Match production's unbounded recv.
    manager = object.__new__(CheckpointEngineManager)
    manager.backend_cls = DeltaShardedCheckpointEngine
    manager.config = SimpleNamespace(delta_settle_timeout_s=0.05)
    manager._delta_transfer_cancelled = False
    manager._delta_cleanup_failed = False
    entered, exited = Event(), Event()

    def read():
        entered.set()
        try:
            return list(receiver.receive_weights())
        finally:
            exited.set()

    async def run():
        reader = asyncio.get_running_loop().run_in_executor(None, read)

        async def failed_before_send():
            assert await asyncio.to_thread(entered.wait, 1)
            raise ValueError("trainer failed before send_weights")

        try:
            with pytest.raises(ValueError, match="trainer failed before send_weights"):
                await asyncio.wait_for(manager._wait_for_transfer(failed_before_send(), reader), timeout=0.75)
            assert not exited.is_set(), "returning an error does not stop the remote reader"
            assert manager._delta_transfer_cancelled
            with pytest.raises(RuntimeError, match="remote workers.*Recreate"):
                await manager._reset_delta_state_on_retry()
            assert "trainer failed before send_weights" in caplog.text
            assert "did not settle" in caplog.text
        finally:
            sender.socket.send_string(sender.topic, flags=zmq.SNDMORE)
            sender.socket.send_pyobj({"is_last": True, "terminal_empty": True})
            assert await asyncio.to_thread(exited.wait, 1)
            await asyncio.gather(reader, return_exceptions=True)

    asyncio.run(run())


def test_delta_settlement_preserves_first_observed_error(caplog):
    manager = object.__new__(CheckpointEngineManager)
    manager.backend_cls = DeltaShardedCheckpointEngine
    manager.config = SimpleNamespace(delta_settle_timeout_s=1)
    manager._delta_transfer_cancelled = False

    async def run():
        failed = asyncio.Event()

        async def trainer():
            await failed.wait()
            await asyncio.sleep(0)
            raise RuntimeError("secondary trainer error")

        async def receiver():
            failed.set()
            raise ValueError("receiver root cause")

        with pytest.raises(ValueError, match="receiver root cause"):
            await manager._wait_for_transfer(trainer(), receiver())
        assert not manager._delta_transfer_cancelled
        assert "receiver root cause" in caplog.text

    asyncio.run(run())


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_delta_settlement_timeout_cannot_disable_the_bound(timeout):
    with pytest.raises(ValueError, match="finite and positive"):
        CheckpointEngineConfig(delta_settle_timeout_s=timeout)


def test_delta_success_has_no_failure_settlement_deadline():
    manager = object.__new__(CheckpointEngineManager)
    manager.backend_cls = DeltaShardedCheckpointEngine
    manager.config = CheckpointEngineConfig(delta_settle_timeout_s=0.01)
    manager._delta_transfer_cancelled = False

    async def run():
        async def successful():
            await asyncio.sleep(0.03)
            return {"weights": "complete"}

        assert await manager._wait_for_transfer(successful()) == [{"weights": "complete"}]
        assert not manager._delta_transfer_cancelled

    asyncio.run(run())
