# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Tests for BucketedWeightSender and BucketedWeightReceiver.

Sender and receiver run in separate processes to match real-world usage
and because CUDA IPC requires distinct processes.
"""

import asyncio
import errno
import multiprocessing as mp
import os
from multiprocessing import shared_memory
import time
import uuid
from multiprocessing.connection import wait
from unittest.mock import Mock

import pytest
import torch

from verl.utils.distributed.device import get_device_name, get_torch_device, is_support_ipc

# Use string checks to avoid initializing CUDA in the main pytest process,
# which would make subsequent fork-based multiprocessing in other tests unsafe.
DEVICE_NAME = get_device_name()
HAS_ACCELERATOR = DEVICE_NAME != "cpu"
HAS_CUDA = "cuda" in DEVICE_NAME

PROCESS_TIMEOUT = 60
# Spawned Ascend workers can spend most of a minute importing vLLM and MindSpeed
# and initializing CANN under coverage.
NPU_TRANSFER_TIMEOUT = 120


def _unique_zmq_handle():
    return f"ipc:///tmp/test-bwt-{uuid.uuid4().hex}.sock"


def _generate_weights(weight_specs, seed):
    """Deterministically generate weights on the best available device from specs.

    Args:
        weight_specs: list of (name, shape, dtype) tuples
        seed: random seed for reproducibility
    Returns:
        list of (name, tensor_on_device) tuples
    """
    device_name = get_device_name()
    device = torch.device(f"{device_name}:0")
    get_torch_device().manual_seed(seed)
    weights = []
    for name, shape, dtype in weight_specs:
        # Generate in float32 then cast, since torch.randn doesn't support all dtypes
        t = torch.randn(shape, dtype=torch.float32, device=device).to(dtype)
        weights.append((name, t))
    return weights


class _FakeSocket:
    def __init__(self):
        self.messages = []

    def send_pyobj(self, message):
        self.messages.append(message)

    def recv(self):
        return b""


class _FakeTorchDevice:
    def __init__(self):
        self.synchronize_calls = 0

    def synchronize(self):
        self.synchronize_calls += 1


def test_sender_accepts_strided_tensor(monkeypatch):
    from verl.workers.rollout.vllm.utils import bucketed_weight_transfer

    base = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    weight = base[:, 0, :]
    buffer = torch.empty(weight.nbytes, dtype=torch.uint8)
    socket = _FakeSocket()
    sender = bucketed_weight_transfer.BucketedWeightSender(
        zmq_handle="ipc:///tmp/test-bwt-unused.sock",
        bucket_size_mb=1,
        use_shm=True,
    )

    assert not weight.is_contiguous()
    with pytest.raises(RuntimeError):
        weight.view(-1).view(torch.uint8)

    monkeypatch.setattr(sender, "_init_socket", lambda: setattr(sender, "socket", socket))
    monkeypatch.setattr(sender, "_init_buffer", lambda: setattr(sender, "buffer", buffer))
    monkeypatch.setattr(sender, "_cleanup", lambda: None)
    monkeypatch.setattr(bucketed_weight_transfer, "get_torch_device", lambda: _FakeTorchDevice())

    asyncio.run(sender.async_send_weights(iter([("strided", weight)])))

    recovered = buffer.view(dtype=weight.dtype).view(weight.shape)

    assert socket.messages == [
        {
            "bucket_meta": {
                "strided": {
                    "name": "strided",
                    "shape": weight.shape,
                    "dtype": weight.dtype,
                    "offset": 0,
                    "handle": None,
                }
            },
            "is_last": True,
        }
    ]
    assert buffer.dtype == torch.uint8
    assert buffer.numel() == weight.nbytes
    assert torch.equal(recovered, weight)


@pytest.mark.parametrize("fail_at", ["buffer", "stream", "reply", "last_reply", "payload_space"])
def test_sender_failure_aborts_receiver(monkeypatch, fail_at):
    """A sender failure must not leave the receiver waiting for the next update."""
    import threading

    from verl.workers.rollout.vllm.utils import bucketed_weight_transfer

    sender_cls = bucketed_weight_transfer.BucketedWeightSender
    init_socket = sender_cls._init_socket
    fake_device = _FakeTorchDevice()

    def no_buffer(*args):
        raise MemoryError("producer failed")

    def reply_fails(sender):
        init_socket(sender)
        sender.socket = _BucketReplyFails(sender.socket, on_last=(fail_at == "last_reply"))

    monkeypatch.setattr(bucketed_weight_transfer, "get_torch_device", lambda: fake_device)

    def unexpected_ipc_query():
        raise AssertionError("SHM cleanup should not query device IPC support")

    monkeypatch.setattr(bucketed_weight_transfer, "is_support_ipc", unexpected_ipc_query)
    if fail_at == "buffer":
        monkeypatch.setattr(bucketed_weight_transfer, "create_shared_memory", no_buffer)
    if fail_at == "payload_space":
        if not hasattr(os, "posix_fallocate"):
            pytest.skip("requires POSIX SHM reservation")

        def no_space(fd, offset, length):
            raise OSError(errno.ENOSPC, "producer failed")

        monkeypatch.setattr(os, "posix_fallocate", no_space)
    if fail_at in {"reply", "last_reply"}:
        monkeypatch.setattr(sender_cls, "_init_socket", reply_fails)
    zmq_handle = _unique_zmq_handle()
    errors = []

    def receive():
        receiver = bucketed_weight_transfer.BucketedWeightReceiver(zmq_handle, torch.device("cpu"), use_shm=True)
        try:
            receiver.receive_weights(lambda weights, is_last: None)
        except RuntimeError as error:
            errors.append(str(error))

    def weights():
        if fail_at == "payload_space":
            # Leave the first copy asynchronous. The reservation failure must
            # synchronize it before the mapping is closed.
            yield "w0", torch.ones(4)
        else:
            yield "w0", torch.ones(1 << 18)  # fills the 1 MiB bucket, so w1 sends it first
        yield "w1", torch.ones(4)
        if fail_at != "last_reply":
            raise ValueError("producer failed")

    receiver_thread = threading.Thread(target=receive, daemon=True)
    receiver_thread.start()
    sender = sender_cls(zmq_handle, bucket_size_mb=1, use_shm=True)
    with pytest.raises((MemoryError, ValueError, OSError), match="producer failed") as error:
        asyncio.run(sender.async_send_weights(weights()))
    if fail_at == "payload_space":
        assert isinstance(error.value, OSError) and error.value.errno == errno.ENOSPC
        assert fake_device.synchronize_calls == 1
    receiver_thread.join(timeout=PROCESS_TIMEOUT)
    assert not receiver_thread.is_alive(), "receiver still waiting for the sender"
    if fail_at == "last_reply":
        assert not errors
    else:
        assert errors and "aborted" in errors[0]


@pytest.mark.parametrize("mode", ["supported", "unsupported", "missing"])
def test_shm_reserves_only_payload(monkeypatch, mode):
    from verl.workers.rollout.vllm.utils import bucketed_weight_transfer as transfer

    calls = []

    def reserve(fd, offset, length):
        calls.append((offset, length))
        if mode == "unsupported":
            raise OSError(errno.EOPNOTSUPP, "unsupported on this filesystem")

    if mode == "missing":
        monkeypatch.delattr(os, "posix_fallocate", raising=False)
    elif not hasattr(os, "posix_fallocate"):
        pytest.skip("requires POSIX SHM reservation")
    else:
        monkeypatch.setattr(os, "posix_fallocate", reserve)

    monkeypatch.setattr(transfer, "get_torch_device", _FakeTorchDevice)
    sender = transfer.BucketedWeightSender(_unique_zmq_handle(), bucket_size_mb=1, use_shm=True)
    socket = _FakeSocket()
    monkeypatch.setattr(sender, "_init_socket", lambda: setattr(sender, "socket", socket))

    weight = torch.arange(32, dtype=torch.int32)
    whole = torch.ones(sender.bucket_size, dtype=torch.uint8)
    snapshots = []

    def weights():
        yield "first", weight
        yield "second", weight
        snapshots.append(sender.buffer[: 2 * weight.nbytes].view(torch.int32).clone())
        yield "whole", whole
        yield "reuse", weight

    asyncio.run(sender.async_send_weights(weights()))
    torch.testing.assert_close(snapshots[0], weight.repeat(2))
    expected = [
        (0, weight.nbytes),
        (weight.nbytes, weight.nbytes),
        (2 * weight.nbytes, whole.nbytes - 2 * weight.nbytes),
    ]
    assert calls == {"supported": expected, "unsupported": expected[:1], "missing": []}[mode]
    assert socket.messages[-1]["is_last"]
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=socket.messages[0]["name"])


@pytest.mark.parametrize("endpoint", ["sender", "receiver"])
@pytest.mark.parametrize(("use_shm", "ipc_supported"), [(True, True), (False, True), (False, False)])
def test_cleanup_collects_device_ipc_only_for_supported_ipc_transfers(monkeypatch, endpoint, use_shm, ipc_supported):
    from verl.workers.rollout.vllm.utils import bucketed_weight_transfer as transfer

    device = Mock()
    probe = Mock(return_value=ipc_supported)
    monkeypatch.setattr(transfer, "get_torch_device", lambda: device)
    monkeypatch.setattr(transfer, "is_support_ipc", probe)
    if endpoint == "sender":
        worker = transfer.BucketedWeightSender(_unique_zmq_handle(), use_shm=use_shm)
    else:
        worker = transfer.BucketedWeightReceiver(_unique_zmq_handle(), torch.device("cpu"), use_shm=use_shm)

    worker._cleanup()

    assert probe.call_count == int(not use_shm)
    assert device.ipc_collect.call_count == int(not use_shm and ipc_supported)
    device.empty_cache.assert_called_once_with()


# ---------------------------------------------------------------------------
# Process entry points (must be module-level for pickling with spawn)
# ---------------------------------------------------------------------------
def _sender_fn(zmq_handle, weight_specs, seed, bucket_size_mb, use_shm):
    """Sender process: generate weights, move to device, send."""
    from verl.workers.rollout.vllm.utils.bucketed_weight_transfer import BucketedWeightSender

    weights = _generate_weights(weight_specs, seed)
    sender = BucketedWeightSender(
        zmq_handle=zmq_handle,
        bucket_size_mb=bucket_size_mb,
        use_shm=use_shm,
    )
    asyncio.run(sender.async_send_weights(iter(weights)))


def _receiver_fn(zmq_handle, use_shm, result_queue):
    """Receiver process: receive weights, send back (name, dtype, shape, checksum)."""
    from verl.utils.distributed.device import get_device_name
    from verl.workers.rollout.vllm.utils.bucketed_weight_transfer import BucketedWeightReceiver

    device = torch.device(f"{get_device_name()}:0")
    receiver = BucketedWeightReceiver(
        zmq_handle=zmq_handle,
        device=device,
        use_shm=use_shm,
    )
    received = []
    receiver.receive_weights(
        on_bucket_received=lambda w, is_last: received.extend([(name, t.clone()) for name, t in w])
    )
    # Only send lightweight metadata + checksum back through the queue
    summaries = [(name, t.dtype, tuple(t.shape), t.float().sum().item()) for name, t in received]
    result_queue.put(summaries)


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------
def _wait_for_npu_transfer(sender_p, receiver_p):
    """Share one deadline and report a failed worker even if its peer is blocked in ZMQ."""
    pending = {p.sentinel: p for p in (sender_p, receiver_p)}
    deadline = time.monotonic() + NPU_TRANSFER_TIMEOUT
    while pending:
        ready = wait(pending, timeout=max(0, deadline - time.monotonic()))
        if not ready:
            names = ", ".join(p.name for p in pending.values())
            pytest.fail(f"Weight transfer timed out after {NPU_TRANSFER_TIMEOUT}s waiting for {names}")
        for sentinel in ready:
            process = pending.pop(sentinel)
            process.join()
            assert process.exitcode == 0, f"{process.name} process failed with exit code {process.exitcode}"


def _transfer_and_validate(weight_specs, bucket_size_mb, use_shm):
    """Spawn sender + receiver processes, then validate received tensors."""
    zmq_handle = _unique_zmq_handle()
    seed = 42
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()

    sender_p = ctx.Process(
        name="Sender",
        target=_sender_fn,
        args=(zmq_handle, weight_specs, seed, bucket_size_mb, use_shm),
    )
    receiver_p = ctx.Process(
        name="Receiver",
        target=_receiver_fn,
        args=(zmq_handle, use_shm, result_queue),
    )

    try:
        sender_p.start()
        receiver_p.start()
        if DEVICE_NAME == "npu":
            _wait_for_npu_transfer(sender_p, receiver_p)
        else:
            sender_p.join(timeout=PROCESS_TIMEOUT)
            receiver_p.join(timeout=PROCESS_TIMEOUT)
            assert sender_p.exitcode == 0, f"Sender process failed with exit code {sender_p.exitcode}"
            assert receiver_p.exitcode == 0, f"Receiver process failed with exit code {receiver_p.exitcode}"

        summaries = result_queue.get(timeout=5)
    finally:
        for process in (sender_p, receiver_p):
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
        result_queue.close()

    # Regenerate expected weights on device with the same seed
    expected = _generate_weights(weight_specs, seed)

    assert len(summaries) == len(expected), f"Expected {len(expected)} weights, got {len(summaries)}"

    for (exp_name, exp_tensor), (recv_name, recv_dtype, recv_shape, recv_cksum) in zip(
        expected, summaries, strict=False
    ):
        assert exp_name == recv_name, f"Name mismatch: expected {exp_name}, got {recv_name}"
        assert tuple(exp_tensor.shape) == recv_shape, (
            f"Shape mismatch for {exp_name}: expected {tuple(exp_tensor.shape)}, got {recv_shape}"
        )
        assert exp_tensor.dtype == recv_dtype, (
            f"Dtype mismatch for {exp_name}: expected {exp_tensor.dtype}, got {recv_dtype}"
        )
        exp_sum = exp_tensor.float().sum().item()
        assert exp_sum == recv_cksum, f"Data mismatch for {exp_name}"


# ---------------------------------------------------------------------------
# Shared memory tests
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not (HAS_ACCELERATOR and not HAS_CUDA), reason="Requires (shm only tested)")
class TestBucketedWeightTransferSHM:
    """Test BucketedWeightSender/Receiver via shared memory path."""

    def test_single_small_weight(self):
        specs = [("layer.weight", (32, 16), torch.float32)]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=True)

    def test_multiple_weights_single_bucket(self):
        specs = [
            ("layer0.weight", (16, 16), torch.float32),
            ("layer0.bias", (16,), torch.float32),
            ("layer1.weight", (16, 8), torch.bfloat16),
        ]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=True)

    def test_multiple_buckets(self):
        # ~64 KB each x 20 = ~1.25 MB, bucket = 1 MB => spans 2 buckets
        specs = [(f"layer{i}.weight", (128, 128), torch.float32) for i in range(20)]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=True)

    def test_mixed_dtypes(self):
        specs = [
            ("fp32_param", (64, 64), torch.float32),
            ("bf16_param", (64, 64), torch.bfloat16),
            ("fp16_param", (32, 32), torch.float16),
        ]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=True)

    def test_empty_weights(self):
        _transfer_and_validate([], bucket_size_mb=1, use_shm=True)


# ---------------------------------------------------------------------------
# CUDA IPC tests (CUDA only — IPC is not supported on NPU)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not is_support_ipc(), reason="Requires IPC support")
class TestBucketedWeightTransferIPC:
    """Test BucketedWeightSender/Receiver via CUDA IPC path."""

    def test_single_small_weight(self):
        specs = [("layer.weight", (32, 16), torch.float32)]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=False)

    def test_multiple_weights_single_bucket(self):
        specs = [
            ("layer0.weight", (16, 16), torch.float32),
            ("layer0.bias", (16,), torch.float32),
            ("layer1.weight", (16, 8), torch.bfloat16),
        ]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=False)

    def test_multiple_buckets(self):
        specs = [(f"layer{i}.weight", (128, 128), torch.float32) for i in range(20)]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=False)

    def test_mixed_dtypes(self):
        specs = [
            ("__delta_spec__", (5,), torch.uint8),
            ("__positions__", (8,), torch.uint8),
            ("__values__", (2,), torch.bfloat16),
            ("fp32_param", (64, 64), torch.float32),
            ("bf16_param", (64, 64), torch.bfloat16),
            ("fp16_param", (32, 32), torch.float16),
        ]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=False)

    def test_empty_weights(self):
        _transfer_and_validate([], bucket_size_mb=1, use_shm=False)

    def test_exact_bucket_boundary(self):
        # 1 MB bucket = 1048576 bytes; float32 = 4 bytes => 262144 elements
        numel = (1 << 20) // 4
        specs = [("exact_fit", (numel,), torch.float32)]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=False)

    def test_large_weight(self):
        specs = [("embedding", (1024, 1024), torch.float32)]  # 4MB
        specs.extend([(f"layer{i}.weight", (128,), torch.bfloat16) for i in range(5)])
        specs.append(("gate_up_proj", (1024, 1024), torch.float32))  # 4MB
        specs.extend([(f"layer{i}.weight", (128,), torch.bfloat16) for i in range(20)])
        specs.append(("lm_head", (1024, 1024), torch.float32))  # 4MB

        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=False)
