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
"""Deterministic CPU-only behavioral tests for colocated weight-sync ordering (#8976).

Exercises production ``BucketedWeightSender.async_send_weights``,
``BucketedWeightSender._direct_send_large_weight``, and
``ActorRolloutRefWorker.update_weights`` without requiring GPU hardware,
PyTorch CUDA, or Ray. Models an asynchronous producer stream (e.g. optimizer
step / CPU-offload recall) whose writes only become visible after
``get_torch_device().synchronize()``.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BWT_PATH = ROOT / "verl/workers/rollout/vllm/utils/bucketed_weight_transfer.py"
ENGINE_WORKERS_PATH = ROOT / "verl/workers/engine_workers.py"


class _FakeTensor:
    """Minimal byte-backed tensor stand-in supporting view/copy_ semantics."""

    def __init__(self, data: bytearray, *, dtype: str = "float32", element_size: int = 4):
        self._data = data
        self.dtype = dtype
        self._element_size = element_size
        self.shape = (len(data) // element_size,)

    @property
    def nbytes(self) -> int:
        return len(self._data)

    def element_size(self) -> int:
        return self._element_size

    def to_bytes(self) -> bytes:
        return bytes(self._data)


class _FakeBufferSlice:
    def __init__(self, buf: bytearray, start: int, end: int):
        self._buf = buf
        self._start = start
        self._end = end

    def view(self, *_args, **_kwargs):
        return self

    def copy_(self, src: _FakeTensor, non_blocking: bool = False):
        assert len(src._data) == self._end - self._start
        self._buf[self._start : self._end] = src._data
        return self


class _FakeByteBuffer:
    def __init__(self, size: int):
        self.raw = bytearray(size)

    def __getitem__(self, key: slice) -> _FakeBufferSlice:
        assert isinstance(key, slice)
        return _FakeBufferSlice(self.raw, key.start, key.stop)


class _AsyncDeviceSimulator:
    """Simulates a GPU device with pending async producer work (optimizer/offload).

    Writes queued via ``queue_async_write`` are only committed into ``visible``
    once ``synchronize()`` is called, reproducing the #8976 producer/consumer race.
    """

    def __init__(self):
        self.events: list[str] = []
        self.visible: dict[str, bytearray] = {}
        self.pending: dict[str, bytes] = {}
        self.sync_count = 0

    def set_initial(self, name: str, payload: bytes) -> None:
        self.visible[name] = bytearray(payload)

    def queue_async_write(self, name: str, payload: bytes) -> None:
        self.pending[name] = payload

    def synchronize(self) -> None:
        self.sync_count += 1
        self.events.append("synchronize")
        for name, payload in list(self.pending.items()):
            self.visible[name] = bytearray(payload)
        self.pending.clear()

    def empty_cache(self) -> None:
        self.events.append("empty_cache")

    def ipc_collect(self) -> None:
        self.events.append("ipc_collect")


class _RecordingSocket:
    def __init__(self, events: list[str], on_send=None):
        self.events = events
        self.messages: list[dict] = []
        self._on_send = on_send

    def send_pyobj(self, message, flags=0):
        self.events.append(f"send_pyobj:last={message.get('is_last') if isinstance(message, dict) else 'raw'}")
        self.messages.append(message)
        if self._on_send is not None:
            self._on_send(message)

    def recv(self):
        return b""

    def poll(self, *_args, **_kwargs):
        return 1

    def close(self):
        pass


async def _ensure_async_iterator(obj):
    if hasattr(obj, "__aiter__"):
        async for item in obj:
            yield item
    else:
        for item in obj:
            yield item


def _load_bucketed_sender_class(device: _AsyncDeviceSimulator, *, reduce_tensor_fn=None):
    """Extract production BucketedWeightSender methods from bucketed_weight_transfer.py."""
    tree = ast.parse(BWT_PATH.read_text(encoding="utf-8"))
    cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BucketedWeightSender")
    method_names = {"async_send_weights", "_request", "_direct_send_large_weight"}
    methods = [
        n
        for n in cls_node.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in method_names
    ]
    # Remove the local `from verl.utils.misc.py_functional import ensure_async_iterator` import
    # inside async_send_weights so the test runs without importing top-level verl (ray/torch).
    for fn in methods:
        fn.body = [
            stmt
            for stmt in fn.body
            if not (isinstance(stmt, ast.ImportFrom) and stmt.module == "verl.utils.misc.py_functional")
        ]

    stub_cls = ast.ClassDef(
        name="BucketedWeightSender", bases=[], keywords=[], body=methods, decorator_list=[]
    )
    module = ast.Module(
        body=[*ast.parse("from __future__ import annotations").body, stub_cls],
        type_ignores=[],
    )
    ns = {
        "logger": logging.getLogger(__name__),
        "get_torch_device": lambda: device,
        "ensure_async_iterator": _ensure_async_iterator,
        "reduce_tensor": reduce_tensor_fn or (lambda tensor: ("ipc_handle", tensor.to_bytes())),
        "zmq": types.SimpleNamespace(ZMQError=RuntimeError, POLLOUT=2, NOBLOCK=1),
        "TensorMetadata": dict,
    }
    exec(compile(ast.fix_missing_locations(module), str(BWT_PATH), "exec"), ns)
    return ns["BucketedWeightSender"]


def _load_engine_worker_update_weights(device: _AsyncDeviceSimulator):
    """Extract production ActorRolloutRefWorker.update_weights from engine_workers.py."""
    tree = ast.parse(ENGINE_WORKERS_PATH.read_text(encoding="utf-8"))
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ActorRolloutRefWorker"
    )
    fn_node = next(
        n for n in cls_node.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "update_weights"
    )
    fn_node.decorator_list = []
    module = ast.Module(
        body=[*ast.parse("from __future__ import annotations").body, fn_node],
        type_ignores=[],
    )
    ns = {
        "asyncio": asyncio,
        "logger": logging.getLogger(__name__),
        "get_torch_device": lambda: device,
        "set_expandable_segments": lambda enabled: device.events.append(f"expandable_segments:{enabled}"),
        "log_gpu_memory_usage": lambda *_a, **_kw: None,
        "torch": types.SimpleNamespace(
            distributed=types.SimpleNamespace(
                is_initialized=lambda: False,
                get_world_size=lambda: 1,
                barrier=lambda: device.events.append("dist_barrier"),
            )
        ),
    }
    exec(compile(ast.fix_missing_locations(module), str(ENGINE_WORKERS_PATH), "exec"), ns)
    return ns["update_weights"]


@pytest.mark.asyncio
async def test_repro_8976_async_send_weights_synchronizes_before_consuming_generator():
    """Issue #8976 reproducer (BucketedWeightSender.async_send_weights):

    Pending async optimizer/offload work has updated weight 'w0' from STALE to FRESH.
    BucketedWeightSender.async_send_weights must synchronize the device BEFORE iterating
    the lazy weight generator so the exported tensor reads FRESH bytes, not STALE bytes.
    """
    stale = b"\x11" * 16
    fresh = b"\x22" * 16
    device = _AsyncDeviceSimulator()
    device.set_initial("w0", stale)
    device.queue_async_write("w0", fresh)

    sender_cls = _load_bucketed_sender_class(device)
    sender = sender_cls.__new__(sender_cls)
    sender.bucket_size = 64
    sender.bucket_size_mb = 1
    sender.use_shm = False
    sender._reply_pending = False
    sender._sent_last = False

    buf = _FakeByteBuffer(64)
    sock = _RecordingSocket(device.events)
    sender._init_socket = lambda: setattr(sender, "socket", sock)
    sender._init_buffer = lambda: setattr(sender, "buffer", buf)
    sender._cleanup = lambda: None

    def lazy_export():
        device.events.append("export:w0")
        # Reads whatever is currently visible on the device (stale if synchronize() has not run!).
        yield "w0", _FakeTensor(bytearray(device.visible["w0"]))

    await sender.async_send_weights(lazy_export())

    assert bytes(buf.raw[:16]) == fresh, (
        "Bug #8976 reproduced: BucketedWeightSender exported stale pre-optimizer bytes "
        f"(events={device.events})"
    )
    assert device.events.index("synchronize") < device.events.index("export:w0")


@pytest.mark.asyncio
async def test_repro_8976_direct_send_large_weight_synchronizes_before_ipc_request():
    """Large-weight CUDA IPC path must synchronize after the lazy generator produces the
    tensor and BEFORE sending the IPC handle to the receiver process."""
    stale = b"\x33" * 128
    fresh = b"\x44" * 128
    device = _AsyncDeviceSimulator()
    device.set_initial("big_embed", stale)

    observed_at_ipc_send: list[bytes] = []

    def fake_reduce(tensor: _FakeTensor):
        device.events.append("reduce_tensor")
        return ("ipc", tensor)

    sender_cls = _load_bucketed_sender_class(device, reduce_tensor_fn=fake_reduce)
    sender = sender_cls.__new__(sender_cls)
    sender.bucket_size = 64  # smaller than 128-byte tensor -> forces _direct_send_large_weight
    sender.bucket_size_mb = 1
    sender.use_shm = False
    sender._reply_pending = False
    sender._sent_last = False

    def on_send(msg):
        if isinstance(msg, dict) and "big_embed" in msg.get("bucket_meta", {}):
            # Receiver reads the GPU tensor over IPC right when the ZMQ message arrives.
            observed_at_ipc_send.append(bytes(device.visible["big_embed"]))

    buf = _FakeByteBuffer(64)
    sock = _RecordingSocket(device.events, on_send=on_send)
    sender._init_socket = lambda: setattr(sender, "socket", sock)
    sender._init_buffer = lambda: setattr(sender, "buffer", buf)
    sender._cleanup = lambda: None

    def lazy_export():
        # Simulate a lazy export kernel writing the large tensor asynchronously on a stream.
        device.events.append("export:big_embed")
        device.queue_async_write("big_embed", fresh)
        yield "big_embed", _FakeTensor(bytearray(device.visible["big_embed"]))

    await sender.async_send_weights(lazy_export())

    assert observed_at_ipc_send == [fresh], (
        "Direct large-weight IPC request sent before async tensor production was synchronized! "
        f"(events={device.events})"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["naive", "vllm_ipc"])
async def test_repro_8976_engine_worker_colocated_update_weights_synchronizes_before_export(mode):
    """ActorRolloutRefWorker.update_weights must synchronize producer device work BEFORE
    calling get_per_tensor_param() / send_weights() in both naive (vLLM + SGLang) and
    colocated checkpoint-engine modes."""
    stale = b"\x55" * 16
    fresh = b"\x66" * 16
    device = _AsyncDeviceSimulator()
    device.set_initial("w0", stale)
    device.queue_async_write("w0", fresh)

    update_weights = _load_engine_worker_update_weights(device)
    exported_bytes: list[bytes] = []

    def get_per_tensor_param(**_kwargs):
        device.events.append("get_per_tensor_param")
        # Capture immediately to verify producer sync happened BEFORE engine export starts.
        snap = bytes(device.visible["w0"])
        exported_bytes.append(snap)
        return iter([("w0", _FakeTensor(bytearray(snap)))]), None

    async def rollout_update_weights(weights, **_kwargs):
        device.events.append("rollout.update_weights")
        list(weights)

    async def ckpt_send_weights(weights, **_kwargs):
        device.events.append("checkpoint_engine.send_weights")
        list(weights)
        return {}

    worker = types.SimpleNamespace(
        config=types.SimpleNamespace(
            rollout=types.SimpleNamespace(
                checkpoint_engine=types.SimpleNamespace(backend=mode),
                free_cache_engine=False,
                get=lambda key, default=None: {"name": "sglang"}.get(key, default),
            )
        ),
        lora_resync_base=False,
        peft_merge=True,
        base_sync_done=True,
        layered_summon=False,
        checkpoint_engine=types.SimpleNamespace(
            is_colocated=True,
            requires_engine=False,
            send_weights_takes_engine=False,
            send_weights=ckpt_send_weights,
        ),
        actor=types.SimpleNamespace(
            engine=types.SimpleNamespace(
                get_per_tensor_param=get_per_tensor_param,
                is_param_offload_enabled=False,
            )
        ),
        rollout=types.SimpleNamespace(
            update_weights=rollout_update_weights,
        ),
    )

    await update_weights(worker, global_steps=1, mode=mode)

    assert exported_bytes == [fresh], (
        f"Bug #8976 reproduced in ActorRolloutRefWorker.update_weights(mode={mode!r}): "
        f"engine exported stale bytes before synchronize() (events={device.events})"
    )
    assert device.events.index("synchronize") < device.events.index("get_per_tensor_param")


@pytest.mark.asyncio
async def test_8976_multi_round_sha256_manifests_advance_across_async_optimizer_steps():
    """Multi-round manifest regression (mirrors #8976 evidence):

    Across 3 training steps where async optimizer epilogue writes new bytes to every
    parameter, each weight-sync round must deliver distinct SHA-256 digests to the
    receiver (0 frozen rounds).
    """
    import hashlib

    device = _AsyncDeviceSimulator()
    device.set_initial("layer0.weight", b"\x00" * 32)
    device.set_initial("layer1.weight", b"\x00" * 32)

    sender_cls = _load_bucketed_sender_class(device)
    receiver_manifests: list[dict[str, str]] = []

    for step in (1, 2, 3):
        # Simulate async optimizer step mutating parameters on another CUDA stream.
        device.queue_async_write("layer0.weight", bytes([step]) * 32)
        device.queue_async_write("layer1.weight", bytes([step + 10]) * 32)

        sender = sender_cls.__new__(sender_cls)
        sender.bucket_size = 64
        sender.bucket_size_mb = 1
        sender.use_shm = False
        sender._reply_pending = False
        sender._sent_last = False

        buf = _FakeByteBuffer(64)
        round_digests: dict[str, str] = {}

        def on_send(msg, _buf=buf, _digests=round_digests):
            if isinstance(msg, dict) and "bucket_meta" in msg:
                for name, meta in msg["bucket_meta"].items():
                    off = meta["offset"]
                    nbytes = meta["shape"][0] * 4
                    payload = bytes(_buf.raw[off : off + nbytes])
                    _digests[name] = hashlib.sha256(payload).hexdigest()

        sock = _RecordingSocket(device.events, on_send=on_send)
        sender._init_socket = lambda _s=sender, _sock=sock: setattr(_s, "socket", _sock)
        sender._init_buffer = lambda _s=sender, _buf=buf: setattr(_s, "buffer", _buf)
        sender._cleanup = lambda: None

        def lazy_export():
            for name in ("layer0.weight", "layer1.weight"):
                yield name, _FakeTensor(bytearray(device.visible[name]))

        await sender.async_send_weights(lazy_export())
        receiver_manifests.append(round_digests)

    # All 3 rounds must be pairwise distinct (no frozen initial weights).
    assert receiver_manifests[0] != receiver_manifests[1]
    assert receiver_manifests[1] != receiver_manifests[2]
    assert receiver_manifests[0] != receiver_manifests[2]
    expected_step3 = {
        "layer0.weight": hashlib.sha256(bytes([3]) * 32).hexdigest(),
        "layer1.weight": hashlib.sha256(bytes([13]) * 32).hexdigest(),
    }
    assert receiver_manifests[2] == expected_step3


@pytest.mark.asyncio
async def test_8976_multi_bucket_async_iterator_preserves_sync_before_export_and_flushes():
    """Verify sync ordering across multiple buckets yielded from an async iterator."""
    device = _AsyncDeviceSimulator()
    device.set_initial("w0", b"\x00" * 32)
    device.set_initial("w1", b"\x00" * 32)
    device.queue_async_write("w0", b"\xaa" * 32)
    device.queue_async_write("w1", b"\xbb" * 32)

    sender_cls = _load_bucketed_sender_class(device)
    sender = sender_cls.__new__(sender_cls)
    sender.bucket_size = 32  # forces flush between w0 and w1
    sender.bucket_size_mb = 1
    sender.use_shm = True
    sender._reply_pending = False
    sender._sent_last = False

    buf = _FakeByteBuffer(32)
    received: dict[str, bytes] = {}

    def on_send(msg):
        if isinstance(msg, dict) and "bucket_meta" in msg:
            for name, meta in msg["bucket_meta"].items():
                off = meta["offset"]
                received[name] = bytes(buf.raw[off : off + 32])

    sock = _RecordingSocket(device.events, on_send=on_send)
    sender._init_socket = lambda: setattr(sender, "socket", sock)
    sender._init_buffer = lambda: setattr(sender, "buffer", buf)
    sender._cleanup = lambda: None

    async def async_weights():
        for name in ("w0", "w1"):
            device.events.append(f"export:{name}")
            yield name, _FakeTensor(bytearray(device.visible[name]))

    await sender.async_send_weights(async_weights())

    assert received == {"w0": b"\xaa" * 32, "w1": b"\xbb" * 32}
    # Entry sync before w0, flush sync before sending bucket 1, final sync before last bucket.
    assert device.events.index("synchronize") < device.events.index("export:w0")
    assert device.sync_count == 3


@pytest.mark.asyncio
async def test_8976_sender_abort_handshake_preserved_when_generator_fails():
    """If the weight generator raises after entry synchronize(), abort marker still reaches receiver."""
    device = _AsyncDeviceSimulator()
    sender_cls = _load_bucketed_sender_class(device)
    sender = sender_cls.__new__(sender_cls)
    sender.bucket_size = 64
    sender.bucket_size_mb = 1
    sender.use_shm = True
    sender._reply_pending = False
    sender._sent_last = False

    buf = _FakeByteBuffer(64)
    sock = _RecordingSocket(device.events)
    cleaned_up = []
    sender._init_socket = lambda: setattr(sender, "socket", sock)
    sender._init_buffer = lambda: setattr(sender, "buffer", buf)
    sender._cleanup = lambda: cleaned_up.append(True)

    def failing_weights():
        device.events.append("export:boom")
        raise RuntimeError("export failed")
        yield  # pragma: no cover

    with pytest.raises(RuntimeError, match="export failed"):
        await sender.async_send_weights(failing_weights())

    assert device.events.index("synchronize") < device.events.index("export:boom")
    assert any(isinstance(m, dict) and m.get("abort") is True for m in sock.messages)
    assert cleaned_up == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_colocated", [True, False])
async def test_8976_engine_worker_requires_engine_synchronizes_before_send_weights(is_colocated):
    """When checkpoint_engine.requires_engine=True, ActorRolloutRefWorker.update_weights
    must still synchronize producer device work before invoking send_weights(engine)."""
    stale = b"\x77" * 16
    fresh = b"\x88" * 16
    device = _AsyncDeviceSimulator()
    device.set_initial("w0", stale)
    device.queue_async_write("w0", fresh)

    update_weights = _load_engine_worker_update_weights(device)
    observed: list[bytes] = []

    async def send_weights(engine, global_steps=None):
        device.events.append("checkpoint_engine.send_weights(engine)")
        observed.append(bytes(device.visible["w0"]))
        return {"step": global_steps}

    offload_calls = []

    worker = types.SimpleNamespace(
        config=types.SimpleNamespace(
            rollout=types.SimpleNamespace(
                checkpoint_engine=types.SimpleNamespace(backend="vllm_nccl"),
                free_cache_engine=False,
                get=lambda key, default=None: {"name": "vllm"}.get(key, default),
            )
        ),
        lora_resync_base=False,
        checkpoint_engine=types.SimpleNamespace(
            is_colocated=is_colocated,
            requires_engine=True,
            send_weights_takes_engine=False,
            send_weights=send_weights,
        ),
        actor=types.SimpleNamespace(
            engine=types.SimpleNamespace(
                is_param_offload_enabled=True,
                to=lambda *a, **kw: offload_calls.append((a, kw)),
            )
        ),
    )

    metrics = await update_weights(worker, global_steps=7, mode="vllm_nccl")

    assert metrics == {"step": 7}
    assert observed == [fresh]
    assert device.events.index("synchronize") < device.events.index("checkpoint_engine.send_weights(engine)")
    assert len(offload_calls) == 1

