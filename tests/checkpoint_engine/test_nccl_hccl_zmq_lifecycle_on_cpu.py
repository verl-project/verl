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

"""Exercise the checkpoint metadata transport with real loopback sockets and CPU-only collectives."""

import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import ray
import torch
import zmq

from verl.checkpoint_engine import CheckpointEngineRegistry
from verl.checkpoint_engine import nccl_checkpoint_engine as nccl
from verl.utils.distributed.net_utils import get_free_port


def _load_hccl(monkeypatch):
    # HCCL registers under the same name as NCCL. Isolate both the import and that registration.
    spec = importlib.util.find_spec("verl.checkpoint_engine.hccl_checkpoint_engine")
    module = importlib.util.module_from_spec(spec)
    original = CheckpointEngineRegistry.get("nccl")
    with monkeypatch.context() as imports:
        if importlib.util.find_spec("vllm") is None:
            imports.setitem(sys.modules, "vllm.distributed.utils", SimpleNamespace(StatelessProcessGroup=object))
        imports.setitem(sys.modules, spec.name, module)
        try:
            spec.loader.exec_module(module)
        finally:
            CheckpointEngineRegistry.register("nccl")(original)
    return module


@pytest.fixture(params=["nccl", "hccl"])
def backend(request, monkeypatch):
    monkeypatch.setattr(ray.util, "get_node_ip_address", lambda: "127.0.0.1")
    if request.param == "nccl":
        collective = Mock()
        collective.is_group_initialized.side_effect = lambda name: collective.init_collective_group.called
        monkeypatch.setattr(nccl, "collective", collective)
        monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
        return nccl

    hccl = _load_hccl(monkeypatch)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: "cpu", empty_cache=Mock()), raising=False)
    monkeypatch.setattr(hccl, "stateless_init_process_group", Mock(side_effect=lambda *args: Mock()))
    return hccl


@pytest.fixture
def make_engine(backend):
    cls = nccl.NCCLCheckpointEngine if backend is nccl else backend.HCCLCheckpointEngine
    engines = []

    def make(**kwargs):
        engine = cls(bucket_size=64, **kwargs)
        engines.append(engine)
        return engine

    try:
        yield make
    finally:
        for engine in engines:
            engine.close()


@pytest.fixture
def init_group(backend):
    def init(engine, master, rank=1, num_senders=1):
        if backend is nccl:
            metadata = backend.MasterMetadata(master.ip, master.listen_port, master.multi_sender)
            engine.init_process_group(rank, 3, metadata, num_senders)
        else:
            metadata = backend.MasterMetadata(master.ip, master.zmq_port, master.ip, master.dist_port)
            engine.init_process_group(rank, 3, metadata)

    return init


def _deliver(master, client, step, *, new_subscription=False):
    # A fresh SUB needs time to propagate. Probe only on first connect, then send each step exactly once.
    if new_subscription:
        for _ in range(100):
            master.socket.send_string(master.topic, flags=zmq.SNDMORE)
            master.socket.send_pyobj(None)
            if client.socket.poll(20):
                break
        else:
            pytest.fail("subscription did not become ready")

    metadata = {"length": step + 1, "is_last": True, "bucket_meta": {}}
    master.socket.send_string(master.topic, flags=zmq.SNDMORE)
    master.socket.send_pyobj(metadata)
    while True:
        assert client.socket.poll(2000), f"metadata missing at step {step}"
        assert client.socket.recv_string() == client.topic
        received = client.socket.recv_pyobj()
        if received is not None:  # Ignore any outstanding readiness probes.
            assert received == metadata
            return


def _assert_closed(engine, sock, context):
    assert sock.closed
    assert context.closed
    assert engine.socket is engine._zmq_context is engine._zmq_endpoint is None


def test_persistent_subscription(make_engine, init_group):
    master = make_engine(is_master=True)
    client = make_engine()
    init_group(client, master)
    sub = client.socket
    context = sub.context
    _deliver(master, client, 0, new_subscription=True)
    client.finalize()

    for step in range(1, 10):
        init_group(client, master)
        assert client.socket is sub
        assert client._zmq_context is context
        assert sub.linger == 0
        _deliver(master, client, step)
        client.finalize()

    client.close()
    _assert_closed(client, sub, context)


def test_rebuild_closes_only_subscriber(make_engine, init_group):
    master = make_engine(is_master=True, rebuild_group=True)
    client = make_engine(rebuild_group=True)
    pub = master.socket
    for step in range(2):
        init_group(master, master, rank=0)
        init_group(client, master)
        sub = client.socket
        _deliver(master, client, step, new_subscription=True)
        client.finalize()
        _assert_closed(client, sub, sub.context)
        client.finalize()
        master.finalize()
        master.finalize()
        assert master.socket is pub and not pub.closed
        assert master._zmq_context is pub.context and not pub.context.closed
        assert pub.linger == 0

    master.close()
    _assert_closed(master, pub, pub.context)


@pytest.mark.parametrize("rotate", [True, False], ids=["endpoint-change", "closed-socket"])
def test_replace_subscription(make_engine, init_group, rotate):
    master = make_engine(is_master=True)
    client = make_engine()
    init_group(client, master)
    _deliver(master, client, 0, new_subscription=True)
    old = client.socket
    if rotate:
        master = make_engine(is_master=True)
        assert master._zmq_endpoint != client._zmq_endpoint
    else:
        old.close(linger=0)
    init_group(client, master)
    assert old.closed and old.context.closed
    assert client._zmq_endpoint == master._zmq_endpoint
    _deliver(master, client, 1, new_subscription=True)


def test_setup_failure_and_retry(make_engine, init_group):
    master = make_engine(is_master=True)
    pub = master.socket
    master._start_zmq_server()
    assert pub.closed and pub.context.closed

    other = make_engine(is_master=True)
    other.close()
    with pytest.raises(zmq.ZMQError) as exc:
        other._open_zmq(master._zmq_endpoint)
    assert exc.value.errno == zmq.EADDRINUSE
    assert other.socket is other._zmq_context is other._zmq_endpoint is None

    client = make_engine()
    client.topic = b"invalid"  # setsockopt_string requires a string, after connect has succeeded.
    with pytest.raises(TypeError):
        init_group(client, master)
    assert client.socket is client._zmq_context is client._zmq_endpoint is None
    client.topic = master.topic
    init_group(client, master)
    _deliver(master, client, 0, new_subscription=True)


def test_non_consumer_roles(backend, make_engine, init_group):
    master = make_engine(is_master=True)
    client = make_engine()
    init_group(client, master, rank=-1)
    assert client.socket is client._zmq_context is None

    if backend is nccl:
        init_group(client, master, num_senders=2)
        assert client.socket is client._zmq_context is None
        init_group(client, master)
        sub = client.socket
        init_group(client, master, num_senders=2)
        _assert_closed(client, sub, sub.context)

    init_group(client, master)
    sub = client.socket
    init_group(client, master, rank=-1)
    _assert_closed(client, sub, sub.context)


def test_ipv6_loopback(monkeypatch, make_engine, init_group):
    try:
        get_free_port("::1")
    except OSError:
        pytest.skip("IPv6 loopback unavailable")
    monkeypatch.setattr(ray.util, "get_node_ip_address", lambda: "[::1]")
    master = make_engine(is_master=True)
    client = make_engine()
    init_group(client, master)
    for engine in (master, client):
        assert engine.socket.ipv6 == 1
        assert engine.socket.last_endpoint == f"tcp://[::1]:{master._zmq_endpoint[1]}".encode()
    _deliver(master, client, 0, new_subscription=True)
