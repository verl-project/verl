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
"""Cleanup must depend on the acquired buffer even if platform discovery fails."""

import asyncio
from unittest.mock import Mock, call

import pytest
import torch

from verl.utils.distributed import device
from verl.workers.rollout.vllm.utils import bucketed_weight_transfer as transfer


@pytest.fixture
def platform(monkeypatch):
    platform = Mock(device_name="cpu")
    platform.current_device.return_value = 0
    platform.is_ipc_supported.side_effect = RuntimeError("board query failed")
    monkeypatch.setattr(device, "get_platform", lambda: platform)
    return platform


@pytest.mark.parametrize("sender", [True, False])
@pytest.mark.parametrize("use_shm", [True, False])
def test_cleanup_uses_acquired_buffer(platform, sender, use_shm):
    if sender:
        worker = transfer.BucketedWeightSender("inproc://test", use_shm=use_shm)
    else:
        worker = transfer.BucketedWeightReceiver("inproc://test", torch.device("cpu"), use_shm=use_shm)
        worker._ack_pending = True

    worker.socket = platform.socket
    worker.buffer = torch.empty(1, dtype=torch.uint8)
    if use_shm:
        worker.shm = platform.shm
    worker._cleanup()

    assert worker.buffer is worker.shm is worker.socket is None
    platform.is_ipc_supported.assert_not_called()
    expected = [call.socket.close()] if sender else [call.device_module.synchronize()]
    if use_shm:
        expected.append(call.shm.close())
        if sender:
            expected.append(call.shm.unlink())
    else:
        expected.append(call.device_module.ipc_collect())
    expected.append(call.device_module.empty_cache())
    if not sender:
        expected.extend([call.socket.send(b""), call.socket.close()])
    assert platform.mock_calls == expected


@pytest.mark.parametrize("sender", [True, False])
@pytest.mark.parametrize("acquired", [True, False])
def test_ipc_setup_failure_preserves_original_error(monkeypatch, platform, sender, acquired):
    error = ConnectionError("setup failed")
    if sender:
        worker = transfer.BucketedWeightSender("inproc://test", bucket_size_mb=1)
        acquire = Mock()
        monkeypatch.setattr(transfer, "reduce_tensor", acquire)
        handshake = platform.socket.send_pyobj
    else:
        worker = transfer.BucketedWeightReceiver("inproc://test", torch.device("cpu"))
        acquire = Mock(return_value=torch.empty(1, dtype=torch.uint8))
        monkeypatch.setattr(transfer, "rebuild_ipc", acquire)
        handshake = platform.socket.send

    monkeypatch.setattr(worker, "_init_socket", lambda: setattr(worker, "socket", platform.socket))
    failure_point = handshake if acquired else acquire
    failure_point.side_effect = error
    with pytest.raises(ConnectionError) as exc:
        if sender:
            asyncio.run(worker.async_send_weights([]))
        else:
            worker.receive_weights(Mock())

    assert exc.value is error
    assert worker.buffer is None
    platform.is_ipc_supported.assert_not_called()
    assert platform.device_module.ipc_collect.call_count == int(acquired)
    platform.device_module.empty_cache.assert_called_once_with()


@pytest.mark.parametrize("sender", [True, False])
def test_shm_handshake_error_releases_segment(monkeypatch, platform, sender):
    shm = Mock(buf=bytearray(1))
    socket = platform.socket
    if sender:
        worker = transfer.BucketedWeightSender("inproc://test", use_shm=True)
        monkeypatch.setattr(transfer, "create_shared_memory", lambda size, name: shm)
        socket.recv.side_effect = ConnectionError("handshake failed")
    else:
        worker = transfer.BucketedWeightReceiver("inproc://test", torch.device("cpu"), use_shm=True)
        socket.recv_pyobj.return_value = {"name": "test", "size": 1}
        monkeypatch.setattr(transfer.shared_memory, "SharedMemory", lambda name: shm)
        socket.send.side_effect = ConnectionError("handshake failed")

    monkeypatch.setattr(worker, "_init_socket", lambda: setattr(worker, "socket", socket))
    with pytest.raises(ConnectionError, match="handshake failed"):
        if sender:
            asyncio.run(worker.async_send_weights([]))
        else:
            worker.receive_weights(Mock())

    shm.close.assert_called_once_with()
    assert shm.unlink.call_count == int(sender)
    platform.is_ipc_supported.assert_not_called()
    platform.device_module.ipc_collect.assert_not_called()


def test_ipc_collection_error_is_not_silenced_or_acknowledged(platform):
    worker = transfer.BucketedWeightReceiver("inproc://test", torch.device("cpu"))
    worker.buffer = torch.empty(1, dtype=torch.uint8)
    worker.socket = platform.socket
    worker._ack_pending = True
    platform.device_module.ipc_collect.side_effect = RuntimeError("collection failed")
    with pytest.raises(RuntimeError, match="collection failed"):
        worker._cleanup()
    platform.socket.send.assert_not_called()
