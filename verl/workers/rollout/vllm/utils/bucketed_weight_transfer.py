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
"""
Bucketed weight transfer via ZMQ + IPC (or shared memory fallback).

Not recommended depending on vllm for this file.
"""

import logging
import os
from multiprocessing import shared_memory
from typing import Callable, TypedDict

import torch
import zmq
from torch.multiprocessing.reductions import reduce_tensor
from typing_extensions import NotRequired

from verl.utils.distributed.device import get_device_id, get_device_name, get_torch_device, is_support_ipc
from verl.utils.expert_weight_shards import ExpertWeightFragment, fragment_from_wire

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class TensorMetadata(TypedDict):
    name: str
    shape: torch.Size
    dtype: torch.dtype
    offset: int
    handle: tuple
    expert_fragment: NotRequired[dict]


# copy from https://github.com/vllm-project/vllm/blob/main/examples/offline_inference/rlhf_utils.py
def rebuild_ipc(handle: tuple[Callable, tuple], device_id: int | None = None) -> torch.Tensor:
    func, args = handle
    list_args = list(args)
    if device_id is not None:
        # the key is to change device id to the current device id
        # in case two processes have different CUDA_VISIBLE_DEVICES
        list_args[6] = device_id
    buffer = func(*list_args)
    return buffer


def create_shared_memory(size: int, name: str):
    """Create shared memory for weight transfer. If already exists, attach to it."""
    try:
        shm = shared_memory.SharedMemory(name=name, create=True, size=size)
    except FileExistsError:
        shm = shared_memory.SharedMemory(name=name)
        assert shm.size >= size, f"Stale shm segment '{name}': expected {size} bytes, got {shm.size}"
    return shm


def rebuild_shared_memory(name: str, size: int, dtype=torch.uint8):
    """Rebuild tensor from shared memory."""
    shm = shared_memory.SharedMemory(name=name)
    tensor = torch.frombuffer(shm.buf[:size], dtype=dtype)

    return tensor, shm


class BucketedWeightSender:
    """
    Send model weights via bucketed IPC transfer over ZMQ.

    Packs weight tensors into a fixed-size communication buffer and sends them
    in buckets to the receiver. Supports CUDA IPC and shared memory fallback.

    Args:
        zmq_handle: ZMQ IPC socket path (e.g., "ipc:///tmp/rl-colocate-zmq-<uuid>.sock")
        bucket_size_mb: Communication buffer size in MB
        use_shm: Use shared memory instead of CUDA IPC (for NPU compatibility)
        expert_fragments: Synchronize receiver failures across the WORLD fragment broadcast group.
    """

    def __init__(
        self,
        zmq_handle: str,
        bucket_size_mb: int = 512,
        use_shm: bool = False,
        expert_fragments: bool = False,
    ):
        self.zmq_handle = zmq_handle
        self.expert_fragments = expert_fragments
        self.bucket_size_mb = bucket_size_mb
        self.bucket_size = int(bucket_size_mb) << 20
        self.use_shm = use_shm

        self.zmq_context = zmq.Context.instance()
        self.socket = None
        self.buffer = None
        self.shm = None
        self._reply_pending = False
        self._sent_last = False

    async def async_send_weights(self, weights):
        """
        Send weights to the receiver. Accepts a sync generator or async iterator.

        Args:
            weights: Generator or async iterator yielding (name, tensor) pairs
        """
        from verl.utils.misc.py_functional import ensure_async_iterator

        self._reply_pending = False
        self._sent_last = False
        try:
            self._init_socket()
            self._init_buffer()

            # send bucket weights
            offset = 0
            bucket_meta: dict[str, TensorMetadata] = {}
            # dtype = PrecisionType.to_dtype(self.config.dtype)
            async for name, weight in ensure_async_iterator(weights):
                fragment = weight if isinstance(weight, ExpertWeightFragment) else None
                wire_key = fragment.wire_key if fragment is not None else name
                if fragment is not None:
                    if name != fragment.name:
                        raise ValueError("Expert fragment name does not match its weight stream entry")
                    weight = fragment.data
                # model parameters are in fp32 full precision
                # (vermouth1992) we should not force cast weight here because some parameters
                # (such as moe gate) have to keep fp32 precision. If a weight is bf16 in the rollout side,
                # the rollout should automatically cast on demand. However, this would incur a higher weight
                # transfer volume.
                # weight = weight.to(dtype, non_blocking=True)

                # Align each tensor before the receiver views the byte buffer
                # using that tensor's dtype.
                alignment = weight.element_size()
                offset = (offset + alignment - 1) // alignment * alignment

                # fill the tensor bucket
                if offset + weight.nbytes > self.bucket_size and len(bucket_meta) > 0:
                    get_torch_device().synchronize()
                    self._request({"bucket_meta": bucket_meta, "is_last": False})
                    bucket_meta = {}
                    offset = 0

                if offset + weight.nbytes > self.bucket_size:
                    if fragment is not None:
                        raise ValueError("Expert fragment exceeds the weight bucket; use a bucket of at least 4 MiB")
                    assert not self.use_shm, (
                        f"Weight {name}({weight.shape}, {weight.dtype}) is too large to fit in the bucket."
                        f"Please increase rollout.update_weights_bucket_megabytes({self.bucket_size_mb} MB)."
                    )
                    self._direct_send_large_weight(name, weight)
                    continue

                if fragment is not None and wire_key in bucket_meta:
                    raise ValueError(f"Duplicate weight bucket key: {wire_key}")
                bucket_meta[wire_key] = {
                    "name": name,
                    "shape": weight.shape,
                    "dtype": weight.dtype,
                    "offset": offset,
                    "handle": None,
                }
                if fragment is not None:
                    bucket_meta[wire_key]["expert_fragment"] = fragment.wire_metadata()
                self.buffer[offset : offset + weight.nbytes].view(dtype=weight.dtype).view(weight.shape).copy_(
                    weight, non_blocking=True
                )
                offset += weight.nbytes

            # send the last bucket
            name = weight = fragment = None
            get_torch_device().synchronize()
            self._request({"bucket_meta": bucket_meta, "is_last": True}, is_last=True)
        except BaseException:
            # A sender that fails or is cancelled, even before the buffer handshake, would leave the receiver
            # waiting forever. REQ alternates send and recv, so a reply still owed is taken first; POLLOUT
            # then waits for the receiver to connect unless is_last was already sent.
            if self.socket is not None:
                try:
                    if self._reply_pending and self.socket.poll(10_000):
                        self.socket.recv()
                        self._reply_pending = False
                    if not self._reply_pending and not self._sent_last and self.socket.poll(10_000, zmq.POLLOUT):
                        self.socket.send_pyobj({"abort": True}, flags=zmq.NOBLOCK)
                        if self.socket.poll(10_000):
                            self.socket.recv()
                except zmq.ZMQError:
                    pass
            raise
        finally:
            self._cleanup()

    def _init_socket(self):
        """Initialize ZMQ REQ socket and bind."""
        if self.zmq_handle.startswith("ipc://"):
            ipc_path = self.zmq_handle[len("ipc://") :]
            try:
                os.remove(ipc_path)
            except OSError:
                pass
        self.socket = self.zmq_context.socket(zmq.REQ)
        self.socket.bind(self.zmq_handle)

    def _init_buffer(self):
        """build communication buffer"""
        buffer, shm = None, None
        if not self.use_shm:
            buffer = torch.empty(self.bucket_size, dtype=torch.uint8, device=f"{get_device_name()}:{get_device_id()}")
            comm_metadata = reduce_tensor(buffer)
        else:
            import uuid

            # Create unique name for shared memory
            # Stay below macOS's 31-byte POSIX SHM name limit (including "/").
            shm_name = f"verl_{uuid.uuid4().hex[:24]}"
            shm = create_shared_memory(self.bucket_size, shm_name)
            buffer = torch.frombuffer(shm.buf, dtype=torch.uint8)

            comm_metadata = {"name": shm_name, "size": self.bucket_size}

        self.buffer = buffer
        self.shm = shm
        self._request(comm_metadata)

    def _request(self, message, *, is_last: bool = False):
        """Send one message and wait for its reply; ``_reply_pending`` tells the abort path a reply is owed."""
        self.socket.send_pyobj(message)
        self._reply_pending = True
        if is_last:
            self._sent_last = True
        response = self.socket.recv()
        self._reply_pending = False
        if response:
            # The receiver has already closed this round. Do not send it an abort.
            self._sent_last = True
        if self.expert_fragments and torch.distributed.is_initialized():
            # All ranks send the same stream. Agree on each ACK before any rank enters the next broadcast.
            failed = torch.tensor(int(bool(response)), dtype=torch.int32, device=get_device_name())
            torch.distributed.all_reduce(failed, op=torch.distributed.ReduceOp.MAX)
            if not response and failed.item():
                raise RuntimeError("Weight receiver rejected a bucket on another rank")
        if response:
            raise RuntimeError(f"Weight receiver rejected a bucket: {response.decode(errors='replace')}")

    def _cleanup(self):
        """clean up"""
        if self.socket is not None:
            self.socket.close()
            self.socket = None
        if self.zmq_handle.startswith("ipc://"):
            ipc_path = self.zmq_handle[len("ipc://") :]
            try:
                os.remove(ipc_path)
            except OSError:
                pass
        del self.buffer
        self.buffer = None
        if self.shm is not None:
            self.shm.close()
            self.shm.unlink()
            del self.shm
            self.shm = None
        if is_support_ipc():
            get_torch_device().ipc_collect()
        get_torch_device().empty_cache()

    def _direct_send_large_weight(self, name: str, weight: torch.Tensor):
        """Send a weight larger than the bucket size via cuda ipc or share memory."""
        logger.debug(f"Direct sending large weight {name}({weight.shape}, {weight.dtype})")
        # TODO: support fallback to shared memory
        if not self.use_shm and weight.device.type == "cpu":
            # Host-staged checkpoint engines (e.g. sharded_p2p with device='cpu') yield
            # multi-bucket reassembled weights on CPU; stage on the accelerator so
            # rebuild_ipc receives an accelerator IPC handle instead of a 5-tuple CPU handle.
            weight = weight.to(f"{get_device_name()}:{get_device_id()}")
        get_torch_device().synchronize()
        handle = reduce_tensor(weight)
        bucket_meta: dict[str, TensorMetadata] = {}
        bucket_meta[name] = {
            "name": name,
            "shape": weight.shape,
            "dtype": weight.dtype,
            "offset": 0,
            "handle": handle,
        }
        self._request({"bucket_meta": bucket_meta, "is_last": False})


class BucketedWeightReceiver:
    """
    Receive model weights via bucketed IPC transfer over ZMQ.

    Receives weight tensors from BucketedWeightSender and passes each
    bucket to a callback for processing (e.g., loading into the model).

    Args:
        zmq_handle: ZMQ IPC socket path (must match sender)
        device: Target device for received tensors
        use_shm: Use shared memory instead of CUDA IPC
    """

    def __init__(
        self,
        zmq_handle: str,
        device: torch.device,
        use_shm: bool = False,
    ):
        self.zmq_handle = zmq_handle
        self.device = device
        self.use_shm = use_shm

        self.zmq_context = zmq.Context.instance()
        self.socket = None
        self.buffer = None
        self.shm = None
        self._ack_pending = False
        self._ack_error = b""

    def receive_weights(self, on_bucket_received: callable):
        """
        Receive weights from sender and process each bucket via callback.

        Args:
            on_bucket_received: Callback function(weights: list[(name, tensor)],
            is_last: bool) called per bucket. ``is_last`` marks the final bucket
            of a weight-sync round so consumers that need the complete tensor set
            (e.g. vLLM ``add_lora``, which takes one adapter dict per call) can
            defer their finalization until the whole adapter has arrived.
        """
        try:
            self._init_socket()
            self._init_buffer()

            # receive bucket and update weights
            while True:
                metadata = self.socket.recv_pyobj()
                self._ack_pending = True
                self._raise_if_aborted(metadata)
                weights, tensor = [], None
                for name, meta in metadata["bucket_meta"].items():
                    shape, dtype, offset, handle = meta["shape"], meta["dtype"], meta["offset"], meta["handle"]
                    if handle is not None:
                        tensor = rebuild_ipc(handle, self.device.index)
                        weights.append((name, tensor))
                        continue
                    size = dtype.itemsize * shape.numel()
                    tensor = self.buffer[offset : offset + size].view(dtype=dtype).view(shape)
                    if self.use_shm:
                        # Own CPU payloads too: callback tracebacks must not
                        # retain exported SHM views while cleanup closes SHM.
                        tensor = tensor.to(self.device, copy=True)
                    if "expert_fragment" in meta:
                        fragment = fragment_from_wire(meta["expert_fragment"], tensor)
                        weights.append((fragment.name, fragment))
                        del fragment
                    else:
                        weights.append((name, tensor))
                is_last = metadata["is_last"]
                on_bucket_received(weights, is_last)
                get_torch_device().synchronize()
                del weights, tensor
                if not is_last:
                    self.socket.send(b"")
                    self._ack_pending = False
                else:
                    break
        except Exception as error:
            self._ack_error = str(error).encode() or b"Weight loading failed"
            raise
        finally:
            self._cleanup()

    def _raise_if_aborted(self, message):
        """Raise on the sender's abort marker; ``_cleanup`` acks it after releasing the buffer."""
        if isinstance(message, dict) and message.get("abort"):
            self._ack_pending = True
            raise RuntimeError("weight sender aborted the transfer")

    def _init_socket(self):
        """Initialize ZMQ REP socket and connect."""
        self.socket = self.zmq_context.socket(zmq.REP)
        self.socket.connect(self.zmq_handle)

    def _init_buffer(self):
        """Receive and rebuild communication buffer from sender."""
        comm_metadata = self.socket.recv_pyobj()
        self._ack_pending = True
        self._raise_if_aborted(comm_metadata)
        buffer, shm = None, None
        if not self.use_shm:
            handle = comm_metadata
            buffer = rebuild_ipc(handle, self.device.index)
            assert buffer.dtype == torch.uint8
        else:
            shm_name = comm_metadata["name"]
            shm_size = comm_metadata["size"]
            buffer, shm = rebuild_shared_memory(shm_name, shm_size, dtype=torch.uint8)
        self.socket.send(b"")
        self._ack_pending = False
        self.buffer = buffer
        self.shm = shm

    def _cleanup(self):
        """clean up"""
        # Synchronize before releasing the buffer to ensure all async ops
        # referencing it (e.g. clone, .to()) have completed.
        get_torch_device().synchronize()
        del self.buffer
        self.buffer = None
        if self.shm is not None:
            self.shm.close()
            del self.shm
            self.shm = None
        if is_support_ipc():
            get_torch_device().ipc_collect()
        get_torch_device().empty_cache()
        # Ack last, after the buffer is released: the sender reclaims its bucket
        # buffer the moment this ack returns, and CUDA IPC only frees the sender's
        # block once our ref counter reaches zero. Acking earlier strands it in
        # CudaIPCSentDataLimbo until some later round drains the limbo.
        # The guard keeps the REP socket's strict recv/send alternation valid.
        if self.socket is not None:
            if self._ack_pending:
                self.socket.send(self._ack_error)
            self.socket.close()
            self.socket = None
