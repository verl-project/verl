# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
"""``sharded_p2p``: ownership-aware trainer -> rollout weight sync over one-sided P2P WRITE.

Every trainer rank exports only the shards it holds (``engine.get_per_tensor_param_shard`` or,
for Megatron, ``get_per_tensor_param_hf_shard``) and WRITEs them into each generator's
registered bucket buffers through a pluggable L0 :class:`~verl.plugin.platform.p2p.P2PEngine`
transport (``nixl``, ``hixl``, or ``loopback``); there is no trainer-side all-gather. Each
generator reports its ``RolloutLayout`` and receives only the parameters it loads. The bucket
layout follows from the rank-identical export order, so it is built once and cached on the
generators by digest. The trainers cache each generator's ``RolloutLayout`` by digest: a
generator sends it until a sync succeeds, and again after a failed or missed sync.
Planning lives in ``sharded_p2p.layout``.

Per-sync protocol (S = sync id, NB staging buffers per worker)::

    generator g -> every trainer:   hello{S, rollout layout or its digest, cached layout/plan digests} (ZMQ)
    trainer 0   -> every generator: sync{S, layout digest, num_buckets [, full layout]}     (ZMQ)
    trainer r   -> generator g:     plan{S, plan key} if g lacks it (ZMQ)
    for bucket k:
        trainer r: wait ACK(S, k-NB) from every g; pack own slices into send_buf[k % NB];
                   P2P WRITE slices -> g.recv_buf[k % NB], then send_notif SNX{S,k,r} (ZMQ)
        generator: wait SNX from all trainers; yield tensors of bucket k;
                   send_notif ACK{S,k} to every trainer

When every generator advertises ``rank_local_named_tensors`` with slice tables of the same local
shapes, the sync uses a second layout built from those local (box) shapes and each generator
receives only its TP slice of each tensor.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import struct
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Callable, Optional
from unittest.mock import patch

import torch
import zmq
import zmq.asyncio

from verl.checkpoint_engine.base import CheckpointEngine, CheckpointEngineRegistry, TensorMeta, merge_weight_chunks
from verl.checkpoint_engine.sharded_p2p.layout import (
    DEFAULT_ALIGN,
    BoxWriteSlice,
    BucketLayout,
    LayoutBuilder,
    ParamEntry,
    WriteSlice,
    align_up,
    contribution_ranges,
    expand_fused_moe_entry,
    index_runs,
    local_entry,
    local_shapes_key,
    merge_box_plans,
    normalize_slices,
    owned_name_filter,
    plan_indexed_writes,
    plan_rank_local_indexed_writes,
    plan_rank_local_writes,
    plan_writes,
    slices_digest,
    split_indexed_runs_for_expanded,
)
from verl.plugin.platform import get_platform
from verl.plugin.platform.p2p import P2PEngine, RemoteRegion
from verl.utils.distributed.net_utils import get_free_port, is_valid_ipv6_address
from verl.workers.rollout.base import RolloutLayout

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_SNX_HDR = struct.Struct("<QII")  # sync, bucket, trainer rank
_ACK_HDR = struct.Struct("<QI")  # sync, bucket

NAMED = "named_tensors"
RANK_LOCAL = "rank_local_named_tensors"


def _resolve_zmq_bind_ip() -> str:
    env_ip = os.getenv("VERL_ZMQ_IP")
    if env_ip:
        return env_ip.strip("[]")
    try:
        import ray

        if ray.is_initialized():
            return ray.util.get_node_ip_address().strip("[]")
    except Exception:  # noqa: BLE001
        pass
    p2p_host = os.getenv("VERL_P2P_HOST")
    if p2p_host:
        return p2p_host.strip("[]")
    return "127.0.0.1"


def _format_zmq_tcp(ip: str, port: int) -> tuple[str, bool]:
    clean_ip = ip.strip("[]")
    if is_valid_ipv6_address(clean_ip):
        return f"tcp://[{clean_ip}]:{port}", True
    return f"tcp://{clean_ip}:{port}", False


class _ZmqSideChannel:
    """Transport-agnostic ZMQ control plane multiplexing structured messages and binary notifications."""

    def __init__(self, peer_id: str) -> None:
        self.peer_id = peer_id
        self.ip = _resolve_zmq_bind_ip()
        self.listen_port, _ = get_free_port(self.ip)

        async_ctx = zmq.asyncio.Context.instance()
        self.socket = async_ctx.socket(zmq.PULL)
        self.socket.setsockopt(zmq.RCVHWM, 0)
        self.socket.setsockopt(zmq.LINGER, 0)
        address, is_v6 = _format_zmq_tcp(self.ip, self.listen_port)
        if is_v6:
            self.socket.setsockopt(zmq.IPV6, 1)
        self.socket.bind(address)

        self.clients: dict[str, zmq.Socket] = {}
        self.client_addrs: dict[str, tuple[str, int]] = {}
        self.messages: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
        self.notifs: dict[str, deque[bytes]] = defaultdict(deque)
        self._recv_lock = asyncio.Lock()

    def connect_peer(self, peer_id: str, ip: str, port: int) -> None:
        if self.client_addrs.get(peer_id) == (ip, port) and peer_id in self.clients:
            return
        self.disconnect_peer(peer_id)
        sync_ctx = zmq.Context.instance()
        sock = sync_ctx.socket(zmq.PUSH)
        sock.setsockopt(zmq.SNDHWM, 0)
        sock.setsockopt(zmq.LINGER, 0)
        address, is_v6 = _format_zmq_tcp(ip, port)
        if is_v6:
            sock.setsockopt(zmq.IPV6, 1)
        sock.connect(address)
        self.clients[peer_id] = sock
        self.client_addrs[peer_id] = (ip, port)

    def disconnect_peer(self, peer_id: str) -> None:
        self.client_addrs.pop(peer_id, None)
        sock = self.clients.pop(peer_id, None)
        if sock is not None:
            sock.close(linger=0)

    def send_message(self, peer_id: str, message: dict[str, Any]) -> None:
        self.clients[peer_id].send_pyobj((self.peer_id, "msg", message), zmq.DONTWAIT)

    def send_notif(self, peer_id: str, payload: bytes) -> None:
        self.clients[peer_id].send_pyobj((self.peer_id, "notif", payload), zmq.DONTWAIT)

    def _route_packet(self, packet: Any) -> None:
        sender, kind, body = packet
        if kind == "msg":
            self.messages[sender].append(body)
        elif kind == "notif":
            self.notifs[sender].append(body)
        else:
            logger.warning("sharded_p2p: ignoring unknown ZMQ packet kind %r from %s", kind, sender)

    def _drain_nonblocking(self) -> None:
        shadow = zmq.Socket.shadow(self.socket.underlying)
        while True:
            try:
                packet = shadow.recv_pyobj(zmq.NOBLOCK)
            except zmq.Again:
                break
            self._route_packet(packet)

    async def read_message(self, peer_id: str) -> dict[str, Any]:
        self._drain_nonblocking()
        while not self.messages[peer_id]:
            async with self._recv_lock:
                self._drain_nonblocking()
                if self.messages[peer_id]:
                    break
                packet = await self.socket.recv_pyobj()
                self._route_packet(packet)
        return self.messages[peer_id].popleft()

    def get_new_notifs(self) -> dict[str, list[bytes]]:
        self._drain_nonblocking()
        out: dict[str, list[bytes]] = {}
        for sender, q in list(self.notifs.items()):
            if q:
                out[sender] = list(q)
                q.clear()
        return out

    async def wait_for_notif(self, timeout: float) -> dict[str, list[bytes]]:
        out = self.get_new_notifs()
        if out:
            return out
        async with self._recv_lock:
            out = self.get_new_notifs()
            if out:
                return out
            packet = await asyncio.wait_for(self.socket.recv_pyobj(), timeout=timeout)
            self._route_packet(packet)
        return self.get_new_notifs()

    def drop_all(self) -> None:
        self._drain_nonblocking()
        self.messages.clear()
        self.notifs.clear()

    def close(self) -> None:
        for peer_id in list(self.clients):
            self.disconnect_peer(peer_id)
        if self.socket is not None and not self.socket.closed:
            self.socket.close(linger=0)
        self.messages.clear()
        self.notifs.clear()


@dataclass
class ShardedP2PWorkerMeta:
    """What a worker advertises to its peers from ``prepare``."""

    peer_id: str
    p2p_info: bytes
    regions: list[RemoteRegion]
    zmq_ip: str
    zmq_port: int
    bucket_size: int
    num_buffers: int
    attempt: int = 0

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize to built-in primitives safe for msgpack / ZMQ / collective_rpc transport."""
        return {
            "peer_id": self.peer_id,
            "p2p_info": bytes(self.p2p_info),
            "regions": [
                {
                    "peer": str(r.peer),
                    "addr": int(r.addr),
                    "nbytes": int(r.nbytes),
                    "kind": str(r.kind),
                    "dev_id": int(r.dev_id),
                }
                for r in self.regions
            ],
            "zmq_ip": self.zmq_ip,
            "zmq_port": int(self.zmq_port),
            "bucket_size": int(self.bucket_size),
            "num_buffers": int(self.num_buffers),
            "attempt": int(self.attempt),
        }

    @classmethod
    def from_wire_dict(cls, data: dict[str, Any]) -> ShardedP2PWorkerMeta:
        """Reconstruct from :meth:`to_wire_dict`."""
        return cls(
            peer_id=str(data["peer_id"]),
            p2p_info=bytes(data["p2p_info"]),
            regions=[
                RemoteRegion(
                    peer=str(r["peer"]),
                    addr=int(r["addr"]),
                    nbytes=int(r["nbytes"]),
                    kind=str(r["kind"]),
                    dev_id=int(r.get("dev_id", 0)),
                )
                for r in data["regions"]
            ],
            zmq_ip=str(data["zmq_ip"]),
            zmq_port=int(data["zmq_port"]),
            bucket_size=int(data["bucket_size"]),
            num_buffers=int(data["num_buffers"]),
            attempt=int(data.get("attempt", 0)),
        )


@dataclass
class _Peer:
    """Per-peer state kept across syncs: a trainer's view of a generator, or a generator's view
    of a trainer."""

    meta: ShardedP2PWorkerMeta
    name: str
    rank: int
    layout: Optional[RolloutLayout] = None
    # digest of the generator's rollout layout the trainer holds: on a trainer, of the cached
    # ``layout``; on a generator, of its own layout once a sync confirmed it (None: unknown)
    layout_digest: Optional[str] = None
    # trainer side: local_shapes_key of the cached layout's slices if it advertises rank-local, else None
    shapes_key: Optional[str] = None
    owns: Any = None
    plan_key: str = ""
    # bucket -> [(dst, len)] (named_tensors) or [(dst, len, box_key)] (rank_local_named_tensors:
    # TP ranks share (dst, len) in the common rank-local layout but get different bytes)
    tables: dict[int, list[tuple]] = field(default_factory=dict)
    tables_key: str = ""
    known_digests: set = field(default_factory=set)
    known_plan_key: Optional[str] = None


@CheckpointEngineRegistry.register("sharded_p2p")
class ShardedP2PCheckpointEngine(CheckpointEngine):
    """Hardware-neutral ownership-aware sharded P2P WRITE checkpoint engine.

    Args:
        bucket_size: staging bucket size in bytes.
        is_master: rank 0 of the trainer group.
        device: ``"auto"`` (default accelerator device if available and supported by the P2P
            backend, otherwise ``"cpu"`` — e.g. on Host-RoCE-only Ascend 950 servers), ``"cuda"``,
            ``"npu"``, or ``"cpu"`` (pinned/registrable host staging).
        p2p_backend: L0 P2P backend name (``"auto"``, ``"nixl"``, ``"hixl"``, or ``"loopback"``).
        p2p_options: optional backend-specific kwargs forwarded to ``PlatformBase.new_p2p_engine``.
        rollout_dtype: wire dtype for floating point tensors.
        num_buffers: staging ring depth; must match on both sides.
        align: byte alignment of tensors inside a bucket.
        ownership: ``"adapter"`` (filter by the rollout worker's ``get_weight_ownership``) or
            ``"all"`` (send every parameter to every generator).
        ack_timeout_s / notif_timeout_s: fail instead of hanging.
        ephemeral_buffers: if ``True``, release registered staging buffers in :meth:`finalize` and
            re-allocate/re-register them in :meth:`prepare` on the next sync (useful in Colocate mode
            on CUDA/NIXL to avoid holding staging HBM during rollout/training; ignored on HIXL due to
            its register-before-connect requirement).
        engine_factory: optional zero-arg factory returning a :class:`P2PEngine` (for tests).
    """

    wire_format = "named_tensors"
    send_weights_takes_engine = True

    def __init__(
        self,
        bucket_size: int,
        is_master: bool = False,
        device: str = "auto",
        p2p_backend: str = "auto",
        p2p_options: Optional[dict[str, Any]] = None,
        rollout_dtype: torch.dtype = torch.bfloat16,
        num_buffers: int = 2,
        align: int = DEFAULT_ALIGN,
        ownership: str = "adapter",
        ack_timeout_s: float = 600.0,
        notif_timeout_s: float = 600.0,
        ephemeral_buffers: bool = False,
        engine_factory: Optional[Callable[[], P2PEngine]] = None,
        _debug_sync_offset: int = 0,
    ) -> None:
        assert num_buffers >= 2, "sharded_p2p needs at least 2 staging buffers"
        assert ownership in {"all", "adapter"}, ownership
        self.bucket_size = int(bucket_size)
        self.is_master = is_master
        platform = get_platform()
        self._auto_device = device == "auto"
        if self._auto_device:
            self.device = platform.device_name if platform.is_available() else "cpu"
        else:
            self.device = device
        self.p2p_backend = p2p_backend
        self.p2p_options = dict(p2p_options) if p2p_options is not None else None
        self._engine_factory = engine_factory
        # engine_kwargs from yaml carry dtypes as strings
        self.rollout_dtype = (
            getattr(torch, rollout_dtype.removeprefix("torch.")) if isinstance(rollout_dtype, str) else rollout_dtype
        )
        self.num_buffers = int(num_buffers)
        self.align = int(align)
        self.ownership = ownership
        self.ack_timeout_s = float(ack_timeout_s)
        self.notif_timeout_s = float(notif_timeout_s)
        self.ephemeral_buffers = bool(ephemeral_buffers)
        self._warned_ephemeral_unsupported = False
        self._debug_sync_offset = int(_debug_sync_offset)  # test hook: sync-id mismatch between peers
        self.needs_rollout_layout = ownership == "adapter"

        # kept across syncs
        self.p2p: Optional[P2PEngine] = None
        self.channel: Optional[_ZmqSideChannel] = None
        self.bufs: list[torch.Tensor] = []
        self._buf_keepalive: list[Any] = []  # cupy arrays behind self.bufs when allocated via cupy
        self._cupy_pool: Any = None  # private cupy MemoryPool so _free_buffers never touches global pool
        self._alloc_size: int = self.bucket_size  # remembers grown trainer capacity across ephemeral cycles
        self.reg_mems: list[Any] = []
        self.regions: list[RemoteRegion] = []
        self.peers: dict[str, _Peer] = {}
        self.peer_order: list[str] = []
        self.role: Optional[str] = None
        self.rank: Optional[int] = None
        self.world_size: Optional[int] = None
        self.num_trainers: Optional[int] = None
        self._layout: Optional[BucketLayout] = None
        # src -> (ranges, writes)
        self._plan_cache: dict[str, tuple[Optional[list[tuple[int, int, int]]], list[WriteSlice]]] = {}
        self._entries_by_src: dict[str, list[ParamEntry]] = {}
        self._hf_raw_keys: dict[str, list[tuple]] = {}
        self._uses_hf_shard_export = False
        self._hf_runs: dict[str, list[list[tuple[int, int, int]]]] = {}  # src_name -> index_runs per entry
        self._sync_counter = 0
        self._attempt = 0
        self._rollout_layout: Optional[RolloutLayout] = None
        self._rollout_layout_digest = ""
        # rank_local_named_tensors, trainer side: local-shapes key -> layout; plan_key -> this rank's
        # {src_name: [BoxWriteSlice]}; the deduped union for the current generator set
        self._rl_layouts: dict[str, BucketLayout] = {}
        self._rl_plans: dict[str, dict[str, list[BoxWriteSlice]]] = {}
        self._rl_merged: Optional[tuple[tuple, dict[str, list[BoxWriteSlice]], int]] = None
        self._named_need: Optional[int] = None
        self.active_wire_format = NAMED
        # per sync
        self._sync_task: Optional[asyncio.Task] = None  # the running send_weights / receive
        self._inflight: dict[int, list[asyncio.Task]] = {}  # bucket -> in-flight WRITE+SNX tasks
        self._notifs: dict[tuple, bytes] = {}  # (peer, kind, sync, bucket) -> parked notification

    # ------------------------------------------------------------------ lifecycle
    def prepare(self) -> ShardedP2PWorkerMeta:
        """Creates the P2P engine + ZMQ side channel and registers staging buffers on the first call."""
        platform = get_platform()
        if self.p2p is None:
            if self.device != "cpu" and platform.is_available():
                torch.zeros(1, device=f"{self.device}:{platform.current_device()}")
            if self._engine_factory is not None:
                self.p2p = self._engine_factory()
            else:
                self.p2p = platform.new_p2p_engine(
                    role="target",
                    backend=self.p2p_backend,
                    **(self.p2p_options or {}),
                )
            if self.p2p is None:
                raise RuntimeError(
                    f"sharded_p2p: no P2P backend available for p2p_backend={self.p2p_backend!r} "
                    f"on platform {platform.vendor_name!r}"
                )
            if self._auto_device and self.device != "cpu" and self._is_host_only_p2p():
                logger.info(
                    "sharded_p2p: P2P backend is Host-RoCE-only; switching device='auto' from %r to 'cpu' host staging",
                    self.device,
                )
                self.device = "cpu"
        else:
            self._drop_stale_traffic()
        if not self.bufs:
            self._alloc_buffers(self._alloc_size)
        peer_id = self.regions[0].peer
        if self.channel is None:
            self.channel = _ZmqSideChannel(peer_id)
        self._attempt += 1
        return ShardedP2PWorkerMeta(
            peer_id=peer_id,
            p2p_info=self.p2p.connect_info(),
            regions=list(self.regions),
            zmq_ip=self.channel.ip,
            zmq_port=self.channel.listen_port,
            bucket_size=self.bucket_size,
            num_buffers=self.num_buffers,
            attempt=self._attempt,
        )

    def _drop_stale_traffic(self) -> None:
        """Quiesce local transfers and drop stale messages/notifications from a failed sync.

        Unlike :meth:`finalize`, this intentionally keeps existing staging buffers registered so a
        concurrent retry ``prepare()`` on a receiver cannot unregister memory targeted by a remote
        trainer's still-draining one-sided WRITE. Each retry advances ``_attempt`` so delayed
        notifications or ZMQ messages cannot match the new sync.
        """
        # prepare runs on the actor's event loop, so the old task cannot poll again before it unwinds
        self._quiesce_sync()
        if self.channel is not None:
            self.channel.drop_all()

    def _is_host_only_p2p(self) -> bool:
        """True when the active P2P engine only supports host memory (e.g. Ascend 950 Host RoCE)."""
        if getattr(self.p2p, "_host_roce_only", False):
            return True
        return self.device == "npu" and os.getenv("VERL_P2P_HIXL_HOST_ONLY") == "1"

    def _alloc_one_buffer(self, nbytes: int, platform: Any, is_loopback: bool) -> torch.Tensor:
        if self.device == "cpu":
            if not is_loopback:
                buf = platform.alloc_pinned_host(nbytes)
                buf.zero_()
                return buf
            return torch.zeros(nbytes, dtype=torch.uint8, device="cpu")
        if self.device == "cuda":
            try:
                with patch("importlib.metadata.distributions", return_value=[]):
                    import cupy as cp

                # Allocate from a private cupy MemoryPool so NIXL/UCX registration avoids torch's
                # expandable_segments allocator and _free_buffers only releases this engine's blocks.
                if self._cupy_pool is None:
                    self._cupy_pool = cp.cuda.MemoryPool()
                with cp.cuda.using_allocator(self._cupy_pool.malloc):
                    cp_buf = cp.zeros(nbytes, dtype=cp.uint8)
                buf = torch.as_tensor(cp_buf, dtype=torch.uint8)
                self._buf_keepalive.append(cp_buf)
                return buf
            except ImportError:
                buf = platform.alloc_p2p_device(nbytes)
                buf.zero_()
                return buf
        if self.device == platform.device_name:
            buf = platform.alloc_p2p_device(nbytes)
            buf.zero_()
            return buf
        return torch.zeros(
            nbytes,
            dtype=torch.uint8,
            device=f"{self.device}:{platform.current_device()}",
        )

    def _alloc_buffers(self, nbytes: int) -> None:
        assert self.p2p is not None
        platform = get_platform()
        is_loopback = self.p2p_backend == "loopback" or type(self.p2p).__name__ == "LoopbackEngine"
        for _ in range(self.num_buffers):
            buf = self._alloc_one_buffer(nbytes, platform, is_loopback)
            try:
                mem = self.p2p.register(buf)
            except RuntimeError as exc:
                if self._auto_device and self.device == "npu" and not self.bufs:
                    from verl.utils.distributed.device import AscendHardwareVersion, get_npu_hardware_version

                    if get_npu_hardware_version() == AscendHardwareVersion.A5:
                        logger.warning(
                            "sharded_p2p: device HBM registration failed on Ascend 950 (%s); "
                            "falling back to 'cpu' host staging for device='auto'",
                            exc,
                        )
                        del buf
                        self.device = "cpu"
                        buf = self._alloc_one_buffer(nbytes, platform, is_loopback)
                        mem = self.p2p.register(buf)
                    else:
                        raise
                else:
                    raise
            self.bufs.append(buf)
            self.reg_mems.append(mem)
            self.regions.append(mem.remote_region)
        if self.device != "cpu" and platform.is_available():
            platform.synchronize()

    def _free_buffers(self) -> None:
        if self.p2p is not None:
            while self.reg_mems:
                mem = self.reg_mems.pop()
                try:
                    self.p2p.unregister(mem)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("sharded_p2p: unregister staging buffer failed: %s", exc)
                del mem
        self.reg_mems, self.bufs, self.regions, self._buf_keepalive = [], [], [], []
        if self._cupy_pool is not None:
            try:
                self._cupy_pool.free_all_blocks()
            except Exception as exc:  # noqa: BLE001
                logger.warning("sharded_p2p: private cupy pool cleanup failed: %s", exc)

    def _ensure_send_capacity(self, nbytes: int) -> None:
        """Trainer only: grow the staging buffers to ``nbytes``.

        In rank-local mode a trainer packs one copy per distinct box, so with T trainers and a
        TP=t replica a bucket needs up to ~ceil(t / T) x bucket_size of staging. In named mode,
        multi-run shards with small non-8-byte-aligned runs can also exceed ``bucket_size`` once
        each slice is 8-byte aligned in the staging buffer. Generators never address trainer
        buffers, so the advertised ``bucket_size`` is unchanged.
        """
        if self.bufs and self.bufs[0].numel() >= nbytes:
            return
        assert not self._inflight, "sharded_p2p: cannot resize staging buffers with transfers in flight"
        new = align_up(nbytes, 1 << 20)
        old = self.bufs[0].numel() if self.bufs else 0
        logger.warning(f"sharded_p2p: growing trainer staging buffers {old} -> {new} bytes ({self.active_wire_format})")
        self._alloc_size = max(self._alloc_size, new)
        self._free_buffers()
        self._alloc_buffers(new)

    @classmethod
    def build_topology(cls, actor_wg_world_size: int, rollout_world_size: int, metadata: list[ShardedP2PWorkerMeta]):
        """Full bipartite topology: every trainer gets every generator's metadata and vice versa."""
        T, G = actor_wg_world_size, rollout_world_size
        trainer_meta, rollout_meta = list(metadata[:T]), list(metadata[T : T + G])
        attempt = max((m.attempt for m in metadata), default=1)
        actor_wg_kwargs = {
            "role": ["trainer"] * T,
            "rank": list(range(T)),
            "world_size": [T] * T,
            "peers": [rollout_meta] * T,
            "num_trainers": [T] * T,
            "attempt": [attempt] * T,
        }
        rollout_kwargs = {
            "role": ["rollout"] * G,
            "rank": list(range(G)),
            "world_size": [G] * G,
            "peers": [trainer_meta] * G,
            "num_trainers": [T] * G,
            "attempt": [attempt] * G,
        }
        return actor_wg_kwargs, rollout_kwargs

    def init_process_group(
        self,
        role: str,
        rank: int,
        world_size: int,
        peers: list[ShardedP2PWorkerMeta],
        num_trainers: int,
        attempt: int = 0,
    ) -> None:
        """Adds new peers and drops vanished ones; existing connections are kept."""
        assert self.p2p is not None and self.channel is not None
        self.role, self.rank, self.world_size, self.num_trainers = role, rank, world_size, num_trainers
        if attempt:
            if role == "rollout" and int(attempt) > self._attempt:
                # this generator missed a sync, in which the trainers dropped its cached rollout layout
                for p in self.peers.values():
                    p.layout_digest = None
            self._attempt = max(self._attempt, int(attempt))
        new_order = []
        seen = set()
        for i, meta in enumerate(peers):
            name = meta.peer_id
            seen.add(name)
            new_order.append(name)
            prev = self.peers.get(name)
            if prev is not None and prev.meta.p2p_info != meta.p2p_info:
                self.p2p.invalidate_peer(name)
            # Always ensure transport registration exists (idempotent when already registered,
            # and repairs peers invalidated internally by a prior transport error).
            added = self.p2p.add_peer(meta.p2p_info)
            assert added == name, f"sharded_p2p: peer id mismatch {added!r} != {name!r}"
            self.channel.connect_peer(name, meta.zmq_ip, meta.zmq_port)
            if prev is not None:
                prev.meta = meta
                prev.rank = i
            else:
                self.peers[name] = _Peer(meta=meta, name=name, rank=i)
            if meta.num_buffers != self.num_buffers or meta.bucket_size != self.bucket_size:
                raise ValueError(
                    f"sharded_p2p: peer {name} has num_buffers={meta.num_buffers}, bucket_size={meta.bucket_size}; "
                    f"expected {self.num_buffers}/{self.bucket_size} (engine_kwargs must match on both sides)"
                )
        for name in list(self.peers):
            if name not in seen:
                self.p2p.invalidate_peer(name)
                self.channel.disconnect_peer(name)
                del self.peers[name]
        self.peer_order = new_order
        logger.info(
            f"sharded_p2p init_process_group role={role} rank={rank}/{world_size} peers={len(self.peers)}, "
            f"num_trainers={num_trainers}, attempt={self._attempt}, new_order={new_order}"
        )

    def _quiesce_sync(self) -> None:
        """Cancel any active sync task, quiesce local in-flight P2P WRITEs, and clear parked notifications."""
        current = None
        try:
            current = asyncio.current_task()
        except RuntimeError:
            pass
        if self._sync_task is not None and not self._sync_task.done() and self._sync_task is not current:
            self._sync_task.cancel()
        if self._sync_task is not current:
            self._sync_task = None
        self._quiesce_inflight()
        self._notifs = {}

    def finalize(self) -> None:
        """Quiesce local transfers and release ephemeral staging buffers when supported by the transport."""
        self._quiesce_sync()
        if self.ephemeral_buffers and self.bufs:
            if self.p2p is not None and not self.p2p.supports_reregister:
                if not self._warned_ephemeral_unsupported:
                    self._warned_ephemeral_unsupported = True
                    logger.warning(
                        "sharded_p2p: ephemeral_buffers=True is ignored because transport %s does not support "
                        "buffer re-registration across persistent connections; keeping staging buffers allocated.",
                        type(self.p2p).__name__,
                    )
            else:
                self._free_buffers()
                platform = get_platform()
                if self.device != "cpu" and platform.is_available():
                    platform.empty_cache()

    def _quiesce_inflight(self) -> None:
        """Cancel unfinished WRITE tasks and wait for transport-level DMA to stop before reusing buffers."""
        for tasks in self._inflight.values():
            for t in tasks:
                if hasattr(t, "done") and not t.done():
                    t.cancel()
        if self.p2p is not None:
            self.p2p.quiesce(self.notif_timeout_s)
        self._inflight = {}

    def close(self) -> None:
        """Release registered memory, P2P transport, and ZMQ sockets."""
        if self.p2p is not None or self.channel is not None:
            self._drop_stale_traffic()
        self._free_buffers()
        if self.p2p is not None:
            self.p2p.close()
            self.p2p = None
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        self.peers.clear()
        self.peer_order.clear()

    def _next_sync_id(self, global_steps: int | None) -> int:
        """64-bit sync ID ``(attempt << 32) | step`` so retries of ``global_steps`` get a fresh ID."""
        step = (global_steps if global_steps is not None else self._sync_counter) + self._debug_sync_offset
        self._sync_counter += 1
        return ((self._attempt & 0xFFFFFFFF) << 32) | (step & 0xFFFFFFFF)

    # ------------------------------------------------------------------ ownership
    def set_rollout_layout(self, layout) -> None:
        if isinstance(layout, dict):
            layout = RolloutLayout.from_dict(layout)
        self._rollout_layout = layout
        self._rollout_layout_digest = ""
        if layout is not None:
            d = layout.to_dict()
            slices = d.pop("slices", None)
            d["slice_digest"] = layout.slice_digest or slices_digest(slices)
            blob = json.dumps(d, sort_keys=True, default=list).encode()
            self._rollout_layout_digest = hashlib.sha256(blob).hexdigest()

    @staticmethod
    def _plan_key(layout_digest: str, rollout_layout_digest: str, wire_format: str = NAMED) -> str:
        """Cache key of one generator's write plan: the layout plus that generator's ownership."""
        return hashlib.sha256(f"{layout_digest}:{wire_format}:{rollout_layout_digest}".encode()).hexdigest()

    def _choose_wire_format(self, gens: list[_Peer]) -> tuple[str, Optional[str]]:
        """``(RANK_LOCAL, local-shapes key)`` iff every generator advertises it with the same local
        shapes, else ``(NAMED, None)``. Deterministic in the hellos, so all trainers agree."""
        if not gens:
            return NAMED, None
        keys = set()
        for g in gens:
            if g.shapes_key is None:
                return NAMED, None
            keys.add(g.shapes_key)
        if len(keys) != 1:
            logger.warning("sharded_p2p: generators disagree on rank-local shapes; falling back to named_tensors")
            return NAMED, None
        return RANK_LOCAL, keys.pop()

    def _rank_local_layout(self, key: str, rl: RolloutLayout) -> BucketLayout:
        """The layout of local (box) shapes, in export order; shared by generators with ``key``."""
        lay = self._rl_layouts.get(key)
        if lay is None:
            boxes = normalize_slices(rl.slices)
            builder = LayoutBuilder(self.bucket_size, self.align)
            for entries in self._entries_by_src.values():  # insertion order == export order
                for e in entries:
                    spec = boxes.get(e.name)
                    if spec is not None and tuple(spec[0]) != tuple(e.shape):
                        raise ValueError(
                            f"sharded_p2p: slice {e.name!r} full_shape {spec[0]} != trainer shape {e.shape}"
                        )
                    builder.add(local_entry(e, spec[1] if spec is not None else None))
            lay = self._rl_layouts[key] = builder.build()
        return lay

    def _rank_local_plan(self, layout: BucketLayout, g: _Peer) -> dict[str, list[BoxWriteSlice]]:
        plan = self._rl_plans.get(g.plan_key)
        if plan is None:
            boxes = normalize_slices(g.layout.slices)
            if self._uses_hf_shard_export:
                plan = plan_rank_local_indexed_writes(self._entries_by_src, self._hf_runs, layout, boxes, g.owns)
            else:
                ranges = {src: rng for src, (rng, _w) in self._plan_cache.items()}
                plan = plan_rank_local_writes(self._entries_by_src, ranges, layout, boxes, g.owns)
            self._rl_plans[g.plan_key] = plan
        return plan

    @staticmethod
    def _box_tables(layout: BucketLayout, plan: dict[str, list[BoxWriteSlice]]) -> dict[int, list[tuple]]:
        tables: dict[int, list[tuple]] = {k: [] for k in range(layout.num_buckets)}
        for ws in plan.values():
            for w in ws:
                tables[w.bucket_id].append((w.dst_offset, w.length, w.box_key))
        for k in tables:
            tables[k].sort(key=lambda t: (t[0], t[1]))
        return tables

    # ------------------------------------------------------------------ side channel helpers
    async def _read(self, peer: str, typ: str, timeout: float) -> dict:
        """The next ZMQ message from ``peer`` for the current attempt, which must be of type ``typ``."""
        assert self.channel is not None
        deadline = time.monotonic() + timeout
        while True:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                msg = await asyncio.wait_for(self.channel.read_message(peer), timeout=remaining)
            except asyncio.TimeoutError as e:
                raise TimeoutError(f"sharded_p2p: timed out waiting for {typ!r} from {peer}") from e
            if "sync" in msg and (int(msg["sync"]) >> 32) < self._attempt:
                continue
            if msg.get("type") != typ:
                raise RuntimeError(f"sharded_p2p: expected {typ!r} from {peer}, got {msg.get('type')!r}")
            return msg

    async def _wait_notif(self, peer: str, kind: bytes, sync: int, k: int, timeout: float) -> bytes:
        """Wait for side-channel notification ``(peer, kind, sync, k)``, parking others."""
        assert self.channel is not None
        key = (peer, kind, sync, k)
        attempt = sync >> 32
        t0 = time.monotonic()
        has_async_wait = hasattr(self.channel, "wait_for_notif")
        while key not in self._notifs:
            if has_async_wait:
                remaining = max(0.0, timeout - (time.monotonic() - t0))
                try:
                    batch = await self.channel.wait_for_notif(remaining)
                except asyncio.TimeoutError as e:
                    raise TimeoutError(
                        f"sharded_p2p: timed out waiting for {kind!r} sync={sync} bucket={k} from {peer}"
                    ) from e
            else:
                batch = self.channel.get_new_notifs()
            for remote, msgs in batch.items():
                for m in msgs:
                    if m[:3] == b"SNX":
                        sync_k = _SNX_HDR.unpack_from(m, 3)[:2]
                    elif m[:3] == b"ACK":
                        sync_k = _ACK_HDR.unpack_from(m, 3)
                    else:
                        logger.warning(f"sharded_p2p: ignoring unknown notification {m[:16]!r} from {remote}")
                        continue
                    if (sync_k[0] >> 32) < attempt:
                        continue
                    self._notifs[(remote, m[:3], *sync_k)] = m
            if key in self._notifs:
                break
            if time.monotonic() - t0 > timeout:
                raise TimeoutError(f"sharded_p2p: timed out waiting for {kind!r} sync={sync} bucket={k} from {peer}")
            if not has_async_wait:
                await asyncio.sleep(0)
        return self._notifs.pop(key)

    async def _wait_xfers_done(self, k: int, timeout: float) -> None:
        """Wait for bucket ``k``'s WRITE + SNX tasks to complete.

        Keep task references tracked in ``_inflight`` until all tasks settle, and cancel/drain
        remaining sibling tasks on timeout, transport error, or caller cancellation so no
        orphaned DMA task outlives the wait.
        """
        tasks = self._inflight.get(k)
        if not tasks:
            self._inflight.pop(k, None)
            return
        try:
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=timeout)
        except BaseException as e:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if isinstance(e, asyncio.TimeoutError):
                raise TimeoutError("sharded_p2p: timed out waiting for P2P WRITE completion") from e
            raise
        finally:
            if self._inflight.get(k) is tasks:
                self._inflight.pop(k, None)

    # ------------------------------------------------------------------ trainer side
    def _iter_export(self, engine):
        gen, _ = engine.get_per_tensor_param_shard()
        return gen

    def _iter_hf_export(self, engine, with_indices: bool = True):
        gen, _ = engine.get_per_tensor_param_hf_shard(with_indices=with_indices)
        return gen

    def _model_type(self, engine) -> Optional[str]:
        try:
            return engine.model_config.hf_config.model_type
        except AttributeError:
            return None

    def _wire_dtype(self, t: torch.Tensor) -> torch.dtype:
        return self.rollout_dtype if t.is_floating_point() else t.dtype

    def _hf_entries(self, src_name: str, slots, dtype_name: str) -> list[ParamEntry]:
        """The entries of one HF-coordinate shard, in the wire dtype (the send loop casts to it)."""
        dtype = getattr(torch, dtype_name.replace("torch.", ""))
        dtype = self.rollout_dtype if dtype.is_floating_point else dtype
        return [ParamEntry(name, tuple(shape), dtype, src_name) for name, shape in slots]

    def _build_layout(self, engine) -> BucketLayout:
        """First sync: one pass over the export builds the layout and this rank's write plan."""
        if hasattr(engine, "get_per_tensor_param_hf_shard"):
            return self._build_hf_layout(engine)

        model_type = self._model_type(engine)
        builder = LayoutBuilder(self.bucket_size, self.align)
        entries_by_src: dict[str, list[ParamEntry]] = {}
        plan: dict[str, tuple[Optional[list[tuple[int, int, int]]], list[WriteSlice]]] = {}
        slots_by_name: dict[str, list] = {}
        for src_name, local, spec in self._iter_export(engine):
            entries = expand_fused_moe_entry(src_name, tuple(spec.full_shape), self._wire_dtype(local), model_type)
            entries_by_src[src_name] = entries
            for e in entries:
                slots_by_name[e.name] = builder.add(e)
            rngs = contribution_ranges(spec, local.numel(), entries[0].itemsize)
            plan[src_name] = (rngs, plan_writes(slots_by_name, entries, rngs) if rngs else [])
            del local
        layout = builder.build()
        self._entries_by_src = entries_by_src
        self._plan_cache = plan
        self._named_need = None
        return layout

    def _build_hf_layout(self, engine) -> BucketLayout:
        """Build the layout from backend-converted HF-coordinate shards.

        Handles both standard 2-D per-expert HF exports (e.g. Qwen3-MoE) and
        Megatron-Bridge ``is_grouped_export=True`` 3-D fused-MoE exports
        (e.g. Qwen3.5-MoE, Qwen3-VL-MoE), where multiple per-expert rows share
        one stacked 3-D HF slot name (``*.mlp.experts.gate_up_proj`` /
        ``down_proj``). Any 3-D fused-MoE slot is expanded via
        :func:`expand_fused_moe_entry` into per-expert 2-D entries so
        ``LayoutBuilder`` sees unique names, ``owned_name_filter`` preserves
        vLLM EP filtering, and bucket order stays monotonic across rows.
        """
        model_type = self._model_type(engine)
        raw_keys: dict[str, list[tuple]] = {}
        rows: list[tuple[str, list[ParamEntry], dict[str, list[tuple[int, int, int]]]]] = []
        local_expanded_per_row: list[list[tuple[str, tuple[int, ...], str]]] = []
        has_expanded = False

        for src_name, slots, dtype_name, counts, indices, values, _group in self._iter_hf_export(engine):
            raw_entries = self._hf_entries(src_name, slots, dtype_name)
            raw_keys[src_name] = [e.key() for e in raw_entries]
            raw_runs = index_runs(counts, indices)
            static_entries: list[ParamEntry] = []
            local_runs_by_name: dict[str, list[tuple[int, int, int]]] = {}
            row_exp_meta: list[tuple[str, tuple[int, ...], str]] = []
            for entry, slot_runs in zip(raw_entries, raw_runs, strict=True):
                expanded = expand_fused_moe_entry(entry.name, entry.shape, entry.dtype, model_type)
                if len(expanded) == 1:
                    static_entries.append(entry)
                    local_runs_by_name[entry.name] = slot_runs
                else:
                    has_expanded = True
                    for sub, sub_runs in split_indexed_runs_for_expanded(expanded, slot_runs):
                        local_runs_by_name[sub.name] = sub_runs
                        row_exp_meta.append((sub.name, sub.shape, str(sub.dtype).removeprefix("torch.")))
            rows.append((src_name, static_entries, local_runs_by_name))
            local_expanded_per_row.append(row_exp_meta)
            del counts, indices, values

        # When any 3-D grouped-export MoE slots were expanded, gather the per-row active
        # sub-entries across all trainer ranks once so every rank builds the exact same
        # global BucketLayout in deterministic row-then-rank order.
        if has_expanded:
            if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
                gathered_expanded: list[list[list[tuple[str, tuple[int, ...], str]]]] = [
                    None  # type: ignore[list-item]
                ] * torch.distributed.get_world_size()
                torch.distributed.all_gather_object(gathered_expanded, local_expanded_per_row)
            else:
                gathered_expanded = [local_expanded_per_row]
        else:
            gathered_expanded = []

        builder = LayoutBuilder(self.bucket_size, self.align)
        entries_by_src: dict[str, list[ParamEntry]] = {}
        hf_runs: dict[str, list[list[tuple[int, int, int]]]] = {}
        seen_expanded: set[str] = set()

        for row_idx, (src_name, static_entries, local_runs_by_name) in enumerate(rows):
            row_entries = list(static_entries)
            if has_expanded:
                for rank_rows in gathered_expanded:
                    for sub_name, sub_shape, sub_dt_str in rank_rows[row_idx]:
                        if sub_name in seen_expanded:
                            continue
                        seen_expanded.add(sub_name)
                        sub_dtype = getattr(torch, sub_dt_str)
                        row_entries.append(ParamEntry(sub_name, tuple(sub_shape), sub_dtype, src_name, 0))
            entries_by_src[src_name] = row_entries
            hf_runs[src_name] = [local_runs_by_name.get(e.name, []) for e in row_entries]
            for entry in row_entries:
                builder.add(entry)

        layout = builder.build()
        self._entries_by_src = entries_by_src
        self._hf_raw_keys = raw_keys
        self._hf_runs = hf_runs
        self._plan_cache = {
            src_name: (None, plan_indexed_writes(layout, row_entries, hf_runs[src_name]))
            for src_name, row_entries in entries_by_src.items()
        }
        self._uses_hf_shard_export = True
        self._named_need = None
        return layout

    def _named_staging_bytes(self) -> int:
        """Peak trainer staging bytes needed in ``named_tensors`` mode, including 8-byte per-slice padding."""
        per_bucket: dict[int, int] = {}
        for _rng, slices in self._plan_cache.values():
            for s in slices:
                per_bucket[s.bucket_id] = align_up(per_bucket.get(s.bucket_id, 0), 8) + s.length
        return max(per_bucket.values(), default=0)

    def _tables_for(self, layout: BucketLayout, owns) -> dict[int, list[tuple[int, int]]]:
        """Per-bucket sorted ``(dst, len)`` of this rank's writes to a generator with ``owns``."""
        tables: dict[int, list[tuple[int, int]]] = {k: [] for k in range(layout.num_buckets)}
        for _src, (_rng, slices) in self._plan_cache.items():
            for s in slices:
                if owns(s.name):
                    tables[s.bucket_id].append((s.dst_offset, s.length))
        for k in tables:
            tables[k].sort()
        return tables

    @torch.no_grad()
    async def send_weights(self, engine, global_steps: int | None = None) -> dict[str, float] | None:
        """Send this rank's shards; metrics are returned on rank 0 only."""
        assert self.role == "trainer", f"send_weights called on role={self.role}"
        assert self.p2p is not None and self.channel is not None
        self._sync_task = asyncio.current_task()
        try:
            return await self._send_weights_impl(engine, global_steps)
        finally:
            if self._sync_task is asyncio.current_task():
                self._sync_task = None

    async def _send_weights_impl(self, engine, global_steps: int | None = None) -> dict[str, float] | None:
        assert self.p2p is not None and self.channel is not None
        t_start = time.time()
        S = self._next_sync_id(global_steps)
        gens = [self.peers[n] for n in self.peer_order]
        nb = self.num_buffers

        # 0. hellos: ownership + caches of every generator
        hello_bytes = 0
        for g in gens:
            msg = await self._read(g.name, "hello", self.notif_timeout_s)
            if msg["sync"] != S:
                raise RuntimeError(f"sharded_p2p: generator {g.name} is at sync {msg['sync']}, trainer at {S}")
            if "layout" in msg:
                g.layout = rl = RolloutLayout.from_dict(msg["layout"])
                g.owns = owned_name_filter(rl)
                g.layout_digest = msg["layout_digest"]
                g.shapes_key = (
                    local_shapes_key(rl.slices) if rl is not None and RANK_LOCAL in (rl.wire_formats or []) else None
                )
            elif g.layout_digest != msg["layout_digest"]:
                raise RuntimeError(
                    f"sharded_p2p: generator {g.name} assumed a cached rollout layout this trainer does not have"
                )
            g.known_digests = set(msg.get("known_digests", []))
            g.known_plan_key = msg.get("known_plan_key")
            hello_bytes += len(json.dumps(msg, default=str))

        # 1. layout: built on the first sync, then validated against the export below
        first_sync = self._layout is None
        if first_sync:
            self._layout = self._build_layout(engine)
        full_layout = layout = self._layout
        wire_format, rl_key = self._choose_wire_format(gens)
        if self.is_master and wire_format != self.active_wire_format:
            logger.info(f"sharded_p2p: wire format {self.active_wire_format} -> {wire_format}")
        self.active_wire_format = wire_format
        if wire_format == RANK_LOCAL:
            layout = self._rank_local_layout(rl_key, gens[0].layout)

        # 2. Sync header (rank 0) and plan key. Only trainers need the per-slice write tables.
        meta_bytes = 0
        for g in gens:
            g.plan_key = self._plan_key(layout.digest, g.layout_digest, wire_format)
            if self.rank == 0:
                msg = {
                    "type": "sync",
                    "sync": S,
                    "digest": layout.digest,
                    "num_buckets": layout.num_buckets,
                    "num_trainers": self.num_trainers,
                    "wire_format": wire_format,
                }
                if layout.digest not in g.known_digests:
                    msg["layout"] = layout.to_wire()
                self.channel.send_message(g.name, msg)
                meta_bytes += _approx_size(msg)
            if g.known_plan_key != g.plan_key:
                msg = {"type": "plan", "sync": S, "plan_key": g.plan_key}
                self.channel.send_message(g.name, msg)
                meta_bytes += _approx_size(msg)

        # 3. export pass: pack and WRITE bucket by bucket. Export order == layout order on every
        #    rank, so a bucket can be flushed as soon as a slice of a later bucket shows up.
        payload_bytes = 0
        pending: list[tuple[WriteSlice | BoxWriteSlice, torch.Tensor]] = []
        for g in gens:
            if g.tables_key != g.plan_key:
                if wire_format == RANK_LOCAL:
                    g.tables = self._box_tables(layout, self._rank_local_plan(layout, g))
                else:
                    g.tables = self._tables_for(layout, g.owns)
                g.tables_key = g.plan_key
        box_plan: dict[str, list[BoxWriteSlice]] = {}
        if wire_format == RANK_LOCAL:
            # One packed copy per distinct (bucket, dst, len, box): DP replicas and replicated k/v
            # heads share pieces. Size the staging buffers for the fullest bucket.
            mkey = tuple(g.plan_key for g in gens)
            if self._rl_merged is None or self._rl_merged[0] != mkey:
                box_plan = merge_box_plans(self._rank_local_plan(layout, g) for g in gens)
                per_bucket: dict[int, int] = {}
                for ws in box_plan.values():
                    for w in ws:
                        # + the worst-case 8-byte padding: _flush packs in export order, not this one
                        per_bucket[w.bucket_id] = per_bucket.get(w.bucket_id, 0) + w.length + 7
                self._rl_merged = (mkey, box_plan, max(per_bucket.values(), default=0))
            _mk, box_plan, need = self._rl_merged
            self._ensure_send_capacity(need)
        else:
            if self._named_need is None:
                self._named_need = self._named_staging_bytes()
            self._ensure_send_capacity(self._named_need)

        attempt = self._attempt

        async def _write_and_notify(
            g_peer: _Peer,
            local_mem: Any,
            remote_region: RemoteRegion,
            ranges: list[tuple[int, int, int]],
            snx: bytes,
        ) -> None:
            assert self.p2p is not None
            await self.p2p.write_ranges(local_mem, remote_region, ranges)
            if self._attempt == attempt and self.channel is not None:
                self.channel.send_notif(g_peer.name, snx)

        async def _flush(k: int, items: list[tuple[WriteSlice | BoxWriteSlice, torch.Tensor]]):
            """Pack this rank's part of bucket ``k`` and WRITE it to every generator."""
            nonlocal payload_bytes
            assert self.channel is not None
            slot = k % nb
            if k >= nb:
                # the slot's previous bucket must be written and ACKed by every generator
                await self._wait_xfers_done(k - nb, self.notif_timeout_s)
                for g in gens:
                    await self._wait_notif(g.name, b"ACK", S, k - nb, self.ack_timeout_s)
            send_buf = self.bufs[slot]
            off = 0
            packed: dict[
                tuple, int
            ] = {}  # (dst, len) [named] or (dst, len, box_key) [rank-local] -> offset in send_buf
            for s_, u8 in items:
                if isinstance(s_, BoxWriteSlice):
                    key = (s_.dst_offset, s_.length, s_.box_key)
                    if key in packed:
                        continue
                    off = (off + 7) // 8 * 8
                    assert off + s_.length <= send_buf.numel(), (
                        "sharded_p2p: packed contributions exceed the staging buffer"
                    )
                    pos = off
                    for seg in s_.segments:
                        dst = send_buf[pos : pos + seg.nbytes]
                        if seg.nrows == 1:
                            dst.copy_(u8[seg.src_offset : seg.src_offset + seg.row_bytes], non_blocking=True)
                        else:
                            src = u8[seg.src_offset : seg.src_offset + (seg.nrows - 1) * seg.stride + seg.row_bytes]
                            src = src.as_strided((seg.nrows, seg.row_bytes), (seg.stride, 1))
                            dst.view(seg.nrows, seg.row_bytes).copy_(src, non_blocking=True)
                        pos += seg.nbytes
                    packed[key] = off
                    off += s_.length
                    continue
                off = (off + 7) // 8 * 8
                assert off + s_.length <= send_buf.numel(), "sharded_p2p: packed contributions exceed the bucket"
                send_buf[off : off + s_.length].copy_(u8[s_.src_offset : s_.src_offset + s_.length], non_blocking=True)
                packed[(s_.dst_offset, s_.length)] = off
                off += s_.length
            # the shards are on accelerator even with cpu staging, so the copies above are async either way
            platform = get_platform()
            if platform.is_available():
                platform.synchronize()
            snx = b"SNX" + _SNX_HDR.pack(S, k, self.rank)
            tasks: list[asyncio.Task] = []
            self._inflight[k] = tasks
            for g in gens:
                table = g.tables.get(k, [])
                if not table:
                    # the generator still waits for an SNX from every trainer
                    self.channel.send_notif(g.name, snx)
                    continue
                ranges = [(packed[t], t[0], t[1]) for t in table]
                tasks.append(
                    asyncio.create_task(_write_and_notify(g, self.reg_mems[slot], g.meta.regions[slot], ranges, snx))
                )
                payload_bytes += sum(t[1] for t in table)
            if tasks:
                # Let each task enter write_ranges() and submit its RDMA WRITE before packing bucket k+1.
                await asyncio.sleep(0)

        model_type = self._model_type(engine)
        n_params = 0
        next_k = 0
        # the HF write plan is cached by _build_hf_layout, so the send loop needs values only
        export = (
            self._iter_hf_export(engine, with_indices=False)
            if self._uses_hf_shard_export
            else self._iter_export(engine)
        )
        for record in export:
            n_params += 1
            if self._uses_hf_shard_export:
                src_name, slots, dtype_name, counts, indices, local, _group = record
                entries = self._hf_entries(src_name, slots, dtype_name)
                cached = self._hf_raw_keys.get(src_name)
                if cached is None or [e.key() for e in entries] != cached:
                    raise RuntimeError(f"sharded_p2p: HF shard export changed between syncs at {src_name!r}")
                n_idx = local.numel() if indices is None else indices.numel()
                if sum(counts.tolist()) != local.numel() or n_idx != local.numel():
                    raise RuntimeError(f"sharded_p2p: invalid HF shard export at {src_name!r}")
            else:
                src_name, local, spec = record
            if not self._uses_hf_shard_export and not first_sync:
                exp = expand_fused_moe_entry(src_name, tuple(spec.full_shape), self._wire_dtype(local), model_type)
                cached = self._entries_by_src.get(src_name)
                if cached is None or [e.key() for e in cached] != [e.key() for e in exp]:
                    raise RuntimeError(f"sharded_p2p: shard export changed between syncs at {src_name!r}")
            slices = box_plan.get(src_name, []) if wire_format == RANK_LOCAL else self._plan_cache[src_name][1]
            if slices:
                local = local.detach()
                if local.is_floating_point() and local.dtype != self.rollout_dtype:
                    local = local.to(self.rollout_dtype)
                u8 = local.contiguous().view(-1).view(torch.uint8)
                for s_ in slices:
                    while s_.bucket_id > next_k:
                        await _flush(next_k, pending)
                        pending = []
                        next_k += 1
                    pending.append((s_, u8))
            # Advancing the HF iterator can enter the next ETP collective. Even a
            # rank with no writes must send SNX for completed buckets first, or
            # the owner can be waiting for its ACK while this rank waits in NCCL.
            # Only the last bucket of the global row can still receive later rows.
            if self._uses_hf_shard_export and (row := self._entries_by_src[src_name]):
                last_bucket = layout.slots_by_name[row[-1].name][-1].bucket_id
                while next_k < last_bucket:
                    await _flush(next_k, pending)
                    pending = []
                    next_k += 1
        # the remaining buckets, including empty ones (their SNX is still due)
        for k in range(next_k, layout.num_buckets):
            await _flush(k, pending)
            pending = []

        # 4. drain: the last NB buckets were never waited on by a later flush
        for k in sorted(list(self._inflight)):
            await self._wait_xfers_done(k, self.notif_timeout_s)
        for k in range(max(0, layout.num_buckets - nb), layout.num_buckets):
            for g in gens:
                await self._wait_notif(g.name, b"ACK", S, k, self.ack_timeout_s)
        total = time.time() - t_start

        local = {
            "total_time_s": total,
            "payload_mbytes": payload_bytes / (1 << 20),
            "metadata_bytes": float(meta_bytes + hello_bytes),
        }
        metrics = self._reduce_metrics(local)
        metrics["checkpoint_engine/num_buckets"] = float(layout.num_buckets)
        metrics["checkpoint_engine/num_params"] = float(n_params)
        metrics["checkpoint_engine/model_mbytes"] = full_layout.total_bytes / (1 << 20)
        metrics["checkpoint_engine/rank_local"] = float(wire_format == RANK_LOCAL)
        # per-generator bytes of the active layout (== model_mbytes for named_tensors)
        metrics["checkpoint_engine/layout_mbytes"] = layout.total_bytes / (1 << 20)
        logger.info(
            "sharded_p2p send v=%s done in %.2fs (%s, buckets=%d, payload=%.1fMB, first_sync=%s)",
            S,
            total,
            wire_format,
            layout.num_buckets,
            payload_bytes / (1 << 20),
            first_sync,
        )
        return metrics if self.rank == 0 else None

    def _reduce_metrics(self, local: dict[str, float]) -> dict[str, float]:
        """MAX for times, SUM for counters across trainer ranks, plus the busiest rank's payload."""
        keys = sorted(local)
        vals = torch.tensor([local[k] for k in keys], dtype=torch.float64)
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                backend = dist.get_backend()
                if backend == "nccl":
                    dev = "cuda"
                elif backend == "hccl":
                    dev = "npu"
                else:
                    dev = "cpu"
                v = vals.to(dev)
                is_time = torch.tensor([k.endswith("_s") for k in keys], device=dev)
                vmax, vsum = v.clone(), v.clone()
                dist.all_reduce(vmax, op=dist.ReduceOp.MAX)
                dist.all_reduce(vsum, op=dist.ReduceOp.SUM)
                vals = torch.where(is_time, vmax, vsum).cpu()
                pm = torch.tensor([local["payload_mbytes"]], device=dev)
                dist.all_reduce(pm, op=dist.ReduceOp.MAX)
                local_max = float(pm.item())
            else:
                local_max = local["payload_mbytes"]
        except Exception as e:  # noqa: BLE001
            logger.warning(f"sharded_p2p: metric reduction skipped: {e}")
            local_max = local["payload_mbytes"]
        out = {f"checkpoint_engine/{k}": float(v) for k, v in zip(keys, vals.tolist(), strict=True)}
        out["checkpoint_engine/local_payload_mbytes_max"] = local_max
        return out

    # ------------------------------------------------------------------ generator side
    @torch.no_grad()
    async def receive_weights(self, global_steps: int | None = None) -> AsyncGenerator[tuple[str, torch.Tensor], None]:
        self._sync_task = asyncio.current_task()
        try:
            async for name, weight in merge_weight_chunks(self._receive_chunks(global_steps), self.bucket_size):
                yield name, weight
        finally:
            if self._sync_task is asyncio.current_task():
                self._sync_task = None

    @torch.no_grad()
    async def receive_buckets(
        self,
        global_steps: int | None,
        on_bucket: Callable[[list[tuple[str, torch.Tensor]]], None],
    ) -> None:
        """Receive weights bucket-by-bucket and invoke ``on_bucket`` synchronously before ACKing each slot.

        Used by in-worker direct receivers (vLLM / SGLang / TRT-LLM WorkerProcs) so each ring slot
        stays protected until ``on_bucket`` finishes copying into model parameters and device ops sync.
        Multi-bucket tensors are merged into an independent staging buffer until complete.
        """
        assert self.role == "rollout", f"receive_buckets called on role={self.role}"
        assert self.channel is not None
        self._sync_task = asyncio.current_task()
        try:
            S, trainers, layout, num_buckets, owns, t_start = await self._receive_handshake(global_steps)
            nb = self.num_buffers
            total_bytes = total_params = 0
            merge_bufs: dict[str, tuple[torch.Tensor, int]] = {}

            for k in range(num_buckets):
                slot = k % nb
                buf = self.bufs[slot]
                for t in trainers:
                    await self._wait_notif(t.name, b"SNX", S, k, self.notif_timeout_s)

                batch: list[tuple[str, torch.Tensor]] = []
                for cs in layout.slots_by_bucket[k]:
                    if not owns(cs.name):
                        continue
                    entry = layout.entry_by_name[cs.name]
                    total_bytes += cs.chunk_size
                    total_params += 1
                    chunk = buf[cs.offset : cs.offset + cs.chunk_size]
                    full_bytes = entry.nbytes
                    if cs.chunk_offset == 0 and cs.chunk_size == full_bytes:
                        tensor = chunk.view(entry.dtype).view(entry.shape)
                        batch.append((cs.name, tensor))
                    else:
                        if cs.name not in merge_bufs:
                            merge_bufs[cs.name] = (
                                torch.empty(full_bytes, dtype=torch.uint8, device=chunk.device),
                                0,
                            )
                        dst, written = merge_bufs[cs.name]
                        dst[cs.chunk_offset : cs.chunk_offset + cs.chunk_size].copy_(chunk)
                        written += cs.chunk_size
                        if written == full_bytes:
                            merge_bufs.pop(cs.name)
                            batch.append((cs.name, dst.view(entry.dtype).view(entry.shape)))
                        else:
                            merge_bufs[cs.name] = (dst, written)
                        del dst

                if batch:
                    on_bucket(batch)

                platform = get_platform()
                if platform.is_available():
                    platform.synchronize()
                ack = b"ACK" + _ACK_HDR.pack(S, k)
                for t in trainers:
                    self.channel.send_notif(t.name, ack)

            if merge_bufs:
                raise RuntimeError(
                    f"sharded_p2p: incomplete multi-bucket tensors at end of sync {S}: {sorted(merge_bufs)}"
                )

            for t in trainers:
                t.layout_digest = self._rollout_layout_digest
            dt = time.time() - t_start
            logger.info(
                "sharded_p2p recv_buckets v=%s done in %.2fs (buckets=%d, params=%d, bytes=%.1fMB)",
                S,
                dt,
                num_buckets,
                total_params,
                total_bytes / (1 << 20),
            )
        finally:
            if self._sync_task is asyncio.current_task():
                self._sync_task = None

    async def _receive_handshake(
        self, global_steps: int | None
    ) -> tuple[int, list[_Peer], BucketLayout, int, Callable[[str], bool], float]:
        """Run the hello / sync / plan control handshake shared by ``_receive_chunks`` and ``receive_buckets``."""
        assert self.channel is not None
        S = self._next_sync_id(global_steps)
        trainers = [self.peers[n] for n in self.peer_order]
        master = trainers[0].name
        t_start = time.time()

        # 0. hello to every trainer, with the rollout layout unless this trainer is known to hold it
        layout_dict = None
        for t in trainers:
            hello = {
                "type": "hello",
                "sync": S,
                "layout_digest": self._rollout_layout_digest,
                "known_digests": [self._layout.digest] if self._layout is not None else [],
                "known_plan_key": t.plan_key,
            }
            if t.layout_digest != self._rollout_layout_digest:
                if layout_dict is None and self._rollout_layout is not None:
                    layout_dict = self._rollout_layout.to_dict()
                hello["layout"] = layout_dict
            # confirmed again only once this sync succeeds
            t.layout_digest = None
            self.channel.send_message(t.name, hello)

        # 1. sync header (+ layout on first contact)
        msg = await self._read(master, "sync", self.notif_timeout_s)
        if msg["sync"] != S:
            raise RuntimeError(f"sharded_p2p: trainer is at sync {msg['sync']}, generator at {S}")
        if self._layout is None or self._layout.digest != msg["digest"]:
            if "layout" not in msg:
                raise RuntimeError("sharded_p2p: trainer assumed a cached layout this generator does not have")
            self._layout = BucketLayout.from_wire(msg["layout"])
        layout = self._layout
        num_buckets = msg["num_buckets"]
        wire_format = msg.get("wire_format", NAMED)
        if wire_format == RANK_LOCAL and (
            self._rollout_layout is None or RANK_LOCAL not in (self._rollout_layout.wire_formats or [])
        ):
            raise RuntimeError(
                "sharded_p2p: trainer chose rank_local_named_tensors, which this generator did not advertise"
            )
        # rank-local: the tensors yielded below have their local (box) shapes
        self.active_wire_format = wire_format
        owns = owned_name_filter(self._rollout_layout)
        plan_key = self._plan_key(layout.digest, self._rollout_layout_digest, wire_format)

        # 2. Confirm that every trainer planned against the same layout and ownership.
        for t in trainers:
            if t.plan_key != plan_key:
                pm = await self._read(t.name, "plan", self.notif_timeout_s)
                if pm["sync"] != S:
                    raise RuntimeError(f"sharded_p2p: trainer {t.name} is at sync {pm.get('sync')}, generator at {S}")
                if pm["plan_key"] != plan_key:
                    raise RuntimeError(f"sharded_p2p: plan key mismatch from {t.name}")
                t.plan_key = plan_key

        return S, trainers, layout, num_buckets, owns, t_start

    async def _receive_chunks(self, global_steps: int | None) -> AsyncGenerator[tuple[TensorMeta, torch.Tensor], None]:
        assert self.role == "rollout", f"receive_weights called on role={self.role}"
        assert self.channel is not None
        self._sync_task = asyncio.current_task()
        try:
            S, trainers, layout, num_buckets, owns, t_start = await self._receive_handshake(global_steps)
            nb = self.num_buffers

            # 3. buckets: wait for every trainer's SNX, yield views, synchronize, ACK
            total_bytes = total_params = 0
            for k in range(num_buckets):
                slot = k % nb
                buf = self.bufs[slot]
                for t in trainers:
                    await self._wait_notif(t.name, b"SNX", S, k, self.notif_timeout_s)
                for cs in layout.slots_by_bucket[k]:
                    if not owns(cs.name):
                        continue
                    entry = layout.entry_by_name[cs.name]
                    total_bytes += cs.chunk_size
                    total_params += 1
                    meta = TensorMeta(
                        name=cs.name,
                        shape=torch.Size(entry.shape),
                        dtype=entry.dtype,
                        chunk_offset=cs.chunk_offset,
                        chunk_size=cs.chunk_size,
                        offset=cs.offset,
                    )
                    yield meta, buf[cs.offset : cs.offset + cs.chunk_size]
                # the consumer has finished enqueuing copies out of bucket k (e.g. into an IPC buffer
                # or model weights); make those copies complete before handing the slot back.
                # With cpu staging they are async H2D copies out of the pinned slot, so they need synchronize() too.
                platform = get_platform()
                if platform.is_available():
                    platform.synchronize()
                ack = b"ACK" + _ACK_HDR.pack(S, k)
                for t in trainers:
                    self.channel.send_notif(t.name, ack)
            # every trainer read this sync's hello before sending its SNXs, so each now holds the layout
            for t in trainers:
                t.layout_digest = self._rollout_layout_digest
            dt = time.time() - t_start
            logger.info(
                "sharded_p2p recv v=%s done in %.2fs (buckets=%d, params=%d, bytes=%.1fMB)",
                S,
                dt,
                num_buckets,
                total_params,
                total_bytes / (1 << 20),
            )
        finally:
            if self._sync_task is asyncio.current_task():
                self._sync_task = None


def _approx_size(obj) -> int:
    """Pickled size of a control message, for the metadata_bytes metric."""
    try:
        import pickle

        return len(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))
    except Exception:  # noqa: BLE001
        return 0
