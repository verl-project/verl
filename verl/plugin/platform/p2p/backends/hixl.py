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
"""Ascend HIXL backend (``hixl``): the NPU default.

Requires the ``hixl`` Python bindings (runtime dependency: CANN >= 8.5 per
https://gitcode.com/cann/hixl/blob/master/version.cmake and
https://gitcode.com/cann/hixl/blob/master/docs/en/build.md; bundled out of the
box in CANN >= 9.2.0 via https://gitcode.com/cann/hixl/issues/461, or installed
separately from ``cann/hixl``).

Key HIXL runtime contracts (verified on Ascend NPU):

* Asymmetric server/client role: HIXL listens only when ``local_engine`` carries ``port > 0``.
  Passing ``port == 0`` creates a pure client that never registers server processors, so a
  ``role="target"`` engine binds a real free port while ``role="initiator"`` omits the port.
* Registration order: all local memory must be registered before ``connect()``. :meth:`add_peer`
  therefore only records the peer, and ``connect()`` is deferred to the first transfer.
* Non-blocking link management: blocking ``connect()`` and ``disconnect()`` calls are offloaded
  onto worker threads initialized with the active NPU device context so concurrent fan-in transfers
  do not stall the asyncio event loop.
* Status enum: ``get_transfer_status`` returns ``WAITING``, ``COMPLETED``, ``TIMEOUT`` or
  ``FAILED`` (there is no ``DONE``), and HIXL frees the request record once a terminal status is
  observed.
* Timeout & cancellation safety: an overdue or cancelled ``WAITING`` transfer may still be
  DMA-touching the local buffer. On timeout we ``disconnect`` the peer to tear down the link,
  drain/track the orphan request handle until HIXL observes a terminal state, and raise
  :class:`TimeoutError`; on cancellation we park the handle so :meth:`quiesce` can wait for it
  before the caller reuses or frees registered buffers.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import functools
import json
import logging
import os
import random
import socket
import sys
import tempfile
import threading
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional, Sequence

import hixl
import torch

from verl.utils.distributed.net_utils import get_free_port, is_valid_ipv6_address

from ..base import MemHandle, P2PBackendRegistry, P2PEngine, ReadRange, RemoteRegion, Role, WriteRange
from ..utils import (
    _NPU_SUPER_POD_ID_NONE,
    _npu_smi_topo_ub_peers,
    _npu_super_pod_id,
    _resolve_npu_device_ids,
    _select_npu_roce_nic_and_ip,
)

logger = logging.getLogger(__name__)

__all__ = ["HixlEngine"]

_TERMINAL_FAIL = frozenset({"FAILED", "TIMEOUT"})
_CANN_HIXL_PARAM_INVALID = 103900
# CANN HIXL returns 503900 (FAILED) both for transient ephemeral-port bind races and for
# missing UB fullmesh topology (ResolveMeshDieIdFromTopo on CANN 9.2.1 Ascend 950DT).
_CANN_HIXL_FAILED = 503900
_HIXL_AUTO_PORT_MAX_RETRIES = 5
_DEFAULT_HOST_ROCE_NET_INSTANCE_ID = "cluster_0"
_SAME_NPU_IPC_ENV = "VERL_P2P_HIXL_SAME_NPU_IPC"
# Native HostRoceChannel (CANN >= 9.3, roce_config.hixl_backend=true) talks directly to
# libibverbs instead of legacy HcommHostChannel/HCCP. timeout=14 (~67ms per IB retry vs
# legacy 20 = 8.59s) recovers quickly from transient congestion when HCCL_RDMA_TIMEOUT is unset.
_DEFAULT_HOST_ROCE_TIMEOUT = 14
# Fast-poll window for short transfers before backing off to 0.5ms sleeps (avoids Linux epoll 1ms quantization).
_FAST_POLL_WINDOW_S = 0.002
_IPC_HANDSHAKE_MAX_TIMEOUT_S = 10.0
_IPC_MSG_MAX_BYTES = 16384


def _same_npu_ipc_enabled(override: Optional[bool] = None) -> bool:
    if override is not None:
        return bool(override)
    raw = os.environ.get(_SAME_NPU_IPC_ENV, "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


@functools.lru_cache(maxsize=1)
def _local_node_id() -> Optional[str]:
    """Stable host + IPC/abstract-UDS namespace identity, or None if unavailable."""
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="utf-8") as f:
            boot_id = f.read().strip()
    except OSError:
        return None
    if not boot_id:
        return None
    parts = [boot_id]
    for ns in ("ipc", "net"):
        with suppress(OSError):
            parts.append(os.readlink(f"/proc/self/ns/{ns}"))
    return ":".join(parts)


def _decode_b64_field(entry: dict[str, Any], key: str) -> bytes:
    raw = entry.get(key)
    if not isinstance(raw, str):
        raise ValueError(f"HIXL IPC descriptor missing str field {key!r}")
    try:
        return base64.b64decode(raw, validate=True)
    except ValueError as exc:
        raise ValueError(f"HIXL IPC descriptor field {key!r} is not valid base64") from exc


@dataclass(frozen=True)
class _IpcDescriptor:
    """One-shot ``torch_npu`` IPC descriptor returned on demand for a single importer open."""

    nbytes: int
    tensor_offset: int
    handle: bytes
    storage_size_bytes: int
    storage_offset_bytes: int
    ref_counter_handle: bytes
    ref_counter_offset: int
    event_handle: bytes
    event_sync_required: bool


def _parse_ipc_phy_devs(raw: Any) -> dict[int, int]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("HIXL connect_info field 'ipc_phy_devs' must be a JSON object")
    out: dict[int, int] = {}
    for dev_str, phy_id in raw.items():
        try:
            dev_id = int(dev_str)
        except ValueError as exc:
            raise ValueError(f"HIXL connect_info 'ipc_phy_devs' key {dev_str!r} is not an integer") from exc
        if dev_id < 0 or type(phy_id) is not int or phy_id < 0:
            raise ValueError(f"HIXL connect_info 'ipc_phy_devs' invalid mapping {dev_str!r}: {phy_id!r}")
        out[dev_id] = phy_id
    return out


def _parse_ipc_descriptor(entry: Any, expected_nbytes: int) -> _IpcDescriptor:
    if not isinstance(entry, dict):
        raise ValueError("HIXL IPC descriptor must be a JSON object")
    for int_key in ("tensor_offset", "storage_size_bytes", "storage_offset_bytes", "ref_counter_offset"):
        if type(entry.get(int_key)) is not int:
            raise ValueError(f"HIXL IPC descriptor missing int field {int_key!r}")
    if type(entry.get("event_sync_required")) is not bool:
        raise ValueError("HIXL IPC descriptor missing bool field 'event_sync_required'")
    tensor_offset = entry["tensor_offset"]
    storage_size = entry["storage_size_bytes"]
    storage_offset = entry["storage_offset_bytes"]
    ref_offset = entry["ref_counter_offset"]
    if (
        expected_nbytes <= 0
        or tensor_offset < 0
        or storage_size <= 0
        or storage_offset < 0
        or ref_offset < 0
        or tensor_offset + expected_nbytes > storage_size
    ):
        raise ValueError("HIXL IPC descriptor has invalid bounds")
    handle = _decode_b64_field(entry, "handle_b64")
    if not handle:
        raise ValueError("HIXL IPC descriptor has empty handle")
    return _IpcDescriptor(
        nbytes=expected_nbytes,
        tensor_offset=tensor_offset,
        handle=handle,
        storage_size_bytes=storage_size,
        storage_offset_bytes=storage_offset,
        ref_counter_handle=_decode_b64_field(entry, "ref_counter_handle_b64"),
        ref_counter_offset=ref_offset,
        event_handle=_decode_b64_field(entry, "event_handle_b64"),
        event_sync_required=entry["event_sync_required"],
    )


def _uds_addr(spec: str) -> str:
    return "\0" + spec[1:] if spec.startswith("@") else spec


def _make_ipc_sock_spec(instance_id: str) -> str:
    if sys.platform == "linux":
        return f"@verl-hixl-ipc-{instance_id}"
    return os.path.join(tempfile.gettempdir(), f"verl-hixl-ipc-{instance_id[:16]}.sock")


def _recv_json_line(conn: socket.socket) -> dict[str, Any]:
    buf = bytearray()
    while len(buf) < _IPC_MSG_MAX_BYTES:
        chunk = conn.recv(4096)
        if not chunk:
            break
        nl = chunk.find(b"\n")
        if nl >= 0:
            buf.extend(chunk[:nl])
            break
        buf.extend(chunk)
    if not buf:
        raise RuntimeError("empty IPC handshake message")
    msg = json.loads(buf.decode("utf-8"))
    if not isinstance(msg, dict):
        raise ValueError("IPC handshake message must be a JSON object")
    return msg


class _NpuIpcServer:
    """Tiny local UDS responder that exports one fresh ``_share_npu_()`` token per importer open.

    ``torch_npu``'s ``_share_npu_()`` initializes a per-export ref-counter to 1 which is decremented
    once when the imported storage is destroyed. Exporting on demand per consumer avoids both
    zero-consumer HBM limbo leaks (e.g. trainer staging buffers or disaggregated mode) and
    multi-consumer / reconnect ref-counter underflow.
    """

    def __init__(
        self,
        instance_id: str,
        export_fn: Callable[[int, int], dict[str, Any]],
    ) -> None:
        self._instance_id = instance_id
        self._export_fn = export_fn
        self.sock_spec = _make_ipc_sock_spec(instance_id)
        self._addr = _uds_addr(self.sock_spec)
        if not self.sock_spec.startswith("@"):
            with suppress(OSError):
                os.unlink(self.sock_spec)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self._sock.bind(self._addr)
            self._sock.listen(16)
            self._sock.settimeout(1.0)
        except Exception:
            self._sock.close()
            if not self.sock_spec.startswith("@"):
                with suppress(OSError):
                    os.unlink(self.sock_spec)
            raise
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._serve,
            name=f"verl-hixl-ipc-{instance_id[:8]}",
            daemon=True,
        )
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                if self._stop.is_set():
                    break
                try:
                    conn.settimeout(5.0)
                    req = _recv_json_line(conn)
                    if (
                        req.get("instance_id") != self._instance_id
                        or type(req.get("addr")) is not int
                        or type(req.get("nbytes")) is not int
                    ):
                        resp: dict[str, Any] = {"status": "error", "reason": "invalid IPC export request"}
                    else:
                        resp = self._export_fn(req["addr"], req["nbytes"])
                    conn.sendall(json.dumps(resp, separators=(",", ":")).encode("utf-8") + b"\n")
                except Exception as exc:  # noqa: BLE001
                    with suppress(OSError):
                        err = {"status": "error", "reason": str(exc)}
                        conn.sendall(json.dumps(err, separators=(",", ":")).encode("utf-8") + b"\n")

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        # Connect once to unblock accept() immediately without waiting for socket timeout.
        with suppress(OSError):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as wake:
                wake.settimeout(0.5)
                wake.connect(self._addr)
        with suppress(OSError):
            self._sock.close()
        self._thread.join(timeout=2.0)
        if not self.sock_spec.startswith("@"):
            with suppress(OSError):
                os.unlink(self.sock_spec)


def _request_ipc_descriptor(
    sock_spec: str,
    instance_id: str,
    addr: int,
    nbytes: int,
    timeout: float,
) -> Optional[_IpcDescriptor]:
    req = {"instance_id": instance_id, "addr": int(addr), "nbytes": int(nbytes)}
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(_uds_addr(sock_spec))
        sock.sendall(json.dumps(req, separators=(",", ":")).encode("utf-8") + b"\n")
        resp = _recv_json_line(sock)
    status = resp.get("status")
    if status == "unsupported":
        return None
    if status != "ok":
        raise RuntimeError(resp.get("reason") or f"unexpected IPC export response status={status!r}")
    return _parse_ipc_descriptor(resp.get("meta"), expected_nbytes=nbytes)


def _coalesce_ranges(ranges: Sequence[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Merge adjacent contiguous ``(local_offset, remote_offset, nbytes)`` spans.

    Intentionally re-joins chunks split by ``max_read_bytes`` (an RDMA descriptor policy) so
    intra-HBM ``copy_()`` executes in the fewest device launches.
    """
    merged: list[tuple[int, int, int]] = []
    for lo, ro, n in ranges:
        if merged:
            prev_lo, prev_ro, prev_n = merged[-1]
            if prev_lo + prev_n == lo and prev_ro + prev_n == ro:
                merged[-1] = (prev_lo, prev_ro, prev_n + n)
                continue
        merged.append((lo, ro, n))
    return merged


def _open_npu_ipc_view(meta: _IpcDescriptor, local_dev_id: int) -> torch.Tensor:
    """Open one remote NPU IPC handle as a flat ``uint8`` view on ``local_dev_id``."""
    new_shared = getattr(torch.UntypedStorage, "_new_shared_npu", None)
    if not callable(new_shared):
        raise RuntimeError("torch.UntypedStorage._new_shared_npu is unavailable")
    storage = new_shared(
        int(local_dev_id),
        meta.handle,
        meta.storage_size_bytes,
        meta.storage_offset_bytes,
        meta.ref_counter_handle,
        meta.ref_counter_offset,
        meta.event_handle,
        meta.event_sync_required,
    )
    return torch.empty(0, dtype=torch.uint8, device=storage.device).set_(
        storage, meta.tensor_offset, (meta.nbytes,), (1,)
    )


def _record_ipc_event(tensor: torch.Tensor) -> Optional[Any]:
    """Record a completion event on ``tensor``'s active NPU stream, or None for non-NPU tensors."""
    if tensor.device.type != "npu":
        return None
    event = torch.npu.Event()
    event.record(torch.npu.current_stream(tensor.device))
    return event


def _ipc_collect_npu() -> None:
    collect = getattr(getattr(torch, "npu", None), "ipc_collect", None)
    if callable(collect):
        try:
            collect()
        except Exception as exc:  # noqa: BLE001
            logger.debug("HIXL: torch.npu.ipc_collect() failed, continuing: %s", exc)


def _default_host() -> str:
    env_host = os.environ.get("VERL_P2P_HOST")
    if env_host:
        return env_host.strip("[]")
    try:
        import ray

        if ray.is_initialized():
            ip = ray.util.get_node_ip_address().strip("[]")
            if ip:
                return ip
    except Exception:
        pass
    zmq_ip = os.environ.get("VERL_ZMQ_IP")
    if zmq_ip:
        return zmq_ip.strip("[]")
    return "127.0.0.1"


def _pick_free_port(host: str) -> int:
    try:
        port, _ = get_free_port(host)
        return int(port)
    except OSError:
        bind_host = "::" if is_valid_ipv6_address(host) else ""
        port, _ = get_free_port(bind_host)
        return int(port)


def _format_endpoint(host: str, port: int = 0) -> str:
    clean = host.strip("[]")
    wrapped = f"[{clean}]" if is_valid_ipv6_address(clean) else clean
    return f"{wrapped}:{port}" if port > 0 else wrapped


def _status_name(status: Any) -> str:
    name = getattr(status, "name", None)
    if name is not None:
        return str(name)
    return str(status).split(".")[-1]


def _is_param_invalid(ret: Any) -> bool:
    param_invalid = getattr(hixl, "PARAM_INVALID", None)
    if param_invalid is not None and ret == param_invalid:
        return True
    return ret == _CANN_HIXL_PARAM_INVALID


def _is_hixl_failed(ret: Any) -> bool:
    failed = getattr(hixl, "FAILED", None)
    if failed is not None and ret == failed:
        return True
    return ret == _CANN_HIXL_FAILED


def _is_auto_lcr_fallback_ret(ret: Any) -> bool:
    """True when auto-injected LocalCommRes failed and Host RoCE fallback should be attempted.

    CANN 9.2.0 returns ``PARAM_INVALID`` (103900) on non-SuperPod Ascend 950 servers without UB
    topology; CANN 9.2.1 returns ``FAILED`` (503900) from ``ResolveMeshDieIdFromTopo``.
    """
    return _is_param_invalid(ret) or _is_hixl_failed(ret)


def _host_roce_local_comm_res(roce_ip: str, net_instance_id: Optional[str] = None) -> str:
    net_id = (
        net_instance_id
        or os.environ.get("VERL_P2P_HIXL_NET_INSTANCE_ID", "").strip()
        or _DEFAULT_HOST_ROCE_NET_INSTANCE_ID
    )
    payload = {
        "version": "1.3",
        "net_instance_id": net_id,
        "endpoint_list": [{"protocol": "roce", "comm_id": roce_ip.strip("[]"), "placement": "host"}],
    }
    return json.dumps(payload, separators=(",", ":"))


def _inject_nic_topo_path(grc_json: str, nic_topo_path: str) -> str:
    """Inject ``comm_resource_config.nic_topo_path`` into ``GlobalResourceConfig`` when unset.

    HIXL's ``HixlOptions::ParseCommResourceConfig`` reads only the flat top-level dotted key
    ``"comm_resource_config.nic_topo_path"`` (never nested under ``"comm_resource_config"``).
    """
    try:
        root = json.loads(grc_json)
    except ValueError:
        return grc_json
    if not isinstance(root, dict):
        return grc_json
    flat_key = "comm_resource_config.nic_topo_path"
    if isinstance(root.get(flat_key), str) and root[flat_key].strip():
        return grc_json
    comm = root.get("comm_resource_config")
    if isinstance(comm, dict) and isinstance(comm.get("nic_topo_path"), str) and comm["nic_topo_path"].strip():
        root[flat_key] = comm["nic_topo_path"].strip()
    else:
        root[flat_key] = nic_topo_path
    return json.dumps(root, separators=(",", ":"))


def _inject_native_host_roce_config(opts: dict[str, str]) -> tuple[dict[str, str], bool]:
    """Enable CANN's native ``HostRoceChannel`` (libibverbs) when running Host-RoCE-only mode.

    HIXL's ``GlobalResourceConfig`` parser accepts flat dotted JSON keys
    ``"roce_config.hixl_backend": true`` and ``"roce_config.timeout": <exp>`` (CANN >= 9.3).
    Leaves user-specified ``roce_config.hixl_backend`` untouched (pass ``false`` in
    ``ASCEND_GLOBAL_RESOURCE_CONFIG`` or ``VERL_P2P_HIXL_OPTIONS`` to opt out).
    Returns ``(effective_opts, injected)``.
    """
    if not _is_host_roce_only_options(opts):
        return opts, False
    grc_key = getattr(hixl, "OPTION_GLOBAL_RESOURCE_CONFIG", "GlobalResourceConfig")
    raw_grc = opts.get(grc_key, "").strip()
    if raw_grc:
        try:
            root = json.loads(raw_grc)
        except ValueError:
            return opts, False
        if not isinstance(root, dict):
            return opts, False
    else:
        root = {}
    if "roce_config.hixl_backend" in root:
        return opts, False
    # Respect nested user config if present as well.
    roce_cfg = root.get("roce_config")
    if isinstance(roce_cfg, dict) and "hixl_backend" in roce_cfg:
        return opts, False
    updated = dict(root)
    updated["roce_config.hixl_backend"] = True
    # HIXL gives GlobalResourceConfig's roce_config.timeout precedence over HCCL_RDMA_TIMEOUT,
    # so only inject the fast default when neither user config nor HCCL_RDMA_TIMEOUT specifies it.
    has_timeout = (
        "roce_config.timeout" in updated
        or (isinstance(roce_cfg, dict) and "timeout" in roce_cfg)
        or bool(os.environ.get("HCCL_RDMA_TIMEOUT", "").strip())
    )
    if not has_timeout:
        updated["roce_config.timeout"] = _DEFAULT_HOST_ROCE_TIMEOUT
    new_opts = dict(opts)
    new_opts[grc_key] = json.dumps(updated, separators=(",", ":"))
    return new_opts, True


def _parse_host_roce_only_endpoints(opts: dict[str, str]) -> Optional[list[dict[str, Any]]]:
    lcr_key = getattr(hixl, "OPTION_LOCAL_COMM_RES", "LocalCommRes")
    raw_lcr = opts.get(lcr_key)
    if not raw_lcr:
        return None
    try:
        parsed = json.loads(raw_lcr)
    except ValueError:
        return None
    endpoints = parsed.get("endpoint_list") if isinstance(parsed, dict) else None
    if not isinstance(endpoints, list) or not endpoints:
        return None
    if not all(
        isinstance(ep, dict) and ep.get("protocol") == "roce" and ep.get("placement") == "host" for ep in endpoints
    ):
        return None
    return endpoints


def _is_host_roce_only_options(opts: dict[str, str]) -> bool:
    return _parse_host_roce_only_endpoints(opts) is not None


def _host_roce_ips_from_options(opts: dict[str, str]) -> frozenset[str]:
    """Return Host RoCE ``comm_id`` IPs when ``opts`` configures Host-RoCE-only mode, else empty."""
    endpoints = _parse_host_roce_only_endpoints(opts)
    if not endpoints:
        return frozenset()
    ips: set[str] = set()
    for ep in endpoints:
        cid = ep.get("comm_id")
        if isinstance(cid, str) and cid.strip():
            ips.add(cid.strip().strip("[]"))
    return frozenset(ips)


def _load_env_hixl_options() -> dict[str, Any]:
    raw_env = os.environ.get("VERL_P2P_HIXL_OPTIONS", "").strip()
    if not raw_env:
        return {}
    try:
        parsed = json.loads(raw_env)
    except ValueError as exc:
        raise ValueError(f"VERL_P2P_HIXL_OPTIONS must be valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"VERL_P2P_HIXL_OPTIONS must be a JSON object, got {type(parsed).__name__}")
    return parsed


def _prepare_hixl_options(
    raw: Optional[dict[str, Any]],
    comm_mode: str = "auto",
) -> tuple[dict[str, str], bool]:
    """Merge env/explicit HIXL options and return ``(opts, auto_lcr_injected)``.

    Precedence (highest to lowest):
      1. Explicit ``hixl_options`` argument
      2. ``VERL_P2P_HIXL_OPTIONS`` JSON object
      3. Standard Ascend env vars: ``ASCEND_LOCAL_COMM_RES`` / ``ASCEND_GLOBAL_RESOURCE_CONFIG``
      4. ``VERL_P2P_HIXL_ROCE_IP`` / ``VERL_P2P_HIXL_NIC_TOPO_PATH``
      5. Auto-detected ``{"version":"1.3"}`` (eligible for Host RoCE fallback on ``PARAM_INVALID``)
    """
    merged = _load_env_hixl_options()
    if raw:
        merged.update(raw)

    opts: dict[str, str] = {}
    for key, val in merged.items():
        if val is None:
            continue
        opts[str(key)] = json.dumps(val, separators=(",", ":")) if isinstance(val, dict | list) else str(val)

    lcr_key = getattr(hixl, "OPTION_LOCAL_COMM_RES", "LocalCommRes")
    grc_key = getattr(hixl, "OPTION_GLOBAL_RESOURCE_CONFIG", "GlobalResourceConfig")

    env_lcr = os.environ.get("ASCEND_LOCAL_COMM_RES", "").strip()
    if env_lcr and lcr_key not in opts:
        opts[lcr_key] = env_lcr

    env_grc = os.environ.get("ASCEND_GLOBAL_RESOURCE_CONFIG", "").strip()
    if env_grc and grc_key not in opts:
        opts[grc_key] = env_grc

    nic_topo_path = os.environ.get("VERL_P2P_HIXL_NIC_TOPO_PATH", "").strip()
    if nic_topo_path and grc_key in opts:
        opts[grc_key] = _inject_nic_topo_path(opts[grc_key], nic_topo_path)

    if lcr_key not in opts and grc_key not in opts:
        roce_ip = os.environ.get("VERL_P2P_HIXL_ROCE_IP", "").strip()
        if roce_ip:
            if roce_ip.lower() == "auto":
                nic_name, auto_ip = _select_npu_roce_nic_and_ip(nic_topo_path=nic_topo_path or None)
                if auto_ip:
                    logger.info(
                        "HIXL: auto-selected Host RoCE NIC %s (%s) via VERL_P2P_HIXL_ROCE_IP=auto",
                        nic_name,
                        auto_ip,
                    )
                    opts[lcr_key] = _host_roce_local_comm_res(auto_ip)
                    return opts, False
                logger.warning(
                    "HIXL: VERL_P2P_HIXL_ROCE_IP=auto could not resolve a local RoCE IP; falling back to auto mode"
                )
            else:
                opts[lcr_key] = _host_roce_local_comm_res(roce_ip)
                return opts, False
        if nic_topo_path:
            nic_name, topo_ip = _select_npu_roce_nic_and_ip(nic_topo_path=nic_topo_path)
            if topo_ip:
                logger.info(
                    "HIXL: selected Host RoCE NIC %s (%s) from VERL_P2P_HIXL_NIC_TOPO_PATH=%s",
                    nic_name,
                    topo_ip,
                    nic_topo_path,
                )
                opts[lcr_key] = _host_roce_local_comm_res(topo_ip)
                return opts, False

    if comm_mode == "comm" or lcr_key in opts or grc_key in opts:
        return opts, False

    if comm_mode == "hixl_cs":
        opts[lcr_key] = '{"version":"1.3"}'
        return opts, True

    # Auto-enable HixlCS (version 1.3, removing the 512-link comm-domain limit) when supported.
    get_cap = getattr(hixl, "get_capability", None)
    feat_type = getattr(getattr(hixl, "FeatureType", None), "CLIENT_SERVER_COMM", None)
    feat_ok = getattr(hixl, "FEATURE_SUPPORTED", 1)
    if callable(get_cap) and feat_type is not None:
        try:
            ret, supported = get_cap(feat_type)
            if ret == hixl.SUCCESS and supported == feat_ok:
                if _npu_super_pod_id() == _NPU_SUPER_POD_ID_NONE:
                    nic_name, auto_ip = _select_npu_roce_nic_and_ip()
                    if auto_ip:
                        logger.info(
                            "HIXL: non-SuperPod Ascend node detected (super_pod_id=0x%x); "
                            "auto-selected Host RoCE NIC %s (%s)",
                            _NPU_SUPER_POD_ID_NONE,
                            nic_name,
                            auto_ip,
                        )
                        opts[lcr_key] = _host_roce_local_comm_res(auto_ip)
                        return opts, False
                opts[lcr_key] = '{"version":"1.3"}'
                return opts, True
        except Exception as e:
            logger.debug("HIXL get_capability(CLIENT_SERVER_COMM) probe skipped: %s", e)
    return opts, False


def _normalize_hixl_options(raw: Optional[dict[str, Any]], comm_mode: str = "auto") -> dict[str, str]:
    opts, _ = _prepare_hixl_options(raw, comm_mode=comm_mode)
    return opts


@dataclass(eq=False)
class _PeerRegistration:
    """Identity token per ``add_peer()`` registration, distinct even if a peer reuses its instance ID."""

    instance_id: str
    node_id: Optional[str] = None
    pid: Optional[int] = None
    ipc_sock: Optional[str] = None
    ipc_phy_devs: dict[int, int] = field(default_factory=dict)
    host_roce_ips: frozenset[str] = field(default_factory=frozenset)
    ipc_views: dict[int, torch.Tensor] = field(default_factory=dict)


@dataclass(eq=False)
class _PendingIpc:
    """One in-flight same-NPU IPC copy retaining local and remote tensor references until completion."""

    event: Any
    local: torch.Tensor
    remote: torch.Tensor


class _HixlMem(MemHandle):
    def __init__(self, engine, tensor: torch.Tensor):
        super().__init__(tensor)
        # Keep any NPU MemPool attached by PlatformNPU.alloc_p2p_device() alive while registered.
        self._pool = getattr(tensor, "_verl_p2p_pool", None)
        mem_type = hixl.MemType.MEM_HOST if self.kind == "host" else hixl.MemType.MEM_DEVICE
        ret, handle = engine.register_mem(hixl.MemDesc(self.addr, self.nbytes), mem_type)
        if ret != hixl.SUCCESS:
            raise RuntimeError(f"HIXL register_mem({self.nbytes} bytes, {mem_type}) failed: code={ret}")
        self.handle = handle

    def _invalidate(self) -> None:
        self._pool = None
        super()._invalidate()


@P2PBackendRegistry.register("hixl")
class HixlEngine(P2PEngine):
    """One CANN ``hixl.Hixl`` engine implementing :class:`P2PEngine`.

    Args:
        role: ``target`` binds a non-zero TCP port so HIXL starts its server processors;
            ``initiator`` stays client-only.
        device: Where this engine's buffers live (``"cpu"`` or ``"npu"``).
        host: Reachable IP of this node; defaults to ``VERL_P2P_HOST`` or an auto-detected
            non-loopback IP.
        port: Explicit target port; ``0`` picks a free port when ``role == "target"``.
        hixl_options: String key-value options forwarded to ``Hixl.initialize``.
        comm_mode: ``"auto"`` (default, probes ``CLIENT_SERVER_COMM``), ``"hixl_cs"``, or ``"comm"``.
        connect_timeout: Link establishment / teardown timeout in seconds (defaults to
            ``VERL_P2P_CONNECT_TIMEOUT`` or ``60.0``).
        xfer_timeout: Soft deadline in seconds for one batched transfer before disconnecting the
            peer (defaults to ``VERL_P2P_XFER_TIMEOUT`` or ``300.0``).
        orphan_drain_timeout: Extra seconds after ``xfer_timeout`` to poll an abandoned handle so
            HIXL can release its internal request record once ``disconnect`` aborts the DMA
            (defaults to ``VERL_P2P_HIXL_ORPHAN_DRAIN`` or ``5.0``).
        same_npu_ipc: Route cross-process device-to-device transfers on the exact same physical NPU
            through a cached ``torch_npu`` IPC view instead of HIXL UB loopback (defaults to
            ``VERL_P2P_HIXL_SAME_NPU_IPC`` or ``True``).
    """

    # HIXL exchanges its registered memory table at connect time, so buffers cannot be
    # freed and re-registered across persistent peer connections.
    supports_reregister: bool = False

    def __init__(
        self,
        role: Role = "initiator",
        device: str = "cpu",
        host: Optional[str] = None,
        port: int = 0,
        hixl_options: Optional[dict[str, Any]] = None,
        comm_mode: str = "auto",
        connect_timeout: float = float(os.getenv("VERL_P2P_CONNECT_TIMEOUT", 60.0)),
        xfer_timeout: float = float(os.getenv("VERL_P2P_XFER_TIMEOUT", 300.0)),
        orphan_drain_timeout: float = float(os.getenv("VERL_P2P_HIXL_ORPHAN_DRAIN", 5.0)),
        same_npu_ipc: Optional[bool] = None,
        **options: Any,
    ):
        super().__init__(role=role, device=device, **options)
        self.host = (host or _default_host()).strip("[]")
        explicit_port = int(port) if role == "target" and int(port) > 0 else 0
        auto_port = role == "target" and explicit_port == 0
        self._instance_id = uuid.uuid4().hex
        self._node_id = _local_node_id()
        self._pid = os.getpid()
        self._same_npu_ipc = _same_npu_ipc_enabled(same_npu_ipc)
        self._phy_dev_ids: dict[int, Optional[int]] = {}
        self._ipc_exported_any = False
        self.connect_timeout_ms = max(1, int(connect_timeout * 1000))
        self.xfer_timeout = xfer_timeout
        self.orphan_drain_timeout = max(0.0, orphan_drain_timeout)

        # Logical NPU ordinal strictly for ACL thread-local context propagation; never used as a
        # physical ID for RDMA NIC selection (which resolves via CANN ACL APIs).
        self._acl_device: Optional[int] = None
        if hasattr(torch, "npu") and torch.npu.is_available():
            # Ensure the active ACL primary context exists on this thread before HIXL captures it.
            self._acl_device = int(torch.npu.current_device())
            torch.zeros(1, device=f"npu:{self._acl_device}")

        init_opts, auto_lcr_injected = _prepare_hixl_options(hixl_options, comm_mode=comm_mode)
        self.engine, self.port, self.endpoint, ret, effective_opts = self._init_with_native_host_roce(
            init_opts, auto_port=auto_port, explicit_port=explicit_port
        )
        self._host_roce_ips = _host_roce_ips_from_options(effective_opts)
        self._host_roce_only = _is_host_roce_only_options(effective_opts)
        if ret != hixl.SUCCESS and auto_lcr_injected and _is_auto_lcr_fallback_ret(ret):
            lcr_key = getattr(hixl, "OPTION_LOCAL_COMM_RES", "LocalCommRes")
            nic_name, roce_ip = _select_npu_roce_nic_and_ip()
            chosen_ip = roce_ip or self.host
            fallback_opts = dict(init_opts)
            fallback_opts[lcr_key] = _host_roce_local_comm_res(chosen_ip)
            failed_endpoint = self.endpoint
            logger.warning(
                "HIXL initialize(%s) with auto LocalCommRes failed (code=%s); retrying with Host RoCE "
                "(nic=%s, comm_id=%s)",
                failed_endpoint,
                ret,
                nic_name or "fallback-host",
                chosen_ip,
            )
            fallback_engine, fb_port, fb_endpoint, retry_ret, fb_effective_opts = self._init_with_native_host_roce(
                fallback_opts, auto_port=auto_port, explicit_port=explicit_port
            )
            if retry_ret != hixl.SUCCESS:
                raise RuntimeError(
                    f"HIXL initialize({failed_endpoint}, {init_opts}) failed: code={ret}; "
                    f"Host RoCE fallback ({fb_endpoint}, {fb_effective_opts}) also failed: code={retry_ret}"
                )
            self.engine, self.port, self.endpoint = fallback_engine, fb_port, fb_endpoint
            self._host_roce_ips = _host_roce_ips_from_options(fb_effective_opts)
            self._host_roce_only = True
        elif ret != hixl.SUCCESS:
            raise RuntimeError(f"HIXL initialize({self.endpoint}, {effective_opts}) failed: code={ret}")

        self.mems: list[_HixlMem] = []
        # Lock order: ``_peer_lock(peer)`` / ``_ipc_export_lock`` before ``_state_lock``.
        self._state_lock = threading.Lock()
        self._ipc_export_lock = threading.Lock()
        self._peer_locks: dict[str, threading.Lock] = {}
        self._known_peers: dict[str, _PeerRegistration] = {}
        self._connected: dict[str, _PeerRegistration] = {}
        self._active_handles: set[int] = set()
        self._orphan_handles: set[int] = set()
        self._handle_peers: dict[int, tuple[str, _PeerRegistration]] = {}
        self._reaped_results: dict[int, tuple[str, Any]] = {}
        self._pending_ipc: set[_PendingIpc] = set()
        self._ipc_server: Optional[_NpuIpcServer] = None
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._closed = False

    def _init_with_native_host_roce(
        self,
        init_opts: dict[str, str],
        *,
        auto_port: bool,
        explicit_port: int,
    ) -> tuple[Any, int, str, int, dict[str, str]]:
        """Initialize HIXL with native HostRoceChannel when eligible, falling back on older CANN."""
        native_opts, native_injected = _inject_native_host_roce_config(init_opts)
        engine, port, endpoint, ret = self._init_with_auto_port_retry(
            native_opts, auto_port=auto_port, explicit_port=explicit_port
        )
        if ret != hixl.SUCCESS and native_injected and _is_param_invalid(ret):
            logger.warning(
                "HIXL initialize(%s) rejected native HostRoce GlobalResourceConfig (code=%s); "
                "retrying without auto-injected roce_config",
                endpoint,
                ret,
            )
            engine, port, endpoint, ret = self._init_with_auto_port_retry(
                init_opts, auto_port=auto_port, explicit_port=explicit_port
            )
            return engine, port, endpoint, ret, init_opts
        return engine, port, endpoint, ret, native_opts

    def _init_with_auto_port_retry(
        self,
        init_opts: dict[str, str],
        *,
        auto_port: bool,
        explicit_port: int,
    ) -> tuple[Any, int, str, int]:
        """Initialize ``hixl.Hixl``, retrying with a fresh ephemeral port on generic FAILED (503900) under auto_port."""
        max_attempts = _HIXL_AUTO_PORT_MAX_RETRIES if auto_port else 1
        engine = None
        port = explicit_port
        endpoint = ""
        ret = -1
        for attempt in range(max_attempts):
            port = _pick_free_port(self.host) if auto_port else explicit_port
            endpoint = _format_endpoint(self.host, port)
            engine = hixl.Hixl()
            ret = engine.initialize(endpoint, init_opts)
            if ret == hixl.SUCCESS or not (auto_port and _is_hixl_failed(ret)):
                break
            if attempt + 1 < max_attempts:
                delay = random.uniform(0.02, 0.05)
                logger.warning(
                    "HIXL initialize(%s) returned FAILED (code=%s, attempt %d/%d); "
                    "retrying with a new ephemeral port in %.0fms",
                    endpoint,
                    ret,
                    attempt + 1,
                    max_attempts,
                    delay * 1000,
                )
                time.sleep(delay)
        return engine, port, endpoint, ret

    # -- memory ------------------------------------------------------------------------------

    def register(self, tensor: torch.Tensor) -> _HixlMem:
        try:
            mem = _HixlMem(self.engine, tensor)
        except RuntimeError as exc:
            if tensor.device.type == "cpu":
                hint = self._host_memory_hint("host", remote=self.role == "target")
                if hint:
                    raise RuntimeError(f"{exc}{hint}") from exc
            elif self._host_roce_only:
                raise RuntimeError(
                    f"{exc} This HIXL engine is running in Host RoCE mode (placement='host'), which does not "
                    "support Device HBM registration; allocate host buffers via platform.alloc_pinned_host()."
                ) from exc
            raise
        if self.port > 0:
            self._bind_region(mem, self.endpoint)
        with self._state_lock:
            self.mems.append(mem)
        return mem

    def unregister(self, mem: _HixlMem) -> None:
        with self._state_lock:
            mem._unregistered = True
            if mem in self.mems:
                self.mems.remove(mem)
        if self._ipc_server is not None:
            # Wait for any in-flight on-demand _share_npu_() on this slab before deregistering.
            with self._ipc_export_lock:
                pass
        try:
            ret = self.engine.deregister_mem(mem.handle)
            if ret != hixl.SUCCESS:
                logger.warning("HIXL deregister_mem(%s) returned code=%s, continuing", mem.handle, ret)
        except Exception as e:
            logger.warning("HIXL deregister_mem failed, continuing: %s", e)
        mem._invalidate()

    # -- peers & link management -------------------------------------------------------------

    def _peer_lock(self, peer: str) -> threading.Lock:
        with self._state_lock:
            lock = self._peer_locks.get(peer)
            if lock is None:
                lock = threading.Lock()
                self._peer_locks[peer] = lock
            return lock

    def _get_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        with self._state_lock:
            if self._executor is None:
                acl_dev = self._acl_device

                def _init_worker() -> None:
                    if acl_dev is not None and hasattr(torch, "npu"):
                        torch.npu.set_device(acl_dev)

                max_workers = max(int(os.environ.get("VERL_P2P_HIXL_CONNECT_WORKERS", "16")), 1)
                self._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=max_workers, thread_name_prefix="verl-p2p-hixl", initializer=_init_worker
                )
            return self._executor

    def _disconnect_raw(self, peer: str) -> None:
        try:
            self.engine.disconnect(peer, timeout_in_millis=self.connect_timeout_ms)
        except Exception as e:
            logger.warning("HIXL disconnect(%s) failed, continuing: %s", peer, e)

    def _resolve_phy_dev_id(self, dev_id: int) -> Optional[int]:
        dev_idx = int(dev_id)
        if dev_idx not in self._phy_dev_ids:
            phy_id, _, _ = _resolve_npu_device_ids(dev_idx)
            self._phy_dev_ids[dev_idx] = phy_id
        return self._phy_dev_ids[dev_idx]

    def _export_ipc_for_addr(self, addr: int, nbytes: int) -> dict[str, Any]:
        """Export one fresh ``_share_npu_()`` descriptor on demand for a single importer open."""
        with self._ipc_export_lock:
            with self._state_lock:
                if self._closed:
                    return {"status": "error", "reason": "target engine is closed"}
                mem = next(
                    (
                        m
                        for m in self.mems
                        if not m._unregistered and m.kind == "device" and m.addr == addr and m.nbytes == nbytes
                    ),
                    None,
                )
            if mem is None:
                return {"status": "error", "reason": f"region addr={addr:#x} ({nbytes} bytes) is not registered"}
            try:
                if mem.tensor.device.type == "npu":
                    torch.npu.set_device(int(mem.dev_id))
                storage = mem.tensor.untyped_storage()
                share_fn = getattr(storage, "_share_npu_", None)
                if not callable(share_fn):
                    return {"status": "unsupported", "reason": "torch.UntypedStorage._share_npu_ is unavailable"}
                (
                    _src_dev,
                    handle,
                    storage_size_bytes,
                    storage_offset_bytes,
                    ref_counter_handle,
                    ref_counter_offset,
                    event_handle,
                    event_sync_required,
                ) = share_fn()
                if not handle or int(storage_size_bytes) <= 0:
                    return {"status": "error", "reason": "empty NPU IPC handle"}
                self._ipc_exported_any = True
                return {
                    "status": "ok",
                    "meta": {
                        "tensor_offset": int(mem.tensor.storage_offset() * mem.tensor.element_size()),
                        "handle_b64": base64.b64encode(bytes(handle)).decode("ascii"),
                        "storage_size_bytes": int(storage_size_bytes),
                        "storage_offset_bytes": int(storage_offset_bytes),
                        "ref_counter_handle_b64": base64.b64encode(bytes(ref_counter_handle)).decode("ascii"),
                        "ref_counter_offset": int(ref_counter_offset),
                        "event_handle_b64": base64.b64encode(bytes(event_handle)).decode("ascii"),
                        "event_sync_required": bool(event_sync_required),
                    },
                }
            except Exception as exc:  # noqa: BLE001
                return {"status": "error", "reason": str(exc)}

    def _ensure_ipc_server(self) -> Optional[str]:
        with self._state_lock:
            if self._closed:
                return None
            if self._ipc_server is None:
                self._ipc_server = _NpuIpcServer(self._instance_id, self._export_ipc_for_addr)
            return self._ipc_server.sock_spec

    def _release_peer_ipc(self, registration: Optional[_PeerRegistration]) -> None:
        if registration is None:
            return
        with self._state_lock:
            views = list(registration.ipc_views.values())
            registration.ipc_views.clear()
        views.clear()

    def connect_info(self) -> bytes:
        # Include a per-instance nonce so a restarted target reusing the same ip:port still
        # produces distinct connect_info bytes.
        payload: dict[str, Any] = {"endpoint": self.endpoint, "instance_id": self._instance_id}
        if self._host_roce_ips:
            payload["host_roce_ips"] = sorted(self._host_roce_ips)
        if self.role == "target" and self._same_npu_ipc and self._node_id is not None:
            with self._state_lock:
                dev_ids = {m.dev_id for m in self.mems if not m._unregistered and m.kind == "device"}
            if self._acl_device is not None:
                dev_ids.add(self._acl_device)
            phy_devs: dict[str, int] = {}
            for dev_id in sorted(dev_ids):
                phy_id = self._resolve_phy_dev_id(dev_id)
                if phy_id is not None:
                    phy_devs[str(int(dev_id))] = int(phy_id)
            if phy_devs:
                sock_spec = self._ensure_ipc_server()
                if sock_spec is not None:
                    payload["node_id"] = self._node_id
                    payload["pid"] = self._pid
                    payload["ipc_sock"] = sock_spec
                    payload["ipc_phy_devs"] = phy_devs
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")

    def add_peer(self, info: bytes) -> str:
        if not isinstance(info, bytes | bytearray):
            raise TypeError(f"HIXL connect_info must be bytes, got {type(info).__name__}")
        try:
            unpacked = json.loads(bytes(info).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("HIXL connect_info is not valid UTF-8 JSON") from exc
        if (
            not isinstance(unpacked, dict)
            or not isinstance(unpacked.get("endpoint"), str)
            or not unpacked["endpoint"]
            or not isinstance(unpacked.get("instance_id"), str)
        ):
            raise ValueError(
                "HIXL connect_info must be a JSON object with non-empty str 'endpoint' and str 'instance_id'"
            )
        peer, instance_id = unpacked["endpoint"], unpacked["instance_id"]
        raw_node_id = unpacked.get("node_id")
        if raw_node_id is not None and (not isinstance(raw_node_id, str) or not raw_node_id):
            raise ValueError("HIXL connect_info field 'node_id' must be a non-empty str when present")
        raw_pid = unpacked.get("pid")
        if raw_pid is not None and (type(raw_pid) is not int or raw_pid <= 0):
            raise ValueError("HIXL connect_info field 'pid' must be a positive int when present")
        raw_ipc_sock = unpacked.get("ipc_sock")
        if raw_ipc_sock is not None and (not isinstance(raw_ipc_sock, str) or not raw_ipc_sock):
            raise ValueError("HIXL connect_info field 'ipc_sock' must be a non-empty str when present")
        ipc_phy_devs = _parse_ipc_phy_devs(unpacked.get("ipc_phy_devs"))
        raw_roce_ips = unpacked.get("host_roce_ips")
        host_roce_ips: frozenset[str] = frozenset()
        if raw_roce_ips is not None:
            if not isinstance(raw_roce_ips, list) or not all(isinstance(x, str) and x.strip() for x in raw_roce_ips):
                raise ValueError("HIXL connect_info field 'host_roce_ips' must be a list of non-empty str")
            host_roce_ips = frozenset(x.strip().strip("[]") for x in raw_roce_ips)
        with self._peer_lock(peer):
            with self._state_lock:
                previous = self._known_peers.get(peer)
                if (
                    previous is not None
                    and previous.instance_id == instance_id
                    and previous.ipc_sock == raw_ipc_sock
                    and previous.ipc_phy_devs == ipc_phy_devs
                    and previous.host_roce_ips == host_roce_ips
                ):
                    return peer
                self._known_peers[peer] = _PeerRegistration(
                    instance_id=instance_id,
                    node_id=raw_node_id,
                    pid=raw_pid,
                    ipc_sock=raw_ipc_sock,
                    ipc_phy_devs=ipc_phy_devs,
                    host_roce_ips=host_roce_ips,
                )
                had_stale_link = previous is not None and self._connected.pop(peer, None) is not None
            self._release_peer_ipc(previous)
            if had_stale_link and not self._closed:
                self._disconnect_raw(peer)
        return peer

    def invalidate_peer(self, peer: str) -> None:
        with self._peer_lock(peer):
            with self._state_lock:
                previous = self._known_peers.pop(peer, None)
                had_link = self._connected.pop(peer, None) is not None
            self._release_peer_ipc(previous)
            if had_link and not self._closed:
                self._disconnect_raw(peer)

    def _invalidate_registration(self, peer: str, registration: _PeerRegistration) -> None:
        with self._peer_lock(peer):
            with self._state_lock:
                removed = self._known_peers.get(peer) is registration
                if removed:
                    del self._known_peers[peer]
                should_disconnect = self._connected.get(peer) is registration
                if should_disconnect:
                    del self._connected[peer]
            if removed:
                self._release_peer_ipc(registration)
            if should_disconnect and not self._closed:
                self._disconnect_raw(peer)

    async def _invalidate_registration_async(self, peer: str, registration: _PeerRegistration) -> None:
        with self._state_lock:
            still_current = self._known_peers.get(peer) is registration or self._connected.get(peer) is registration
        if not still_current:
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._get_executor(), self._invalidate_registration, peer, registration)

    def _host_memory_hint(self, kind: str, *, remote: bool = True) -> str:
        if kind != "host" or self.device != "npu" or os.getenv("HCCL_INTRA_ROCE_ENABLE") == "1":
            return ""

        from verl.utils.distributed.device import AscendHardwareVersion, get_npu_hardware_version

        generation = get_npu_hardware_version()
        if remote and generation in (AscendHardwareVersion.A2, AscendHardwareVersion.A3):
            fabric_hint = (
                ", or enable FabricMem via hixl_options={'EnableUseFabricMem': '1'} on A3 supernodes"
                if generation == AscendHardwareVersion.A3
                else ""
            )
            return (
                " If the peer uses intra-node HCCS, use a remote device buffer via "
                "platform.alloc_p2p_device(), enable HCCL_INTRA_ROCE_ENABLE=1 "
                "(with HCCL_INTRA_PCIE_ENABLE=0 if required by HCCL) on both endpoints "
                f"with a reachable RoCE link{fabric_hint}."
            )
        if not remote and generation == AscendHardwareVersion.A2:
            return (
                " If the peer uses intra-node HCCS on A2, use a local device buffer via "
                "platform.alloc_p2p_device() or enable HCCL_INTRA_ROCE_ENABLE=1 "
                "(with HCCL_INTRA_PCIE_ENABLE=0 if required by HCCL) on both endpoints "
                "with a reachable RoCE link."
            )
        return ""

    def _transfer_hint(self, region: RemoteRegion, mem: _HixlMem) -> str:
        return self._host_memory_hint(region.kind) or self._host_memory_hint(mem.kind, remote=False)

    def _ensure_connected(self, region: RemoteRegion, registration: _PeerRegistration) -> None:
        peer = region.peer
        with self._peer_lock(peer):
            with self._state_lock:
                if self._known_peers.get(peer) is not registration:
                    raise RuntimeError(f"HIXL: registration for peer {peer} changed; obtain a fresh remote region")
                if self._connected.get(peer) is registration:
                    return
                stale = self._connected.pop(peer, None)
            if stale is not None and not self._closed:
                self._disconnect_raw(peer)
            host_part, _, port_part = peer.rpartition(":")
            if not host_part or not port_part.isdigit() or int(port_part) <= 0:
                raise RuntimeError(f"HIXL peer {peer!r} has no listening port; build the target with role='target'")
            ret = self.engine.connect(peer, timeout_in_millis=self.connect_timeout_ms)
            already = getattr(hixl, "ALREADY_CONNECTED", None)
            if ret != hixl.SUCCESS and (already is None or ret != already):
                # HixlCSClient::Connect prefetches and imports remote memory (ExportMem/ImportMem),
                # so remote MEM_HOST under intra-node HCCS can fail at connect() time.
                raise RuntimeError(f"HIXL connect({peer}) failed: code={ret}{self._host_memory_hint(region.kind)}")
            with self._state_lock:
                if self._known_peers.get(peer) is registration and not self._closed:
                    self._connected[peer] = registration
                    logger.info(
                        "HIXL: connected to peer %s (mode=%s, local_roce=%s, peer_roce=%s)",
                        peer,
                        "host_roce" if self._host_roce_only else "ub",
                        sorted(self._host_roce_ips),
                        sorted(registration.host_roce_ips),
                    )
                    return
            if not self._closed:
                self._disconnect_raw(peer)
            raise RuntimeError(f"HIXL: registration for peer {peer} changed; obtain a fresh remote region")

    async def _ensure_connected_async(self, region: RemoteRegion, registration: _PeerRegistration) -> None:
        peer = region.peer
        with self._state_lock:
            if self._connected.get(peer) is registration:
                return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._get_executor(), self._ensure_connected, region, registration)

    def warmup_peers(self, regions: Sequence[RemoteRegion]) -> None:
        """Pre-establish HIXL links to non-IPC remote ``regions`` in parallel on the worker pool."""
        candidates: list[tuple[RemoteRegion, _PeerRegistration]] = []
        seen: set[str] = set()
        with self._state_lock:
            for region in regions:
                peer = region.peer
                if peer in seen:
                    continue
                seen.add(peer)
                reg = self._known_peers.get(peer)
                if reg is None or self._connected.get(peer) is reg:
                    continue
                candidates.append((region, reg))
        # Skip peers eligible for same-physical-NPU IPC so we never open same-EID UB loopback links.
        to_connect = [(region, reg) for region, reg in candidates if self._same_npu_ipc_phy(region, reg) is None]
        if not to_connect:
            return
        executor = self._get_executor()
        futs = [executor.submit(self._ensure_connected, region, reg) for region, reg in to_connect]
        for fut in futs:
            fut.result()

    # -- orphan drain & transfer -------------------------------------------------------------

    def _reap_orphans(self, include_active: bool = False) -> None:
        candidates = set(self._orphan_handles)
        if include_active:
            candidates |= self._active_handles
        if not candidates or self._closed:
            return
        param_invalid = getattr(hixl, "PARAM_INVALID", None)
        for handle in list(candidates):
            was_active = handle in self._active_handles
            try:
                ret, st = self.engine.get_transfer_status(handle)
            except Exception as exc:
                if was_active:
                    self._reaped_results[handle] = ("EXCEPTION", str(exc))
                self._orphan_handles.discard(handle)
                self._active_handles.discard(handle)
                self._handle_peers.pop(handle, None)
                continue
            if param_invalid is not None and ret == param_invalid:
                if was_active:
                    self._reaped_results[handle] = ("PARAM_INVALID", ret)
                self._orphan_handles.discard(handle)
                self._active_handles.discard(handle)
                self._handle_peers.pop(handle, None)
            elif ret != hixl.SUCCESS:
                if was_active:
                    self._reaped_results[handle] = ("RET_ERROR", ret)
                self._orphan_handles.discard(handle)
                self._active_handles.discard(handle)
                self._handle_peers.pop(handle, None)
            else:
                name = _status_name(st)
                if name != "WAITING":
                    if was_active:
                        self._reaped_results[handle] = ("STATUS", name)
                    self._orphan_handles.discard(handle)
                    self._active_handles.discard(handle)
                    self._handle_peers.pop(handle, None)

    async def _drain_orphan(self, handle: int) -> None:
        if self.orphan_drain_timeout <= 0:
            return
        param_invalid = getattr(hixl, "PARAM_INVALID", None)
        end = time.monotonic() + self.orphan_drain_timeout
        while time.monotonic() < end:
            try:
                ret, st = self.engine.get_transfer_status(handle)
            except Exception:
                self._orphan_handles.discard(handle)
                self._handle_peers.pop(handle, None)
                return
            if (param_invalid is not None and ret == param_invalid) or ret != hixl.SUCCESS:
                self._orphan_handles.discard(handle)
                self._handle_peers.pop(handle, None)
                return
            if _status_name(st) != "WAITING":
                self._orphan_handles.discard(handle)
                self._handle_peers.pop(handle, None)
                return
            await asyncio.sleep(0.001)

    def _reap_pending_ipc(self) -> None:
        with self._state_lock:
            pending = list(self._pending_ipc)
        if not pending:
            return
        done: list[_PendingIpc] = []
        for item in pending:
            try:
                if item.event.query():
                    done.append(item)
            except Exception:  # noqa: BLE001
                done.append(item)
        if done:
            with self._state_lock:
                for item in done:
                    self._pending_ipc.discard(item)

    def quiesce(self, timeout: float = 60.0) -> None:
        """Wait for cancelled/abandoned HIXL or IPC transfers to complete before reusing buffers."""
        self._reap_orphans(include_active=True)
        self._reap_pending_ipc()
        if not self._orphan_handles and not self._active_handles and not self._pending_ipc:
            return
        # Cancelled siblings bypass the per-transfer timeout path that disconnects the peer;
        # tear down the stalled registration so HIXL aborts WAITING handles instead of hanging.
        for handle in list(self._orphan_handles | self._active_handles):
            info = self._handle_peers.get(handle)
            if info is not None:
                self._invalidate_registration(*info)
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            self._reap_orphans(include_active=True)
            self._reap_pending_ipc()
            if not self._orphan_handles and not self._active_handles and not self._pending_ipc:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                n_hixl = len(self._orphan_handles | self._active_handles)
                n_ipc = len(self._pending_ipc)
                raise RuntimeError(
                    f"HIXL transfers still running after {timeout}s ({n_hixl} handle(s), {n_ipc} IPC event(s))"
                )
            time.sleep(min(0.001, remaining))

    def _open_ipc_view_locked(
        self,
        local_dev_id: int,
        local_phy: Optional[int],
        remote_phy: int,
        region: RemoteRegion,
        registration: _PeerRegistration,
    ) -> Optional[torch.Tensor]:
        peer = region.peer
        with self._peer_lock(peer):
            with self._state_lock:
                if self._known_peers.get(peer) is not registration or self._closed:
                    raise RuntimeError(f"HIXL: registration for peer {peer} changed; obtain a fresh remote region")
                cached = registration.ipc_views.get(region.addr)
                if cached is not None:
                    return cached
            assert registration.ipc_sock is not None
            timeout = min(self.connect_timeout_ms / 1000.0, _IPC_HANDSHAKE_MAX_TIMEOUT_S)
            meta = _request_ipc_descriptor(
                registration.ipc_sock,
                registration.instance_id,
                region.addr,
                region.nbytes,
                timeout=timeout,
            )
            if meta is None:
                return None
            prev_dev: Optional[int] = None
            switched_dev = False
            if hasattr(torch, "npu") and torch.npu.is_available():
                prev_dev = int(torch.npu.current_device())
                if prev_dev != int(local_dev_id):
                    torch.npu.set_device(int(local_dev_id))
                    switched_dev = True
            try:
                view = _open_npu_ipc_view(meta, local_dev_id)
                if meta.event_sync_required and view.device.type == "npu":
                    # Satisfy importer readiness once before publishing so any stream can reuse ``view``.
                    torch.npu.current_stream(view.device).synchronize()
            finally:
                if switched_dev and prev_dev is not None:
                    torch.npu.set_device(prev_dev)
            with self._state_lock:
                if self._known_peers.get(peer) is registration and not self._closed:
                    registration.ipc_views[region.addr] = view
                    if local_phy == remote_phy:
                        logger.info(
                            "HIXL: cached same-physical-NPU (phy=%d) IPC view for peer %s addr=%#x (%d bytes)",
                            remote_phy,
                            peer,
                            region.addr,
                            meta.nbytes,
                        )
                    else:
                        logger.info(
                            "HIXL: cached intra-UB-domain (local_phy=%s -> remote_phy=%d) IPC view for peer %s "
                            "addr=%#x (%d bytes)",
                            local_phy,
                            remote_phy,
                            peer,
                            region.addr,
                            meta.nbytes,
                        )
                    return view
        # Registration changed concurrently; drop local reference so ref-counter decrements cleanly.
        del view
        raise RuntimeError(f"HIXL: registration for peer {peer} changed; obtain a fresh remote region")

    def _open_ipc_view_sync(
        self,
        local_dev_id: int,
        local_phy: Optional[int],
        remote_phy: int,
        region: RemoteRegion,
        registration: _PeerRegistration,
    ) -> Optional[torch.Tensor]:
        try:
            return self._open_ipc_view_locked(local_dev_id, local_phy, remote_phy, region, registration)
        except Exception as exc:
            self._invalidate_registration(region.peer, registration)
            raise RuntimeError(
                f"HIXL same-NPU IPC open for {region.peer} (local_phy={local_phy}, remote_phy={remote_phy}, "
                f"addr={region.addr:#x}) failed: {exc}"
            ) from exc

    def _same_npu_ipc_phy(
        self,
        region: RemoteRegion,
        registration: _PeerRegistration,
        *,
        local_dev_id: Optional[int] = None,
        mem_kind: Optional[str] = None,
    ) -> Optional[int]:
        """Return the remote physical NPU id when ``region`` is eligible for local NPU IPC.

        Covers:
          1. Same physical NPU across processes on the same node (all topologies, including Host RoCE).
          2. Host-RoCE-only intra-node UB-domain peers: two different NPUs on the same node that
             are connected within the same UB domain per ``npu-smi info -t topo`` (``UB`` or
             ``UB_SW#``), avoiding same-NIC loopback and using UB bandwidth while keeping
             non-UB intra-node pairs (``PHB``/``SYS``) and cross-node pairs on Host RoCE.
        """
        if not self._same_npu_ipc or region.kind != "device":
            return None
        if mem_kind is not None and mem_kind != "device":
            return None
        if (
            self._node_id is None
            or registration.ipc_sock is None
            or registration.node_id != self._node_id
            or registration.pid is None
            or registration.pid == self._pid
        ):
            return None
        remote_phy = registration.ipc_phy_devs.get(region.dev_id)
        if remote_phy is None:
            return None

        local_phys: list[int] = []
        if local_dev_id is not None:
            lp = self._resolve_phy_dev_id(local_dev_id)
            if lp is not None:
                local_phys.append(lp)
        else:
            with self._state_lock:
                local_devs = {m.dev_id for m in self.mems if m.kind == "device" and not m._unregistered}
            if not local_devs and self._acl_device is not None and self.device == "npu":
                local_devs = {self._acl_device}
            for dev_id in local_devs:
                lp = self._resolve_phy_dev_id(dev_id)
                if lp is not None:
                    local_phys.append(lp)

        if remote_phy in local_phys:
            return remote_phy

        # Cross-NPU same-node IPC: in Host-RoCE-only mode, route intra-node UB-domain peers
        # (UB / UB_SW# per `npu-smi info -t topo`) over local NPU IPC, keeping non-UB intra-node
        # pairs (PHB/SYS) and cross-node pairs on HIXL Host RoCE.
        if self._host_roce_only and local_phys:
            ub_peers = _npu_smi_topo_ub_peers()
            if any(remote_phy in ub_peers.get(lp, ()) for lp in local_phys):
                return remote_phy
        return None

    async def _maybe_get_same_npu_ipc_view(
        self,
        mem: _HixlMem,
        region: RemoteRegion,
        registration: _PeerRegistration,
    ) -> Optional[torch.Tensor]:
        """Return a cached NPU IPC view when ``region`` is eligible for local NPU IPC.

        CANN HIXL ``UB_D2D`` (``ub_ctp``) does not special-case same-physical-NPU cross-process
        transfers (colocated trainer rank ``i`` <-> rollout worker ``i``), routing them through
        same-EID UB loopback which can fail/hang depending on CANN/driver/topology and caps
        bandwidth at the external UB port. Under Host-RoCE-only mode, same-NIC loopback across
        two UB-connected NPUs sharing one RoCE IP similarly stalls; those pairs also route over
        ``torch_npu`` UB P2P IPC (opened on the importer's own ``mem.dev_id`` without initializing
        remote ACL device contexts) while cross-NIC and PCIe-separated pairs stay on HIXL Host RoCE.
        """
        remote_phy = self._same_npu_ipc_phy(region, registration, local_dev_id=mem.dev_id, mem_kind=mem.kind)
        if remote_phy is None:
            return None

        with self._state_lock:
            cached = registration.ipc_views.get(region.addr)
            if cached is not None:
                return cached

        local_phy = self._resolve_phy_dev_id(mem.dev_id)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._get_executor(), self._open_ipc_view_sync, mem.dev_id, local_phy, remote_phy, region, registration
        )

    async def _ipc_xfer_ranges(
        self,
        op: Literal["READ", "WRITE"],
        mem: _HixlMem,
        region: RemoteRegion,
        registration: _PeerRegistration,
        remote_u8: torch.Tensor,
        ranges: Sequence[tuple[int, int, int]],
    ) -> None:
        merged = _coalesce_ranges(ranges)
        if not merged:
            return
        local_u8 = mem.tensor.view(-1).view(torch.uint8)
        submitted = False
        try:
            if op == "READ":
                for lo, ro, n in merged:
                    local_u8[lo : lo + n].copy_(remote_u8[ro : ro + n], non_blocking=True)
                    submitted = True
            else:
                for lo, ro, n in merged:
                    remote_u8[ro : ro + n].copy_(local_u8[lo : lo + n], non_blocking=True)
                    submitted = True
        except Exception as exc:
            if submitted:
                try:
                    event = _record_ipc_event(local_u8)
                    if event is not None:
                        with self._state_lock:
                            self._pending_ipc.add(_PendingIpc(event=event, local=local_u8, remote=remote_u8))
                except Exception:  # noqa: BLE001
                    if local_u8.device.type == "npu":
                        torch.npu.current_stream(local_u8.device).synchronize()
            await self._invalidate_registration_async(region.peer, registration)
            raise RuntimeError(f"HIXL same-NPU IPC {op} against {region.peer} failed: {exc}") from exc

        try:
            event = _record_ipc_event(local_u8)
        except Exception as exc:
            if local_u8.device.type == "npu":
                torch.npu.current_stream(local_u8.device).synchronize()
            await self._invalidate_registration_async(region.peer, registration)
            raise RuntimeError(f"HIXL same-NPU IPC {op} against {region.peer} failed: {exc}") from exc

        if event is None:
            return

        pending = _PendingIpc(event=event, local=local_u8, remote=remote_u8)
        with self._state_lock:
            self._pending_ipc.add(pending)

        start = time.monotonic()
        deadline = start + self.xfer_timeout if self.xfer_timeout > 0 else None
        while True:
            try:
                ready = pending.event.query()
            except Exception as exc:
                with self._state_lock:
                    self._pending_ipc.discard(pending)
                await self._invalidate_registration_async(region.peer, registration)
                raise RuntimeError(f"HIXL same-NPU IPC {op} against {region.peer} failed: {exc}") from exc
            if ready:
                with self._state_lock:
                    self._pending_ipc.discard(pending)
                return
            now = time.monotonic()
            if deadline is not None and now > deadline:
                # Retain ``pending`` so quiesce() / close() drains it before buffers are freed.
                raise TimeoutError(
                    f"HIXL same-NPU IPC {op} against {region.peer} took longer than {self.xfer_timeout}s"
                )
            await asyncio.sleep(0.0 if (now - start) < _FAST_POLL_WINDOW_S else 0.0005)

    async def _xfer_ranges(
        self,
        op: Literal["READ", "WRITE"],
        mem: _HixlMem,
        region: RemoteRegion,
        ranges: Sequence[tuple[int, int, int]],
    ) -> None:
        if mem._unregistered:
            raise RuntimeError("local MemHandle has been unregistered")
        valid_ranges: list[tuple[int, int, int]] = []
        for local, remote, nbytes in ranges:
            if local < 0 or remote < 0 or nbytes < 0:
                raise ValueError(f"P2P range must be non-negative, got {(local, remote, nbytes)}")
            if local + nbytes > mem.nbytes:
                raise ValueError(f"local range [{local}, {local + nbytes}) exceeds MemHandle size {mem.nbytes}")
            if remote + nbytes > region.nbytes:
                raise ValueError(
                    f"remote range [{remote}, {remote + nbytes}) exceeds RemoteRegion size {region.nbytes}"
                )
            if nbytes > 0:
                valid_ranges.append((local, remote, nbytes))
        if not valid_ranges:
            return
        peer = region.peer
        with self._state_lock:
            registration = self._known_peers.get(peer)
        if registration is None:
            raise RuntimeError(f"HIXL: peer {peer} is unknown; add_peer() before transferring")

        ipc_view = await self._maybe_get_same_npu_ipc_view(mem, region, registration)
        if ipc_view is not None:
            await self._ipc_xfer_ranges(op, mem, region, registration, ipc_view, valid_ranges)
            return

        split_ranges = self.split(valid_ranges)
        self._reap_orphans()
        hixl_op = hixl.TransferOp.READ if op == "READ" else hixl.TransferOp.WRITE
        descs = [
            hixl.TransferOpDesc(local_addr=mem.addr + lo, remote_addr=region.addr + ro, len=n)
            for lo, ro, n in split_ranges
        ]

        await self._ensure_connected_async(region, registration)
        start = time.monotonic()
        deadline = start + self.xfer_timeout if self.xfer_timeout > 0 else None
        ret, req = self.engine.transfer_async(peer, hixl_op, descs)
        if ret != hixl.SUCCESS:
            await self._invalidate_registration_async(peer, registration)
            raise RuntimeError(
                f"HIXL transfer_async {op} against {peer} failed: code={ret}{self._transfer_hint(region, mem)}"
            )

        self._active_handles.add(req)
        self._handle_peers[req] = (peer, registration)
        terminal = False
        param_invalid = getattr(hixl, "PARAM_INVALID", None)
        try:
            while True:
                if req not in self._active_handles:
                    # Already drained by a synchronous quiesce() / close().
                    terminal = True
                    outcome = self._reaped_results.pop(req, None)
                    if outcome == ("STATUS", "COMPLETED"):
                        return
                    await self._invalidate_registration_async(peer, registration)
                    if outcome is None:
                        raise RuntimeError(f"HIXL {op} against {peer} was aborted before COMPLETED")
                    kind, detail = outcome
                    if kind == "STATUS":
                        if detail == "TIMEOUT":
                            raise TimeoutError(f"HIXL {op} against {peer} reported status=TIMEOUT")
                        if detail in _TERMINAL_FAIL:
                            raise RuntimeError(
                                f"HIXL {op} against {peer} failed: status={detail}{self._transfer_hint(region, mem)}"
                            )
                        raise RuntimeError(f"HIXL {op} against {peer} returned unexpected status={detail!r}")
                    if kind == "PARAM_INVALID":
                        raise RuntimeError(f"HIXL transfer record for {peer} disappeared before COMPLETED")
                    if kind == "RET_ERROR":
                        raise RuntimeError(f"HIXL get_transfer_status({peer}) failed: code={detail}")
                    raise RuntimeError(f"HIXL get_transfer_status({peer}) raised: {detail}")
                ret, st = self.engine.get_transfer_status(req)
                if param_invalid is not None and ret == param_invalid:
                    terminal = True
                    await self._invalidate_registration_async(peer, registration)
                    raise RuntimeError(f"HIXL transfer record for {peer} disappeared before COMPLETED")
                if ret != hixl.SUCCESS:
                    terminal = True
                    await self._invalidate_registration_async(peer, registration)
                    raise RuntimeError(f"HIXL get_transfer_status({peer}) failed: code={ret}")

                name = _status_name(st)
                if name == "COMPLETED":
                    terminal = True
                    return
                if name in _TERMINAL_FAIL:
                    terminal = True
                    await self._invalidate_registration_async(peer, registration)
                    if name == "TIMEOUT":
                        raise TimeoutError(f"HIXL {op} against {peer} reported status=TIMEOUT")
                    raise RuntimeError(
                        f"HIXL {op} against {peer} failed: status={name}{self._transfer_hint(region, mem)}"
                    )
                if name != "WAITING":
                    terminal = True
                    await self._invalidate_registration_async(peer, registration)
                    raise RuntimeError(f"HIXL {op} against {peer} returned unexpected status={name!r}")

                now = time.monotonic()
                if deadline is not None and now > deadline:
                    self._active_handles.discard(req)
                    self._orphan_handles.add(req)
                    terminal = True
                    await self._invalidate_registration_async(peer, registration)
                    await self._drain_orphan(req)
                    raise TimeoutError(f"HIXL {op} against {peer} took longer than {self.xfer_timeout}s")
                await asyncio.sleep(0.0 if (now - start) < _FAST_POLL_WINDOW_S else 0.0005)
        finally:
            self._active_handles.discard(req)
            self._reaped_results.pop(req, None)
            if not terminal:
                self._orphan_handles.add(req)
            else:
                self._handle_peers.pop(req, None)

    async def read_ranges(self, mem: _HixlMem, region: RemoteRegion, ranges: Sequence[ReadRange]) -> None:
        await self._xfer_ranges("READ", mem, region, ranges)

    async def write_ranges(self, mem: _HixlMem, region: RemoteRegion, ranges: Sequence[WriteRange]) -> None:
        await self._xfer_ranges("WRITE", mem, region, ranges)

    def close(self) -> None:
        """Deregister all buffers, disconnect peers, and finalize the HIXL engine.

        Waits for any in-flight offloaded ``connect``/``disconnect`` calls on the worker pool
        before tearing down registrations (may block up to ``connect_timeout``), then drains any
        tracked transfers before deregistering buffers. If a transfer still remains ``WAITING``
        after draining, raises :class:`RuntimeError` and keeps buffer registrations intact so
        in-flight DMA cannot touch freed memory.
        """
        if self._closed:
            return
        if self._ipc_server is not None:
            self._ipc_server.close()
            self._ipc_server = None
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        if self._orphan_handles or self._active_handles or self._pending_ipc:
            self.quiesce(timeout=self.orphan_drain_timeout)
        with self._state_lock:
            connected_peers = list(self._connected)
            registrations = list(self._known_peers.values())
            self._connected.clear()
            self._known_peers.clear()
        for reg in registrations:
            self._release_peer_ipc(reg)
        for peer in connected_peers:
            self._disconnect_raw(peer)
        for mem in list(self.mems):
            self.unregister(mem)
        if self._ipc_exported_any:
            _ipc_collect_npu()
            self._ipc_exported_any = False
        self._closed = True
        try:
            self.engine.finalize()
        except Exception as e:
            logger.warning("HIXL finalize(%s) failed, continuing: %s", self.endpoint, e)
