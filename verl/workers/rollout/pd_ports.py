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
"""Worker-local port reservations for PD replicas (vLLM and SGLang).

The sockets are held by a worker actor on the node where the port is used, not
by the manager that launches the servers, which may run elsewhere.
"""

import socket

from verl.utils.distributed.net_utils import get_free_port, is_valid_ipv6_address


def release_pd_ports(worker, reservation_id: str) -> None:
    reservations = getattr(worker, "_verl_pd_port_reservations", {})
    for sock in reservations.pop(reservation_id, []):
        sock.close()


def reserve_bootstrap_port(worker, reservation_id: str, address: str) -> int:
    """Reserve one port on this worker's node for a PD bootstrap server.

    The socket stays open in this worker until :func:`release_pd_ports` is
    called for ``reservation_id``, which should happen once the server has
    bound the port.
    """
    [port], _ = reserve_pd_ports(
        worker, reservation_id, address, contiguous=False, prefill_widths=[1], decode_widths=[]
    )
    return port


def reserve_pd_ports(worker, reservation_id, address, contiguous, prefill_widths, decode_widths):
    """Return only port numbers to the manager. Socket handles belong to this worker."""
    sockets = []

    def reserve_engines(widths):
        ports = []
        for width in widths:
            if contiguous:
                base, held = _reserve_port_range(address, width)
                sockets.extend(held)
            else:
                base, sock = get_free_port(address, with_alive_sock=True)
                sockets.append(sock)
            ports.append(base)
        return ports

    try:
        prefill_ports = reserve_engines(prefill_widths)
        decode_ports = reserve_engines(decode_widths)
        if not contiguous:
            # GPU reservations stay live until the manager finishes launching the engines.
            if not hasattr(worker, "_verl_pd_port_reservations"):
                worker._verl_pd_port_reservations = {}
            worker._verl_pd_port_reservations[reservation_id] = sockets
            sockets = []
        return prefill_ports, decode_ports
    finally:
        # Ascend needs its ranges free to bind at launch. Also close partial allocations on failure.
        for sock in sockets:
            sock.close()


def _reserve_port_range(address: str, count: int) -> tuple[int, list[socket.socket]]:
    """Reserve ``count`` consecutive TCP ports on ``address``.

    Mooncake builds its per-rank handshake endpoints as ``base + rank``.
    Reserving only the base port lets two independently selected engines
    claim overlapping ranges and makes PD startup intermittent.
    """
    if count < 1:
        raise ValueError(f"port range count must be positive, got {count}")
    family = socket.AF_INET6 if is_valid_ipv6_address(address) else socket.AF_INET
    last_error: OSError | None = None
    for _ in range(128):
        probe = socket.socket(family=family, type=socket.SOCK_STREAM)
        socks = [probe]
        try:
            probe.bind((address, 0))
            base = probe.getsockname()[1]
            if base + count - 1 > 65535:
                probe.close()
                continue
            for port in range(base + 1, base + count):
                sock = socket.socket(family=family, type=socket.SOCK_STREAM)
                socks.append(sock)
                sock.bind((address, port))
            return base, socks
        except OSError as exc:
            last_error = exc
            for sock in socks:
                sock.close()
    raise RuntimeError(f"failed to reserve {count} consecutive TCP ports on {address}: {last_error}")
