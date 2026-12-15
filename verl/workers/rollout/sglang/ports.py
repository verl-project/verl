# Copyright 2026 Individual Contributor: Seren-hao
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
"""Reserve a common SGLang TCP port block before starting any engine.

Reservations are released at the launch barrier: SGLang owns its sockets and
cannot inherit these descriptors. This narrows, but cannot eliminate, the
release-to-bind race with unrelated processes.
"""

import asyncio
import os
import random
import socket


def _bind_addresses():
    # Match SGLang's AI_ADDRCONFIG wildcard checks; do not require disabled IPv6.
    try:
        infos = socket.getaddrinfo(
            None, 0, socket.AF_UNSPEC, socket.SOCK_STREAM, 0, socket.AI_ADDRCONFIG | socket.AI_PASSIVE
        )
    except socket.gaierror:
        return [(socket.AF_INET, "0.0.0.0")]
    return list(dict.fromkeys((family, address[0]) for family, _, _, _, address in infos))


class PortBlockReservation:
    """Exclusively bind a complete block, rolling back partial reservations."""

    def __init__(self, port: int, count: int):
        if count < 1 or port < 1 or port + count - 1 > 65535:
            raise ValueError(f"Invalid TCP port block: {port=}, {count=}")
        self.port = port
        self.sockets = []
        try:
            addresses = _bind_addresses()
            for number in range(port, port + count):
                # SGLang checks wildcard IPv4/IPv6 binds, not just the data IP.
                for family, address in addresses:
                    sock = socket.socket(family, socket.SOCK_STREAM)
                    self.sockets.append(sock)
                    if family == socket.AF_INET6:
                        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                    # No SO_REUSEADDR: another reserver must not get the same block.
                    sock.bind((address, number))
        except BaseException:
            self.close()
            raise

    def close(self):
        """Release all sockets; safe to call after a partial failure or twice."""
        for sock in self.sockets:
            sock.close()
        self.sockets.clear()


def candidate_port(count: int) -> int:
    """Choose a bounded candidate range configurable for the deployment."""
    value = os.environ.get("VERL_SGLANG_PORT_RANGE", "15000:19999")
    try:
        low, high = map(int, value.split(":"))
    except ValueError as error:
        raise ValueError("VERL_SGLANG_PORT_RANGE must be LOW:HIGH") from error
    if count < 1 or low < 1024 or high > 65535 or high - low + 1 < count:
        raise ValueError(f"Invalid VERL_SGLANG_PORT_RANGE={value!r} for {count} ports")
    return random.SystemRandom().randint(low, high - count + 1)


async def _wait_all(calls):
    # Ray actor methods can finish after the caller is cancelled. Drain their
    # results before cleanup so a late reservation cannot leak sockets.
    pending = asyncio.gather(*calls, return_exceptions=True)
    try:
        results = await asyncio.shield(pending)
    except asyncio.CancelledError:
        # Further cancellation requests must not interrupt reservation cleanup ordering.
        while not pending.done():
            try:
                await asyncio.shield(pending)
            except asyncio.CancelledError:
                continue
        raise
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results


async def release_server_ports(servers):
    """Wait for every release RPC, even if one actor fails."""
    await _wait_all([server.release_ports.remote() for server in servers])


async def reserve_server_ports(servers, attempts=64):
    """Select one block on all replica nodes; never launch on partial success."""
    if not servers or attempts < 1:
        raise ValueError("Need at least one server and one allocation attempt")
    selected = False
    last_conflict = None
    try:
        for _ in range(attempts):
            [first] = await _wait_all([servers[0].reserve_ports.remote()])
            if not first["ok"]:
                last_conflict = first
                continue
            results = await _wait_all([server.reserve_ports.remote(first["port"]) for server in servers[1:]])
            conflicts = [result for result in results if not result["ok"]]
            if not conflicts:
                selected = True
                return first["address"], first["port"]
            last_conflict = conflicts[0]
            await release_server_ports(servers)
        raise RuntimeError(f"No common SGLang port block after {attempts} attempts: {last_conflict}")
    finally:
        if not selected:
            await release_server_ports(servers)
