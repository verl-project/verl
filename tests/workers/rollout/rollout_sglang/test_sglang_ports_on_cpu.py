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
"""CPU-only regression tests; no Ray cluster, model, or accelerator required."""

import ast
import asyncio
import importlib.util
import os
import socket
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

path = Path(__file__).resolve().parents[4] / "verl/workers/rollout/sglang/ports.py"
spec = importlib.util.spec_from_file_location("sglang_ports_under_test", path)
ports = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ports)


def free_block():
    for _ in range(100):
        try:
            return ports.PortBlockReservation(ports.candidate_port(7), 7)
        except OSError:
            pass
    raise RuntimeError("No test port block available")


class SocketTests(unittest.TestCase):
    def test_metrics_conflict_rolls_back_earlier_sockets(self):
        block = free_block()
        base = block.port
        block.close()
        with socket.socket() as blocker:
            blocker.bind(("0.0.0.0", base + 4))
            blocker.listen()
            with self.assertRaises(OSError):
                ports.PortBlockReservation(base, 7)
            # The failed request must not retain its first four ports.
            reservation = ports.PortBlockReservation(base, 4)
            reservation.close()
        reservation = ports.PortBlockReservation(base, 7)
        reservation.close()

    def test_exclusive_and_idempotent_release(self):
        block = free_block()
        base = block.port
        try:
            with self.assertRaises(OSError):
                ports.PortBlockReservation(base, 7)
        finally:
            block.close()
            block.close()
        replacement = ports.PortBlockReservation(base, 7)
        replacement.close()

    @unittest.skipUnless(Path("/proc/self/fd").exists(), "requires Linux procfs")
    def test_no_file_descriptor_leak(self):
        block = free_block()
        try:
            before = len(os.listdir("/proc/self/fd"))
            for _ in range(100):
                with self.assertRaises(OSError):
                    ports.PortBlockReservation(block.port, 7)
            self.assertEqual(before, len(os.listdir("/proc/self/fd")))
        finally:
            block.close()

    def test_invalid_ranges(self):
        for base, count in [(0, 7), (65530, 7), (15000, 0)]:
            with self.assertRaises(ValueError):
                ports.PortBlockReservation(base, count)
        for value in ["invalid", "19999:15000", "1:7", "65530:65540"]:
            with patch.dict(os.environ, {"VERL_SGLANG_PORT_RANGE": value}):
                with self.assertRaises(ValueError):
                    ports.candidate_port(7)

    def test_ipv6_conflict(self):
        if socket.AF_INET6 not in [family for family, _ in ports._bind_addresses()]:
            self.skipTest("IPv6 unavailable")
        block = free_block()
        base = block.port
        block.close()
        with socket.socket(socket.AF_INET6) as blocker:
            blocker.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            blocker.bind(("::", base + 4))
            with self.assertRaises(OSError):
                ports.PortBlockReservation(base, 7)
        replacement = ports.PortBlockReservation(base, 7)
        replacement.close()

    def test_ipv4_only_configuration(self):
        with patch.object(ports, "_bind_addresses", return_value=[(socket.AF_INET, "0.0.0.0")]):
            block = free_block()
            try:
                self.assertEqual(len(block.sockets), 7)
            finally:
                block.close()


class Remote:
    def __init__(self, function):
        self.remote = function


class Node:
    def __init__(self, conflict=False, fatal=False, slow=False):
        self.held = None
        self.calls = 0
        self.conflict = conflict
        self.fatal = fatal
        self.slow = slow
        self.reserve_ports = Remote(self.reserve)
        self.release_ports = Remote(self.release)

    async def reserve(self, port=None):
        self.calls += 1
        if self.slow:
            await asyncio.sleep(0.01)
        if self.fatal:
            raise RuntimeError("actor RPC failed")
        if self.conflict and self.calls == 1:
            return {"ok": False, "address": "node", "port": port, "error": "occupied"}
        self.held = port if port is not None else 15000 + self.calls * 10
        return {"ok": True, "address": "master", "port": self.held}

    async def release(self):
        self.held = None


class CoordinationTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_reservation_waits_for_peer_and_releases(self):
        started = asyncio.Event()
        finish = asyncio.Event()
        nodes = [Node(), Node()]

        async def reserve(port):
            started.set()
            await finish.wait()
            return await nodes[1].reserve(port)

        nodes[1].reserve_ports = Remote(reserve)
        task = asyncio.create_task(ports.reserve_server_ports(nodes))
        await started.wait()
        task.cancel()
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        finish.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(all(n.held is None for n in nodes))

    async def test_release_error_does_not_skip_other_nodes(self):
        nodes = [Node(), Node(), Node()]
        await ports.reserve_server_ports(nodes)

        async def release():
            nodes[0].held = None
            raise RuntimeError("release RPC failed")

        nodes[0].release_ports = Remote(release)
        with self.assertRaisesRegex(RuntimeError, "release RPC failed"):
            await ports.release_server_ports(nodes)
        self.assertTrue(all(n.held is None for n in nodes))

    async def test_peer_conflict_reselects_for_every_node(self):
        nodes = [Node(), Node(conflict=True), Node(), Node()]
        address, port = await ports.reserve_server_ports(nodes)
        self.assertEqual(address, "master")
        self.assertEqual([n.held for n in nodes], [port] * 4)
        self.assertEqual([n.calls for n in nodes], [2] * 4)
        await ports.release_server_ports(nodes)
        self.assertTrue(all(n.held is None for n in nodes))

    async def test_master_conflict_retries(self):
        nodes = [Node(conflict=True), Node()]
        _, port = await ports.reserve_server_ports(nodes)
        self.assertEqual(nodes[1].held, port)
        self.assertEqual(nodes[1].calls, 1)
        await ports.release_server_ports(nodes)

    async def test_exhaustion_cleans_up_all_nodes(self):
        nodes = [Node(), Node(conflict=True)]
        with self.assertRaisesRegex(RuntimeError, "No common SGLang port block"):
            await ports.reserve_server_ports(nodes, attempts=1)
        self.assertTrue(all(n.held is None for n in nodes))

    async def test_rpc_error_waits_for_slow_peer_then_cleans_up(self):
        nodes = [Node(), Node(fatal=True), Node(slow=True)]
        with self.assertRaisesRegex(RuntimeError, "actor RPC failed"):
            await ports.reserve_server_ports(nodes)
        self.assertTrue(all(n.held is None for n in nodes))

    async def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            await ports.reserve_server_ports([])
        with self.assertRaises(ValueError):
            await ports.reserve_server_ports([Node()], attempts=0)


class ServerIntegrationTests(unittest.TestCase):
    """Execute the actual actor methods without importing SGLang/Ray/GPU dependencies."""

    def setUp(self):
        server_path = path.with_name("async_sglang_server.py")
        tree = ast.parse(server_path.read_text(encoding="utf-8"))
        actor = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SGLangHttpServer")
        methods = [
            n for n in actor.body if isinstance(n, ast.FunctionDef) and n.name in {"reserve_ports", "release_ports"}
        ]
        namespace = {"PortBlockReservation": ports.PortBlockReservation, "candidate_port": ports.candidate_port}
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(server_path), "exec"), namespace)
        self.actor_type = type("PortActor", (), {name: namespace[name] for name in ("reserve_ports", "release_ports")})
        self.env_module = ModuleType("sglang.srt.environ")
        self.env_module.envs = SimpleNamespace(SGLANG_RUST_SERVER=SimpleNamespace(get=lambda: False))
        self.args_module = ModuleType("sglang.srt.server_args")
        self.args_module.DP_ATTENTION_HANDSHAKE_PORT_DELTA = 13
        self.modules = patch.dict(
            sys.modules,
            {
                "sglang.srt.environ": self.env_module,
                "sglang.srt.server_args": self.args_module,
            },
        )
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.namespace = namespace

    def actor(self):
        actor = self.actor_type()
        actor._port_reservation = None
        actor._server_address = "127.0.0.1"
        actor.config = SimpleNamespace(tensor_model_parallel_size=16, data_parallel_size=2)
        self.addCleanup(actor.release_ports)
        return actor

    def test_actor_reserves_handshake_and_returns_conflict(self):
        actor = self.actor()
        # Keep allocation deterministic while using actual listening sockets.
        for _ in range(100):
            base = ports.candidate_port(14)
            if actor.reserve_ports(base)["ok"]:
                break
        else:
            self.fail("No free block for the test")
        with self.assertRaises(OSError):
            ports.PortBlockReservation(base + 13, 1)
        peer = self.actor()
        self.assertFalse(peer.reserve_ports(base)["ok"])
        self.assertIsNone(peer._port_reservation)
        actor.release_ports()
        self.assertTrue(peer.reserve_ports(base)["ok"])

    def test_rust_scheduler_slots_and_sglang_handshake_constant(self):
        self.env_module.envs.SGLANG_RUST_SERVER.get = lambda: True
        counts = []

        class Reservation:
            def __init__(self, port, count):
                counts.append(count)

            def close(self):
                pass

        self.namespace["PortBlockReservation"] = Reservation
        actor = self.actor()
        actor.reserve_ports(15000)
        self.args_module.DP_ATTENTION_HANDSHAKE_PORT_DELTA = 50
        actor.reserve_ports(15000)
        self.assertEqual(counts, [39, 51])


if __name__ == "__main__":
    unittest.main(verbosity=2)
