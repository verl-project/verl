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

import asyncio

import pytest
import ray

from verl.workers.config import RolloutConfig
from verl.workers.rollout import replica as replica_module
from verl.workers.rollout.replica import RolloutReplica, launch_servers_with_timeout


class _FastReplica(RolloutReplica):
    async def launch_servers(self):
        self.launched = True


class _HangingReplica(RolloutReplica):
    async def launch_servers(self):
        # Server actors exist but engine startup never returns (verl#8794 scenario).
        self.servers.extend([f"server_actor_{i}" for i in range(2)])
        await asyncio.sleep(3600)


class _FailingReplica(RolloutReplica):
    async def launch_servers(self):
        raise ValueError("engine exploded")


class _CleanupReplica(RolloutReplica):
    """PD-shaped launch: unwinding awaits an RPC on the worker holding the port reservation."""

    def __init__(self, *args, cleanup_delay, **kwargs):
        super().__init__(*args, **kwargs)
        self.cleanup_delay = cleanup_delay
        self.cleanup_finished = False

    async def launch_servers(self):
        self.servers.append("vllm_server_0_0")
        try:
            await asyncio.sleep(3600)
        finally:
            await asyncio.sleep(self.cleanup_delay)
            self.cleanup_finished = True


def _make_config(**overrides) -> RolloutConfig:
    defaults = dict(
        name="vllm",
        tensor_model_parallel_size=1,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
    )
    defaults.update(overrides)
    return RolloutConfig(**defaults)


def test_no_timeout_keeps_indefinite_wait():
    replica = _FastReplica(replica_rank=0, config=_make_config(), model_config=None)
    asyncio.run(launch_servers_with_timeout(replica))
    assert replica.launched


def test_timeout_kills_server_actors_and_raises(monkeypatch):
    killed = []

    def fake_kill(actor, *, no_restart=False):
        killed.append((actor, no_restart))

    monkeypatch.setattr(ray, "kill", fake_kill)
    replica = _HangingReplica(replica_rank=1, config=_make_config(server_init_timeout=0.05), model_config=None)
    with pytest.raises(RuntimeError, match="server_init_timeout"):
        asyncio.run(launch_servers_with_timeout(replica))
    assert killed == [("server_actor_0", True), ("server_actor_1", True)]


def test_underlying_error_is_not_masked(monkeypatch):
    killed = []
    monkeypatch.setattr(ray, "kill", lambda actor, *, no_restart=False: killed.append(actor))
    replica = _FailingReplica(replica_rank=0, config=_make_config(server_init_timeout=5), model_config=None)
    with pytest.raises(ValueError, match="engine exploded"):
        asyncio.run(launch_servers_with_timeout(replica))
    assert killed == []


def test_timeout_holds_when_cancellation_cleanup_blocks(monkeypatch):
    monkeypatch.setattr(ray, "kill", lambda actor, *, no_restart=False: None)
    monkeypatch.setattr(replica_module, "_LAUNCH_CLEANUP_TIMEOUT_S", 0.05)
    replica = _CleanupReplica(
        replica_rank=0, config=_make_config(server_init_timeout=0.05), model_config=None, cleanup_delay=3600
    )

    async def run():
        # The watchdog only fires if the deadline is lost to the blocked cleanup.
        await asyncio.wait_for(launch_servers_with_timeout(replica), timeout=5)

    with pytest.raises(RuntimeError, match="server_init_timeout"):
        asyncio.run(run())
    assert not replica.cleanup_finished


def test_cleanup_that_finishes_within_grace_is_awaited(monkeypatch):
    monkeypatch.setattr(ray, "kill", lambda actor, *, no_restart=False: None)
    replica = _CleanupReplica(
        replica_rank=0, config=_make_config(server_init_timeout=0.05), model_config=None, cleanup_delay=0
    )
    with pytest.raises(RuntimeError, match="server_init_timeout"):
        asyncio.run(launch_servers_with_timeout(replica))
    assert replica.cleanup_finished
