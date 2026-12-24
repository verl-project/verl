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
"""CPU unit tests for server-driven weight-sync foundation (RolloutPoolTargets facade & workerless placement)."""

from __future__ import annotations

import asyncio
import pickle
from types import SimpleNamespace
from typing import Any

import pytest
from omegaconf import OmegaConf

from verl.checkpoint_engine.vllm_weight_transfer import VLLM_NATIVE_BACKENDS
from verl.workers.rollout import replica as replica_mod
from verl.workers.rollout.replica import (
    VLLM_NATIVE_BACKEND_NAMES,
    RolloutPlacement,
    RolloutPoolTargets,
    RolloutReplica,
    resolve_hybrid_weight_sync_backend,
)


class _FakeRemoteFn:
    def __init__(self, log: list[tuple[str, str, Any]], name: str, method: str):
        self._log = log
        self._name = name
        self._method = method

    async def remote(self, *args, **kwargs):
        self._log.append((self._name, self._method, args, kwargs))
        return f"{self._name}:{self._method}"


class _FakeServer:
    def __init__(self, name: str, log: list[tuple[str, str, Any]]):
        self.name = name
        self._log = log

    def __getattr__(self, method: str):
        return _FakeRemoteFn(self._log, self.name, method)


def test_vllm_native_backend_names_in_sync():
    assert VLLM_NATIVE_BACKEND_NAMES == frozenset(VLLM_NATIVE_BACKENDS.keys())


def test_rollout_pool_targets_facade_methods_and_pickling():
    log: list[tuple[str, str, Any]] = []
    s0 = _FakeServer("s0", log)
    s1 = _FakeServer("s1", log)
    targets = RolloutPoolTargets(
        worker_handles=[],
        server_handles=[s0, s1],
        replica_world_sizes=[2, 2],
        wake_server_handles=[s0],
        requires_global_steps=True,
    )

    async def _run():
        await targets.wake_up(tags=["weights"])
        await targets.clear_kv_cache()
        await targets.set_global_steps(7)
        await targets.wake_up(tags=["kv_cache"])

        # Empty targets are clean no-ops.
        empty = RolloutPoolTargets([], [], [], [], False)
        await empty.wake_up(tags=["weights"])
        await empty.clear_kv_cache()
        await empty.set_global_steps(7)

    asyncio.run(_run())
    assert log == [
        ("s0", "wake_up", (), {"tags": ["weights"]}),
        ("s0", "clear_kv_cache", (), {}),
        ("s1", "clear_kv_cache", (), {}),
        ("s0", "set_global_steps", (7,), {}),
        ("s1", "set_global_steps", (7,), {}),
        ("s0", "wake_up", (), {"tags": ["kv_cache"]}),
    ]

    # Stateless dataclass preserves equality & Ray/pickle serialization.
    plain = RolloutPoolTargets(["w0"], ["h0"], [4], ["h0"], False)
    assert pickle.loads(pickle.dumps(plain)) == plain


def test_resolve_hybrid_weight_sync_backend_preserves_separate_async_switch():
    def _cfg(backend: str, name: str = "vllm", disagg: bool = False):
        return OmegaConf.create(
            {
                "name": name,
                "checkpoint_engine": {"backend": backend},
                "disaggregation": {"enabled": disagg},
            }
        )

    assert resolve_hybrid_weight_sync_backend(_cfg("vllm_ipc")) == "vllm_ipc"
    # Standalone native backends (e.g. separate_async with hybrid_rollout.enable_switch=True)
    # must resolve the hybrid pool to naive so ActorRolloutRefWorker retains ServerAdapter.
    for standalone_backend in ("vllm_nccl", "vllm_sparse_nccl", "vllm_sharded_rdt", "vllm_nccl_m2n"):
        assert resolve_hybrid_weight_sync_backend(_cfg(standalone_backend)) == "naive"
    # PD disaggregation and non-vLLM stay naive.
    assert resolve_hybrid_weight_sync_backend(_cfg("vllm_ipc", disagg=True)) == "naive"
    assert resolve_hybrid_weight_sync_backend(_cfg("vllm_ipc", name="sglang")) == "naive"
    assert resolve_hybrid_weight_sync_backend(_cfg("nccl")) == "naive"


@pytest.mark.parametrize("start_bundle_index", [None, 4])
def test_prepare_standalone_workerless_probe_plain_and_sliced_pool(monkeypatch, start_bundle_index):
    probed: list[tuple[Any, int, str]] = []

    class _FakeProbeTask:
        def options(self, *, scheduling_strategy, **kwargs):
            pg = scheduling_strategy.placement_group
            bidx = scheduling_strategy.placement_group_bundle_index

            class _Runner:
                async def remote(self_inner, resource_name: str):
                    probed.append((pg, bidx, resource_name))
                    return RolloutPlacement(node_id=f"node-{pg}", accelerator_ids=[str(bidx)])

            return _Runner()

    monkeypatch.setattr(replica_mod, "_probe_bundle_placement", _FakeProbeTask())
    monkeypatch.setattr(replica_mod, "get_resource_name", lambda: "GPU")
    monkeypatch.setattr(
        replica_mod,
        "get_platform",
        lambda: SimpleNamespace(
            supports_colocated_worker_groups=lambda: True,
            ray_resource_options=lambda frac: {"num_gpus": frac},
        ),
    )

    class _ServerDrivenReplica(RolloutReplica):
        def supports_server_driven_weight_sync(self) -> bool:
            return True

        async def launch_servers(self):
            return None

    rep = object.__new__(_ServerDrivenReplica)
    rep.replica_rank = 0
    rep.world_size = 2
    rep.nnodes = 1
    rep.gpus_per_replica_node = 2
    rep.is_reward_model = False
    rep.is_teacher_model = False
    rep.name_suffix = ""
    rep.workers = []
    rep.placements = []

    pool = SimpleNamespace(pgs=["pg0"], store=[8])
    if start_bundle_index is not None:
        pool.start_bundle_index = start_bundle_index

    asyncio.run(rep.prepare_standalone(resource_pool=pool))
    assert rep.workers == []
    assert len(rep.placements) == 2
    expected_start = 0 if start_bundle_index is None else start_bundle_index
    assert probed == [
        ("pg0", expected_start, "GPU"),
        ("pg0", expected_start + 1, "GPU"),
    ]
    node_ids, accel_ids = asyncio.run(rep.resolve_placements())
    assert node_ids == ["node-pg0", "node-pg0"]
    assert accel_ids == [[str(expected_start)], [str(expected_start + 1)]]


def test_vllm_replica_server_driven_eligibility_and_rdt_pg_injection():
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm.vllm_async_server import vLLMReplica

    def _make_rep(backend: str, *, disagg: bool = False, reward: bool = False, teacher: bool = False):
        rep = object.__new__(vLLMReplica)
        rep.world_size = 2
        rep.nnodes = 1
        rep.gpus_per_replica_node = 2
        rep.replica_rank = 0
        rep.name_suffix = ""
        rep.workers = []
        rep.placements = [
            RolloutPlacement(node_id="node-0", accelerator_ids=["4"]),
            RolloutPlacement(node_id="node-0", accelerator_ids=["5"]),
        ]
        rep.is_reward_model = reward
        rep.is_teacher_model = teacher
        rep.config = SimpleNamespace(
            checkpoint_engine=SimpleNamespace(backend=backend),
            disaggregation=SimpleNamespace(enabled=disagg),
            get=lambda k, d=None: {},
        )
        return rep

    for native in VLLM_NATIVE_BACKEND_NAMES:
        assert _make_rep(native).uses_server_driven_weight_sync() is True

    # Excluded: PD disaggregation, reward/teacher models, and legacy worker-driven backends.
    assert _make_rep("vllm_nccl", disagg=True).uses_server_driven_weight_sync() is False
    assert _make_rep("vllm_nccl", reward=True).uses_server_driven_weight_sync() is False
    assert _make_rep("vllm_nccl", teacher=True).uses_server_driven_weight_sync() is False
    assert _make_rep("nccl").uses_server_driven_weight_sync() is False
    assert _make_rep("nixl").uses_server_driven_weight_sync() is False

    # Workerless vllm_sharded_rdt resolves placements cleanly while retaining resource_pool PG metadata.
    rdt_rep = _make_rep("vllm_sharded_rdt")
    rdt_rep.resource_pool = SimpleNamespace(pgs=["pg-rdt"], start_bundle_index=4, max_colocate_count=2)
    node_ids, accel_ids = asyncio.run(rdt_rep.resolve_placements())
    assert node_ids == ["node-0", "node-0"]
    assert accel_ids == [["4"], ["5"]]
