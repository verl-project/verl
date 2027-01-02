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
"""CPU unit tests for direct in-worker ShardedP2P weight sync (colocated + standalone vLLM)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from verl.checkpoint_engine.base import CheckpointEngineManager
from verl.checkpoint_engine.sharded_p2p_checkpoint_engine import (
    RemoteRegion,
    ShardedP2PCheckpointEngine,
    ShardedP2PWorkerMeta,
)
from verl.checkpoint_engine.sharded_p2p_receiver import ShardedP2PWeightReceiver
from verl.workers.config import CheckpointEngineConfig
from verl.workers.rollout.replica import (
    RolloutMode,
    RolloutPlacement,
    collect_rollout_pool_targets,
    resolve_hybrid_weight_sync_backend,
)
from verl.workers.rollout.server import BaseRolloutHttpServer


def _make_meta(peer_id: str, port: int = 5500) -> ShardedP2PWorkerMeta:
    return ShardedP2PWorkerMeta(
        peer_id=peer_id,
        p2p_info=b"p2p-bytes",
        regions=[RemoteRegion(peer=peer_id, addr=0x1000, nbytes=1024, kind="gpu", dev_id=0)],
        zmq_ip="127.0.0.1",
        zmq_port=port,
        bucket_size=1024,
        num_buffers=2,
    )


class _AsyncMethodProxy:
    def __init__(self, fn):
        self._fn = fn

    def remote(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


class _FakeRolloutServer(BaseRolloutHttpServer):
    """In-process server actor stand-in implementing BaseRolloutHttpServer with Ray-like `.remote()`."""

    def __init__(
        self,
        name: str,
        world_size: int = 2,
        *,
        fail_op: str | None = None,
        fail_clear_kv: bool = False,
        duplicate_peer_id: str | None = None,
    ):
        super().__init__(node_rank=0)
        self.name = name
        self.world_size = world_size
        self.fail_op = fail_op
        self.fail_clear_kv = fail_clear_kv
        self.duplicate_peer_id = duplicate_peer_id
        self.events: list[tuple[str, Any]] = []
        self.prepared_kwargs: list[dict[str, Any]] = []

    def __getattribute__(self, item: str):
        attr = super().__getattribute__(item)
        if item in {
            "sharded_p2p_rpc",
            "resume_weights",
            "clear_kv_cache",
            "release_kv_cache",
            "resume_kv_cache",
            "set_global_steps",
            "abort_all_requests",
            "resume_generation",
        }:
            return _AsyncMethodProxy(attr)
        return attr

    async def _dispatch_sharded_p2p(self, op: str, payload: dict[str, Any]):
        self.events.append((f"rpc:{op}", payload))
        if self.fail_op == op:
            raise RuntimeError(f"{self.name}: injected failure on {op}")
        if op == "prepare":
            self.prepared_kwargs.append(dict(payload.get("engine_kwargs") or {}))
            out = []
            for r in range(self.world_size):
                pid = self.duplicate_peer_id or f"{self.name}:rank{r}"
                out.append(_make_meta(pid, 6000 + r).to_wire_dict())
            return out
        return [None] * self.world_size

    async def resume_weights(self):
        self.events.append(("resume_weights", None))

    async def clear_kv_cache(self):
        self.events.append(("clear_kv_cache", None))
        if self.fail_clear_kv:
            raise RuntimeError(f"{self.name}: clear_kv_cache failed")

    async def release_kv_cache(self):
        self.events.append(("release_kv_cache", None))

    async def resume_kv_cache(self):
        self.events.append(("resume_kv_cache", None))

    async def abort_all_requests(self, reject_request: bool = False):
        self.events.append(("abort_all_requests", reject_request))

    async def resume_generation(self):
        self.events.append(("resume_generation", None))


class _FakeReplica:
    def __init__(self, server: _FakeRolloutServer, mode: RolloutMode, *, free_cache_engine: bool = True):
        self.servers = [server]
        self.world_size = server.world_size
        self.workers: list[Any] = []
        self.rollout_mode = mode
        self.config = SimpleNamespace(
            free_cache_engine=free_cache_engine,
            external_kv_cache_invalidation="reset",
        )
        self.events: list[str] = []

    def supports_direct_sharded_p2p(self) -> bool:
        return True

    async def abort_all_requests(self, reject_request: bool = False):
        self.events.append("abort")
        await self.servers[0].abort_all_requests.remote(reject_request=reject_request)

    async def release_kv_cache(self):
        self.events.append("release_kv_cache")
        await self.servers[0].release_kv_cache.remote()

    async def resume_kv_cache(self):
        self.events.append("resume_kv_cache")
        await self.servers[0].resume_kv_cache.remote()

    async def resume_generation(self):
        self.events.append("resume_generation")
        await self.servers[0].resume_generation.remote()


class _FakeActorWG:
    def __init__(self, world_size: int = 2, *, fail_send: bool = False):
        self.world_size = world_size
        self.fail_send = fail_send
        self.calls: list[str] = []

    def execute_checkpoint_engine(self, method: list[str], **kwargs):
        op = method[0]
        self.calls.append(op)

        async def _rank_task(rank: int):
            if op == "prepare":
                return _make_meta(f"trainer:rank{rank}", 5000 + rank)
            if op in ("init_process_group", "finalize"):
                return None
            raise ValueError(op)

        return [_rank_task(r) for r in range(self.world_size)]

    def update_weights(self, global_steps=None, mode=None):
        self.calls.append(f"update_weights:{mode}")

        async def _send(rank: int):
            if self.fail_send and rank == 0:
                raise RuntimeError("trainer send boom")
            return {"sent_rank": rank}

        return [_send(r) for r in range(self.world_size)]


def _make_manager(actor_wg: _FakeActorWG, replicas: list[_FakeReplica]) -> CheckpointEngineManager:
    mgr = object.__new__(CheckpointEngineManager)
    mgr.backend = "sharded_p2p"
    mgr.backend_cls = ShardedP2PCheckpointEngine
    mgr.config = CheckpointEngineConfig(backend="sharded_p2p", update_weights_bucket_megabytes=64)
    mgr.actor_wg = actor_wg
    mgr.replicas = replicas
    mgr._rollout = None
    mgr._update_ticket = None
    return mgr


def test_worker_meta_wire_roundtrip():
    meta = _make_meta("worker-0", 7777)
    wire = meta.to_wire_dict()
    assert isinstance(wire["p2p_info"], bytes)
    assert isinstance(wire["regions"][0]["addr"], int)
    restored = ShardedP2PWorkerMeta.from_wire_dict(wire)
    assert restored == meta


def test_receiver_lifecycle(monkeypatch):
    created: list[Any] = []

    class _StubEngine:
        needs_rollout_layout = True

        def __init__(self, bucket_size: int, is_master: bool = False, **kwargs):
            self.bucket_size = bucket_size
            self.is_master = is_master
            self.kwargs = kwargs
            self.device = "cuda"
            self.layout = None
            self.inits = []
            self.finalized = 0
            self.closed = 0
            created.append(self)

        def prepare(self):
            return _make_meta("rx-0", 8100)

        def init_process_group(self, **kwargs):
            self.inits.append(kwargs)

        def set_rollout_layout(self, layout):
            self.layout = layout

        async def receive_buckets(self, global_steps, on_bucket):
            on_bucket([("w.weight", torch.ones(2, 2))])

        def finalize(self):
            self.finalized += 1

        def close(self):
            self.closed += 1

    monkeypatch.setattr("verl.checkpoint_engine.sharded_p2p_receiver.ShardedP2PCheckpointEngine", _StubEngine)

    rx = ShardedP2PWeightReceiver()
    wire = rx.prepare(bucket_size=4096, engine_kwargs={"ephemeral_buffers": True})
    assert wire["peer_id"] == "rx-0"
    assert len(created) == 1

    rx.init(
        world_size=2,
        num_trainers=1,
        peer_metas=[_make_meta("tx-0", 8000).to_wire_dict(), wire],
        peer_rank_map={"rx-0": 1},
    )
    assert created[0].inits[0]["rank"] == 1

    loaded: list[tuple[str, torch.Tensor]] = []
    layout_calls = 0

    def _get_layout():
        nonlocal layout_calls
        layout_calls += 1
        return {"owned": ["w.weight"]}

    rx.bind_layout(_get_layout)
    rx.apply(
        device=torch.device("cpu"),
        on_bucket=lambda batch: loaded.extend(batch),
        global_steps=3,
        clone_device_views=True,
    )
    assert layout_calls == 1
    assert created[0].layout == {"owned": ["w.weight"]}
    assert len(loaded) == 1 and loaded[0][0] == "w.weight"

    rx.finalize()
    assert created[0].finalized == 1

    rx.close()
    assert created[0].closed == 1
    assert rx.engine is None


@pytest.fixture
def prepared_receiver(monkeypatch):
    factory = Mock()
    factory.return_value.prepare.return_value = _make_meta("rx-0")
    monkeypatch.setattr("verl.checkpoint_engine.sharded_p2p_receiver.ShardedP2PCheckpointEngine", factory)
    rx = ShardedP2PWeightReceiver()
    rx.prepare(bucket_size=4096)
    return rx, factory


def test_receiver_rebuilds_after_constructor_failure(prepared_receiver):
    rx, factory = prepared_receiver
    old = rx.engine
    fresh = Mock()
    fresh.prepare.return_value = _make_meta("rx-1")
    factory.side_effect = [OSError("constructor failed"), fresh]

    with pytest.raises(OSError, match="constructor failed"):
        rx.prepare(bucket_size=8192)
    old.close.assert_called_once_with()
    assert rx.prepare(bucket_size=4096)["peer_id"] == "rx-1"
    assert rx.engine is fresh
    old.prepare.assert_called_once_with()


@pytest.mark.parametrize("stage", ["prepare", "to_wire_dict"])
@pytest.mark.parametrize("cleanup_error", [OSError, BaseException])
def test_receiver_discards_failed_replacement(prepared_receiver, stage, cleanup_error):
    rx, factory = prepared_receiver
    replacement = factory.return_value = Mock()
    operation = replacement.prepare if stage == "prepare" else replacement.prepare.return_value.to_wire_dict
    operation.side_effect = ValueError("metadata failed")
    replacement.close.side_effect = cleanup_error("cleanup failed")

    with pytest.raises(ValueError, match="metadata failed") as exc:
        rx.prepare(bucket_size=8192)
    assert exc.value.__cause__ is replacement.close.side_effect
    replacement.close.assert_called_once_with()
    assert rx.engine is None
    assert rx._peer_id is None
    with pytest.raises(RuntimeError, match="before prepare"):
        rx.init(world_size=2, num_trainers=1, peer_metas=[], peer_rank_map={"rx-0": 1})


def test_receiver_invalidates_peer_on_reuse_failure(prepared_receiver):
    rx, _ = prepared_receiver
    engine = rx.engine
    engine.prepare.side_effect = OSError("prepare failed")
    with pytest.raises(OSError, match="prepare failed"):
        rx.prepare(bucket_size=4096)
    assert rx._peer_id is None
    with pytest.raises(KeyError, match="missing from peer_rank_map"):
        rx.init(world_size=2, num_trainers=1, peer_metas=[], peer_rank_map={"rx-0": 1})
    engine.prepare.side_effect = None
    assert rx.prepare(bucket_size=4096)["peer_id"] == "rx-0"
    assert rx.engine is engine


def test_receiver_retries_missing_layout(prepared_receiver):
    rx, _ = prepared_receiver
    rx.engine.needs_rollout_layout = True
    layout = {"owned": ["w.weight"]}
    get_layout = Mock(side_effect=[None, layout])
    rx.bind_layout(get_layout)
    rx.engine.set_rollout_layout.assert_not_called()
    rx.bind_layout(get_layout)
    rx.bind_layout(get_layout)
    rx.engine.set_rollout_layout.assert_called_once_with(layout)
    assert get_layout.call_count == 2


def test_receiver_clears_state_on_reconfiguration_close_failure(prepared_receiver):
    rx, factory = prepared_receiver
    rx.bind_layout(lambda: {"owned": ["w.weight"]})
    rx.engine.close.side_effect = OSError("close failed")
    with pytest.raises(OSError, match="close failed"):
        rx.prepare(bucket_size=8192)
    factory.assert_called_once_with(bucket_size=4096, is_master=False)
    assert rx.engine is None
    assert rx._cfg_key is None
    assert rx._peer_id is None
    assert not rx._layout_bound


def test_receiver_closes_loop_on_engine_close_failure(prepared_receiver):
    rx, _ = prepared_receiver
    loop = rx._event_loop()
    rx.engine.close.side_effect = OSError("close failed")
    with pytest.raises(OSError, match="close failed"):
        rx.close()
    assert loop.is_closed()
    assert rx._loop is None


class LoopCleanupError(BaseException):
    pass


@pytest.mark.parametrize("loop_method", ("close", "is_closed"))
@pytest.mark.parametrize("loop_error", [RuntimeError, LoopCleanupError])
def test_receiver_preserves_engine_error_when_loop_close_also_fails(prepared_receiver, loop_method, loop_error):
    rx, _ = prepared_receiver
    rx._loop = Mock()
    rx._loop.is_closed.return_value = False
    failure = loop_error("loop failed")
    getattr(rx._loop, loop_method).side_effect = failure
    engine_error = OSError("engine failed")
    rx.engine.close.side_effect = engine_error
    with pytest.raises(OSError, match="engine failed") as exc:
        rx.close()
    assert exc.value is engine_error
    assert exc.value.__cause__ is failure
    assert rx._loop is None


def test_direct_sharded_p2p_colocated_flow():
    srv0 = _FakeRolloutServer("s0", world_size=2)
    srv1 = _FakeRolloutServer("s1", world_size=2)
    reps = [_FakeReplica(srv0, RolloutMode.HYBRID), _FakeReplica(srv1, RolloutMode.HYBRID)]
    actor_wg = _FakeActorWG(world_size=2)
    mgr = _make_manager(actor_wg, reps)

    res = mgr.update_weights(global_steps=5)
    assert res == {"sent_rank": 1}

    for srv in (srv0, srv1):
        assert srv.global_steps == 5
        assert srv.prepared_kwargs == [{"ephemeral_buffers": True}]
        names = [e[0] for e in srv.events]
        assert names == [
            "resume_weights",
            "rpc:prepare",
            "rpc:init",
            "rpc:apply",
            "rpc:finalize",
            "resume_kv_cache",
            "clear_kv_cache",
        ]
    assert actor_wg.calls == ["prepare", "init_process_group", "update_weights:sharded_p2p", "finalize"]


def test_direct_sharded_p2p_standalone_flow_zero_ceworker():
    srv0 = _FakeRolloutServer("s0", world_size=2)
    srv1 = _FakeRolloutServer("s1", world_size=2)
    reps = [_FakeReplica(srv0, RolloutMode.STANDALONE), _FakeReplica(srv1, RolloutMode.STANDALONE)]
    targets = collect_rollout_pool_targets(reps)
    assert targets.worker_handles == []
    assert targets.supports_direct_sharded_p2p is True

    actor_wg = _FakeActorWG(world_size=2)
    mgr = _make_manager(actor_wg, reps)

    res = mgr.update_weights(global_steps=11)
    assert res == {"sent_rank": 1}

    for rep, srv in zip(reps, (srv0, srv1), strict=True):
        assert rep.events == ["abort", "release_kv_cache", "resume_kv_cache", "resume_generation"]
        assert srv.global_steps == 11
        assert srv.prepared_kwargs == [{"ephemeral_buffers": False}]
        names = [e[0] for e in srv.events]
        assert names == [
            "abort_all_requests",
            "release_kv_cache",
            "rpc:prepare",
            "rpc:init",
            "rpc:apply",
            "rpc:finalize",
            "resume_kv_cache",
            "clear_kv_cache",
            "resume_generation",
        ]


def test_clear_kv_cache_failure_skips_resume():
    srv0 = _FakeRolloutServer("s0", world_size=2)
    srv1 = _FakeRolloutServer("s1", world_size=2, fail_clear_kv=True)
    reps = [_FakeReplica(srv0, RolloutMode.STANDALONE), _FakeReplica(srv1, RolloutMode.STANDALONE)]
    actor_wg = _FakeActorWG(world_size=2)
    mgr = _make_manager(actor_wg, reps)

    with pytest.raises(RuntimeError, match="clear_kv_cache failed"):
        mgr.update_weights(global_steps=3)

    for rep in reps:
        assert "resume_generation" not in rep.events


def test_duplicate_peer_id_is_rejected():
    srv0 = _FakeRolloutServer("s0", world_size=2, duplicate_peer_id="dup-peer")
    reps = [_FakeReplica(srv0, RolloutMode.HYBRID)]
    mgr = _make_manager(_FakeActorWG(world_size=1), reps)

    with pytest.raises(RuntimeError, match="duplicate peer_id"):
        mgr.update_weights(global_steps=1)


def test_collect_targets_handles_worker_only_replica_without_servers():
    worker_only = SimpleNamespace(
        workers=["w0", "w1"],
        servers=[],
        world_size=2,
        config=SimpleNamespace(free_cache_engine=False, external_kv_cache_invalidation=None),
    )
    targets = collect_rollout_pool_targets([worker_only])
    assert targets.worker_handles == ["w0", "w1"]
    assert targets.server_handles == []
    assert targets.supports_direct_sharded_p2p is False


def test_vllm_replica_standalone_placements_and_pd_exclusion():
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer, vLLMReplica

    rep = object.__new__(vLLMReplica)
    rep.world_size = 2
    rep.workers = []
    rep.placements = [
        RolloutPlacement(node_id="node-a", accelerator_ids=["0"]),
        RolloutPlacement(node_id="node-a", accelerator_ids=["1"]),
    ]
    rep.is_reward_model = False
    rep.is_teacher_model = False
    rep.config = SimpleNamespace(
        checkpoint_engine=SimpleNamespace(backend="sharded_p2p"),
        disaggregation=SimpleNamespace(enabled=False),
    )

    assert rep.supports_direct_sharded_p2p() is True
    assert rep.uses_server_driven_weight_sync() is True
    node_ids, accel_ids = asyncio.run(rep.resolve_placements())
    assert node_ids == ["node-a", "node-a"]
    assert accel_ids == [["0"], ["1"]]

    # PD disaggregation is excluded from direct sharded_p2p.
    rep.config.disaggregation.enabled = True
    assert rep.supports_direct_sharded_p2p() is False
    assert rep.uses_server_driven_weight_sync() is False

    # vLLMHttpServer.release_kv_cache prefers release_kv_cache_memory when available.
    srv = object.__new__(vLLMHttpServer)
    srv.node_rank = 0
    srv.rollout_mode = RolloutMode.STANDALONE
    srv.config = SimpleNamespace(free_cache_engine=True, external_kv_cache_invalidation="reset")
    srv.engine = SimpleNamespace(release_kv_cache_memory=AsyncMock())
    asyncio.run(srv.release_kv_cache())
    srv.engine.release_kv_cache_memory.assert_awaited_once_with(reset_connector=True)


def test_prepare_standalone_skips_ceworker_on_plain_and_sub_resource_pools(monkeypatch):
    pytest.importorskip("vllm")
    import verl.workers.rollout.replica as replica_mod
    from verl.workers.rollout.vllm.vllm_async_server import vLLMReplica

    def _fake_probe_options(**opts):
        strat = opts["scheduling_strategy"]

        async def _remote(resource_name):
            return RolloutPlacement(
                node_id=f"node-{strat.placement_group}",
                accelerator_ids=[str(strat.placement_group_bundle_index)],
            )

        return SimpleNamespace(remote=_remote)

    monkeypatch.setattr(replica_mod, "_probe_bundle_placement", SimpleNamespace(options=_fake_probe_options))
    monkeypatch.setattr(
        replica_mod,
        "RayWorkerGroup",
        lambda **kw: (_ for _ in ()).throw(AssertionError("RayWorkerGroup must not be called")),
    )
    monkeypatch.setattr(
        replica_mod,
        "get_platform",
        lambda: SimpleNamespace(
            supports_colocated_worker_groups=lambda: True,
            ray_resource_options=lambda n: {"num_gpus": n},
        ),
    )
    monkeypatch.setattr(replica_mod, "get_resource_name", lambda: "GPU")

    # 1. Plain RayResourcePool (no start_bundle_index attribute!)
    plain_pool = SimpleNamespace(pgs=["pg0"], store=[4])
    rep = object.__new__(vLLMReplica)
    rep.replica_rank = 0
    rep.world_size = 2
    rep.gpus_per_replica_node = 2
    rep.nnodes = 1
    rep.is_reward_model = False
    rep.is_teacher_model = False
    rep.name_suffix = ""
    rep.workers = []
    rep.placements = []
    rep.config = SimpleNamespace(
        name="vllm",
        checkpoint_engine=SimpleNamespace(backend="sharded_p2p"),
        disaggregation=SimpleNamespace(enabled=False),
    )
    asyncio.run(rep.prepare_standalone(resource_pool=plain_pool))
    assert rep.workers == []
    assert [p.accelerator_ids for p in rep.placements] == [["0"], ["1"]]

    # 2. SubRayResourcePool with non-zero start_bundle_index
    sub_pool = SimpleNamespace(pgs=["pg0"], store=[4], start_bundle_index=2)
    asyncio.run(rep.prepare_standalone(resource_pool=sub_pool))
    assert [p.accelerator_ids for p in rep.placements] == [["2"], ["3"]]


def test_vllm_worker_extension_layerwise_reload_clones_views_and_preserves_ownership():
    from contextlib import nullcontext

    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm.utils.vllm_utils import vLLMColocateWorkerExtension

    ext = object.__new__(vLLMColocateWorkerExtension)
    ext._is_engram_model = False
    ext._ensure_device = lambda: torch.device("cpu")
    ext._weight_reload_context = lambda: nullcontext(
        vLLMColocateWorkerExtension._should_copy_bucket_views([(m, None) for m in ext._iter_all_models()])
    )
    ext._is_vllm_layerwise_reload = lambda: True
    ext._sync_engram_weights_if_needed = lambda **kw: None
    ext._update_weights = lambda *a, **kw: None

    ownership_calls: list[bool] = []

    def _fake_ownership(*, include_rank_local: bool = True):
        ownership_calls.append(include_rank_local)
        out = {
            "tp_size": 2,
            "tp_rank": 0,
            "pp_size": 2,
            "pp_rank": 1,
            "ep_size": 2,
            "ep_rank": 1,
            "layer_range": (16, 32),
            "local_experts": {16: [2, 3]},
        }
        if include_rank_local:
            out["wire_formats"] = ["named_tensors", "rank_local_named_tensors"]
            out["slices"] = {"q.weight": {"full_shape": [8, 8], "box": [[0, 4], [0, 8]]}}
        return out

    ext.get_weight_ownership = _fake_ownership

    class _RecordingReceiver:
        def __init__(self):
            self.layout_bound_val = "unset"
            self.apply_kwargs: dict[str, Any] = {}

        def bind_layout(self, fn):
            self.layout_bound_val = fn()

        def apply(self, **kwargs):
            self.apply_kwargs = dict(kwargs)

    rx = _RecordingReceiver()
    ext._sharded_p2p_receiver = rx

    # Layerwise reload (direct_reload_active == False) must clone ring views, skip rank-local
    # slicing, and preserve EP/PP ownership filtering.
    ext._iter_all_models = lambda: [SimpleNamespace(_direct_reload_begun=False)]
    env = ext.sharded_p2p_rpc("apply", {"global_steps": 1})
    assert env == {"ok": True, "result": None}
    assert ownership_calls == [False]
    assert rx.layout_bound_val["local_experts"] == {16: [2, 3]}
    assert rx.layout_bound_val["layer_range"] == (16, 32)
    assert "slices" not in rx.layout_bound_val
    assert rx.layout_bound_val["wire_formats"] == ["named_tensors"]
    assert rx.apply_kwargs["clone_device_views"] is True

    # EPLB (NotImplementedError from get_weight_ownership) still falls back to None.
    ext.get_weight_ownership = lambda *, include_rank_local=True: (_ for _ in ()).throw(NotImplementedError("EPLB"))
    env = ext.sharded_p2p_rpc("apply", {"global_steps": 2})
    assert env == {"ok": True, "result": None}
    assert rx.layout_bound_val is None

    # Mixed main (direct) + MTP drafter (layerwise) must still clone ring views.
    ext.get_weight_ownership = _fake_ownership
    ext._iter_all_models = lambda: [
        SimpleNamespace(_direct_reload_begun=True),
        SimpleNamespace(_direct_reload_begun=False),
    ]
    env = ext.sharded_p2p_rpc("apply", {"global_steps": 3})
    assert env == {"ok": True, "result": None}
    assert rx.apply_kwargs["clone_device_views"] is True

    # All models in direct reload mode avoid cloning views and keep rank-local slices.
    ext._is_vllm_layerwise_reload = lambda: False
    ext._iter_all_models = lambda: [SimpleNamespace(_direct_reload_begun=True)]
    env = ext.sharded_p2p_rpc("apply", {"global_steps": 4})
    assert env == {"ok": True, "result": None}
    assert ownership_calls[-1] is True
    assert "slices" in rx.layout_bound_val
    assert rx.apply_kwargs["clone_device_views"] is False


def test_vllm_worker_extension_binds_layout_inside_reload_context():
    from contextlib import contextmanager

    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm.utils.vllm_utils import vLLMColocateWorkerExtension

    events: list[str] = []

    @contextmanager
    def _reload_ctx():
        events.append("enter_reload")
        try:
            yield False
        finally:
            events.append("exit_reload")

    ext = object.__new__(vLLMColocateWorkerExtension)
    ext._is_engram_model = False
    ext._ensure_device = lambda: torch.device("cpu")
    ext._weight_reload_context = _reload_ctx
    ext._get_sharded_p2p_layout = lambda: (events.append("get_layout") or None)
    ext._sync_engram_weights_if_needed = lambda **kw: None
    ext._update_weights = lambda *a, **kw: None

    class _OrderReceiver:
        def bind_layout(self, fn):
            events.append("bind_layout")
            fn()

        def apply(self, **kwargs):
            events.append("apply")

    ext._sharded_p2p_receiver = _OrderReceiver()
    env = ext.sharded_p2p_rpc("apply", {"global_steps": 1})
    assert env == {"ok": True, "result": None}
    assert events == ["enter_reload", "bind_layout", "get_layout", "apply", "exit_reload"]


def test_direct_sharded_p2p_omitted_global_steps_uses_shared_monotonic_sync_id():
    srv0 = _FakeRolloutServer("s0", world_size=2)
    reps = [_FakeReplica(srv0, RolloutMode.STANDALONE)]
    actor_wg = _FakeActorWG(world_size=2)
    mgr = _make_manager(actor_wg, reps)

    mgr.update_weights(global_steps=1)
    mgr.update_weights()
    mgr.update_weights(global_steps=5)
    mgr.update_weights()

    apply_payloads = [payload for name, payload in srv0.events if name == "rpc:apply"]
    assert [p["global_steps"] for p in apply_payloads] == [1, 2, 5, 6]
    assert [payload for name, payload in srv0.events if name == "set_global_steps"] == [] or srv0.global_steps == 5


def test_direct_sharded_p2p_failure_cancels_peer_and_finalizes():
    # 1) Step 2 failure (duplicate peer_id) still runs best-effort finalize on trainers & rollouts.
    srv_dup = _FakeRolloutServer("sdup", world_size=2, duplicate_peer_id="dup-peer")
    actor_dup = _FakeActorWG(world_size=1)
    mgr_dup = _make_manager(actor_dup, [_FakeReplica(srv_dup, RolloutMode.HYBRID)])
    with pytest.raises(RuntimeError, match="duplicate peer_id"):
        mgr_dup.update_weights(global_steps=1)
    assert "finalize" in actor_dup.calls
    assert any(name == "rpc:finalize" for name, _ in srv_dup.events)

    # 2) Step 4 trainer crash cancels pending rollout apply task immediately and finalizes both sides.
    rollout_cancelled = False

    class _HangingApplyServer(_FakeRolloutServer):
        async def _dispatch_sharded_p2p(self, op: str, payload: dict[str, Any]):
            nonlocal rollout_cancelled
            if op == "apply":
                self.events.append((f"rpc:{op}", payload))
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    rollout_cancelled = True
                    raise
            return await super()._dispatch_sharded_p2p(op, payload)

    class _FailingTrainerWG(_FakeActorWG):
        def update_weights(self, global_steps=None, mode: str = "auto"):
            self.calls.append(f"update_weights:{mode}")

            async def _boom():
                await asyncio.sleep(0.01)
                raise RuntimeError("trainer step 4 crash")

            return [_boom() for _ in range(self.world_size)]

    srv_hang = _HangingApplyServer("shang", world_size=2)
    actor_fail = _FailingTrainerWG(world_size=2)
    mgr_fail = _make_manager(actor_fail, [_FakeReplica(srv_hang, RolloutMode.HYBRID)])

    with pytest.raises(RuntimeError, match="trainer step 4 crash"):
        mgr_fail.update_weights(global_steps=2)

    assert rollout_cancelled is True
    assert "finalize" in actor_fail.calls
    assert any(name == "rpc:finalize" for name, _ in srv_hang.events)


def test_sharded_p2p_alloc_one_buffer_disables_expandable_segments_without_cupy(monkeypatch):
    import builtins

    orig_import = builtins.__import__

    def _no_cupy(name, *args, **kwargs):
        if name == "cupy" or name.startswith("cupy."):
            raise ImportError("simulated missing cupy")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_cupy)

    events: list[str] = []

    class _FakePlatform:
        device_name = "cuda"

        def set_allocator_settings(self, settings: str) -> None:
            events.append(f"set:{settings}")

        def empty_cache(self) -> None:
            events.append("empty_cache")

        def alloc_p2p_device(self, nbytes: int) -> torch.Tensor:
            events.append(f"alloc:{nbytes}")
            return torch.empty(nbytes, dtype=torch.uint8, device="cpu")

    ce = ShardedP2PCheckpointEngine(bucket_size=64, is_master=True, device="cuda", p2p_backend="loopback")
    plat = _FakePlatform()

    # When expandable_segments is enabled, toggle False + flush cached expandable blocks around alloc.
    monkeypatch.setattr(ShardedP2PCheckpointEngine, "_cuda_expandable_segments_enabled", staticmethod(lambda: True))
    buf = ce._alloc_one_buffer(64, plat, is_loopback=False)
    assert buf.numel() == 64
    assert events == [
        "set:expandable_segments:False",
        "empty_cache",
        "alloc:64",
        "set:expandable_segments:True",
    ]

    # When expandable_segments is disabled, do not touch allocator settings.
    events.clear()
    monkeypatch.setattr(ShardedP2PCheckpointEngine, "_cuda_expandable_segments_enabled", staticmethod(lambda: False))
    buf = ce._alloc_one_buffer(64, plat, is_loopback=False)
    assert buf.numel() == 64
    assert events == ["alloc:64"]


def test_sharded_p2p_finalize_flushes_device_cache_even_without_reregister(monkeypatch):
    """Colocated ephemeral finalize() flushes cached device HBM even when transport keeps staging buffers."""
    import verl.checkpoint_engine.sharded_p2p_checkpoint_engine as mod

    events: list[str] = []

    class _FakePlatform:
        def is_available(self) -> bool:
            return True

        def synchronize(self) -> None:
            events.append("sync")

        def empty_cache(self) -> None:
            events.append("empty_cache")

    ce = ShardedP2PCheckpointEngine(
        bucket_size=64, is_master=True, device="cpu", p2p_backend="loopback", ephemeral_buffers=True
    )
    try:
        ce.prepare()
        ce.p2p.supports_reregister = False
        monkeypatch.setattr(mod, "get_platform", lambda: _FakePlatform())
        ce.finalize()
        assert len(ce.bufs) == ce.num_buffers
        assert events == ["sync", "empty_cache"]
    finally:
        ce.close()


def test_receiver_dispatch_control_op_rejects_unknown_op():
    rx = ShardedP2PWeightReceiver()
    with pytest.raises(ValueError, match="Unknown sharded_p2p control op"):
        rx.dispatch_control_op("bogus", {})


def test_vllm_server_dispatch_envelopes_and_hybrid_backend_resolution():
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer

    assert (
        resolve_hybrid_weight_sync_backend(
            SimpleNamespace(
                name="vllm",
                checkpoint_engine=SimpleNamespace(backend="sharded_p2p"),
                disaggregation=SimpleNamespace(enabled=False),
            )
        )
        == "sharded_p2p"
    )

    async def _run():
        srv = object.__new__(vLLMHttpServer)
        srv.node_rank = 0

        async def _ok_rpc(method, args=()):
            assert method == "sharded_p2p_rpc"
            return [{"ok": True, "result": {"peer_id": "w0"}}, {"ok": True, "result": {"peer_id": "w1"}}]

        srv.collective_rpc = _ok_rpc
        assert await srv._dispatch_sharded_p2p("prepare", {}) == [{"peer_id": "w0"}, {"peer_id": "w1"}]

        async def _fail_rpc(method, args=()):
            return [{"ok": False, "error": "rank0 boom"}, {"ok": True, "result": None}]

        srv.collective_rpc = _fail_rpc
        with pytest.raises(RuntimeError, match="rank0 boom"):
            await srv._dispatch_sharded_p2p("apply", {})

    asyncio.run(_run())


def test_receive_buckets_loopback_ring_wrap_multi_bucket_and_callback_error():
    """Exercise ShardedP2PCheckpointEngine.receive_buckets over real loopback transport:
    ring wraparound (num_buffers=2, >2 buckets), multi-bucket tensor reassembly, and callback error before ACK."""
    from verl.workers.engine.spec import BlockPlacement, ShardSpec

    class _ShardTrainer:
        def __init__(self, tensors: dict[str, torch.Tensor], rank: int, world_size: int) -> None:
            self.tensors = tensors
            self.rank = rank
            self.world_size = world_size

        def get_per_tensor_param_shard(self):
            def _gen():
                for name, full in self.tensors.items():
                    rows = full.shape[0] // self.world_size
                    start = self.rank * rows
                    local = full[start : start + rows].contiguous()
                    place = BlockPlacement(
                        local_shape=(rows, *full.shape[1:]),
                        global_offset=(start, *([0] * (full.ndim - 1))),
                        full_shape=tuple(full.shape),
                    )
                    yield name, local, ShardSpec(full_shape=tuple(full.shape), place=place, contributes=True)

            return _gen(), None

    torch.manual_seed(0)
    full_tensors = {
        "w_small_0": torch.randn(4, 32, dtype=torch.float32),  # 512 B
        "w_small_1": torch.randn(4, 32, dtype=torch.float32),  # 512 B
        "w_multi": torch.randn(4, 80, dtype=torch.float32),  # 1280 B (> bucket_size=512 -> spans 3 buckets)
        "w_tail": torch.randn(2, 16, dtype=torch.float32),  # 128 B
    }

    def _build_pair():
        trainers = [
            ShardedP2PCheckpointEngine(
                bucket_size=512,
                is_master=(r == 0),
                device="cpu",
                p2p_backend="loopback",
                num_buffers=2,
                rollout_dtype="float32",
            )
            for r in range(2)
        ]
        gen = ShardedP2PCheckpointEngine(
            bucket_size=512,
            is_master=False,
            device="cpu",
            p2p_backend="loopback",
            num_buffers=2,
            rollout_dtype="float32",
        )
        metas = [t.prepare() for t in trainers] + [gen.prepare()]
        tkw, gkw = ShardedP2PCheckpointEngine.build_topology(2, 1, metas)
        for i, t in enumerate(trainers):
            t.init_process_group(**{k: v[i] for k, v in tkw.items()})
        gen.init_process_group(**{k: v[0] for k, v in gkw.items()})
        return trainers, gen

    async def _run_happy_path():
        trainers, gen = _build_pair()
        models = [_ShardTrainer(full_tensors, r, 2) for r in range(2)]
        received: dict[str, torch.Tensor] = {}
        bucket_calls: list[list[str]] = []

        def _on_bucket(batch: list[tuple[str, torch.Tensor]]) -> None:
            bucket_calls.append([name for name, _ in batch])
            for name, tensor in batch:
                received[name] = tensor.clone()

        try:
            await asyncio.gather(
                *[t.send_weights(m, global_steps=1) for t, m in zip(trainers, models, strict=True)],
                gen.receive_buckets(global_steps=1, on_bucket=_on_bucket),
            )
        finally:
            for eng in (*trainers, gen):
                eng.finalize()
                eng.close()

        assert len(bucket_calls) >= 3  # wraps around num_buffers=2
        assert set(received.keys()) == set(full_tensors.keys())
        for name, expected in full_tensors.items():
            assert torch.equal(received[name], expected), f"mismatch on {name}"

    async def _run_callback_error_skips_ack():
        trainers, gen = _build_pair()
        models = [_ShardTrainer(full_tensors, r, 2) for r in range(2)]
        sent_acks: list[bytes] = []
        orig_send_notif = gen.channel.send_notif

        def _spy_send_notif(peer_name: str, payload: bytes) -> None:
            if payload.startswith(b"ACK"):
                sent_acks.append(payload)
            orig_send_notif(peer_name, payload)

        gen.channel.send_notif = _spy_send_notif

        def _failing_on_bucket(_batch: list[tuple[str, torch.Tensor]]) -> None:
            raise RuntimeError("on_bucket boom")

        send_tasks = [
            asyncio.create_task(t.send_weights(m, global_steps=1)) for t, m in zip(trainers, models, strict=True)
        ]
        try:
            with pytest.raises(RuntimeError, match="on_bucket boom"):
                await gen.receive_buckets(global_steps=1, on_bucket=_failing_on_bucket)
            assert sent_acks == []
        finally:
            for task in send_tasks:
                task.cancel()
            await asyncio.gather(*send_tasks, return_exceptions=True)
            for eng in (*trainers, gen):
                eng.finalize()
                eng.close()

    asyncio.run(_run_happy_path())
    asyncio.run(_run_callback_error_skips_ack())


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False
