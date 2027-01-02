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
"""CPU unit tests for direct server-driven unified one-sided READ ShardedP2P orchestration."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from verl.checkpoint_engine.base import CheckpointEngineManager
from verl.checkpoint_engine.sharded_p2p import (
    ShardedP2PTargetMeta,
    ShardedP2PWeightReceiver,
)
from verl.checkpoint_engine.sharded_p2p.publisher import StreamPublisher
from verl.checkpoint_engine.sharded_p2p.puller import StreamPuller
from verl.checkpoint_engine.sharded_p2p.transport import (
    _cuda_expandable_segments_enabled,
    allocate_buffer,
)
from verl.checkpoint_engine.sharded_p2p_checkpoint_engine import ShardedP2PCheckpointEngine
from verl.plugin.platform.p2p import RemoteRegion
from verl.workers.config import CheckpointEngineConfig
from verl.workers.engine.hf_shard import ExportGroup, HFShardMeta
from verl.workers.rollout.replica import (
    RolloutMode,
    collect_rollout_pool_targets,
    resolve_hybrid_weight_sync_backend,
)
from verl.workers.rollout.server import BaseRolloutHttpServer


def _make_target_meta(
    rank: int,
    peer_id: str,
    port: int = 5500,
    *,
    cached_plan_id: str | None = None,
) -> ShardedP2PTargetMeta:
    return ShardedP2PTargetMeta(
        rank=rank,
        peer_id=peer_id,
        p2p_info=f"p2p-{peer_id}".encode(),
        regions=[
            RemoteRegion(peer=peer_id, addr=0x1000, nbytes=1024, kind="host", dev_id=0),
            RemoteRegion(peer=peer_id, addr=0x2000, nbytes=1024, kind="host", dev_id=0),
        ],
        zmq_addr=f"tcp://127.0.0.1:{port}",
        bucket_size=1024,
        num_buffers=2,
        publish_mode="stream",
        cached_plan_id=cached_plan_id,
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
        duplicate_peer_id: str | None = None,
        wrong_worker_count: bool = False,
        hang_op: str | None = None,
        timeline: list[str] | None = None,
    ):
        super().__init__(node_rank=0)
        self.name = name
        self.world_size = world_size
        self.fail_op = fail_op
        self.duplicate_peer_id = duplicate_peer_id
        self.wrong_worker_count = wrong_worker_count
        self.hang_op = hang_op
        self.timeline = timeline if timeline is not None else []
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
        self.timeline.append(f"rollout:{op}")
        if self.hang_op == op:
            await asyncio.sleep(60)
        if self.fail_op == op:
            raise RuntimeError(f"{self.name}: injected failure on {op}")
        if op == "prepare":
            self.prepared_kwargs.append(dict(payload.get("engine_kwargs") or {}))
            count = self.world_size - 1 if self.wrong_worker_count else self.world_size
            cached_pid = getattr(self, "cached_plan_id", None)
            return [
                {
                    "peer_id": self.duplicate_peer_id or f"{self.name}:rank{r}",
                    "reader_index": r,
                    "plan_id": cached_pid,
                }
                for r in range(count)
            ]
        if op == "init":
            if payload.get("stream_plan") is not None and payload.get("plan_id") is not None:
                self.cached_plan_id = payload["plan_id"]
            return [None] * self.world_size
        return [None] * self.world_size

    async def resume_weights(self):
        self.events.append(("resume_weights", None))

    async def clear_kv_cache(self):
        self.events.append(("clear_kv_cache", None))

    async def release_kv_cache(self):
        self.events.append(("release_kv_cache", None))

    async def resume_kv_cache(self):
        self.events.append(("resume_kv_cache", None))

    async def set_global_steps(self, global_steps: int):
        self.events.append(("set_global_steps", global_steps))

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
    def __init__(
        self,
        world_size: int = 2,
        *,
        fail_update: bool = False,
        hang_update: bool = False,
        timeline: list[str] | None = None,
    ):
        self.world_size = world_size
        self.fail_update = fail_update
        self.hang_update = hang_update
        self.timeline = timeline if timeline is not None else []
        self.calls: list[str] = []
        self.ce_calls: list[tuple[list[str], dict[str, Any]]] = []
        self.plan_calls: int = 0
        self.plan_force_flags: list[bool] = []
        self.seen_steps: list[int | None] = []
        self.cached_plan_ids: list[str | None] = [None] * world_size

    def plan_sharded_p2p(self, force_replan: bool = False):
        self.plan_calls += 1
        self.plan_force_flags.append(bool(force_replan))
        return [
            [
                ExportGroup(
                    "w",
                    (
                        HFShardMeta(
                            "model.layers.0.self_attn.q_proj.weight", (8, 4), torch.bfloat16, (r * 4, 0), (4, 4)
                        ),
                    ),
                    collective=False,
                )
            ]
            for r in range(self.world_size)
        ]

    def execute_checkpoint_engine(self, method: list[str], **kwargs):
        op = method[0]
        self.calls.append(op)
        self.timeline.append(f"trainer:{op}")
        self.ce_calls.append((list(method), dict(kwargs)))

        async def _rank_task(rank: int):
            if op == "prepare":
                return _make_target_meta(
                    rank,
                    f"trainer:rank{rank}",
                    5000 + rank,
                    cached_plan_id=self.cached_plan_ids[rank],
                )
            if op == "init_process_group":
                plan_ids = kwargs.get("plan_id")
                if plan_ids is not None:
                    self.cached_plan_ids[rank] = plan_ids[rank]
                return None
            if op == "finalize":
                return None
            raise ValueError(op)

        return [_rank_task(r) for r in range(self.world_size)]

    def update_weights(self, global_steps: int | None = None, mode: str = "auto"):
        self.calls.append(f"update_weights:{mode}:{global_steps}")
        self.seen_steps.append(global_steps)
        self.timeline.append(f"trainer:update_weights:{global_steps}")

        async def _rank_task(rank: int):
            if self.hang_update:
                await asyncio.sleep(60)
            if self.fail_update and rank == 0:
                raise RuntimeError("trainer rank 0 exploded")
            return {"windows": 1}

        return [_rank_task(r) for r in range(self.world_size)]


def _make_manager(actor_wg: _FakeActorWG, replicas: list[_FakeReplica]) -> CheckpointEngineManager:
    cfg = CheckpointEngineConfig(
        backend="sharded_p2p",
        update_weights_bucket_megabytes=1,
        engine_kwargs={"sharded_p2p": {"device": "cpu", "p2p_backend": "loopback"}},
    )
    mgr = CheckpointEngineManager.__new__(CheckpointEngineManager)
    mgr.config = cfg
    mgr.backend = "sharded_p2p"
    mgr.backend_cls = ShardedP2PCheckpointEngine
    mgr.actor_wg = actor_wg
    mgr.replicas = replicas
    mgr._rollout = None
    mgr._update_ticket = None
    mgr._direct_sync_step = 0
    return mgr


def test_direct_sharded_p2p_colocated_lifecycle_and_plan_caching():
    """Colocated stream sync wakes weights, caches cold plan across steps, sets ephemeral_buffers=True, resumes KV."""
    srv = _FakeRolloutServer("coloc", world_size=2)
    rep = _FakeReplica(srv, RolloutMode.HYBRID)
    actor = _FakeActorWG(world_size=2)
    mgr = _make_manager(actor, [rep])

    mgr.update_weights(global_steps=1)
    mgr.update_weights(global_steps=2)

    # Cold planning hook called ONCE across 2 weight sync steps!
    assert actor.plan_calls == 1
    assert srv.prepared_kwargs[0]["ephemeral_buffers"] is True

    names = [e[0] for e in srv.events]
    assert names[:6] == [
        "resume_weights",
        "rpc:prepare",
        "rpc:init",
        "rpc:apply",
        "rpc:finalize",
        "resume_kv_cache",
    ]
    assert "clear_kv_cache" in names
    assert ("set_global_steps", 1) in srv.events
    assert ("set_global_steps", 2) in srv.events


def test_direct_sharded_p2p_standalone_lifecycle():
    """Standalone stream sync aborts, releases KV, syncs with ephemeral_buffers=False, resumes KV & generation."""
    srv = _FakeRolloutServer("standalone", world_size=2)
    rep = _FakeReplica(srv, RolloutMode.STANDALONE)
    actor = _FakeActorWG(world_size=2)
    mgr = _make_manager(actor, [rep])

    mgr.update_weights(global_steps=5)

    assert actor.plan_calls == 1
    assert srv.prepared_kwargs[0]["ephemeral_buffers"] is False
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
        "set_global_steps",
        "resume_generation",
    ]


def test_direct_sharded_p2p_failure_cancels_hanging_peer_and_finalizes_rollout_before_trainer():
    """FIRST_EXCEPTION cancels the hanging peer immediately and finalizes rollout before trainer."""
    timeline: list[str] = []
    srv = _FakeRolloutServer("hang", world_size=2, hang_op="apply", timeline=timeline)
    actor = _FakeActorWG(world_size=2, fail_update=True, timeline=timeline)
    mgr = _make_manager(actor, [_FakeReplica(srv, RolloutMode.STANDALONE)])

    with pytest.raises(RuntimeError, match="trainer rank 0 exploded"):
        mgr.update_weights(global_steps=1)

    assert "rollout:finalize" in timeline
    assert "trainer:finalize" in timeline
    assert timeline.index("rollout:finalize") < timeline.index("trainer:finalize")

    # Symmetric case: rollout fails while trainer hangs
    timeline2: list[str] = []
    srv2 = _FakeRolloutServer("boom", world_size=2, fail_op="apply", timeline=timeline2)
    actor2 = _FakeActorWG(world_size=2, hang_update=True, timeline=timeline2)
    mgr2 = _make_manager(actor2, [_FakeReplica(srv2, RolloutMode.STANDALONE)])

    with pytest.raises(RuntimeError, match="injected failure on apply"):
        mgr2.update_weights(global_steps=2)

    assert "rollout:finalize" in timeline2
    assert "trainer:finalize" in timeline2
    assert timeline2.index("rollout:finalize") < timeline2.index("trainer:finalize")


def test_direct_sharded_p2p_mixed_global_steps_are_monotonic():
    """Mixed omitted and explicit global_steps advance monotonically (1, 2, 5, 6) without reusing IDs."""
    srv = _FakeRolloutServer("mono", world_size=2)
    actor = _FakeActorWG(world_size=2)
    mgr = _make_manager(actor, [_FakeReplica(srv, RolloutMode.HYBRID)])

    mgr.update_weights(global_steps=None)
    mgr.update_weights(global_steps=None)
    mgr.update_weights(global_steps=5)
    mgr.update_weights(global_steps=None)

    assert actor.seen_steps == [1, 2, 5, 6]

    eng = ShardedP2PCheckpointEngine(bucket_size=1024, device="cpu", p2p_backend="loopback")
    assert [eng._next_session_id(s) for s in (None, None, 5, None)] == [1, 2, 5, 6]


def test_direct_sharded_p2p_rejects_duplicate_peer_id_and_worker_count_mismatch():
    """Duplicate peer_ids or mismatched worker counts from server prepare fail loudly."""
    srv_dup = _FakeRolloutServer("dup", world_size=2, duplicate_peer_id="same-id")
    mgr_dup = _make_manager(_FakeActorWG(2), [_FakeReplica(srv_dup, RolloutMode.STANDALONE)])
    with pytest.raises(RuntimeError, match="duplicate peer_id"):
        mgr_dup.update_weights(global_steps=1)

    srv_bad = _FakeRolloutServer("bad", world_size=2, wrong_worker_count=True)
    mgr_bad = _make_manager(_FakeActorWG(2), [_FakeReplica(srv_bad, RolloutMode.STANDALONE)])
    with pytest.raises(RuntimeError, match="expected replica_world_size=2"):
        mgr_bad.update_weights(global_steps=1)


@pytest.mark.parametrize("bad_key", ["ownership", "rollout_dtype", "align", "ack_timeout_s", "notif_timeout_s"])
def test_legacy_write_kwargs_are_rejected(bad_key):
    """Obsolete PR #8395 / #9560 WRITE kwargs fail fast instead of leaking into p2p_options."""
    with pytest.raises(ValueError, match=bad_key):
        ShardedP2PCheckpointEngine(bucket_size=1024, device="cpu", p2p_backend="loopback", **{bad_key: "x"})

    rec = ShardedP2PWeightReceiver()
    with pytest.raises(ValueError, match=bad_key):
        rec.dispatch_control_op(
            "prepare",
            {"bucket_size": 1024, "engine_kwargs": {"device": "cpu", "p2p_backend": "loopback", bad_key: "x"}},
        )


def test_receiver_control_ops_and_close_idempotent():
    """ShardedP2PWeightReceiver prepare/finalize/close lifecycle is clean and idempotent."""
    rec = ShardedP2PWeightReceiver()
    meta = rec.dispatch_control_op(
        "prepare",
        {"bucket_size": 1024, "engine_kwargs": {"device": "cpu", "p2p_backend": "loopback"}},
    )
    assert "peer_id" in meta
    rec.dispatch_control_op("finalize", {})
    rec.dispatch_control_op("close", {})
    rec.dispatch_control_op("close", {})


def test_allocate_buffer_toggles_cuda_expandable_segments_without_cupy(monkeypatch):
    """CUDA staging allocation toggles expandable_segments False -> empty_cache -> alloc -> True."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,expandable_segments:True")
    assert _cuda_expandable_segments_enabled() is True

    calls: list[Any] = []
    fake_platform = SimpleNamespace(
        is_available=lambda: True,
        device_name="cuda",
        set_allocator_settings=lambda s: calls.append(("set", s)),
        empty_cache=lambda: calls.append(("empty_cache",)),
        alloc_p2p_device=lambda nbytes: (calls.append(("alloc", nbytes)), torch.zeros(nbytes, dtype=torch.uint8))[1],
    )
    monkeypatch.setattr("verl.checkpoint_engine.sharded_p2p.transport.get_platform", lambda: fake_platform)

    buf = allocate_buffer(64, "cuda")
    assert buf.shape == (64,)
    assert calls == [
        ("set", "expandable_segments:False"),
        ("empty_cache",),
        ("alloc", 64),
        ("set", "expandable_segments:True"),
    ]


def test_ephemeral_finalize_flushes_device_cache_and_warns_once_when_reregister_unsupported(monkeypatch, caplog):
    """Ephemeral finalize synchronizes + empties device cache and warns once on supports_reregister=False."""
    events: list[str] = []
    fake_platform = SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda: events.append("sync"),
        empty_cache=lambda: events.append("empty_cache"),
    )
    monkeypatch.setattr("verl.checkpoint_engine.sharded_p2p.publisher.get_platform", lambda: fake_platform)
    monkeypatch.setattr("verl.checkpoint_engine.sharded_p2p.puller.get_platform", lambda: fake_platform)

    class _FakeHixlEngine:
        supports_reregister = False

        def quiesce(self):
            events.append("quiesce")

    pub = StreamPublisher(bucket_size=64, device="cpu", p2p_backend="loopback", ephemeral_buffers=True)
    pub._p2p = _FakeHixlEngine()
    pub._buffers = [torch.zeros(64, dtype=torch.uint8)]
    pub._mems = [object()]

    puller = StreamPuller(bucket_size=64, device="cpu", p2p_backend="loopback", ephemeral_buffers=True)
    puller._p2p = _FakeHixlEngine()
    puller._recv_bufs = [torch.zeros(64, dtype=torch.uint8)]
    puller._recv_mems = [object()]

    with caplog.at_level(logging.WARNING):
        pub.finalize()
        pub.finalize()
        puller.finalize()
        puller.finalize()

    # Buffers kept allocated on supports_reregister=False, cache still flushed, warning emitted once each.
    assert len(pub._buffers) == 1
    assert len(puller._recv_bufs) == 1
    assert events.count("sync") == 4
    assert events.count("empty_cache") == 4
    assert sum("ephemeral_buffers=True is ignored" in rec.message for rec in caplog.records) == 2


def test_vllm_sharded_p2p_apply_runs_post_reload_engram_after_reload_context(monkeypatch):
    """post_reload_engram callback executes strictly after exiting _weight_reload_context()."""
    from tests.workers.rollout.test_vllm_weight_update_utils_on_cpu import vLLMColocateWorkerExtension

    events: list[str] = []

    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.device = torch.device("cpu")
    worker.model_runner = SimpleNamespace(model=torch.nn.Module(), vllm_config=SimpleNamespace())
    worker._sharded_p2p_receiver = SimpleNamespace(
        apply=lambda **kwargs: (events.append("apply"), {"pulled_bytes": 16})[1]
    )

    @contextlib.contextmanager
    def _reload_ctx():
        events.append("enter_reload")
        yield False
        events.append("exit_reload")

    worker._weight_reload_context = _reload_ctx
    worker._sync_engram_weights_if_needed = lambda *, received_engram_from_ipc: (
        events.append(f"check_engram:{received_engram_from_ipc}"),
        lambda: events.append("post_reload_engram"),
    )[1]

    res = worker.sharded_p2p_rpc("apply", {"global_steps": 7})
    assert res == {"ok": True, "result": {"pulled_bytes": 16}}
    assert events == ["enter_reload", "apply", "check_engram:False", "exit_reload", "post_reload_engram"]


def test_collect_pool_targets_and_hybrid_backend_resolution():
    srv = _FakeRolloutServer("r0", world_size=2)
    rep = _FakeReplica(srv, RolloutMode.HYBRID)
    targets = collect_rollout_pool_targets([rep])
    assert targets.supports_direct_sharded_p2p is True
    assert targets.replica_world_sizes == [2]
    rc_sp2p = SimpleNamespace(name="vllm", checkpoint_engine=SimpleNamespace(backend="sharded_p2p"))
    rc_nccl = SimpleNamespace(name="vllm", checkpoint_engine=SimpleNamespace(backend="nccl"))
    assert resolve_hybrid_weight_sync_backend(rc_sp2p) == "sharded_p2p"
    assert resolve_hybrid_weight_sync_backend(rc_nccl) == "naive"


def test_direct_sharded_p2p_caches_plan_id_slices_trainer_windows_and_handles_restart():
    """Step 1 sends compressed wire plan & rank-sliced windows; Step 2 omits both; replica restart resends."""
    srv = _FakeRolloutServer("cached", world_size=2)
    rep = _FakeReplica(srv, RolloutMode.HYBRID)
    actor = _FakeActorWG(world_size=2)
    mgr = _make_manager(actor, [rep])

    mgr.update_weights(global_steps=1)
    mgr.update_weights(global_steps=2)

    init_payloads = [p for name, p in srv.events if name == "rpc:init"]
    assert len(init_payloads) == 2
    assert init_payloads[0]["stream_plan"]["encoding"] == "json+zlib"
    assert isinstance(init_payloads[0]["stream_plan"]["data"], bytes)
    assert init_payloads[0]["plan_id"] == init_payloads[1]["plan_id"]
    assert "stream_plan" not in init_payloads[1]

    actor_inits = [kw for method, kw in actor.ce_calls if method == ["init_process_group", "init_process_group"]]
    assert len(actor_inits) == 2
    for r in range(2):
        assert len(actor_inits[0]["windows"][r]) >= 1
        assert len(actor_inits[0]["windows"][r][0].layouts) == 1
    assert actor_inits[1]["windows"] == [None, None]
    assert actor_inits[1]["plan_id"] == [init_payloads[0]["plan_id"]] * 2

    # Simulate rollout replica restart losing its cached plan_id -> Step 3 must resend stream_plan.
    srv.cached_plan_id = None
    mgr.update_weights(global_steps=3)
    init_payloads = [p for name, p in srv.events if name == "rpc:init"]
    assert len(init_payloads) == 3
    assert init_payloads[2]["stream_plan"]["encoding"] == "json+zlib"

    # Simulate trainer rank 1 restart losing its cached plan_id -> Step 4 collectively re-plans
    # across ALL trainer ranks with force_replan=True (avoiding Megatron WORLD collective divergence).
    prev_plan_calls = actor.plan_calls
    actor.cached_plan_ids[1] = None
    mgr.update_weights(global_steps=4)
    assert actor.plan_calls == prev_plan_calls + 1
    assert actor.plan_force_flags[-1] is True
    actor_inits = [kw for method, kw in actor.ce_calls if method == ["init_process_group", "init_process_group"]]
    assert actor_inits[-1]["windows"][0] is not None
    assert actor_inits[-1]["windows"][1] is not None
    init_payloads = [p for name, p in srv.events if name == "rpc:init"]
    assert init_payloads[-1]["stream_plan"]["encoding"] == "json+zlib"

    # Retrying at the same global_steps must advance session_id while keeping set_global_steps exact.
    mgr.update_weights(global_steps=4)
    apply_payloads = [p for name, p in srv.events if name == "rpc:apply"]
    assert apply_payloads[-2]["session_id"] == 4
    assert apply_payloads[-1]["session_id"] == 5
    assert apply_payloads[-1]["global_steps"] == 4
    assert [v for name, v in srv.events if name == "set_global_steps"][-2:] == [4, 4]


def test_direct_sharded_p2p_skips_trainer_finalize_when_rollout_finalize_fails():
    """If rollout finalize fails during error cleanup, trainer slabs must not be freed underneath readers."""
    srv = _FakeRolloutServer("fail-fin", world_size=2, fail_op="finalize")
    rep = _FakeReplica(srv, RolloutMode.HYBRID)
    actor = _FakeActorWG(world_size=2, fail_update=True)
    mgr = _make_manager(actor, [rep])

    with pytest.raises(RuntimeError, match="trainer rank 0 exploded"):
        mgr.update_weights(global_steps=1)

    assert "finalize" not in actor.calls


def test_receiver_invalidates_box_source_on_pref_or_plan_change():
    """ShardedP2PWeightReceiver invalidates cached _box_source when box_source pref or plan_id changes."""
    from verl.checkpoint_engine.sharded_p2p.installer import BoxSource

    rec = ShardedP2PWeightReceiver()
    rec.prepare(1024, {"device": "cpu", "p2p_backend": "loopback", "box_source": "full"})
    sentinel = BoxSource()
    rec._box_source = sentinel
    # Same box_source preference keeps cache intact
    rec.prepare(1024, {"device": "cpu", "p2p_backend": "loopback", "box_source": "full"})
    assert rec._box_source is sentinel
    # Changing box_source preference invalidates cached _box_source
    rec.prepare(1024, {"device": "cpu", "p2p_backend": "loopback", "box_source": "rank_local_bake"})
    assert rec._box_source is None

    # Changing plan_id in init() invalidates cached _box_source
    rec._box_source = sentinel
    rec.init(
        target_metas=[],
        stream_plan={"plan_id": "plan-v1", "windows": []},
        plan_id="plan-v1",
    )
    assert rec._box_source is None
    rec._box_source = sentinel
    rec.init(target_metas=[], stream_plan=None, plan_id="plan-v1")
    assert rec._box_source is sentinel
    rec.init(
        target_metas=[],
        stream_plan={"plan_id": "plan-v2", "windows": []},
        plan_id="plan-v2",
    )
    assert rec._box_source is None
    rec.close()
