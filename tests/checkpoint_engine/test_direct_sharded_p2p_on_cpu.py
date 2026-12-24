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
"""CPU unit tests for direct in-worker colocated ShardedP2PCheckpointEngine (vLLM)."""

from __future__ import annotations

import asyncio
import sys
import types
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch

from verl.checkpoint_engine.base import CheckpointEngineManager, RolloutPoolHandle
from verl.checkpoint_engine.sharded_p2p import ShardedP2PWeightReceiver
from verl.checkpoint_engine.sharded_p2p_checkpoint_engine import (
    RemoteRegion,
    ShardedP2PCheckpointEngine,
    ShardedP2PWorkerMeta,
)
from verl.workers.config import CheckpointEngineConfig

# ---------------------------------------------------------------------------
# Helpers & fakes
# ---------------------------------------------------------------------------


def _make_meta(peer_id: str, port: int = 12345) -> ShardedP2PWorkerMeta:
    return ShardedP2PWorkerMeta(
        peer_id=peer_id,
        p2p_info=b"\x00\x01nixl-meta-" + peer_id.encode("ascii"),
        regions=[RemoteRegion(peer=peer_id, addr=0x100000, nbytes=1024, kind="device", dev_id=0)],
        zmq_ip="10.0.0.1",
        zmq_port=port,
        bucket_size=1024,
        num_buffers=2,
        attempt=0,
    )


class _RemoteMethod:
    """Mimic a Ray actor method whose ``.remote(...)`` returns an awaitable."""

    def __init__(self, fn):
        self._fn = fn

    def remote(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


class _FakeServerHandle:
    """Fake Ray server actor handle implementing the direct sharded_p2p control contract."""

    def __init__(
        self,
        metas: list[ShardedP2PWorkerMeta],
        *,
        apply_error: BaseException | None = None,
    ) -> None:
        self.metas = metas
        self.apply_error = apply_error
        self.calls: list[tuple[str, Any]] = []

        self.wake_up = _RemoteMethod(self._wake_up)
        self.clear_kv_cache = _RemoteMethod(self._clear_kv_cache)
        self.set_global_steps = _RemoteMethod(self._set_global_steps)
        self.collective_rpc = _RemoteMethod(self._collective_rpc)

    async def _wake_up(self, tags: list[str] | None = None):
        self.calls.append((f"wake_up:{','.join(tags or [])}", tags))

    async def _clear_kv_cache(self):
        self.calls.append(("clear_kv_cache", None))

    async def _set_global_steps(self, step):
        self.calls.append(("set_global_steps", step))

    async def _collective_rpc(self, method: str, args: tuple[Any, ...] = ()):
        assert method == "sharded_p2p_rpc"
        op, payload = args
        self.calls.append((f"rpc:{op}", payload))
        if op == "prepare":
            return [m.to_wire_dict() for m in self.metas]
        if op == "apply" and self.apply_error is not None:
            raise self.apply_error
        return [None] * len(self.metas)


class _FakeActorWG:
    """Fake RayWorkerGroup for trainer workers."""

    def __init__(
        self,
        trainer_metas: list[ShardedP2PWorkerMeta],
        *,
        finalize_errors: list[BaseException | None] | None = None,
    ) -> None:
        self.trainer_metas = trainer_metas
        self.world_size = len(trainer_metas)
        self.finalize_errors = finalize_errors or [None] * self.world_size
        self.calls: list[tuple[str, Any]] = []

    def execute_checkpoint_engine(self, method: list[str], **kwargs):
        op = method[0]
        self.calls.append((f"ce:{op}", kwargs))
        if op == "prepare":
            return [asyncio.sleep(0, result=m) for m in self.trainer_metas]
        if op == "init_process_group":
            return [asyncio.sleep(0, result=None) for _ in range(self.world_size)]
        if op == "finalize":
            coros = []
            for err in self.finalize_errors:
                if err is not None:

                    async def _fail(e=err):
                        raise e

                    coros.append(_fail())
                else:
                    coros.append(asyncio.sleep(0, result=None))
            return coros
        raise AssertionError(f"Unexpected execute_checkpoint_engine op: {op}")

    def update_weights(self, global_steps=None, mode="auto"):
        self.calls.append(("update_weights", {"global_steps": global_steps, "mode": mode}))
        return [asyncio.sleep(0, result={"sync_time": 0.05}) for _ in range(self.world_size)]


@dataclass
class _FakePoolTargets:
    server_handles: list[Any]
    replica_world_sizes: list[int]
    wake_server_handles: list[Any]
    requires_global_steps: bool = False


class _FakeP2PEngine:
    def __init__(
        self,
        *,
        meta: ShardedP2PWorkerMeta,
        buckets: list[list[tuple[str, torch.Tensor]]] | None = None,
        device: str = "cuda",
        needs_rollout_layout: bool = True,
    ):
        self._meta = meta
        self._buckets = buckets or []
        self.device = device
        self.needs_rollout_layout = needs_rollout_layout
        self.prepared = False
        self.init_args: dict[str, Any] | None = None
        self.layout: dict[str, Any] | None = None
        self.finalized = 0
        self.closed = 0
        self.receive_delay = 0.0

    def prepare(self) -> ShardedP2PWorkerMeta:
        self.prepared = True
        return self._meta

    def init_process_group(self, **kwargs):
        self.init_args = kwargs

    def set_rollout_layout(self, layout: dict[str, Any] | None):
        self.layout = layout

    async def receive_buckets(self, global_steps, on_bucket):
        if self.receive_delay > 0:
            await asyncio.sleep(self.receive_delay)
        for batch in self._buckets:
            on_bucket(batch)

    def finalize(self):
        self.finalized += 1

    def close(self):
        self.closed += 1


# ---------------------------------------------------------------------------
# 1. Wire serialization & topology
# ---------------------------------------------------------------------------


def test_worker_meta_wire_roundtrip_and_topology():
    t0 = _make_meta("t0", port=1000)
    r0 = _make_meta("r0", port=23456)
    r1 = _make_meta("r1", port=23457)
    wire = r0.to_wire_dict()

    # Pure primitive wire representation (msgpack-safe).
    assert set(wire.keys()) == {
        "peer_id",
        "p2p_info",
        "regions",
        "zmq_ip",
        "zmq_port",
        "bucket_size",
        "num_buffers",
        "attempt",
    }
    assert isinstance(wire["p2p_info"], bytes)
    assert wire["regions"] == [{"peer": "r0", "addr": 0x100000, "nbytes": 1024, "kind": "device", "dev_id": 0}]
    assert ShardedP2PWorkerMeta.from_wire_dict(wire) == r0

    all_metas = [
        t0,
        ShardedP2PWorkerMeta.from_wire_dict(wire),
        ShardedP2PWorkerMeta.from_wire_dict(r1.to_wire_dict()),
    ]
    actor_kw, rollout_kw = ShardedP2PCheckpointEngine.build_topology(1, 2, all_metas)
    assert actor_kw["rank"] == [0]
    assert rollout_kw["rank"] == [0, 1]
    assert rollout_kw["world_size"] == [2, 2]
    assert rollout_kw["num_trainers"] == [1, 1]


# ---------------------------------------------------------------------------
# 2. ShardedP2PWeightReceiver lifecycle, guards, and real loopback E2E
# ---------------------------------------------------------------------------


def test_receiver_lifecycle_layout_and_clone_views():
    meta = _make_meta("worker-0")
    src_tensor = torch.arange(6, dtype=torch.float32)
    fake_ce = _FakeP2PEngine(meta=meta, buckets=[[("layer.0.weight", src_tensor)]])

    receiver = ShardedP2PWeightReceiver()
    with patch(
        "verl.checkpoint_engine.sharded_p2p.receiver.ShardedP2PCheckpointEngine",
        return_value=fake_ce,
    ) as mock_cls:
        wire = receiver.prepare(bucket_size=4096, engine_kwargs={"ephemeral_buffers": True, "transfer_backend": "nixl"})
        assert wire["peer_id"] == "worker-0"
        assert mock_cls.call_args.kwargs["ephemeral_buffers"] is True
        assert mock_cls.call_args.kwargs["is_master"] is False

    trainer_meta = _make_meta("trainer-0")
    receiver.init(
        world_size=2,
        num_trainers=1,
        peer_metas=[trainer_meta.to_wire_dict(), meta.to_wire_dict()],
        peer_rank_map={"worker-0": 1},
        attempt=3,
    )
    assert fake_ce.init_args is not None
    assert fake_ce.init_args["rank"] == 1
    assert fake_ce.init_args["world_size"] == 2
    assert fake_ce.init_args["attempt"] == 3

    received: list[tuple[str, torch.Tensor]] = []
    receiver.apply(
        device=torch.device("cpu"),
        on_bucket=lambda batch: received.extend(batch),
        get_layout=lambda: {"tp_size": 1, "tp_rank": 0},
        global_steps=7,
        clone_device_views=True,
    )
    assert fake_ce.layout == {"tp_size": 1, "tp_rank": 0}
    assert len(received) == 1
    assert received[0][0] == "layer.0.weight"
    assert torch.equal(received[0][1], src_tensor)
    # clone_device_views=True must produce an independent tensor storage
    assert received[0][1].data_ptr() != src_tensor.data_ptr()

    receiver.finalize()
    assert fake_ce.finalized == 1
    receiver.close()
    assert fake_ce.closed == 1


def test_receiver_poisoned_and_timeout_guards():
    fake_ce = _FakeP2PEngine(meta=_make_meta("worker-0"))
    fake_ce.receive_delay = 0.5
    receiver = ShardedP2PWeightReceiver()
    receiver._engine = fake_ce

    with pytest.raises(TimeoutError):
        receiver.apply(device=torch.device("cpu"), on_bucket=lambda _b: None, timeout_s=0.02)

    receiver.mark_poisoned("trainer finalize timed out")
    with pytest.raises(RuntimeError, match="poisoned"):
        receiver.prepare(bucket_size=1024, engine_kwargs={})
    # Must NEVER call ce.prepare() or drop engine on close() once poisoned.
    assert fake_ce.prepared is False
    with pytest.raises(RuntimeError, match="poisoned"):
        receiver.close()
    assert receiver.engine is fake_ce and fake_ce.closed == 0


@pytest.mark.asyncio
async def test_receiver_loopback_e2e_receive_buckets_and_oversized_tensor():
    """Real loopback E2E: trainer send_weights <-> ShardedP2PWeightReceiver.apply (receive_buckets).

    Exercises normal + oversized (> bucket_size) multi-bucket tensor reassembly and ephemeral_buffers
    release/reallocation across two consecutive sync steps.
    """
    from verl.workers.engine.spec import BlockPlacement, ShardSpec

    torch.manual_seed(42)
    bucket_size = 512
    weights = {
        "layer.small": torch.randn(8, 8, dtype=torch.bfloat16),  # 128 B < bucket_size
        "layer.oversized": torch.randn(32, 32, dtype=torch.bfloat16),  # 2048 B = 4 buckets
    }

    class _SimpleTrainerModel:
        model_config = types.SimpleNamespace(hf_config=types.SimpleNamespace(model_type="qwen3"))

        def get_per_tensor_param_shard(self):
            def _gen():
                for name, t in weights.items():
                    shape = tuple(t.shape)
                    place = BlockPlacement(local_shape=shape, global_offset=(0,) * t.ndim, full_shape=shape)
                    yield name, t.contiguous(), ShardSpec(full_shape=shape, place=place, contributes=True)

            return _gen(), None

    trainer = ShardedP2PCheckpointEngine(
        bucket_size=bucket_size,
        is_master=True,
        device="cpu",
        p2p_backend="loopback",
        ephemeral_buffers=True,
    )
    receiver = ShardedP2PWeightReceiver()
    try:
        for step in (1, 2):
            t_meta = trainer.prepare()
            r_wire = receiver.prepare(
                bucket_size=bucket_size,
                engine_kwargs={"device": "cpu", "p2p_backend": "loopback", "ephemeral_buffers": True},
            )
            r_meta = ShardedP2PWorkerMeta.from_wire_dict(r_wire)
            all_metas = [t_meta, r_meta]
            actor_kw, rollout_kw = ShardedP2PCheckpointEngine.build_topology(1, 1, all_metas)
            trainer.init_process_group(
                rank=actor_kw["rank"][0],
                world_size=actor_kw["world_size"][0],
                role="trainer",
                num_trainers=1,
                peers=actor_kw["peers"][0],
            )
            receiver.init(
                world_size=rollout_kw["world_size"][0],
                num_trainers=1,
                peer_metas=[m.to_wire_dict() for m in rollout_kw["peers"][0]],
                peer_rank_map={r_meta.peer_id: rollout_kw["rank"][0]},
            )

            received: dict[str, torch.Tensor] = {}

            def _on_bucket(batch: list[tuple[str, torch.Tensor]], out: dict[str, torch.Tensor] = received) -> None:
                for name, tensor in batch:
                    # Copy out of staging ring before receive_buckets ACKs the slot.
                    out[name] = tensor.clone()

            await asyncio.gather(
                trainer.send_weights(_SimpleTrainerModel(), global_steps=step),
                asyncio.to_thread(
                    receiver.apply,
                    device=torch.device("cpu"),
                    on_bucket=_on_bucket,
                    global_steps=step,
                    timeout_s=10.0,
                ),
            )
            assert set(received.keys()) == set(weights.keys())
            for name, expected in weights.items():
                assert torch.equal(received[name], expected), f"mismatch on {name} at step {step}"

            trainer.finalize()
            receiver.finalize()
            assert trainer.bufs == [] and trainer.reg_mems == []
            assert receiver.engine is not None and receiver.engine.bufs == [] and receiver.engine.reg_mems == []
    finally:
        trainer.close()
        receiver.close()


# ---------------------------------------------------------------------------
# 3. CheckpointEngineManager direct sharded_p2p orchestration
# ---------------------------------------------------------------------------


def _build_manager(
    *,
    is_colocated: bool,
    actor_wg: _FakeActorWG,
    servers: list[_FakeServerHandle],
    world_sizes: list[int],
    requires_global_steps: bool = False,
) -> CheckpointEngineManager:
    cfg = CheckpointEngineConfig(backend="sharded_p2p", update_weights_bucket_megabytes=64)
    mgr = CheckpointEngineManager(
        config=cfg,
        actor_wg=actor_wg,
        rollout=RolloutPoolHandle(MagicMock(), "hybrid" if is_colocated else "standalone"),
    )
    pool_targets = _FakePoolTargets(
        server_handles=servers,
        replica_world_sizes=world_sizes,
        wake_server_handles=servers,
        requires_global_steps=requires_global_steps,
    )
    mgr._pool_targets = AsyncMock(return_value=pool_targets)
    mgr.abort_replicas = AsyncMock()
    mgr.release_kv_cache_replicas = AsyncMock()
    mgr.resume_kv_cache_replicas = AsyncMock()
    mgr.resume_generation_replicas = AsyncMock()
    return mgr


@pytest.mark.asyncio
async def test_direct_sharded_p2p_colocate_happy_path():
    actor_wg = _FakeActorWG([_make_meta("t0", 1000), _make_meta("t1", 1001)])
    server = _FakeServerHandle([_make_meta("r0", 2000), _make_meta("r1", 2001)])
    mgr = _build_manager(is_colocated=True, actor_wg=actor_wg, servers=[server], world_sizes=[2])

    metrics = await mgr._update_weights_direct_sharded_p2p(global_steps=5)
    assert metrics["sync_time"] == pytest.approx(0.05)

    # Colocate sequence: wake_up(weights) -> prepare -> init -> apply -> finalize
    # -> clear_kv -> set_steps -> wake_up(kv_cache)
    call_names = [name for name, _ in server.calls]
    assert call_names == [
        "wake_up:weights",
        "rpc:prepare",
        "rpc:init",
        "rpc:apply",
        "rpc:finalize",
        "clear_kv_cache",
        "set_global_steps",
        "wake_up:kv_cache",
    ]
    assert mgr._weights_dirty is False
    assert mgr._applied_global_steps == 5
    # ephemeral_buffers defaulted to True in colocate mode
    assert dict(server.calls)["rpc:prepare"]["engine_kwargs"]["ephemeral_buffers"] is True
    # actor_wg.update_weights received mode="sharded_p2p"
    uw_call = [payload for name, payload in actor_wg.calls if name == "update_weights"][0]
    assert uw_call == {"global_steps": 5, "mode": "sharded_p2p"}
    # Standalone helpers were NOT called
    mgr.abort_replicas.assert_not_awaited()
    mgr.release_kv_cache_replicas.assert_not_awaited()
    mgr.resume_generation_replicas.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("is_colocated", [False, True])
async def test_sharded_p2p_dispatch_colocate_vs_standalone(is_colocated: bool):
    actor_wg = _FakeActorWG([_make_meta("t0", 1000)])
    server = _FakeServerHandle([_make_meta("r0", 2000)])
    mgr = _build_manager(is_colocated=is_colocated, actor_wg=actor_wg, servers=[server], world_sizes=[1])

    fake_ticket = MagicMock()
    fake_ticket.wait_committed = AsyncMock(return_value={"sync_time": 0.1})
    mgr.submit_update = AsyncMock(return_value=fake_ticket)
    mgr._update_weights_direct_sharded_p2p = AsyncMock(return_value={"sync_time": 0.05})

    res = await CheckpointEngineManager.update_weights.__wrapped__(mgr, global_steps=12)
    if is_colocated:
        assert res == {"sync_time": 0.05}
        mgr._update_weights_direct_sharded_p2p.assert_awaited_once_with(global_steps=12)
        mgr.submit_update.assert_not_awaited()
    else:
        assert res == {"sync_time": 0.1}
        mgr.submit_update.assert_awaited_once_with(global_steps=12)
        mgr._update_weights_direct_sharded_p2p.assert_not_awaited()


@pytest.mark.asyncio
async def test_direct_sharded_p2p_validation_guards():
    actor_wg = _FakeActorWG([_make_meta("t0", 1000)])

    # 1. Salt sync requires non-None global_steps.
    mgr_salt = _build_manager(
        is_colocated=True,
        actor_wg=actor_wg,
        servers=[_FakeServerHandle([_make_meta("r0", 2000)])],
        world_sizes=[1],
        requires_global_steps=True,
    )
    with pytest.raises(ValueError, match="salt"):
        await mgr_salt._update_weights_direct_sharded_p2p(global_steps=None)

    # 2. Mismatched worker count (expected 2, got 1).
    mgr_short = _build_manager(
        is_colocated=True,
        actor_wg=actor_wg,
        servers=[_FakeServerHandle([_make_meta("r0", 2000)])],
        world_sizes=[2],
    )
    with pytest.raises(RuntimeError, match="expected replica_world_size=2"):
        await mgr_short._update_weights_direct_sharded_p2p(global_steps=1)

    # 3. Duplicate peer_id across workers.
    mgr_dup = _build_manager(
        is_colocated=True,
        actor_wg=actor_wg,
        servers=[_FakeServerHandle([_make_meta("dup", 2000), _make_meta("dup", 2001)])],
        world_sizes=[2],
    )
    with pytest.raises(RuntimeError, match="duplicate peer_id"):
        await mgr_dup._update_weights_direct_sharded_p2p(global_steps=1)


@pytest.mark.asyncio
async def test_direct_sharded_p2p_error_quiesced_trainers_releases_receiver_but_stays_dirty():
    actor_wg = _FakeActorWG([_make_meta("t0", 1000)])
    server = _FakeServerHandle([_make_meta("r0", 2000)], apply_error=RuntimeError("boom in apply"))
    mgr = _build_manager(is_colocated=True, actor_wg=actor_wg, servers=[server], world_sizes=[1])

    with pytest.raises(RuntimeError, match="boom in apply"):
        await mgr._update_weights_direct_sharded_p2p(global_steps=3)

    # Trainers finalized cleanly -> receiver finalize WAS called, manager NOT poisoned, dirty stays True.
    assert mgr._poisoned is False
    assert mgr._weights_dirty is True
    assert ("rpc:finalize", {}) in server.calls
    assert not any(name == "rpc:mark_poisoned" for name, _ in server.calls)


@pytest.mark.asyncio
async def test_direct_sharded_p2p_error_unquiesced_trainer_poisons_and_skips_receiver_finalize():
    actor_wg = _FakeActorWG(
        [_make_meta("t0", 1000), _make_meta("t1", 1001)],
        finalize_errors=[None, RuntimeError("trainer stuck in DMA")],
    )
    server = _FakeServerHandle([_make_meta("r0", 2000)], apply_error=RuntimeError("apply failed"))
    mgr = _build_manager(is_colocated=True, actor_wg=actor_wg, servers=[server], world_sizes=[1])

    with pytest.raises(RuntimeError, match="apply failed"):
        await mgr._update_weights_direct_sharded_p2p(global_steps=4)

    # Trainer finalize failed -> MUST poison, MUST NOT release receiver staging buffers, MUST mark_poisoned.
    assert mgr._poisoned is True
    assert mgr._weights_dirty is True
    assert ("rpc:finalize", {}) not in server.calls
    assert any(name == "rpc:mark_poisoned" for name, _ in server.calls)

    # Subsequent update_weights must immediately refuse.
    with pytest.raises(RuntimeError, match="poisoned"):
        await mgr._update_weights_direct_sharded_p2p(global_steps=5)


# ---------------------------------------------------------------------------
# 4. vLLM worker extension
# ---------------------------------------------------------------------------


def test_vllm_worker_extension_sharded_p2p_rpc():
    from contextlib import contextmanager

    from verl.workers.rollout.vllm.utils.vllm_utils import vLLMColocateWorkerExtension

    events: list[str] = []

    @contextmanager
    def _reload_ctx():
        events.append("reload_enter")
        yield
        events.append("reload_exit")

    ext = object.__new__(vLLMColocateWorkerExtension)
    ext._is_engram_model = False
    ext._ensure_device = MagicMock(return_value=torch.device("cpu"))
    ext._weight_reload_context = _reload_ctx
    ext._mtp_load_context = MagicMock(return_value=nullcontext)
    ext._is_vllm_layerwise_reload = MagicMock(return_value=False)
    ext._get_sharded_p2p_layout = MagicMock(side_effect=lambda: (events.append("get_layout"), {"tp_size": 1})[1])
    ext._sync_engram_weights_if_needed = MagicMock()
    loaded: list[tuple[str, torch.Tensor]] = []
    ext._update_weights = MagicMock(side_effect=lambda w, **kw: loaded.extend(w))

    fake_ce = _FakeP2PEngine(meta=_make_meta("vllm-0"), buckets=[[("p0", torch.zeros(3))]])
    with patch("verl.checkpoint_engine.sharded_p2p.receiver.ShardedP2PCheckpointEngine", return_value=fake_ce):
        meta_wire = ext.sharded_p2p_rpc("prepare", {"bucket_size": 2048, "engine_kwargs": {"ephemeral_buffers": True}})
        assert meta_wire["peer_id"] == "vllm-0"
        ext.sharded_p2p_rpc("apply", {"global_steps": 2})
        assert len(loaded) == 1 and loaded[0][0] == "p0"
        # Layout binding (rank_local_bake) must run before _weight_reload_context enters.
        assert events == ["get_layout", "reload_enter", "reload_exit"]
        ext.sharded_p2p_rpc("finalize", {})
        assert fake_ce.finalized == 1

        # Interrupted layerwise reload must poison receiver so retry fails closed instead of corrupting fused weights.
        ext._is_vllm_layerwise_reload = MagicMock(return_value=True)
        ext._update_weights = MagicMock(side_effect=RuntimeError("mid-reload failure"))
        with pytest.raises(RuntimeError, match="mid-reload failure"):
            ext.sharded_p2p_rpc("apply", {"global_steps": 3})
        with pytest.raises(RuntimeError, match="poisoned"):
            ext.sharded_p2p_rpc("prepare", {"bucket_size": 2048, "engine_kwargs": {}})


def test_vllm_is_layerwise_reload_semantics(monkeypatch):
    from verl.workers.rollout import rank_local_bake
    from verl.workers.rollout.vllm.utils.vllm_utils import vLLMColocateWorkerExtension

    direct_mod = types.ModuleType("vllm.model_executor.model_loader.reload.direct")
    reload_mod = types.ModuleType("vllm.model_executor.model_loader.reload")
    reload_mod.direct = direct_mod
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.reload", reload_mod)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.reload.direct", direct_mod)

    # direct_reload_enabled() == True -> direct reload (NOT layerwise)
    direct_mod.direct_reload_enabled = lambda: True
    assert vLLMColocateWorkerExtension._is_vllm_layerwise_reload() is False

    # direct_reload_enabled() == False -> layerwise reload
    direct_mod.direct_reload_enabled = lambda: False
    assert vLLMColocateWorkerExtension._is_vllm_layerwise_reload() is True

    # Verify _get_sharded_p2p_layout disables ownership layout under layerwise reload.
    ext = object.__new__(vLLMColocateWorkerExtension)
    ext.get_weight_ownership = MagicMock(return_value={"tp_size": 2, "tp_rank": 0})
    assert ext._get_sharded_p2p_layout() is None
    ext.get_weight_ownership.assert_not_called()

    direct_mod.direct_reload_enabled = lambda: True
    assert ext._get_sharded_p2p_layout() == {"tp_size": 2, "tp_rank": 0}
    ext.get_weight_ownership.assert_called_once()

    # rank_local_bake.apply() must report scattered parameters via vLLM 0.35+ mark_loaded().
    marked: list[str] = []
    direct_mod.mark_loaded = lambda _m, name: marked.append(name)
    model = torch.nn.Linear(4, 2, bias=False)
    plan = rank_local_bake.RankLocalPlan(
        scatters={"w_ckpt": rank_local_bake.Scatter("weight", 0, (2, 4), model.weight.stride())}
    )
    src = torch.ones(2, 4)
    assert rank_local_bake.apply(model, plan, [("w_ckpt", src)]) == []
    assert torch.equal(model.weight.data, src) and marked == ["weight"]

    # Older vLLM without reload.direct falls back to False.
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.reload.direct", None)
    assert vLLMColocateWorkerExtension._is_vllm_layerwise_reload() is False
