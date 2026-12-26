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
"""CPU end-to-end tests of ``ShardedP2PCheckpointEngine`` over ``LoopbackEngine`` + ZMQ side channel."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import torch

from verl.checkpoint_engine import (
    CheckpointEngineRegistry,
    ShardedP2PCheckpointEngine,
    sharded_p2p_checkpoint_engine,
)
from verl.workers.engine.spec import BlockPlacement, ShardSpec
from verl.workers.rollout.base import RolloutLayout


class _FakeFSDPTrainer:
    """Deterministic Shard(0) + replicated FSDP2-like exporter for multi-rank CPU E2E tests."""

    def __init__(
        self,
        full_tensors: dict[str, torch.Tensor],
        rank: int,
        world_size: int,
        model_type: str = "qwen3",
    ) -> None:
        self.full_tensors = full_tensors
        self.rank = rank
        self.world_size = world_size
        self.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))

    def get_per_tensor_param_shard(self):
        def _gen():
            for name, full in self.full_tensors.items():
                if full.ndim >= 1 and full.shape[0] % self.world_size == 0 and full.shape[0] >= self.world_size:
                    rows = full.shape[0] // self.world_size
                    start = self.rank * rows
                    local = full[start : start + rows].contiguous()
                    local_shape = (rows, *full.shape[1:])
                    global_off = (start, *([0] * (full.ndim - 1)))
                    place = BlockPlacement(
                        local_shape=local_shape,
                        global_offset=global_off,
                        full_shape=tuple(full.shape),
                    )
                    spec = ShardSpec(full_shape=tuple(full.shape), place=place, contributes=True)
                else:
                    local = full.contiguous()
                    place = BlockPlacement(
                        local_shape=tuple(full.shape),
                        global_offset=tuple([0] * full.ndim),
                        full_shape=tuple(full.shape),
                    )
                    spec = ShardSpec(full_shape=tuple(full.shape), place=place, contributes=(self.rank == 0))
                yield name, local, spec

        return _gen(), None


class _FakeMegatronTrainer:
    """Deterministic Megatron ``get_per_tensor_param_hf_shard`` exporter with non-contiguous index runs."""

    def __init__(self, full_tensors: dict[str, torch.Tensor], rank: int, world_size: int) -> None:
        self.full_tensors = full_tensors
        self.rank = rank
        self.world_size = world_size

    def get_per_tensor_param_hf_shard(self, with_indices: bool = True):
        def _gen():
            for name, full in self.full_tensors.items():
                flat = full.contiguous().view(-1)
                # Interleaved 8-element blocks per rank to exercise multi-run indexed_writes without
                # turning every scalar element into an 8-byte-padded staging slice.
                block = 8
                n_blocks = flat.numel() // block
                idx = torch.cat(
                    [
                        torch.arange(b * block, (b + 1) * block, dtype=torch.int64)
                        for b in range(self.rank, n_blocks, self.world_size)
                    ]
                )
                vals = flat.index_select(0, idx).contiguous()
                counts = torch.tensor([vals.numel()], dtype=torch.int64)
                yield (
                    name,
                    [(name, tuple(full.shape))],
                    str(full.dtype),
                    counts,
                    idx if with_indices else None,
                    vals,
                    None,
                )

        return _gen(), None


async def _run_sync_round(
    trainers: list[ShardedP2PCheckpointEngine],
    trainer_models: list[object],
    generators: list[ShardedP2PCheckpointEngine],
    step: int,
):
    metas = [t.prepare() for t in trainers] + [g.prepare() for g in generators]
    tkw, gkw = ShardedP2PCheckpointEngine.build_topology(len(trainers), len(generators), metas)
    for i, t in enumerate(trainers):
        t.init_process_group(**{k: v[i] for k, v in tkw.items()})
    for j, g in enumerate(generators):
        g.init_process_group(**{k: v[j] for k, v in gkw.items()})

    async def _recv_all(gen: ShardedP2PCheckpointEngine) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        async for name, w in gen.receive_weights(global_steps=step):
            out[name] = w.clone()
        return out

    send_tasks = [
        asyncio.create_task(t.send_weights(m, global_steps=step)) for t, m in zip(trainers, trainer_models, strict=True)
    ]
    recv_tasks = [asyncio.create_task(_recv_all(g)) for g in generators]
    all_tasks = [*send_tasks, *recv_tasks]
    try:
        results = await asyncio.gather(*all_tasks)
    finally:
        for task in all_tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*all_tasks, return_exceptions=True)
    return results[: len(trainers)], results[len(trainers) :]


def _make_engines(
    num_trainers: int,
    num_generators: int,
    bucket_size: int = 1024,
    backend_name: str = "sharded_p2p",
    trainer_extra: dict | None = None,
    gen_extra: dict | None = None,
):
    trainers = [
        CheckpointEngineRegistry.new(
            backend_name,
            bucket_size=bucket_size,
            is_master=(r == 0),
            device="cpu",
            p2p_backend="loopback",
            **(trainer_extra or {}),
        )
        for r in range(num_trainers)
    ]
    generators = [
        CheckpointEngineRegistry.new(
            backend_name,
            bucket_size=bucket_size,
            is_master=False,
            device="cpu",
            p2p_backend="loopback",
            **(gen_extra or {}),
        )
        for _g in range(num_generators)
    ]
    return trainers, generators


def test_registry_registration():
    assert CheckpointEngineRegistry._registry.get("sharded_p2p") is ShardedP2PCheckpointEngine
    assert "sharded_nixl" not in CheckpointEngineRegistry._registry


def test_sharded_p2p_multi_trainer_multi_generator_e2e():
    """2 FSDP trainers -> 3 generators over LoopbackEngine + ZMQ, testing multi-bucket chunking,
    oversized tensors (> bucket_size), and steady-state caching."""
    torch.manual_seed(42)
    full = {
        "model.embed_tokens.weight": torch.randn(32, 32, dtype=torch.float32),  # 2048 B in bf16 (> 1024 B bucket)
        "model.layers.0.input_layernorm.weight": torch.randn(32, dtype=torch.bfloat16),  # replicated small
        "model.layers.0.mlp.up_proj.weight": torch.randn(16, 24, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(20, 32, dtype=torch.bfloat16),  # 1280 B (> 1024 B bucket)
    }
    expected = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in full.items()}

    trainers, gens = _make_engines(
        num_trainers=2,
        num_generators=3,
        bucket_size=1024,
        trainer_extra={"align": 64},
        gen_extra={"align": 64},
    )
    models = [_FakeFSDPTrainer(full, r, 2) for r in range(2)]
    try:
        all_metrics = []
        for step in (1, 2, 3):
            t_res, g_res = asyncio.run(_run_sync_round(trainers, models, gens, step=step))
            assert t_res[0] is not None and t_res[1] is None
            all_metrics.append(t_res[0])
            for g_out in g_res:
                assert set(g_out) == set(expected)
                for k, exp in expected.items():
                    assert torch.equal(g_out[k], exp), f"mismatch at {k} step={step}"
        # Steady-state sync sends drastically fewer metadata bytes than first sync.
        assert all_metrics[-1]["checkpoint_engine/metadata_bytes"] < all_metrics[0]["checkpoint_engine/metadata_bytes"]
    finally:
        for e in [*trainers, *gens]:
            e.close()


@pytest.mark.parametrize("num_trainers", [1, 2])
def test_sharded_p2p_rank_local_tp2_and_buffer_growth(num_trainers: int):
    """``rank_local_named_tensors`` slices each tensor to the generator's TP=2 box; with 1 trainer,
    packing both TP boxes into one bucket grows the trainer's staging buffers dynamically."""
    torch.manual_seed(7)
    full = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(32, 32, dtype=torch.bfloat16),  # row-sharded TP
        "model.layers.0.self_attn.o_proj.weight": torch.randn(32, 32, dtype=torch.bfloat16),  # col-sharded TP
        "model.layers.0.input_layernorm.weight": torch.randn(32, dtype=torch.bfloat16),  # unsliced
    }
    trainers, gens = _make_engines(
        num_trainers=num_trainers,
        num_generators=2,
        bucket_size=2048,
        trainer_extra={"align": 64},
        gen_extra={"align": 64},
    )
    for tp_rank, g in enumerate(gens):
        slices = {
            "model.layers.0.self_attn.q_proj.weight": {
                "full_shape": [32, 32],
                "box": [[tp_rank * 16, 16], [0, 32]],
            },
            "model.layers.0.self_attn.o_proj.weight": {
                "full_shape": [32, 32],
                "box": [[0, 32], [tp_rank * 16, 16]],
            },
        }
        g.set_rollout_layout(
            RolloutLayout(
                tp_size=2,
                tp_rank=tp_rank,
                wire_formats=["named_tensors", "rank_local_named_tensors"],
                slices=slices,
            )
        )
    models = [_FakeFSDPTrainer(full, r, num_trainers) for r in range(num_trainers)]
    try:
        for step in (1, 2):
            t_res, g_res = asyncio.run(_run_sync_round(trainers, models, gens, step=step))
            assert t_res[0]["checkpoint_engine/rank_local"] == 1.0
            for tp_rank, g_out in enumerate(g_res):
                assert torch.equal(
                    g_out["model.layers.0.self_attn.q_proj.weight"],
                    full["model.layers.0.self_attn.q_proj.weight"][tp_rank * 16 : (tp_rank + 1) * 16, :],
                )
                assert torch.equal(
                    g_out["model.layers.0.self_attn.o_proj.weight"],
                    full["model.layers.0.self_attn.o_proj.weight"][:, tp_rank * 16 : (tp_rank + 1) * 16],
                )
                assert torch.equal(
                    g_out["model.layers.0.input_layernorm.weight"],
                    full["model.layers.0.input_layernorm.weight"],
                )
        if num_trainers == 1:
            assert trainers[0].bufs[0].numel() >= 2048
    finally:
        for e in [*trainers, *gens]:
            e.close()


@pytest.mark.parametrize("warmup_slices", [False, True])
def test_sharded_p2p_refreshes_pending_slices_once_ready(warmup_slices):
    """Switch the same peers from whole tensors or baked slices to the final TP layout."""
    from unittest.mock import AsyncMock

    from verl.checkpoint_engine.base import CheckpointEngineWorker

    full = {"proj.weight": torch.arange(64, dtype=torch.bfloat16).view(8, 8)}
    trainers, gens = _make_engines(num_trainers=1, num_generators=2)
    models = [_FakeFSDPTrainer(full, 0, 1)]
    workers = []
    for rank, gen in enumerate(gens):
        pending = RolloutLayout(tp_size=2, tp_rank=rank, slices_pending=True)
        if warmup_slices:
            pending.wire_formats = ["named_tensors", "rank_local_named_tensors"]
            pending.slices = {"proj.weight": {"full_shape": [8, 8], "box": [[rank * 4, 4], [0, 8]]}}
        ready = RolloutLayout(
            tp_size=2,
            tp_rank=rank,
            wire_formats=["named_tensors", "rank_local_named_tensors"],
            slices={"proj.weight": {"full_shape": [8, 8], "box": [[0, 8], [rank * 4, 4]]}},
        )
        adapter = SimpleNamespace(get_weight_ownership=AsyncMock(side_effect=[pending, pending, ready]))
        workers.append(SimpleNamespace(server_adapter=adapter, checkpoint_engine=gen, _rollout_layout_sent=False))
    try:
        for step in range(4):
            for worker in workers:
                asyncio.run(CheckpointEngineWorker.fetch_rollout_layout(worker))
            metrics, received = asyncio.run(_run_sync_round(trainers, models, gens, step=step))
            assert metrics[0]["checkpoint_engine/rank_local"] == float(warmup_slices or step >= 2)
            for rank, weights in enumerate(received):
                expected = full["proj.weight"]
                if step >= 2:
                    expected = expected[:, rank * 4 : rank * 4 + 4]
                elif warmup_slices:
                    expected = expected[rank * 4 : rank * 4 + 4, :]
                assert torch.equal(weights["proj.weight"], expected)
        assert all(worker.server_adapter.get_weight_ownership.await_count == 3 for worker in workers)
    finally:
        for engine in [*trainers, *gens]:
            engine.close()


def test_sharded_p2p_moe_ep_ownership_and_megatron_hf_export():
    """FSDP fused MoE expansion + EP=2 ownership filtering, plus Megatron indexed HF-shard export."""
    torch.manual_seed(19)
    # 4 experts: gate_up_proj fused shape [4, 16, 8] -> transposed/unfused per expert by qwen3_moe rule
    gate_up = torch.randn(4, 8, 16, dtype=torch.bfloat16)
    down = torch.randn(4, 16, 8, dtype=torch.bfloat16)
    norm = torch.randn(8, dtype=torch.bfloat16)
    full_moe = {
        "model.layers.0.input_layernorm.weight": norm,
        "model.layers.0.mlp.experts.gate_up_proj": gate_up,
        "model.layers.0.mlp.experts.down_proj": down,
    }
    trainers, gens = _make_engines(num_trainers=2, num_generators=2, bucket_size=4096)
    for ep_rank, g in enumerate(gens):
        g.set_rollout_layout(
            RolloutLayout(
                ep_size=2,
                ep_rank=ep_rank,
                local_experts={0: [ep_rank * 2, ep_rank * 2 + 1]},
            )
        )
    models = [_FakeFSDPTrainer(full_moe, r, 2, model_type="qwen3_moe") for r in range(2)]
    try:
        _t_res, g_res = asyncio.run(_run_sync_round(trainers, models, gens, step=1))
        for ep_rank, g_out in enumerate(g_res):
            owned = {ep_rank * 2, ep_rank * 2 + 1}
            assert "model.layers.0.input_layernorm.weight" in g_out
            for e_idx in range(4):
                k_gu = f"model.layers.0.mlp.experts.{e_idx}.gate_proj.weight"
                if e_idx in owned:
                    assert k_gu in g_out
                else:
                    assert k_gu not in g_out
    finally:
        for e in [*trainers, *gens]:
            e.close()

    # Megatron indexed HF shard export
    mt_full = {
        "model.layers.0.mlp.gate_proj.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.randn(16, dtype=torch.bfloat16),
    }
    mt_trainers, mt_gens = _make_engines(num_trainers=2, num_generators=2, bucket_size=512)
    mt_models = [_FakeMegatronTrainer(mt_full, r, 2) for r in range(2)]
    try:
        for step in (1, 2):
            _t_res, g_res = asyncio.run(_run_sync_round(mt_trainers, mt_models, mt_gens, step=step))
            for g_out in g_res:
                for k, exp in mt_full.items():
                    assert torch.equal(g_out[k], exp)
    finally:
        for e in [*mt_trainers, *mt_gens]:
            e.close()


def test_sharded_p2p_fixed_size_notifications(monkeypatch):
    """Many indexed writes still need only one completion header per bucket and no wire tables."""
    channel = sharded_p2p_checkpoint_engine._ZmqSideChannel
    route = channel._route_packet
    notifications, plans = [], []

    def record_packet(self, packet):
        _, kind, body = packet
        if kind == "notif" and body.startswith(b"SNX"):
            notifications.append(body)
        if kind == "msg" and body["type"] == "plan":
            plans.append(body)
        route(self, packet)

    monkeypatch.setattr(channel, "_route_packet", record_packet)
    full = {"model.layers.0.w": torch.randn(32, 16, dtype=torch.bfloat16)}
    trainers, gens = _make_engines(2, 1, bucket_size=256)
    models = [_FakeMegatronTrainer(full, r, 2) for r in range(2)]
    try:
        for step in (1, 2):
            _, received = asyncio.run(_run_sync_round(trainers, models, gens, step=step))
            assert torch.equal(received[0]["model.layers.0.w"], full["model.layers.0.w"])
        assert len(plans) == 2  # one per trainer on the first sync only
        assert all(set(p) == {"type", "sync", "plan_key"} for p in plans)
        assert len(notifications) == 2 * 2 * 4  # steps * trainers * buckets
        assert all(len(n) == 3 + 8 + 4 + 4 for n in notifications)  # SNX + sync + bucket + rank
    finally:
        for e in [*trainers, *gens]:
            e.close()


def test_sharded_p2p_write_failure_and_retry_recovery(monkeypatch):
    """A failed WRITE must not send SNX; retrying the same step recovers bit-exactly."""
    from verl.plugin.platform.p2p.backends.loopback import LoopbackEngine

    async def fail_write(self, mem, region, ranges):
        raise RuntimeError("injected P2P WRITE failure")

    def unexpected_notification(self, peer_id, payload):
        pytest.fail(f"unexpected notification after a failed WRITE: {payload!r}")

    torch.manual_seed(99)
    full = {"model.layers.0.w": torch.randn(16, 16, dtype=torch.bfloat16)}
    options = {"ack_timeout_s": 2, "notif_timeout_s": 2}
    trainers, gens = _make_engines(1, 1, trainer_extra=options, gen_extra=options)
    models = [_FakeFSDPTrainer(full, 0, 1)]
    try:
        with monkeypatch.context() as patch:
            patch.setattr(LoopbackEngine, "write_ranges", fail_write)
            patch.setattr(sharded_p2p_checkpoint_engine._ZmqSideChannel, "send_notif", unexpected_notification)
            with pytest.raises(RuntimeError, match="injected P2P WRITE failure"):
                asyncio.run(_run_sync_round(trainers, models, gens, step=1))

        _t_res, g_res = asyncio.run(_run_sync_round(trainers, models, gens, step=1))
        assert torch.equal(g_res[0]["model.layers.0.w"], full["model.layers.0.w"])
    finally:
        for e in [*trainers, *gens]:
            e.close()


def test_sharded_p2p_uses_remote_region_peer_and_platform_device_alloc(monkeypatch):
    """Engines without a ``.name`` attribute (like ``HixlEngine``) derive ``peer_id`` from
    ``mem.remote_region.peer``, and non-CUDA accelerator staging delegates to ``alloc_p2p_device``."""
    from verl.plugin.platform.p2p import P2PEngine
    from verl.plugin.platform.p2p.backends.loopback import LoopbackEngine

    class _EndpointOnlyEngine(P2PEngine):
        """Strict ``P2PEngine`` wrapper exposing only the abstract contract (no ``.name``)."""

        def __init__(self) -> None:
            super().__init__(role="target", device="cpu")
            self._inner = LoopbackEngine(role="target", device="cpu")

        def register(self, tensor):
            return self._inner.register(tensor)

        def unregister(self, mem):
            self._inner.unregister(mem)

        def connect_info(self):
            return self._inner.connect_info()

        def add_peer(self, info):
            return self._inner.add_peer(info)

        def invalidate_peer(self, peer):
            self._inner.invalidate_peer(peer)

        async def read_ranges(self, mem, region, ranges):
            await self._inner.read_ranges(mem, region, ranges)

        async def write_ranges(self, mem, region, ranges):
            await self._inner.write_ranges(mem, region, ranges)

        def quiesce(self, timeout=60.0):
            self._inner.quiesce(timeout)

        def close(self):
            self._inner.close()

    alloc_calls: list[int] = []

    class _FakeNpuPlatform:
        device_name = "npu"
        vendor_name = "huawei"

        def is_available(self) -> bool:
            return False

        def alloc_p2p_device(self, nbytes: int) -> torch.Tensor:
            alloc_calls.append(nbytes)
            return torch.empty(nbytes, dtype=torch.uint8, device="cpu")

    import verl.checkpoint_engine.sharded_p2p_checkpoint_engine as mod

    monkeypatch.setattr(mod, "get_platform", lambda: _FakeNpuPlatform())

    torch.manual_seed(123)
    full = {"model.layers.0.w": torch.randn(16, 16, dtype=torch.bfloat16)}
    trainers = [
        ShardedP2PCheckpointEngine(
            bucket_size=1024,
            is_master=True,
            device="npu",
            p2p_backend="loopback",
            engine_factory=_EndpointOnlyEngine,
        )
    ]
    gens = [
        ShardedP2PCheckpointEngine(
            bucket_size=1024,
            is_master=False,
            device="npu",
            p2p_backend="loopback",
            engine_factory=_EndpointOnlyEngine,
        )
    ]
    try:
        _t_res, g_res = asyncio.run(_run_sync_round(trainers, [_FakeFSDPTrainer(full, 0, 1)], gens, step=1))
        assert torch.equal(g_res[0]["model.layers.0.w"], full["model.layers.0.w"])
        assert alloc_calls == [1024, 1024, 1024, 1024]
    finally:
        for e in [*trainers, *gens]:
            e.close()


def test_sharded_p2p_auto_device_switches_to_host_for_host_roce_only(monkeypatch):
    """When ``device='auto'`` on a Host-RoCE-only backend (e.g. Ascend 950PR), staging automatically
    switches to ``platform.alloc_pinned_host()``; explicit ``device='npu'`` is not silently overridden."""
    from verl.plugin.platform.p2p import P2PEngine
    from verl.plugin.platform.p2p.backends.loopback import LoopbackEngine
    from verl.utils.distributed.device import AscendHardwareVersion

    class _HostRoceOnlyEngine(P2PEngine):
        def __init__(self, *, flag_host_only: bool = True) -> None:
            super().__init__(role="target", device="npu")
            self._inner = LoopbackEngine(role="target", device="cpu")
            self._host_roce_only = flag_host_only

        def register(self, tensor):
            if getattr(tensor, "_fake_npu_device", False):
                raise RuntimeError("HIXL Host RoCE mode does not support Device HBM registration")
            return self._inner.register(tensor)

        def unregister(self, mem):
            self._inner.unregister(mem)

        def connect_info(self):
            return self._inner.connect_info()

        def add_peer(self, info):
            return self._inner.add_peer(info)

        def invalidate_peer(self, peer):
            self._inner.invalidate_peer(peer)

        async def read_ranges(self, mem, region, ranges):
            await self._inner.read_ranges(mem, region, ranges)

        async def write_ranges(self, mem, region, ranges):
            await self._inner.write_ranges(mem, region, ranges)

        def quiesce(self, timeout=60.0):
            self._inner.quiesce(timeout)

        def close(self):
            self._inner.close()

    host_alloc_calls: list[int] = []
    dev_alloc_calls: list[int] = []

    class _FakeA5Platform:
        device_name = "npu"
        vendor_name = "huawei"

        def is_available(self) -> bool:
            return True

        def current_device(self) -> int:
            return 0

        def synchronize(self) -> None:
            pass

        def alloc_pinned_host(self, nbytes: int) -> torch.Tensor:
            host_alloc_calls.append(nbytes)
            return torch.empty(nbytes, dtype=torch.uint8, device="cpu")

        def alloc_p2p_device(self, nbytes: int) -> torch.Tensor:
            dev_alloc_calls.append(nbytes)
            t = torch.empty(nbytes, dtype=torch.uint8, device="cpu")
            t._fake_npu_device = True
            return t

    import verl.checkpoint_engine.sharded_p2p_checkpoint_engine as mod

    orig_zeros = torch.zeros

    def _safe_zeros(*args, **kwargs):
        if isinstance(kwargs.get("device"), str) and kwargs["device"].startswith("npu"):
            kwargs = {**kwargs, "device": "cpu"}
        return orig_zeros(*args, **kwargs)

    monkeypatch.setattr(mod, "get_platform", lambda: _FakeA5Platform())
    monkeypatch.setattr(mod.torch, "zeros", _safe_zeros)

    # 1. device="auto" with _host_roce_only=True selects host staging directly without trying device HBM.
    torch.manual_seed(321)
    full = {"model.layers.0.w": torch.randn(16, 16, dtype=torch.bfloat16)}
    trainers = [
        ShardedP2PCheckpointEngine(
            bucket_size=1024,
            is_master=True,
            device="auto",
            p2p_backend="auto",
            engine_factory=lambda: _HostRoceOnlyEngine(flag_host_only=True),
        )
    ]
    gens = [
        ShardedP2PCheckpointEngine(
            bucket_size=1024,
            is_master=False,
            device="auto",
            p2p_backend="auto",
            engine_factory=lambda: _HostRoceOnlyEngine(flag_host_only=True),
        )
    ]
    try:
        _t_res, g_res = asyncio.run(_run_sync_round(trainers, [_FakeFSDPTrainer(full, 0, 1)], gens, step=1))
        assert torch.equal(g_res[0]["model.layers.0.w"], full["model.layers.0.w"])
        assert trainers[0].device == "cpu" and gens[0].device == "cpu"
        assert dev_alloc_calls == []
        assert host_alloc_calls == [1024, 1024, 1024, 1024]
    finally:
        for e in [*trainers, *gens]:
            e.close()

    # 2. device="auto" on A5 when Host RoCE is configured externally (e.g. GlobalResourceConfig, _host_roce_only=False)
    #    falls back cleanly on first device registration failure.
    host_alloc_calls.clear()
    dev_alloc_calls.clear()
    monkeypatch.setattr("verl.utils.distributed.device.get_npu_hardware_version", lambda: AscendHardwareVersion.A5)
    eng_fallback = ShardedP2PCheckpointEngine(
        bucket_size=1024,
        is_master=True,
        device="auto",
        p2p_backend="auto",
        engine_factory=lambda: _HostRoceOnlyEngine(flag_host_only=False),
    )
    try:
        eng_fallback.prepare()
        assert eng_fallback.device == "cpu"
        assert dev_alloc_calls == [1024]
        assert host_alloc_calls == [1024, 1024]
    finally:
        eng_fallback.close()

    # 3. Explicit device="npu" must NOT silently fall back to CPU host staging.
    host_alloc_calls.clear()
    dev_alloc_calls.clear()
    eng_explicit = ShardedP2PCheckpointEngine(
        bucket_size=1024,
        is_master=True,
        device="npu",
        p2p_backend="auto",
        engine_factory=lambda: _HostRoceOnlyEngine(flag_host_only=True),
    )
    try:
        with pytest.raises(RuntimeError, match="Host RoCE"):
            eng_explicit.prepare()
        assert eng_explicit.device == "npu"
        assert dev_alloc_calls == [1024]
        assert host_alloc_calls == []
    finally:
        eng_explicit.close()


def test_resolve_zmq_bind_ip_falls_back_to_p2p_host(monkeypatch):
    import ray

    from verl.checkpoint_engine.sharded_p2p_checkpoint_engine import _resolve_zmq_bind_ip

    monkeypatch.delenv("VERL_ZMQ_IP", raising=False)
    monkeypatch.setenv("VERL_P2P_HOST", "[10.20.30.40]")
    assert _resolve_zmq_bind_ip() == "10.20.30.40"

    # Ray node IP takes precedence over VERL_P2P_HOST, while VERL_ZMQ_IP overrides both.
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray.util, "get_node_ip_address", lambda: "10.10.0.2")
    assert _resolve_zmq_bind_ip() == "10.10.0.2"

    monkeypatch.setenv("VERL_ZMQ_IP", "10.99.0.1")
    assert _resolve_zmq_bind_ip() == "10.99.0.1"


def test_wait_xfers_done_cancels_sibling_tasks_on_error():
    ce = ShardedP2PCheckpointEngine(bucket_size=1024, is_master=True, device="cpu", p2p_backend="loopback")

    async def _run():
        sibling_cancelled = False

        async def _slow_sibling():
            nonlocal sibling_cancelled
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                sibling_cancelled = True
                raise

        async def _failing_peer():
            await asyncio.sleep(0.01)
            raise RuntimeError("peer write failed")

        ce._inflight[0] = [asyncio.create_task(_slow_sibling()), asyncio.create_task(_failing_peer())]
        with pytest.raises(RuntimeError, match="peer write failed"):
            await ce._wait_xfers_done(0, timeout=5.0)
        assert sibling_cancelled is True
        assert 0 not in ce._inflight

    asyncio.run(_run())


def test_ephemeral_buffers_and_peer_reregistration_across_steps():
    """ephemeral_buffers releases on finalize(), reallocates on prepare(), and re-adds invalidated peers."""
    torch.manual_seed(99)
    full = {"model.w": torch.randn(16, 16, dtype=torch.bfloat16)}
    t = ShardedP2PCheckpointEngine(
        bucket_size=1024, is_master=True, device="cpu", p2p_backend="loopback", ephemeral_buffers=True
    )
    g = ShardedP2PCheckpointEngine(
        bucket_size=1024, is_master=False, device="cpu", p2p_backend="loopback", ephemeral_buffers=True
    )
    try:
        for step in (1, 2):
            _, g_res = asyncio.run(_run_sync_round([t], [_FakeFSDPTrainer(full, 0, 1)], [g], step=step))
            assert torch.equal(g_res[0]["model.w"], full["model.w"])
            assert t._sync_task is None and g._sync_task is None
            if step == 1:
                # Retry prepare() before finalize() must keep registered buffers intact (no UAF on active DMA).
                old_ptrs = [b.data_ptr() for b in g.bufs]
                g.prepare()
                assert [b.data_ptr() for b in g.bufs] == old_ptrs
            for e in (t, g):
                e.finalize()
                assert e.bufs == [] and e.reg_mems == [] and e.regions == []
            if step == 1:
                t.p2p.invalidate_peer(g.p2p.name)
    finally:
        t.close()
        g.close()


def test_finalize_cancels_active_sync_task_and_respects_supports_reregister():
    """finalize() cancels an active sync task, honors supports_reregister=False, and remembers grown capacity."""
    ce = ShardedP2PCheckpointEngine(
        bucket_size=1024, is_master=True, device="cpu", p2p_backend="loopback", ephemeral_buffers=True
    )
    try:
        ce.prepare()
        ce._ensure_send_capacity(2 << 20)
        grown_size = ce.bufs[0].numel()
        assert grown_size >= (2 << 20)

        # Transport without reregister support keeps buffers allocated on finalize().
        ce.p2p.supports_reregister = False
        ce.finalize()
        assert len(ce.bufs) == ce.num_buffers

        # Transport with reregister support releases buffers and remembers grown capacity on next prepare().
        ce.p2p.supports_reregister = True

        async def _run_cancel():
            async def _hanging_send():
                await asyncio.sleep(60)

            task = asyncio.create_task(_hanging_send())
            ce._sync_task = task
            ce.finalize()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_run_cancel())
        assert ce.bufs == []
        ce.prepare()
        assert ce.bufs[0].numel() == grown_size
    finally:
        ce.close()
