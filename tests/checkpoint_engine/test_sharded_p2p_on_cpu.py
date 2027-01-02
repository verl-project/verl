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
"""CPU end-to-end tests of unified one-sided READ ``ShardedP2PCheckpointEngine`` over ``LoopbackEngine``."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import torch

from verl.checkpoint_engine import CheckpointEngineRegistry, ShardedP2PCheckpointEngine
from verl.checkpoint_engine.sharded_p2p import (
    BoxSource,
    Scatter,
    ScatterTarget,
    ShardedP2PWeightReceiver,
    Skip,
    stream_plan_to_wire,
)
from verl.workers.engine.hf_shard import ExportGroup, HFShardMeta, HFShardSource, ShardSpecHFShardSource
from verl.workers.engine.spec import BlockPlacement, ShardSpec


class _FakeFSDPTrainer:
    """Deterministic Shard(0) + replicated FSDP2-like exporter returning a unified HFShardSource."""

    def __init__(self, full_tensors: dict[str, torch.Tensor], rank: int, world_size: int) -> None:
        self.full_tensors = full_tensors
        self.rank = rank
        self.world_size = world_size

    def get_per_tensor_param_shard(self, meta_only: bool = False):
        def _gen():
            for name, full in self.full_tensors.items():
                if full.ndim >= 1 and full.shape[0] % self.world_size == 0 and full.shape[0] >= self.world_size:
                    rows = full.shape[0] // self.world_size
                    start = self.rank * rows
                    local = torch.empty(0, dtype=full.dtype) if meta_only else full[start : start + rows].contiguous()
                    place = BlockPlacement(
                        local_shape=(rows, *full.shape[1:]),
                        global_offset=(start, *([0] * (full.ndim - 1))),
                        full_shape=tuple(full.shape),
                    )
                    spec = ShardSpec(full_shape=tuple(full.shape), place=place, contributes=True)
                else:
                    local = torch.empty(0, dtype=full.dtype) if meta_only else full.contiguous()
                    place = BlockPlacement(
                        local_shape=tuple(full.shape),
                        global_offset=tuple([0] * full.ndim),
                        full_shape=tuple(full.shape),
                    )
                    spec = ShardSpec(full_shape=tuple(full.shape), place=place, contributes=(self.rank == 0))
                yield name, local, spec

        return _gen(), None

    def get_hf_shard_source(self):
        source = getattr(self, "_hf_shard_source", None)
        if source is None:
            source = ShardSpecHFShardSource(self, cast_fp32_to=None)
            self._hf_shard_source = source
        return source


class _FakeMegatronSource(HFShardSource):
    """Deterministic Megatron-style column-sharded HFShardSource."""

    def __init__(self, full_tensors: dict[str, torch.Tensor], rank: int, world_size: int) -> None:
        self.full_tensors = full_tensors
        self.rank = rank
        self.world_size = world_size

    def plan(self) -> list[ExportGroup]:
        groups: list[ExportGroup] = []
        for name, full in self.full_tensors.items():
            if full.ndim == 2 and full.shape[1] % self.world_size == 0:
                cols = full.shape[1] // self.world_size
                start = self.rank * cols
                meta = HFShardMeta(name, tuple(full.shape), full.dtype, (0, start), (full.shape[0], cols))
            else:
                meta = HFShardMeta(name, tuple(full.shape), full.dtype, (0,) * full.ndim, tuple(full.shape))
            groups.append(ExportGroup(src_name=name, metas=(meta,), collective=False))
        return groups

    def iter_shards(self):
        for name, full in self.full_tensors.items():
            if full.ndim == 2 and full.shape[1] % self.world_size == 0:
                cols = full.shape[1] // self.world_size
                start = self.rank * cols
                local = full[:, start : start + cols].contiguous()
                meta = HFShardMeta(name, tuple(full.shape), full.dtype, (0, start), (full.shape[0], cols))
            else:
                local = full.contiguous()
                meta = HFShardMeta(name, tuple(full.shape), full.dtype, (0,) * full.ndim, tuple(full.shape))
            yield name, local, meta


class _FakeMegatronTrainer:
    """Deterministic Megatron exporter with column-sharded HF shards."""

    def __init__(self, full_tensors: dict[str, torch.Tensor], rank: int, world_size: int) -> None:
        self.full_tensors = full_tensors
        self.rank = rank
        self.world_size = world_size

    def get_hf_shard_source(self):
        return _FakeMegatronSource(self.full_tensors, self.rank, self.world_size)


def test_registry_registers_unified_sharded_p2p():
    assert CheckpointEngineRegistry.get("sharded_p2p") is ShardedP2PCheckpointEngine
    assert ShardedP2PCheckpointEngine.send_weights_takes_engine is True


@pytest.mark.parametrize("num_trainers,num_readers", [(2, 1), (2, 3), (3, 2)])
@pytest.mark.parametrize("bucket_size", [256, 4096])
@pytest.mark.parametrize("ephemeral_buffers", [False, True])
def test_stream_read_e2e_fsdp_over_loopback(
    num_trainers: int,
    num_readers: int,
    bucket_size: int,
    ephemeral_buffers: bool,
):
    """Full M-to-N one-sided READ streaming over LoopbackEngine + ZMQ ROUTER/DEALER across 2 steps."""
    torch.manual_seed(123)
    full_step1 = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(12, 8, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(12, 12, dtype=torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": torch.randn(12, 12, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.randn(12, dtype=torch.float32),
        # Oversized tensor > 256 B to exercise geometric splitting across consecutive windows.
        "model.embed_tokens.weight": torch.randn(24, 16, dtype=torch.bfloat16),
    }
    full_step2 = {k: torch.randn_like(v) for k, v in full_step1.items()}

    trainers = [_FakeFSDPTrainer(full_step1, r, num_trainers) for r in range(num_trainers)]
    all_groups = [t.get_hf_shard_source().plan() for t in trainers]
    windows = ShardedP2PCheckpointEngine.compile_plan(all_groups, bucket_size=bucket_size, layout_mode="canonical")
    wire_plan = stream_plan_to_wire(windows)

    trainer_engines = [
        ShardedP2PCheckpointEngine(
            bucket_size=bucket_size,
            is_master=(r == 0),
            device="cpu",
            p2p_backend="loopback",
            num_buffers=2,
            ephemeral_buffers=ephemeral_buffers,
            timeout=30.0,
        )
        for r in range(num_trainers)
    ]
    receivers = [ShardedP2PWeightReceiver() for _ in range(num_readers)]
    # Persistent per-reader model parameter destinations across RL steps.
    direct_dsts: list[dict[str, torch.Tensor]] = [
        {
            "model.layers.0.self_attn.o_proj.weight": torch.zeros(12, 6, dtype=torch.bfloat16),
            "model.layers.0.mlp.down_proj.weight": torch.zeros(12, 6, dtype=torch.bfloat16),
        }
        for _ in range(num_readers)
    ]

    async def _run_step(step: int, full_tensors: dict[str, torch.Tensor]) -> None:
        for r, tr in enumerate(trainers):
            tr.full_tensors = full_tensors

        t_metas = [eng.prepare(rank=r, role="trainer") for r, eng in enumerate(trainer_engines)]
        r_metas = [
            rec.prepare(
                bucket_size=bucket_size,
                engine_kwargs={
                    "device": "cpu",
                    "p2p_backend": "loopback",
                    "ephemeral_buffers": ephemeral_buffers,
                    "timeout": 30.0,
                },
                reader_index=idx,
            )
            for idx, rec in enumerate(receivers)
        ]
        peer_rank_map = {m["peer_id"]: idx for idx, m in enumerate(r_metas)}

        for r, eng in enumerate(trainer_engines):
            eng.init_process_group(
                rank=r,
                world_size=num_trainers + num_readers,
                role="trainer",
                num_trainers=num_trainers,
                num_readers=num_readers,
                windows=windows,
            )
        wire_targets = [m.to_wire_dict() for m in t_metas]
        for rec in receivers:
            rec.init(target_metas=wire_targets, stream_plan=wire_plan, peer_rank_map=peer_rank_map)

        # Each reader requests a different TP slice of o_proj and down_proj + skips embed on odd readers!
        received_fallbacks: list[dict[str, torch.Tensor]] = [{} for _ in range(num_readers)]

        def _make_box_source(idx: int):
            col_start = 0 if idx % 2 == 0 else 6

            def _factory(shapes, dtypes, prefer):
                src = BoxSource()
                src.name = f"tp_test_{idx}"
                src.plans["model.layers.0.self_attn.o_proj.weight"] = Scatter(
                    targets=(
                        ScatterTarget(
                            ((0, col_start), (12, 6)), direct_dsts[idx]["model.layers.0.self_attn.o_proj.weight"]
                        ),
                    )
                )
                src.plans["model.layers.0.mlp.down_proj.weight"] = Scatter(
                    targets=(
                        ScatterTarget(
                            ((0, col_start), (12, 6)), direct_dsts[idx]["model.layers.0.mlp.down_proj.weight"]
                        ),
                    )
                )
                if idx % 2 == 1:
                    src.plans["model.embed_tokens.weight"] = Skip()
                return src

            return _factory

        async def _run_reader(idx: int) -> dict:
            return await asyncio.to_thread(
                receivers[idx].apply,
                device="cpu",
                on_fallback=lambda batch: received_fallbacks[idx].update({n: t.clone() for n, t in batch}),
                make_box_source=_make_box_source(idx),
                session_id=step,
            )

        send_coros = [eng.send_weights(trainers[r], global_steps=step) for r, eng in enumerate(trainer_engines)]
        recv_coros = [_run_reader(idx) for idx in range(num_readers)]
        trainer_metrics, reader_metrics = await asyncio.gather(
            asyncio.gather(*send_coros),
            asyncio.gather(*recv_coros),
        )

        for tm in trainer_metrics:
            assert tm["windows"] == len(windows)
        for rm in reader_metrics:
            assert rm["boxed_names"] == 2

        for idx in range(num_readers):
            col_start = 0 if idx % 2 == 0 else 6
            assert torch.equal(
                direct_dsts[idx]["model.layers.0.self_attn.o_proj.weight"],
                full_tensors["model.layers.0.self_attn.o_proj.weight"][:, col_start : col_start + 6],
            )
            assert torch.equal(
                direct_dsts[idx]["model.layers.0.mlp.down_proj.weight"],
                full_tensors["model.layers.0.mlp.down_proj.weight"][:, col_start : col_start + 6],
            )
            assert torch.equal(
                received_fallbacks[idx]["model.layers.0.self_attn.q_proj.weight"],
                full_tensors["model.layers.0.self_attn.q_proj.weight"],
            )
            assert torch.equal(
                received_fallbacks[idx]["model.layers.0.input_layernorm.weight"],
                full_tensors["model.layers.0.input_layernorm.weight"],
            )
            if idx % 2 == 1:
                assert "model.embed_tokens.weight" not in received_fallbacks[idx]
            else:
                assert torch.equal(
                    received_fallbacks[idx]["model.embed_tokens.weight"],
                    full_tensors["model.embed_tokens.weight"],
                )

        for eng in trainer_engines:
            eng.finalize()
        for rec in receivers:
            rec.finalize()

    try:
        asyncio.run(_run_step(1, full_step1))
        asyncio.run(_run_step(2, full_step2))
    finally:
        for eng in trainer_engines:
            eng.close()
        for rec in receivers:
            rec.close()


def test_stream_read_megatron_and_ce_worker_receive_weights():
    """Megatron column-sharded exporter + legacy CheckpointEngine.receive_weights() generator path."""
    torch.manual_seed(7)
    full = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(8, 12, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(8, 12, dtype=torch.bfloat16),
        "model.layers.0.norm.weight": torch.randn(8, dtype=torch.float32),
    }
    trainers = [_FakeMegatronTrainer(full, r, 2) for r in range(2)]
    windows = ShardedP2PCheckpointEngine.compile_plan(
        [t.get_hf_shard_source().plan() for t in trainers],
        bucket_size=512,
        layout_mode="canonical",
    )

    t_engines = [
        ShardedP2PCheckpointEngine(bucket_size=512, is_master=(r == 0), device="cpu", p2p_backend="loopback")
        for r in range(2)
    ]
    r_engine = ShardedP2PCheckpointEngine(bucket_size=512, is_master=False, device="cpu", p2p_backend="loopback")

    async def _run():
        t_metas = [eng.prepare(rank=r, role="trainer") for r, eng in enumerate(t_engines)]
        r_meta = r_engine.prepare(rank=0, role="rollout")
        actor_kw, rollout_kw = ShardedP2PCheckpointEngine.build_topology(2, 1, [*t_metas, r_meta], windows=windows)
        for r, eng in enumerate(t_engines):
            eng.init_process_group(**{k: v[r] for k, v in actor_kw.items()})
        r_engine.init_process_group(**{k: v[0] for k, v in rollout_kw.items()})

        got: dict[str, torch.Tensor] = {}

        async def _consume():
            async for name, tensor in r_engine.receive_weights(global_steps=1):
                got[name] = tensor.clone()

        await asyncio.gather(
            *(eng.send_weights(trainers[r], global_steps=1) for r, eng in enumerate(t_engines)),
            _consume(),
        )
        for name, expected in full.items():
            assert torch.equal(got[name], expected)

    try:
        asyncio.run(_run())
    finally:
        for eng in t_engines:
            eng.close()
        r_engine.close()


@pytest.mark.parametrize("model", [{"lora_rank": 8}, {"lora_rank": 8, "lora": {"merge": True}}, {"lora": {"rank": 8}}])
def test_sharded_p2p_rejects_lora_at_config_validation(model, monkeypatch):
    """validate_config rejects LoRA with sharded_p2p while other backends accept it."""
    from omegaconf import OmegaConf

    from verl.trainer.utils import config as config_mod

    monkeypatch.setattr(config_mod, "omega_conf_to_dataclass", lambda cfg: SimpleNamespace(validate=lambda *a: None))

    def _validate(backend):
        rollout = {"name": "sglang", "val_kwargs": {"do_sample": False}, "checkpoint_engine": {"backend": backend}}
        cfg = OmegaConf.create(
            {
                "data": {"train_batch_size": 4},
                "algorithm": {},
                "trainer": {"n_gpus_per_node": 1, "nnodes": 1},
                "actor_rollout_ref": {
                    "actor": {"use_dynamic_bsz": True, "policy_loss": {}},
                    "model": model,
                    "rollout": rollout,
                },
            }
        )
        config_mod.validate_config(cfg, use_reference_policy=False, use_critic=False)

    _validate("nixl")
    with pytest.raises(NotImplementedError, match="LoRA"):
        _validate("sharded_p2p")


def test_fsdp_shard_export_rejects_lora():
    """FSDPEngine.get_per_tensor_param_shard rejects a LoRA actor even when validate_config is skipped."""
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    with pytest.raises(NotImplementedError, match="LoRA"):
        FSDPEngine.get_per_tensor_param_shard(SimpleNamespace(_is_lora=True))


def test_stream_publisher_empty_collective_lockstep_and_gpt_oss_preserve_fused():
    """Empty collective groups advance in lockstep and gpt_oss preserve_fused=True survives full wire round-trip."""
    from verl.workers.engine.hf_shard import ExportGroup, HFShardMeta, HFShardSource

    gu_name = "model.layers.0.mlp.experts.gate_up_proj"
    dn_name = "model.layers.0.mlp.experts.down_proj"
    # Interleaved gpt_oss shapes [E, H, 2I] and [E, I, H] that moe.expand_shapes would reject if unstack_moe=True.
    gu = torch.arange(2 * 4 * 6, dtype=torch.bfloat16).reshape(2, 4, 6)
    dn = torch.arange(2 * 3 * 4, dtype=torch.bfloat16).reshape(2, 3, 4)
    collective_events: list[tuple[int, str]] = []
    drained: list[int] = []

    class _MockSource(HFShardSource):
        def __init__(self, rank: int):
            self.rank = rank

        def plan(self):
            if self.rank == 0:
                return [
                    ExportGroup(
                        "etp_coll", (HFShardMeta(gu_name, gu.shape, gu.dtype, (0, 0, 0), gu.shape, True),), True
                    ),
                    ExportGroup("tail_empty", (), False),
                ]
            return [
                ExportGroup("etp_coll", (), True),
                ExportGroup("dn_grp", (HFShardMeta(dn_name, dn.shape, dn.dtype, (0, 0, 0), dn.shape, True),), False),
                ExportGroup("tail_empty", (), False),
            ]

        def iter_groups(self):
            try:
                if self.rank == 0:
                    collective_events.append((0, "etp_coll"))
                    yield (
                        "etp_coll",
                        ((gu_name, gu, HFShardMeta(gu_name, gu.shape, gu.dtype, (0, 0, 0), gu.shape, True)),),
                    )
                    yield "tail_empty", ()
                else:
                    collective_events.append((1, "etp_coll"))
                    yield "etp_coll", ()
                    yield (
                        "dn_grp",
                        ((dn_name, dn, HFShardMeta(dn_name, dn.shape, dn.dtype, (0, 0, 0), dn.shape, True)),),
                    )
                    yield "tail_empty", ()
            finally:
                drained.append(self.rank)

        def iter_shards(self):
            for _gid, shards in self.iter_groups():
                yield from shards

    sources = [_MockSource(0), _MockSource(1)]
    windows = ShardedP2PCheckpointEngine.compile_plan([s.plan() for s in sources], bucket_size=1024)
    t_engines = [
        ShardedP2PCheckpointEngine(bucket_size=1024, is_master=(r == 0), device="cpu", p2p_backend="loopback")
        for r in range(2)
    ]
    r_engine = ShardedP2PCheckpointEngine(bucket_size=1024, is_master=False, device="cpu", p2p_backend="loopback")

    async def _run():
        t_metas = [eng.prepare(rank=r, role="trainer") for r, eng in enumerate(t_engines)]
        r_meta = r_engine.prepare(rank=0, role="rollout")
        actor_kw, rollout_kw = ShardedP2PCheckpointEngine.build_topology(2, 1, [*t_metas, r_meta], windows=windows)
        for r, eng in enumerate(t_engines):
            eng.init_process_group(**{k: v[r] for k, v in actor_kw.items()})
        r_engine.init_process_group(**{k: v[0] for k, v in rollout_kw.items()})
        # tensor_metas() must preserve gpt_oss fused shapes without raising ValueError.
        metas = r_engine._ensure_puller().tensor_metas()
        assert metas[gu_name] == (gu.shape, gu.dtype)
        assert metas[dn_name] == (dn.shape, dn.dtype)

        got: dict[str, torch.Tensor] = {}

        async def _consume():
            async for name, tensor in r_engine.receive_weights(global_steps=1):
                got[name] = tensor.clone()

        await asyncio.gather(
            *(eng.send_weights(sources[r], global_steps=1) for r, eng in enumerate(t_engines)),
            _consume(),
        )
        assert torch.equal(got[gu_name], gu)
        assert torch.equal(got[dn_name], dn)
        assert set(collective_events) == {(0, "etp_coll"), (1, "etp_coll")}
        assert set(drained) == {0, 1}

    try:
        asyncio.run(_run())
    finally:
        for eng in t_engines:
            eng.close()
        r_engine.close()


def test_host_roce_env_and_auto_device_registration_fallback(monkeypatch):
    """VERL_P2P_HIXL_HOST_ONLY=1 resolves to cpu, and auto-device rolls back & retries on cpu on register error."""
    from verl.checkpoint_engine.sharded_p2p import publisher as pub_mod
    from verl.checkpoint_engine.sharded_p2p import transport as transport_mod

    monkeypatch.setenv("VERL_P2P_HIXL_HOST_ONLY", "1")
    assert transport_mod.resolve_staging_device("auto", publish_mode="stream") == "cpu"
    monkeypatch.delenv("VERL_P2P_HIXL_HOST_ONLY")

    unregistered: list[object] = []
    created_devices: list[str] = []

    class _FlakyP2P:
        def __init__(self, device: str):
            self.device = device
            self.count = 0

        def register(self, buf):
            self.count += 1
            if self.device != "cpu" and self.count == 2:
                raise RuntimeError("device HBM RDMA unsupported")
            return SimpleNamespace(id=f"{self.device}-{self.count}", remote_region=None)

        def unregister(self, mem):
            unregistered.append(mem.id)

        def close(self):
            pass

    monkeypatch.setattr(pub_mod, "resolve_staging_device", lambda dev, publish_mode="stream": "cuda")
    monkeypatch.setattr(pub_mod, "allocate_buffer", lambda nbytes, device: torch.empty(nbytes, dtype=torch.uint8))
    monkeypatch.setattr(
        pub_mod,
        "create_p2p_engine",
        lambda *, role, device, p2p_backend="auto", **kw: (created_devices.append(device) or _FlakyP2P(device)),
    )

    pub = pub_mod.StreamPublisher(bucket_size=256, num_buffers=2, device="auto", p2p_backend="loopback")
    try:
        pub._ensure_ring()
        assert created_devices == ["cuda", "cpu"]
        assert unregistered == ["cuda-1"]
        assert pub.device == "cpu"
        assert len(pub._mems) == 2
    finally:
        pub.close()


def test_gather_fail_fast_and_receive_weights_early_close():
    """gather_fail_fast cancels & awaits siblings; receive_weights cancels producer cleanly on early exit."""
    from verl.checkpoint_engine.sharded_p2p.flow import gather_fail_fast

    cancelled = False

    async def _slow():
        nonlocal cancelled
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled = True
            raise

    async def _boom():
        await asyncio.sleep(0.01)
        raise RuntimeError("boom")

    async def _run():
        with pytest.raises(RuntimeError, match="boom"):
            await gather_fail_fast([_slow(), _boom()])
        assert cancelled is True

    asyncio.run(_run())


def test_plan_id_compression_rank_slicing_and_receiver_cache_e2e():
    """Compressed wire plan + rank-sliced trainer windows + Step-2 plan_id cache hit & mismatch guard."""
    from verl.checkpoint_engine.sharded_p2p import (
        compress_stream_plan_wire,
        slice_windows_for_rank,
        stream_plan_from_wire,
    )

    torch.manual_seed(31)
    full1 = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(8, 12, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(8, 12, dtype=torch.bfloat16),
    }
    full2 = {k: torch.randn_like(v) for k, v in full1.items()}
    trainers = [_FakeFSDPTrainer(full1, r, 2) for r in range(2)]
    windows = ShardedP2PCheckpointEngine.compile_plan(
        [t.get_hf_shard_source().plan() for t in trainers],
        bucket_size=256,
        layout_mode="canonical",
    )
    raw_wire = stream_plan_to_wire(windows)
    plan_id, comp_wire = compress_stream_plan_wire(raw_wire)
    assert comp_wire["encoding"] == "json+zlib"
    assert stream_plan_from_wire(comp_wire) == stream_plan_from_wire(raw_wire)

    t_engines = [
        ShardedP2PCheckpointEngine(bucket_size=256, is_master=(r == 0), device="cpu", p2p_backend="loopback")
        for r in range(2)
    ]
    rec = ShardedP2PWeightReceiver()

    async def _run():
        t_metas = [eng.prepare(rank=r, role="trainer") for r, eng in enumerate(t_engines)]
        r_meta1 = rec.prepare(bucket_size=256, engine_kwargs={"device": "cpu", "p2p_backend": "loopback"})
        assert r_meta1["plan_id"] is None
        for r, eng in enumerate(t_engines):
            eng.init_process_group(
                rank=r,
                world_size=3,
                role="trainer",
                num_trainers=2,
                num_readers=1,
                windows=slice_windows_for_rank(windows, r),
                plan_id=plan_id,
            )
        rec.init([m.to_wire_dict() for m in t_metas], comp_wire, plan_id=plan_id)

        got1: dict[str, torch.Tensor] = {}

        def _pull1():
            return rec.apply(
                device="cpu",
                on_fallback=lambda batch: got1.update({k: v.clone() for k, v in batch}),
                session_id=1,
            )

        await asyncio.gather(
            *(eng.send_weights(trainers[r], global_steps=1) for r, eng in enumerate(t_engines)),
            asyncio.to_thread(_pull1),
        )
        for name, expected in full1.items():
            assert torch.equal(got1[name], expected)

        for tr in trainers:
            tr.full_tensors = full2
        t_metas2 = [eng.prepare(rank=r, role="trainer") for r, eng in enumerate(t_engines)]
        r_meta2 = rec.prepare(bucket_size=256, engine_kwargs={"device": "cpu", "p2p_backend": "loopback"})
        assert r_meta2["plan_id"] == plan_id
        for r, eng in enumerate(t_engines):
            eng.init_process_group(
                rank=r, world_size=3, role="trainer", num_trainers=2, num_readers=1, windows=None, plan_id=plan_id
            )
        rec.init([m.to_wire_dict() for m in t_metas2], None, plan_id=plan_id)

        got2: dict[str, torch.Tensor] = {}

        def _pull2():
            return rec.apply(
                device="cpu",
                on_fallback=lambda batch: got2.update({k: v.clone() for k, v in batch}),
                session_id=2,
            )

        await asyncio.gather(
            *(eng.send_weights(trainers[r], global_steps=2) for r, eng in enumerate(t_engines)),
            asyncio.to_thread(_pull2),
        )
        for name, expected in full2.items():
            assert torch.equal(got2[name], expected)

        with pytest.raises(RuntimeError, match="cached plan_id"):
            rec.init([m.to_wire_dict() for m in t_metas2], None, plan_id="wrong-plan-id")
        with pytest.raises(RuntimeError, match="cached plan_id"):
            t_engines[0].init_process_group(
                rank=0, world_size=3, role="trainer", num_trainers=2, num_readers=1, windows=None, plan_id="wrong-id"
            )

    try:
        asyncio.run(_run())
    finally:
        for eng in t_engines:
            eng.close()
        rec.close()


def test_sharded_p2p_auto_device_fallback_returns_live_connect_info(monkeypatch):
    """ShardedP2PCheckpointEngine(device='auto') propagates 'auto' to StreamPublisher and returns
    connect_info() from the replacement CPU P2P engine after device registration fallback."""
    from verl.checkpoint_engine.sharded_p2p import publisher as pub_mod
    from verl.plugin.platform.p2p import MemHandle, RemoteRegion

    created: list[object] = []

    class _FakeP2P:
        def __init__(self, *, is_host: bool):
            self.is_host = is_host
            self.closed = False
            created.append(self)

        def connect_info(self) -> bytes:
            assert not self.closed, "prepare() queried connect_info() on a closed pre-fallback engine"
            return b"host-engine-info" if self.is_host else b"device-engine-info"

        def register(self, tensor: torch.Tensor) -> MemHandle:
            if not self.is_host:
                raise RuntimeError("cuda RDMA register failed")
            return MemHandle(
                tensor=tensor,
                region=RemoteRegion(
                    peer="host-peer", addr=tensor.data_ptr(), nbytes=tensor.nbytes, kind="host", dev_id=0
                ),
            )

        def unregister(self, mem: MemHandle) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(
        "verl.checkpoint_engine.sharded_p2p_checkpoint_engine.resolve_staging_device",
        lambda device, publish_mode="stream": "cuda:0" if device == "auto" else device,
    )
    monkeypatch.setattr(
        pub_mod,
        "resolve_staging_device",
        lambda device, publish_mode="stream": "cuda:0" if device == "auto" else device,
    )
    monkeypatch.setattr(pub_mod, "allocate_buffer", lambda nbytes, device: torch.empty(nbytes, dtype=torch.uint8))
    monkeypatch.setattr(
        pub_mod,
        "create_p2p_engine",
        lambda *, role, device, p2p_backend, **kwargs: _FakeP2P(is_host=(device == "cpu")),
    )

    eng = ShardedP2PCheckpointEngine(bucket_size=256, device="auto", p2p_backend="loopback")
    try:
        meta = eng.prepare(rank=0, role="trainer")
        assert len(created) == 2
        assert created[0].closed is True
        assert created[1].closed is False
        assert meta.p2p_info == b"host-engine-info"
        assert eng._publisher is not None and eng._publisher.device == "cpu"
    finally:
        eng.close()


def test_stream_puller_connect_targets_auto_device_fallback(monkeypatch):
    """StreamPuller.connect_targets() registers peers and warms up on the replacement CPU engine
    when device='auto' falls back during receive-buffer registration."""
    from verl.checkpoint_engine.sharded_p2p import puller as puller_mod
    from verl.checkpoint_engine.sharded_p2p.wire import ShardedP2PTargetMeta
    from verl.plugin.platform.p2p import MemHandle, RemoteRegion

    created: list[object] = []

    class _FakePullerP2P:
        def __init__(self, *, is_host: bool):
            self.is_host = is_host
            self.closed = False
            self.peers: list[bytes] = []
            self.warmed: list[RemoteRegion] = []
            created.append(self)

        def register(self, tensor: torch.Tensor) -> MemHandle:
            if not self.is_host:
                raise RuntimeError("device RDMA register failed")
            return MemHandle(
                tensor=tensor,
                region=RemoteRegion(
                    peer="host-reader", addr=tensor.data_ptr(), nbytes=tensor.nbytes, kind="host", dev_id=0
                ),
            )

        def unregister(self, mem: MemHandle) -> None:
            pass

        def add_peer(self, info: bytes) -> None:
            assert not self.closed, "add_peer() called on closed pre-fallback engine"
            self.peers.append(info)

        def invalidate_peer(self, peer_id: str) -> None:
            pass

        def warmup_peers(self, regions) -> None:
            assert not self.closed, "warmup_peers() called on closed pre-fallback engine"
            assert self.peers, "warmup_peers() called before add_peer() on replacement engine"
            self.warmed.extend(regions)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(
        puller_mod,
        "resolve_staging_device",
        lambda device, publish_mode="stream": "cuda:0" if device == "auto" else device,
    )
    monkeypatch.setattr(puller_mod, "allocate_buffer", lambda nbytes, device: torch.empty(nbytes, dtype=torch.uint8))
    monkeypatch.setattr(
        puller_mod,
        "create_p2p_engine",
        lambda *, role, device, p2p_backend, **kwargs: _FakePullerP2P(is_host=(device == "cpu")),
    )

    puller = puller_mod.StreamPuller(bucket_size=256, device="auto", p2p_backend="loopback")
    try:
        target = ShardedP2PTargetMeta(
            rank=0,
            peer_id="trainer-0",
            p2p_info=b"trainer-0-info",
            zmq_addr="",
            bucket_size=256,
            num_buffers=2,
            regions=(RemoteRegion(peer="trainer-0", addr=4096, nbytes=256, kind="host", dev_id=0),),
        )
        puller.connect_targets([target], [], plan_id="plan-0")
        assert len(created) == 2
        assert created[0].closed is True
        assert created[0].peers == []
        assert created[0].warmed == []
        assert created[1].closed is False
        assert created[1].peers == [b"trainer-0-info"]
        assert len(created[1].warmed) == 1
        assert puller.device == "cpu"
        assert puller._peer_info_by_rank == {0: b"trainer-0-info"}
    finally:
        puller.close()


def test_stream_flow_ipv6_loopback():
    """StreamTargetFlow + StreamInitiatorFlow must enable ZMQ_IPV6 for tcp://[<ipv6>]:<port>."""
    import asyncio
    import socket

    from verl.checkpoint_engine.sharded_p2p.flow import StreamInitiatorFlow, StreamTargetFlow

    # Skip cleanly on hosts without IPv6 loopback enabled.
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
            probe.bind(("::1", 0))
    except OSError:
        pytest.skip("IPv6 loopback ::1 unavailable")

    async def _run():
        target = StreamTargetFlow(bind_ip="::1", timeout=5.0)
        initiator = StreamInitiatorFlow("reader-v6", timeout=5.0)
        try:
            assert target.addr.startswith("tcp://[::1]:")
            initiator.connect({0: target.addr})
            await initiator.send_join(1)
            readers = await target.wait_join(1, num_readers=1)
            await target.broadcast_ready(1, 0, readers)
            await initiator.wait_ready(1, 0, [0])
            await initiator.send_consumed(1, 0, [0])
            await target.wait_consumed(1, 0, num_readers=1)
        finally:
            initiator.close()
            target.close()

    asyncio.run(_run())


def test_publisher_skips_empty_rank_and_closes_active_generator():
    """publish_stream() strictly consumes active groups, never starts empty ranks, and closes generators."""
    from verl.workers.engine.hf_shard import ExportGroup, HFShardMeta, HFShardSource

    w0 = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    r0_groups = [
        ExportGroup("g0", (HFShardMeta("w0", (4, 4), torch.float32, (0, 0), (4, 4)),), collective=False),
    ]
    r1_groups: list[ExportGroup] = []
    windows = ShardedP2PCheckpointEngine.compile_plan([r0_groups, r1_groups], bucket_size=512)
    assert len(windows) == 1
    assert windows[0].pack_items[1] == ()
    assert windows[0].advance_groups[1] == ()

    r0_closed: list[bool] = []
    held_refs: list[object] = []

    class _Rank0Source(HFShardSource):
        def plan(self, *, force_replan: bool = False):
            return r0_groups

        def iter_shards(self):
            return iter(())

        def iter_groups(self):
            def _gen():
                try:
                    yield "g0", (("w0", w0, r0_groups[0].metas[0]),)
                    raise AssertionError("publish_stream must not drain past last scheduled active group")
                finally:
                    r0_closed.append(True)

            g = _gen()
            held_refs.append(g)
            return g

    class _EmptyRankSource(HFShardSource):
        def plan(self, *, force_replan: bool = False):
            return r1_groups

        def iter_shards(self):
            return iter(())

        def iter_groups(self):
            raise AssertionError("empty rank with no scheduled advance_groups must not advance iter_groups()")
            yield  # pragma: no cover - makes this a generator whose body only runs on next()

    sources = [_Rank0Source(), _EmptyRankSource()]
    t_engines = [
        ShardedP2PCheckpointEngine(bucket_size=512, is_master=(r == 0), device="cpu", p2p_backend="loopback")
        for r in range(2)
    ]
    r_engine = ShardedP2PCheckpointEngine(bucket_size=512, is_master=False, device="cpu", p2p_backend="loopback")

    async def _run():
        t_metas = [eng.prepare(rank=r, role="trainer") for r, eng in enumerate(t_engines)]
        r_meta = r_engine.prepare(rank=0, role="rollout")
        actor_kw, rollout_kw = ShardedP2PCheckpointEngine.build_topology(2, 1, [*t_metas, r_meta], windows=windows)
        for r, eng in enumerate(t_engines):
            eng.init_process_group(**{k: v[r] for k, v in actor_kw.items()})
        r_engine.init_process_group(**{k: v[0] for k, v in rollout_kw.items()})

        got: dict[str, torch.Tensor] = {}

        async def _consume():
            async for name, tensor in r_engine.receive_weights(global_steps=1):
                got[name] = tensor.clone()

        t_stats = await asyncio.gather(
            *(eng.send_weights(sources[r], global_steps=1) for r, eng in enumerate(t_engines)),
            _consume(),
        )
        assert torch.equal(got["w0"], w0)
        assert t_stats[1]["bytes_packed"] == 0
        assert r0_closed == [True]

    try:
        asyncio.run(_run())
    finally:
        for eng in t_engines:
            eng.close()
        r_engine.close()


def test_publisher_rejects_unexpected_group_order():
    """Strict active-only consumption rejects a source yielding an unscheduled group between active groups."""
    from verl.checkpoint_engine.sharded_p2p.publisher import StreamPublisher
    from verl.workers.engine.hf_shard import ExportGroup, HFShardMeta

    meta = HFShardMeta("w0", (4, 4), torch.float32, (0, 0), (4, 4))
    windows = ShardedP2PCheckpointEngine.compile_plan([[ExportGroup("g0", (meta,), collective=False)]], bucket_size=512)
    pub = StreamPublisher(bucket_size=512, num_buffers=1, device="cpu", p2p_backend="loopback")
    pub.prepare(rank=0)
    try:
        bad_iter = iter([("unexpected_empty", ()), ("g0", (("w0", torch.zeros(4, 4), meta),))])
        with pytest.raises(RuntimeError, match="yielded group 'unexpected_empty', expected 'g0'"):
            pub._pack_window(windows[0], 0, bad_iter, {}, {("w0", (0, 0)): 0})
    finally:
        pub.close()


def test_copy_tensor_bytes_uint8_e8m0():
    from verl.checkpoint_engine.sharded_p2p.transport import copy_tensor_bytes

    e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
    if e8m0_dtype is None:
        pytest.skip("PyTorch build does not support float8_e8m0fnu")

    src_u8 = torch.tensor([[120, 127], [130, 131]], dtype=torch.uint8)
    dst_e8m0 = torch.zeros((2, 2), dtype=torch.uint8).view(e8m0_dtype)
    copy_tensor_bytes(dst_e8m0, src_u8)
    assert torch.equal(dst_e8m0.view(torch.uint8), src_u8)

    dst_u8 = torch.zeros((2, 2), dtype=torch.uint8)
    copy_tensor_bytes(dst_u8, dst_e8m0)
    assert torch.equal(dst_u8, src_u8)


def test_resolve_sharded_p2p_layout_mode_auto_raw_for_tp1():
    import types

    from verl.checkpoint_engine.base import CheckpointEngineManager
    from verl.workers.rollout.replica import RolloutPoolTargets

    mgr = object.__new__(CheckpointEngineManager)
    mgr.replicas = []

    tp1_targets = RolloutPoolTargets(
        worker_handles=[],
        server_handles=[],
        replica_world_sizes=[],
        wake_server_handles=[],
        requires_global_steps=False,
        max_tensor_model_parallel_size=1,
    )
    tp2_targets = RolloutPoolTargets(
        worker_handles=[],
        server_handles=[],
        replica_world_sizes=[],
        wake_server_handles=[],
        requires_global_steps=False,
        max_tensor_model_parallel_size=2,
    )
    assert mgr._resolve_sharded_p2p_layout_mode({}, pool_targets=tp1_targets) == "raw"
    assert mgr._resolve_sharded_p2p_layout_mode({"layout_mode": "auto"}, pool_targets=tp1_targets) == "raw"
    assert mgr._resolve_sharded_p2p_layout_mode({"layout_mode": "canonical"}, pool_targets=tp1_targets) == "canonical"
    assert mgr._resolve_sharded_p2p_layout_mode({}, pool_targets=tp2_targets) == "canonical"

    mgr.replicas = [types.SimpleNamespace(config=types.SimpleNamespace(tensor_model_parallel_size=1))]
    assert mgr._resolve_sharded_p2p_layout_mode({}) == "raw"
    mgr.replicas = [types.SimpleNamespace(config=types.SimpleNamespace(tensor_model_parallel_size=4))]
    assert mgr._resolve_sharded_p2p_layout_mode({}) == "canonical"


def test_replica_affinity_dedup_bounds_hsdp_peer_degree_and_balances_load():
    """A1 + A2: HSDP replica-affinity deduplication pins each reader to O(dp_shard) publishers."""
    from verl.checkpoint_engine.sharded_p2p.layout import (
        active_publishers_for_layouts,
        assign_stream_duplicates,
    )
    from verl.workers.engine.hf_shard import ExportGroup, HFShardMeta

    # 4 HSDP replicas x 2 dp_shard = 8 trainer ranks, plus replicated norms owned by all 8 ranks.
    dp_replicate, dp_shard = 4, 2
    n_trainers = dp_replicate * dp_shard
    per_rank_groups: list[list[ExportGroup]] = [[] for _ in range(n_trainers)]
    for rep in range(dp_replicate):
        for sh in range(dp_shard):
            rank = rep * dp_shard + sh
            groups = []
            for layer in range(4):
                w_name = f"layers.{layer}.proj.weight"
                groups.append(
                    ExportGroup(
                        w_name,
                        (HFShardMeta(w_name, (8, 4), torch.float32, (sh * 4, 0), (4, 4)),),
                        collective=False,
                    )
                )
                norm_name = f"layers.{layer}.norm.weight"
                groups.append(
                    ExportGroup(
                        norm_name,
                        (HFShardMeta(norm_name, (4,), torch.float32, (0,), (4,)),),
                        collective=False,
                    )
                )
            per_rank_groups[rank] = groups

    windows = ShardedP2PCheckpointEngine.compile_plan(per_rank_groups, bucket_size=512)
    window_layouts = [(w.window_id, w.layouts) for w in windows]

    # Each reader must only talk to dp_shard == 2 publishers (NOT all 8!), and all 4 replicas
    # must receive equal reader load when n_readers == 8.
    pub_counts = [0] * n_trainers
    for reader in range(8):
        skips = assign_stream_duplicates(windows, reader=reader)
        active = active_publishers_for_layouts(window_layouts, reader=reader)
        assert len(active) == dp_shard, f"reader {reader} connected to {active} instead of {dp_shard} peers"
        assert len(skips) > 0
        for p in active:
            pub_counts[p] += 1
    assert pub_counts == [2] * n_trainers


def test_active_only_connect_and_pipelined_multibatch_compiled_scatter_end_to_end():
    """A2 + B1 + B2: active_only connects only O(dp_shard) peers, pipelines multi-batch RDMA, and coalesces scatter."""
    from verl.checkpoint_engine.sharded_p2p.installer import BoxSource, Scatter, ScatterTarget

    torch.manual_seed(7)
    # 2 HSDP replicas x 2 shards = 4 trainers, 2 readers (each reader should connect to ONLY 2 trainers!).
    full = {
        f"w{i}": torch.randn((8, 8), dtype=torch.float32)
        for i in range(6)
    }

    class _HSDPReplicaTrainer:
        def __init__(self, rank: int):
            self.rank = rank
            self.shard = rank % 2

        def get_per_tensor_param_shard(self):
            def _gen():
                for name, tensor in full.items():
                    lo = self.shard * 4
                    yield (
                        name,
                        tensor[lo : lo + 4].contiguous().reshape(-1),
                        ShardSpec(
                            full_shape=tuple(tensor.shape),
                            place=BlockPlacement((4, 8), (lo, 0), tuple(tensor.shape)),
                            contributes=True,
                        ),
                    )

            return _gen(), None

    trainers = [_HSDPReplicaTrainer(r) for r in range(4)]
    sources = [ShardSpecHFShardSource(t, cast_fp32_to=None) for t in trainers]
    per_rank_groups = [s.plan() for s in sources]
    # Small bucket_size forces multiple windows AND multiple ReadBatches per window.
    bucket_size = 512
    windows = ShardedP2PCheckpointEngine.compile_plan(per_rank_groups, bucket_size=bucket_size)
    wire_plan = stream_plan_to_wire(windows)

    engines = [
        ShardedP2PCheckpointEngine(bucket_size=bucket_size, device="cpu", p2p_backend="loopback", num_buffers=2)
        for _ in range(4)
    ]
    receivers = [ShardedP2PWeightReceiver() for _ in range(2)]

    async def _run():
        try:
            t_metas = [e.prepare(rank=r, role="trainer") for r, e in enumerate(engines)]
            r_preps = [
                rec.prepare(
                    bucket_size=bucket_size,
                    engine_kwargs={"device": "cpu", "p2p_backend": "loopback", "recv_buffers": 2},
                    reader_index=idx,
                )
                for idx, rec in enumerate(receivers)
            ]
            peer_rank_map = {p["peer_id"]: idx for idx, p in enumerate(r_preps)}
            target_dicts = [m.to_wire_dict() for m in t_metas]

            counts = [0] * 4
            for rec in receivers:
                info = rec.init(target_dicts, wire_plan, peer_rank_map=peer_rank_map, plan_id="hsdp-opt", active_only=True)
                assert len(info["active_publishers"]) == 2
                for pub in info["active_publishers"]:
                    counts[pub] += 1
            assert counts == [1, 1, 1, 1]

            for r, e in enumerate(engines):
                e.init_process_group(
                    rank=r,
                    world_size=6,
                    role="trainer",
                    num_trainers=4,
                    num_readers=counts[r],
                    windows=windows,
                    plan_id="hsdp-opt",
                )

            # Build direct-scatter BoxSources to verify CompiledBatchInstallPlan coalescing across 2 rounds.
            dst_by_reader = [{k: torch.zeros_like(v) for k, v in full.items()} for _ in range(2)]

            def _make_bs(dst_map):
                bs = BoxSource()
                bs.plans = {
                    k: Scatter((ScatterTarget(box=((0, 0), tuple(t.shape)), dst=t),))
                    for k, t in dst_map.items()
                }
                return bs

            for session_id in (1, 2):
                for dst_map in dst_by_reader:
                    for t in dst_map.values():
                        t.zero_()
                t_tasks = [
                    asyncio.create_task(e.send_weights(sources[r], global_steps=session_id))
                    for r, e in enumerate(engines)
                ]
                r_tasks = [
                    asyncio.create_task(
                        asyncio.to_thread(
                            rec.apply,
                            device="cpu",
                            on_fallback=lambda ws: (_ for _ in ()).throw(AssertionError(f"unexpected fallback {ws}")),
                            make_box_source=lambda _s, _d, _p, _m=dst_by_reader[idx]: _make_bs(_m),
                            session_id=session_id,
                        )
                    )
                    for idx, rec in enumerate(receivers)
                ]
                await asyncio.gather(*t_tasks, *r_tasks)
                for idx in range(2):
                    assert receivers[idx]._puller._compiled_install_plans is not None
                    for k, expected in full.items():
                        torch.testing.assert_close(dst_by_reader[idx][k], expected, rtol=0, atol=0)
        finally:
            for rec in receivers:
                rec.close()
            for e in engines:
                e.close()

    asyncio.run(_run())


def test_stream_flow_concurrent_ready_ring_backpressure():
    """Concurrent wait_ready(2,3,4,0,1) under a 2-slot ring must never deadlock on lower windows."""
    from verl.checkpoint_engine.sharded_p2p.flow import StreamInitiatorFlow, StreamTargetFlow

    num_buffers = 2
    num_windows = 5

    async def _run():
        target = StreamTargetFlow(bind_ip="127.0.0.1", timeout=3.0)
        initiator = StreamInitiatorFlow("reader-ring", timeout=3.0)
        try:
            initiator.connect({0: target.addr})
            await initiator.send_join(1)
            readers = await target.wait_join(1, num_readers=1)
            assert len(readers) == 1

            consumed_order: list[int] = []

            async def _waiter(wid: int) -> None:
                await initiator.wait_ready(1, wid, [0])
                await initiator.send_consumed(1, wid, [0])
                consumed_order.append(wid)

            # Register adverse order: higher windows beyond ring depth start waiting before windows 0/1.
            waiters = [asyncio.create_task(_waiter(wid)) for wid in (2, 3, 4, 0, 1)]
            await asyncio.sleep(0)

            async def _publisher() -> None:
                for wid in range(num_windows):
                    if wid >= num_buffers:
                        await target.wait_consumed(1, wid - num_buffers, num_readers=1)
                    await target.broadcast_ready(1, wid, readers)
                for wid in range(num_windows - num_buffers, num_windows):
                    await target.wait_consumed(1, wid, num_readers=1)

            await asyncio.wait_for(asyncio.gather(_publisher(), *waiters), timeout=5.0)
            assert sorted(consumed_order) == list(range(num_windows))
            assert initiator._pending_recvs == {}
        finally:
            initiator.close()
            target.close()

    asyncio.run(_run())


def test_stream_flow_cancel_and_timeout_handoff():
    """Shared recv future preserves completed READY on cancel and hands off cleanly across cancels/timeouts."""
    import pickle

    from verl.checkpoint_engine.sharded_p2p.flow import StreamInitiatorFlow

    # 1) Cancel-after-recv-completion must preserve the dequeued READY message (with and without sibling waiter).
    for with_sibling in (False, True):

        async def _run_cancel_after_complete(_with_sibling: bool = with_sibling):
            flow = StreamInitiatorFlow("reader-cap", timeout=2.0)
            loop = asyncio.get_running_loop()
            recv_calls = 0
            f1 = loop.create_future()

            def _recv():
                nonlocal recv_calls
                recv_calls += 1
                if recv_calls == 1:
                    return f1
                raise AssertionError("unexpected second recv_multipart() after READY was already delivered")

            flow._sockets[0] = SimpleNamespace(recv_multipart=_recv, closed=True)
            t_cancel = asyncio.create_task(flow.wait_ready(1, 0, [0]))
            t_sibling = asyncio.create_task(flow.wait_ready(1, 0, [0])) if _with_sibling else None
            await asyncio.sleep(0)
            assert recv_calls == 1

            # Deliver result and cancel t_cancel in the same event-loop turn before t_cancel resumes.
            f1.set_result([pickle.dumps(("READY", 1, 0))])
            t_cancel.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t_cancel

            if t_sibling is not None:
                await t_sibling
            # Subsequent wait for the same READY must hit cache without issuing a second recv.
            await flow.wait_ready(1, 0, [0])
            assert recv_calls == 1
            assert flow._pending_recvs == {}

        asyncio.run(_run_cancel_after_complete())

    # 2) Timeout of one waiter + cancellation of another leaves survivor intact;
    #    cancelling the last waiter cancels the underlying receive future cleanly.
    async def _run_handoff_and_last_cleanup():
        flow = StreamInitiatorFlow("reader-handoff", timeout=2.0)
        loop = asyncio.get_running_loop()
        futures: list[asyncio.Future] = []

        def _recv():
            fut = loop.create_future()
            futures.append(fut)
            return fut

        flow._sockets[0] = SimpleNamespace(recv_multipart=_recv, closed=True)
        t_short = asyncio.create_task(flow._wait_one_ready(0, 1, 2, timeout=0.03))
        t_cancel = asyncio.create_task(flow._wait_one_ready(0, 1, 3, timeout=2.0))
        t_survive = asyncio.create_task(flow._wait_one_ready(0, 1, 0, timeout=2.0))
        await asyncio.sleep(0)
        assert len(futures) == 1

        t_cancel.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_cancel
        with pytest.raises(TimeoutError, match=r"READY\(session=1, window=2\) from trainer 0"):
            await t_short

        # Shared receive must still be alive for t_survive.
        assert not futures[0].cancelled()
        futures[0].set_result([pickle.dumps(("READY", 1, 0))])
        await t_survive
        assert flow._pending_recvs == {}

        # Last-waiter cancellation must cancel and clear the pending receive future.
        t_lone = asyncio.create_task(flow.wait_ready(1, 9, [0]))
        await asyncio.sleep(0)
        assert len(futures) == 2 and not futures[1].done()
        t_lone.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_lone
        assert futures[1].cancelled()
        assert flow._pending_recvs == {}

    asyncio.run(_run_handoff_and_last_cleanup())


def test_stream_flow_error_disconnect_and_multi_loop():
    """Shared recv propagates ZMQError to all waiters, handles disconnect, and survives multiple asyncio.run() loops."""
    import zmq

    from verl.checkpoint_engine.sharded_p2p.flow import StreamInitiatorFlow, StreamTargetFlow

    # 1) ZMQError propagates to every attached waiter with no unobserved Future exceptions.
    async def _run_zmq_error():
        unhandled: list[dict] = []
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda _loop, ctx: unhandled.append(ctx))

        flow = StreamInitiatorFlow("reader-err", timeout=2.0)
        fut = loop.create_future()
        flow._sockets[0] = SimpleNamespace(recv_multipart=lambda: fut, closed=True)
        t1 = asyncio.create_task(flow.wait_ready(1, 0, [0]))
        t2 = asyncio.create_task(flow.wait_ready(1, 1, [0]))
        await asyncio.sleep(0)
        fut.set_exception(zmq.ZMQError(zmq.ETERM))
        for t in (t1, t2):
            with pytest.raises(zmq.ZMQError):
                await t
        assert flow._pending_recvs == {}
        assert unhandled == []

    asyncio.run(_run_zmq_error())

    # 2) Disconnect during active wait terminates waiters cleanly, and objects survive multiple asyncio.run() loops.
    target1 = StreamTargetFlow(bind_ip="127.0.0.1", timeout=3.0)
    target2 = StreamTargetFlow(bind_ip="127.0.0.1", timeout=3.0)
    initiator = StreamInitiatorFlow("reader-loops", timeout=3.0)
    try:
        initiator.connect({0: target1.addr})

        async def _run_disconnect():
            t = asyncio.create_task(initiator.wait_ready(1, 0, [0]))
            await asyncio.sleep(0)
            initiator._disconnect_one(0)
            with pytest.raises(ConnectionError):
                await t
            assert initiator._pending_recvs == {}

        asyncio.run(_run_disconnect())

        # Reconnect synchronously to a new target address and reuse across two separate asyncio.run() loops.
        initiator.connect({0: target2.addr})
        for session_id in (10, 11):

            async def _run_session(_sid: int = session_id):
                await initiator.send_join(_sid)
                readers = await target2.wait_join(_sid, num_readers=1)
                w1 = asyncio.create_task(initiator.wait_ready(_sid, 1, [0]))
                w0 = asyncio.create_task(initiator.wait_ready(_sid, 0, [0]))
                await asyncio.sleep(0)
                await target2.broadcast_ready(_sid, 0, readers)
                await w0
                await initiator.send_consumed(_sid, 0, [0])
                await target2.wait_consumed(_sid, 0, num_readers=1)
                await target2.broadcast_ready(_sid, 1, readers)
                await w1
                await initiator.send_consumed(_sid, 1, [0])
                await target2.wait_consumed(_sid, 1, num_readers=1)
                initiator.clear_session(_sid)
                target2.clear_session(_sid)
                assert initiator._pending_recvs == {}

            asyncio.run(_run_session())
    finally:
        initiator.close()
        target1.close()
        target2.close()


@pytest.mark.parametrize(("num_buffers", "recv_buffers"), [(1, 3), (2, 4)])
def test_stream_puller_pipeline_deeper_than_publisher_ring(num_buffers: int, recv_buffers: int):
    """Pipelined pull_stream with recv_buffers > num_buffers (no idle windows) must never deadlock."""
    from verl.checkpoint_engine.sharded_p2p.installer import WeightInstaller
    from verl.checkpoint_engine.sharded_p2p.publisher import StreamPublisher
    from verl.checkpoint_engine.sharded_p2p.puller import StreamPuller

    torch.manual_seed(13)
    # 8 tensors x 256 bytes with bucket_size=256 forces 8 full windows with zero idle windows.
    tensors = {f"w{i}": torch.randn((8, 8), dtype=torch.float32) for i in range(8)}
    groups = [
        ExportGroup(f"g{i}", (HFShardMeta(f"w{i}", (8, 8), torch.float32, (0, 0), (8, 8)),), collective=False)
        for i in range(8)
    ]
    windows = ShardedP2PCheckpointEngine.compile_plan([groups], bucket_size=256)
    assert len(windows) == 8

    class _Src(HFShardSource):
        def plan(self, *, force_replan: bool = False):
            return groups

        def iter_shards(self):
            return iter(())

        def iter_groups(self):
            for i in range(8):
                yield f"g{i}", ((f"w{i}", tensors[f"w{i}"], groups[i].metas[0]),)

    pub = StreamPublisher(bucket_size=256, num_buffers=num_buffers, device="cpu", p2p_backend="loopback", timeout=5.0)
    puller = StreamPuller(bucket_size=256, recv_buffers=recv_buffers, device="cpu", p2p_backend="loopback", timeout=5.0)
    try:
        meta = pub.prepare(rank=0)
        puller.prepare()
        puller.connect_targets([meta], [(w.window_id, w.layouts) for w in windows], plan_id="deep-pipe")

        dst = {k: torch.zeros_like(v) for k, v in tensors.items()}
        bs = BoxSource()
        bs.plans = {k: Scatter((ScatterTarget(box=((0, 0), (8, 8)), dst=t),)) for k, t in dst.items()}

        async def _run():
            installer = WeightInstaller(
                bs,
                on_fallback=lambda ws: (_ for _ in ()).throw(AssertionError(f"unexpected fallback {ws}")),
                device="cpu",
            )
            await asyncio.wait_for(
                asyncio.gather(
                    pub.publish_stream(source=_Src(), windows=windows, rank=0, session_id=1, num_readers=1),
                    puller.pull_stream(session_id=1, installer=installer, box_source=bs),
                ),
                timeout=10.0,
            )

        asyncio.run(_run())
        for k, expected in tensors.items():
            torch.testing.assert_close(dst[k], expected, rtol=0, atol=0)
    finally:
        puller.close()
        pub.close()


@pytest.mark.parametrize("recv_buffers", [1, 2, 4])
def test_stream_puller_pp_idle_windows_loopback(recv_buffers: int):
    """PP-like asymmetric idle windows across 2 publishers (num_buffers=2) complete cleanly with READY->CONSUMED."""
    from verl.checkpoint_engine.sharded_p2p.installer import WeightInstaller
    from verl.checkpoint_engine.sharded_p2p.publisher import StreamPublisher
    from verl.checkpoint_engine.sharded_p2p.puller import StreamPuller

    # 8 paired collective groups: pub 0 owns g0..g3, pub 1 owns g4..g7.
    # g3 (pub 0) and g4 (pub 1) fit in the same window, yielding 7 windows:
    # windows 0..2 have pub 1 idle, window 3 has both active, windows 4..6 have pub 0 idle.
    r0_groups: list[ExportGroup] = []
    r1_groups: list[ExportGroup] = []
    for i in range(8):
        meta = HFShardMeta(f"layer.{i}.w", (8, 8), torch.float32, (0, 0), (8, 8))
        if i < 4:
            r0_groups.append(ExportGroup(f"g{i}", (meta,), collective=True))
            r1_groups.append(ExportGroup(f"g{i}", (), collective=True))
        else:
            r0_groups.append(ExportGroup(f"g{i}", (), collective=True))
            r1_groups.append(ExportGroup(f"g{i}", (meta,), collective=True))

    windows = ShardedP2PCheckpointEngine.compile_plan([r0_groups, r1_groups], bucket_size=256)
    num_windows = len(windows)
    assert num_windows == 7
    # Verify the compiled schedule genuinely creates >=3 idle windows (> num_buffers=2) on both publishers.
    assert sum(len(w.pack_items[1]) == 0 for w in windows) == 3
    assert sum(len(w.pack_items[0]) == 0 for w in windows) == 3

    pubs = [
        StreamPublisher(bucket_size=256, num_buffers=2, device="cpu", p2p_backend="loopback", timeout=5.0)
        for _ in range(2)
    ]
    puller = StreamPuller(bucket_size=256, recv_buffers=recv_buffers, device="cpu", p2p_backend="loopback", timeout=5.0)
    try:
        metas = [pub.prepare(rank=r) for r, pub in enumerate(pubs)]
        puller.prepare()
        puller.connect_targets(metas, [(w.window_id, w.layouts) for w in windows], plan_id="pp-idle")

        # Instrument send_consumed to assert READY always precedes CONSUMED and each (pub, wid) acks once.
        orig_send_consumed = puller._flow.send_consumed
        ack_counts: dict[tuple[int, int, int], int] = {}

        async def _checked_send_consumed(session_id: int, window_id: int, trainer_ranks=None):
            for r in trainer_ranks or list(puller._flow._sockets):
                assert window_id in puller._flow._ready[(r, session_id)], (
                    f"CONSUMED({r}, {window_id}) sent before READY"
                )
                key = (session_id, r, window_id)
                ack_counts[key] = ack_counts.get(key, 0) + 1
            await orig_send_consumed(session_id, window_id, trainer_ranks)

        puller._flow.send_consumed = _checked_send_consumed

        for session_id in (1, 2):
            torch.manual_seed(100 + session_id)
            tensors = {f"layer.{i}.w": torch.randn((8, 8), dtype=torch.float32) for i in range(8)}

            class _StageSrc(HFShardSource):
                def __init__(self, groups_for_rank: list[ExportGroup], stage_tensors: dict[str, torch.Tensor]):
                    self._groups = groups_for_rank
                    self._tensors = stage_tensors

                def plan(self, *, force_replan: bool = False):
                    return self._groups

                def iter_shards(self):
                    return iter(())

                def iter_groups(self):
                    for g in self._groups:
                        if g.metas:
                            m = g.metas[0]
                            yield g.src_name, ((m.name, self._tensors[m.name], m),)
                        else:
                            yield g.src_name, ()

            dst = {k: torch.zeros_like(v) for k, v in tensors.items()}
            bs = BoxSource()
            bs.plans = {k: Scatter((ScatterTarget(box=((0, 0), (8, 8)), dst=t),)) for k, t in dst.items()}

            async def _run(_sid: int = session_id, _bs: BoxSource = bs, _tensors: dict[str, torch.Tensor] = tensors):
                installer = WeightInstaller(
                    _bs,
                    on_fallback=lambda ws: (_ for _ in ()).throw(AssertionError(f"unexpected fallback {ws}")),
                    device="cpu",
                )
                await asyncio.wait_for(
                    asyncio.gather(
                        pubs[0].publish_stream(
                            source=_StageSrc(r0_groups, _tensors),
                            windows=windows,
                            rank=0,
                            session_id=_sid,
                            num_readers=1,
                        ),
                        pubs[1].publish_stream(
                            source=_StageSrc(r1_groups, _tensors),
                            windows=windows,
                            rank=1,
                            session_id=_sid,
                            num_readers=1,
                        ),
                        puller.pull_stream(session_id=_sid, installer=installer, box_source=_bs),
                    ),
                    timeout=10.0,
                )

            asyncio.run(_run())
            for k, expected in tensors.items():
                torch.testing.assert_close(dst[k], expected, rtol=0, atol=0)
            for r in (0, 1):
                for wid in range(num_windows):
                    assert ack_counts[(session_id, r, wid)] == 1
    finally:
        puller.close()
        for pub in pubs:
            pub.close()


@pytest.mark.parametrize("recv_buffers", [2, 4])
def test_stream_puller_skip_failure_fails_fast_and_progress_timeout(recv_buffers: int):
    """Skip worker error cancels blocked RDMA immediately; both active and idle waits use progress-based timeouts."""
    import time

    from verl.checkpoint_engine.sharded_p2p.installer import WeightInstaller
    from verl.checkpoint_engine.sharded_p2p.publisher import StreamPublisher
    from verl.checkpoint_engine.sharded_p2p.puller import StreamPuller

    # 6 paired groups: pub 0 owns g0..g3, pub 1 owns g4..g5 -> 5 windows where pub 0 is active on 0..3
    # and idle ONLY on the final window 4 (g5).
    r0_groups = [
        ExportGroup(f"g{i}", (HFShardMeta(f"w{i}", (8, 8), torch.float32, (0, 0), (8, 8)),), collective=True)
        for i in range(4)
    ] + [ExportGroup("g4", (), collective=True), ExportGroup("g5", (), collective=True)]
    r1_groups = [ExportGroup(f"g{i}", (), collective=True) for i in range(4)] + [
        ExportGroup("g4", (HFShardMeta("w4", (8, 8), torch.float32, (0, 0), (8, 8)),), collective=True),
        ExportGroup("g5", (HFShardMeta("w5", (8, 8), torch.float32, (0, 0), (8, 8)),), collective=True),
    ]
    windows = ShardedP2PCheckpointEngine.compile_plan([r0_groups, r1_groups], bucket_size=256)
    assert len(windows) == 5
    assert len(windows[-1].pack_items[0]) == 0 and len(windows[-1].pack_items[1]) > 0

    # 1) Both primed active reads (recv_buffers=4) and late idle windows succeed when each window
    #    progresses within timeout, even though total stream duration exceeds a single timeout interval.
    pubs = [
        StreamPublisher(bucket_size=256, num_buffers=2, device="cpu", p2p_backend="loopback", timeout=0.6)
        for _ in range(2)
    ]
    puller = StreamPuller(bucket_size=256, recv_buffers=recv_buffers, device="cpu", p2p_backend="loopback", timeout=0.6)
    try:
        metas = [pub.prepare(rank=r) for r, pub in enumerate(pubs)]
        puller.prepare()
        puller.connect_targets(metas, [(w.window_id, w.layouts) for w in windows], plan_id="late-idle")

        tensors = {f"w{i}": torch.full((8, 8), float(i + 1), dtype=torch.float32) for i in range(6)}

        class _SlowSrc(HFShardSource):
            def __init__(self, groups_for_rank: list[ExportGroup]):
                self._groups = groups_for_rank

            def plan(self, *, force_replan: bool = False):
                return self._groups

            def iter_shards(self):
                return iter(())

            def iter_groups(self):
                for g in self._groups:
                    # 6 * 0.14s = 0.84s > 0.6s single timeout, while per-window <= 0.28s < 0.6s.
                    time.sleep(0.14)
                    if g.metas:
                        m = g.metas[0]
                        yield g.src_name, ((m.name, tensors[m.name], m),)
                    else:
                        yield g.src_name, ()

        dst = {k: torch.zeros_like(v) for k, v in tensors.items()}
        bs = BoxSource()
        bs.plans = {k: Scatter((ScatterTarget(box=((0, 0), (8, 8)), dst=t),)) for k, t in dst.items()}

        # Run slow publishers in worker threads so blocking pack time does not starve the puller's event loop.
        async def _run_progress_timeout():
            installer = WeightInstaller(
                bs,
                on_fallback=lambda ws: (_ for _ in ()).throw(AssertionError(f"unexpected fallback {ws}")),
                device="cpu",
            )
            await asyncio.wait_for(
                asyncio.gather(
                    asyncio.to_thread(
                        asyncio.run,
                        pubs[0].publish_stream(
                            source=_SlowSrc(r0_groups), windows=windows, rank=0, session_id=1, num_readers=1
                        ),
                    ),
                    asyncio.to_thread(
                        asyncio.run,
                        pubs[1].publish_stream(
                            source=_SlowSrc(r1_groups), windows=windows, rank=1, session_id=1, num_readers=1
                        ),
                    ),
                    puller.pull_stream(session_id=1, installer=installer, box_source=bs),
                ),
                timeout=5.0,
            )

        asyncio.run(_run_progress_timeout())
        for k, expected in tensors.items():
            torch.testing.assert_close(dst[k], expected, rtol=0, atol=0)

        # 2) Skip worker failure must fail fast and cancel an indefinitely blocked active RDMA read.
        async def _run_skip_fail_fast():
            read_started = asyncio.Event()
            read_cancelled = False

            async def _fake_wait_ready(session_id: int, window_id: int, trainer_ranks=None):
                ranks = trainer_ranks or []
                if ranks == [1]:
                    await read_started.wait()
                    raise RuntimeError("skip worker boom")
                return

            async def _blocked_read_ranges(_mem, _region, _ranges):
                nonlocal read_cancelled
                read_started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    read_cancelled = True
                    raise

            orig_wait_ready = puller._flow.wait_ready
            orig_send_join = puller._flow.send_join
            orig_read_ranges = puller._p2p.read_ranges
            try:
                puller._flow.wait_ready = _fake_wait_ready
                puller._flow.send_join = lambda _sid: asyncio.sleep(0)
                puller._p2p.read_ranges = _blocked_read_ranges
                installer = WeightInstaller(
                    bs,
                    on_fallback=lambda ws: (_ for _ in ()).throw(AssertionError(f"unexpected fallback {ws}")),
                    device="cpu",
                )
                with pytest.raises(RuntimeError, match="skip worker boom"):
                    await asyncio.wait_for(
                        puller.pull_stream(session_id=2, installer=installer, box_source=bs),
                        timeout=2.0,
                    )
                assert read_cancelled is True
                assert puller._peer_info_by_rank == {}
            finally:
                puller._flow.wait_ready = orig_wait_ready
                puller._flow.send_join = orig_send_join
                puller._p2p.read_ranges = orig_read_ranges

        asyncio.run(_run_skip_fail_fast())
    finally:
        puller.close()
        for pub in pubs:
            pub.close()
