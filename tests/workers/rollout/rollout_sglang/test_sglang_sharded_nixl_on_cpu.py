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
"""CPU unit tests for Phase 1 SGLang 1.0 ``sharded_nixl`` support."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import importlib.util
import pickle
import sys
import types
from collections import defaultdict, deque
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from verl.checkpoint_engine.sharded_nixl_layout import owned_name_filter
from verl.workers.config import RolloutConfig
from verl.workers.config.rollout import CheckpointEngineConfig
from verl.workers.engine.spec import ShardSpec
from verl.workers.rollout.base import RolloutLayout
from verl.workers.rollout.sglang.utils.sharded_weights import (
    compute_sglang_weight_ownership,
    dispatch_sharded_weight_buckets,
    pack_tensors_into_slab,
    run_on_tp_leader,
    stage_fusion_groups,
    validate_sglang_sharded_nixl_config,
)


@functools.cache
def _load_sharded_nixl_engine_mod():
    """Import ``sharded_nixl_checkpoint_engine`` even when ``nixl``/``cupy`` are absent."""
    try:
        from verl.checkpoint_engine import sharded_nixl_checkpoint_engine as mod

        return mod
    except ImportError:
        pass

    from verl.checkpoint_engine.base import CheckpointEngineRegistry

    stub_name = "verl.checkpoint_engine.nixl_checkpoint_engine"
    stub = types.ModuleType(stub_name)

    @dataclasses.dataclass
    class NixlAgentMetadata:
        agent_name: str
        agent_metadata: bytes
        zmq_ip: str
        zmq_port: int

    class NixlAgent:
        pass

    stub.NixlAgentMetadata = NixlAgentMetadata
    stub.NixlAgent = NixlAgent
    path = Path(__file__).resolve().parents[4] / "verl/checkpoint_engine/sharded_nixl_checkpoint_engine.py"
    spec = importlib.util.spec_from_file_location("_sglang_sharded_nixl_ce_cpu_test", path)
    mod = importlib.util.module_from_spec(spec)
    prev = sys.modules.get(stub_name)
    try:
        sys.modules[stub_name] = stub
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        CheckpointEngineRegistry._registry.pop("sharded_nixl", None)
        sys.modules.pop(spec.name, None)
        if prev is None:
            sys.modules.pop(stub_name, None)
        else:
            sys.modules[stub_name] = prev
    return mod


class _FakeNixlAgent:
    """In-process ``NixlAgent`` stand-in simulating NIXL WRITE + notifications + ZMQ messages."""

    def __init__(self, name: str, peers_by_name: dict[str, _FakeNixlAgent] | None = None):
        import zmq
        import zmq.asyncio

        self.agent_name = name
        self._ctx = zmq.asyncio.Context()
        self.socket = self._ctx.socket(zmq.PULL)
        self.socket.bind(f"inproc://sgl-snx-test-{name}-{id(self)}")
        self.messages: dict[str, asyncio.Queue] = defaultdict(asyncio.Queue)
        self._notifs: dict[str, deque[bytes]] = defaultdict(deque)
        self._peers = peers_by_name if peers_by_name is not None else {}
        self._peers[name] = self
        self._mem_by_addr: dict[int, torch.Tensor] = {}

    def close(self):
        self.socket.close(0)
        self._ctx.term()

    def register_memory(self, buf: torch.Tensor):
        self._mem_by_addr[buf.data_ptr()] = buf
        return buf.data_ptr()

    def deregister_memory(self, _rd):
        pass

    def get_agent_metadata(self):
        mod = _load_sharded_nixl_engine_mod()
        return mod.NixlAgentMetadata(self.agent_name, b"meta", "127.0.0.1", 0)

    def add_remote_agent(self, meta):
        return meta.agent_name

    def remove_remote_agent(self, _name):
        pass

    def send_message(self, peer: str, msg: dict):
        self._peers[peer].messages[self.agent_name].put_nowait(msg)

    async def read_message(self, peer: str):
        return await self.messages[peer].get()

    def send_notif(self, peer: str, notif: bytes):
        self._peers[peer]._notifs[self.agent_name].append(notif)

    def get_new_notifs(self):
        out = {k: list(v) for k, v in self._notifs.items() if v}
        self._notifs.clear()
        return out

    def get_xfer_descs(self, descs, mem_type=None):
        return list(descs)

    def initialize_xfer(self, op: str, local_descs, remote_descs, remote_name: str, notif: bytes):
        assert op == "WRITE"
        return (local_descs, remote_descs, remote_name, notif)

    def transfer(self, handle):
        local_descs, remote_descs, remote_name, notif = handle
        remote_agent = self._peers[remote_name]
        for (laddr, length, _ldev), (raddr, rlen, _rdev) in zip(local_descs, remote_descs, strict=True):
            assert length == rlen
            src = self._find_slice(self._mem_by_addr, laddr, length)
            dst = self._find_slice(remote_agent._mem_by_addr, raddr, length)
            dst.copy_(src)
        remote_agent._notifs[self.agent_name].append(notif)
        return "DONE"

    @staticmethod
    def _find_slice(mem_map: dict[int, torch.Tensor], addr: int, length: int) -> torch.Tensor:
        for base, buf in mem_map.items():
            if base <= addr and addr + length <= base + buf.numel():
                off = addr - base
                return buf[off : off + length]
        raise KeyError(f"address {addr:#x} (+{length}) not registered")

    def check_xfer_state(self, _handle):
        return "DONE"

    def release_xfer_handle(self, _handle):
        pass


def _make_cpu_engine(name: str, peers_by_name: dict[str, _FakeNixlAgent], bucket_size: int = 128, **kwargs):
    cls = _load_sharded_nixl_engine_mod().ShardedNixlCheckpointEngine
    eng = cls(bucket_size=bucket_size, device="cpu", align=16, **kwargs)
    agent = _FakeNixlAgent(name, peers_by_name)
    eng.agent = agent
    eng.bufs = [torch.zeros(bucket_size, dtype=torch.uint8) for _ in range(eng.num_buffers)]
    eng.reg_descs = [agent.register_memory(b) for b in eng.bufs]
    eng.buf_descs = [(b.data_ptr(), bucket_size, 0) for b in eng.bufs]
    return eng


# ---------------------------------------------------------------------------
# 1. EPLB / config validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"enable_eplb": True},
        {"enable-eplb": True},
        {"ep_num_redundant_experts": 4},
        {"ep-num-redundant-experts": 2},
        {"init_expert_location": "/tmp/expert_map.json"},
        {"init-expert-location": '{"0": [0, 1]}'},
    ],
)
def test_validate_sglang_sharded_nixl_rejects_eplb(kwargs):
    with pytest.raises(NotImplementedError):
        validate_sglang_sharded_nixl_config(_rollout(engine_kwargs={"sglang": kwargs}))


@pytest.mark.parametrize(
    "kwargs",
    [
        None,
        {},
        {"enable_eplb": False, "eplb_algorithm": "auto", "ep_num_redundant_experts": 0},
        {"init_expert_location": "trivial"},
        {"init_expert_location": None},
    ],
)
def test_validate_sglang_sharded_nixl_allows_static_placement(kwargs):
    validate_sglang_sharded_nixl_config(_rollout(engine_kwargs={"sglang": kwargs}))


# ---------------------------------------------------------------------------
# 2. RolloutLayout ownership computation
# ---------------------------------------------------------------------------


def _rollout(**kwargs):
    return RolloutConfig(name="sglang", checkpoint_engine=CheckpointEngineConfig(backend="sharded_nixl"), **kwargs)


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        ({"data_parallel_size": 2}, "data_parallel_size"),
        ({"pipeline_model_parallel_size": 2}, "pipeline_model_parallel_size"),
        ({"disaggregation": {"enabled": True}}, "PD disaggregation"),
        ({"engine_kwargs": {"sglang": {"pp_size": 2}}}, "pp_size"),
        ({"engine_kwargs": {"sglang": {"dp_size": 2}}}, "dp_size"),
    ],
)
def test_unsupported_topology(kwargs, reason):
    with pytest.raises(NotImplementedError, match=reason):
        validate_sglang_sharded_nixl_config(_rollout(**kwargs))


@pytest.mark.parametrize("key", ["tp_size", "ep_size"])
def test_mismatched_engine_topology(key):
    with pytest.raises(ValueError, match=key):
        validate_sglang_sharded_nixl_config(_rollout(engine_kwargs={"sglang": {key: 4}}))


def _make_configs(*, tp, ep, hf_config):
    cfg = _rollout(tensor_model_parallel_size=tp, expert_parallel_size=ep)
    return cfg, SimpleNamespace(hf_config=hf_config)


def test_ownership_dense():
    cfg, mcfg = _make_configs(tp=2, ep=1, hf_config=SimpleNamespace(num_hidden_layers=4))
    lay = compute_sglang_weight_ownership(cfg, mcfg, rollout_rank=1)
    assert lay == RolloutLayout(
        tp_size=2,
        tp_rank=1,
        pp_size=1,
        pp_rank=0,
        ep_size=1,
        ep_rank=0,
        layer_range=None,
        local_experts={},
        wire_formats=["named_tensors"],
    )


def test_ownership_moe_qwen_deepseek_vlm_and_filter():
    # Qwen3-MoE: num_experts
    cfg, mcfg = _make_configs(
        tp=4,
        ep=4,
        hf_config=SimpleNamespace(num_hidden_layers=4, num_experts=128),
    )
    all_experts_per_layer: dict[int, set[int]] = defaultdict(set)
    for r in range(4):
        lay = compute_sglang_weight_ownership(cfg, mcfg, rollout_rank=r)
        assert lay.tp_rank == r and lay.ep_rank == r
        assert lay.layer_range is None
        assert lay.wire_formats == ["named_tensors"]
        for layer in range(4):
            assert lay.local_experts[layer] == list(range(r * 32, (r + 1) * 32))
            all_experts_per_layer[layer].update(lay.local_experts[layer])
    assert all(all_experts_per_layer[layer] == set(range(128)) for layer in range(4))

    # owned_name_filter keeps dense weights, owned experts, and MTP layer >= num_hidden_layers when pp=1
    owns_r1 = owned_name_filter(compute_sglang_weight_ownership(cfg, mcfg, rollout_rank=1))
    assert owns_r1("model.embed_tokens.weight")
    assert owns_r1("model.layers.0.self_attn.q_proj.weight")
    assert owns_r1("model.layers.0.mlp.experts.32.gate_proj.weight")
    assert not owns_r1("model.layers.0.mlp.experts.31.gate_proj.weight")
    assert owns_r1("model.layers.4.self_attn.q_proj.weight")  # MTP layer preserved at pp=1

    # DeepSeek-V3/V4: n_routed_experts
    ds_cfg, ds_mcfg = _make_configs(tp=2, ep=2, hf_config=SimpleNamespace(num_hidden_layers=2, n_routed_experts=64))
    ds_lay = compute_sglang_weight_ownership(ds_cfg, ds_mcfg, rollout_rank=1)
    assert ds_lay.local_experts == {0: list(range(32, 64)), 1: list(range(32, 64))}

    # VLM: text_config
    vlm_cfg, vlm_mcfg = _make_configs(
        tp=2,
        ep=2,
        hf_config=SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=2, num_local_experts=8)),
    )
    vlm_lay = compute_sglang_weight_ownership(vlm_cfg, vlm_mcfg, rollout_rank=0)
    assert vlm_lay.local_experts == {0: [0, 1, 2, 3], 1: [0, 1, 2, 3]}

    # Indivisible experts fail loud
    bad_cfg, bad_mcfg = _make_configs(tp=3, ep=3, hf_config=SimpleNamespace(num_hidden_layers=2, num_experts=8))
    with pytest.raises(ValueError, match="divisible"):
        compute_sglang_weight_ownership(bad_cfg, bad_mcfg, rollout_rank=0)


# ---------------------------------------------------------------------------
# 3. Slab packing & 4. Fusion-group staging
# ---------------------------------------------------------------------------


def test_pack_tensors_into_slab_mixed_dtypes_and_empty():
    assert pack_tensors_into_slab([], device="cpu") == (None, [])

    t0 = torch.randn(3, 5, dtype=torch.bfloat16)
    t1 = torch.arange(7, dtype=torch.int64)
    t2 = torch.empty(0, 4, dtype=torch.float32)
    t3 = torch.tensor([True, False, True], dtype=torch.bool)
    slab, packed = pack_tensors_into_slab([("a", t0), ("b", t1), ("empty", t2), ("flag", t3)], device="cpu")

    assert slab is not None and slab.dtype == torch.uint8 and slab.is_contiguous()
    slab_ptr = slab.untyped_storage().data_ptr()
    for name, pt in packed:
        if pt.numel() > 0:
            assert pt.untyped_storage().data_ptr() == slab_ptr
            assert pt.data_ptr() % 256 == slab.data_ptr() % 256 or (pt.data_ptr() - slab.data_ptr()) % 256 == 0
        else:
            assert name == "empty" and pt.shape == (0, 4)

    got = dict(packed)
    assert torch.equal(got["a"], t0) and torch.equal(got["b"], t1) and torch.equal(got["flag"], t3)


def test_stage_fusion_groups_across_buckets():
    groups = ((".self_attn.wq_a.weight", ".self_attn.wkv.weight"),)
    buf = torch.arange(16, dtype=torch.float32)
    wq = buf[:4].view(2, 2)
    wkv = buf[4:8].view(2, 2)
    other = torch.ones(2, 2)

    staged = {}
    out0 = stage_fusion_groups(
        [("model.layers.0.self_attn.wq_a.weight", wq.detach()), ("model.layers.0.norm.weight", other)],
        staged,
        groups,
    )
    assert [n for n, _ in out0] == ["model.layers.0.norm.weight"]
    assert len(staged) == 1
    # Mutate original staging buffer to prove the held member was cloned off the buffer view.
    buf.zero_()

    out1 = stage_fusion_groups([("model.layers.0.self_attn.wkv.weight", wkv)], staged, groups)
    assert [n for n, _ in out1] == ["model.layers.0.self_attn.wq_a.weight", "model.layers.0.self_attn.wkv.weight"]
    assert torch.equal(out1[0][1], torch.arange(4, dtype=torch.float32).view(2, 2))
    assert not staged


# ---------------------------------------------------------------------------
# 5. Lockstep heterogeneous bucket dispatch
# ---------------------------------------------------------------------------


def _dispatch_worker(rank, init_method):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        asyncio.run(_exercise_dispatch(rank))
    finally:
        dist.destroy_process_group()


async def _exercise_dispatch(rank):
    group = dist.group.WORLD
    sent = []
    acked = []
    tensor = torch.full((2, 2), float(rank + 1))

    async def fail_session():
        raise ConnectionError("begin failed")

    with pytest.raises(RuntimeError, match="begin failed"):
        await run_on_tp_leader(fail_session, group=group, leader_rank=0)

    async def dispatch(fault=None):
        async def buckets():
            for owner in (0, 1):
                if rank == 1 and owner == 1:
                    if fault == "checksum":
                        raise RuntimeError("checksum mismatch")
                    if fault == "early end":
                        return
                yield [(f"expert.{rank}.base_layer.weight", tensor)] if owner == rank else []
                acked.append(owner)
            yield []

        def preprocess(t):
            if fault == "pack" and rank == 1:
                raise MemoryError("GPU OOM")
            return t

        def serialize(items):
            if fault == "serialize" and rank == 1 and items:
                raise ValueError("invalid IPC")
            return pickle.dumps(items)

        async def send(blobs):
            assert rank == 0
            if fault == "HTTP" and len(sent) == 1:
                raise ConnectionError("http 500")
            sent.append([pickle.loads(blob) for blob in blobs])

        return await dispatch_sharded_weight_buckets(
            buckets(),
            leader_rank=0,
            group=group,
            device="cpu",
            serialize_fn=serialize,
            send_fn=send,
            preprocess_fn=preprocess,
            strip_name_fn=lambda name: name.replace(".base_layer.", "."),
        )

    # Each failure happens on the second bucket. Neither rank may ACK it, and
    # the process group must still be usable for a full retry.
    for fault, reason in [
        ("checksum", "checksum mismatch"),
        ("early end", "different numbers"),
        ("pack", "GPU OOM"),
        ("serialize", "invalid IPC"),
        ("HTTP", "http 500"),
    ]:
        sent.clear()
        acked.clear()
        with pytest.raises(RuntimeError, match=reason):
            await dispatch(fault)
        assert acked == [0]
        assert len(sent) == (1 if rank == 0 else 0)

    sent.clear()
    acked.clear()
    assert await dispatch() == 2
    assert acked == [0, 1]
    if rank == 0:
        assert len(sent) == 2
        for owner, blobs in enumerate(sent):
            assert blobs[1 - owner] == []
            [(name, weight)] = blobs[owner]
            assert name == f"expert.{owner}.weight"
            assert torch.equal(weight, torch.full((2, 2), float(owner + 1)))


def test_dispatch_two_ranks_failure_and_retry(tmp_path):
    torch.multiprocessing.spawn(_dispatch_worker, args=((tmp_path / "gloo").as_uri(),), nprocs=2)


def test_single_rank_dispatch_and_incomplete_fusion(tmp_path):
    dist.init_process_group("gloo", init_method=(tmp_path / "single").as_uri(), rank=0, world_size=1)
    try:
        sent = []

        async def send(blobs):
            sent.append(pickle.loads(blobs[0]))

        async def dispatch(buckets):
            return await dispatch_sharded_weight_buckets(
                buckets,
                leader_rank=0,
                group=dist.group.WORLD,
                device="cpu",
                serialize_fn=pickle.dumps,
                send_fn=send,
                fusion_groups=((".a", ".b"),),
            )

        first = [("weight.a", torch.ones(1))]
        second = [("weight.b", torch.zeros(1))]
        with pytest.raises(RuntimeError, match="fused parameter groups never completed"):
            asyncio.run(dispatch([first]))
        assert not sent
        assert asyncio.run(dispatch([first, [], second])) == 1
        assert [name for name, _ in sent[0]] == ["weight.a", "weight.b"]
    finally:
        dist.destroy_process_group()


def test_checkpoint_engine_worker_update_weights_bucket_opt_in():
    """``CheckpointEngineWorker.update_weights`` routes to ``receive_weight_buckets`` only when
    the server adapter sets ``consumes_weight_buckets = True`` and the engine implements it."""
    from verl.checkpoint_engine.base import CheckpointEngineWorker

    calls = []

    class _Adapter:
        def __init__(self, consumes: bool):
            self.consumes_weight_buckets = consumes

        async def update_weights(self, weights, global_steps=None, wire_format="named_tensors"):
            calls.append((weights, global_steps, wire_format))

    class _Engine:
        wire_format = "named_tensors"

        def receive_weights(self, global_steps=None):
            return ("stream", global_steps)

        def receive_weight_buckets(self, global_steps=None):
            return ("buckets", global_steps)

    async def _run():
        w_bucket = SimpleNamespace(server_adapter=_Adapter(True), checkpoint_engine=_Engine())
        await CheckpointEngineWorker.update_weights.__wrapped__(w_bucket, global_steps=5)
        w_stream = SimpleNamespace(server_adapter=_Adapter(False), checkpoint_engine=_Engine())
        await CheckpointEngineWorker.update_weights.__wrapped__(w_stream, global_steps=6)

    asyncio.run(_run())
    assert calls == [
        (("buckets", 5), 5, "named_tensor_buckets"),
        (("stream", 6), 6, "named_tensors"),
    ]


# ---------------------------------------------------------------------------
# 6. ShardedNixlCheckpointEngine.receive_weight_buckets end-to-end (CPU)
# ---------------------------------------------------------------------------


def test_sharded_nixl_receive_weight_buckets_lockstep_and_ack_timing():
    cls = _load_sharded_nixl_engine_mod().ShardedNixlCheckpointEngine
    peers: dict[str, _FakeNixlAgent] = {}
    # bucket_size=128: w_big (256 B) spans 2 buckets; e0 and e1 (64 B each) sit in bucket 2.
    t_eng = _make_cpu_engine("t0", peers, bucket_size=128, is_master=True, notif_timeout_s=2.0, ack_timeout_s=2.0)
    g0 = _make_cpu_engine("g0", peers, bucket_size=128, notif_timeout_s=2.0, ack_timeout_s=2.0)
    g1 = _make_cpu_engine("g1", peers, bucket_size=128, notif_timeout_s=2.0, ack_timeout_s=2.0)

    # g0 owns expert 0 only; g1 owns expert 1 only; both own non-expert w_big.
    g0.set_rollout_layout(RolloutLayout(ep_size=2, ep_rank=0, local_experts={0: [0]}))
    g1.set_rollout_layout(RolloutLayout(ep_size=2, ep_rank=1, local_experts={0: [1]}))

    metas = [t_eng.prepare(), g0.prepare(), g1.prepare()]
    tkw, gkw = cls.build_topology(1, 2, metas)
    t_eng.init_process_group(**{k: v[0] for k, v in tkw.items()})
    g0.init_process_group(**{k: v[0] for k, v in gkw.items()})
    g1.init_process_group(**{k: v[1] for k, v in gkw.items()})

    torch.manual_seed(7)
    w_big = torch.randn(8, 16, dtype=torch.bfloat16)  # 256 bytes -> buckets 0 and 1
    e0 = torch.randn(4, 8, dtype=torch.bfloat16)  # 64 bytes -> bucket 2
    e1 = torch.randn(4, 8, dtype=torch.bfloat16)  # 64 bytes -> bucket 2
    params = [
        ("model.embed_tokens.weight", w_big),
        ("model.layers.0.mlp.experts.0.gate_proj.weight", e0),
        ("model.layers.0.mlp.experts.1.gate_proj.weight", e1),
    ]

    class _FakeTrainerEngine:
        model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_moe"))

        @staticmethod
        def get_per_tensor_param_shard():
            def _gen():
                for name, t in params:
                    spec = ShardSpec(full_shape=tuple(t.shape), place=0, contributes=True)
                    yield name, t, spec

            return _gen(), None

    async def _run():
        ack_count_before_resume = []
        orig_send_notif = g0.agent.send_notif
        acks_sent = []

        def _spy_send_notif(peer, notif):
            if notif[:3] == b"ACK":
                acks_sent.append(notif)
            return orig_send_notif(peer, notif)

        g0.agent.send_notif = _spy_send_notif

        async def _consume(eng, record_acks: bool = False):
            out = []
            async for bucket in eng.receive_weight_buckets(global_steps=1):
                if record_acks:
                    ack_count_before_resume.append(len(acks_sent))
                # Clone because the next iteration frees the staging slot.
                out.append([(n, t.clone()) for n, t in bucket])
            return out

        res_t, res_g0, res_g1 = await asyncio.gather(
            t_eng.send_weights(_FakeTrainerEngine(), global_steps=1),
            _consume(g0, record_acks=True),
            _consume(g1),
        )
        return res_t, res_g0, res_g1, ack_count_before_resume, len(acks_sent)

    try:
        metrics, buckets_g0, buckets_g1, acks_at_yield, total_acks = asyncio.run(_run())
        assert metrics is not None
        # Both generators yield the exact same number of buckets (3: bucket 0 empty due to big-tensor
        # span, bucket 1 has w_big, bucket 2 has each rank's owned expert).
        assert len(buckets_g0) == 3 and len(buckets_g1) == 3
        # ACK(S, k) is NEVER sent before the consumer resumes past bucket k.
        assert acks_at_yield == [0, 1, 2] and total_acks == 3

        flat_g0 = {n: t for b in buckets_g0 for n, t in b}
        flat_g1 = {n: t for b in buckets_g1 for n, t in b}
        assert set(flat_g0) == {"model.embed_tokens.weight", "model.layers.0.mlp.experts.0.gate_proj.weight"}
        assert set(flat_g1) == {"model.embed_tokens.weight", "model.layers.0.mlp.experts.1.gate_proj.weight"}
        assert torch.equal(flat_g0["model.embed_tokens.weight"], w_big)
        assert torch.equal(flat_g1["model.embed_tokens.weight"], w_big)
        assert torch.equal(flat_g0["model.layers.0.mlp.experts.0.gate_proj.weight"], e0)
        assert torch.equal(flat_g1["model.layers.0.mlp.experts.1.gate_proj.weight"], e1)
    finally:
        for e in (t_eng, g0, g1):
            e.agent.close()
