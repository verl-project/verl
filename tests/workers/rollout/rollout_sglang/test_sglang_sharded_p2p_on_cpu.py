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
"""CPU unit tests for Phase 1 SGLang 1.0 ``sharded_p2p`` support."""

from __future__ import annotations

import asyncio
import pickle
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from verl.checkpoint_engine.sharded_p2p_checkpoint_engine import ShardedP2PCheckpointEngine
from verl.checkpoint_engine.sharded_p2p_layout import owned_name_filter
from verl.workers.config import RolloutConfig
from verl.workers.config.rollout import CheckpointEngineConfig
from verl.workers.engine.spec import ShardSpec
from verl.workers.rollout.base import RolloutLayout
from verl.workers.rollout.sglang.utils.sharded_weights import (
    compute_sglang_weight_ownership,
    dispatch_sharded_weight_buckets,
    pack_tensors_into_slab,
    run_on_tp_leader,
    run_tp_leader_session,
    stage_fusion_groups,
    validate_sglang_sharded_p2p_config,
)


def _rollout(**kwargs):
    return RolloutConfig(name="sglang", checkpoint_engine=CheckpointEngineConfig(backend="sharded_p2p"), **kwargs)


def test_validate_sglang_sharded_p2p_config():
    for sglang_kw in (
        {"enable_eplb": True},
        {"enable-eplb": True},
        {"ep_num_redundant_experts": 4},
        {"init_expert_location": "/tmp/expert_map.json"},
    ):
        with pytest.raises(NotImplementedError):
            validate_sglang_sharded_p2p_config(_rollout(engine_kwargs={"sglang": sglang_kw}))

    for kw, reason in (
        ({"data_parallel_size": 2}, "data_parallel_size"),
        ({"pipeline_model_parallel_size": 2}, "pipeline_model_parallel_size"),
        ({"disaggregation": {"enabled": True}}, "PD disaggregation"),
        ({"engine_kwargs": {"sglang": {"pp_size": 2}}}, "pp_size"),
        ({"engine_kwargs": {"sglang": {"dp_size": 2}}}, "dp_size"),
    ):
        with pytest.raises(NotImplementedError, match=reason):
            validate_sglang_sharded_p2p_config(_rollout(**kw))

    for key in ("tp_size", "ep_size"):
        with pytest.raises(ValueError, match=key):
            validate_sglang_sharded_p2p_config(_rollout(engine_kwargs={"sglang": {key: 4}}))

    for sglang_kw in (None, {}, {"enable_eplb": False}, {"init_expert_location": "trivial"}):
        validate_sglang_sharded_p2p_config(_rollout(engine_kwargs={"sglang": sglang_kw}))


def test_compute_sglang_weight_ownership():
    def _own(tp, ep, rank, hf_cfg):
        return compute_sglang_weight_ownership(
            _rollout(tensor_model_parallel_size=tp, expert_parallel_size=ep),
            SimpleNamespace(hf_config=hf_cfg),
            rollout_rank=rank,
        )

    assert _own(2, 1, 1, SimpleNamespace(num_hidden_layers=4)) == RolloutLayout(
        tp_size=2, tp_rank=1, ep_size=1, ep_rank=0, local_experts={}, wire_formats=["named_tensors"]
    )

    qwen = _own(4, 4, 1, SimpleNamespace(num_hidden_layers=2, num_experts=128))
    assert qwen.local_experts == {0: list(range(32, 64)), 1: list(range(32, 64))}
    owns = owned_name_filter(qwen)
    assert owns("model.embed_tokens.weight")
    assert owns("model.layers.0.mlp.experts.32.gate_proj.weight")
    assert not owns("model.layers.0.mlp.experts.31.gate_proj.weight")
    assert owns("model.layers.2.self_attn.q_proj.weight")  # MTP layer preserved at pp=1

    ds = _own(2, 2, 1, SimpleNamespace(num_hidden_layers=2, n_routed_experts=64))
    assert ds.local_experts == {0: list(range(32, 64)), 1: list(range(32, 64))}

    vlm = _own(2, 2, 0, SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=2, num_local_experts=8)))
    assert vlm.local_experts == {0: [0, 1, 2, 3], 1: [0, 1, 2, 3]}

    with pytest.raises(ValueError, match="divisible"):
        _own(3, 3, 0, SimpleNamespace(num_hidden_layers=2, num_experts=8))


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
            assert (pt.data_ptr() - slab.data_ptr()) % 256 == 0
        else:
            assert name == "empty" and pt.shape == (0, 4)

    got = dict(packed)
    assert torch.equal(got["a"], t0) and torch.equal(got["b"], t1) and torch.equal(got["flag"], t3)


def test_stage_fusion_groups_across_buckets():
    groups = ((".self_attn.wq_a.weight", ".self_attn.wkv.weight"),)
    buf = torch.arange(16, dtype=torch.float32)
    wq = buf[:4].view(2, 2)
    wkv = buf[4:8].view(2, 2)

    staged = {}
    out0 = stage_fusion_groups(
        [("model.layers.0.self_attn.wq_a.weight", wq.detach()), ("model.layers.0.norm.weight", torch.ones(2, 2))],
        staged,
        groups,
    )
    assert [n for n, _ in out0] == ["model.layers.0.norm.weight"]
    buf.zero_()  # Held member must be cloned off the staging buffer view.

    out1 = stage_fusion_groups([("model.layers.0.self_attn.wkv.weight", wkv)], staged, groups)
    assert [n for n, _ in out1] == ["model.layers.0.self_attn.wq_a.weight", "model.layers.0.self_attn.wkv.weight"]
    assert torch.equal(out1[0][1], torch.arange(4, dtype=torch.float32).view(2, 2))
    assert not staged


def test_run_tp_leader_session_cleanup(monkeypatch):
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "broadcast_object_list", lambda *a, **kw: None)
    events = []

    async def _call(begin_err=None, end_err=None):
        events.clear()

        async def begin():
            events.append("begin")
            if begin_err is not None:
                raise begin_err

        async def body():
            events.append("body")
            return 42

        async def end():
            events.append("end")
            if end_err is not None:
                raise end_err

        return await run_tp_leader_session(begin_fn=begin, body_fn=body, end_fn=end, group=object(), leader_rank=0)

    assert asyncio.run(_call()) == 42 and events == ["begin", "body", "end"]

    with pytest.raises(RuntimeError, match="begin boom"):
        asyncio.run(_call(begin_err=RuntimeError("begin boom")))
    assert events == ["begin", "end"]

    with pytest.raises(RuntimeError, match="begin boom"):
        asyncio.run(_call(begin_err=RuntimeError("begin boom"), end_err=RuntimeError("no session")))
    assert events == ["begin", "end"]

    with pytest.raises(RuntimeError, match="end boom"):
        asyncio.run(_call(end_err=RuntimeError("end boom")))
    assert events == ["begin", "body", "end"]


def _dispatch_worker(rank, init_method):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        asyncio.run(_exercise_dispatch(rank))
    finally:
        dist.destroy_process_group()


async def _exercise_dispatch(rank):
    group = dist.group.WORLD
    sent, acked = [], []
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
            strip_name_fn=lambda name: name.replace(".base_layer.", "."),
        )

    for fault, reason in (
        ("checksum", "checksum mismatch"),
        ("early end", "different numbers"),
        ("serialize", "invalid IPC"),
        ("HTTP", "http 500"),
    ):
        sent.clear()
        acked.clear()
        with pytest.raises(RuntimeError, match=reason):
            await dispatch(fault)
        assert acked == [0]
        assert len(sent) == (1 if rank == 0 else 0)

    sent.clear()
    acked.clear()
    assert await dispatch() == 2 and acked == [0, 1]
    if rank == 0:
        for owner, blobs in enumerate(sent):
            assert blobs[1 - owner] == []
            [(name, weight)] = blobs[owner]
            assert name == f"expert.{owner}.weight"
            assert torch.equal(weight, torch.full((2, 2), float(owner + 1)))


def test_dispatch_two_ranks_failure_and_retry(tmp_path):
    torch.multiprocessing.spawn(_dispatch_worker, args=((tmp_path / "gloo").as_uri(),), nprocs=2)


def test_dispatch_incomplete_fusion(monkeypatch):
    def _all_gather(out, obj, group=None):
        out[0] = obj

    def _gather(obj, object_gather_list=None, dst=0, group=None):
        if object_gather_list is not None:
            object_gather_list[0] = obj

    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "all_gather_object", _all_gather)
    monkeypatch.setattr(dist, "gather_object", _gather)
    monkeypatch.setattr(dist, "broadcast_object_list", lambda *a, **kw: None)

    sent = []

    async def send(blobs):
        sent.append(pickle.loads(blobs[0]))

    async def dispatch(buckets):
        return await dispatch_sharded_weight_buckets(
            buckets,
            leader_rank=0,
            group=object(),
            device="cpu",
            serialize_fn=pickle.dumps,
            send_fn=send,
            fusion_groups=((".a", ".b"),),
        )

    first, second = [("weight.a", torch.ones(1))], [("weight.b", torch.zeros(1))]
    with pytest.raises(RuntimeError, match="fused parameter groups never completed"):
        asyncio.run(dispatch([first]))
    assert not sent
    assert asyncio.run(dispatch([first, [], second])) == 1
    assert [name for name, _ in sent[0]] == ["weight.a", "weight.b"]


def test_sharded_p2p_receive_weight_buckets_lockstep_and_ack_timing():
    def _eng(is_master=False):
        return ShardedP2PCheckpointEngine(
            bucket_size=128,
            device="cpu",
            p2p_backend="loopback",
            align=16,
            is_master=is_master,
            notif_timeout_s=5.0,
            ack_timeout_s=5.0,
        )

    t_eng, g0, g1 = _eng(is_master=True), _eng(), _eng()
    try:
        g0.set_rollout_layout(RolloutLayout(ep_size=2, ep_rank=0, local_experts={0: [0]}))
        g1.set_rollout_layout(RolloutLayout(ep_size=2, ep_rank=1, local_experts={0: [1]}))

        metas = [t_eng.prepare(), g0.prepare(), g1.prepare()]
        tkw, gkw = ShardedP2PCheckpointEngine.build_topology(1, 2, metas)
        t_eng.init_process_group(**{k: v[0] for k, v in tkw.items()})
        g0.init_process_group(**{k: v[0] for k, v in gkw.items()})
        g1.init_process_group(**{k: v[1] for k, v in gkw.items()})

        torch.manual_seed(7)
        w_big = torch.randn(8, 16, dtype=torch.bfloat16)  # 256 B -> buckets 0 and 1
        e0 = torch.randn(4, 8, dtype=torch.bfloat16)  # 64 B -> bucket 2
        e1 = torch.randn(4, 8, dtype=torch.bfloat16)  # 64 B -> bucket 2
        params = [
            ("model.embed_tokens.weight", w_big),
            ("model.layers.0.mlp.experts.0.gate_proj.weight", e0),
            ("model.layers.0.mlp.experts.1.gate_proj.weight", e1),
        ]

        class _FakeTrainer:
            model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_moe"))

            @staticmethod
            def get_per_tensor_param_shard():
                def _gen():
                    for name, t in params:
                        yield name, t, ShardSpec(full_shape=tuple(t.shape), place=0, contributes=True)

                return _gen(), None

        async def _run():
            ack_at_yield, acks_sent = [], []
            orig_send_notif = g0.channel.send_notif

            def _spy_send_notif(peer, notif):
                if notif[:3] == b"ACK":
                    acks_sent.append(notif)
                return orig_send_notif(peer, notif)

            g0.channel.send_notif = _spy_send_notif

            async def _consume(eng, record_acks=False):
                out = []
                async for bucket in eng.receive_weight_buckets(global_steps=1):
                    if record_acks:
                        ack_at_yield.append(len(acks_sent))
                    out.append([(n, t.clone()) for n, t in bucket])
                return out

            res_t, res_g0, res_g1 = await asyncio.gather(
                t_eng.send_weights(_FakeTrainer(), global_steps=1),
                _consume(g0, record_acks=True),
                _consume(g1),
            )
            return res_t, res_g0, res_g1, ack_at_yield, len(acks_sent)

        metrics, buckets_g0, buckets_g1, ack_at_yield, total_acks = asyncio.run(_run())
        assert metrics is not None
        assert len(buckets_g0) == 3 and len(buckets_g1) == 3
        assert ack_at_yield == [0, 1, 2] and total_acks == 3
        assert g0._sync_task is None and g1._sync_task is None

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
            e.close()
