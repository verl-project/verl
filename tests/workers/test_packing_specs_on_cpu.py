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

"""Engine-published packing contracts and real multi-process HSDP/EP sync-domain tests."""

import pickle
from contextlib import nullcontext
from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict
from torch.distributed.device_mesh import init_device_mesh

from verl.single_controller.base import Worker
from verl.single_controller.base.worker import DispatchInfo
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.microbatch_packing import PackingSpec
from verl.workers.engine.base import BaseEngine
from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead
from verl.workers.engine_workers import TrainingWorker


def _bare_engine(cls, **overrides):
    engine = cls.__new__(cls)
    config = dict(
        use_dynamic_bsz=True,
        infer_max_token_len_per_gpu=9,
        max_token_len_per_gpu=5,
        infer_micro_batch_size_per_gpu=None,
        micro_batch_size_per_gpu=None,
        use_fused_kernels=False,
        forward_only=False,
    )
    engine.engine_config = SimpleNamespace(**(config | overrides))
    engine.model_config = SimpleNamespace(hf_config=SimpleNamespace(num_hidden_layers=7, hidden_size=128))
    return engine


def test_reset_renames_actor_and_ref_contracts_and_matches_execution(monkeypatch):
    from verl.workers.engine.fsdp import transformer_impl

    for key, value in dict(RANK="0", WORLD_SIZE="1", MASTER_ADDR="localhost", MASTER_PORT="12345").items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda g: [3, 4])
    outer = Worker()

    def worker_for_role(sp, infer_cap, dynamic, hidden):
        worker = TrainingWorker.__new__(TrainingWorker)
        Worker.__init__(worker)
        worker._register_dispatch_collect_info("train", dp_rank=0, is_collect=True)
        engine = _bare_engine(FSDPTurboEngineWithLMHead, use_dynamic_bsz=dynamic, infer_max_token_len_per_gpu=infer_cap)
        worker.engine, worker.engine_config = engine, engine.engine_config
        worker.model_config = {}
        worker.loss_fn = lambda: None
        engine.ulysses_sequence_parallel_size = 1  # before Turbo initializes its CP state
        engine._parallel_state = SimpleNamespace(
            get_cp_group_size=lambda: sp, get_cp_group=lambda: None, get_data_group=lambda: "turbo_dp"
        )

        def initialize():
            engine.ulysses_sequence_parallel_size = 1
            engine._process_cp_config()
            engine.module = SimpleNamespace(
                config=SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=5, hidden_size=hidden))
            )

        monkeypatch.setattr(engine, "initialize", initialize)
        assert worker._query_dispatch_info("train").fwd_packing_spec is None
        return worker

    actor = worker_for_role(4, 9, True, 384)
    ref = worker_for_role(2, 6, True, 192)
    actor.reset()
    ref.engine_config.forward_only = True
    ref.reset()
    outer.set_dispatch_collect("actor", **actor.get_dispatch_collect())
    outer.set_dispatch_collect("ref", **ref.get_dispatch_collect())
    actor_info = outer._query_dispatch_info("actor")
    ref_info = outer._query_dispatch_info("ref")
    fwd, bwd = actor_info.fwd_packing_spec, actor_info.bwd_packing_spec
    assert (fwd.max_token_len, bwd.max_token_len, ref_info.fwd_packing_spec.max_token_len) == (36, 20, 12)
    assert ref_info.bwd_packing_spec.max_token_len is None
    assert (fwd.sp_size, fwd.pp_size, fwd.num_batches_divided_by, fwd.min_num_micro_batch) == (4, 1, 1, 1)
    assert actor.engine.get_model_hf_config().text_config.hidden_size == 384
    assert ref.engine.get_model_hf_config().text_config.hidden_size == 192
    assert actor_info.sync_group_id == 3
    assert outer.query_collect_info("ref").is_collect
    assert pickle.loads(pickle.dumps(actor_info)) == actor_info
    with pytest.raises(FrozenInstanceError):
        fwd.sp_size = 7

    engine = actor.engine
    monkeypatch.setattr(engine, "eval_mode", lambda **_: nullcontext())
    monkeypatch.setattr(engine, "train_mode", lambda **_: nullcontext())
    monkeypatch.setattr(engine, "optimizer_zero_grad", lambda: None)
    monkeypatch.setattr(engine, "get_data_parallel_group", lambda: None)
    monkeypatch.setattr(engine, "get_data_parallel_size", lambda: 1)
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)

    class Prepared(Exception):
        pass

    for method, spec in [(actor.infer_batch, fwd), (actor.train_batch, bwd)]:

        def prepare(*, data, spec=spec, **kwargs):
            assert tu.get_non_tensor_data(data, "use_dynamic_bsz", None)
            assert (
                tu.get_non_tensor_data(data, "max_token_len_per_gpu", None) * tu.get_non_tensor_data(data, "sp_size", 1)
                == spec.max_token_len
            )
            raise Prepared

        monkeypatch.setattr(transformer_impl, "prepare_micro_batches", prepare)
        with pytest.raises(Prepared):
            method(TensorDict({"loss_mask": torch.ones(1, 2)}, batch_size=[1]))

    ref.engine_config.use_dynamic_bsz = False
    ref.reset()  # refresh instead of double-registering; preserve topology
    assert ref._query_dispatch_info("train") == replace(
        ref_info, fwd_packing_spec=replace(ref_info.fwd_packing_spec, max_token_len=None)
    )


def test_unknown_engine_does_not_opt_in():
    assert _bare_engine(BaseEngine).get_packing_specs() == (PackingSpec(), PackingSpec())


def test_megatron_packing_specs_and_vpp_divisor(monkeypatch):
    mg = pytest.importorskip("verl.workers.engine.megatron.transformer_impl")

    engine = _bare_engine(mg.MegatronEngine, context_parallel_size=2, dynamic_context_parallel=False)
    monkeypatch.setattr(mg.mpu, "get_pipeline_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(mg.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: 2)
    engine.tf_config = SimpleNamespace(
        microbatch_group_size_per_vp_stage=6,
        num_layers=9,
        hidden_size=256,
        calculate_per_token_loss=False,
    )

    fwd, bwd = engine.get_packing_specs()
    assert (fwd.max_token_len, bwd.max_token_len) == (18, 10)
    assert bwd == replace(fwd, max_token_len=10)
    # VPP divisor uses lcm(pp_size=4, group=6) == 12 so all native & replacement schedules agree safely.
    assert (fwd.sp_size, fwd.pp_size, fwd.num_batches_divided_by) == (2, 4, 12)
    assert fwd.is_valid_num_rows(12) and not fwd.is_valid_num_rows(10)

    class Prepared(Exception):
        pass

    monkeypatch.setattr(mg, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, "get_data_parallel_group", lambda: None)
    monkeypatch.setattr(engine, "get_data_parallel_size", lambda: 1)

    for forward_only, spec in [(True, fwd), (False, bwd)]:

        def prepare(*, data, num_batches_divided_by, spec=spec, **kwargs):
            assert tu.get_non_tensor_data(data, "sp_size", None) == spec.sp_size
            assert num_batches_divided_by == spec.num_batches_divided_by
            raise Prepared

        monkeypatch.setattr(mg, "prepare_micro_batches", prepare)
        with pytest.raises(Prepared):
            engine.forward_backward_batch(
                TensorDict({"loss_mask": torch.ones(1, 2)}, batch_size=[1]),
                loss_function=None,
                forward_only=forward_only,
            )

    engine.engine_config.dynamic_context_parallel = True
    assert all(s.max_token_len is None for s in engine.get_packing_specs())
    engine.engine_config.dynamic_context_parallel = False
    engine.tf_config.dynamic_context_parallel = True
    assert all(s.max_token_len is None for s in engine.get_packing_specs())
    engine.tf_config.dynamic_context_parallel = False
    monkeypatch.setattr(mg.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: None)
    non_vpp = engine.get_packing_specs()[0]
    assert non_vpp.num_batches_divided_by == 1 and non_vpp.is_valid_num_rows(1)

    # Static-CP THD: publish the same padding requirements that both execution paths consume.
    engine.engine_config.use_remove_padding = True
    engine.engine_config.pad_to_length = True
    engine.engine_config.pad_to_length_bucket = 8
    engine.module = [SimpleNamespace(config=engine.tf_config)]
    monkeypatch.setattr(mg.mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mg.mpu, "get_context_parallel_world_size", lambda: 2)
    fwd, bwd = engine.get_packing_specs()
    assert fwd.sequence_length_alignment == 4 and fwd.batch_length_alignment == 8
    assert bwd == replace(fwd, max_token_len=10)

    def check_alignment(*, sequence_length_alignment, batch_length_alignment, **kwargs):
        assert (sequence_length_alignment, batch_length_alignment) == (4, 8)
        raise Prepared

    monkeypatch.setattr(mg, "prepare_micro_batches", check_alignment)
    data = TensorDict({"loss_mask": torch.ones(1, 2)}, batch_size=[1])
    tu.assign_non_tensor(data, max_token_len_per_gpu=5)
    with pytest.raises(Prepared):
        engine.forward_backward_batch(data, loss_function=None)

    # Contiguous fused attention requires at least 5 * 2 rows rounded up to the bucket (16).
    engine.tf_config.experimental_attention_variant = "dsv4_hybrid"
    engine.tf_config.csa_window_size = 5
    engine.engine_config.use_fused_kernels = True
    fwd, bwd = engine.get_packing_specs()
    assert fwd.can_pack and fwd.sequence_length_alignment == 2 and not bwd.can_pack
    with pytest.raises(ValueError, match="minimum THD rows"):
        engine.forward_backward_batch(data, loss_function=None)


def test_veomni_role_state():
    module = pytest.importorskip("verl.workers.engine.veomni.transformer_impl")
    engine = _bare_engine(module.VeOmniEngineWithLMHead, ulysses_parallel_size=1)
    engine.ulysses_sequence_parallel_size = 4
    fwd, bwd = engine.get_packing_specs()
    assert (fwd.sp_size, fwd.max_token_len, bwd.max_token_len) == (4, 36, 20)


def test_automodel_specs_and_hsdp_sync_group():
    module = pytest.importorskip("verl.workers.engine.automodel.transformer_impl")
    engine = _bare_engine(
        module.AutomodelEngine,
        cp_size=4,
        tp_size=2,
        distributed_strategy="fsdp2",
        dp_replicate_size=2,
        ep_size=1,
        defer_fsdp_grad_sync=False,
    )
    fwd, bwd = engine.get_packing_specs()
    assert (fwd.sp_size, fwd.max_token_len, bwd.max_token_len) == (1, 9, 5)

    # HSDP replicas are independent only when gradient synchronization is deferred.
    engine.device_mesh = SimpleNamespace(
        mesh_dim_names=("dp_replicate", "dp_shard", "dp"),
        get_group=lambda mesh_dim: f"group_{mesh_dim}",
    )
    assert engine.get_microbatch_sync_group() == "group_dp"
    engine.engine_config.defer_fsdp_grad_sync = True
    assert engine.get_microbatch_sync_group() == "group_dp_shard"
    engine.engine_config.ep_size = 4
    assert engine.get_microbatch_sync_group() == "group_dp"
    engine.engine_config.distributed_strategy = "ddp"
    engine.engine_config.ep_size = 1
    assert engine.get_microbatch_sync_group() is None


def test_titan_tp_multiplier_pp_and_hsdp_sync_group():
    module = pytest.importorskip("verl.workers.engine.torchtitan.transformer_impl")
    engine = _bare_engine(
        module.TorchTitanEngine,
        tensor_parallel_size=2,
        context_parallel_size=4,
        data_parallel_replicate_size=2,
        data_parallel_shard_size=4,
        expert_parallel_size=8,
    )
    shard_mesh = SimpleNamespace(get_group=lambda: "titan_dp_shard")
    dp_mesh = SimpleNamespace(get_group=lambda: "titan_dp")
    engine.parallel_dims = SimpleNamespace(
        pp=1,
        pp_enabled=False,
        get_optional_mesh=lambda name: shard_mesh if name == "dp_shard" else dp_mesh if name == "batch" else None,
    )
    fwd, bwd = engine.get_packing_specs()
    assert (fwd.sp_size, fwd.max_token_len, bwd.max_token_len) == (2, 18, 10)
    # Every backward synchronizes the full DP group, regardless of EP placement.
    assert engine.get_microbatch_sync_group() == "titan_dp"
    engine.engine_config.expert_parallel_size = 64
    assert engine.get_microbatch_sync_group() == "titan_dp"
    engine.engine_config.data_parallel_shard_size = 1
    engine.engine_config.expert_parallel_size = 1
    assert engine.get_microbatch_sync_group() == "titan_dp"
    engine.parallel_dims = SimpleNamespace(pp=2, pp_enabled=True)
    assert all(s.max_token_len is None and s.pp_size == 2 for s in engine.get_packing_specs())


def _sync_domains_worker(rank: int, world_size: int, rdzv: str) -> None:
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    dist.init_process_group(
        "gloo", rank=rank, world_size=world_size, init_method=f"file://{rdzv}", timeout=timedelta(seconds=30)
    )
    try:

        def gather_domains(dp_rank: int, group):
            sid = min(dist.get_process_group_ranks(group)) if group is not None else None
            info = DispatchInfo(dp_rank=dp_rank, is_mp_src=True, sync_group_id=sid)
            gathered = [None] * world_size
            dist.all_gather_object(gathered, info)
            return PPOTrainer._get_worker_sync_domains(SimpleNamespace(_dispatch_info={"train": gathered}), "train")

        # 1. Real PyTorch FSDP2 DeviceMesh (Full FSDP, HSDP, DDP, HSDP + Ulysses SP).
        for fsdp_sz, sp_sz, expected in [
            (-1, 1, [[0, 1, 2, 3, 4, 5, 6, 7]]),
            (4, 1, [[0, 1, 2, 3], [4, 5, 6, 7]]),
            (1, 1, [[0], [1], [2], [3], [4], [5], [6], [7]]),
            (4, 2, [[0, 1], [2, 3]]),
            (2, 4, [[0], [1]]),
        ]:
            full_dp = [list(range(world_size // sp_sz))]
            device_mesh = (
                init_device_mesh("cpu", (world_size,), mesh_dim_names=("fsdp",))
                if fsdp_sz < 0 or fsdp_sz >= world_size
                else init_device_mesh("cpu", (world_size // fsdp_sz, fsdp_sz), mesh_dim_names=("ddp", "fsdp"))
            )
            ulysses_mesh = (
                init_device_mesh("cpu", (world_size // sp_sz, sp_sz), mesh_dim_names=("dp", "sp"))
                if sp_sz > 1
                else None
            )
            for defer_sync, forward_only, target in [
                (True, False, expected),
                (False, False, full_dp),
                (False, True, expected),
            ]:
                eng = FSDPEngine.__new__(FSDPEngine)
                eng.engine_config = SimpleNamespace(
                    fsdp_size=fsdp_sz,
                    ulysses_sequence_parallel_size=sp_sz,
                    use_no_sync_for_gradient_accumulation=defer_sync,
                    forward_only=forward_only,
                )
                eng.device_mesh = device_mesh
                eng.ulysses_sequence_parallel_size = sp_sz
                eng.ulysses_device_mesh = ulysses_mesh
                doms, err = gather_domains(eng.get_data_parallel_rank(), eng.get_microbatch_sync_group())
                assert doms == target and err is None

        # 2. Real installed VeOmni ParallelState (Full FSDP, HSDP, HSDP+EP, HSDP+SP+EP, DDP, Colocated).
        try:
            from veomni.distributed import parallel_state as vps

            from verl.workers.engine.veomni.transformer_impl import VeOmniEngine
        except ImportError:
            vps = None
        if vps is not None:

            def make_veomni(fsdp_sz, sp_sz, ep_sz):
                dp_size = world_size // sp_sz
                dp_rep, dp_sh = (1, dp_size) if fsdp_sz < 0 or fsdp_sz >= dp_size else (dp_size // fsdp_sz, fsdp_sz)
                ps = vps._init_parallel_state(
                    dp_size=dp_size,
                    dp_replicate_size=dp_rep,
                    dp_shard_size=dp_sh,
                    ulysses_size=sp_sz,
                    extra_parallel_sizes=(ep_sz,),
                    extra_parallel_placement_innermost=(False,),
                    extra_parallel_names=("ep",),
                    dp_mode="fsdp2",
                    device_type="cpu",
                    name=None,
                )
                eng = VeOmniEngine.__new__(VeOmniEngine)
                eng._veomni_parallel_state = ps
                eng.ulysses_sequence_parallel_size = sp_sz
                return eng

            for fsdp_sz, sp_sz, ep_sz in [(-1, 1, 1), (4, 1, 1), (4, 1, 4), (2, 2, 4), (1, 1, 1)]:
                eng = make_veomni(fsdp_sz, sp_sz, ep_sz)
                group = eng.get_microbatch_sync_group()
                assert dist.get_world_size(group) == world_size // sp_sz
                doms, err = gather_domains(eng._veomni_parallel_state.dp_rank, group)
                assert doms == [list(range(world_size // sp_sz))] and err is None

            # Colocated roles can have different SP sizes, hence different full DP groups.
            eng_actor, eng_ref = make_veomni(2, 2, 4), make_veomni(-1, 1, 1)
            assert gather_domains(eng_actor._veomni_parallel_state.dp_rank, eng_actor.get_microbatch_sync_group()) == (
                [[0, 1, 2, 3]],
                None,
            )
            assert gather_domains(eng_ref._veomni_parallel_state.dp_rank, eng_ref.get_microbatch_sync_group()) == (
                [[0, 1, 2, 3, 4, 5, 6, 7]],
                None,
            )
            vps.clear_parallel_state()

        # 3. Real installed Megatron-Core ParallelState (EP, DDP, CP+EP, Megatron-FSDP).
        try:
            from megatron.core import parallel_state as mpu

            from verl.workers.engine.megatron.transformer_impl import MegatronEngine
        except ImportError:
            mpu = None
        if mpu is not None:
            for tp, cp, ep, mfsdp, expected in [
                (1, 1, 4, False, [[0, 1, 2, 3], [4, 5, 6, 7]]),
                (1, 1, 1, False, [[0], [1], [2], [3], [4], [5], [6], [7]]),
                (1, 2, 4, False, [[0, 1], [2, 3]]),
                (1, 2, 2, False, [[0], [1], [2], [3]]),
                (1, 1, 4, True, [[0, 1, 2, 3, 4, 5, 6, 7]]),
            ]:
                mpu.destroy_model_parallel()
                mpu.initialize_model_parallel(
                    tensor_model_parallel_size=tp,
                    pipeline_model_parallel_size=1,
                    context_parallel_size=cp,
                    expert_model_parallel_size=ep,
                    distributed_timeout_minutes=1,
                )
                eng = MegatronEngine.__new__(MegatronEngine)
                eng.engine_config = SimpleNamespace(use_megatron_fsdp=mfsdp, dynamic_context_parallel=False)
                doms, err = gather_domains(eng.get_data_parallel_rank(), eng.get_microbatch_sync_group())
                assert doms == expected and err is None
            mpu.destroy_model_parallel()
    finally:
        dist.destroy_process_group()


def test_real_backend_sync_domains_fsdp_veomni_megatron(tmp_path):
    mp.spawn(_sync_domains_worker, args=(8, str(tmp_path / "sync_domains")), nprocs=8)
