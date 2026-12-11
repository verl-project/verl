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
"""CPU unit tests for Megatron FP32 master-weight streaming export and checkpoint overlay."""

from __future__ import annotations

import ast
import json
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from safetensors.torch import save_file

from verl.workers.engine.megatron.utils.master_export import (
    can_export_fp32_master_weights,
    ensure_tasks_mapping_spec_mode,
    invalidate_tasks_mapping_caches,
    iter_fp32_master_conversion_tasks,
    iter_prestep_fp32_conversion_tasks,
    overlay_fp32_checkpoint_weights,
    world_can_export_fp32_master_weights,
)

REPO_ROOT = Path(__file__).resolve().parents[4]


class _FakeDistributedOptimizer:
    def __init__(
        self,
        *,
        data_parallel_group,
        buffers,
        model_param_group_index_map,
        range_maps,
        param_groups,
        model_float16_groups=None,
        shard_fp32_from_float16_groups=None,
        model_fp32_groups=None,
        shard_fp32_groups=None,
        config=None,
        ddp_config=None,
        is_stub_optimizer: bool = False,
    ):
        self.data_parallel_group = data_parallel_group
        self.buffers = buffers
        self.model_param_group_index_map = model_param_group_index_map
        self._range_maps = range_maps
        self.optimizer = SimpleNamespace(param_groups=param_groups)
        self.model_float16_groups = model_float16_groups
        self.shard_fp32_from_float16_groups = shard_fp32_from_float16_groups
        self.model_fp32_groups = model_fp32_groups
        self.shard_fp32_groups = shard_fp32_groups
        # Mirror Megatron-Core >=0.13 OptimizerConfig default: store_param_remainders=True even when
        # use_precision_aware_optimizer=False.
        self.config = config or SimpleNamespace(store_param_remainders=True, use_precision_aware_optimizer=False)
        self.ddp_config = ddp_config or SimpleNamespace()
        self.is_stub_optimizer = is_stub_optimizer

    def _get_model_param_range_map(self, param):
        return self._range_maps[param]


class _FakeFloat16OptimizerWithFloat16Params:
    def __init__(
        self,
        *,
        float16_groups,
        fp32_from_float16_groups,
        fp32_from_fp32_groups=(),
        config=None,
        ddp_config=None,
    ):
        self.float16_groups = float16_groups
        self.fp32_from_float16_groups = fp32_from_float16_groups
        self.fp32_from_fp32_groups = fp32_from_fp32_groups
        self.config = config or SimpleNamespace(store_param_remainders=True, use_precision_aware_optimizer=False)
        self.ddp_config = ddp_config or SimpleNamespace()
        self.is_stub_optimizer = False


def _install_fake_megatron_optimizer_modules(monkeypatch=None) -> None:
    """Install lightweight Megatron optimizer types when running on CPU-only test environments."""
    megatron_mod = types.ModuleType("megatron")
    core_mod = types.ModuleType("megatron.core")
    opt_pkg = types.ModuleType("megatron.core.optimizer")
    distrib_mod = types.ModuleType("megatron.core.optimizer.distrib_optimizer")
    distrib_mod.DistributedOptimizer = _FakeDistributedOptimizer
    opt_mod = types.ModuleType("megatron.core.optimizer.optimizer")
    opt_mod.Float16OptimizerWithFloat16Params = _FakeFloat16OptimizerWithFloat16Params

    megatron_mod.core = core_mod
    core_mod.optimizer = opt_pkg
    opt_pkg.distrib_optimizer = distrib_mod
    opt_pkg.optimizer = opt_mod

    modules = {
        "megatron": megatron_mod,
        "megatron.core": core_mod,
        "megatron.core.optimizer": opt_pkg,
        "megatron.core.optimizer.distrib_optimizer": distrib_mod,
        "megatron.core.optimizer.optimizer": opt_mod,
    }
    for mod_name, mod_obj in modules.items():
        if monkeypatch is not None:
            monkeypatch.setitem(sys.modules, mod_name, mod_obj)
        else:
            sys.modules[mod_name] = mod_obj


@pytest.fixture(autouse=True)
def _stub_megatron_modules(monkeypatch):
    _install_fake_megatron_optimizer_modules(monkeypatch)


@dataclass(frozen=True)
class _FakeTask:
    param_name: str
    global_param_name: str
    param_weight: torch.Tensor | None
    weight_dtype: torch.dtype | None = torch.bfloat16
    mapping: object | None = None


class _FakeMapping:
    def __init__(self, pp_size: int = 1, inner: object | None = None):
        self.pp_size = pp_size
        self.cleared = 0
        self._mapping = inner

    def clear_tensor_spec_output_cache(self):
        self.cleared += 1


def _make_sharded_distrib_optimizer(
    params_with_truth: list[tuple[torch.nn.Parameter, torch.Tensor]],
    dp_group,
    *,
    bucket_padding: int = 4,
    offload_to_cpu: bool = False,
) -> _FakeDistributedOptimizer:
    """Build a realistic DistributedOptimizer layout including mixed-dtype param_group reordering."""
    world_size = dist.get_world_size(dp_group) if dist.is_initialized() and dp_group is not None else 1
    rank = dist.get_rank(dp_group) if dist.is_initialized() and dp_group is not None else 0

    raw_total = sum(p.numel() for p, _ in params_with_truth)
    bucket_numel = ((raw_total + world_size - 1) // world_size) * world_size
    bucket_offset = bucket_padding
    bucket = SimpleNamespace(
        offset=bucket_offset,
        param_data=torch.zeros(bucket_numel, dtype=torch.bfloat16),
        grad_data=torch.zeros(bucket_numel, dtype=torch.float32),
    )

    param_index_map = {}
    cursor = bucket_offset
    for param, _ in params_with_truth:
        param_index_map[param] = (cursor, cursor + param.numel(), 0)
        cursor += param.numel()

    shard_width = bucket_numel // world_size
    rank_span_start = bucket_offset + rank * shard_width
    rank_span_end = rank_span_start + shard_width

    model_param_group_index_map = {}
    range_maps = {}
    model_f16_this_group = []
    shard_fp32_from_f16_this_group = []
    model_fp32_this_group = []
    shard_fp32_this_group = []
    buf_order_idx = 0
    for param, fp32_truth in params_with_truth:
        p_start, p_end, _ = param_index_map[param]
        left = max(p_start, rank_span_start)
        right = min(p_end, rank_span_end)
        if right > left:
            local_left = left - p_start
            local_right = right - p_start
            shard = fp32_truth.reshape(-1)[local_left:local_right].clone().to(dtype=torch.float32)
            if offload_to_cpu:
                shard = shard.to("cpu")
            shard_param = torch.nn.Parameter(shard, requires_grad=True)
            # Megatron's _build_optimizer_group_ranges assigns indices in buffer order...
            model_param_group_index_map[param] = (0, buf_order_idx)
            buf_order_idx += 1
            range_maps[param] = {"param": SimpleNamespace(start=local_left, end=local_right)}
            if param.dtype == torch.float32:
                model_fp32_this_group.append(param)
                shard_fp32_this_group.append(shard_param)
            else:
                model_f16_this_group.append(param)
                shard_fp32_from_f16_this_group.append(shard_param)

    # ...while _build_model_and_main_param_groups places fp32 shards BEFORE float16 shards in param_groups!
    reordered_group_params = [*shard_fp32_this_group, *shard_fp32_from_f16_this_group]

    buffer = SimpleNamespace(
        data_parallel_group=dp_group,
        param_index_map=param_index_map,
        buckets=[bucket],
    )
    return _FakeDistributedOptimizer(
        data_parallel_group=dp_group,
        buffers=[buffer],
        model_param_group_index_map=model_param_group_index_map,
        range_maps=range_maps,
        param_groups=[{"params": reordered_group_params}],
        model_float16_groups=[model_f16_this_group],
        shard_fp32_from_float16_groups=[shard_fp32_from_f16_this_group],
        model_fp32_groups=[model_fp32_this_group],
        shard_fp32_groups=[shard_fp32_this_group],
    )


def _chained_distrib_worker(rank: int, world_size: int, store_path: str) -> None:
    _install_fake_megatron_optimizer_modules()
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
    )
    try:
        # Dense DPxCP spans all 4 ranks; expert DP splits into pairs [0, 1] and [2, 3].
        dense_group = dist.new_group([0, 1, 2, 3])
        expt_group_0 = dist.new_group([0, 1])
        expt_group_1 = dist.new_group([2, 3])
        expt_group = expt_group_0 if rank < 2 else expt_group_1
        ep_cohort = 0 if rank < 2 else 1

        gen_dense = torch.Generator().manual_seed(1234)
        dense_a_truth = torch.randn((5, 7), generator=gen_dense, dtype=torch.float32)
        dense_b_truth = torch.randn((11, 3), generator=gen_dense, dtype=torch.float32)
        router_fp32_truth = torch.randn((7, 3), generator=gen_dense, dtype=torch.float32)
        oversized_truth = torch.randn((32, 16), generator=gen_dense, dtype=torch.float32)

        gen_expt = torch.Generator().manual_seed(5000 + ep_cohort)
        expt_truth = torch.randn((9, 5), generator=gen_expt, dtype=torch.float32)
        expt_seq_truth = torch.randn((5, 9), generator=gen_expt, dtype=torch.float32)

        # Populate module params with narrowed BF16 copies (plus one trainable FP32 param AFTER BF16 params
        # in buffer order so param_groups reordering [fp32_shards, bf16_shards] is exercised!).
        dense_a = torch.nn.Parameter(dense_a_truth.to(torch.bfloat16))
        dense_a.tensor_model_parallel = True
        dense_a.partition_dim = 0
        dense_b = torch.nn.Parameter(dense_b_truth.to(torch.bfloat16))
        router_fp32 = torch.nn.Parameter(torch.zeros_like(router_fp32_truth, dtype=torch.float32))
        oversized = torch.nn.Parameter(oversized_truth.to(torch.bfloat16))
        expt_p = torch.nn.Parameter(expt_truth.to(torch.bfloat16))
        expt_p.sequence_parallel = False
        expt_seq_p = torch.nn.Parameter(expt_seq_truth.to(torch.bfloat16))
        frozen_bf16 = torch.nn.Parameter(torch.ones((4,), dtype=torch.bfloat16), requires_grad=False)

        dense_opt = _make_sharded_distrib_optimizer(
            [
                (dense_a, dense_a_truth),
                (dense_b, dense_b_truth),
                (router_fp32, router_fp32_truth),
                (oversized, oversized_truth),
            ],
            dense_group,
            bucket_padding=8,
            offload_to_cpu=True,
        )
        expt_opt = _make_sharded_distrib_optimizer(
            [(expt_p, expt_truth), (expt_seq_p, expt_seq_truth)],
            expt_group,
            bucket_padding=4,
            offload_to_cpu=True,
        )
        stub_opt = SimpleNamespace(is_stub_optimizer=True)
        chained_opt = SimpleNamespace(chained_optimizers=[dense_opt, expt_opt, stub_opt])

        inner_tp_mapping = _FakeMapping(pp_size=2)
        pp_mapping = _FakeMapping(pp_size=2, inner=inner_tp_mapping)
        global_expt_id = 16 * ep_cohort
        tasks = [
            _FakeTask("dense_a", "layers.0.attn.weight", dense_a, mapping=pp_mapping),
            _FakeTask("pp_remote", "layers.1.attn.weight", None, mapping=pp_mapping),
            None,
            _FakeTask("dense_b", "layers.0.mlp.weight", dense_b, mapping=pp_mapping),
            _FakeTask("router", "layers.0.mlp.router.weight", router_fp32, mapping=pp_mapping),
            _FakeTask("oversized", "embed_tokens.weight", oversized, mapping=pp_mapping),
            _FakeTask(
                "mlp.experts.linear_fc1.weight0",
                f"decoder.layers.0.mlp.experts.linear_fc1.weight{global_expt_id}",
                expt_p,
                mapping=pp_mapping,
            ),
            _FakeTask(
                "mlp.experts.local_experts.0.linear_fc2.weight",
                f"decoder.layers.0.mlp.experts.local_experts.{global_expt_id}.linear_fc2.weight",
                expt_seq_p,
                mapping=pp_mapping,
            ),
            _FakeTask("frozen", "layers.0.rope_buf", frozen_bf16, mapping=pp_mapping),
        ]

        # Set staging_limit_bytes=1024 so dense_a (840 B) + dense_b split, single-rank-owned dense blocks and
        # oversized (6300 B > 1024 B) use direct broadcast + chunked CPU copy, while 2-peer expt_p+expt_seq_p (900 B)
        # still exercises coalesced all_gather_into_tensor.
        orig_all_gather = dist.all_gather_into_tensor
        orig_broadcast = dist.broadcast
        all_gather_numel: list[int] = []
        broadcast_numel: list[int] = []

        def _spy_all_gather(output_tensor, input_tensor, group=None, async_op=False):
            if output_tensor.dtype == torch.float32:
                all_gather_numel.append(int(output_tensor.numel()))
            return orig_all_gather(output_tensor, input_tensor, group=group, async_op=async_op)

        def _spy_broadcast(tensor, src=None, group=None, async_op=False, group_src=None):
            if tensor.dtype == torch.float32:
                broadcast_numel.append(int(tensor.numel()))
            return orig_broadcast(tensor, src=src, group=group, async_op=async_op, group_src=group_src)

        dist.all_gather_into_tensor = _spy_all_gather
        dist.broadcast = _spy_broadcast
        try:
            emitted = list(
                iter_fp32_master_conversion_tasks(
                    tasks,
                    chained_opt,
                    torch.device("cpu"),
                    staging_limit_bytes=1024,
                )
            )
        finally:
            dist.all_gather_into_tensor = orig_all_gather
            dist.broadcast = orig_broadcast

        # Oversized (32x16 = 512 fp32 elems; 6300 B > 1024 B) must NEVER allocate a 4 * 512 = 2048-elem padded
        # all_gather buffer; meanwhile 2-peer expt_p+expt_seq_p (90 elems, 900 B <= 1024 B) coalesces via all_gather.
        assert all_gather_numel == [expt_truth.numel() + expt_seq_truth.numel()]
        assert max(all_gather_numel) < oversized_truth.numel()
        assert sum(broadcast_numel) >= oversized_truth.numel()

        # Single-rank-owned parameter inside a multi-rank DP=4 bucket (len(active_peers) == 1 even when within
        # staging_limit_bytes): must also use direct broadcast rather than world_size * stride all_gather!
        solo_truth = torch.randn((4, 3), generator=gen_dense, dtype=torch.float32)
        solo_param = torch.nn.Parameter(solo_truth.to(torch.bfloat16))
        solo_bucket = SimpleNamespace(
            offset=0,
            param_data=torch.zeros(64, dtype=torch.bfloat16),  # shard_width = 16 -> rank 2 owns [32, 48)
            grad_data=torch.zeros(64, dtype=torch.float32),
        )
        solo_buffer = SimpleNamespace(
            data_parallel_group=dense_group,
            param_index_map={solo_param: (32, 32 + solo_param.numel(), 0)},
            buckets=[solo_bucket],
        )
        solo_shard = [torch.nn.Parameter(solo_truth.reshape(-1).clone().cpu(), requires_grad=True)] if rank == 2 else []
        solo_opt = _FakeDistributedOptimizer(
            data_parallel_group=dense_group,
            buffers=[solo_buffer],
            model_param_group_index_map={solo_param: (0, 0)} if rank == 2 else {},
            range_maps={solo_param: {"param": SimpleNamespace(start=0, end=solo_param.numel())}} if rank == 2 else {},
            param_groups=[{"params": solo_shard}],
            model_float16_groups=[[solo_param] if rank == 2 else []],
            shard_fp32_from_float16_groups=[solo_shard],
            model_fp32_groups=[[]],
            shard_fp32_groups=[[]],
        )
        solo_ag_calls = 0
        solo_bcast_calls = 0

        def _forbid_fp32_ag(output_tensor, input_tensor, group=None, async_op=False):
            nonlocal solo_ag_calls
            if output_tensor.dtype == torch.float32:
                solo_ag_calls += 1
            return orig_all_gather(output_tensor, input_tensor, group=group, async_op=async_op)

        def _count_fp32_bcast(tensor, src=None, group=None, async_op=False, group_src=None):
            nonlocal solo_bcast_calls
            if tensor.dtype == torch.float32:
                solo_bcast_calls += 1
            return orig_broadcast(tensor, src=src, group=group, async_op=async_op, group_src=group_src)

        dist.all_gather_into_tensor = _forbid_fp32_ag
        dist.broadcast = _count_fp32_bcast
        try:
            solo_out = list(
                iter_fp32_master_conversion_tasks(
                    [_FakeTask("solo", "layers.0.solo.weight", solo_param)],
                    solo_opt,
                    torch.device("cpu"),
                    staging_limit_bytes=4096,
                )
            )
        finally:
            dist.all_gather_into_tensor = orig_all_gather
            dist.broadcast = orig_broadcast
        assert solo_ag_calls == 0
        assert solo_bcast_calls == 1
        assert torch.equal(solo_out[0].param_weight, solo_truth)
        non_none_tasks = [t for t in tasks if t is not None]
        assert len(emitted) == len(non_none_tasks)
        assert pp_mapping.cleared == 1
        assert inner_tp_mapping.cleared == 1
        # Steady-state repeated FP32 master export preserves PP tensor-spec caches without re-clearing.
        _ = list(
            iter_fp32_master_conversion_tasks(
                tasks,
                chained_opt,
                torch.device("cpu"),
                staging_limit_bytes=1024,
            )
        )
        assert pp_mapping.cleared == 1
        assert inner_tp_mapping.cleared == 1

        assert emitted[0].param_weight.dtype == torch.float32
        assert torch.equal(emitted[0].param_weight, dense_a_truth)
        assert emitted[0].weight_dtype is None
        assert getattr(emitted[0].param_weight, "tensor_model_parallel", False) is True
        assert getattr(emitted[0].param_weight, "partition_dim", None) == 0

        # Non-owning PP stage placeholder keeps param_weight=None and clears weight_dtype.
        assert emitted[1].param_weight is None
        assert emitted[1].weight_dtype is None

        assert torch.equal(emitted[2].param_weight, dense_b_truth)
        assert torch.equal(emitted[3].param_weight, router_fp32_truth)
        assert torch.equal(emitted[4].param_weight, oversized_truth)
        assert torch.equal(emitted[5].param_weight, expt_truth)
        assert getattr(emitted[5].param_weight, "sequence_parallel", None) is False
        assert torch.equal(emitted[6].param_weight, expt_seq_truth)

        # Frozen BF16 parameter outside optimizer passes through with weight_dtype cleared, and module stays BF16.
        assert emitted[7].param_weight is frozen_bf16
        assert emitted[7].weight_dtype is None
        assert dense_a.dtype == torch.bfloat16

        # Synchronized preflight error: rank 2 alone gets an unindexed trainable BF16 parameter,
        # and all 4 ranks raise RuntimeError cleanly without deadlocking in all_gather.
        rogue_param = torch.nn.Parameter(torch.zeros((4,), dtype=torch.bfloat16), requires_grad=True)
        bad_tasks = [_FakeTask("rogue", "rogue.weight", rogue_param if rank == 2 else None)]
        with pytest.raises(RuntimeError, match="preflight failed"):
            list(iter_fp32_master_conversion_tasks(bad_tasks, chained_opt, torch.device("cpu")))

        # Subgroup schedule mismatch in EP cohort 0 ([0, 1]) while EP cohort 1 ([2, 3]) agrees:
        # WORLD synchronized error must raise across all 4 ranks so cohort 1 never hangs in Bridge collectives.
        skew_param = expt_p if rank != 1 else expt_seq_p
        skew_tasks = [
            _FakeTask(
                "mlp.experts.linear_fc1.weight0",
                f"decoder.layers.0.mlp.experts.linear_fc1.weight{global_expt_id}",
                skew_param if rank < 2 else expt_p,
            )
        ]
        with pytest.raises(RuntimeError, match="preflight failed"):
            list(iter_fp32_master_conversion_tasks(skew_tasks, chained_opt, torch.device("cpu")))

        # Mismatched staging_limit_bytes across DP peers choosing broadcast vs all_gather for the same single block:
        # preflight must reject before ranks enter different collectives.
        same_block_tasks = [
            _FakeTask(
                "mlp.experts.linear_fc1.weight0",
                f"decoder.layers.0.mlp.experts.linear_fc1.weight{global_expt_id}",
                expt_p,
            )
        ]
        mismatched_limit = 16 if rank == 0 else 4096
        with pytest.raises(RuntimeError, match="preflight failed"):
            list(
                iter_fp32_master_conversion_tasks(
                    same_block_tasks,
                    chained_opt,
                    torch.device("cpu"),
                    staging_limit_bytes=mismatched_limit,
                )
            )

        # Stub-only pipeline stage (ranks 2, 3 hold only [stub_opt] while ranks 0, 1 hold [expt_opt, stub_opt]):
        # world_can_export_fp32_master_weights returns True in lockstep and iter_fp32_master_conversion_tasks completes.
        stage_opt = SimpleNamespace(
            chained_optimizers=[expt_opt, stub_opt] if rank < 2 else [stub_opt],
        )
        assert world_can_export_fp32_master_weights(stage_opt, torch.device("cpu")) is True
        pp_stage_tasks = [
            _FakeTask(
                "stage0_expt",
                "decoder.layers.0.mlp.weight",
                expt_p if rank < 2 else None,
                mapping=_FakeMapping(pp_size=2),
            ),
            _FakeTask(
                "stage1_frozen",
                "decoder.layers.1.rope_buf",
                None if rank < 2 else frozen_bf16,
                mapping=_FakeMapping(pp_size=2),
            ),
        ]
        pp_emitted = list(iter_fp32_master_conversion_tasks(pp_stage_tasks, stage_opt, torch.device("cpu")))
        if rank < 2:
            assert torch.equal(pp_emitted[0].param_weight, expt_truth)
            assert pp_emitted[1].param_weight is None
        else:
            assert pp_emitted[0].param_weight is None
            assert pp_emitted[1].param_weight is frozen_bf16
        assert pp_emitted[0].weight_dtype is None
        assert pp_emitted[1].weight_dtype is None
    finally:
        dist.destroy_process_group()


def test_can_export_fp32_master_weights_gates_supported_and_exotic_modes(monkeypatch):
    # Default OptimizerConfig in Megatron-Core >=0.13 sets store_param_remainders=True even when
    # use_precision_aware_optimizer=False; verify this is accepted!
    live_dist = _FakeDistributedOptimizer(
        data_parallel_group=None,
        buffers=[],
        model_param_group_index_map={},
        range_maps={},
        param_groups=[],
        config=SimpleNamespace(store_param_remainders=True, use_precision_aware_optimizer=False),
    )
    stub = SimpleNamespace(is_stub_optimizer=True)
    assert can_export_fp32_master_weights(None) is False
    assert can_export_fp32_master_weights(SimpleNamespace(chained_optimizers=[stub])) is False
    assert can_export_fp32_master_weights(SimpleNamespace(chained_optimizers=[stub, live_dist])) is True

    for bad_flag in (
        "use_precision_aware_optimizer",
        "use_precision_aware_optimizer_no_fp8_or_ds_fp8",
        "optimizer_cpu_offload",
        "use_layer_wise_distributed_optimizer",
    ):
        cfg = SimpleNamespace(store_param_remainders=True, **{bad_flag: True})
        bad_opt = _FakeDistributedOptimizer(
            data_parallel_group=None,
            buffers=[],
            model_param_group_index_map={},
            range_maps={},
            param_groups=[],
            config=cfg,
        )
        assert can_export_fp32_master_weights(bad_opt) is False

    fsdp_opt = _FakeDistributedOptimizer(
        data_parallel_group=None,
        buffers=[],
        model_param_group_index_map={},
        range_maps={},
        param_groups=[],
        ddp_config=SimpleNamespace(use_megatron_fsdp=True),
    )
    assert can_export_fp32_master_weights(fsdp_opt) is False

    layer_wise_layout_opt = _FakeDistributedOptimizer(
        data_parallel_group=None,
        buffers=[],
        model_param_group_index_map={},
        range_maps={},
        param_groups=[],
        ddp_config=SimpleNamespace(use_layer_wise_param_layout=True),
    )
    assert can_export_fp32_master_weights(layer_wise_layout_opt) is False

    # LayerWiseDistributedOptimizer (Muon + use_layer_wise_distributed_optimizer=True) wraps inner optimizers
    # via .chained_optimizers; verify it is rejected BEFORE unwrapping .chained_optimizers (both with ImportError
    # fallback and with megatron.core.optimizer.layer_wise_optimizer installed).
    LayerWiseFallback = type("LayerWiseDistributedOptimizer", (), {})
    wrapped_fallback = LayerWiseFallback()
    wrapped_fallback.chained_optimizers = [live_dist]
    assert can_export_fp32_master_weights(wrapped_fallback) is False

    lw_mod = types.ModuleType("megatron.core.optimizer.layer_wise_optimizer")

    class _FakeLayerWiseDistributedOptimizer:
        def __init__(self, chained):
            self.chained_optimizers = chained

    lw_mod.LayerWiseDistributedOptimizer = _FakeLayerWiseDistributedOptimizer
    monkeypatch.setitem(sys.modules, "megatron.core.optimizer.layer_wise_optimizer", lw_mod)
    assert can_export_fp32_master_weights(_FakeLayerWiseDistributedOptimizer([live_dist])) is False
    assert (
        can_export_fp32_master_weights(
            SimpleNamespace(chained_optimizers=[_FakeLayerWiseDistributedOptimizer([live_dist])])
        )
        is False
    )


def test_iter_fp32_master_conversion_tasks_chained_distrib_gloo(tmp_path: Path):
    mp.spawn(_chained_distrib_worker, args=(4, str(tmp_path / "gloo_store")), nprocs=4, join=True)


def test_iter_fp32_master_conversion_tasks_float16_optimizer():
    fp32_truth = torch.tensor([[0.046870, 0.046880], [-0.109370, -0.109380]], dtype=torch.float32)
    bf16_param = torch.nn.Parameter(fp32_truth.to(torch.bfloat16))
    bf16_param.tensor_model_parallel = True
    fp32_native = torch.nn.Parameter(torch.tensor([1.25, -2.5], dtype=torch.float32))

    opt = _FakeFloat16OptimizerWithFloat16Params(
        float16_groups=[[bf16_param]],
        fp32_from_float16_groups=[[torch.nn.Parameter(fp32_truth.clone())]],
        fp32_from_fp32_groups=[[fp32_native]],
    )
    assert can_export_fp32_master_weights(opt) is True

    tasks = [
        _FakeTask("w", "model.layers.0.mlp.weight", bf16_param),
        _FakeTask("norm", "model.layers.0.norm.weight", fp32_native),
    ]
    out = list(iter_fp32_master_conversion_tasks(tasks, opt, torch.device("cpu")))
    assert torch.equal(out[0].param_weight, fp32_truth)
    assert out[0].weight_dtype is None
    assert getattr(out[0].param_weight, "tensor_model_parallel", False) is True
    assert torch.equal(out[1].param_weight, fp32_native)
    assert out[1].weight_dtype is None


def test_iter_fp32_master_conversion_tasks_legacy_bridge_without_weight_dtype():
    """Verify compatibility with megatron-bridge <=0.5.x WeightConversionTask lacking weight_dtype (ROCm CI)."""

    @dataclass(frozen=True)
    class _LegacyWeightConversionTask:
        param_name: str
        global_param_name: str
        mapping: object
        pp_rank: int | None = None
        vp_stage: int | None = None
        megatron_module: object | None = None
        param_weight: torch.Tensor | None = None

    class _SuffixMappingWrapper:
        def __init__(self, base_mapping):
            self._base_mapping = base_mapping
            self.pp_size = base_mapping.pp_size

    fp32_truth = torch.tensor([[0.046870, 0.046880], [0.125001, -0.250003]], dtype=torch.float32)
    bf16_param = torch.nn.Parameter(fp32_truth.to(torch.bfloat16))
    frozen_bf16 = torch.nn.Parameter(torch.ones((2,), dtype=torch.bfloat16), requires_grad=False)

    opt = _FakeFloat16OptimizerWithFloat16Params(
        float16_groups=[[bf16_param]],
        fp32_from_float16_groups=[[torch.nn.Parameter(fp32_truth.clone())]],
    )
    base_mapping = _FakeMapping(pp_size=2)
    suffix_mapping = _SuffixMappingWrapper(base_mapping)
    remote_task = _LegacyWeightConversionTask("pp_remote", "layers.1.mlp.weight", suffix_mapping, param_weight=None)
    frozen_task = _LegacyWeightConversionTask("frozen", "layers.0.rope_buf", suffix_mapping, param_weight=frozen_bf16)
    tasks = [
        _LegacyWeightConversionTask("w", "layers.0.mlp.weight", suffix_mapping, param_weight=bf16_param),
        remote_task,
        frozen_task,
    ]

    out = list(iter_fp32_master_conversion_tasks(tasks, opt, torch.device("cpu")))
    assert len(out) == 3
    assert not hasattr(out[0], "weight_dtype")
    assert out[0].param_weight.dtype == torch.float32
    assert torch.equal(out[0].param_weight, fp32_truth)
    assert out[1] is remote_task
    assert out[2] is frozen_task
    assert base_mapping.cleared == 1
    _ = list(iter_fp32_master_conversion_tasks(tasks, opt, torch.device("cpu")))
    assert base_mapping.cleared == 1


def test_fp32_master_export_preserves_sub_bf16_ulp_mxfp4_midpoint_crossing():
    """Verify single-step FP32->MXFP4 resolves sub-BF16-ULP updates across E2M1 midpoints."""
    # Under unit E8M0 scale (block amax = 4.0 -> scale = 1.0), 3/64 = 0.046875 is the exact
    # midpoint between E2M1 codes 0.03125 (code 1, subnormal) and 0.0625 (code 1? Wait: E2M1 values
    # are {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}; with scale = 1/16 = 0.0625 (amax = 0.25 -> scale = 2^-4),
    # codes 0.5*2^-4 = 0.03125 and 1.0*2^-4 = 0.0625 have exact midpoint 0.046875!).
    e2m1_levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)

    def quantize_dequantize_mxfp4_group32(x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.to(torch.float32).reshape(-1, 32)
        amax = x_f32.abs().amax(dim=-1, keepdim=True)
        # Standard MX E8M0 power-of-two scale: 2^(floor(log2(amax)) - 2)
        exp = torch.floor(torch.log2(torch.clamp(amax, min=2.0**-126))) - 2.0
        scale = torch.pow(2.0, exp)
        scaled = x_f32.abs() / scale
        idx = torch.argmin((scaled.unsqueeze(-1) - e2m1_levels).abs(), dim=-1)
        # Round-to-nearest-even at exact ties (index 0 vs 1 tie at 0.25 -> even 0; index 1 vs 2 tie at 0.75 -> even 2)
        ties_1_2 = (scaled - 0.75).abs() == 0
        idx = torch.where(ties_1_2, torch.full_like(idx, 2), idx)
        deq = e2m1_levels[idx] * scale * torch.sign(x_f32)
        return deq.reshape(x.shape)

    before = torch.zeros(32, dtype=torch.float32)
    before[0] = 0.25  # fixes E8M0 scale = 2^-4 = 0.0625
    before[1] = 0.046870  # strictly below midpoint 0.046875 -> 0.03125

    after = before.clone()
    after[1] = 0.046880  # strictly above midpoint 0.046875 -> 0.0625 (a 1e-5 RL step!)

    # BF16 rounds BOTH 0.046870 and 0.046880 to exact 0.046875, suppressing the transition!
    assert before.to(torch.bfloat16)[1].item() == after.to(torch.bfloat16)[1].item() == 0.046875
    bf16_q_before = quantize_dequantize_mxfp4_group32(before.to(torch.bfloat16))
    bf16_q_after = quantize_dequantize_mxfp4_group32(after.to(torch.bfloat16))
    assert torch.equal(bf16_q_before, bf16_q_after)

    # Single-step FP32 master export cleanly crosses the midpoint from 0.03125 to 0.0625!
    fp32_q_before = quantize_dequantize_mxfp4_group32(before)
    fp32_q_after = quantize_dequantize_mxfp4_group32(after)
    assert fp32_q_before[1].item() == pytest.approx(0.03125)
    assert fp32_q_after[1].item() == pytest.approx(0.0625)


def test_overlay_fp32_checkpoint_weights_indexed_and_single_file(tmp_path: Path):
    sharded_dir = tmp_path / "sharded"
    sharded_dir.mkdir()
    t0 = torch.tensor([0.046870, 0.046880], dtype=torch.float32)
    t1 = torch.tensor([1.000001, -2.000003], dtype=torch.float32)
    t2 = torch.tensor([3.5, -4.5], dtype=torch.bfloat16)
    save_file({"w0": t0}, str(sharded_dir / "model-00001-of-00003.safetensors"))
    save_file({"w1": t1}, str(sharded_dir / "model-00002-of-00003.safetensors"))
    save_file({"w2_bf16": t2}, str(sharded_dir / "model-00003-of-00003.safetensors"))
    (sharded_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "w0": "model-00001-of-00003.safetensors",
                    "w1": "model-00002-of-00003.safetensors",
                    "w2_bf16": "model-00003-of-00003.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    stream = [
        ("w0", t0.to(torch.bfloat16)),
        ("w1", t1.to(torch.bfloat16)),
        ("w2_bf16", t2.clone()),
        ("w0", t0.to(torch.bfloat16)),  # re-opens shard 1 after 2-handle LRU eviction
    ]
    overlaid = list(overlay_fp32_checkpoint_weights(stream, sharded_dir))
    assert overlaid[0][1].dtype == torch.float32 and torch.equal(overlaid[0][1], t0)
    assert overlaid[1][1].dtype == torch.float32 and torch.equal(overlaid[1][1], t1)
    assert overlaid[2][1].dtype == torch.bfloat16 and torch.equal(overlaid[2][1], t2)
    assert overlaid[3][1].dtype == torch.float32 and torch.equal(overlaid[3][1], t0)

    single_dir = tmp_path / "single"
    single_dir.mkdir()
    save_file({"solo": t0}, str(single_dir / "model.safetensors"))
    solo_out = dict(overlay_fp32_checkpoint_weights([("solo", t0.to(torch.bfloat16))], single_dir))
    assert solo_out["solo"].dtype == torch.float32 and torch.equal(solo_out["solo"], t0)

    # Pre-widened FP32 tensor (from pre-step widening) still recovers exact sub-BF16-ULP F32 checkpoint weights.
    widened_bf16 = t0.to(torch.bfloat16).to(torch.float32)
    assert not torch.equal(widened_bf16, t0)
    widened_out = dict(overlay_fp32_checkpoint_weights([("solo", widened_bf16)], single_dir))
    assert widened_out["solo"].dtype == torch.float32 and torch.equal(widened_out["solo"], t0)

    # allow_dtype_promotion=False keeps non-optimizer BF16 frozen tensors in BF16 while overlaying FP32 tensors.
    no_promote = dict(
        overlay_fp32_checkpoint_weights(
            [("solo", t0.to(torch.bfloat16))],
            single_dir,
            allow_dtype_promotion=False,
        )
    )
    assert no_promote["solo"].dtype == torch.bfloat16

    # Single shard with non-standard filename (e.g. model-00001-of-00001.safetensors without index.json).
    single_shard_dir = tmp_path / "single_nonstandard"
    single_shard_dir.mkdir()
    save_file({"solo": t0}, str(single_shard_dir / "model-00001-of-00001.safetensors"))
    nonstd_out = dict(overlay_fp32_checkpoint_weights([("solo", widened_bf16)], single_shard_dir))
    assert nonstd_out["solo"].dtype == torch.float32 and torch.equal(nonstd_out["solo"], t0)

    # Multiple .safetensors files without model.safetensors.index.json pass through safely without guessing.
    unindexed_multi_dir = tmp_path / "unindexed_multi"
    unindexed_multi_dir.mkdir()
    save_file({"w0": t0}, str(unindexed_multi_dir / "part0.safetensors"))
    save_file({"w1": t1}, str(unindexed_multi_dir / "part1.safetensors"))
    multi_passthrough = dict(overlay_fp32_checkpoint_weights([("w0", t0.to(torch.bfloat16))], unindexed_multi_dir))
    assert multi_passthrough["w0"].dtype == torch.bfloat16


def _load_megatron_engine_export_harness(manager_cls=None):
    engine_src = REPO_ROOT / "verl" / "workers" / "engine" / "megatron" / "transformer_impl.py"
    tree = ast.parse(engine_src.read_text(encoding="utf-8"), filename=str(engine_src))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MegatronEngine")
    target_names = (
        "initialize",
        "optimizer_step",
        "save_checkpoint",
        "load_checkpoint",
        "_mbridge_export_tasks",
        "_is_deepseek_v4_passthrough",
        "_rollout_quantizer_supports_fp32",
        "_can_export_fp32_master_weights",
        "_should_export_fp32_master_weights",
        "get_per_tensor_param",
    )
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in target_names]
    harness_cls = ast.ClassDef(name="_EngineExportHarness", bases=[], keywords=[], body=methods, decorator_list=[])
    mod = ast.Module(body=[harness_cls], type_ignores=[])
    ast.fix_missing_locations(mod)

    class _DefaultCheckpointManager:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    ns: dict[str, object] = {
        "inspect": __import__("inspect"),
        "os": __import__("os"),
        "torch": torch,
        "OmegaConf": OmegaConf,
        "MegatronCheckpointManager": manager_cls or _DefaultCheckpointManager,
        "_check_dcp_unsupported_features": lambda *a, **k: None,
        "log_gpu_memory_usage": lambda *a, **k: None,
        "logger": SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None),
        "load_megatron_model_to_gpu": lambda *a, **k: None,
        "load_megatron_optimizer": lambda *a, **k: None,
        "offload_megatron_model_to_cpu": lambda *a, **k: None,
        "offload_megatron_optimizer": lambda *a, **k: None,
        "get_megatron_module_device": lambda *a, **k: "cpu",
        "get_torch_device": lambda: SimpleNamespace(empty_cache=lambda: None),
        "get_device_name": lambda: "cpu",
        "get_device_id": lambda: 0,
        "build_peft_config_for_vllm": lambda cfg: cfg,
    }
    exec(compile(mod, str(engine_src), "exec"), ns)
    return ns["_EngineExportHarness"]


def test_megatron_engine_export_fp32_master_weights_toggle():
    """Verify FP32 master-weight export is ON by default even when _rollout_weight_quantizer is None."""
    Harness = _load_megatron_engine_export_harness()
    live_dist = _FakeDistributedOptimizer(
        data_parallel_group=None,
        buffers=[],
        model_param_group_index_map={},
        range_maps={},
        param_groups=[],
    )

    def make_engine(export_fp32: bool, quantizer=None):
        eng = Harness()
        eng.engine_config = SimpleNamespace(
            export_fp32_master_weights=export_fp32,
            override_transformer_config={},
            use_megatron_fsdp=False,
        )
        eng.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_moe"))
        eng._rollout_weight_quantizer = quantizer
        eng.is_value_model = False
        eng.peft_cls = None
        eng._qat_enabled = False
        eng._real_nvfp4_enabled = False
        eng.bridge = SimpleNamespace(export_weight_dtype="bf16")
        eng.optimizer = live_dist
        return eng

    # Default behavior: read McoreEngineConfig().export_fp32_master_weights directly and verify it is True.
    from verl.workers.config.engine import McoreEngineConfig

    default_export_fp32 = McoreEngineConfig().export_fp32_master_weights
    assert default_export_fp32 is True
    eng_default = make_engine(default_export_fp32, quantizer=None)
    assert eng_default._can_export_fp32_master_weights() is True
    assert eng_default._should_export_fp32_master_weights() is True

    eng_quant = make_engine(True, quantizer=lambda x: x)
    assert eng_quant._should_export_fp32_master_weights() is True

    eng_bf16 = make_engine(False, quantizer=None)
    assert eng_bf16._can_export_fp32_master_weights() is False
    assert eng_bf16._should_export_fp32_master_weights() is False


def test_megatron_engine_gates_nvfp4_per_token_and_passthrough_quantizers(monkeypatch):
    """Gate NVFP4PerTokenWeightQuantizer rollout refit until quantize_nvfp4 supports allow_fp32 (#8935),
    and skip DeepSeek-V4 passthrough.
    """
    from verl.workers.qat.compressed_tensors import NVFP4PerTokenWeightQuantizer

    Harness = _load_megatron_engine_export_harness()
    live_dist = _FakeDistributedOptimizer(
        data_parallel_group=None,
        buffers=[],
        model_param_group_index_map={},
        range_maps={},
        param_groups=[],
    )

    def make_engine(quantizer, *, model_type: str = "qwen3_moe"):
        eng = Harness()
        eng.engine_config = SimpleNamespace(
            export_fp32_master_weights=True,
            override_transformer_config={},
            use_megatron_fsdp=False,
        )
        eng.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))
        eng._rollout_weight_quantizer = quantizer
        eng.is_value_model = False
        eng.peft_cls = None
        eng._qat_enabled = False
        eng._real_nvfp4_enabled = False
        eng.bridge = SimpleNamespace(export_weight_dtype="bf16")
        eng.optimizer = live_dist
        return eng

    # DeepSeek-V4 skips FP32 master override on rollout export (even before quantizer is attached).
    assert make_engine(None, model_type="deepseek_v4")._should_export_fp32_master_weights() is False
    passthrough_q = SimpleNamespace(passthrough=True)
    assert make_engine(passthrough_q)._should_export_fp32_master_weights() is False

    nvfp4_q = object.__new__(NVFP4PerTokenWeightQuantizer)

    # Current main (before #8935): quantize_nvfp4(x, global_scale) has no allow_fp32 -> gates off rollout FP32.
    fake_nvfp4_legacy = types.ModuleType("verl.workers.qat.kernel.nvfp4")
    fake_nvfp4_legacy.quantize_nvfp4 = lambda x, global_scale: (x, global_scale)
    monkeypatch.setitem(sys.modules, "verl.workers.qat.kernel.nvfp4", fake_nvfp4_legacy)
    eng_nvfp4_legacy = make_engine(nvfp4_q)
    assert eng_nvfp4_legacy._should_export_fp32_master_weights() is False

    # Once #8935 lands: quantize_nvfp4(x, global_scale, *, allow_fp32=False) -> automatically enables FP32 export.
    fake_nvfp4_fp32 = types.ModuleType("verl.workers.qat.kernel.nvfp4")
    fake_nvfp4_fp32.quantize_nvfp4 = lambda x, global_scale, *, allow_fp32=False: (x, global_scale)
    monkeypatch.setitem(sys.modules, "verl.workers.qat.kernel.nvfp4", fake_nvfp4_fp32)
    assert make_engine(nvfp4_q)._should_export_fp32_master_weights() is True


@pytest.mark.parametrize("bridge_abi", ["0.5.1", "0.6.2"])
def test_bridge_051_and_062_abis_across_rollout_quantizer(tmp_path: Path, bridge_abi: str):
    """Test both modeled Megatron-Bridge task ABIs (7-field 0.5.1 and 9-field 0.6.2) across grouped & ungrouped
    exports on step-0 overlay + post-step FP32 master streaming for default unquantized and quantized rollout paths.
    """
    Harness = _load_megatron_engine_export_harness()

    if bridge_abi == "0.5.1":

        @dataclass(frozen=True)
        class TaskABI:
            param_name: str
            global_param_name: str
            mapping: object
            pp_rank: int | None = None
            vp_stage: int | None = None
            megatron_module: object | None = None
            param_weight: torch.Tensor | None = None

        def make_task(pname: str, gname: str, mapping: object, weight: torch.Tensor | None):
            return TaskABI(pname, gname, mapping, pp_rank=0, vp_stage=None, param_weight=weight)
    else:

        @dataclass(frozen=True)
        class TaskABI:
            param_name: str
            global_param_name: str
            mapping: object
            pp_rank: int | None = None
            vp_stage: int | None = None
            megatron_module: object | None = None
            param_weight: torch.Tensor | None = None
            weight_dtype: torch.dtype | None = torch.bfloat16
            export_hook: Any = field(default=None, compare=False, repr=False)

        def make_task(pname: str, gname: str, mapping: object, weight: torch.Tensor | None):
            return TaskABI(
                pname,
                gname,
                mapping,
                pp_rank=0,
                vp_stage=None,
                param_weight=weight,
                weight_dtype=torch.bfloat16,
            )

    dense_truth = torch.tensor([[0.046870, 0.046880], [-0.109370, -0.109380]], dtype=torch.float32)
    bf16_ckpt_init = torch.tensor([[0.25, -0.5], [0.75, -1.25]], dtype=torch.bfloat16)
    router_init = torch.tensor([[0.046870, -0.109380]], dtype=torch.float32)
    expt0_truth = torch.tensor([[0.093740, 0.093760], [0.187490, 0.187510]], dtype=torch.float32)
    expt1_truth = torch.tensor([[-0.046870, -0.046880], [0.374990, 0.375010]], dtype=torch.float32)
    grouped_truth = torch.stack([expt0_truth, expt1_truth], dim=0)
    dense_step1 = dense_truth + 1.0e-5
    bf16_ckpt_step1 = bf16_ckpt_init.to(torch.float32) + 1.0e-5
    router_step1 = router_init - 2.0e-5
    expt0_step1 = expt0_truth - 1.0e-5
    expt1_step1 = expt1_truth + 2.0e-5
    grouped_step1 = torch.stack([expt0_step1, expt1_step1], dim=0)

    dense_param = torch.nn.Parameter(dense_truth.to(torch.bfloat16))
    bf16_ckpt_param = torch.nn.Parameter(bf16_ckpt_init.clone())
    router_fp32_param = torch.nn.Parameter(router_init.clone())  # e.g. moe_router_dtype="fp32"
    expt0_param = torch.nn.Parameter(expt0_truth.to(torch.bfloat16))
    expt1_param = torch.nn.Parameter(expt1_truth.to(torch.bfloat16))
    frozen_buf = torch.nn.Parameter(torch.tensor([1.5, -2.5], dtype=torch.bfloat16), requires_grad=False)

    init_ckpt_dir = tmp_path / f"init_hf_{bridge_abi}"
    init_ckpt_dir.mkdir()
    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": dense_truth,
            "model.layers.0.self_attn.o_proj.weight": bf16_ckpt_init,  # stored as BF16 on disk!
            "model.layers.0.mlp.gate.weight": router_init.to(torch.bfloat16),  # BF16 on disk, FP32 in module!
            "model.layers.0.mlp.experts.up_proj": grouped_truth,
        },
        str(init_ckpt_dir / "model.safetensors"),
    )

    dense_master = torch.nn.Parameter(dense_param.detach().to(torch.float32).clone())
    bf16_ckpt_master = torch.nn.Parameter(bf16_ckpt_param.detach().to(torch.float32).clone())
    expt0_master = torch.nn.Parameter(expt0_param.detach().to(torch.float32).clone())
    expt1_master = torch.nn.Parameter(expt1_param.detach().to(torch.float32).clone())
    opt = _FakeFloat16OptimizerWithFloat16Params(
        float16_groups=[[dense_param, bf16_ckpt_param, expt0_param, expt1_param]],
        fp32_from_float16_groups=[[dense_master, bf16_ckpt_master, expt0_master, expt1_master]],
        fp32_from_fp32_groups=[[router_fp32_param]],
    )
    opt.step = lambda: (True, 0.0, 0)
    mapping = _FakeMapping(pp_size=2)
    hf_name_map = {
        "layers.0.attn.weight": "model.layers.0.self_attn.q_proj.weight",
        "layers.0.o_proj.weight": "model.layers.0.self_attn.o_proj.weight",
        "layers.0.router.weight": "model.layers.0.mlp.gate.weight",
        "layers.0.rope_buf": "model.layers.0.rotary_emb.inv_freq",
    }

    def _get_tasks(_module):
        return [
            make_task("attn.weight", "layers.0.attn.weight", mapping, dense_param),
            make_task("o_proj.weight", "layers.0.o_proj.weight", mapping, bf16_ckpt_param),
            make_task("router.weight", "layers.0.router.weight", mapping, router_fp32_param),
            make_task("remote.weight", "layers.1.attn.weight", mapping, None),
            make_task(
                "mlp.experts.linear_fc1.weight0",
                "decoder.layers.0.mlp.experts.linear_fc1.weight0",
                mapping,
                expt0_param,
            ),
            make_task(
                "mlp.experts.linear_fc1.weight1",
                "decoder.layers.0.mlp.experts.linear_fc1.weight1",
                mapping,
                expt1_param,
            ),
            make_task("rope_buf", "layers.0.rope_buf", mapping, frozen_buf),
        ]

    def _export_hf_weights(_module, conversion_tasks=None, cpu=False, **_kwargs):
        grouped_buf: dict[int, torch.Tensor] = {}
        for task in conversion_tasks:
            if task.param_weight is None:
                continue
            tensor = task.param_weight
            # Mirror Megatron-Bridge 0.6.2 _cast_export_weight_dtype: non-None weight_dtype casts back to BF16!
            if getattr(task, "weight_dtype", None) is not None and tensor.is_floating_point():
                tensor = tensor.to(dtype=task.weight_dtype)
            if task.param_name.startswith("mlp.experts.linear_fc1.weight"):
                expt_idx = int(task.param_name.rsplit("weight", 1)[1])
                grouped_buf[expt_idx] = tensor
                if len(grouped_buf) == 2:
                    merged = torch.stack([grouped_buf[0], grouped_buf[1]], dim=0)
                    yield ("model.layers.0.mlp.experts.up_proj", merged.cpu() if cpu else merged)
                continue
            if cpu:
                tensor = tensor.cpu()
            yield (hf_name_map[task.global_param_name], tensor)

    quantizer_seen: list[dict[str, torch.Tensor]] = []

    def _quantizer(stream):
        captured = {k: v.clone() for k, v in stream}
        quantizer_seen.append(captured)
        return list(captured.items())

    bridge = SimpleNamespace(
        export_weight_dtype="bf16",
        get_conversion_tasks=_get_tasks,
        export_hf_weights=_export_hf_weights,
    )

    eng = Harness()
    eng.engine_config = SimpleNamespace(
        forward_only=False,
        export_fp32_master_weights=True,
        override_transformer_config={},
        use_megatron_fsdp=False,
        use_distributed_optimizer=True,
        use_dist_checkpointing=False,
        dist_ckpt_optim_fully_reshardable=True,
        distrib_optim_fully_reshardable_mem_efficient=False,
    )
    eng.optimizer_config = SimpleNamespace(use_checkpoint_opt_param_scheduler=True)
    eng.checkpoint_config = SimpleNamespace(strict=True)
    eng.model_config = SimpleNamespace(
        local_path=str(init_ckpt_dir),
        hf_config=SimpleNamespace(),
        architectures=["Qwen3MoeForCausalLM"],
        get_processor=lambda: None,
        mtp=SimpleNamespace(enable=False),
        lora={},
    )
    eng.tf_config = SimpleNamespace()
    eng.param_dtype = torch.bfloat16
    eng.share_embeddings_and_output_weights = False
    eng.provider = SimpleNamespace()
    eng.peft_cls = None
    eng.bridge = bridge
    eng.is_value_model = False
    eng._qat_enabled = False
    eng._real_nvfp4_enabled = False
    eng._is_offload_param = False
    eng._is_offload_optimizer = False
    eng._rollout_weight_quantizer = _quantizer
    # Simulate stale post-step state before re-initializing to verify initialize() resets it cleanly.
    eng._optimizer_has_fp32_state = True
    eng._fp32_overlay_hf_path = None
    eng._build_tf_config = lambda: None
    eng._build_megatron_module = lambda: [SimpleNamespace(config=SimpleNamespace(mtp_disabled=False))]
    eng._maybe_enable_fused_kernels = lambda: None
    eng._build_optimizer = lambda: opt
    eng._build_lr_scheduler = lambda: SimpleNamespace()
    eng.to = lambda **_kw: None
    eng.initialize()
    assert eng._optimizer_has_fp32_state is False
    assert eng._fp32_overlay_hf_path == str(init_ckpt_dir)

    # 1a. Training actor (optimizer != None) at step 0: widens BF16 working params to FP32 (matching Megatron's
    # step-0 forward pass and BF16-initialized optimizer master) and keeps already-FP32 routers in exact FP32.
    expected_step0_dense = dense_param.to(torch.float32)
    expected_step0_grouped = torch.stack([expt0_param.to(torch.float32), expt1_param.to(torch.float32)], dim=0)
    eng._rollout_weight_quantizer = None
    unquant_step0_stream, peft_cfg = eng.get_per_tensor_param()
    unquant_step0 = dict(unquant_step0_stream)
    assert peft_cfg is None and len(unquant_step0) == 5
    assert unquant_step0["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float32
    assert torch.equal(unquant_step0["model.layers.0.self_attn.q_proj.weight"], expected_step0_dense)
    assert unquant_step0["model.layers.0.self_attn.o_proj.weight"].dtype == torch.float32
    assert torch.equal(unquant_step0["model.layers.0.self_attn.o_proj.weight"], bf16_ckpt_init.to(torch.float32))
    assert unquant_step0["model.layers.0.mlp.gate.weight"].dtype == torch.float32
    assert torch.equal(unquant_step0["model.layers.0.mlp.gate.weight"], router_init)
    assert unquant_step0["model.layers.0.mlp.experts.up_proj"].dtype == torch.float32
    assert torch.equal(unquant_step0["model.layers.0.mlp.experts.up_proj"], expected_step0_grouped)
    assert unquant_step0["model.layers.0.rotary_emb.inv_freq"].dtype == torch.bfloat16

    # Also verify step 0 without HF safetensors overlay (_fp32_overlay_hf_path=None) emits identical dtypes & values.
    eng._fp32_overlay_hf_path = None
    no_overlay_step0 = dict(eng.get_per_tensor_param()[0])
    assert {k: v.dtype for k, v in no_overlay_step0.items()} == {k: v.dtype for k, v in unquant_step0.items()}
    assert all(torch.equal(no_overlay_step0[k], unquant_step0[k]) for k in unquant_step0)
    eng._fp32_overlay_hf_path = str(init_ckpt_dir)

    # 1b. Quantized rollout at step 0 before optimizer.step(), followed by a zero-LR optimizer_step():
    # exported weights remain bit-identical across step 0 and zero-LR step 1!
    eng._rollout_weight_quantizer = _quantizer
    rollout_step0, peft_cfg = eng.get_per_tensor_param()
    assert peft_cfg is None and len(rollout_step0) == 5
    assert torch.equal(quantizer_seen[-1]["model.layers.0.self_attn.q_proj.weight"], expected_step0_dense)
    assert torch.equal(quantizer_seen[-1]["model.layers.0.mlp.experts.up_proj"], expected_step0_grouped)

    eng.optimizer_step()
    assert eng._optimizer_has_fp32_state is True
    assert eng._fp32_overlay_hf_path is None
    eng._rollout_weight_quantizer = None
    zero_lr_step1 = dict(eng.get_per_tensor_param()[0])
    assert {k: v.dtype for k, v in zero_lr_step1.items()} == {k: v.dtype for k, v in unquant_step0.items()}
    assert all(torch.equal(zero_lr_step1[k], unquant_step0[k]) for k in unquant_step0)
    eng._rollout_weight_quantizer = _quantizer
    eng.get_per_tensor_param()
    assert all(torch.equal(quantizer_seen[-1][k], quantizer_seen[0][k]) for k in quantizer_seen[0])

    # 1c. forward_only=True (optimizer is None) still overlays exact F32 safetensors slices!
    saved_opt = eng.optimizer
    eng.optimizer = None
    eng._optimizer_has_fp32_state = False
    eng._fp32_overlay_hf_path = str(init_ckpt_dir)
    eng._rollout_weight_quantizer = None
    fwd_only_out = dict(eng.get_per_tensor_param()[0])
    assert torch.equal(fwd_only_out["model.layers.0.self_attn.q_proj.weight"], dense_truth)
    assert torch.equal(fwd_only_out["model.layers.0.mlp.experts.up_proj"], grouped_truth)
    assert torch.equal(fwd_only_out["model.layers.0.mlp.gate.weight"], router_init)
    eng.optimizer = saved_opt

    # 2. Non-zero post-step sync: streams updated sub-BF16-ULP FP32 master weights with IDENTICAL dtypes as step 0!
    dense_master.data.copy_(dense_step1)
    bf16_ckpt_master.data.copy_(bf16_ckpt_step1)
    expt0_master.data.copy_(expt0_step1)
    expt1_master.data.copy_(expt1_step1)
    router_fp32_param.data.copy_(router_step1)
    eng._optimizer_has_fp32_state = True
    eng._fp32_overlay_hf_path = None

    eng._rollout_weight_quantizer = None
    unquant_step1_stream, _ = eng.get_per_tensor_param()
    unquant_step1 = dict(unquant_step1_stream)
    assert {k: v.dtype for k, v in unquant_step0.items()} == {k: v.dtype for k, v in unquant_step1.items()}
    assert unquant_step1["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float32
    assert torch.equal(unquant_step1["model.layers.0.self_attn.q_proj.weight"], dense_step1)
    assert torch.equal(unquant_step1["model.layers.0.self_attn.o_proj.weight"], bf16_ckpt_step1)
    assert torch.equal(unquant_step1["model.layers.0.mlp.gate.weight"], router_step1)
    assert unquant_step1["model.layers.0.mlp.experts.up_proj"].dtype == torch.float32
    assert torch.equal(unquant_step1["model.layers.0.mlp.experts.up_proj"], grouped_step1)
    assert unquant_step1["model.layers.0.rotary_emb.inv_freq"].dtype == torch.bfloat16

    eng._rollout_weight_quantizer = _quantizer
    eng.get_per_tensor_param()
    assert {k: v.dtype for k, v in quantizer_seen[0].items()} == {k: v.dtype for k, v in quantizer_seen[-1].items()}
    assert quantizer_seen[-1]["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float32
    assert torch.equal(quantizer_seen[-1]["model.layers.0.self_attn.q_proj.weight"], dense_step1)
    assert torch.equal(quantizer_seen[-1]["model.layers.0.self_attn.o_proj.weight"], bf16_ckpt_step1)
    assert torch.equal(quantizer_seen[-1]["model.layers.0.mlp.gate.weight"], router_step1)
    assert quantizer_seen[-1]["model.layers.0.mlp.experts.up_proj"].dtype == torch.float32
    assert torch.equal(quantizer_seen[-1]["model.layers.0.mlp.experts.up_proj"], grouped_step1)
    assert quantizer_seen[-1]["model.layers.0.rotary_emb.inv_freq"].dtype == torch.bfloat16


def test_megatron_engine_init_disables_base_hf_overlay_when_use_dist_checkpointing():
    """Verify MegatronEngine.__init__ sets _fp32_overlay_hf_path=None when use_dist_checkpointing=True."""
    engine_src = REPO_ROOT / "verl" / "workers" / "engine" / "megatron" / "transformer_impl.py"
    tree = ast.parse(engine_src.read_text(encoding="utf-8"), filename=str(engine_src))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MegatronEngine")
    init_fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    # Truncate right after _fp32_overlay_hf_path assignment so we test exact __init__ logic without GPU setup.
    cutoff = next(
        idx
        for idx, stmt in enumerate(init_fn.body)
        if isinstance(stmt, ast.Assign)
        and any(isinstance(t, ast.Attribute) and t.attr == "_fp32_overlay_hf_path" for t in stmt.targets)
    )
    trimmed_init = ast.FunctionDef(
        name="__init__",
        args=init_fn.args,
        body=init_fn.body[: cutoff + 1],
        decorator_list=[],
        returns=None,
    )
    stub_cls = ast.ClassDef(
        name="_InitHarness",
        bases=[],
        keywords=[],
        body=[trimmed_init],
        decorator_list=[],
    )
    mod = ast.Module(body=[stub_cls], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, object] = {
        "_check_dcp_unsupported_features": lambda *a, **k: None,
        "set_random_seed": lambda **k: None,
        "logger": SimpleNamespace(info=lambda *a, **k: None),
    }
    exec(compile(mod, str(engine_src), "exec"), ns)
    InitHarness = type("InitHarness", (ns["_InitHarness"],), {"_init_device_mesh": lambda self: None})

    model_cfg = SimpleNamespace(local_path="/tmp/base_hf_ckpt")
    cases = (
        (False, None, "/tmp/base_hf_ckpt"),
        (False, "/tmp/dist_ckpt", "/tmp/base_hf_ckpt"),
        (True, None, "/tmp/base_hf_ckpt"),
        (True, "   ", "/tmp/base_hf_ckpt"),
        (True, "/tmp/dist_ckpt", None),
    )
    Harness = _load_megatron_engine_export_harness()
    for use_dist_ckpt, dist_ckpt_path, expected_overlay in cases:
        engine_cfg = SimpleNamespace(
            use_remove_padding=True,
            use_mbridge=True,
            seed=42,
            param_offload=False,
            optimizer_offload=False,
            qat=None,
            override_transformer_config={},
            use_dist_checkpointing=use_dist_ckpt,
            dist_checkpointing_path=dist_ckpt_path,
            forward_only=True,
        )
        inst = InitHarness(model_cfg, engine_cfg, SimpleNamespace(), SimpleNamespace())
        assert inst._fp32_overlay_hf_path == expected_overlay

        eng = Harness()
        eng.engine_config = engine_cfg
        eng.model_config = SimpleNamespace(
            local_path="/tmp/base_hf_ckpt",
            hf_config=SimpleNamespace(),
            mtp=SimpleNamespace(enable=False),
        )
        eng.tf_config = SimpleNamespace()
        eng._real_nvfp4_enabled = False
        eng._qat_enabled = False
        eng._is_offload_param = False
        eng._build_tf_config = lambda: None
        eng._build_megatron_module = lambda: [SimpleNamespace()]
        eng._maybe_enable_fused_kernels = lambda: None
        eng.to = lambda **_kw: None
        eng.initialize()
        assert eng._fp32_overlay_hf_path == expected_overlay


def test_load_checkpoint_optimizer_only_keeps_module_export_until_step(tmp_path: Path):
    """Verify load_contents=['optimizer'] keeps reading self.module (in FP32) until optimizer_step() runs."""
    Harness = _load_megatron_engine_export_harness()
    module_val = torch.tensor([[0.25, -0.5]], dtype=torch.bfloat16)
    stale_base_hf = torch.tensor([[9.0, -9.0]], dtype=torch.float32)
    restored_master = torch.tensor([[0.375001, -0.625003]], dtype=torch.float32)

    base_hf_dir = tmp_path / "base_hf"
    base_hf_dir.mkdir()
    save_file({"w": stale_base_hf}, str(base_hf_dir / "model.safetensors"))

    module_param = torch.nn.Parameter(module_val.clone())
    master_param = torch.nn.Parameter(restored_master.clone())
    opt = _FakeFloat16OptimizerWithFloat16Params(
        float16_groups=[[module_param]],
        fp32_from_float16_groups=[[master_param]],
    )
    opt.step = lambda: (True, 1.0, 0)

    def _get_tasks(_module):
        return [_FakeTask("w", "w", module_param, weight_dtype=torch.bfloat16)]

    def _export_hf_weights(_module, conversion_tasks=None, **_kwargs):
        for task in conversion_tasks:
            t = task.param_weight
            if getattr(task, "weight_dtype", None) is not None and t.is_floating_point():
                t = t.to(dtype=task.weight_dtype)
            yield (task.global_param_name, t)

    eng = Harness()
    eng.engine_config = SimpleNamespace(
        export_fp32_master_weights=True,
        override_transformer_config={},
        use_megatron_fsdp=False,
    )
    eng.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_moe"), lora={})
    eng.module = [SimpleNamespace()]
    eng.optimizer = opt
    eng.peft_cls = None
    eng.is_value_model = False
    eng._qat_enabled = False
    eng._real_nvfp4_enabled = False
    eng._is_offload_param = False
    eng._is_offload_optimizer = False
    eng._rollout_weight_quantizer = None
    eng._hf_export_tasks = None
    eng._optimizer_has_fp32_state = True
    eng._fp32_overlay_hf_path = str(base_hf_dir)
    eng.bridge = SimpleNamespace(
        export_weight_dtype="bf16",
        get_conversion_tasks=_get_tasks,
        export_hf_weights=_export_hf_weights,
    )

    # 1a. Right after HF initialization (_optimizer_has_fp32_state=False, _fp32_overlay_hf_path=init_hf_dir),
    # load_contents=["optimizer"] preserves the active HF overlay so step-0 refit keeps exact F32 init values!
    init_hf_exact = torch.tensor([[0.250004, -0.500008]], dtype=torch.float32)
    init_hf_dir = tmp_path / "init_hf_exact"
    init_hf_dir.mkdir()
    save_file({"w": init_hf_exact}, str(init_hf_dir / "model.safetensors"))

    eng._optimizer_has_fp32_state = False
    eng._fp32_overlay_hf_path = str(init_hf_dir)
    eng.checkpoint_mananager = SimpleNamespace(
        load_checkpoint=lambda **_kw: None,
        should_load_optimizer=True,
        should_load_model=False,
        should_load_hf_model=False,
        should_load_dist_ckpt_model=False,
    )
    eng.load_checkpoint(str(tmp_path / "ckpt"))
    assert eng._optimizer_has_fp32_state is False
    assert eng._fp32_overlay_hf_path == str(init_hf_dir)
    # Training actor (optimizer != None) exports unstepped self.module widened to FP32 (not un-synced restored_master);
    # forward_only (optimizer is None) uses the preserved HF overlay path.
    pre_step_training = dict(eng.get_per_tensor_param()[0])
    assert torch.equal(pre_step_training["w"], module_val.to(torch.float32))
    eng.optimizer = None
    pre_step_fwd_only = dict(eng.get_per_tensor_param()[0])
    assert torch.equal(pre_step_fwd_only["w"], init_hf_exact)
    eng.optimizer = opt

    # 1b. Post-step (or unset overlay) followed by load_contents=["optimizer"]: invalidates master export without
    # enabling a stale base HF overlay.
    eng._optimizer_has_fp32_state = True
    eng._fp32_overlay_hf_path = str(base_hf_dir)
    eng.load_checkpoint(str(tmp_path / "ckpt"))
    assert eng._optimizer_has_fp32_state is False
    assert eng._fp32_overlay_hf_path is None

    # Pre-step export must match self.module (widened to FP32), NOT restored_master and NOT stale_base_hf!
    pre_step = dict(eng.get_per_tensor_param()[0])
    assert pre_step["w"].dtype == torch.float32
    assert torch.equal(pre_step["w"], module_val.to(torch.float32))

    # After optimizer_step(), exports restored/updated FP32 optimizer master with identical dtype!
    eng.optimizer_step()
    assert eng._optimizer_has_fp32_state is True
    post_step = dict(eng.get_per_tensor_param()[0])
    assert post_step["w"].dtype == pre_step["w"].dtype == torch.float32
    assert torch.equal(post_step["w"], restored_master)

    # 2. load_contents=["model", "optimizer"]: immediately enables FP32 optimizer master streaming.
    eng.checkpoint_mananager = SimpleNamespace(
        load_checkpoint=lambda **_kw: None,
        should_load_optimizer=True,
        should_load_model=True,
        should_load_hf_model=False,
        should_load_dist_ckpt_model=True,
    )
    eng.load_checkpoint(str(tmp_path / "ckpt"))
    assert eng._optimizer_has_fp32_state is True
    assert eng._fp32_overlay_hf_path is None


def test_iter_prestep_fp32_conversion_tasks_forward_only_preserves_module_dtypes():
    bf16_p = torch.nn.Parameter(torch.ones((2, 2), dtype=torch.bfloat16))
    fp32_router = torch.nn.Parameter(torch.ones((2,), dtype=torch.float32))
    tasks = [
        _FakeTask("w", "w", bf16_p, weight_dtype=torch.bfloat16),
        _FakeTask("router", "router", fp32_router, weight_dtype=torch.bfloat16),
    ]
    out = list(iter_prestep_fp32_conversion_tasks(tasks, optimizer=None))
    assert out[0].param_weight is bf16_p
    assert out[0].weight_dtype == torch.bfloat16
    assert out[1].param_weight is fp32_router
    assert out[1].weight_dtype is None


def test_fp8_cuda_select_strip_rows_picks_largest_valid_divisor():
    """Verify _select_strip_rows chooses the largest divisor <=32 fitting within max_shmem."""
    fp8_src = REPO_ROOT / "verl" / "workers" / "qat" / "kernel" / "fp8_cuda.py"
    tree = ast.parse(fp8_src.read_text(encoding="utf-8"), filename=str(fp8_src))
    wanted = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in ("_FP8", "_FP32") for t in node.targets)
        )
        or (isinstance(node, ast.FunctionDef) and node.name in ("_dtype_bytes", "_select_strip_rows"))
    ]
    mod = ast.Module(body=wanted, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, Any] = {}
    exec(compile(mod, str(fp8_src), "exec"), ns)
    select_strip_rows = ns["_select_strip_rows"]

    # block_cols=192 used to give gcd(128, 4096 // 192) = gcd(128, 21) = 1 even with 64 KiB LDS!
    assert select_strip_rows(128, 192, "float32", "float32", 65536) == 32
    # 32 * 128 * 8 + 16 + 1024 = 33808 > 32768, so d=16 (17440 <= 32768) is the largest valid divisor.
    assert select_strip_rows(128, 128, "float32", "float32", 32768) == 16
    # Non-power-of-two block_rows=96: 32 * 256 * 4 + 12 + 1024 = 33804 > 32768 -> picks divisor 24 (25616 <= 32768).
    assert select_strip_rows(96, 256, "bfloat16", "bfloat16", 32768) == 24
    # Pathologically tiny shared memory falls back to 1.
    assert select_strip_rows(128, 128, "float32", "float32", 1024) == 1


def test_trtllm_server_adapter_update_weights_handles_oversized_single_fp32_tensor(monkeypatch):
    """Verify TensorRTLLMServerAdapter.update_weights flushes single >bucket FP32 tensors without AssertionError."""
    import asyncio
    import base64
    import pickle

    if "pynvml" not in sys.modules:
        try:
            import pynvml  # noqa: F401
        except ImportError:
            monkeypatch.setitem(sys.modules, "pynvml", types.ModuleType("pynvml"))

    import verl.workers.rollout.trtllm.trtllm_rollout as trt_mod

    monkeypatch.setattr(trt_mod, "get_device_uuid", lambda _gpu_id: "GPU-FAKE-0", raising=False)
    monkeypatch.setattr(trt_mod, "reduce_tensor", lambda t: ("ipc", tuple(t.shape), str(t.dtype)))
    monkeypatch.setattr(trt_mod.dist, "barrier", lambda *a, **k: None)
    monkeypatch.setattr(trt_mod, "get_torch_device", lambda: SimpleNamespace(empty_cache=lambda: None))

    flushed_batches: list[list[tuple[str, Any]] | None] = []

    class _FakeAdapter:
        async def update_weights(self, payload):
            if payload is None:
                flushed_batches.append(None)
                return
            decoded = pickle.loads(base64.b64decode(payload["GPU-FAKE-0"]))
            flushed_batches.append(decoded)

    async def _fake_update_weights_from_ipc_handles(serialized_device_handles):
        await adapter._adapter.update_weights(serialized_device_handles)

    async def _noop_init():
        return None

    adapter = object.__new__(trt_mod.ServerAdapter)
    adapter.is_leader_rank = True
    adapter.gpu_id = 0
    adapter.hybrid_device_mesh = None
    adapter.model_config = SimpleNamespace(hf_config=SimpleNamespace())
    adapter.config = SimpleNamespace(checkpoint_engine=SimpleNamespace(update_weights_bucket_megabytes=1))
    adapter._adapter = _FakeAdapter()
    adapter._init_server_adapter = _noop_init
    adapter.update_weights_from_ipc_handles = _fake_update_weights_from_ipc_handles

    # Bucket = 1 MiB (1,048,576 B):
    # - small_0 (256 KiB) + small_1 (256 KiB) fit in flush 1
    # - embed_fp32 (1.5 MiB > 1 MiB bucket!) forces flush 1 first, then flushes alone in flush 2 without AssertionError
    # - exact_bucket (1.0 MiB == bucket) flushes immediately in flush 3
    # - tail_small (128 KiB) flushes at end in flush 4, followed by None finalizer
    weights = [
        ("small_0", torch.zeros(64 * 1024, dtype=torch.float32)),
        ("small_1", torch.zeros(64 * 1024, dtype=torch.float32)),
        ("model.embed_tokens.weight", torch.zeros(384 * 1024, dtype=torch.float32)),
        ("exact_bucket", torch.zeros(256 * 1024, dtype=torch.float32)),
        ("tail_small", torch.zeros(32 * 1024, dtype=torch.float32)),
    ]

    asyncio.run(adapter.update_weights(iter(weights)))

    assert [[item[0] for item in batch] if batch is not None else None for batch in flushed_batches] == [
        ["small_0", "small_1"],
        ["model.embed_tokens.weight"],
        ["exact_bucket"],
        ["tail_small"],
        None,
    ]


def test_export_fp32_master_false_aligns_fp16_actor_seed_with_delta_snapshot(monkeypatch):
    """Verify export_fp32_master=False exports self.module (avoiding FP32->BF16 vs FP32->FP16->BF16 rounding split)
    and that DeltaShardedCheckpointEngine & VLLMWeightTransferCheckpointEngine._send_sparse_weights opt out.
    """
    import asyncio

    Harness = _load_megatron_engine_export_harness()

    # 1.00391 rounds directly to 1.0078125 in BF16, whereas FP32 -> FP16 (1.0) -> BF16 gives 1.0!
    master_val = torch.tensor([[1.00391, -1.00391]], dtype=torch.float32)
    fp16_module_param = torch.nn.Parameter(master_val.to(torch.float16))
    assert master_val.to(torch.bfloat16)[0, 0].item() == pytest.approx(1.0078125)
    assert fp16_module_param.to(torch.bfloat16)[0, 0].item() == pytest.approx(1.0)

    opt = _FakeFloat16OptimizerWithFloat16Params(
        float16_groups=[[fp16_module_param]],
        fp32_from_float16_groups=[[torch.nn.Parameter(master_val.clone())]],
    )
    mapping = _FakeMapping(pp_size=2)

    def _get_tasks(_module):
        return [_FakeTask("w", "w", fp16_module_param, weight_dtype=torch.bfloat16, mapping=mapping)]

    def _export_hf_weights(_module, conversion_tasks=None, **_kwargs):
        for task in conversion_tasks:
            t = task.param_weight
            if getattr(task, "weight_dtype", None) is not None and t.is_floating_point():
                t = t.to(dtype=task.weight_dtype)
            yield (task.global_param_name, t)

    eng = Harness()
    eng.engine_config = SimpleNamespace(
        export_fp32_master_weights=True,
        override_transformer_config={},
        use_megatron_fsdp=False,
    )
    eng.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_moe"), lora={})
    eng.module = [SimpleNamespace()]
    eng.optimizer = opt
    eng.peft_cls = None
    eng.is_value_model = False
    eng._qat_enabled = False
    eng._real_nvfp4_enabled = False
    eng._rollout_weight_quantizer = None
    eng._hf_export_tasks = None
    eng._optimizer_has_fp32_state = True
    eng._fp32_overlay_hf_path = None
    eng.bridge = SimpleNamespace(
        export_weight_dtype="bf16",
        get_conversion_tasks=_get_tasks,
        export_hf_weights=_export_hf_weights,
    )

    # Default export_fp32_master=True streams exact FP32 master (1.00391 -> 1.0078125 when cast to BF16).
    default_out = dict(eng.get_per_tensor_param()[0])
    assert default_out["w"].dtype == torch.float32
    assert torch.equal(default_out["w"], master_val)

    # Opt-out export_fp32_master=False reads self.module (FP16 1.0 -> BF16 1.0), matching get_per_tensor_param_shard()!
    module_out = dict(eng.get_per_tensor_param(export_fp32_master=False)[0])
    assert module_out["w"].dtype == torch.bfloat16
    assert torch.equal(module_out["w"], fp16_module_param.to(torch.bfloat16))

    # Verify DeltaShardedCheckpointEngine.send_weights passes export_fp32_master=False on BOTH seed and verify sweeps.
    from verl.checkpoint_engine.delta_checkpoint_engine import DeltaShardedCheckpointEngine

    recorded_delta_kwargs: list[dict[str, Any]] = []

    class _FakeDeltaHarness(DeltaShardedCheckpointEngine):
        def __init__(self):
            self.rank = 0
            self.is_master = True
            self.bucket_size = 1 << 20
            self.batch_gather = 4
            self._shard_seeded = False
            self._verify_flag = True

        def _send_full_seed(self, full, global_steps, verify=False):
            _ = list(full)
            return {"verify": float(verify)}

        def _verify_due(self):
            return self._verify_flag

        def _assemble_flush(self, *a, **k):
            return b""

        def _publish_flush(self, *a, **k):
            pass

        def _publish_terminal(self, *a, **k):
            pass

        def _release_staging_pool(self, *a, **k):
            pass

    class _RecordingEngine:
        def get_per_tensor_param(self, **kwargs):
            recorded_delta_kwargs.append(dict(kwargs))
            return iter([("w", fp16_module_param.to(torch.bfloat16))]), None

        def prime_delta_snapshots(self):
            pass

        def get_per_tensor_param_delta_shard(self):
            return iter(()), None

    delta_sender = _FakeDeltaHarness()
    rec_eng = _RecordingEngine()
    asyncio.run(delta_sender.send_weights(rec_eng, global_steps=0))
    asyncio.run(delta_sender.send_weights(rec_eng, global_steps=1))
    assert recorded_delta_kwargs == [{"export_fp32_master": False}, {"export_fp32_master": False}]

    # Verify VLLMWeightTransferCheckpointEngine._send_sparse_weights also passes export_fp32_master=False on seed.
    from verl.checkpoint_engine.vllm_weight_transfer import VLLMWeightTransferCheckpointEngine

    sparse_mod = types.ModuleType("vllm.distributed.weight_transfer.sparse_nccl_engine")

    @dataclass
    class _FakeSparseWeightPatch:
        name: str
        indices: torch.Tensor
        values: torch.Tensor
        full_shape: tuple[int, ...]

    sparse_mod.SparseWeightPatch = _FakeSparseWeightPatch
    vllm_pkg = sys.modules.get("vllm") or types.ModuleType("vllm")
    vllm_dist = getattr(vllm_pkg, "distributed", None) or types.ModuleType("vllm.distributed")
    vllm_wt = getattr(vllm_dist, "weight_transfer", None) or types.ModuleType("vllm.distributed.weight_transfer")
    vllm_pkg.distributed = vllm_dist
    vllm_dist.weight_transfer = vllm_wt
    vllm_wt.sparse_nccl_engine = sparse_mod
    monkeypatch.setitem(sys.modules, "vllm", vllm_pkg)
    monkeypatch.setitem(sys.modules, "vllm.distributed", vllm_dist)
    monkeypatch.setitem(sys.modules, "vllm.distributed.weight_transfer", vllm_wt)
    monkeypatch.setitem(sys.modules, "vllm.distributed.weight_transfer.sparse_nccl_engine", sparse_mod)

    recorded_sparse_kwargs: list[dict[str, Any]] = []
    sent_chunks: list[Any] = []

    class _SparseRecEngine:
        def get_per_tensor_param(self, **kwargs):
            recorded_sparse_kwargs.append(dict(kwargs))
            return iter([("w", eng.get_per_tensor_param(**kwargs)[0].__next__()[1])]), None

        def prime_delta_snapshots(self):
            pass

    vllm_ce = VLLMWeightTransferCheckpointEngine(bucket_size=1 << 20, is_master=True)
    vllm_ce.vllm_backend = "sparse_nccl"
    vllm_ce._client = SimpleNamespace(
        start_weight_update=lambda: None,
        finish_weight_update=lambda: None,
    )
    trainer_engine = SimpleNamespace(send_weight_chunk=lambda chunk: sent_chunks.append(list(chunk)))
    vllm_ce._send_sparse_weights(_SparseRecEngine(), trainer_engine)
    assert recorded_sparse_kwargs == [{"layered_summon": False, "base_sync_done": True, "export_fp32_master": False}]
    assert torch.equal(sent_chunks[0][0].values, fp16_module_param.to(torch.bfloat16).reshape(-1))


def test_forward_only_overlay_vs_training_zero_lr_step_invariance(tmp_path: Path):
    """Verify forward_only overlays exact F32 safetensors while training step-0 matches zero-LR step-1 bit-for-bit."""
    Harness = _load_megatron_engine_export_harness()

    # 0.046870 in F32 checkpoint rounds to 0.046875 when loaded into BF16 self.module (MXFP4 E2M1 midpoint!).
    ckpt_f32 = torch.zeros(32, dtype=torch.float32)
    ckpt_f32[0] = 0.25
    ckpt_f32[1] = 0.046870
    ckpt_dir = tmp_path / "mxfp4_midpoint_ckpt"
    ckpt_dir.mkdir()
    save_file({"w": ckpt_f32}, str(ckpt_dir / "model.safetensors"))

    module_param = torch.nn.Parameter(ckpt_f32.to(torch.bfloat16))
    # Megatron constructs its FP32 master by widening the already-BF16 working parameter!
    master_param = torch.nn.Parameter(module_param.detach().to(torch.float32).clone())
    assert not torch.equal(master_param, ckpt_f32)

    opt = _FakeFloat16OptimizerWithFloat16Params(
        float16_groups=[[module_param]],
        fp32_from_float16_groups=[[master_param]],
    )
    opt.step = lambda: (True, 0.0, 0)

    def _get_tasks(_module):
        return [_FakeTask("w", "w", module_param, weight_dtype=torch.bfloat16)]

    def _export_hf_weights(_module, conversion_tasks=None, **_kwargs):
        for task in conversion_tasks:
            t = task.param_weight
            if getattr(task, "weight_dtype", None) is not None and t.is_floating_point():
                t = t.to(dtype=task.weight_dtype)
            yield (task.global_param_name, t)

    def _make_eng(forward_only: bool):
        eng = Harness()
        eng.engine_config = SimpleNamespace(
            forward_only=forward_only,
            export_fp32_master_weights=True,
            override_transformer_config={},
            use_megatron_fsdp=False,
            use_distributed_optimizer=False,
            use_dist_checkpointing=False,
            dist_ckpt_optim_fully_reshardable=True,
            distrib_optim_fully_reshardable_mem_efficient=False,
        )
        eng.optimizer_config = SimpleNamespace(use_checkpoint_opt_param_scheduler=True)
        eng.checkpoint_config = SimpleNamespace(strict=True)
        eng.model_config = SimpleNamespace(
            local_path=str(ckpt_dir),
            hf_config=SimpleNamespace(model_type="qwen3_moe"),
            architectures=["Qwen3MoeForCausalLM"],
            get_processor=lambda: None,
            mtp=SimpleNamespace(enable=False),
            lora={},
        )
        eng.tf_config = SimpleNamespace()
        eng.param_dtype = torch.bfloat16
        eng.share_embeddings_and_output_weights = False
        eng.provider = SimpleNamespace()
        eng.peft_cls = None
        eng.bridge = SimpleNamespace(
            export_weight_dtype="bf16",
            get_conversion_tasks=_get_tasks,
            export_hf_weights=_export_hf_weights,
        )
        eng.is_value_model = False
        eng._qat_enabled = False
        eng._real_nvfp4_enabled = False
        eng._is_offload_param = False
        eng._is_offload_optimizer = False
        eng._rollout_weight_quantizer = None
        eng._build_tf_config = lambda: None
        eng._build_megatron_module = lambda: [SimpleNamespace(config=SimpleNamespace(mtp_disabled=False))]
        eng._maybe_enable_fused_kernels = lambda: None
        eng._build_optimizer = lambda: opt
        eng._build_lr_scheduler = lambda: SimpleNamespace()
        eng.to = lambda **_kw: None
        eng.initialize()
        return eng

    # (a) forward_only=True (optimizer is None): overlays exact F32 safetensors tensor (0.046870).
    fwd_eng = _make_eng(forward_only=True)
    assert fwd_eng.optimizer is None
    fwd_weights = dict(fwd_eng.get_per_tensor_param()[0])
    assert fwd_weights["w"].dtype == torch.float32
    assert torch.equal(fwd_weights["w"], ckpt_f32)

    # (b) training (optimizer is not None): step-0 export and zero-LR step-1 export are bit-identical!
    train_eng = _make_eng(forward_only=False)
    assert train_eng.optimizer is opt
    step0_weights = dict(train_eng.get_per_tensor_param()[0])
    train_eng.optimizer_step()
    step1_weights = dict(train_eng.get_per_tensor_param()[0])
    assert step0_weights["w"].dtype == step1_weights["w"].dtype == torch.float32
    assert torch.equal(step0_weights["w"], step1_weights["w"])


def test_pp_mapping_spec_cache_preserved_across_steady_refits_and_invalidated_on_transitions(
    monkeypatch, tmp_path: Path
):
    """Verify PP _tensor_spec_output_cache is cleared once on initial mode entry, preserved across steady-state
    FP32 refits (including pre-step -> post-step), and invalidated on mode transitions & save_checkpoint.
    """
    monkeypatch.setattr(dist, "barrier", lambda *a, **k: None)
    Harness = _load_megatron_engine_export_harness()

    class _CachingPPMapping(_FakeMapping):
        def __init__(self, pp_size: int = 2, inner: object | None = None):
            super().__init__(pp_size=pp_size, inner=inner)
            self.spec_cache: dict[str, torch.dtype] = {}

        def clear_tensor_spec_output_cache(self):
            super().clear_tensor_spec_output_cache()
            self.spec_cache.clear()

    inner_tp = _CachingPPMapping(pp_size=2)
    direct_pp_mapping = _CachingPPMapping(pp_size=2, inner=inner_tp)

    bf16_p = torch.nn.Parameter(torch.tensor([[0.25, -0.5]], dtype=torch.bfloat16))
    master_p = torch.nn.Parameter(bf16_p.detach().to(torch.float32).clone())
    opt = _FakeFloat16OptimizerWithFloat16Params(
        float16_groups=[[bf16_p]],
        fp32_from_float16_groups=[[master_p]],
    )
    opt.step = lambda: (True, 0.0, 0)

    def _get_tasks(_module):
        return [
            _FakeTask("embed", "embed", bf16_p, weight_dtype=torch.bfloat16, mapping=direct_pp_mapping),
            _FakeTask("lm_head", "lm_head", bf16_p, weight_dtype=torch.bfloat16, mapping=direct_pp_mapping),
        ]

    def _export_hf_weights(_module, conversion_tasks=None, **_kwargs):
        for task in conversion_tasks:
            t = task.param_weight
            # Simulate MegatronParamMapping.broadcast_from_pp_rank consulting/populating _tensor_spec_output_cache!
            cached_dtype = direct_pp_mapping.spec_cache.get(task.global_param_name)
            if cached_dtype is None:
                direct_pp_mapping.spec_cache[task.global_param_name] = t.dtype
            else:
                assert cached_dtype == t.dtype, f"stale PP spec dtype {cached_dtype} vs {t.dtype}"
            if getattr(task, "weight_dtype", None) is not None and t.is_floating_point():
                t = t.to(dtype=task.weight_dtype)
            yield (task.global_param_name, t)

    eng = Harness()
    eng.engine_config = SimpleNamespace(
        export_fp32_master_weights=True,
        override_transformer_config={},
        use_megatron_fsdp=False,
    )
    eng.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_moe"), lora={})
    eng.module = [SimpleNamespace()]
    eng.optimizer = opt
    eng.peft_cls = None
    eng.is_value_model = False
    eng._qat_enabled = False
    eng._real_nvfp4_enabled = False
    eng._is_offload_param = False
    eng._is_offload_optimizer = False
    eng._rollout_weight_quantizer = None
    eng._hf_export_tasks = None
    eng._optimizer_has_fp32_state = False
    eng._fp32_overlay_hf_path = None
    eng.bridge = SimpleNamespace(
        export_weight_dtype="bf16",
        get_conversion_tasks=_get_tasks,
        export_hf_weights=_export_hf_weights,
    )

    # 1. Step-0 pre-step FP32 export clears once on None -> "fp32" (preserving embed's spec while exporting lm_head!).
    _ = dict(eng.get_per_tensor_param()[0])
    assert direct_pp_mapping.cleared == 1 and inner_tp.cleared == 1
    assert direct_pp_mapping.spec_cache == {"embed": torch.float32, "lm_head": torch.float32}

    # 2. Step-1 & Step-2 post-step FP32 master exports keep mode "fp32" with ZERO additional cache clears!
    eng.optimizer_step()
    _ = dict(eng.get_per_tensor_param()[0])
    _ = dict(eng.get_per_tensor_param()[0])
    assert direct_pp_mapping.cleared == 1 and inner_tp.cleared == 1

    # 3. Mode transition "fp32" -> "module" (export_fp32_master=False) clears once and stabilizes.
    _ = dict(eng.get_per_tensor_param(export_fp32_master=False)[0])
    assert direct_pp_mapping.cleared == 2 and inner_tp.cleared == 2
    assert direct_pp_mapping.spec_cache == {"embed": torch.bfloat16, "lm_head": torch.bfloat16}
    _ = dict(eng.get_per_tensor_param(export_fp32_master=False)[0])
    assert direct_pp_mapping.cleared == 2 and inner_tp.cleared == 2

    # 4. Mode transition "module" -> "fp32" clears once and stabilizes.
    _ = dict(eng.get_per_tensor_param()[0])
    assert direct_pp_mapping.cleared == 3 and inner_tp.cleared == 3
    _ = dict(eng.get_per_tensor_param()[0])
    assert direct_pp_mapping.cleared == 3 and inner_tp.cleared == 3

    # 5. save_checkpoint invalidates BEFORE bridge.save_hf_weights runs (which populates BF16 specs on shared direct
    # mappings), and the next FP32 refit clears that BF16 cache once and stabilizes again!
    save_called = False

    def _fake_ckpt_save(**_kw):
        nonlocal save_called
        save_called = True
        assert direct_pp_mapping.cleared == 4 and inner_tp.cleared == 4
        assert direct_pp_mapping._verl_spec_cache_mode is None
        assert direct_pp_mapping.spec_cache == {}
        # Simulate bridge.save_hf_weights broadcasting BF16 self.module on the shared direct-match mapping!
        direct_pp_mapping.spec_cache["embed"] = torch.bfloat16
        direct_pp_mapping.spec_cache["lm_head"] = torch.bfloat16

    eng.checkpoint_mananager = SimpleNamespace(save_checkpoint=_fake_ckpt_save)
    eng.save_checkpoint(str(tmp_path / "save_ckpt"), global_step=2)
    assert save_called is True

    _ = dict(eng.get_per_tensor_param()[0])
    assert direct_pp_mapping.cleared == 5 and inner_tp.cleared == 5
    assert direct_pp_mapping.spec_cache == {"embed": torch.float32, "lm_head": torch.float32}
    _ = dict(eng.get_per_tensor_param()[0])
    assert direct_pp_mapping.cleared == 5 and inner_tp.cleared == 5

    # 6. Mode transition "fp32" -> "prestep_no_opt" (optimizer=None) clears once and stabilizes; helpers handle None.
    eng.optimizer = None
    eng._optimizer_has_fp32_state = False
    _ = dict(eng.get_per_tensor_param()[0])
    assert direct_pp_mapping.cleared == 6 and inner_tp.cleared == 6
    _ = dict(eng.get_per_tensor_param()[0])
    assert direct_pp_mapping.cleared == 6 and inner_tp.cleared == 6
    ensure_tasks_mapping_spec_mode(None, "module")
    invalidate_tasks_mapping_caches(None)
