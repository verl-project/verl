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
import gc
import json
import sys
import types
import weakref
from dataclasses import dataclass, field
from datetime import timedelta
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
    iter_fp32_master_conversion_tasks,
    overlay_fp32_checkpoint_weights,
    world_can_export_fp32_master_weights,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
CKPT_MGR_SRC = REPO_ROOT / "verl" / "workers" / "engine" / "megatron" / "utils" / "checkpoint_manager.py"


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

        # Set staging_limit_bytes=512 so dense_a+dense_b split and oversized (2048 B) forms a singleton block.
        emitted = list(
            iter_fp32_master_conversion_tasks(
                tasks,
                chained_opt,
                torch.device("cpu"),
                staging_limit_bytes=512,
            )
        )
        non_none_tasks = [t for t in tasks if t is not None]
        assert len(emitted) == len(non_none_tasks)
        assert pp_mapping.cleared == len(non_none_tasks)
        assert inner_tp_mapping.cleared == len(non_none_tasks)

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


def test_can_export_fp32_master_weights_gates_supported_and_exotic_modes():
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
    assert base_mapping.cleared == 3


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


def _load_save_model_as_hf_method():
    tree = ast.parse(CKPT_MGR_SRC.read_text(encoding="utf-8"), filename=str(CKPT_MGR_SRC))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MegatronCheckpointManager")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_save_model_as_hf_via_bridge")
    mod = ast.Module(body=[method], type_ignores=[])
    ns = {
        "os": __import__("os"),
        "weakref": weakref,
        "torch": torch,
        "is_device_available": lambda: False,
        "get_device_name": lambda: "cpu",
        "get_torch_device": lambda: SimpleNamespace(current_device=lambda: 0),
        "logger": SimpleNamespace(warning=lambda *a, **k: None),
        "log_with_rank": lambda *a, **k: None,
    }
    exec(compile(mod, str(CKPT_MGR_SRC), "exec"), ns)
    return ns["_save_model_as_hf_via_bridge"]


def _install_fake_bridge_state_modules(monkeypatch):
    class FakeSafeTensorsStateSource:
        def __init__(self):
            self.saved = None

        def save_generator(self, gen, hf_ckpt_path, strict=True, **kwargs):
            self.saved = (dict(gen), Path(hf_ckpt_path), strict, kwargs)

    state_mod = types.ModuleType("megatron.bridge.models.hf_pretrained.state")
    state_mod.SafeTensorsStateSource = FakeSafeTensorsStateSource
    conv_pkg = types.ModuleType("megatron.bridge.models.conversion")
    ab_mod = types.ModuleType("megatron.bridge.models.conversion.auto_bridge")
    ab_mod._saved_config_disables_mtp = lambda _p: False
    ab_mod._config_disables_mtp = lambda _c: False
    ab_mod._model_omits_mtp = lambda cfg: getattr(cfg, "mtp_disabled", False)
    ab_mod._mtp_source_key_prefixes = lambda _src, *_cfgs: ("mtp.",)
    monkeypatch.setitem(sys.modules, "megatron.bridge", types.ModuleType("megatron.bridge"))
    monkeypatch.setitem(sys.modules, "megatron.bridge.models", types.ModuleType("megatron.bridge.models"))
    monkeypatch.setitem(sys.modules, "megatron.bridge.models.conversion", conv_pkg)
    monkeypatch.setitem(sys.modules, "megatron.bridge.models.conversion.auto_bridge", ab_mod)
    monkeypatch.setitem(
        sys.modules,
        "megatron.bridge.models.hf_pretrained",
        types.ModuleType("megatron.bridge.models.hf_pretrained"),
    )
    monkeypatch.setitem(sys.modules, "megatron.bridge.models.hf_pretrained.state", state_mod)
    return FakeSafeTensorsStateSource


def test_megatron_checkpoint_manager_streams_fp32_exporter_when_configured(tmp_path: Path, monkeypatch):
    FakeSafeTensorsStateSource = _install_fake_bridge_state_modules(monkeypatch)

    save_fn = _load_save_model_as_hf_method()
    source = FakeSafeTensorsStateSource()
    bridge_calls = []
    bridge = SimpleNamespace(
        hf_pretrained=SimpleNamespace(state=SimpleNamespace(source=source)),
        _get_model_instance=lambda model: model[0],
        save_hf_weights=lambda model, path, strict=True: bridge_calls.append((path, strict)),
    )

    fp32_weight = torch.tensor([0.046880], dtype=torch.float32)
    mgr_fp32 = SimpleNamespace(
        peft_cls=None,
        rank=0,
        model=[SimpleNamespace(config=SimpleNamespace(mtp_disabled=False))],
        bridge=bridge,
        checkpoint_config=SimpleNamespace(strict=True),
        hf_weight_exporter_fn=lambda: (lambda: iter([("w", fp32_weight)])),
    )
    out_dir = tmp_path / "hf_fp32"
    out_dir.mkdir()
    save_fn(mgr_fp32, str(out_dir))
    assert bridge_calls == []
    assert source.saved is not None
    assert source.saved[0]["w"].dtype == torch.float32
    assert torch.equal(source.saved[0]["w"], fp32_weight)
    assert source.saved[3] == {}

    # MTP-omitted Megatron model forwards ignored_source_key_prefixes to SafeTensorsStateSource.save_generator.
    mgr_mtp_off = SimpleNamespace(
        peft_cls=None,
        rank=0,
        model=[SimpleNamespace(config=SimpleNamespace(mtp_disabled=True))],
        bridge=bridge,
        checkpoint_config=SimpleNamespace(strict=True),
        hf_weight_exporter_fn=lambda: (lambda: iter([("w", fp32_weight)])),
    )
    save_fn(mgr_mtp_off, str(out_dir))
    assert source.saved[3] == {"ignored_source_key_prefixes": ("mtp.",)}

    # Unquantized / QAT runs return None from hf_weight_exporter_fn and keep standard bridge.save_hf_weights.
    mgr_bf16 = SimpleNamespace(
        peft_cls=None,
        rank=0,
        model=["chunk"],
        bridge=bridge,
        checkpoint_config=SimpleNamespace(strict=False),
        hf_weight_exporter_fn=lambda: None,
    )
    save_fn(mgr_bf16, str(out_dir))
    assert bridge_calls == [(str(out_dir), False)]


def _load_megatron_engine_export_harness(manager_cls=None):
    engine_src = REPO_ROOT / "verl" / "workers" / "engine" / "megatron" / "transformer_impl.py"
    tree = ast.parse(engine_src.read_text(encoding="utf-8"), filename=str(engine_src))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MegatronEngine")
    target_names = (
        "initialize",
        "_mbridge_export_tasks",
        "_is_deepseek_v4_passthrough",
        "_rollout_quantizer_supports_fp32",
        "_can_export_fp32_master_weights",
        "_should_export_fp32_master_weights",
        "_get_hf_checkpoint_weight_exporter",
        "_export_fp32_master_hf_weights_cpu",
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
        "weakref": weakref,
        "torch": torch,
        "OmegaConf": OmegaConf,
        "MegatronCheckpointManager": manager_cls or _DefaultCheckpointManager,
        "_check_dcp_unsupported_features": lambda *a, **k: None,
        "log_gpu_memory_usage": lambda *a, **k: None,
        "logger": SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None),
        "load_megatron_model_to_gpu": lambda *a, **k: None,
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

    # Default behavior: unquantized rollout (quantizer=None) and HF checkpoint export both stream FP32 master weights.
    eng_default = make_engine(True, quantizer=None)
    assert eng_default._can_export_fp32_master_weights() is True
    assert eng_default._should_export_fp32_master_weights() is True
    assert callable(eng_default._get_hf_checkpoint_weight_exporter())

    eng_quant = make_engine(True, quantizer=lambda x: x)
    assert eng_quant._should_export_fp32_master_weights() is True
    assert callable(eng_quant._get_hf_checkpoint_weight_exporter())

    eng_bf16 = make_engine(False, quantizer=None)
    assert eng_bf16._can_export_fp32_master_weights() is False
    assert eng_bf16._should_export_fp32_master_weights() is False
    assert eng_bf16._get_hf_checkpoint_weight_exporter() is None


def test_megatron_engine_gates_nvfp4_per_token_and_passthrough_quantizers(monkeypatch):
    """Gate NVFP4PerTokenWeightQuantizer rollout refit until quantize_nvfp4 supports allow_fp32 (#8935),
    keep HF checkpoint export decoupled from rollout quantizer, and skip DeepSeek-V4 passthrough.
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

    # DeepSeek-V4 skips FP32 master override on both rollout and HF export (even before quantizer is attached).
    assert make_engine(None, model_type="deepseek_v4")._should_export_fp32_master_weights() is False
    assert make_engine(None, model_type="deepseek_v4")._get_hf_checkpoint_weight_exporter() is None
    passthrough_q = SimpleNamespace(passthrough=True)
    assert make_engine(passthrough_q)._should_export_fp32_master_weights() is False
    assert make_engine(passthrough_q)._get_hf_checkpoint_weight_exporter() is None

    nvfp4_q = object.__new__(NVFP4PerTokenWeightQuantizer)

    # Current main (before #8935): quantize_nvfp4(x, global_scale) has no allow_fp32 -> gates off rollout FP32,
    # while HF checkpoint export remains decoupled and continues exporting FP32 master weights.
    fake_nvfp4_legacy = types.ModuleType("verl.workers.qat.nvfp4")
    fake_nvfp4_legacy.quantize_nvfp4 = lambda x, global_scale: (x, global_scale)
    monkeypatch.setitem(sys.modules, "verl.workers.qat.nvfp4", fake_nvfp4_legacy)
    eng_nvfp4_legacy = make_engine(nvfp4_q)
    assert eng_nvfp4_legacy._should_export_fp32_master_weights() is False
    assert callable(eng_nvfp4_legacy._get_hf_checkpoint_weight_exporter())

    # Once #8935 lands: quantize_nvfp4(x, global_scale, *, allow_fp32=False) -> automatically enables FP32 export.
    fake_nvfp4_fp32 = types.ModuleType("verl.workers.qat.nvfp4")
    fake_nvfp4_fp32.quantize_nvfp4 = lambda x, global_scale, *, allow_fp32=False: (x, global_scale)
    monkeypatch.setitem(sys.modules, "verl.workers.qat.nvfp4", fake_nvfp4_fp32)
    assert make_engine(nvfp4_q)._should_export_fp32_master_weights() is True


def test_megatron_engine_weak_method_zero_reference_cycle_teardown(tmp_path: Path, monkeypatch):
    """Verify production MegatronEngine.initialize wires WeakMethod with zero refcycles."""
    FakeSafeTensorsStateSource = _install_fake_bridge_state_modules(monkeypatch)
    save_fn = _load_save_model_as_hf_method()

    class _WiredCheckpointManager:
        _save_model_as_hf_via_bridge = save_fn

        def __init__(self, **kwargs):
            self.rank = 0
            self.__dict__.update(kwargs)

    Harness = _load_megatron_engine_export_harness(_WiredCheckpointManager)

    fp32_truth = torch.tensor([[0.046870, 0.046880]], dtype=torch.float32)
    bf16_param = torch.nn.Parameter(fp32_truth.to(torch.bfloat16))
    opt = _FakeFloat16OptimizerWithFloat16Params(
        float16_groups=[[bf16_param]],
        fp32_from_float16_groups=[[torch.nn.Parameter(fp32_truth.clone())]],
    )
    source = FakeSafeTensorsStateSource()
    fallback_calls = []

    def _export_hf_weights(_module, conversion_tasks=None, cpu=False, **_kwargs):
        for task in conversion_tasks:
            if task.param_weight is not None:
                t = task.param_weight
                if getattr(task, "weight_dtype", None) is not None:
                    t = t.to(dtype=task.weight_dtype)
                yield (task.global_param_name, t.cpu() if cpu else t)

    bridge = SimpleNamespace(
        export_weight_dtype="bf16",
        hf_pretrained=SimpleNamespace(state=SimpleNamespace(source=source)),
        _get_model_instance=lambda model: model[0],
        get_conversion_tasks=lambda _module: [_FakeTask("w", "model.layers.0.weight", bf16_param)],
        export_hf_weights=_export_hf_weights,
        save_hf_weights=lambda _model, path, strict=True: fallback_calls.append((path, strict)),
    )

    def _build_initialized_engine(*, is_value_model: bool = False):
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
            local_path=str(tmp_path / "base_model"),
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
        eng.is_value_model = is_value_model
        eng._qat_enabled = False
        eng._real_nvfp4_enabled = False
        eng._is_offload_param = False
        eng._is_offload_optimizer = False
        eng._rollout_weight_quantizer = lambda stream: list(stream)
        eng._optimizer_has_fp32_state = True
        eng._fp32_overlay_hf_path = None
        eng._build_tf_config = lambda: None
        eng._build_megatron_module = lambda: [SimpleNamespace(config=SimpleNamespace(mtp_disabled=False))]
        eng._maybe_enable_fused_kernels = lambda: None
        eng._build_optimizer = lambda: opt
        eng._build_lr_scheduler = lambda: SimpleNamespace()
        eng.to = lambda **_kw: None
        # Execute the real production MegatronEngine.initialize constructor wiring!
        eng.initialize()
        return eng

    out_dir = tmp_path / "weak_hf"
    out_dir.mkdir()
    engine = _build_initialized_engine(is_value_model=False)
    assert isinstance(engine.checkpoint_mananager.hf_weight_exporter_fn, weakref.WeakMethod)
    engine.checkpoint_mananager._save_model_as_hf_via_bridge(str(out_dir))
    assert fallback_calls == []
    assert source.saved is not None
    assert torch.equal(source.saved[0]["model.layers.0.weight"], fp32_truth)

    # Critic / value_model wires hf_weight_exporter_fn=None in production MegatronEngine.initialize.
    critic_engine = _build_initialized_engine(is_value_model=True)
    assert critic_engine.checkpoint_mananager.hf_weight_exporter_fn is None
    del critic_engine

    # Immediate deterministic refcount teardown with cyclic GC disabled (fails if bound method is passed!).
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        eng_ref = weakref.ref(engine)
        mgr_ref = weakref.ref(engine.checkpoint_mananager)
        del engine
        assert eng_ref() is None
        assert mgr_ref() is None
    finally:
        if was_enabled:
            gc.enable()

    # If checkpoint_manager outlives engine externally, dead WeakMethod cleanly falls back to bridge.save_hf_weights.
    engine2 = _build_initialized_engine(is_value_model=False)
    external_mgr = engine2.checkpoint_mananager
    del engine2
    external_mgr._save_model_as_hf_via_bridge(str(out_dir))
    assert fallback_calls == [(str(out_dir), True)]


def _writer_io_error_worker(rank: int, world_size: int, store_path: str, hf_dir: str) -> None:
    _install_fake_megatron_optimizer_modules()
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=3),
    )
    try:

        class _CollectiveStateSource:
            def save_generator(self, gen, _hf_ckpt_path, **_kwargs):
                if rank != 0:
                    for _ in gen:
                        pass
                    return
                for name, _tensor in gen:
                    if name == "shard0":
                        raise OSError("injected writer I/O error on shard0")

        state_mod = types.ModuleType("megatron.bridge.models.hf_pretrained.state")
        state_mod.SafeTensorsStateSource = _CollectiveStateSource
        sys.modules["megatron.bridge"] = types.ModuleType("megatron.bridge")
        sys.modules["megatron.bridge.models"] = types.ModuleType("megatron.bridge.models")
        sys.modules["megatron.bridge.models.hf_pretrained"] = types.ModuleType("megatron.bridge.models.hf_pretrained")
        sys.modules["megatron.bridge.models.hf_pretrained.state"] = state_mod

        save_fn = _load_save_model_as_hf_method()

        def _collective_exporter():
            for key in ("shard0", "shard1"):
                buf = torch.tensor([1.0], dtype=torch.float32)
                dist.all_reduce(buf)
                yield (key, buf)

        mgr = SimpleNamespace(
            peft_cls=None,
            rank=rank,
            model=[SimpleNamespace(config=SimpleNamespace())],
            bridge=SimpleNamespace(
                hf_pretrained=SimpleNamespace(state=SimpleNamespace(source=_CollectiveStateSource())),
                save_hf_weights=lambda *_a, **_k: None,
            ),
            checkpoint_config=SimpleNamespace(strict=True),
            hf_weight_exporter_fn=lambda: _collective_exporter,
        )
        expected_exc = OSError if rank == 0 else RuntimeError
        expected_match = "injected writer I/O error" if rank == 0 else "failed on writer rank"
        with pytest.raises(expected_exc, match=expected_match):
            save_fn(mgr, hf_dir)
    finally:
        dist.destroy_process_group()


def test_megatron_checkpoint_manager_drains_collectives_on_writer_io_error(tmp_path: Path):
    """Verify writer-rank save_generator I/O failure drains remaining collectives so non-writer ranks never hang."""
    hf_dir = tmp_path / "hf_err"
    hf_dir.mkdir()
    mp.spawn(
        _writer_io_error_worker,
        args=(2, str(tmp_path / "gloo_err_store"), str(hf_dir)),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("bridge_abi", ["0.5.1", "0.6.2"])
def test_bridge_051_and_062_abis_across_rollout_quantizer_and_hf_export(tmp_path: Path, monkeypatch, bridge_abi: str):
    """Test both modeled Megatron-Bridge task ABIs (7-field 0.5.1 and 9-field 0.6.2) across grouped & ungrouped
    exports on step-0 overlay + post-step FP32 master streaming for default unquantized rollout, quantized rollout,
    and HF export paths.
    """
    FakeSafeTensorsStateSource = _install_fake_bridge_state_modules(monkeypatch)
    save_fn = _load_save_model_as_hf_method()

    class _WiredCheckpointManager:
        _save_model_as_hf_via_bridge = save_fn

        def __init__(self, **kwargs):
            self.rank = 0
            self.__dict__.update(kwargs)

    Harness = _load_megatron_engine_export_harness(_WiredCheckpointManager)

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
    expt0_truth = torch.tensor([[0.093740, 0.093760], [0.187490, 0.187510]], dtype=torch.float32)
    expt1_truth = torch.tensor([[-0.046870, -0.046880], [0.374990, 0.375010]], dtype=torch.float32)
    grouped_truth = torch.stack([expt0_truth, expt1_truth], dim=0)
    dense_step1 = dense_truth + 1.0e-5
    expt0_step1 = expt0_truth - 1.0e-5
    expt1_step1 = expt1_truth + 2.0e-5
    grouped_step1 = torch.stack([expt0_step1, expt1_step1], dim=0)

    dense_param = torch.nn.Parameter(dense_truth.to(torch.bfloat16))
    expt0_param = torch.nn.Parameter(expt0_truth.to(torch.bfloat16))
    expt1_param = torch.nn.Parameter(expt1_truth.to(torch.bfloat16))
    frozen_buf = torch.nn.Parameter(torch.tensor([1.5, -2.5], dtype=torch.bfloat16), requires_grad=False)

    init_ckpt_dir = tmp_path / f"init_hf_{bridge_abi}"
    init_ckpt_dir.mkdir()
    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": dense_truth,
            "model.layers.0.mlp.experts.up_proj": grouped_truth,
        },
        str(init_ckpt_dir / "model.safetensors"),
    )

    opt = _FakeFloat16OptimizerWithFloat16Params(
        float16_groups=[[dense_param, expt0_param, expt1_param]],
        fp32_from_float16_groups=[
            [
                torch.nn.Parameter(dense_step1.clone()),
                torch.nn.Parameter(expt0_step1.clone()),
                torch.nn.Parameter(expt1_step1.clone()),
            ]
        ],
    )
    mapping = _FakeMapping(pp_size=2)
    hf_name_map = {
        "layers.0.attn.weight": "model.layers.0.self_attn.q_proj.weight",
        "layers.0.rope_buf": "model.layers.0.rotary_emb.inv_freq",
    }

    def _get_tasks(_module):
        return [
            make_task("attn.weight", "layers.0.attn.weight", mapping, dense_param),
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

    source = FakeSafeTensorsStateSource()
    quantizer_seen: list[dict[str, torch.Tensor]] = []

    def _quantizer(stream):
        captured = {k: v.clone() for k, v in stream}
        quantizer_seen.append(captured)
        return list(captured.items())

    bridge = SimpleNamespace(
        export_weight_dtype="bf16",
        hf_pretrained=SimpleNamespace(state=SimpleNamespace(source=source)),
        _get_model_instance=lambda model: model[0],
        get_conversion_tasks=_get_tasks,
        export_hf_weights=_export_hf_weights,
        save_hf_weights=lambda *_a, **_k: pytest.fail("Unexpected fallback to bridge.save_hf_weights"),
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
    eng._optimizer_has_fp32_state = False
    eng._fp32_overlay_hf_path = str(init_ckpt_dir)
    eng._build_tf_config = lambda: None
    eng._build_megatron_module = lambda: [SimpleNamespace(config=SimpleNamespace(mtp_disabled=False))]
    eng._maybe_enable_fused_kernels = lambda: None
    eng._build_optimizer = lambda: opt
    eng._build_lr_scheduler = lambda: SimpleNamespace()
    eng.to = lambda **_kw: None
    eng.initialize()

    # 1a. Default unquantized rollout (quantizer=None) at step 0: overlays exact FP32 source weights by default.
    eng._rollout_weight_quantizer = None
    unquant_step0_stream, peft_cfg = eng.get_per_tensor_param()
    unquant_step0 = dict(unquant_step0_stream)
    assert peft_cfg is None and len(unquant_step0) == 3
    assert unquant_step0["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float32
    assert torch.equal(unquant_step0["model.layers.0.self_attn.q_proj.weight"], dense_truth)
    assert unquant_step0["model.layers.0.mlp.experts.up_proj"].dtype == torch.float32
    assert torch.equal(unquant_step0["model.layers.0.mlp.experts.up_proj"], grouped_truth)
    assert unquant_step0["model.layers.0.rotary_emb.inv_freq"].dtype == torch.bfloat16

    # 1b. Quantized rollout + HF save at step 0 before optimizer.step(): overlays exact FP32 source weights.
    eng._rollout_weight_quantizer = _quantizer
    rollout_step0, peft_cfg = eng.get_per_tensor_param()
    assert peft_cfg is None and len(rollout_step0) == 3
    assert torch.equal(quantizer_seen[-1]["model.layers.0.self_attn.q_proj.weight"], dense_truth)
    assert torch.equal(quantizer_seen[-1]["model.layers.0.mlp.experts.up_proj"], grouped_truth)

    out_step0 = tmp_path / f"hf_step0_{bridge_abi}"
    out_step0.mkdir()
    eng.checkpoint_mananager._save_model_as_hf_via_bridge(str(out_step0))
    assert torch.equal(source.saved[0]["model.layers.0.self_attn.q_proj.weight"], dense_truth)
    assert torch.equal(source.saved[0]["model.layers.0.mlp.experts.up_proj"], grouped_truth)

    # 2. Post-step sync/save: streams updated FP32 master weights on default rollout, quantized rollout, and HF export.
    eng._optimizer_has_fp32_state = True
    eng._fp32_overlay_hf_path = None

    eng._rollout_weight_quantizer = None
    unquant_step1_stream, _ = eng.get_per_tensor_param()
    unquant_step1 = dict(unquant_step1_stream)
    assert unquant_step1["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float32
    assert torch.equal(unquant_step1["model.layers.0.self_attn.q_proj.weight"], dense_step1)
    assert unquant_step1["model.layers.0.mlp.experts.up_proj"].dtype == torch.float32
    assert torch.equal(unquant_step1["model.layers.0.mlp.experts.up_proj"], grouped_step1)
    assert unquant_step1["model.layers.0.rotary_emb.inv_freq"].dtype == torch.bfloat16

    eng._rollout_weight_quantizer = _quantizer
    eng.get_per_tensor_param()
    assert quantizer_seen[-1]["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float32
    assert torch.equal(quantizer_seen[-1]["model.layers.0.self_attn.q_proj.weight"], dense_step1)
    assert quantizer_seen[-1]["model.layers.0.mlp.experts.up_proj"].dtype == torch.float32
    assert torch.equal(quantizer_seen[-1]["model.layers.0.mlp.experts.up_proj"], grouped_step1)
    assert quantizer_seen[-1]["model.layers.0.rotary_emb.inv_freq"].dtype == torch.bfloat16

    out_step1 = tmp_path / f"hf_step1_{bridge_abi}"
    out_step1.mkdir()
    eng.checkpoint_mananager._save_model_as_hf_via_bridge(str(out_step1))
    assert source.saved[0]["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float32
    assert torch.equal(source.saved[0]["model.layers.0.self_attn.q_proj.weight"], dense_step1)
    assert source.saved[0]["model.layers.0.mlp.experts.up_proj"].dtype == torch.float32
    assert torch.equal(source.saved[0]["model.layers.0.mlp.experts.up_proj"], grouped_step1)
    assert source.saved[0]["model.layers.0.rotary_emb.inv_freq"].dtype == torch.bfloat16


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
    for use_dist_ckpt, expected_overlay in ((False, "/tmp/base_hf_ckpt"), (True, None)):
        engine_cfg = SimpleNamespace(
            use_mbridge=True,
            seed=42,
            param_offload=False,
            optimizer_offload=False,
            qat=None,
            override_transformer_config={},
            use_dist_checkpointing=use_dist_ckpt,
        )
        inst = InitHarness(model_cfg, engine_cfg, SimpleNamespace(), SimpleNamespace())
        assert inst._fp32_overlay_hf_path == expected_overlay
