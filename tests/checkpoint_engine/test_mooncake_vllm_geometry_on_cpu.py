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

from __future__ import annotations

from types import SimpleNamespace

import torch

from verl.checkpoint_engine.mooncake_sparse_reshard.vllm_geometry import build_target_views


class ColumnParallelLinear(torch.nn.Module):
    def __init__(self, tp_rank: int, tp_size: int):
        super().__init__()
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.input_size_per_partition = 8
        self.output_size_per_partition = 4
        self.weight = torch.nn.Parameter(torch.empty(4, 8))
        self.weight.input_dim = 1
        self.weight.output_dim = 0


class ColumnParallelSubclass(ColumnParallelLinear):
    """Stand in for a vLLM column-parallel subclass with its own class name."""


class RowParallelLinear(torch.nn.Module):
    def __init__(self, tp_rank: int, tp_size: int):
        super().__init__()
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.input_size_per_partition = 4
        self.output_size_per_partition = 8
        self.weight = torch.nn.Parameter(torch.empty(8, 4))
        self.weight.input_dim = 1
        self.weight.output_dim = 0


class QKVParallelLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.tp_rank = 1
        self.tp_size = 2
        self.head_size = 2
        self.num_heads = 2
        self.total_num_heads = 4
        self.num_kv_heads = 1
        self.total_num_kv_heads = 2
        self.weight = torch.nn.Parameter(torch.empty(8, 8))


class FusedMoE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.tp_rank = 1
        self.tp_size = 2
        self.global_num_experts = 2
        self.w13_weight = torch.nn.Parameter(torch.empty(1, 4, 4))
        self.w2_weight = torch.nn.Parameter(torch.empty(1, 4, 2))

    @staticmethod
    def _map_global_expert_id_to_local_expert_id(global_id):
        return 0 if global_id == 1 else -1


class RoutedExperts(FusedMoE):
    pass


class DenseModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.column = ColumnParallelLinear(tp_rank=1, tp_size=2)
        self.row = RowParallelLinear(tp_rank=1, tp_size=2)
        self.attn = torch.nn.Module()
        self.attn.qkv_proj = QKVParallelLinear()


class MoEModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.model.layers[0].mlp = torch.nn.Module()
        self.model.layers[0].mlp.experts = FusedMoE()


class ValueHeadModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = torch.nn.Module()
        projection = QKVParallelLinear()
        projection.v_head_size = 4
        projection.weight = torch.nn.Parameter(torch.empty(10, 8))
        self.attn.qkv_proj = projection


class NestedRoutedExpertsModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.model.layers[0].mlp = torch.nn.Module()
        self.model.layers[0].mlp.experts = torch.nn.Module()
        self.model.layers[0].mlp.experts.routed_experts = RoutedExperts()


class TensorParallelExpertsModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        experts = RoutedExperts()
        experts.tp_rank = 0
        experts.tp_size = 1
        experts.moe_config = SimpleNamespace(moe_parallel_config=SimpleNamespace(tp_rank=1, tp_size=2))
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.model.layers[0].mlp = torch.nn.Module()
        self.model.layers[0].mlp.experts = experts


class ColumnSubclassModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.column = ColumnParallelSubclass(tp_rank=1, tp_size=2)


def test_live_dense_tp_geometry_uses_module_shard_attributes():
    views = build_target_views(DenseModel())

    assert views["column.weight"].global_offset == (4, 0)
    assert views["column.weight"].global_shape == (8, 8)
    assert views["row.weight"].global_offset == (0, 4)
    assert views["row.weight"].global_shape == (8, 8)


def test_column_parallel_subclass_still_shards_the_output_axis():
    views = build_target_views(ColumnSubclassModel())

    assert views["column.weight"].global_offset == (4, 0)
    assert views["column.weight"].global_shape == (8, 8)


def test_live_qkv_geometry_splits_fused_storage_into_canonical_names():
    views = build_target_views(DenseModel())

    assert views["attn.q_proj.weight"].global_offset == (4, 0)
    assert views["attn.q_proj.weight"].global_shape == (8, 8)
    assert views["attn.k_proj.weight"].global_offset == (2, 0)
    assert views["attn.v_proj.weight"].global_offset == (2, 0)
    assert views["attn.q_proj.weight"].physical is views["attn.k_proj.weight"].physical


def test_live_qkv_geometry_uses_distinct_value_head_size():
    views = build_target_views(ValueHeadModel())

    assert views["attn.k_proj.weight"].global_offset == (2, 0)
    assert views["attn.k_proj.weight"].global_shape == (4, 8)
    assert views["attn.v_proj.weight"].global_offset == (4, 0)
    assert views["attn.v_proj.weight"].global_shape == (8, 8)


def test_live_moe_geometry_uses_ep_owner_and_tp_slices():
    views = build_target_views(MoEModel())
    prefix = "model.layers.0.mlp.experts.1"

    assert set(views) == {
        f"{prefix}.gate_proj.weight",
        f"{prefix}.up_proj.weight",
        f"{prefix}.down_proj.weight",
    }
    assert views[f"{prefix}.gate_proj.weight"].global_offset == (2, 0)
    assert views[f"{prefix}.gate_proj.weight"].global_shape == (4, 4)
    assert views[f"{prefix}.down_proj.weight"].global_offset == (0, 2)
    assert views[f"{prefix}.down_proj.weight"].global_shape == (4, 4)


def test_routed_experts_without_ep_use_moe_parallel_tp():
    views = build_target_views(TensorParallelExpertsModel())
    gate = views["model.layers.0.mlp.experts.1.gate_proj.weight"]

    assert gate.global_offset == (2, 0)
    assert gate.global_shape == (4, 4)


def test_nested_routed_experts_keep_the_enclosing_experts_prefix():
    views = build_target_views(NestedRoutedExpertsModel())
    prefix = "model.layers.0.mlp.experts.1"

    assert set(views) == {
        f"{prefix}.gate_proj.weight",
        f"{prefix}.up_proj.weight",
        f"{prefix}.down_proj.weight",
    }
