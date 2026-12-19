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

"""CPU tests for :func:`split_fused_expert_tensor`.

The host-swap / TND engines stream packed expert tensors to vLLM per expert, so
the key layout and the gate/up split decide whether the live weight sync lands
on the right rollout parameters. Pure tensor logic, no accelerator needed.
"""

import torch

from verl.workers.engine.fsdp.utils.fsdp_utils import split_fused_expert_tensor


def _packed(num_experts=2, hidden=4, inter=3):
    return torch.arange(num_experts * hidden * inter, dtype=torch.float32).reshape(num_experts, hidden, inter)


def test_mlp_gate_up_splits_into_gate_and_up_per_expert():
    tensor = _packed()
    entries = split_fused_expert_tensor("model.layers.0.mlp.experts.gate_up_proj", tensor)

    assert entries is not None
    assert [name for name, _ in entries] == [
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.1.gate_proj.weight",
        "model.layers.0.mlp.experts.1.up_proj.weight",
    ]
    gate, up = tensor.chunk(2, dim=1)
    assert torch.equal(entries[0][1], gate[0].contiguous())
    assert torch.equal(entries[1][1], up[0].contiguous())
    assert torch.equal(entries[3][1], up[1].contiguous())


def test_mlp_down_proj_per_expert():
    tensor = _packed()
    entries = split_fused_expert_tensor("model.layers.1.mlp.experts.down_proj", tensor)

    assert entries is not None
    assert [name for name, _ in entries] == [
        "model.layers.1.mlp.experts.0.down_proj.weight",
        "model.layers.1.mlp.experts.1.down_proj.weight",
    ]
    assert torch.equal(entries[1][1], tensor[1].contiguous())


def test_dsv41_layout_maps_the_pack_onto_w1_w3_w2():
    tensor = _packed()
    names = [
        name
        for name, _ in split_fused_expert_tensor("model.layers.0.ffn.experts.gate_up_proj", tensor, dsv41_layout=True)
    ]
    assert names == [
        "model.layers.0.ffn.experts.0.w1.weight",
        "model.layers.0.ffn.experts.0.w3.weight",
        "model.layers.0.ffn.experts.1.w1.weight",
        "model.layers.0.ffn.experts.1.w3.weight",
    ]
    down = split_fused_expert_tensor("model.layers.0.ffn.experts.down_proj", tensor, dsv41_layout=True)
    assert [name for name, _ in down] == [
        "model.layers.0.ffn.experts.0.w2.weight",
        "model.layers.0.ffn.experts.1.w2.weight",
    ]


def test_dsv41_layout_is_opt_in():
    assert split_fused_expert_tensor("model.layers.0.ffn.experts.gate_up_proj", _packed()) is None


def test_first_expert_id_keeps_the_global_numbering():
    entries = split_fused_expert_tensor("model.layers.0.mlp.experts.down_proj", _packed(), first_expert_id=8)
    assert [name for name, _ in entries] == [
        "model.layers.0.mlp.experts.8.down_proj.weight",
        "model.layers.0.mlp.experts.9.down_proj.weight",
    ]


def test_non_packed_tensors_are_left_to_the_caller():
    assert split_fused_expert_tensor("model.layers.0.mlp.experts.down_proj", torch.zeros(4, 4)) is None
    assert split_fused_expert_tensor("model.layers.0.self_attn.q_proj.weight", _packed()) is None
