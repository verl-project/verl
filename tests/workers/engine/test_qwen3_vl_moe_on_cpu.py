# Copyright 2026 Individual Contributor: Rio Yu
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F
from transformers.activations import ACT2FN


@pytest.mark.parametrize(
    ("activation", "input_dtype", "weight_dtype", "index_dtype", "routed"),
    [
        ("silu", torch.bfloat16, torch.bfloat16, torch.int64, True),
        ("silu", torch.float16, torch.float16, torch.int64, True),
        ("silu", torch.bfloat16, torch.bfloat16, torch.int32, False),
        ("gelu", torch.bfloat16, torch.bfloat16, torch.int64, False),
        ("silu", torch.float32, torch.float32, torch.int64, False),
        ("silu", torch.float32, torch.bfloat16, torch.int64, False),
    ],
)
def test_qwen3_vl_expert_eval(monkeypatch, activation, input_dtype, weight_dtype, index_dtype, routed):
    """Eval must preserve the dense result and only route compatible SiLU inputs."""
    rows = []

    def permute(x, indices):
        order = indices.flatten().argsort()
        return x[order // indices.size(1)], order

    def grouped_mm(inputs, weights, *, group_list, **kwargs):
        x, weight = inputs[0], weights[0]
        rows.append(x.size(0))
        groups = x.split(group_list.int().tolist())
        return [torch.cat([tokens @ w for tokens, w in zip(groups, weight, strict=True)])]

    def unpermute(x, order, probs):
        return (x[order.argsort()].view(*probs.shape, -1) * probs.unsqueeze(-1)).sum(1)

    ops = SimpleNamespace(
        __spec__=importlib.util.spec_from_loader("torch_npu", loader=None),
        npu_moe_token_permute=permute,
        npu_grouped_matmul=grouped_mm,
        npu_swiglu=lambda x, dim: F.silu(x.chunk(2, dim)[0]) * x.chunk(2, dim)[1],
        npu_moe_token_unpermute=unpermute,
    )
    monkeypatch.setitem(sys.modules, "torch_npu", ops)
    # CPU histc does not accept integer indices.
    histc = torch.histc
    monkeypatch.setattr(torch, "histc", lambda indices, **kw: histc(indices.float(), **kw))
    path = Path(__file__).parents[3] / "verl/workers/engine/fsdp/models/npu_patch.py"
    experts = runpy.run_path(str(path))["NPUQwen3VLMoeTextExperts"]
    config = SimpleNamespace(num_experts=4, hidden_size=8, moe_intermediate_size=6, hidden_act=activation)
    layer = experts(config).to(weight_dtype).eval()
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(2, 2, 8, generator=generator).to(input_dtype)
    indices = torch.tensor([[2, 0], [0, 3], [3, 2], [0, 2]])
    weights = torch.zeros(4, 4).scatter_(1, indices, torch.tensor([[0.75, 0.25]]).expand(4, 2)).to(weight_dtype)

    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=input_dtype != weight_dtype):
        for param in layer.parameters():
            param.normal_(std=0.2, generator=generator)
        actual = layer(x, weights, indices.to(index_dtype))
        gate, up = (x.flatten(0, 1) @ layer.gate_up_proj).chunk(2, dim=-1)
        projected = (ACT2FN[activation](gate) * up) @ layer.down_proj
        expected = (projected * weights.T.unsqueeze(-1)).sum(0).view_as(x)

    torch.testing.assert_close(actual, expected)
    if routed:
        assert rows == [indices.numel(), indices.numel()]
    else:
        assert rows == []
