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
"""Regression coverage for FP8 checkpoint loading and columnwise cache lifetime."""

import pytest
import torch

from verl.workers.engine.megatron.utils.megatron_utils import (
    _clear_fp8_param_columnwise,
    preserve_fp8_param_init_on_load,
)


@pytest.fixture
def block_weight():
    te = pytest.importorskip("transformer_engine.pytorch")
    if not te.is_fp8_block_scaling_available():
        pytest.skip("requires TE blockwise FP8 support")
    from transformer_engine_torch import DType

    def make(dim):
        layer = torch.nn.Module()
        quantizer = te.Float8BlockQuantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True, block_scaling_dim=dim)
        source = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
        layer.weight = torch.nn.Parameter(quantizer(source))
        return layer

    return make


def test_checkpoint_initializes_fp8_master(block_weight):
    from transformer_engine.pytorch.module.base import _attach_high_precision_init_val

    layer = block_weight(2)
    weight = layer.weight
    _attach_high_precision_init_val(weight, torch.zeros_like(weight.dequantize(), device="cpu"))
    checkpoint = torch.randn_like(weight.dequantize())
    with torch.no_grad(), preserve_fp8_param_init_on_load([layer, layer]):
        weight.copy_(checkpoint)
    assert "copy_" not in vars(weight)
    assert torch.equal(weight.get_high_precision_init_val(), checkpoint.cpu())
    assert not torch.equal(weight.dequantize(), checkpoint)

    with pytest.raises(RuntimeError, match="load failed"), preserve_fp8_param_init_on_load([layer]):
        raise RuntimeError("load failed")
    assert "copy_" not in vars(weight)


@pytest.mark.parametrize("dim", [1, 2])
def test_columnwise_data_survives_offload_roundtrip(block_weight, dim):
    layer = block_weight(dim)
    weight = layer.weight
    data = weight._columnwise_data.clone()
    scales = weight._columnwise_scale_inv.clone()
    _clear_fp8_param_columnwise(layer)
    if dim == 2:
        assert weight._columnwise_data is None
        assert weight._columnwise_scale_inv is None
    weight.update_usage(columnwise_usage=True)
    assert torch.equal(weight._columnwise_data, data)
    assert torch.equal(weight._columnwise_scale_inv, scales)
