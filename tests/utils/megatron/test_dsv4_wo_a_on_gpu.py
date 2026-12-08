# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Verify the DeepSeek-V4 wo_a einsum fallback against the Bridge export path."""

from types import SimpleNamespace

import pytest
import torch

from verl.workers.engine.megatron.utils.megatron_utils import apply_model_precision_patches


def patch_attention(module, *, fp8=True, model_type="deepseek_v4"):
    hf_config = SimpleNamespace(
        model_type=model_type,
        quantization_config=dict(quant_method="fp8", scale_fmt="ue8m0", weight_block_size=[128, 128]),
    )
    apply_model_precision_patches([module], hf_config, {"fp8": "e4m3" if fp8 else None})


def attention(use_te=False, device="cpu"):
    module = torch.nn.Module()
    module._uses_te_batched_linear = use_te
    module.o_local_groups = 2
    module.config = SimpleNamespace(o_lora_rank=128)
    module.linear_o_group_proj = torch.nn.Parameter(torch.randn(256, 256, device=device, dtype=torch.bfloat16))
    return module


@pytest.mark.parametrize(
    "model_type,fp8,use_te", [("deepseek_v4", False, False), ("deepseek_v4", True, True), ("llama", True, False)]
)
def test_skip_other_model_bf16_or_te_forward(model_type, fp8, use_te):
    module = attention(use_te)
    patch_attention(module, fp8=fp8, model_type=model_type)
    assert "_apply_linear_o_group_proj" not in vars(module)


def test_grouped_projection_matches_bridge_and_passes_weight_gradients():
    from megatron.bridge.models.conversion.quantization_utils import (
        dequantize_fp8_e4m3fn_with_scale,
        quantize_fp8_e4m3fn_like_scale,
    )

    module = attention(device="cuda")
    weight = module.linear_o_group_proj
    with torch.no_grad():
        weight[:128, 128:].mul_(0.03125)
    source_scale = torch.empty((2, 2), device="cuda", dtype=torch.float8_e8m0fnu)
    quantized, scales = quantize_fp8_e4m3fn_like_scale(weight.detach(), source_scale)
    exported = dequantize_fp8_e4m3fn_with_scale(quantized, scales)
    assert not torch.equal(weight, exported)
    exported.requires_grad_(True)
    x = torch.randn(4, 2, 256, device="cuda", dtype=weight.dtype, requires_grad=True)
    reference_x = x.detach().requires_grad_(True)
    expected = torch.einsum("...gd,grd->...gr", reference_x, exported.reshape(2, 128, 256))
    patch_attention(module)
    actual = module._apply_linear_o_group_proj(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(weight.grad, exported.grad, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, reference_x.grad, rtol=0, atol=0)
