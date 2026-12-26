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

"""CPU checks for vLLM-Ascend MXFP8 dispatch and scale padding."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from verl.utils.distributed import device
from verl.workers.config.rollout import RolloutQuantizationConfig
from verl.workers.qat import compressed_tensors as ct
from verl.workers.qat.kernel import fp8


@pytest.fixture
def exporter(monkeypatch):
    # CPU CI has no compressed-tensors. Supply an already resolved MXFP8 scheme.
    scheme = SimpleNamespace(targets=["Linear"], weights=SimpleNamespace(group_size=32), input_activations=None)
    model = SimpleNamespace(hf_config=SimpleNamespace(quantization_config={"quant_method": "compressed-tensors"}))
    monkeypatch.setattr(device, "is_npu_available", True)
    monkeypatch.setattr(ct, "_group_schemes", lambda _: [scheme])
    monkeypatch.setattr(ct, "_check_required_activations", lambda *_: None)
    monkeypatch.setattr(ct, "is_all_mxfp8_config", lambda _: True)
    monkeypatch.setattr(ct, "_preset_of", lambda _: ("MXFP8", None))

    def build(**options):
        quantization = RolloutQuantizationConfig(kernel_options=options)
        assert not quantization.enabled  # Kernel options alone must not override the native recipe.
        rollout = SimpleNamespace(name="vllm", quantization=quantization)
        return ct.dispatch_rollout_weight_quantizer(model_config=model, rollout_config=rollout)

    return build


@pytest.mark.parametrize("options", [{}, {"impl_backend": "cann"}, {"impl_backend": "cann", "scale_alg": 1}])
def test_mxfp8_odd_scale_groups(monkeypatch, exporter, options):
    """K=96 needs three scales per row, even when the backend returns two pairs."""
    export = exporter(**options)
    data = torch.arange(192, dtype=torch.uint8).reshape(2, 96).view(torch.float8_e4m3fn)
    scales = torch.tensor([[1, 2, 3, 255], [4, 5, 6, 255]], dtype=torch.uint8)
    tilelang = Mock(return_value=(data, scales[:, :3].contiguous().view(torch.float8_e8m0fnu)))
    cann = Mock(return_value=(data, scales.reshape(2, 2, 2).view(torch.float8_e8m0fnu)))
    monkeypatch.setattr(fp8, "fp8_quant", tilelang)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_dynamic_mx_quant=cann))
    x = SimpleNamespace(ndim=2, device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, size=lambda dim: 96)
    x.contiguous = lambda: x
    prefix = "model.layers.0.self_attn.q_proj"
    out = dict(export([(f"{prefix}.weight", x)]))
    if options.get("impl_backend") == "cann":
        cann.assert_called_once_with(
            x, axis=-1, dst_type=torch.float8_e4m3fn, block_size=32, scale_alg=options.get("scale_alg", 0)
        )
        tilelang.assert_not_called()
    else:
        tilelang.assert_called_once_with(x, (1, 32), scale_dtype=torch.float8_e8m0fnu, scale_fmt="e8m0")
        cann.assert_not_called()
    assert torch.equal(out[f"{prefix}.weight"].view(torch.uint8), data.view(torch.uint8))
    scale = out[f"{prefix}.weight_scale"]
    assert scale.is_contiguous() and scale.dtype == torch.uint8
    assert torch.equal(scale, scales[:, :3])


def test_kernel_options_only_apply_to_ascend_vllm_mxfp8(monkeypatch, exporter):
    with pytest.raises(ValueError, match="impl_backend"):
        exporter(impl_backend="unknown")
    with pytest.raises(ValueError, match="scale_alg"):
        exporter(impl_backend="cann", scale_alg=2)
    monkeypatch.setattr(device, "is_npu_available", False)
    assert type(exporter(impl_backend="cann")) is ct.CompressedTensorsWeightQuantizer
    monkeypatch.setattr(device, "is_npu_available", True)
    monkeypatch.setattr(ct, "is_all_mxfp8_config", lambda _: False)
    assert type(exporter(impl_backend="cann")) is ct.CompressedTensorsWeightQuantizer
