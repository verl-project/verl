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

"""Unit tests for SGLang quantization backend defaults across accelerator platforms."""

import torch

from verl.workers.rollout.sglang.utils import quant_utils

FP8_CONFIG = {"quant_method": "fp8", "weight_block_size": [128, 128]}


def _mock_nvidia(monkeypatch):
    monkeypatch.setattr(quant_utils, "is_torch_npu_available", lambda **_: False)
    monkeypatch.setattr(torch.version, "hip", None)


def test_nvidia_defaults_to_deep_gemm(monkeypatch):
    _mock_nvidia(monkeypatch)
    engine_kwargs = {}
    quant_utils.set_default_sglang_quantization_backends(FP8_CONFIG, engine_kwargs)
    assert engine_kwargs == {"fp8_gemm_runner_backend": "deep_gemm", "moe_runner_backend": "deep_gemm"}


def test_nvidia_preserves_explicit_backends(monkeypatch):
    _mock_nvidia(monkeypatch)
    engine_kwargs = {"fp8_gemm_runner_backend": "triton", "moe_runner_backend": "cutlass"}
    quant_utils.set_default_sglang_quantization_backends(FP8_CONFIG, engine_kwargs)
    assert engine_kwargs == {"fp8_gemm_runner_backend": "triton", "moe_runner_backend": "cutlass"}


def test_npu_does_not_select_deep_gemm(monkeypatch):
    _mock_nvidia(monkeypatch)
    monkeypatch.setattr(quant_utils, "is_torch_npu_available", lambda **_: True)
    engine_kwargs = {}
    quant_utils.set_default_sglang_quantization_backends(FP8_CONFIG, engine_kwargs)
    assert engine_kwargs == {}

    # Explicit user backends also survive untouched on NPU.
    explicit = {"fp8_gemm_runner_backend": "ascend"}
    quant_utils.set_default_sglang_quantization_backends(FP8_CONFIG, explicit)
    assert explicit == {"fp8_gemm_runner_backend": "ascend"}


def test_rocm_does_not_select_deep_gemm(monkeypatch):
    _mock_nvidia(monkeypatch)
    monkeypatch.setattr(torch.version, "hip", "6.2.0")
    engine_kwargs = {}
    quant_utils.set_default_sglang_quantization_backends(FP8_CONFIG, engine_kwargs)
    assert engine_kwargs == {}


def test_none_and_nvfp4_configs_keep_backends_unset(monkeypatch):
    _mock_nvidia(monkeypatch)
    engine_kwargs = {}
    quant_utils.set_default_sglang_quantization_backends(None, engine_kwargs)
    assert engine_kwargs == {}

    engine_kwargs = {}
    quant_utils.set_default_sglang_quantization_backends({"quant_method": "nvfp4"}, engine_kwargs)
    assert engine_kwargs == {}
