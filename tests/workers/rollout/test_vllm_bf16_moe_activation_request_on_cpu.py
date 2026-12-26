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

import pytest
from packaging.version import Version

from verl.workers.rollout.vllm.patch import quant_patch
from verl.workers.rollout.vllm.patch.quant_patch import request_bf16_moe_activations

REQUEST = {"quantization_config": {"moe": {"activation": None}}}
VLLM_036_ROCM_BUILD = "0.36.0rc1.dev63+g0ee82a2db.d20261226.rocm103"


@pytest.fixture(autouse=True)
def rollout_gpu(monkeypatch):
    """Sets the CUDA capability verl reads from vLLM, so that no test here needs vLLM; off CUDA by default."""

    def set_capability(capability):
        monkeypatch.setattr(quant_patch, "_cuda_capability", lambda: capability)

    monkeypatch.delenv("VLLM_B12X_MOE_FP4_FORCE_A16", raising=False)
    set_capability(None)
    return set_capability


@pytest.mark.parametrize("vllm_version", ["0.34.1rc0", "0.35.0", "0.36.0rc0", VLLM_036_ROCM_BUILD])
def test_bf16_moe_activation_is_requested_from_vllm(vllm_version):
    engine_kwargs = {}
    request_bf16_moe_activations("bf16", engine_kwargs, Version(vllm_version))
    assert engine_kwargs == REQUEST


# a source build of v0.34.0 reports 0.34.1.dev0+g<sha>
@pytest.mark.parametrize("vllm_version", ["0.34.0", "0.34.1.dev0+g62d4bc3c7"])
def test_vllm_034_gets_no_request(vllm_version):
    engine_kwargs = {}
    request_bf16_moe_activations("bf16", engine_kwargs, Version(vllm_version))
    assert engine_kwargs == {}


@pytest.mark.parametrize("vllm_version", ["0.35.0", "0.36.0"])
@pytest.mark.parametrize("moe_activation", [None, "nvfp4_per_token"])
def test_other_moe_activations_send_no_request(rollout_gpu, moe_activation, vllm_version):
    rollout_gpu(100)
    engine_kwargs = {"moe_backend": "deep_gemm"}
    request_bf16_moe_activations(moe_activation, engine_kwargs, Version(vllm_version))
    assert engine_kwargs == {"moe_backend": "deep_gemm"}


@pytest.mark.parametrize("key", ["quantization_config", "quantization-config"])
def test_user_quantization_config_is_kept(key):
    engine_kwargs = {key: '{"moe": {"activation": "mxfp8"}}'}
    request_bf16_moe_activations("bf16", engine_kwargs, Version("0.36.0"))
    assert engine_kwargs == {key: '{"moe": {"activation": "mxfp8"}}'}


@pytest.mark.parametrize("vllm_version", ["0.34.0", "0.34.1rc0", "0.35.0"])
@pytest.mark.parametrize(
    ("capability", "engine_kwargs"),
    [
        (100, {"moe_backend": "deep_gemm"}),  # FP8 inputs
        (120, {"moe_backend": "deep_gemm"}),
        (120, {"moe-backend": "deep-gemm"}),
        (120, {"moe_backend": "b12x"}),  # MXFP8 inputs
        (100, {}),  # MXFP4 inputs
        (110, {"moe_backend": "marlin"}),
        (103, {"moe_backend": "auto", "quantization_config": {"moe": {"activation": None}}}),
    ],
)
def test_vllm_that_quantizes_the_inputs_is_refused(rollout_gpu, capability, engine_kwargs, vllm_version):
    rollout_gpu(capability)
    with pytest.raises(ValueError, match="vLLM 0.36.0rc0 or later"):
        request_bf16_moe_activations("bf16", engine_kwargs, Version(vllm_version))


@pytest.mark.parametrize(
    ("capability", "moe_backend"),
    [
        (89, "auto"),  # Marlin: BF16 inputs
        (90, "marlin"),
        (120, "auto"),
        (90, "deep_gemm"),  # no such kernel on this GPU: vLLM raises
        (110, "deep_gemm"),
        (100, "b12x"),
        (None, "auto"),  # ROCm
    ],
)
def test_vllm_035_that_keeps_bf16_or_raises_is_not_refused(rollout_gpu, capability, moe_backend):
    rollout_gpu(capability)
    engine_kwargs = {"moe_backend": moe_backend}
    request_bf16_moe_activations("bf16", engine_kwargs, Version("0.35.0"))
    assert engine_kwargs == {"moe_backend": moe_backend, **REQUEST}


def test_b12x_forced_to_bf16_is_not_refused(rollout_gpu, monkeypatch):
    rollout_gpu(120)
    monkeypatch.setenv("VLLM_B12X_MOE_FP4_FORCE_A16", "1")
    engine_kwargs = {"moe_backend": "b12x"}
    request_bf16_moe_activations("bf16", engine_kwargs, Version("0.35.0"))
    assert engine_kwargs == {"moe_backend": "b12x", **REQUEST}


@pytest.mark.parametrize("vllm_version", ["0.36.0rc0", "0.36.0", VLLM_036_ROCM_BUILD])
@pytest.mark.parametrize("moe_backend", ["auto", "deep_gemm"])
def test_vllm_that_reads_the_request_is_not_refused(rollout_gpu, moe_backend, vllm_version):
    rollout_gpu(100)
    engine_kwargs = {"moe_backend": moe_backend}
    request_bf16_moe_activations("bf16", engine_kwargs, Version(vllm_version))
    assert engine_kwargs == {"moe_backend": moe_backend, **REQUEST}
