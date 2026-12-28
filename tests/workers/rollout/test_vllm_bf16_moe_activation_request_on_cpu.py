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

from verl.workers.rollout.vllm.patch.quant_patch import request_bf16_moe_activations

REQUEST = {"quantization_config": {"moe": {"activation": None}}}
VLLM_036_ROCM_BUILD = "0.36.0rc1.dev63+g0ee82a2db.d20261226.rocm103"


@pytest.mark.parametrize("vllm_version", ["0.36.0rc0", "0.36.0", VLLM_036_ROCM_BUILD])
@pytest.mark.parametrize("engine_kwargs", [{}, {"moe_backend": "auto"}])
def test_bf16_moe_activation_is_requested_from_vllm(engine_kwargs, vllm_version):
    requested = dict(engine_kwargs)
    request_bf16_moe_activations("bf16", requested, Version(vllm_version))
    assert requested == {**engine_kwargs, **REQUEST}


# a source build of v0.34.0 reports 0.34.1.dev0+g<sha>
@pytest.mark.parametrize("vllm_version", ["0.34.0", "0.34.1.dev0+g62d4bc3c7", "0.35.0"])
@pytest.mark.parametrize("engine_kwargs", [{}, {"moe_backend": "auto"}, REQUEST])
def test_vllm_that_ignores_the_request_is_refused(engine_kwargs, vllm_version):
    with pytest.raises(ValueError, match="needs vLLM 0.36.0rc0 or later"):
        request_bf16_moe_activations("bf16", dict(engine_kwargs), Version(vllm_version))


@pytest.mark.parametrize("vllm_version", ["0.35.0", "0.36.0"])
@pytest.mark.parametrize("moe_activation", [None, "nvfp4_per_token"])
def test_other_moe_activations_send_no_request(moe_activation, vllm_version):
    engine_kwargs = {"moe_backend": "deep_gemm"}
    request_bf16_moe_activations(moe_activation, engine_kwargs, Version(vllm_version))
    assert engine_kwargs == {"moe_backend": "deep_gemm"}


@pytest.mark.parametrize("key", ["quantization_config", "quantization-config"])
def test_user_quantization_config_is_kept(key):
    engine_kwargs = {key: '{"moe": {"activation": "mxfp8"}}'}
    request_bf16_moe_activations("bf16", engine_kwargs, Version("0.36.0"))
    assert engine_kwargs == {key: '{"moe": {"activation": "mxfp8"}}'}
