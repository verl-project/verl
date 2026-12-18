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
from verl.workers.rollout.vllm.utils.vllm_utils import build_cli_args_from_config

VLLM_MAIN = Version("0.35.0rc1.dev309")


@pytest.mark.parametrize("vllm_version", ["0.34.1rc0", "0.35.0rc1.dev309"])
def test_bf16_moe_activation_is_requested_from_vllm(vllm_version):
    engine_kwargs = {}
    request_bf16_moe_activations("bf16", engine_kwargs, Version(vllm_version))
    assert engine_kwargs == {"quantization_config": {"moe": {"activation": None}}}
    assert build_cli_args_from_config(engine_kwargs) == ["--quantization_config", '{"moe": {"activation": null}}']


# a source build of v0.34.0 reports 0.34.1.dev0+g<sha>
@pytest.mark.parametrize("vllm_version", ["0.34.0", "0.34.1.dev0+g62d4bc3c7"])
def test_vllm_034_gets_no_request(vllm_version):
    engine_kwargs = {}
    request_bf16_moe_activations("bf16", engine_kwargs, Version(vllm_version))
    assert engine_kwargs == {}


@pytest.mark.parametrize("moe_activation", [None, "nvfp4_per_token"])
def test_other_moe_activations_send_no_request(moe_activation):
    engine_kwargs = {}
    request_bf16_moe_activations(moe_activation, engine_kwargs, VLLM_MAIN)
    assert engine_kwargs == {}


@pytest.mark.parametrize("key", ["quantization_config", "quantization-config"])
def test_user_quantization_config_is_kept(key):
    engine_kwargs = {key: '{"moe": {"activation": "mxfp8"}}'}
    request_bf16_moe_activations("bf16", engine_kwargs, VLLM_MAIN)
    assert engine_kwargs == {key: '{"moe": {"activation": "mxfp8"}}'}
