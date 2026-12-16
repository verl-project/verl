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
"""``fp8`` / ``mxfp8`` QAT needs a rollout that quantizes every linear layer.

Those modes fake-quantize all linear GEMMs in training. A partial rollout config
(``linear: null`` or ``moe: null``) serves the rest in BF16, so the startup check
must reject it instead of training those layers against a model the rollout does not run.
"""

import importlib.util
from types import SimpleNamespace

import pytest
from transformers import Qwen3Config, Qwen3MoeConfig

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("compressed_tensors") is None, reason="compressed-tensors is not installed"
)


def _dispatch(hf_config, qat_mode, linear, moe, rollout_name="vllm"):
    from verl.workers.qat.compressed_tensors import dispatch_rollout_weight_quantizer

    rollout = SimpleNamespace(
        name=rollout_name,
        quantization=SimpleNamespace(linear=linear, moe=moe, moe_activation=None, ignore=[], config_file=None),
    )
    return dispatch_rollout_weight_quantizer(
        model_config=SimpleNamespace(hf_config=hf_config, local_path="unused"),
        rollout_config=rollout,
        qat_config=SimpleNamespace(enable=True, mode=qat_mode),
    )


@pytest.mark.parametrize(
    ("qat_mode", "linear", "moe", "in_bf16"),
    [
        ("fp8", None, "FP8_BLOCK", "dense linear layers"),
        ("fp8", "FP8_BLOCK", None, "routed experts"),
        ("mxfp8", None, "MXFP8", "dense linear layers"),
        ("mxfp8", "MXFP8", None, "routed experts"),
    ],
)
def test_partial_rollout_is_rejected_for_all_linear_qat(qat_mode, linear, moe, in_bf16):
    with pytest.raises(ValueError, match=f"keeps the {in_bf16} in BF16"):
        _dispatch(Qwen3MoeConfig(), qat_mode, linear, moe)


@pytest.mark.parametrize(("qat_mode", "preset"), [("fp8", "FP8_BLOCK"), ("mxfp8", "MXFP8")])
def test_full_rollout_passes(qat_mode, preset):
    assert _dispatch(Qwen3MoeConfig(), qat_mode, preset, preset) is not None


def test_dense_model_needs_no_moe_preset():
    assert _dispatch(Qwen3Config(), "fp8", "FP8_BLOCK", None) is not None


def test_sglang_mxfp8_wrapper_is_checked_through_its_exporter():
    from verl.workers.qat.compressed_tensors import SGLangMxfp8WeightQuantizer

    full = _dispatch(Qwen3MoeConfig(), "mxfp8", "MXFP8", "MXFP8", rollout_name="sglang")
    assert isinstance(full, SGLangMxfp8WeightQuantizer)
    with pytest.raises(ValueError, match="keeps the dense linear layers in BF16"):
        _dispatch(Qwen3MoeConfig(), "mxfp8", None, "MXFP8", rollout_name="sglang")


def test_name_targets_count_as_coverage():
    # A native or config_file config may target every projection by regex instead of the Linear class.
    from compressed_tensors.quantization import QuantizationConfig, preset_name_to_scheme

    from verl.workers.qat.compressed_tensors import CompressedTensorsWeightQuantizer, _check_all_linear_coverage

    config = QuantizationConfig(
        config_groups={"group_0": preset_name_to_scheme("FP8_BLOCK", ["re:.*"])},
        ignore=["lm_head"],
        format="float-quantized",
        quantization_status="compressed",
    ).model_dump(mode="json", exclude_none=True)
    _check_all_linear_coverage(CompressedTensorsWeightQuantizer(config), Qwen3MoeConfig(), "fp8")
