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

from unittest.mock import Mock, patch

import torch

from verl.workers.engine.fsdp.expert_export import validate_layout
from verl.workers.engine.fsdp.utils.fsdp_utils import unfuse_moe_params
from verl.workers.qat.compressed_tensors import CompressedTensorsWeightQuantizer


def test_static_layout_and_packed_export():
    endpoints = [f"worker-{i}" for i in range(8)]
    reports = [(name, list(range(32 * i, 32 * i + 32))) for i, name in enumerate(endpoints)]
    layout = validate_layout(reports[::-1], endpoints)
    assert layout is not None
    assert validate_layout(reports[:-1], endpoints) is None
    assert validate_layout(reports[:-1] + [reports[0]], endpoints) is None
    assert validate_layout(reports[:-1] + [(endpoints[-1], reports[0][1])], endpoints) is None
    assert validate_layout(reports, endpoints[:-1] + ["other"]) is None
    weights = [
        ("model.layers.0.mlp.experts.gate_up_proj", torch.arange(256 * 12).view(256, 4, 3)),
        ("model.layers.0.mlp.experts.down_proj", torch.arange(256 * 6).view(256, 3, 2)),
        ("model.norm.weight", torch.ones(3)),
    ]
    full = dict(unfuse_moe_params(weights, "qwen3_5_moe"))
    assert len(full) == 769
    for endpoint, ids in reports:
        local = dict(unfuse_moe_params(weights, "qwen3_5_moe", local_expert_ids=layout[endpoint]))
        assert len(local) == 97
        assert list(local) == [
            k for k in full if ".experts." not in k or int(k.split(".experts.")[1].split(".")[0]) in ids
        ]
        for name, tensor in local.items():
            assert torch.equal(tensor, full[name])


def test_mxfp8_cast_is_opt_in_and_scoped_to_npu_fp32():
    quantizer = object.__new__(CompressedTensorsWeightQuantizer)
    tensor = Mock(dtype=torch.float32)
    tensor.device.type = "npu"
    scheme = object()
    assert quantizer._export_input(tensor, scheme) is tensor
    quantizer.mxfp8_export_bf16 = True
    with patch("verl.workers.qat.compressed_tensors._preset_of", return_value=("MXFP8", None)) as preset:
        assert quantizer._export_input(tensor, scheme) is tensor.to.return_value
        tensor.to.assert_called_once_with(torch.bfloat16)
        preset.return_value = ("INT8", None)
        assert quantizer._export_input(tensor, scheme) is tensor
        preset.return_value = ("MXFP8", None)
        tensor.dtype = torch.bfloat16
        assert quantizer._export_input(tensor, scheme) is tensor
        cpu = torch.ones(1)
        assert quantizer._export_input(cpu, scheme) is cpu
