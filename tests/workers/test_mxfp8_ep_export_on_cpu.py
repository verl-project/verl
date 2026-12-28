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

import pytest
import torch

from verl.workers.engine.fsdp.expert_export import validate_layout
from verl.workers.engine.fsdp.utils.fsdp_utils import unfuse_moe_params
from verl.workers.qat.compressed_tensors import CompressedTensorsWeightQuantizer


def _replica(size, counts, devices=8):
    records = []
    endpoints = []
    for rank in range(size):
        node, ipc = f"node-{rank // devices}", f"rank-{rank % devices}.sock"
        endpoints.append((node, ipc))
        # Different round-robin ownership per layer. Reports need not be in checkpoint order.
        local = {layer: list(range((rank + layer) % size, count, size))[::-1] for layer, count in counts.items()}
        records.append(
            {
                "node": node,
                "ipc": ipc,
                "layout": {"ep_rank": rank, "ep_size": size, "local_experts": local},
                "num_experts": dict(counts),
            }
        )
    return records, endpoints


@pytest.mark.parametrize("size", [2, 4, 8, 16, 32])
def test_per_layer_export_matches_full_weights_across_nodes(size):
    counts = {0: 256, 3: 67}
    reports, endpoints = _replica(size, counts)
    plans = validate_layout(reports[::-1], endpoints)
    assert plans is not None
    for version in (0, 1):
        weights = [("model.norm.weight", torch.ones(3) + version)]
        for layer, n in counts.items():
            base = f"model.language_model.layers.{layer}.mlp.experts"
            weights += [
                (base + ".gate_up_proj", torch.arange(n * 12).view(n, 4, 3) + version),
                (base + ".down_proj", torch.arange(n * 6).view(n, 3, 2) + version),
            ]
        full = dict(unfuse_moe_params(weights, "qwen3_5_moe"))
        assert len(full) == 1 + 3 * sum(counts.values())
        for rank, endpoint in enumerate(endpoints):
            plan = plans[endpoint]
            local = dict(unfuse_moe_params(weights, "qwen3_5_moe", expert_export_plan=plan))
            expected = ["model.norm.weight"]
            for name in list(full)[1:]:
                layer = int(name.split(".layers.")[1].split(".")[0])
                expert = int(name.split(".experts.")[1].split(".")[0])
                if (expert - layer) % size == rank:
                    expected.append(name)
            assert list(local) == expected
            for name, tensor in local.items():
                assert torch.equal(tensor, full[name])


def test_same_ipc_path_is_scoped_to_one_node_and_replica():
    for replica in range(2):
        reports, endpoints = _replica(8, {0: 256}, devices=4)
        for rank, record in enumerate(reports):
            record["layout"]["local_experts"][0] = list(range(32 * rank, 32 * (rank + 1)))
            record["ipc"] = f"replica-{replica}-" + record["ipc"]
            endpoints[rank] = (record["node"], record["ipc"])
        plans = validate_layout(reports, endpoints)
        assert plans[endpoints[0]].ids_for("model.layers.0.mlp.experts.gate_up_proj", 256) == list(range(32))
        assert plans[endpoints[4]].ids_for("model.layers.0.mlp.experts.down_proj", 256) == list(range(128, 160))
        assert list(plans[endpoints[0]].ids_for("model.layers.0.mlp.experts.down_proj", 17)) == list(range(17))
        assert list(plans[endpoints[0]].ids_for("model.layers.4.mlp.experts.down_proj", 256)) == list(range(256))


def test_incomplete_or_ambiguous_layout_is_rejected():
    records, endpoints = _replica(4, {0: 17, 2: 12})
    assert validate_layout(records[:-1], endpoints) is None
    assert validate_layout(records[:-1] + [records[0]], endpoints) is None
    assert validate_layout(records, endpoints[:-1] + [endpoints[0]]) is None
    assert validate_layout(records, endpoints[:-1] + [("other", "unknown")]) is None
    for bad in (None, {}, {"layout": {}}, {"num_experts": {0: 18, 2: 12}}, {"ipc": None}):
        assert validate_layout([bad, *records[1:]], endpoints) is None
    layout = records[0]["layout"]
    for key, value in [("ep_rank", 1), ("ep_size", 2), ("pp_size", 2), ("local_experts", {0: [0]})]:
        invalid = {**records[0], "layout": {**layout, key: value}}
        assert validate_layout([invalid, *records[1:]], endpoints) is None
    for bad_ids in ([], [0, 4, 8, 12], [0, 4, 8, 12, 17], [0, 4, 8, 12, 1], [0, 4, 8, 12, 12], [False]):
        layout["local_experts"][0] = bad_ids
        assert validate_layout(records, endpoints) is None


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
