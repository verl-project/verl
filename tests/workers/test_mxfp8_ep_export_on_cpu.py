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


@pytest.mark.parametrize("suffix", [".mlp.experts", ".sparse_moe.experts"])
@pytest.mark.parametrize("weight_suffix", ["", ".weight"])
def test_mxfp8_wire_keys_and_layout_are_preserved(suffix, weight_suffix):
    """Use real CPU tensors and deterministic stand-ins for the accelerator kernels."""

    class DeviceTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda")

    def compress(value, scheme):
        value = value.as_subclass(torch.Tensor)
        return {"weight_scale": value[..., :1].clone(), "weight": value.clone()}

    records, endpoints = _replica(2, {3: 7})
    plans = validate_layout(records, endpoints)
    quantizer = object.__new__(CompressedTensorsWeightQuantizer)
    quantizer._module_scheme = Mock(return_value=object())
    prefix = "model.layers.3" + suffix
    gate = prefix + ".gate_up_proj" + weight_suffix
    down = prefix + ".down_proj" + weight_suffix
    x = torch.arange(7 * 8 * 4, dtype=torch.float32).view(7, 8, 4).as_subclass(DeviceTensor)
    weights = [(gate, x), (down, x[:, :4]), ("model.norm.bias", torch.ones(4))]

    def export(plan):
        params = unfuse_moe_params(weights, "test", expert_export_plan=plan)
        stream = quantizer(params, expert_export_plan=plan)
        return plan.track_outputs(stream) if plan else stream

    module = "verl.workers.qat.compressed_tensors"
    with (
        patch(module + "._preset_of", return_value=("MXFP8", None)),
        patch(module + "._compress_weight", side_effect=compress) as kernel,
    ):
        # Create both lazy generators before consuming either of them.
        streams = [export(plans[e]) for e in endpoints]
        full = list(export(None))
        assert len(full) == 7 * 3 * 2 + 1
        kernel.reset_mock()
        for endpoint, stream in zip(endpoints, streams, strict=True):
            plan = plans[endpoint]
            ids = plan.layout.local_experts[3]
            expected = [
                (k, v) for k, v in full if ".experts." not in k or int(k.split(".experts.")[1].split(".")[0]) in ids
            ]
            actual = list(stream)
            assert [k for k, _ in actual] == [k for k, _ in expected]
            for (_, got), (_, ref) in zip(actual, expected, strict=True):
                assert torch.equal(got, ref)
            assert plan.candidates == 21 and plan.selected == 3 * len(ids)
            assert plan.emitted == {"weight": 3 * len(ids), "weight_scale": 3 * len(ids)}
            assert not plan.fallbacks
            if suffix != ".mlp.experts" or weight_suffix:
                assert [call.args[0].size(0) for call in kernel.call_args_list] == [len(ids), len(ids)]
            else:
                assert kernel.call_count == 3 * len(ids)
            kernel.reset_mock()


def test_export_statistics_count_fallbacks_and_only_consumed_outputs():
    records, endpoints = _replica(2, {1: 5})
    plan = validate_layout(records, endpoints)[endpoints[0]]
    for prefix in ("unmapped", "layers.1.layers.2", "layers.9"):
        assert plan.ids_for(prefix + ".mlp.experts.gate_up_proj", 5) == range(5)
    assert plan.ids_for("layers.1.mlp.experts.down_proj.weight", 7) == range(7)
    assert plan.fallbacks == {"unknown_or_ambiguous_layer": 3, "expert_count_mismatch": 1}
    assert plan.candidates == plan.selected == 37
    assert plan.ids_for("layers.1.mlp.shared_experts.down_proj", 5) == range(5)
    assert plan.fallbacks["unsupported_name"] == 1
    stream = plan.track_outputs([("layers.1.mlp.experts.2.up_proj.weight", None)] * 2)
    assert not plan.emitted
    next(stream)
    assert plan.emitted == {"weight": 1}


def test_gpt_oss_stays_packed():
    records, endpoints = _replica(2, {0: 4})
    plan = validate_layout(records, endpoints)[endpoints[1]]
    weight = ("model.layers.0.mlp.experts.gate_up_proj", torch.zeros(4, 8, 2))
    assert list(unfuse_moe_params([weight], "gpt_oss", plan)) == [weight]
    assert plan.candidates == 0


def test_ignored_packed_weights_are_not_rewritten():
    records, endpoints = _replica(2, {0: 4})
    plan = validate_layout(records, endpoints)[endpoints[0]]
    quantizer = object.__new__(CompressedTensorsWeightQuantizer)
    quantizer._module_scheme = Mock(return_value=None)
    item = ("model.layers.0.moe.experts.gate_up_proj.weight", torch.zeros(4, 8, 2))
    assert list(quantizer([item], expert_export_plan=plan)) == [item]
    assert plan.fallbacks == {"unquantized_packed": 1}
    assert not plan.candidates
