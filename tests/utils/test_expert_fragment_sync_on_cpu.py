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

"""Validate fragment routing, in-place loading and real SHM bucket transfers."""

import asyncio
import importlib.util
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from verl.utils.expert_weight_shards import ExpertWeightFragment

_spec = importlib.util.spec_from_file_location(
    "_expert_loader_under_test", Path(__file__).parents[2] / "verl/workers/rollout/vllm/utils/expert_shard_loader.py"
)
_loader = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_loader)


class _Experts(torch.nn.Module):
    def __init__(self, owned, tp_rank, tp_size, transposed, dtype):
        super().__init__()
        self.quant_config = None
        self.owned = owned
        self.moe_config = SimpleNamespace(
            is_act_and_mul=True,
            tp_rank=tp_rank,
            moe_parallel_config=SimpleNamespace(tp_size=tp_size, enable_eplb=False),
        )
        part = 4 // tp_size
        gate_shape, down_shape = (2 * part, 8), (8, part)
        if transposed:
            gate_shape, down_shape = gate_shape[::-1], down_shape[::-1]
        self.w13_weight = torch.nn.Parameter(torch.zeros(len(owned), *gate_shape, dtype=dtype), requires_grad=False)
        self.w2_weight = torch.nn.Parameter(torch.zeros(len(owned), *down_shape, dtype=dtype), requires_grad=False)
        self.w13_weight.is_transposed = self.w2_weight.is_transposed = transposed

    def _map_global_expert_id_to_local_expert_id(self, expert):
        return self.owned.index(expert) if expert in self.owned else -1


class _Model(torch.nn.Module):
    def __init__(self, owned=(1, 3), tp_rank=0, tp_size=2, transposed=True, dtype=torch.bfloat16):
        super().__init__()
        self.config = SimpleNamespace(model_type="deepseek_v4", hidden_size=8, moe_intermediate_size=4)
        self.model = torch.nn.Module()
        layer = torch.nn.Module()
        layer.mlp = torch.nn.Module()
        layer.mlp.experts = torch.nn.Module()
        layer.mlp.experts.routed_experts = _Experts(owned, tp_rank, tp_size, transposed, dtype)
        self.model.layers = torch.nn.ModuleList([layer])

    def get_expert_mapping(self):
        # The same suffix format as native RoutedExperts.build_expert_params_mapping.
        return [
            (
                "experts.routed_experts." + ("w2_" if projection == "down" else "w13_"),
                f"experts.{expert}.{projection}_proj.",
                expert,
                shard,
            )
            for expert in range(4)
            for projection, shard in (("gate", "w1"), ("up", "w3"), ("down", "w2"))
        ]


def _fragments(revision=0):
    for expert in range(4):
        for projection, shape in (("gate", (4, 8)), ("up", (4, 8)), ("down", (8, 4))):
            full = torch.arange(32).reshape(shape).float() + expert * 100 + revision * 1000
            full += {"gate": 0, "up": 40, "down": 80}[projection]
            for row in range(0, shape[0], 2):
                for column in range(0, shape[1], 3):
                    name = f"model.layers.0.mlp.experts.{expert}.{projection}_proj.weight"
                    tile = full[row : row + 2, column : column + 3]
                    yield name, ExpertWeightFragment(name, shape, (row, column), 0, tile)


def _assert_loaded(model, revision):
    experts = model.model.layers[0].mlp.experts.routed_experts
    rank = experts.moe_config.tp_rank
    part = 4 // experts.moe_config.moe_parallel_config.tp_size
    rows = slice(rank * part, (rank + 1) * part)
    for local, expert in enumerate(experts.owned):
        source = torch.arange(32).reshape(4, 8).float() + expert * 100 + revision * 1000
        gate = torch.cat((source[rows], (source + 40)[rows]), dim=0)
        down = (torch.arange(32).reshape(8, 4).float() + expert * 100 + revision * 1000 + 80)[:, rows]
        if experts.w13_weight.is_transposed:
            gate, down = gate.t(), down.t()
        torch.testing.assert_close(experts.w13_weight[local], gate.to(experts.w13_weight.dtype), rtol=0, atol=0)
        torch.testing.assert_close(experts.w2_weight[local], down.to(experts.w2_weight.dtype), rtol=0, atol=0)


@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_mapping_tp_slices_and_repeat_load(tp_rank, transposed, dtype):
    model = _Model(tp_rank=tp_rank, transposed=transposed, dtype=dtype)
    pointers = [parameter.data_ptr() for parameter in model.parameters()]
    for revision in (0, 1):
        loader = _loader.VLLMExpertFragmentLoader(model)
        for _, fragment in _fragments(revision):
            loader.load(fragment)
        loader.finalize()
        _assert_loaded(model, revision)
        assert pointers == [parameter.data_ptr() for parameter in model.parameters()]


def test_missing_duplicate_and_bad_shape_are_rejected():
    model = _Model()
    fragment = next(fragment for _, fragment in _fragments() if ".experts.1." in fragment.name)
    loader = _loader.VLLMExpertFragmentLoader(model)
    loader.load(fragment)
    with pytest.raises(ValueError, match="Overlapping"):
        loader.load(fragment)
    with pytest.raises(ValueError, match="Incomplete"):
        loader.finalize()
    bad = ExpertWeightFragment(fragment.name, (8, 8), fragment.offsets, 0, fragment.data)
    with pytest.raises(ValueError, match="global shape"):
        loader.load(bad)
    bad = ExpertWeightFragment(fragment.name, fragment.full_shape, (-1, 0), 0, fragment.data)
    with pytest.raises(ValueError, match="out of bounds"):
        loader.load(bad)


def test_padding_or_wrong_axes_are_rejected_before_loading():
    model = _Model()
    owner = model.model.layers[0].mlp.experts.routed_experts
    owner.w2_weight = torch.nn.Parameter(torch.zeros(2, 3, 8), requires_grad=False)
    owner.w2_weight.is_transposed = True
    with pytest.raises(ValueError, match="unpadded w2_weight"):
        _loader.VLLMExpertFragmentLoader(model)


@pytest.mark.parametrize("reject", [None, "bucket", "final"])
def test_real_shm_buckets_keep_fragment_metadata_and_propagate_rejection(monkeypatch, reject):
    from verl.workers.rollout.vllm.utils import bucketed_weight_transfer as transfer

    class Device:
        def synchronize(self):
            pass

        def empty_cache(self):
            pass

    monkeypatch.setattr(transfer, "get_torch_device", lambda: Device())
    monkeypatch.setattr(transfer, "is_support_ipc", lambda: False)
    # macOS's pytest temp paths can exceed the Unix socket path limit.
    handle = f"ipc:///tmp/verl-ep-{uuid.uuid4().hex}.sock"
    sender = transfer.BucketedWeightSender(handle, bucket_size_mb=1, use_shm=True)
    sender.bucket_size = 64  # Force many real buckets and repeated HF names.
    receiver = transfer.BucketedWeightReceiver(handle, torch.device("cpu"), use_shm=True)
    model = _Model()
    loader = _loader.VLLMExpertFragmentLoader(model)
    errors, ordinary, buckets = [], {}, []

    def send():
        try:
            stream = list(_fragments()) + [("dense.weight", torch.arange(5).float())]
            asyncio.run(sender.async_send_weights(iter(stream)))
        except Exception as error:
            errors.append(error)

    def receive(weights, is_last):
        buckets.append(is_last)
        if reject == "bucket":
            raise ValueError("coverage rejected")
        for name, value in weights:
            if isinstance(value, ExpertWeightFragment):
                loader.load(value)
            else:
                ordinary[name] = value.clone()
        if is_last:
            if reject == "final":
                raise ValueError("coverage rejected")
            loader.finalize()

    thread = threading.Thread(target=send, daemon=True)
    thread.start()
    if reject:
        with pytest.raises(ValueError, match="coverage rejected"):
            receiver.receive_weights(receive)
    else:
        receiver.receive_weights(receive)
    thread.join(timeout=10)
    assert not thread.is_alive(), "Sender stuck waiting for a receiver ACK"
    assert len(buckets) == 1 if reject == "bucket" else len(buckets) > 1
    if reject:
        assert len(errors) == 1 and "coverage rejected" in str(errors[0])
    else:
        assert errors == []
        _assert_loaded(model, 0)
        torch.testing.assert_close(ordinary["dense.weight"], torch.arange(5).float())


def test_ascend_replaced_parameters_without_transpose_attribute():
    model = _Model(tp_size=1)
    owner = model.model.layers[0].mlp.experts.routed_experts
    owner.quant_method = type(
        "AscendUnquantizedFusedMoEMethod", (), {"__module__": "vllm_ascend.ops.fused_moe.routed_experts"}
    )()
    del owner.w13_weight.is_transposed
    del owner.w2_weight.is_transposed
    loader = _loader.VLLMExpertFragmentLoader(model)
    for _, fragment in _fragments():
        loader.load(fragment)
    loader.finalize()
    # w13 is square, so a shape-only check would miss an incorrectly oriented write.
    owner.w13_weight.is_transposed = True
    _assert_loaded(model, 0)


def test_fragment_ack_propagates_peer_rejection(monkeypatch):
    from verl.workers.rollout.vllm.utils import bucketed_weight_transfer as transfer

    monkeypatch.setattr(transfer, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda status, op: status.fill_(1))
    sender = transfer.BucketedWeightSender("unused", expert_fragments=True)
    sender.socket = Mock()
    sender.socket.recv.return_value = b""
    with pytest.raises(RuntimeError, match="another rank"):
        sender._request({})
    # The local receiver accepted this bucket and is still waiting for an abort.
    assert not sender._sent_last and not sender._reply_pending
