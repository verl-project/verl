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
import torch
from tensordict import TensorDict

from verl.utils.tensor.deferred_routed_experts import (
    defer_routed_experts,
    materialize_routed_experts,
    should_defer_routed_experts,
)
from verl.utils.tensor.tensordict_utils import chunk_tensordict, index_select_tensor_dict


@pytest.mark.parametrize(("micro_rows", "shares_storage"), [([1], True), ([1, 2], True), ([2, 0, 2], False)])
def test_deferred_routes_follow_both_batch_splits(micro_rows, shares_storage):
    # Mini-batch rows 1 and 2 map to consecutive source rows 0 and 1.
    samples = [torch.arange(n * 4, dtype=torch.int16).reshape(n, 2, 2) + i * 100 for i, n in enumerate([3, 1, 4])]
    source = torch.nested.nested_tensor(samples, layout=torch.jagged)
    batch = TensorDict({"routed_experts": source, "sample_id": torch.arange(3)}, [3])
    deferred = defer_routed_experts(batch)
    mini = index_select_tensor_dict(deferred, [2, 0, 1])
    micro = index_select_tensor_dict(mini, micro_rows)
    assert "routed_experts" not in micro.keys()
    for _ in range(2):
        ready = materialize_routed_experts(micro)
        assert set(ready.keys()) == set(batch.keys())
        routes = ready["routed_experts"]
        assert (routes.values().untyped_storage().data_ptr() == source.values().untyped_storage().data_ptr()) == (
            shares_storage
        )
        for row, route in zip(ready["sample_id"].tolist(), routes.unbind(), strict=True):
            torch.testing.assert_close(route, samples[row])

    # Fixed-size micro-batching also preserves the per-batch source.
    for row, chunk in enumerate(chunk_tensordict(deferred, 3)):
        got = materialize_routed_experts(chunk)
        torch.testing.assert_close(got["routed_experts"].unbind()[0], samples[row])


def test_materialize_passthrough_without_deferred_routes():
    batch = TensorDict({"sample_id": torch.arange(2)}, [2])
    assert materialize_routed_experts(batch) is batch


@pytest.mark.parametrize(
    ("strategy", "mode", "requested", "vpp_size", "expected"),
    [
        ("megatron", "R3", True, None, True),
        ("megatron", "R3", True, 1, True),
        ("megatron", "R3", True, 2, False),
        ("megatron", "R3", True, 4, False),
        ("megatron", "R3", False, None, False),
        ("megatron", "R2", True, None, False),
        ("megatron", "disabled", True, None, False),
        ("fsdp2", "R3", True, None, False),
    ],
)
def test_should_defer_routed_experts_disables_for_vpp(strategy, mode, requested, vpp_size, expected):
    assert (
        should_defer_routed_experts(
            actor_strategy=strategy,
            router_replay_mode=mode,
            defer_requested=requested,
            virtual_pipeline_model_parallel_size=vpp_size,
        )
        is expected
    )
