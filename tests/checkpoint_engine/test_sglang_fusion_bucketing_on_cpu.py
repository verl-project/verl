# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
import asyncio
from types import SimpleNamespace

import pytest
import torch

from verl.workers.rollout.sglang.utils.sglang_utils import (
    DEEPSEEK_V4_FUSION_GROUPS,
    get_deepseek_v4_fusion_groups,
    get_named_tensor_buckets,
)


def _tensor(nbytes):
    return torch.empty(nbytes, dtype=torch.uint8)


def _buckets(items, fusion_groups=()):
    async def collect():
        return [bucket async for bucket in get_named_tensor_buckets(iter(items), 1024, fusion_groups)]

    return asyncio.run(collect())


@pytest.mark.parametrize("group", DEEPSEEK_V4_FUSION_GROUPS)
def test_deepseek_v4_fusion_group_stays_in_one_bucket(group):
    prefix = "model.layers.7"
    items = [("filler", _tensor(1000)), *((prefix + suffix, _tensor(64)) for suffix in group)]
    buckets = _buckets(items, DEEPSEEK_V4_FUSION_GROUPS)
    names = [[name for name, _ in bucket] for bucket in buckets]
    assert any(all(prefix + suffix in bucket for suffix in group) for bucket in names)


def test_fusion_grouping_is_opt_in_for_non_deepseek_models():
    name = "model.layers.7.attn.wq_a.weight"
    assert [[item_name for item_name, _ in bucket] for bucket in _buckets([(name, _tensor(64))])] == [[name]]


def test_deepseek_v4_incomplete_group_fails_loudly():
    with pytest.raises(ValueError, match="never completed"):
        _buckets(
            [("model.layers.7.attn.wq_a.weight", _tensor(64))],
            DEEPSEEK_V4_FUSION_GROUPS,
        )


@pytest.mark.parametrize("model_type", ["deepseek_v4", "deepseek_v41"])
def test_bf16_wo_a_loads_alone_while_wq_a_and_wkv_stay_together(model_type):
    groups = get_deepseek_v4_fusion_groups(SimpleNamespace(model_type=model_type, compress_ratios=[4]))
    prefix = "model.layers.0.attn."
    weights = [(prefix + name + ".weight", torch.ones(400, dtype=torch.bfloat16)) for name in ("wq_a", "wo_a", "wkv")]
    buckets = _buckets(weights, groups)
    assert [[name for name, _ in bucket] for bucket in buckets] == [
        [prefix + "wo_a.weight"],
        [prefix + "wq_a.weight", prefix + "wkv.weight"],
    ]


@pytest.mark.parametrize("scale_first", [False, True])
def test_quantized_wo_a_stays_with_its_scale_across_bucket_boundary(scale_first):
    groups = get_deepseek_v4_fusion_groups(SimpleNamespace(model_type="deepseek_v41", compress_ratios=[4]))
    prefix = "model.layers.0.self_attn.wo_a"
    pair = [(prefix + ".weight", torch.ones(64, dtype=torch.float8_e4m3fn)), (prefix + ".scale", _tensor(4))]
    if scale_first:
        pair.reverse()
    buckets = _buckets([pair[0], ("filler", _tensor(1000)), pair[1]], groups)
    assert [[name for name, _ in bucket] for bucket in buckets] == [["filler"], [name for name, _ in pair]]
    with pytest.raises(ValueError, match="never completed"):
        _buckets(pair[:1], groups)
