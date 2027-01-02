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

from verl.workers.engine.megatron.models.bridge_checkpoint import get_dynamic_pipeline_shards


@pytest.mark.parametrize(
    "layer_num,pp_size,expected",
    [
        (61, 8, [6, 8, 8, 8, 8, 8, 8, 7]),
        (61, 7, [8, 9, 9, 9, 9, 9, 8]),
        (61, 1, [61]),
        (4, 2, [2, 2]),
        (5, 2, [2, 3]),
        (3, 3, [1, 1, 1]),
    ],
)
def test_get_dynamic_pipeline_shards_preferred_layouts(layer_num, pp_size, expected):
    assert get_dynamic_pipeline_shards(layer_num, pp_size) == expected


@pytest.mark.parametrize(
    "layer_num,pp_size,expected",
    [
        (5, 4, [1, 1, 1, 2]),
        (12, 8, [3, 1, 1, 1, 1, 1, 1, 3]),
        (24, 16, [5, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 5]),
        (28, 16, [7, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 7]),
        (32, 10, [4, 3, 3, 3, 3, 3, 3, 3, 3, 4]),
        (36, 16, [4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4]),
        (40, 16, [6, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 6]),
        (61, 12, [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6]),
    ],
)
def test_get_dynamic_pipeline_shards_fallback_layouts(layer_num, pp_size, expected):
    assert get_dynamic_pipeline_shards(layer_num, pp_size) == expected


@pytest.mark.parametrize(
    "layer_num,pp_size",
    [
        (61, 0),
        (0, 0),
        (10, 16),
        (4, -1),
    ],
)
def test_get_dynamic_pipeline_shards_invalid_inputs(layer_num, pp_size):
    with pytest.raises(ValueError):
        get_dynamic_pipeline_shards(layer_num, pp_size)


def test_get_dynamic_pipeline_shards_invariants():
    for layer_num in range(1, 65):
        for pp_size in range(1, min(layer_num, 16) + 1):
            shards = get_dynamic_pipeline_shards(layer_num, pp_size)
            assert len(shards) == pp_size
            assert sum(shards) == layer_num
            assert all(stage > 0 for stage in shards)
            if pp_size > 2:
                assert len(set(shards[1:-1])) == 1
