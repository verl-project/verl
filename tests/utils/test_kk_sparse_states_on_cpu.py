# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

from verl.utils.tensor.seqlen_balancing import karmarkar_karp


@pytest.mark.parametrize(
    "costs,k,equal_size,expected",
    [
        ([8] * 8, 4, False, [[7, 0], [6, 1], [5, 2], [4, 3]]),
        ([8, 3, 0, 7, 8, 0, 9, 5, 1], 4, False, [[7, 3], [1, 0], [4, 8, 2], [6, 5]]),
        ([0] * 6, 3, False, [[5, 0], [4, 1], [3, 2]]),
        ([9, 1, 9, 1], 4, False, [[2], [0], [3], [1]]),
        ([10, 2, 9], 5, False, [[0], [2], [1], [], []]),
        ([0.25, 0.5, 1.5, 0.25, 1.5, 2.5, 0.5], 3, False, [[5], [4, 1, 0], [2, 6, 3]]),
        ([-1, 0, 2, 3, -4, 1], 3, False, [[5], [2, 0, 4, 3], [1]]),
        ([11, 4, 3, 7, 8, 12, 0, 1], 4, True, [[5, 6], [0, 7], [4, 2], [3, 1]]),
    ],
)
def test_partition_order_matches_dense_states(costs, k, equal_size, expected):
    """Preserve the dense algorithm's rank assignment, item order and tie breaks."""
    assert karmarkar_karp(costs, k, equal_size) == expected
