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

"""Tests for protocol.union_reward_extra_infos: reward extra-info column assembly."""

import numpy as np

from verl.protocol import union_reward_extra_infos


def test_homogeneous_floats_keep_a_numeric_dtype():
    keys, columns = union_reward_extra_infos([{"acc": 1.0}, {"acc": 0.0}])
    assert keys == ["acc"]
    assert columns["acc"].dtype == np.float64
    assert columns["acc"].tolist() == [1.0, 0.0]


def test_heterogeneous_keys_are_unioned_in_first_seen_order_and_none_filled():
    # the limited reward manager emits timeout/error keys only on failures, so real
    # batches mix per-sample key sets
    infos = [{"acc": 1.0, "format": 0.5}, {"timeout": True, "acc": 0.0}]
    keys, columns = union_reward_extra_infos(infos)
    assert keys == ["acc", "format", "timeout"]
    assert columns["acc"].tolist() == [1.0, 0.0]
    assert columns["format"].dtype == object
    assert columns["format"].tolist() == [0.5, None]
    assert columns["timeout"].tolist() == [None, True]


def test_keys_present_only_on_later_samples_are_not_dropped():
    infos = [{"acc": 0.5}, {"acc": 1.0, "extra": "detail"}]
    keys, columns = union_reward_extra_infos(infos)
    assert keys == ["acc", "extra"]
    assert columns["extra"].dtype == object
    assert columns["extra"].tolist() == [None, "detail"]


def test_empty_input_yields_no_columns():
    assert union_reward_extra_infos([]) == ([], {})


def test_list_value_next_to_a_none_fill_becomes_an_object_column():
    # a list value on one sample next to a missing key (None fill) is inhomogeneous to
    # numpy; the column falls back to object dtype instead of raising
    infos = [{"turn_scores": [1.0, 2.0]}, {}]
    keys, columns = union_reward_extra_infos(infos)
    assert keys == ["turn_scores"]
    assert columns["turn_scores"].dtype == object
    assert columns["turn_scores"].tolist() == [[1.0, 2.0], None]


def test_ragged_lists_of_different_lengths_become_an_object_column():
    # multi-turn rollouts emit per-sample turn-score lists of differing lengths; numpy
    # cannot stack them, so the column falls back to object dtype instead of raising
    infos = [{"turn_scores": [1.0, 2.0]}, {"turn_scores": [1.0]}]
    keys, columns = union_reward_extra_infos(infos)
    assert keys == ["turn_scores"]
    assert columns["turn_scores"].dtype == object
    assert columns["turn_scores"].tolist() == [[1.0, 2.0], [1.0]]


def test_numeric_column_stays_numeric_when_nothing_is_ragged():
    # None fill plus scalars only: still an object column, but pure-scalar columns with no
    # missing entries keep their numeric dtype (guards the fallback's blast radius)
    infos = [{"acc": 1.0}, {"acc": 0.0}, {"acc": 0.5}]
    keys, columns = union_reward_extra_infos(infos)
    assert columns["acc"].dtype == np.float64
