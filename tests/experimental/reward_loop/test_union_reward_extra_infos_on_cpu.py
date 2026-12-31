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
import torch
from tensordict import TensorDict

from verl.protocol import DataProto, align_reward_extra_infos, union_reward_extra_infos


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


def _make_shard(n, reward_keys, columns):
    batch = TensorDict({"rm_scores": torch.zeros(n, 1)}, batch_size=n)
    meta_info = {"reward_extra_keys": reward_keys} if reward_keys else {}
    return DataProto(batch=batch, non_tensor_batch=columns, meta_info=meta_info)


def test_align_reward_extra_infos_unions_key_sets_across_shards():
    # worker A never saw the timeout key; worker B did. DataProto.concat would reject the
    # unknown column and the conflicting reward_extra_keys meta_info without alignment.
    a = _make_shard(2, ["acc"], {"acc": np.array([1.0, 0.0])})
    b = _make_shard(
        2, ["acc", "timeout"], {"acc": np.array([0.5, 0.5]), "timeout": np.array([True, None], dtype=object)}
    )
    keys = align_reward_extra_infos([a, b])
    assert keys == ["acc", "timeout"]
    assert a.non_tensor_batch["timeout"].tolist() == [None, None]
    assert "reward_extra_keys" not in a.meta_info and "reward_extra_keys" not in b.meta_info
    merged = DataProto.concat([a, b])
    assert merged.non_tensor_batch["acc"].tolist() == [1.0, 0.0, 0.5, 0.5]
    assert merged.non_tensor_batch["timeout"].tolist() == [None, None, True, None]


def test_align_reward_extra_infos_fills_late_only_columns_on_later_shards():
    # the first shard owns a late-only key: later shards get None-filled columns instead of
    # a silently short column
    a = _make_shard(
        2, ["acc", "detail"], {"acc": np.array([1.0, 1.0]), "detail": np.array(["x", "y"], dtype=object)}
    )
    b = _make_shard(1, ["acc"], {"acc": np.array([0.0])})
    keys = align_reward_extra_infos([a, b])
    assert keys == ["acc", "detail"]
    assert b.non_tensor_batch["detail"].tolist() == [None]
    merged = DataProto.concat([a, b])
    assert merged.non_tensor_batch["detail"].tolist() == ["x", "y", None]


def test_align_reward_extra_infos_without_published_keys_adds_no_columns():
    a = _make_shard(1, [], {})
    b = _make_shard(1, [], {})
    assert align_reward_extra_infos([a, b]) == []
    assert a.non_tensor_batch == {} and b.non_tensor_batch == {}


def test_align_reward_extra_infos_reconciles_incompatible_column_shapes():
    # one shard stacked equal-length lists into an (n, 2) array while the other's
    # ragged/None-filled column stayed (n,): DataProto.concat would fail on
    # np.concatenate, so both shards are normalized to 1-D object columns
    a = _make_shard(2, ["detail"], {"detail": np.array([[1.0, 2.0], [3.0, 4.0]])})
    b = _make_shard(2, ["detail"], {"detail": np.array([None, [5.0]], dtype=object)})
    keys = align_reward_extra_infos([a, b])
    assert keys == ["detail"]
    merged = DataProto.concat([a, b])
    values = merged.non_tensor_batch["detail"]
    # object-array .tolist() keeps ndarray rows as ndarrays; normalize before comparing
    assert [row.tolist() if isinstance(row, np.ndarray) else row for row in values] == [
        [1.0, 2.0],
        [3.0, 4.0],
        None,
        [5.0],
    ]


def test_align_reward_extra_infos_keeps_compatible_columns_untouched():
    # shape-compatible columns keep their dtypes; only the incompatible ones are
    # converted to object rows
    a = _make_shard(2, ["acc", "detail"], {"acc": np.array([1.0, 0.0]), "detail": np.array([2, 4], dtype=np.int64)})
    b = _make_shard(
        2,
        ["acc", "detail"],
        {"acc": np.array([0.5, 0.5]), "detail": np.array([None, 1], dtype=object)},
    )
    keys = align_reward_extra_infos([a, b])
    assert keys == ["acc", "detail"]
    assert a.non_tensor_batch["detail"].dtype == np.int64  # np.concatenate([int64, object]) succeeds
    merged = DataProto.concat([a, b])
    assert merged.non_tensor_batch["acc"].tolist() == [1.0, 0.0, 0.5, 0.5]
    assert merged.non_tensor_batch["detail"].tolist() == [2, 4, None, 1]


def test_align_reward_extra_infos_excludes_rollout_owned_names():
    # a column can be rollout-owned in one shard (present without being advertised as a
    # reward key) and reward-owned in another; the rollout values must win and the name
    # must not be published as a reward diagnostic
    a = _make_shard(
        2, ["acc"], {"acc": np.array([1.0, 0.0]), "quality": np.array(["good", "bad"], dtype=object)}
    )
    b = _make_shard(
        2, ["acc", "quality"], {"acc": np.array([0.5, 0.5]), "quality": np.array([7, 8], dtype=object)}
    )
    keys = align_reward_extra_infos([a, b])
    assert keys == ["acc"]
    assert "reward_extra_keys" not in a.meta_info and "reward_extra_keys" not in b.meta_info
    assert a.non_tensor_batch["quality"].tolist() == ["good", "bad"]  # rollout values untouched
    assert b.non_tensor_batch["quality"].tolist() == [None, None]  # scorer values reset to missing
    merged = DataProto.concat([a, b])  # every shard carries the column, so concat succeeds
    assert merged.batch["rm_scores"].shape[0] == 4


def test_align_reward_extra_infos_excludes_names_rollout_owned_in_any_shard():
    # the rollout ownership only needs to exist in one shard to keep the name out of the
    # published reward keys; shards without the column still get a None fill so the
    # concatenation stays length-consistent
    a = _make_shard(1, ["acc"], {"acc": np.array([1.0]), "raw_prompt": np.array(["p"], dtype=object)})
    b = _make_shard(1, ["acc"], {"acc": np.array([0.0])})
    keys = align_reward_extra_infos([a, b])
    assert keys == ["acc"]
    assert a.non_tensor_batch["raw_prompt"].tolist() == ["p"]
