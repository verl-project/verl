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

"""CPU regression tests for DataProto deep equality, TensorDict round-trips, and indexing edge cases."""

from unittest.mock import patch

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from verl.protocol import DataProto, DataProtoFuture, _deep_equal, union_numpy_dict
from verl.utils.tensor import tensordict_utils as tu


def test_union_numpy_dict_handles_nested_containers_with_ndarrays_and_nans():
    arr1 = np.array(
        [
            {"pixels": np.array([1.0, 2.0]), "score": float("nan"), "tags": ["a", "b"]},
            {"pixels": np.array([np.float32(np.nan), 3.0]), "z": complex(float("nan"), 1.0)},
        ],
        dtype=object,
    )
    arr2 = np.array(
        [
            {"pixels": np.array([1.0, 2.0]), "score": float("nan"), "tags": ["a", "b"]},
            {"pixels": np.array([np.float32(np.nan), 3.0]), "z": complex(float("nan"), 1.0)},
        ],
        dtype=object,
    )
    merged = union_numpy_dict({"meta": arr1}, {"meta": arr2})
    assert merged["meta"] is arr2

    arr_diff = np.array(
        [
            {"pixels": np.array([1.0, 9.0]), "score": float("nan"), "tags": ["a", "b"]},
            {"pixels": np.array([np.float32(np.nan), 3.0]), "z": complex(float("nan"), 1.0)},
        ],
        dtype=object,
    )
    with pytest.raises(AssertionError):
        union_numpy_dict({"meta": arr1}, {"meta": arr_diff})


def test_deep_equal_handles_numpy_and_complex_nans_and_cycles():
    assert _deep_equal(np.float32(np.nan), np.float32(np.nan), set())
    assert _deep_equal(np.float16(np.nan), np.float16(np.nan), set())
    assert _deep_equal(complex(float("nan"), 0.0), complex(float("nan"), 0.0), set())
    assert not _deep_equal(complex(float("nan"), 1.0), complex(float("nan"), 2.0), set())

    # Cyclic Python containers must compare equal without RecursionError.
    cyc1: list = []
    cyc1.append(cyc1)
    cyc2: list = []
    cyc2.append(cyc2)
    assert _deep_equal(cyc1, cyc2, set())

    # A cyclic container must not compare equal to a finite non-cyclic container.
    finite = [None]
    assert not _deep_equal(cyc1, finite, set())

    d1: dict = {}
    d1["self"] = d1
    d2: dict = {}
    d2["self"] = d2
    assert _deep_equal(d1, d2, set())
    assert not _deep_equal(d1, {"self": None}, set())


def test_non_tensor_only_to_and_from_tensordict_round_trip():
    labels = ["a", "b"]
    original = DataProto.from_dict(non_tensors={"labels": labels}, meta_info={"exp": "demo"})
    assert original.batch is None

    td = original.to_tensordict()
    assert td["labels"] == labels
    assert td["exp"] == "demo"

    reconstructed = DataProto.from_tensordict(td)
    assert reconstructed.batch is None
    assert reconstructed.non_tensor_batch["labels"].tolist() == labels
    assert reconstructed.meta_info["exp"] == "demo"

    direct_td = tu.get_tensordict({"labels": labels}, {"exp": "demo"})
    reconstructed_direct = DataProto.from_tensordict(direct_td)
    assert reconstructed_direct.batch is None
    assert reconstructed_direct.non_tensor_batch["labels"].tolist() == labels
    assert reconstructed_direct.meta_info["exp"] == "demo"


def test_select_idxs_accepts_negative_stride_numpy_arrays():
    obs = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]])
    labels = ["a", "b", "c", "d"]
    dp = DataProto.from_dict(tensors={"obs": obs}, non_tensors={"labels": labels})

    reversed_idx = np.arange(4)[::-1]
    selected = dp[reversed_idx]
    assert torch.equal(selected.batch["obs"], obs.flip(0))
    assert selected.non_tensor_batch["labels"].tolist() == ["d", "c", "b", "a"]

    reversed_mask = np.array([True, False, True, False], dtype=bool)[::-1]
    selected_mask = dp[reversed_mask]
    assert torch.equal(selected_mask.batch["obs"], obs[[1, 3]])
    assert selected_mask.non_tensor_batch["labels"].tolist() == ["b", "d"]


def test_empty_dataproto_chunk():
    empty_batch = TensorDict({"obs": torch.empty(0, 2)}, batch_size=(0,))
    empty_dp = DataProto(
        batch=empty_batch,
        non_tensor_batch={"labels": np.array([], dtype=object)},
        meta_info={"tag": "v1"},
    )

    chunks = empty_dp.chunk(2)
    assert len(chunks) == 2
    for chunk in chunks:
        assert len(chunk) == 0
        assert chunk.batch is not None
        assert chunk.non_tensor_batch["labels"].shape == (0,)
        assert chunk.meta_info == {"tag": "v1"}


def test_non_tensor_only_union_reorder_info_and_empty_concat():
    non_tensor_only = DataProto.from_dict(non_tensors={"labels": ["x", "y"]}, meta_info={"k": 1})
    assert non_tensor_only.union(non_tensor_only).batch is None
    assert "non_tensor_batch" in non_tensor_only.get_data_info()

    idx = torch.tensor([1, 0], dtype=torch.int64)
    non_tensor_only.reorder(idx)
    assert non_tensor_only.non_tensor_batch["labels"].tolist() == ["y", "x"]

    empty_concat = DataProto.concat([])
    assert len(empty_concat) == 0
    assert empty_concat.batch is None


def test_dataproto_future_uses_collect_fn():
    dp1 = DataProto.from_dict(tensors={"x": torch.tensor([1, 2])})
    dp2 = DataProto.from_dict(tensors={"x": torch.tensor([3, 4])})
    called = []

    def custom_collect(outputs):
        called.append(len(outputs))
        return DataProto.concat(outputs)

    future = DataProtoFuture(collect_fn=custom_collect, futures=["f1", "f2"])
    with patch("verl.protocol.ray.get", return_value=[dp1, dp2]):
        merged = future.get()

    assert called == [2]
    assert torch.equal(merged.batch["x"], torch.tensor([1, 2, 3, 4]))


def test_union_tensor_and_non_tensor_consistency_and_negative_chunk():
    dp_tensor = DataProto.from_dict(tensors={"x": torch.tensor([1, 2])})
    dp_non_tensor = DataProto.from_dict(non_tensors={"labels": ["a", "b"]})

    merged_a = DataProto.from_dict(tensors={"x": torch.tensor([1, 2])}).union(dp_non_tensor)
    merged_a.check_consistency()
    assert merged_a.non_tensor_batch["labels"].tolist() == ["a", "b"]

    merged_b = DataProto.from_dict(non_tensors={"labels": ["a", "b"]}).union(dp_tensor)
    merged_b.check_consistency()
    assert torch.equal(merged_b.batch["x"], torch.tensor([1, 2]))

    empty_tensor_dp = DataProto(batch=TensorDict({"x": torch.empty(0)}, batch_size=(0,)))
    with pytest.raises(AssertionError):
        DataProto.from_dict(non_tensors={"labels": ["a", "b"]}).union(empty_tensor_dp)

    with pytest.raises(AssertionError):
        empty_tensor_dp.chunk(-2)

    assert type(_deep_equal(np.float32(1.0), np.float32(1.0), set())) is bool
