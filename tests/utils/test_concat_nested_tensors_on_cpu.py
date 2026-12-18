# Copyright 2026 Individual Contributor: Frank1E666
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

from verl.protocol import BatchData
from verl.utils.tensor import tensordict_utils as tu


def _legacy_concat(tensors):
    for tensor in tensors:
        assert tensor.is_nested and tensor.is_contiguous()
    rows = []
    for tensor in tensors:
        assert len(tensor.shape) >= 2
        rows.extend(tensor.unbind(0))
    return tu.nested_tensor_from_tensor_list(rows, ragged_idx=getattr(tensors[0], "_ragged_idx", tensors[0].dim() - 1))


def _rows(lengths, row_layout, dtype=torch.float64):
    result = []
    for index, length in enumerate(lengths):
        shape = {"vector": (length,), "first": (length, 3), "last": (3, length), "four_dim": (2, 3, length)}[row_layout]
        size = length * {"vector": 1, "first": 3, "last": 3, "four_dim": 6}[row_layout]
        result.append(torch.arange(size, dtype=dtype).reshape(shape) + index * 100)
    return result


def _nested(rows, row_layout):
    ragged_idx = {"vector": 1, "first": 1, "last": 2, "four_dim": 3}[row_layout]
    return tu.nested_tensor_from_tensor_list(rows, ragged_idx=ragged_idx)


def _assert_same(actual, expected):
    assert actual.shape[0] == expected.shape[0]
    assert actual.dim() == expected.dim()
    assert actual._ragged_idx == expected._ragged_idx
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual.values(), expected.values(), rtol=0, atol=0)
    torch.testing.assert_close(actual.offsets(), expected.offsets(), rtol=0, atol=0)
    for actual_row, expected_row in zip(actual.unbind(), expected.unbind(), strict=True):
        torch.testing.assert_close(actual_row, expected_row, rtol=0, atol=0)


@pytest.mark.parametrize("row_layout", ["vector", "first", "last", "four_dim"])
@pytest.mark.parametrize("lengths", [[2, 5, 1, 4], [3, 3, 3, 3], [0, 3, 0, 2], [0, 0, 0, 0]])
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
def test_concat_matches_row_reconstruction(row_layout, lengths, dtype):
    rows = _rows(lengths, row_layout, dtype)
    inputs = [_nested(rows[:2], row_layout), _nested(rows[2:], row_layout)]
    expected = _legacy_concat(inputs)
    actual = tu.concat_nested_tensors(inputs)

    _assert_same(actual, expected)
    if row_layout == "vector":
        assert actual._min_seqlen_tensor is not None
        assert actual._max_seqlen_tensor is not None
        assert actual._min_seqlen == expected._min_seqlen
        assert actual._max_seqlen == expected._max_seqlen
        torch.testing.assert_close(actual.to_padded_tensor(-1), expected.to_padded_tensor(-1))


def test_packed_cpu_concat_does_not_materialize_row_views(monkeypatch):
    inputs = [_nested(_rows([2, 3, 4], "vector"), "vector") for _ in range(3)]
    expected = _legacy_concat(inputs)

    def unexpected_unbind(*args, **kwargs):
        raise AssertionError("Packed CPU concatenation must not unbind its input rows")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "unbind", unexpected_unbind)
        actual = tu.concat_nested_tensors(inputs)

    _assert_same(actual, expected)


def test_cpu_concat_is_independent_of_default_device():
    inputs = [_nested(_rows([2, 3], "vector"), "vector") for _ in range(2)]
    expected = _legacy_concat(inputs)
    with torch.device("meta"):
        actual = tu.concat_nested_tensors(inputs)
    assert actual.device.type == "cpu"
    _assert_same(actual, expected)


def test_one_row_per_input_keeps_row_reconstruction(monkeypatch):
    inputs = [_nested(_rows([3], "vector"), "vector") for _ in range(8)]
    expected = _legacy_concat(inputs)
    original = tu.nested_tensor_from_tensor_list
    calls = []

    def rebuild(rows, ragged_idx=None):
        calls.append(len(rows))
        return original(rows, ragged_idx=ragged_idx)

    monkeypatch.setattr(tu, "nested_tensor_from_tensor_list", rebuild)
    actual = tu.concat_nested_tensors(inputs)
    assert calls == [8]
    _assert_same(actual, expected)


def test_strided_offsets_view_preserves_source_storage():
    storage = torch.tensor([0, -100, 2, -100, 5, -100])
    offsets = storage[::2]
    inputs = [torch.nested.nested_tensor_from_jagged(torch.arange(5), offsets) for _ in range(2)]
    original = storage.clone()
    assert storage.untyped_storage().resizable()
    expected = _legacy_concat(inputs)
    actual = tu.concat_nested_tensors(inputs)
    _assert_same(actual, expected)
    assert storage.untyped_storage().resizable()
    assert actual.offsets().untyped_storage().resizable()
    torch.testing.assert_close(storage, original)
    actual.offsets()[1] = 0
    torch.testing.assert_close(storage, original)


def test_later_fallback_preserves_earlier_offset_storage():
    inputs = [
        _nested(_rows([2, 3], "last", torch.float32), "last"),
        _nested(_rows([4, 1], "last", torch.float64), "last"),
    ]
    assert inputs[0].offsets().untyped_storage().resizable()
    _assert_same(tu.concat_nested_tensors(inputs), _legacy_concat(inputs))
    assert inputs[0].offsets().untyped_storage().resizable()


@pytest.mark.parametrize("row_layout", ["vector", "first", "last", "four_dim"])
def test_concat_preserves_gradients_to_original_rows(row_layout):
    rows = [row.requires_grad_() for row in _rows([2, 4, 3, 1], row_layout)]
    reference_rows = [row.detach().clone().requires_grad_() for row in rows]
    inputs = [_nested(rows[:2], row_layout), _nested(rows[2:], row_layout)]
    reference_inputs = [_nested(reference_rows[:2], row_layout), _nested(reference_rows[2:], row_layout)]

    tu.concat_nested_tensors(inputs).values().square().sum().backward()
    _legacy_concat(reference_inputs).values().square().sum().backward()

    for row, reference_row in zip(rows, reference_rows, strict=True):
        assert row.grad is not None
        torch.testing.assert_close(row.grad, reference_row.grad, rtol=0, atol=0)


def test_concat_preserves_gradients_to_leaf_nested_tensors():
    inputs = [torch.nested.nested_tensor(_rows([2, 3], "vector"), layout=torch.jagged, requires_grad=True)]
    reference_inputs = [inputs[0].detach().clone().requires_grad_()]

    tu.concat_nested_tensors(inputs).values().square().sum().backward()
    _legacy_concat(reference_inputs).values().square().sum().backward()

    assert inputs[0].grad is not None
    _assert_same(inputs[0].grad, reference_inputs[0].grad)


@pytest.mark.parametrize("count", [1, 3])
def test_output_does_not_alias_input_storage(count):
    inputs = [_nested(_rows([2, 3], "vector"), "vector") for _ in range(count)]
    before = [tensor.values().clone() for tensor in inputs]
    output = tu.concat_nested_tensors(inputs)
    output.values().add_(1000)
    output.offsets()[1] = 0
    for tensor, original in zip(inputs, before, strict=True):
        torch.testing.assert_close(tensor.values(), original)
        torch.testing.assert_close(tensor.offsets(), torch.tensor([0, 2, 5]))


@pytest.mark.parametrize("row_layout", ["vector", "first", "last"])
def test_mixed_dtype_preserves_legacy_behavior(row_layout):
    inputs = [
        _nested(_rows([2, 3], row_layout, torch.float32), row_layout),
        _nested(_rows([4, 1], row_layout, torch.float64), row_layout),
    ]
    if row_layout == "vector":
        # as_nested_tensor rejects mixed dtypes for one-dimensional row inputs.
        with pytest.raises(RuntimeError, match="same dtype"):
            _legacy_concat(inputs)
        with pytest.raises(RuntimeError, match="same dtype"):
            tu.concat_nested_tensors(inputs)
    else:
        # The multi-dimensional legacy helper uses torch.cat's dtype promotion.
        _assert_same(tu.concat_nested_tensors(inputs), _legacy_concat(inputs))


@pytest.mark.parametrize("offsets", [[1, 3, 6], [0, 2, 4], [0, 4, 2, 5]])
def test_noncanonical_offsets_keep_row_reconstruction_path(offsets, monkeypatch):
    tensor = torch.nested.nested_tensor_from_jagged(torch.arange(5), torch.tensor(offsets))
    original = tu.nested_tensor_from_tensor_list
    called = []

    def rebuild(rows, ragged_idx=None):
        called.append(True)
        return original(rows, ragged_idx=ragged_idx)

    # A shifted, full-span offsets array is accepted by the legacy unbind path;
    # short or non-monotonic ranges fail there. Preserve both behaviors.
    if offsets == [1, 3, 6]:
        expected = _legacy_concat([tensor])
        monkeypatch.setattr(tu, "nested_tensor_from_tensor_list", rebuild)
        actual = tu.concat_nested_tensors([tensor])
        assert called == [True]
        _assert_same(actual, expected)
    else:
        with pytest.raises((RuntimeError, AssertionError)):
            _legacy_concat([tensor])
        with pytest.raises((RuntimeError, AssertionError)):
            tu.concat_nested_tensors([tensor])


def test_strided_nested_tensor_keeps_legacy_rejection():
    inputs = [torch.nested.nested_tensor(_rows([2, 3], "vector")) for _ in range(2)]
    # Strided NestedTensor does not support the shape access in the original public helper.
    with pytest.raises(RuntimeError, match="sizes"):
        _legacy_concat(inputs)
    with pytest.raises(RuntimeError, match="sizes"):
        tu.concat_nested_tensors(inputs)


def test_empty_batch_partitions_match_legacy_behavior():
    empty = torch.nested.nested_tensor_from_jagged(torch.empty(0), torch.tensor([0]))
    regular = _nested(_rows([2, 3, 1, 4], "vector", torch.float32), "vector")
    inputs = [empty, regular, empty]
    _assert_same(tu.concat_nested_tensors(inputs), _legacy_concat(inputs))


def test_all_empty_batches_keep_legacy_rejection():
    inputs = [torch.nested.nested_tensor_from_jagged(torch.empty(0), torch.tensor([0]))]
    with pytest.raises(AssertionError, match="at least one tensor"):
        _legacy_concat(inputs)
    with pytest.raises(AssertionError, match="at least one tensor"):
        tu.concat_nested_tensors(inputs)


def test_explicit_lengths_remain_rejected():
    tensor = torch.nested.nested_tensor_from_jagged(
        torch.arange(8), offsets=torch.tensor([0, 4, 8]), lengths=torch.tensor([2, 3])
    )
    with pytest.raises(AssertionError):
        tu.concat_nested_tensors([tensor])


def test_batch_data_collection_preserves_all_fields_and_first_metadata():
    batches = [
        tu.get_tensordict(
            tensor_dict={
                "log_probs": _nested(_rows([2 + rank, 4], "vector"), "vector"),
                "score": torch.tensor([rank, rank + 1]),
                "uid": [f"{rank}-a", f"{rank}-b"],
            },
            non_tensor_dict={"metrics": {"rank": rank}},
        )
        for rank in range(3)
    ]
    before = [batch["log_probs"].values().clone() for batch in batches]
    result = BatchData(batches).concat()

    assert len(result) == 6
    _assert_same(result["log_probs"], _legacy_concat([batch["log_probs"] for batch in batches]))
    torch.testing.assert_close(result["score"], torch.tensor([0, 1, 1, 2, 2, 3]))
    assert tu.get(result, "uid") == ["0-a", "0-b", "1-a", "1-b", "2-a", "2-b"]
    assert tu.get(result, "metrics") == {"rank": 0}
    for batch, original in zip(batches, before, strict=True):
        torch.testing.assert_close(batch["log_probs"].values(), original)
