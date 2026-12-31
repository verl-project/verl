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

from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.misc.py_functional import append_to_dict
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.seqlen_balancing import restore_dynamic_batch
from verl.workers.engine.utils import postprocess_batch_func

_GROUPS = [[2, 0], [3, 1]]
_FIELDS = {
    "log_probs": ("vector", torch.float32),
    "teacher_log_probs": ("teacher", torch.float64),
    "routed_experts": ("router", torch.int64),
    "position_ids": ("position", torch.int64),
    "layer_token_scores": ("deep", torch.float32),
}
_RAGGED_DIM = {"vector": 1, "teacher": 1, "router": 1, "position": 2, "deep": 3}


def _legacy_postprocess(output_lst, indices, data):
    """The original concatenate-then-restore implementation, including its validation."""
    use_dynamic_bsz = tu.get_non_tensor_data(data=data, key="use_dynamic_bsz", default=True)
    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    if pad_mode != DatasetPadMode.NO_PADDING:
        raise AssertionError("postprocess_batch_func only support NO_PADDING pad_mode")
    model_output = {}
    losses = []
    aggregated_metrics = {}
    for output in output_lst:
        if "model_output" in output:
            for key, value in output["model_output"].items():
                if key not in model_output:
                    model_output[key] = []
                model_output[key].append(value)
    for key, value in model_output.items():
        if pad_mode == DatasetPadMode.NO_PADDING:
            tensors = [tensor for nested in value for tensor in nested.unbind()]
            model_output[key] = tu.nested_tensor_from_tensor_list(
                tensors, ragged_idx=getattr(value[0], "_ragged_idx", value[0].dim() - 1)
            )
        else:
            raise NotImplementedError(f"pad_mode {pad_mode} not implemented")
        if use_dynamic_bsz:
            model_output[key] = restore_dynamic_batch(model_output[key], indices)
    for output in output_lst:
        if "loss" in output:
            losses.append(output["loss"])
    for output in output_lst:
        if "metrics" in output:
            append_to_dict(aggregated_metrics, output["metrics"])
    return {"model_output": model_output, "loss": losses, "metrics": aggregated_metrics}


def _data(dynamic=None, **metadata):
    if dynamic is not None:
        metadata["use_dynamic_bsz"] = dynamic
    return tu.get_tensordict(tensor_dict={}, non_tensor_dict=metadata)


def _rows(layout, lengths=(3, 0, 2, 5), dtype=torch.float64, requires_grad=False):
    rows = []
    for index, length in enumerate(lengths):
        shape = {
            "vector": (length,),
            "teacher": (length, 4),
            "router": (length, 2, 3),
            "position": (3, length),
            "deep": (2, 3, length),
        }[layout]
        size = 1
        for dimension in shape:
            size *= dimension
        row = torch.arange(size, dtype=dtype).reshape(shape) + index * 100
        rows.append(row.requires_grad_(requires_grad))
    return rows


def _micro_outputs(rows_by_key, layouts, groups=None):
    groups = _GROUPS if groups is None else groups
    outputs = []
    for rank, group in enumerate(groups):
        outputs.append(
            {
                "model_output": {
                    key: tu.nested_tensor_from_tensor_list(
                        [rows[index] for index in group], ragged_idx=_RAGGED_DIM[layouts[key]]
                    )
                    for key, rows in rows_by_key.items()
                },
                "loss": torch.tensor(float(rank)),
                "metrics": {"score": torch.tensor(rank), "items": [object(), object()], "nested": {"rank": rank}},
            }
        )
    # Metrics-only micro-batch records must not affect model-output ordering.
    outputs.append({"metrics": {"score": torch.tensor(9), "extra": object()}})
    return outputs


def _assert_nested_equal(actual, expected):
    assert actual.is_nested and expected.is_nested
    assert actual.layout == expected.layout
    assert actual.dtype == expected.dtype
    assert actual.device == expected.device
    assert actual.dim() == expected.dim()
    assert actual.shape[0] == expected.shape[0]
    assert actual._ragged_idx == expected._ragged_idx
    assert actual.is_contiguous() == expected.is_contiguous()
    torch.testing.assert_close(actual.values(), expected.values(), rtol=0, atol=0)
    torch.testing.assert_close(actual.offsets(), expected.offsets(), rtol=0, atol=0)
    for actual_row, expected_row in zip(actual.unbind(), expected.unbind(), strict=True):
        torch.testing.assert_close(actual_row, expected_row, rtol=0, atol=0)


def _assert_output_equal(actual, expected):
    assert list(actual) == list(expected)
    assert list(actual["model_output"]) == list(expected["model_output"])
    for key in expected["model_output"]:
        _assert_nested_equal(actual["model_output"][key], expected["model_output"][key])
    assert len(actual["loss"]) == len(expected["loss"])
    assert all(left is right for left, right in zip(actual["loss"], expected["loss"], strict=True))
    assert list(actual["metrics"]) == list(expected["metrics"])
    for key, values in expected["metrics"].items():
        assert len(actual["metrics"][key]) == len(values)
        assert all(left is right for left, right in zip(actual["metrics"][key], values, strict=True))


def _capture(fn, outputs, indices, data):
    try:
        return fn(outputs, indices, data), None
    except Exception as exc:
        return None, (type(exc), str(exc))


def _assert_captured_equal(actual, expected):
    assert actual[1] == expected[1]
    if expected[1] is None:
        _assert_output_equal(actual[0], expected[0])


@pytest.mark.parametrize("dynamic", [None, True, False], ids=["default-dynamic", "dynamic", "static"])
def test_postprocess_preserves_multifield_rows_and_metadata(dynamic):
    rows = {key: _rows(layout, dtype=dtype) for key, (layout, dtype) in _FIELDS.items()}
    layouts = {key: layout for key, (layout, _dtype) in _FIELDS.items()}
    outputs = _micro_outputs(rows, layouts)
    data = _data(dynamic)
    expected = _legacy_postprocess(outputs, _GROUPS, data)
    actual = postprocess_batch_func(outputs, _GROUPS, data)
    _assert_output_equal(actual, expected)
    order = [index for group in _GROUPS for index in group] if dynamic is False else list(range(4))
    for key, original_rows in rows.items():
        for row, index in zip(actual["model_output"][key].unbind(), order, strict=True):
            torch.testing.assert_close(row, original_rows[index], rtol=0, atol=0)


def test_postprocess_copies_output_values_and_offsets():
    rows = {"score": _rows("teacher")}
    outputs = _micro_outputs(rows, {"score": "teacher"})
    inputs = [output["model_output"]["score"] for output in outputs if "model_output" in output]
    values_before = [tensor.values().clone() for tensor in inputs]
    offsets_before = [tensor.offsets().clone() for tensor in inputs]
    result = postprocess_batch_func(outputs, _GROUPS, _data())["model_output"]["score"]
    result.values().add_(1000)
    result.offsets()[1] = 0
    for tensor, values, offsets in zip(inputs, values_before, offsets_before, strict=True):
        torch.testing.assert_close(tensor.values(), values)
        torch.testing.assert_close(tensor.offsets(), offsets)


@pytest.mark.parametrize("empty_record", [False, True])
def test_no_model_output_does_not_read_indices(empty_record):
    class UnreadableIndices:
        def __iter__(self):
            raise AssertionError("Indices must not be read when no model output exists")

    outputs = [] if empty_record else [{"loss": object(), "metrics": {"items": [object()]}, "model_output": {}}]
    for indices in (None, UnreadableIndices()):
        _assert_output_equal(
            postprocess_batch_func(outputs, indices, _data()), _legacy_postprocess(outputs, indices, _data())
        )


@pytest.mark.parametrize(
    "kind", ["short", "long", "duplicate", "negative", "out-of-range", "tuple", "tensor", "iterator", "none"]
)
def test_nonstandard_indices_preserve_legacy_results_and_errors(kind):
    rows = {"score": _rows("vector")}
    outputs = _micro_outputs(rows, {"score": "vector"})

    def make_indices():
        return {
            "short": lambda: [[0], [1, 2]],
            "long": lambda: [[0, 1], [2, 3, 4]],
            "duplicate": lambda: [[0, 0], [2, 3]],
            "negative": lambda: [[-1, 0], [1, 2]],
            "out-of-range": lambda: [[0, 1], [2, 4]],
            "tuple": lambda: ((2, 0), (3, 1)),
            "tensor": lambda: torch.tensor(_GROUPS),
            "iterator": lambda: iter(_GROUPS),
            "none": lambda: None,
        }[kind]()

    expected = _capture(_legacy_postprocess, outputs, make_indices(), _data())
    actual = _capture(postprocess_batch_func, outputs, make_indices(), _data())
    _assert_captured_equal(actual, expected)


@pytest.mark.parametrize("layout", ["vector", "teacher"])
def test_mixed_dtype_preserves_rejection_or_promotion(layout):
    first_rows = _rows(layout, lengths=(2, 3), dtype=torch.float32)
    second_rows = _rows(layout, lengths=(4, 1), dtype=torch.float64)
    outputs = [
        {"model_output": {"score": tu.nested_tensor_from_tensor_list(rows, ragged_idx=1)}}
        for rows in (first_rows, second_rows)
    ]
    expected = _capture(_legacy_postprocess, outputs, _GROUPS, _data())
    actual = _capture(postprocess_batch_func, outputs, _GROUPS, _data())
    if layout == "teacher":
        assert expected[1] is None and expected[0]["model_output"]["score"].dtype == torch.float64
    _assert_captured_equal(actual, expected)


@pytest.mark.parametrize("mixed_first", [True, False])
def test_mixed_and_homogeneous_fields_match_legacy(mixed_first):
    outputs = []
    for rank, dtype in enumerate((torch.float32, torch.float64)):
        mixed = tu.nested_tensor_from_tensor_list(_rows("teacher", dtype=dtype), ragged_idx=1)
        score = tu.nested_tensor_from_tensor_list(_rows("vector"), ragged_idx=1)
        fields = {"mixed": mixed, "score": score} if mixed_first else {"score": score, "mixed": mixed}
        outputs.append({"model_output": fields, "metrics": {"rank": rank}})
    indices = [[4, 0, 7, 1], [6, 3, 5, 2]]
    _assert_output_equal(
        postprocess_batch_func(outputs, indices, _data()), _legacy_postprocess(outputs, indices, _data())
    )


@pytest.mark.parametrize("kind", ["noncontiguous-jagged", "strided"])
def test_nonstandard_input_layouts_match_legacy(kind):
    outputs = []
    for rank in range(2):
        if kind == "noncontiguous-jagged":
            values = (torch.arange(12, dtype=torch.float64) + rank * 100)[::2]
            tensor = torch.nested.nested_tensor_from_jagged(values, torch.tensor([0, 2, 6]))
            assert not tensor.is_contiguous()
        else:
            tensor = torch.nested.nested_tensor(_rows("vector", lengths=(2, 4)), layout=torch.strided)
        outputs.append({"model_output": {"score": tensor}})
    _assert_output_equal(
        postprocess_batch_func(outputs, _GROUPS, _data()), _legacy_postprocess(outputs, _GROUPS, _data())
    )


def test_all_zero_length_rows_match_legacy():
    layouts = {"score": "vector", "teacher": "teacher", "position": "position"}
    rows = {key: _rows(layout, lengths=(0, 0, 0, 0)) for key, layout in layouts.items()}
    outputs = _micro_outputs(rows, layouts)
    _assert_output_equal(
        postprocess_batch_func(outputs, _GROUPS, _data()), _legacy_postprocess(outputs, _GROUPS, _data())
    )


def test_missing_model_output_field_preserves_length_error():
    rows = {"score": _rows("vector"), "partial": _rows("teacher")}
    outputs = _micro_outputs(rows, {"score": "vector", "partial": "teacher"})
    del outputs[1]["model_output"]["partial"]
    expected = _capture(_legacy_postprocess, outputs, _GROUPS, _data())
    actual = _capture(postprocess_batch_func, outputs, _GROUPS, _data())
    assert expected[1] == (AssertionError, "4 vs. 2")
    _assert_captured_equal(actual, expected)


@pytest.mark.parametrize("dynamic", [True, False])
def test_postprocess_preserves_gradients_to_original_rows(dynamic):
    layouts = {"score": "vector", "teacher": "teacher", "position": "position", "deep": "deep"}
    rows = {key: _rows(layout, requires_grad=True) for key, layout in layouts.items()}
    reference_rows = {key: [row.detach().clone().requires_grad_() for row in values] for key, values in rows.items()}
    outputs = _micro_outputs(rows, layouts)
    reference_outputs = _micro_outputs(reference_rows, layouts)
    actual = postprocess_batch_func(outputs, _GROUPS, _data(dynamic))
    expected = _legacy_postprocess(reference_outputs, _GROUPS, _data(dynamic))
    for key in layouts:
        _assert_nested_equal(actual["model_output"][key], expected["model_output"][key])
    sum(value.values().square().sum() for value in actual["model_output"].values()).backward()
    sum(value.values().square().sum() for value in expected["model_output"].values()).backward()
    for key in layouts:
        for row, reference in zip(rows[key], reference_rows[key], strict=True):
            assert row.grad is not None and reference.grad is not None
            torch.testing.assert_close(row.grad, reference.grad, rtol=0, atol=0)


def test_unsupported_padding_keeps_legacy_assertion():
    data = _data(pad_mode=DatasetPadMode.RIGHT)
    expected = _capture(_legacy_postprocess, [], None, data)
    actual = _capture(postprocess_batch_func, [], None, data)
    assert expected[1] is not None and expected[1][0] is AssertionError
    _assert_captured_equal(actual, expected)
