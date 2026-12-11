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

import struct
import warnings
from collections.abc import Mapping

import numpy as np
import pytest

from verl.trainer.ppo import metric_utils as mu


def _legacy_bootstrap_metric(data, subset_size, reduce_fns, n_bootstrap=1000, seed=42):
    """The original reducer-major, sample-by-sample implementation."""
    np.random.seed(seed)
    data_np = np.array(data, dtype=object)
    n_data = len(data_np)
    bootstrap_idxs = np.random.choice(n_data, size=(n_bootstrap, subset_size), replace=True)
    n_fns = len(reduce_fns)
    metric_results = np.empty((n_fns, n_bootstrap), dtype=np.float64)
    for fn_idx, reduce_fn in enumerate(reduce_fns):
        for boot_idx in range(n_bootstrap):
            sample = data_np[bootstrap_idxs[boot_idx]]
            metric_results[fn_idx, boot_idx] = reduce_fn(sample)
    return [(float(np.mean(metric_results[fn_idx])), float(np.std(metric_results[fn_idx]))) for fn_idx in range(n_fns)]


def _capture_call(fn, **kwargs):
    np.random.seed(917)
    result = None
    error = None
    with warnings.catch_warnings():
        # NaN/Inf and zero-bootstrap cases intentionally retain NumPy's results.
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            result = fn(**kwargs)
        except Exception as exc:
            error = (type(exc), str(exc))
    state = np.random.get_state()
    next_draw = np.random.random(8)
    return result, error, state, next_draw


def _assert_float_bits_equal(actual, expected):
    # Comparing bits also checks signed zero and NaN results without tolerances.
    actual_bits = np.asarray(actual, dtype=np.float64).view(np.uint64)
    expected_bits = np.asarray(expected, dtype=np.float64).view(np.uint64)
    np.testing.assert_array_equal(actual_bits, expected_bits)


def _assert_rng_and_error_equal(actual, expected):
    assert actual[1] == expected[1]
    actual_state, expected_state = actual[2], expected[2]
    assert actual_state[0] == expected_state[0]
    np.testing.assert_array_equal(actual_state[1], expected_state[1])
    assert actual_state[2:4] == expected_state[2:4]
    _assert_float_bits_equal(actual_state[4], expected_state[4])
    _assert_float_bits_equal(actual[3], expected[3])


def _assert_bootstrap_equal(actual, expected):
    _assert_rng_and_error_equal(actual, expected)
    if expected[1] is None:
        _assert_float_bits_equal(actual[0], expected[0])


@pytest.mark.parametrize(
    "data,reduce_fns",
    [
        pytest.param([1.5, -2, 4.25, 4.25, True, False], [np.min, np.max, np.min], id="mixed-scalars-duplicates"),
        pytest.param([True, False, True], [np.max, np.min], id="bool"),
        pytest.param([2**60 + 127, 2**60 + 129, -(2**60)], [np.max, np.min], id="large-int-comparisons"),
        pytest.param([float("nan"), float("inf"), -float("inf"), 2.0], [np.max, np.min], id="nan-inf"),
        pytest.param([-0.0, 0.0, -0.0], [np.min, np.max], id="signed-zero"),
        pytest.param([[1, 4], [2, 3], [-1, 5]], [np.max, np.min], id="nested-rows-fallback"),
    ],
)
def test_extrema_match_legacy_results_and_rng(data, reduce_fns):
    kwargs = dict(data=data, subset_size=5, reduce_fns=reduce_fns, n_bootstrap=37, seed=53)
    expected = _capture_call(_legacy_bootstrap_metric, **kwargs)
    actual = _capture_call(mu.bootstrap_metric, **kwargs)
    assert expected[1] is None
    _assert_bootstrap_equal(actual, expected)


@pytest.mark.parametrize(
    "data",
    [
        pytest.param([float("nan"), 1.0, 2.0], id="mixed-nan"),
        pytest.param([float("nan")] * 3, id="all-nan"),
        pytest.param([struct.unpack(">d", struct.pack(">Q", 0x7FF0000000000001))[0], 1.0, 2.0], id="signaling-nan"),
    ],
)
@pytest.mark.parametrize("invalid", ["call", "raise"])
def test_nan_error_policy_preserves_callbacks_exceptions_and_rng(data, invalid):
    kwargs = dict(data=data, subset_size=3, reduce_fns=[np.max, np.min], n_bootstrap=11, seed=29)
    previous_handler = np.geterrcall()
    observations = []
    callback_events = []
    try:
        for fn in (_legacy_bootstrap_metric, mu.bootstrap_metric):
            events = []

            def record_error(error, flag, events=events):
                # Error callbacks may have observable effects beyond reporting.
                events.append((error, flag, np.random.random()))

            np.seterrcall(record_error)
            with np.errstate(invalid=invalid):
                observations.append(_capture_call(fn, **kwargs))
            callback_events.append(events)
    finally:
        np.seterrcall(previous_handler)

    assert callback_events[1] == callback_events[0]
    _assert_bootstrap_equal(observations[1], observations[0])


@pytest.mark.parametrize(
    "data,subset_size,n_bootstrap,reduce_fns,error_type",
    [
        pytest.param([], 1, 3, [np.max], ValueError, id="empty-population"),
        pytest.param([], 0, 3, [np.max], ValueError, id="empty-population-empty-samples"),
        pytest.param([1, 2], 0, 3, [np.min, np.max], ValueError, id="empty-samples"),
        pytest.param([1, 2], 0, 0, [np.max], None, id="zero-bootstrap-empty-samples"),
        pytest.param([1, 2], 2, 0, [np.max, np.min], None, id="zero-bootstrap"),
        pytest.param([1, 2], 3, 7, [], None, id="no-reducers-still-samples"),
        pytest.param([], 0, 3, [], None, id="empty-population-no-reducers"),
        pytest.param([], 2, 0, [np.max], None, id="empty-population-zero-bootstrap"),
    ],
)
def test_empty_inputs_keep_legacy_results_errors_and_rng(data, subset_size, n_bootstrap, reduce_fns, error_type):
    kwargs = dict(data=data, subset_size=subset_size, reduce_fns=reduce_fns, n_bootstrap=n_bootstrap, seed=7)
    expected = _capture_call(_legacy_bootstrap_metric, **kwargs)
    actual = _capture_call(mu.bootstrap_metric, **kwargs)
    assert (expected[1][0] if expected[1] is not None else None) is error_type
    _assert_bootstrap_equal(actual, expected)


@pytest.mark.parametrize(
    "subset_size,n_bootstrap",
    [pytest.param(16384, 5, id="four-rows-plus-tail"), pytest.param(65537, 2, id="one-row-exceeds-limit")],
)
def test_chunk_boundaries_preserve_single_choice_and_rng(monkeypatch, subset_size, n_bootstrap):
    kwargs = dict(data=[-3.5, 0.0, 2, 9.25], subset_size=subset_size, reduce_fns=[np.min, np.max, np.max])
    kwargs.update(n_bootstrap=n_bootstrap, seed=19)
    expected = _capture_call(_legacy_bootstrap_metric, **kwargs)
    original_choice = np.random.choice
    calls = []

    def choice(*args, **choice_kwargs):
        calls.append((args, choice_kwargs))
        return original_choice(*args, **choice_kwargs)

    monkeypatch.setattr(np.random, "choice", choice)
    actual = _capture_call(mu.bootstrap_metric, **kwargs)
    assert calls == [((4,), {"size": (n_bootstrap, subset_size), "replace": True})]
    assert expected[1] is None
    _assert_bootstrap_equal(actual, expected)


def test_custom_callbacks_keep_order_object_samples_and_rng_consumption():
    def reducers(events):
        def make_reducer(label):
            def reduce(sample):
                assert sample.dtype == object
                assert sample.shape == (3,)
                draw = np.random.random()
                events.append((label, tuple(sample), draw))
                return float(np.sum(sample)) + draw

            return reduce

        return [make_reducer("first"), np.max, make_reducer("last")]

    kwargs = dict(data=[1, -2.5, 4.0], subset_size=3, n_bootstrap=7, seed=41)
    reference_events = []
    expected = _capture_call(_legacy_bootstrap_metric, reduce_fns=reducers(reference_events), **kwargs)
    actual_events = []
    actual = _capture_call(mu.bootstrap_metric, reduce_fns=reducers(actual_events), **kwargs)
    assert expected[1] is None
    assert [event[0] for event in reference_events] == ["first"] * 7 + ["last"] * 7
    assert actual_events == reference_events
    _assert_bootstrap_equal(actual, expected)


class _ObservedIndices(np.ndarray):
    """Expose whether fallback callbacks still receive separately gathered rows."""

    def __array_finalize__(self, source):
        self.accesses = getattr(source, "accesses", None)

    def __getitem__(self, key):
        if self.accesses is not None:
            self.accesses.append(key)
        return super().__getitem__(key)


@pytest.mark.parametrize("kind", ["numpy-scalar", "float-subclass", "int-subclass", "custom-object"])
def test_non_builtin_scalars_keep_fallback_and_conversion_order(monkeypatch, kind):
    events = []

    class ObservedFloat(float):
        def __ge__(self, other):
            events.append(("ge", float.__float__(self)))
            return super().__ge__(other)

        def __le__(self, other):
            events.append(("le", float.__float__(self)))
            return super().__le__(other)

        def __float__(self):
            events.append(("float", float.__float__(self)))
            return float.__float__(self)

    class ObservedInt(int):
        def __float__(self):
            events.append(("float", int(self)))
            return int.__float__(self)

    class Scalar:
        def __init__(self, value):
            self.value = value

        def __ge__(self, other):
            events.append(("ge", self.value, other.value))
            return self.value >= other.value

        def __le__(self, other):
            events.append(("le", self.value, other.value))
            return self.value <= other.value

        def __float__(self):
            events.append(("float", self.value))
            return float(self.value)

    scalar_type = {
        "numpy-scalar": np.float64,
        "float-subclass": ObservedFloat,
        "int-subclass": ObservedInt,
        "custom-object": Scalar,
    }[kind]
    data = [scalar_type(value) for value in [1, -2, 4]]
    accesses = []
    original_choice = np.random.choice

    def choice(*args, **kwargs):
        indices = original_choice(*args, **kwargs).view(_ObservedIndices)
        indices.accesses = accesses
        return indices

    monkeypatch.setattr(np.random, "choice", choice)
    kwargs = dict(data=data, subset_size=4, reduce_fns=[np.max, np.min], n_bootstrap=5, seed=17)
    expected = _capture_call(_legacy_bootstrap_metric, **kwargs)
    reference_events = list(events)
    assert accesses == list(range(5)) * 2
    events.clear()
    accesses.clear()
    actual = _capture_call(mu.bootstrap_metric, **kwargs)
    assert expected[1] is None
    assert accesses == list(range(5)) * 2
    assert events == reference_events
    if kind == "custom-object":
        assert sum(event[0] == "float" for event in events) == 10
    _assert_bootstrap_equal(actual, expected)


def _assert_metric_dict_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for key in expected:
        if isinstance(expected[key], Mapping):
            _assert_metric_dict_equal(actual[key], expected[key])
        else:
            _assert_float_bits_equal(actual[key], expected[key])


def test_process_validation_metrics_matches_legacy_with_votes_failures_and_singletons(monkeypatch):
    kwargs = dict(
        data_sources=["math"] * 7 + ["reward_only"] * 3,
        sample_uids=["a"] * 4 + ["b"] * 2 + ["single", "c", "c", "single"],
        infos_dict={
            "acc": [1.0, 0.0, None, 1.0, 1.0, None, 0.0, None, None, None],
            "score": [0.2, 0.8, -0.2, 0.4, 1.0, None, 0.7, 3.0, -1.0, 0.5],
            "pred": ["A", "A", "B", "C", "A", None, "Z", "L", "L", "Z"],
        },
        expected_acc_counts={
            ("math", "a"): 6,
            ("math", "b"): 3,
            ("math", "single"): 1,
            ("math", "missing"): 2,
            ("reward_only", "missing"): 3,
        },
        seed=31,
    )
    with monkeypatch.context() as patch:
        patch.setattr(mu, "bootstrap_metric", _legacy_bootstrap_metric)
        expected = _capture_call(mu.process_validation_metrics, **kwargs)
    actual = _capture_call(mu.process_validation_metrics, **kwargs)
    assert expected[1] is None
    _assert_rng_and_error_equal(actual, expected)
    _assert_metric_dict_equal(actual[0], expected[0])
    assert "maj@4/mean" in actual[0]["math"]["score"]
    assert "mean@1" in actual[0]["math"]["score"]
    assert "mean@6" in actual[0]["math"]["acc"]
    assert "acc_success_only" in actual[0]["math"]
    assert "acc" not in actual[0]["reward_only"]
