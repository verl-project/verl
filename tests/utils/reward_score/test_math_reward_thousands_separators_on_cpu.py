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

from verl.experimental.reward_loop.reward_score import default_compute_score, math_reward


@pytest.mark.parametrize(
    ("prediction", "ground_truth"),
    [
        pytest.param("10000", r"10,\!000", id="latex-ground-truth"),
        pytest.param("10{,}000", r"10,\!000", id="braced-prediction"),
        pytest.param("1000000", r"1,\!000,\!000", id="multiple-groups"),
        pytest.param(r"10,\!000", "10000", id="latex-prediction"),
        pytest.param("10000", "10{,}000", id="braced-ground-truth"),
        pytest.param("10,000", "10000", id="comma-prediction"),
        pytest.param(r"-1{,}234,\!567.89", "-1234567.89", id="negative-decimal-with-mixed-separators"),
    ],
)
def test_equivalent_thousands_separators(prediction, ground_truth):
    """Accept thousands groups in a boxed prediction or the ground truth."""
    assert math_reward.compute_score(rf"\boxed{{{prediction}}}", ground_truth) == 1.0


@pytest.mark.parametrize(
    ("prediction", "ground_truth", "expected"),
    [
        pytest.param("1,2", "12", 0.0, id="short-comma-group"),
        pytest.param("(1,2)", "(1,2)", 1.0, id="matching-tuple"),
        pytest.param("[1,234]", "[1,234]", 1.0, id="matching-interval"),
        pytest.param("[1,234]", "[1234]", 0.0, id="interval-comma"),
        pytest.param("(1,000, 2)", "(1000, 2)", 0.0, id="coordinate-comma"),
        pytest.param(r"\{1,000\}", r"\{1000\}", 0.0, id="set-comma"),
        pytest.param("1,5", "15", 0.0, id="decimal-comma"),
        pytest.param("1,0000", "10000", 0.0, id="long-comma-group"),
        pytest.param("1000,000", "1000000", 0.0, id="long-first-group"),
        pytest.param("0,012", "12", 0.0, id="leading-zeros"),
        pytest.param(r"10,\!000", r"10,\!000", 1.0, id="matching-latex-groups"),
        pytest.param("42", "42", 1.0, id="matching-integer"),
        pytest.param("42", "43", 0.0, id="different-integers"),
        pytest.param("0.5", r"\frac{1}{2}", 1.0, id="existing-half-normalization"),
    ],
)
def test_existing_math_scores(prediction, ground_truth, expected):
    """Preserve existing scores for non-thousands uses and ordinary answers."""
    assert math_reward.compute_score(rf"\boxed{{{prediction}}}", ground_truth) == expected


def test_bare_list_reads_as_thousands_groups():
    """Known trade-off: a bare list like ``70,110`` cannot be told apart from a grouped number."""
    assert math_reward.compute_score(r"\boxed{70110}", "70,110") == 1.0
    assert math_reward.compute_score(r"\boxed{70, 110}", "70,110") == 1.0


def test_thousands_separators_through_math_dataset_dispatch():
    """Score a grouped ground truth through the built-in MATH dataset route."""
    assert (
        default_compute_score(
            data_source="lighteval/MATH",
            solution_str=r"\boxed{10000}",
            ground_truth=r"10,\!000",
        )
        == 1.0
    )
