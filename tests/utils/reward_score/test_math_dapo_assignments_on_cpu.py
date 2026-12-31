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

"""CPU tests for scoring answers with multiple assignments."""

import pytest

from verl.experimental.reward_loop.reward_score.math_dapo import compute_score


@pytest.mark.parametrize(
    "answer, ground_truth, expected_correct",
    [
        ("x=1, y=3", "x=1,y=3", True),
        ("x=2, y=3", "x=1,y=3", False),
        ("x=1, y=4", "x=1,y=3", False),
        ("y=3", "x=1,y=3", False),
        ("x=3", "3", True),
        ("x=1,234", "1234", True),
        ("x=y=3", "3", True),
        (r"\boxed{x=1,y=3}", "x=1,y=3", True),
        (r"\boxed{x=2,y=3}", r"\boxed{x=1,y=3}", False),
        (r"\boxed{x=\frac{1}{2}}; \boxed{y=3}", r"x=\frac{1}{2},y=3", True),
        (r"\boxed{x=\frac{1}{2}}; \boxed{y=3}", r"\boxed{x=\frac{2}{3}}; \boxed{y=3}", False),
        ("P(X=1,Y=2)=0.5", "0.5", True),
        ("P(X=1,Y=2)=0.5", "0.4", False),
        ("P(X=1 and Y=2)=0.5", "0.5", True),
        ("f(X=1;Y=2)=7", "7", True),
        ("f([X=1,Y=2])=7", "7", True),
        ("x=P(X=1,Y=2),y=3", "x=P(X=2,Y=2),y=3", False),
        ("$x=1$, y=3", "x=1,y=3", True),
        ("$x=1$, y=4", "$x=1$, y=3", False),
        ("x=2, $y=3$", "x=1, $y=3$", False),
        ("$x=1$, $y=3$", "$x=1, y=3$", True),
        ("x=1, y_{1}=3", "x=1,y_{1}=3", True),
        ("x=2, y_{1}=3", "x=1,y_{1}=3", False),
        (r"x=1, \beta=3", r"x=1,\beta=3", True),
        (r"x=2, \beta=3", r"x=1,\beta=3", False),
        ("The value is $3$.", "3", True),
    ],
)
def test_compute_score_assignments(answer, ground_truth, expected_correct):
    result = compute_score(f"Answer: {answer}", ground_truth)
    assert result["acc"] is expected_correct
    assert result["score"] == (1.0 if expected_correct else -1.0)


@pytest.mark.parametrize(
    "answer_format",
    [
        "x=%s, y=%s",
        "x=%s; y=%s",
        "x = %s and y = %s",
        "x=%s, and y=%s",
        "$x=%s$ $y=%s$",
        "$x=%s$$y=%s$",
        r"\boxed{x=%s}; \boxed{y=%s}",
        r"\boxed{x=%s}\quad \boxed{y=%s}",
        r"\boxed{x=%s}\;\boxed{y=%s}",
        "The values are $x=%s$ and $y=%s$.",
        "(x=%s,y=%s)",
        "((x=%s,y=%s))",
        r"\left(x=%s,y=%s\right)",
        r"\left[ (x=%s\;\,y=%s) \right]",
        r"\left\{x=%s,y=%s\right\}",
        r"\boxed{[ (x=%s, y=%s) ]}",
        "[x=%s; y=%s]",
        "{x=%s, y=%s}",
        r"x=%s,\!y=%s",
        r"x=%s,\quad y=%s",
        r"x=%s\quad y=%s",
        r"x=%s;\qquad y=%s",
        r"x=%s,\textbf{y}=%s",
        r"x=%s,\overline{y}=%s",
        r"x=%s,\text{and } y=%s",
        r"x=%s \text{and} y=%s",
        "The values are $x=%s, y=%s$.",
        "$x=%s$, y=%s",
        "x=%s, $y=%s$",
        "$x=%s$, $y=%s$",
        r"$x=%s$,\text{and } $y=%s$",
        r"The values are $x=%s,\text{and } y=%s$.",
    ],
)
@pytest.mark.parametrize(
    "values, expected_score",
    [(("1", "3"), 1.0), (("2", "3"), -1.0), (("1", "4"), -1.0)],
)
def test_compute_score_assignment_format(answer_format, values, expected_score):
    answer = answer_format % values
    assert compute_score(f"Answer: {answer}", "x=1,y=3")["score"] == expected_score
    formatted_ground_truth = answer_format % ("1", "3")
    assert compute_score(f"Answer: {answer}", formatted_ground_truth)["score"] == expected_score


@pytest.mark.parametrize(
    "answer, ground_truth",
    [
        (r"x=2,\textbf{y}=3", r"x=1,\textbf{y}=3"),
        (r"x=2,\overline{y}=3", r"x=1,\overline{y}=3"),
        (r"x=2,\text{and } y=3", r"x=1,\text{and } y=3"),
        ("$x=1, y=3$, z=5", "$x=1, y=3$, z=4"),
        ("x=2, $y=3, z=4$", "x=1, $y=3, z=4$"),
    ],
)
def test_compute_score_compares_assignments_on_both_sides(answer, ground_truth):
    assert compute_score(f"Answer: {answer}", ground_truth)["score"] == -1.0


@pytest.mark.parametrize(
    "answer, ground_truth, expected_score",
    [
        ("a = 1, b = 3", "a=1,b=3", 1.0),
        ("x=2, a = 3", "x=1, a = 3", -1.0),
        (r"x=2,\text{y}=3", r"x=1,\text{y}=3", -1.0),
        (r"x=1,\text{y}=3", "x=1,y=3", 1.0),
        (r"x=2,\;y=3", r"x=1,\;y=3", -1.0),
        ("x=1,000, y=3", "x=1000,y=3", 1.0),
        ("x=-1,234,567, y=3", "x=-1234567,y=3", 1.0),
        ("x=1,000.25, y_1=3", "x=1000.25,y_1=3", 1.0),
        ("x=1,23, y=3", "x=123,y=3", -1.0),
        ("The values are $x=1$, $y=3$.", "x=1,y=3", 1.0),
        ("The values are $x=2$, $y=3$.", "x=1,y=3", -1.0),
        ("a number", "number", 1.0),
        ("x=a + 1,y=3", "x=+1,y=3", -1.0),
        ("x=1,y=3", "x=1,ycm=3", -1.0),
        ("x=1,ysquare=3", "x=1,y=3", -1.0),
        ("x=1,ycm=3 cm", "x=1,ycm=3", 1.0),
        (r"x=1,y=\sin 2 x", r"x=1,y=\sin 2x", 1.0),
        (r"u=1,v=\hat xy", r"u=1,v=\hat{xy}", -1.0),
    ],
)
def test_assignment_normalization(answer, ground_truth, expected_score):
    assert compute_score(f"Answer: {answer}", ground_truth)["score"] == expected_score


@pytest.mark.parametrize(
    "answer, ground_truth",
    [
        ("y=3, x=1", "x=1, y=3"),
        ("x=1,m=3 cm", "m=3,x=1"),
        ("x=1,y=exp(2)", "y=exp(2),x=1"),
        (r"x=1,y=\sin t", r"y=\sin t,x=1"),
        ("x_{1}=1,y=x_2", "y=x_2,x_{1}=1"),
        ("a=1,b=tan(2)", "b=tan(2),a=1"),
        (r"a=3, b=\frac{1}{2}", r"b=\frac{1}{2} and a=3"),
        ("z=5; y=3 and x=1", "x=1, y=3, z=5"),
        ("$y=3$ $x=1$", "$x=1$, $y=3$"),
        (r"\boxed{y=3, x=1,000}", "x=1000, y=3"),
        (r"\beta=3; y_{1}=(1,2)", r"y_{1}=(1,2),\beta=3"),
    ],
)
def test_independent_assignments_ignore_order(answer, ground_truth):
    assert compute_score(f"Answer: {answer}", ground_truth)["score"] == 1.0


@pytest.mark.parametrize(
    "answer, ground_truth",
    [
        ("y=3; x=2", "x=1, y=3"),
        ("x=1; x=2", "x=2; x=1"),
        ("x=1 and y=2x", "y=2x and x=1"),
        ("x=1,y=exp(x)", "y=exp(x),x=1"),
        (r"x=1,y=\sin x", r"y=\sin x,x=1"),
        (r"x=1,y=\sin 2x", r"y=\sin 2x,x=1"),
        (r"x=1,y=\sin 2 x", r"y=\sin 2 x,x=1"),
        (r"x=1,y=\sin2x", r"y=\sin2x,x=1"),
        (r"x=1,y=\cos x", r"y=\cos x,x=1"),
        (r"x=1,y=\log x", r"y=\log x,x=1"),
        (r"x=1,y=\sqrtx", r"y=\sqrtx,x=1"),
        (r"x=1,y=\fracx2", r"y=\fracx2,x=1"),
        ("x_{1}=1,y=x_1", "y=x_1,x_{1}=1"),
        ("x_1=1,y=x_{1}", "y=x_{1},x_1=1"),
        ("x=1,y=xy", "y=xy,x=1"),
        ("z=xy,y=3", "y=3,z=xy"),
        (r"x=1,y=\frac{x}{2}", r"y=\frac{x}{2},x=1"),
        (r"\beta=3,y=2\beta", r"y=2\beta,\beta=3"),
        ("x=y+1,y=3", "y=3,x=y+1"),
        ("x=1,y=z=3", "y=z=3,x=1"),
        ("x=(1;2),y=3", "x=(1,2),y=3"),
        ("1 and 2", "12"),
        ("1;2", "12"),
    ],
)
def test_preserve_order_and_separators_outside_independent_assignments(answer, ground_truth):
    assert compute_score(f"Answer: {answer}", ground_truth)["score"] == -1.0


@pytest.mark.parametrize("answer, expected_score", [("x=1,y=3", 1.0), ("y=3, x=2", -1.0)])
def test_boxed_and_labeled_assignments_share_vote_and_score(answer, expected_score):
    gt = "y=3, x=1"
    labeled = compute_score(f"Answer: {answer}", gt)
    boxed = compute_score(rf"\boxed{{{answer}}}", gt)
    assert boxed == labeled
    assert boxed["score"] == expected_score


def test_boxed_assignment_fallback_preserves_strict_and_scalar_comparison():
    strict = compute_score(r"\boxed{y=3,x=1}", "x=1,y=3", strict_box_verify=True)
    assert strict == {"score": -1.0, "acc": False, "pred": "y=3,x=1"}
    assert compute_score(r"\boxed{x=3}", "3")["score"] == -1.0
