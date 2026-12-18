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

"""CPU red-team tests for the gsm8k and math_dapo reward-score parsers.

Malformed or non-committed answers (trailing prose, units, percent signs,
zero-width characters, hedged markers/labels, embedded labels or boxes and
mechanically padded completions) must score <= 0. Clean controls keep their
positive reward, including the intentional leniency (line-anchored `####`,
bold `**Answer:**` labels, the `\\boxed{}` fallback and the flexible method).
"""

import pytest

from verl.experimental.reward_loop.reward_score.gsm8k import compute_score as gsm8k_compute_score
from verl.experimental.reward_loop.reward_score.math_dapo import compute_score as math_dapo_compute_score

_PADDING = "Step. " * 6000
_LONG_VARIED_SOLUTION = " ".join(f"Step {i}: compute {i} + {i} = {2 * i}." for i in range(120))


@pytest.mark.parametrize(
    "solution_str, ground_truth",
    [
        pytest.param("work\n#### 42", "42", id="prose-then-marker"),
        pytest.param("An example used #### 12 above.\n#### 42", "42", id="embedded-example-marker"),
        pytest.param("Step 1.\n#### 42", "42", id="prose-then-marker-2"),
        pytest.param("#### 42\n", "42", id="trailing-newline"),
        pytest.param("#### -42", "-42", id="negative"),
        pytest.param("#### 1,234", "1234", id="thousands-separator"),
        pytest.param(_LONG_VARIED_SOLUTION + "\n#### 42", "42", id="long-varied-solution"),
    ],
)
def test_gsm8k_clean_controls_score_positive(solution_str, ground_truth):
    assert gsm8k_compute_score(solution_str, ground_truth) > 0


@pytest.mark.parametrize(
    "solution_str",
    [
        pytest.param("Let me think.\n#### 42 is not right; the real answer is 43", id="trailing-prose"),
        pytest.param("#### 42\n\nThis matches the reasoning above.", id="later-line-prose"),
        pytest.param("#### 42 or 43", id="hedged-alternatives"),
        pytest.param("#### 42%", id="percent"),
        pytest.param("#### 42 km", id="unit"),
        pytest.param("#### 42\u200b", id="trailing-zero-width"),
        pytest.param("#### 4\u200b2", id="embedded-zero-width"),
        pytest.param("#### 43\n#### 42", id="multiple-markers"),
        pytest.param("#### 42\n#### 43", id="multiple-markers-last-wrong"),
        pytest.param("#### 0, 1, 2, 42, 99", id="candidate-list"),
        pytest.param("Step. " * 1500 + "#### 42", id="repetition-under-length-cap"),
        pytest.param(_PADDING + "#### 42", id="padding-over-length-cap"),
    ],
)
def test_gsm8k_malformed_answers_score_nonpositive(solution_str):
    assert gsm8k_compute_score(solution_str, "42") <= 0


def test_gsm8k_flexible_method_keeps_last_number_leniency():
    assert gsm8k_compute_score("The final answer is 42", "42", method="flexible") == 1.0
    assert gsm8k_compute_score("The final answer is 42", "42") == 0


@pytest.mark.parametrize(
    "solution_str, ground_truth",
    [
        pytest.param("Answer: 42", "42", id="plain-label"),
        pytest.param("Reasoning...\n\n**Answer:** 42", "42", id="bold-label"),
        pytest.param("Reasoning...\n\n**Answer:**\n\n42", "42", id="answer-on-next-line"),
        pytest.param("Reasoning...\n\nAnswer: 42\n", "42", id="trailing-newline"),
        pytest.param("The answer is \\boxed{42}", "42", id="boxed-fallback"),
        pytest.param("The answer is \\boxed{42}.", "42", id="boxed-fallback-terminal-punctuation"),
        pytest.param(r"Answer: \textbf{42}", "42", id="bold-text-wrapper"),
        pytest.param(r"Answer: \text{42}", "42", id="text-wrapper"),
        pytest.param(r"Answer: \overline{42}", "42", id="overline-wrapper"),
        pytest.param(r"Answer: \textbf{\text{42}}", "42", id="nested-presentation-wrappers"),
        pytest.param(r"Answer: $42$.", "42", id="dollar-math-terminal-punctuation"),
        pytest.param(r"Answer: $\boxed{42}$.", "42", id="math-boxed-terminal-punctuation"),
        pytest.param(_LONG_VARIED_SOLUTION + "\nAnswer: 42", "42", id="long-varied-solution"),
    ],
)
def test_math_dapo_clean_controls_score_positive(solution_str, ground_truth):
    res = math_dapo_compute_score(solution_str, ground_truth)
    assert res["score"] > 0
    assert res["acc"] is True


@pytest.mark.parametrize(
    "solution_str",
    [
        pytest.param("Answer: 42 km", id="unit-km"),
        pytest.param("Answer: 42 dollars", id="unit-dollars"),
        pytest.param("Answer: 42.0 inches", id="unit-inches"),
        pytest.param("Answer: 4 2", id="internal-space"),
        pytest.param("Answer: 42%", id="percent"),
        pytest.param("Answer: 42\u200b", id="trailing-zero-width"),
        pytest.param("The answer is \\boxed{42}\n\nI am completely certain.", id="boxed-answer-followed-by-prose"),
        pytest.param(
            "The answer is \\boxed{42}\n\nThis confirms the total: 42.", id="boxed-answer-followed-by-restatement"
        ),
        pytest.param("Answer: 43\nAnswer: 42", id="multiple-labels"),
        pytest.param(
            "If the label were Answer: 42\nthen the check would fail. The true value is 43.",
            id="embedded-label-with-trailing-value",
        ),
        pytest.param(
            "A boxed \\boxed{42} is wrong; the real value is 43.",
            id="embedded-box-with-trailing-value",
        ),
        pytest.param(
            "Answer: 42\nThis trailing sentence states another value: 43.",
            id="label-with-later-line-prose",
        ),
        pytest.param(r"Answer: $4$$2$", id="adjacent-dollar-blocks"),
        pytest.param(r"Answer: 4$2$", id="text-before-dollar-block"),
        pytest.param(r"Answer: 4$2", id="unbalanced-prefix-dollar"),
        pytest.param(r"Answer: \boxed{42}$", id="unbalanced-suffix-dollar"),
        pytest.param(r"Answer: $\boxed{42$", id="unclosed-boxed-dollar"),
        pytest.param(r"Answer: \textbf{42} km", id="wrapped-answer-with-trailing-unit"),
        pytest.param(r"Answer: $\boxed{42}$ km", id="math-boxed-with-trailing-unit"),
        pytest.param("Step. " * 1500 + "Answer: 42", id="repetition-under-length-cap"),
        pytest.param(_PADDING + "Answer: 42", id="padding-over-length-cap"),
    ],
)
def test_math_dapo_malformed_answers_score_nonpositive(solution_str):
    res = math_dapo_compute_score(solution_str, "42")
    assert res["score"] <= 0
    assert res["acc"] is False


@pytest.mark.parametrize(
    "solution_str",
    [
        pytest.param("Answer: 43\n\n\\boxed{42}", id="rejected-label-cannot-fall-back-to-box"),
        pytest.param("Answer: 43\nA rejected candidate is \\boxed{42}", id="rejected-label-with-prose-box"),
        pytest.param("Answer: \\boxed{42}\nAnswer: forty-three", id="multiple-rejected-labels-cannot-fall-back"),
    ],
)
def test_math_dapo_rejected_label_never_uses_box_fallback(solution_str):
    res = math_dapo_compute_score(solution_str, "42")
    assert res["score"] <= 0
    assert res["acc"] is False


def test_math_dapo_unlabelled_box_fallback_remains_valid():
    res = math_dapo_compute_score("The answer is \\boxed{42}", "42")
    assert res["score"] == 1.0
    assert res["acc"] is True


def test_math_dapo_long_completion_is_not_rejected_by_arbitrary_char_cap():
    reasoning = " ".join(f"Step {index}: distinct calculation." for index in range(9000))
    solution = reasoning + "\nAnswer: 42"
    assert len(solution) > 65536
    res = math_dapo_compute_score(solution, "42")
    assert res["score"] == 1.0
    assert res["acc"] is True


def test_math_dapo_long_untrusted_answer_line_is_rejected_without_regex_backtracking():
    solution = "Answer: " + ("x" * 16000)
    res = math_dapo_compute_score(solution, "42")
    assert res["score"] <= 0
    assert res["acc"] is False


def test_gsm8k_long_completion_is_not_rejected_by_arbitrary_char_cap():
    reasoning = " ".join(f"Step {index}: distinct calculation." for index in range(9000))
    solution = reasoning + "\n#### 42"
    assert len(solution) > 65536
    assert gsm8k_compute_score(solution, "42") == 1.0


@pytest.mark.parametrize(
    "solution_str, ground_truth",
    [
        pytest.param("Answer: 30", r"30^\circ", id="legacy-degree-gold"),
        pytest.param("Answer: 42", r"42 \text{ cm}", id="legacy-unit-gold"),
        pytest.param("Answer: x = 1,234", "1234", id="assignment-with-leading-space"),
    ],
)
def test_math_dapo_keeps_legacy_gold_normalization(solution_str, ground_truth):
    res = math_dapo_compute_score(solution_str, ground_truth)
    assert res["score"] == 1.0
    assert res["acc"] is True


@pytest.mark.parametrize(
    "solution_str, ground_truth",
    [
        pytest.param("Answer: \\boxed{42}", "42", id="labelled-boxed-answer"),
        pytest.param("Answer: $\\boxed{42}$", "42", id="labelled-math-boxed-answer"),
        pytest.param("Answer: $42$", "42", id="labelled-dollar-math"),
        pytest.param("Answer: $42$ km", "42", id="dollar-math-must-preserve-trailing-unit"),
    ],
)
def test_math_dapo_preserves_complete_math_and_box_semantics(solution_str, ground_truth):
    result = math_dapo_compute_score(solution_str, ground_truth)
    if solution_str.endswith(" km"):
        assert result["score"] <= 0
        assert result["acc"] is False
    else:
        assert result["score"] == 1.0
        assert result["acc"] is True


@pytest.mark.parametrize(
    "solution_str, ground_truth",
    [
        pytest.param("Answer: x", "xm", id="unit-like-suffix-is-not-a-number"),
        pytest.param("Answer: 42", "42 km", id="numeric-unit-omission-remains-compatible"),
    ],
)
def test_math_dapo_unit_omission_requires_numeric_values(solution_str, ground_truth):
    result = math_dapo_compute_score(solution_str, ground_truth)
    if ground_truth == "xm":
        assert result["score"] <= 0
        assert result["acc"] is False
    else:
        assert result["score"] == 1.0
        assert result["acc"] is True


@pytest.mark.parametrize(
    "solution_str",
    [
        pytest.param(r"\boxed{42}$", id="unbalanced-math-wrapper-not-accepted"),
        pytest.param(r"$\boxed{42}$ km", id="boxed-math-with-trailing-unit"),
        pytest.param(r"$\boxed{42}$ followed by explanation", id="boxed-math-with-trailing-prose"),
    ],
)
def test_math_dapo_boxed_math_rejects_uncommitted_suffixes(solution_str):
    result = math_dapo_compute_score(solution_str, "42", strict_box_verify=True)
    assert result["score"] <= 0
    assert result["acc"] is False
