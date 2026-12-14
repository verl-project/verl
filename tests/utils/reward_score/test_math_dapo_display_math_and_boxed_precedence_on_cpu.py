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

"""CPU tests for display-math normalization, multi-span rejection, and boxed precedence in math_dapo."""

import pytest

from verl.experimental.reward_loop.reward_score.math_dapo import (
    compute_score,
    is_correct_minerva,
    normalize_final_answer,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("$$42$$", "42"),
        ("$$\\boxed{42}$$", "42"),
        ("$$x = 42$$", "42"),
        ("$$\\frac{3}{4}$$", "\\frac{3}{4}"),
        ("\\(42\\)", "42"),
        ("\\(x = 42\\)", "42"),
        ("\\(\\boxed{110}\\)", "110"),
        ("\\[42\\]", "42"),
        ("\\[x = 42\\]", "42"),
        ("\\[\\boxed{110}\\]", "110"),
        ("The answer is $42$.", "42"),
        ("The answer is $$42$$.", "42"),
        ("**$42$**", "42"),
        ("**$42$** is correct.", "42"),
        ("**\\boxed{42}** is correct.", "42"),
        ("**The answer is $42$.**", "42"),
        ("** $\\boxed{11}$", "11"),
        ("The number of combinations is \\boxed{117}.", "117"),
    ],
)
def test_normalize_final_answer_unwraps_single_math_delimiters(raw, expected):
    assert normalize_final_answer(raw) == expected


@pytest.mark.parametrize(
    "solution_str, gt",
    [
        ("Answer: $42$ + $99$", "42"),
        ("Answer: $42$ or $99$", "42"),
        ("Answer: $42$, $99$", "42"),
        ("Answer: $42$ is wrong, actually $99$", "42"),
        ("Answer: -$42$", "42"),
        ("Answer: $42$ + 99", "42"),
        ("Answer: $42$ * 2", "42"),
        ("Answer: $42$ ** 2", "42"),
        ("Answer: $42$ ** x", "42"),
        ("Answer: 2$ ** x", "2"),
        ("Answer: x ** $42$", "42"),
        ("Answer: x ** $42$ ** y", "42"),
        ("Answer: $42$ / 2", "42"),
        ("Answer: $42$^2", "42"),
        ("Answer: \\(42\\) + \\(99\\)", "42"),
        ("Answer: $$42$$ + $$99$$", "42"),
        ("Answer: \u2212\\(42\\)", "42"),
        ("Answer: \u2212\\boxed{42}", "42"),
        ("Answer: \\(42\\) \\times x", "42"),
        ("Answer:\n$$\n42\n$$ + 99", "42"),
        ("Answer:\n\\[\n42\n\\] + 99", "42"),
        ("Answer: -$$\n\\boxed{42}\n$$", "42"),
        ("Answer: \\frac{1}{2} + \\boxed{42}", "42"),
        ("**Answer:** The solutions are $\\boxed{0}$ and $\\boxed{1}$.", "0"),
    ],
)
def test_multi_span_and_outer_math_do_not_false_positive(solution_str, gt):
    correct, _ = is_correct_minerva(solution_str, gt)
    assert correct is False

    res = compute_score(solution_str, gt)
    assert res["acc"] is False
    assert res["score"] == -1.0


@pytest.mark.parametrize(
    "solution_str, gt, expected_pred",
    [
        ("Answer: $$42$$", "42", "42"),
        ("Answer: $$\\boxed{42}$$", "42", "42"),
        ("**Answer:** \\(\\boxed{110}\\)", "110", "110"),
        ("**Final Answer:** $\\boxed{11}$", "11", "11"),
        ("### Final Answer:\n\n$$\n\\boxed{19}\n$$", "19", "19"),
        ("### ✅ Final Answer:\n\n$$\n\\boxed{1036}\n$$", "1036", "1036"),
        ("Final Answer:\n$$\\boxed{19}\n$$", "19", "19"),
        ("### Final Answer:\n\\[\n\\boxed{19}\n\\]", "19", "19"),
        ("Final Answer:\n\\[\\boxed{19}\n\\]", "19", "19"),
        ("Final Answer:\n$$\n\\boxed{\\frac{3}{4}}\n$$", "\\frac{3}{4}", "\\frac{3}{4}"),
        ("Answer:\n$$\n1,000\n$$", "1000", "1000"),
        ("Answer:\n\\[\n1,000\n\\]", "1000", "1000"),
    ],
)
def test_display_math_and_multiline_blocks_scored_correctly(solution_str, gt, expected_pred):
    correct, pred = is_correct_minerva(solution_str, gt)
    assert correct is True
    assert pred == expected_pred

    res = compute_score(solution_str, gt)
    assert res == {"score": 1.0, "acc": True, "pred": expected_pred}


@pytest.mark.parametrize(
    "solution_str, gt, expected_acc, expected_pred",
    [
        # Earlier prose "answer:" must not block a later \boxed{} answer
        ("To check the answer: we verify step by step.\nTherefore \\boxed{42}.", "42", True, "42"),
        # Earlier wrong draft "answer: 42" must not false-positive over a later wrong \boxed{99}
        ("My draft answer: 42\nWait, arithmetic error! Final: \\boxed{99}", "42", False, "99"),
        # Earlier wrong draft "answer: 99" must not block a later correct \boxed{42}
        ("My draft answer: 99\nCorrected final answer is \\boxed{42}.", "42", True, "42"),
        # Later Answer: after an earlier \boxed{} still takes precedence
        ("Intermediate result: \\boxed{99}\n\nAnswer: 42", "42", True, "42"),
        # Earlier draft + later \boxed{} normalizes the selected boxed prediction in non-strict mode
        ("Draft answer: 1000\nFinal: \\boxed{1,000}", "1000", True, "1000"),
        # Harmless prose, bold labels, or trailing sentences with digits still pass
        ("To check the answer: we verify.\nStep 2: therefore $\\boxed{42}$.", "42", True, "42"),
        ("To check the answer: we verify.\nThus $x = 3$ gives $y = \\boxed{42}$.", "42", True, "42"),
        ("Draft answer: 42\nFinal: \\boxed{42}. This follows from step 2.", "42", True, "42"),
        ("Draft answer: 0\n**Final:** **$\\boxed{42}$** is correct. See step 2.", "42", True, "42"),
        # Completed display block on the previous line must not be treated as an opener
        ("Answer: $$42$$\n\\boxed{42}", "42", True, "42"),
        ("Draft answer: 42\nFinal: \\left(\\boxed{42}\\right). This follows from step 2.", "42", True, "42"),
        # Unclosed display-math opener before a later \boxed{} still extracts \boxed{}
        ("Final Answer:\n$$\n\\boxed{42}", "42", True, "42"),
    ],
)
def test_position_precedence_between_answer_label_and_boxed(solution_str, gt, expected_acc, expected_pred):
    res = compute_score(solution_str, gt)
    assert res["acc"] is expected_acc
    assert res["score"] == (1.0 if expected_acc else -1.0)
    assert res["pred"] == expected_pred


@pytest.mark.parametrize(
    "solution_str, gt",
    [
        ("Draft answer: 0\nFinal: \\boxed{42} + 99", "42"),
        ("Draft answer: 42\nFinal: \\boxed{42} + 99", "42"),
        ("Draft answer: 0\nFinal: -\\boxed{42}", "42"),
        ("Draft answer: 0\nFinal: \u2212\\boxed{42}", "42"),
        ("Draft answer: 0\nFinal: x ** \\boxed{42}", "42"),
        ("Draft answer: 0\nFinal: \\boxed{42} ** x", "42"),
        ("Draft answer: 0\nFinal: (\\boxed{42}) + 1", "42"),
        ("Draft answer: 0\nFinal: \\left(\\boxed{42}\\right) + 1", "42"),
        ("Draft answer: 0\nFinal: -\\left(\\boxed{42}\\right)", "42"),
        ("Draft answer: 0\nFinal: \\boxed{42} \\left(1 + 1\\right)", "42"),
        ("Draft answer: 0\nFinal: \\boxed{42}(x + 1)", "42"),
        ("Draft answer: 0\nFinal: \\sqrt{\\boxed{42}}", "42"),
        ("Draft answer: 0\n$$\n\\boxed{42}\n$$ + 99", "42"),
        ("Draft answer: 0\n-$$\n\\boxed{42}\n$$", "42"),
        ("Draft answer: 0\nFinal: $\\boxed{0}$ and $\\boxed{42}$", "42"),
    ],
)
def test_later_boxed_with_outer_arithmetic_is_rejected(solution_str, gt):
    res = compute_score(solution_str, gt)
    assert res["acc"] is False
    assert res["score"] == -1.0
    assert res["pred"] != gt


def test_repeated_dollar_delimiters_do_not_backtrack():
    payload = "Draft answer: 0\n" + "$" * 60 + "x \\boxed{42}"
    res = compute_score(payload, "42")
    assert res == {"score": 1.0, "acc": True, "pred": "42"}


def test_strict_box_verify_and_pause_tokens_index():
    solution = "Draft answer: 42\nWait, corrected: \\boxed{99} [PAUSE]"
    strict_res = compute_score(solution, "99", strict_box_verify=True)
    assert strict_res == {"score": 1.0, "acc": True, "pred": "99"}

    # strict_box_verify=True preserves raw string comparison without normalization
    strict_comma = compute_score("Draft answer: 1000\nFinal: \\boxed{1,000}", "1000", strict_box_verify=True)
    assert strict_comma == {"score": -1.0, "acc": False, "pred": "1,000"}

    pause_idx = [0, 0, 0, len(solution)]
    res = compute_score(solution, "99", pause_tokens_index=pause_idx)
    assert res == {"score": 1.0, "acc": True, "pred": "99"}
