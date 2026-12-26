# Copyright 2026 Individual Contributor: lindicaphxag-tech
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

"""Review regressions: balanced TeX layout, gold normalization, no token fusion."""

import pytest

from verl.experimental.reward_loop.reward_score.math_dapo import compute_score


@pytest.mark.parametrize(
    "prediction,gold",
    [
        (r"Answer: \frac{\text{1}}{2}", r"\frac{1}{2}"),
        (r"Answer: \sqrt{\text{2}}", r"\sqrt{2}"),
        (r"Answer: \frac{\textbf{\text{1}}}{2}", r"\frac{1}{2}"),
        ("Answer: 1234", "1,234 km"),
        (r"Reasoning leads to \[\boxed{42}\]", "42"),
        (r"Reasoning leads to $\boxed{42}$.", "42"),
        (r"Reasoning leads to $$\boxed{42}$$.", "42"),
        (r"Reasoning leads to \(\boxed{42}\).", "42"),
    ],
)
def test_review_positive(prediction, gold):
    assert compute_score(prediction, gold)["score"] == 1


@pytest.mark.parametrize(
    "prediction,gold",
    [
        (r"Answer: \text{42} km", "42"),
        (r"Answer: 42\text{m}", "42"),
        (r"Answer: \text{4}\text{2}", "42"),
        (r"Answer: 4\text{2}", "42"),
        (r"Answer: \text{42", "42"),
        (r"Answer: \frac{\text{1}{2}", r"\frac{1}{2}"),
        (r"Reasoning leads to \boxed{42}\]", "42"),
        (r"Reasoning leads to \[\boxed{42}", "42"),
        (r"Reasoning leads to $\boxed{42}", "42"),
        (r"Reasoning leads to \[\boxed{42}\] but it is wrong", "42"),
        (r"Reasoning leads to $$\boxed{42}$.", "42"),
        ("Answer: 12,34 km", "1234"),
    ],
)
def test_review_negative(prediction, gold):
    assert compute_score(prediction, gold)["score"] == -1


@pytest.mark.parametrize(
    "prediction",
    [
        r"Thus \[\boxed{42}.\]",
        "Thus \\[\n\\boxed{42}.\n\\]",
        r"Thus \(\boxed{42},\).",
        r"Thus $\boxed{42}.$",
        r"Thus $$\boxed{42}.$$",
    ],
)
def test_sentence_punctuation_before_matching_math_close(prediction):
    assert compute_score(prediction, "42")["score"] == 1


@pytest.mark.parametrize(
    "prediction",
    [
        r"\[\boxed{42}.1\]",
        r"\[\boxed{42}!\]",
        r"\[\boxed{42}?\]",
        r"\[\boxed{42}..\]",
        r"\[\boxed{42}. or 43\]",
        r"\[\boxed{42}.\)",
        r"\[\boxed{42}.\] Correction: 43",
        r"\[\boxed{42}.",
        r"\boxed{42}.\]",
        r"$\boxed{42}.$$",
        r"$$\boxed{42}.$",
    ],
)
def test_punctuation_does_not_hide_suffix_or_mismatched_delimiter(prediction):
    assert compute_score(prediction, "42")["score"] == -1


@pytest.mark.parametrize(
    "prediction",
    [
        r"$x = \boxed{42}$",
        r"\[x = \boxed{42}.\]",
        r"\(x = \boxed{42}\)",
        r"$$x = \boxed{42}$$",
        "$x$\n\\boxed{42}",
        "$$x$$\n\\boxed{42}",
        r"Cost \$7. Thus $x = \boxed{42}$.",
        "$" + "x" * 125 + r" = \boxed{42}$",
        "$" + "x" * 125 + "$\n" + r"\boxed{42}",
    ],
)
def test_boxed_equation_or_completed_reasoning(prediction):
    assert compute_score(prediction, "42")["score"] == 1


@pytest.mark.parametrize(
    "prediction",
    [
        r"$x = \boxed{42}",
        r"$x = \boxed{42}$$",
        r"$x$ \boxed{42}$",
        r"\[x = \boxed{42}\)",
        r"\(x = \boxed{42}\) but the real answer is 43",
        r"\$x = \boxed{42}$",
        r"\[x = \boxed{42}",
        r"$x = \boxed{42}$ or 43",
        r"$$x = \boxed{42}$",
    ],
)
def test_reject_inconsistent_equation_delimiters(prediction):
    assert compute_score(prediction, "42")["score"] == -1


@pytest.mark.parametrize(
    "prediction",
    [
        "Budget: $50.\n\nThus " + r"\[\boxed{42}.\]",
        r"Total cost $123. Thus \(\boxed{42}\).",
        "Draft $x\n\nAnswer follows: " + r"\boxed{42}",
    ],
)
def test_independent_reasoning_does_not_invalidate_box(prediction):
    assert compute_score(prediction, "42")["score"] == 1


@pytest.mark.parametrize(
    "prediction",
    [
        r"The price is $50. Let x = 50 - 20. So \boxed{30}",
        r"She paid $25 for 5 pens, so each costs 25/5 = 5. \boxed{5}",
        r"It costs $50 and the discount is d = 10. Final price \boxed{40}",
        r"Use the $ sign for currency. The count is \boxed{42}",
    ],
)
def test_currency_and_literal_dollar_do_not_open_math_blocks(prediction):
    answer = prediction.rsplit(r"\boxed{", 1)[1].rstrip("}")
    assert compute_score(prediction, answer)["score"] == 1


@pytest.mark.parametrize(
    "prediction,gold",
    [
        (r"Answer: 42 \text{ cm}", "42 cm"),
        (r"Answer: 42 \text{ m}", "42 m"),
        (r"Answer: 42  cm", "42 cm"),
    ],
)
def test_presentation_node_whitespace_matches_equivalent_units(prediction, gold):
    assert compute_score(prediction, gold)["score"] == 1


@pytest.mark.parametrize(
    "prediction",
    [
        r"Consider \[0,1) half-open. The count is \boxed{42}",
        r"Thus $x = \boxed{42}",
    ],
)
def test_unmatched_math_delimiters_still_reject_boxed_fallback(prediction):
    assert compute_score(prediction, "42")["score"] == -1

    assert compute_score(prediction, "42")["score"] == -1


@pytest.mark.parametrize(
    "prediction,gold,expected",
    [
        ("Answer: 42\tcm", "42 cm", 1),
        ("Answer: 42 m", "42 mt", -1),
        ("Answer: 42 km", "42 kmt", -1),
        ("Answer: 42 cm", "42 cnm", -1),
        ("Answer: 42 meters", "42 meters", 1),
        ("Answer: 4 2", "42", -1),
        (r"Answer: \frac{1}{2}", r"\frac{1}{3}", -1),
    ],
)
def test_whitespace_normalization_preserves_semantic_tokens(prediction, gold, expected):
    assert compute_score(prediction, gold)["score"] == expected
