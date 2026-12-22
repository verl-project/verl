"""Review regressions: balanced TeX layout, gold normalization, no token fusion."""
import pytest
from verl.experimental.reward_loop.reward_score.math_dapo import compute_score

@pytest.mark.parametrize("prediction,gold", [
    (r"Answer: \frac{\text{1}}{2}",r"\frac{1}{2}"),
    (r"Answer: \sqrt{\text{2}}",r"\sqrt{2}"),
    (r"Answer: \frac{\textbf{\text{1}}}{2}",r"\frac{1}{2}"),
    ("Answer: 1234","1,234 km"),
    (r"Reasoning leads to \[\boxed{42}\]","42"),
    (r"Reasoning leads to $\boxed{42}$.","42"),
    (r"Reasoning leads to $$\boxed{42}$$.","42"),
    (r"Reasoning leads to \(\boxed{42}\).","42"),
])
def test_review_positive(prediction,gold):
    assert compute_score(prediction,gold)["score"] == 1

@pytest.mark.parametrize("prediction,gold", [
    (r"Answer: \text{42} km","42"),
    (r"Answer: 42\text{m}","42"),
    (r"Answer: \text{4}\text{2}","42"),
    (r"Answer: 4\text{2}","42"),
    (r"Answer: \text{42","42"),
    (r"Answer: \frac{\text{1}{2}",r"\frac{1}{2}"),
    (r"Reasoning leads to \boxed{42}\]","42"),
    (r"Reasoning leads to \[\boxed{42}","42"),
    (r"Reasoning leads to $\boxed{42}","42"),
    (r"Reasoning leads to \[\boxed{42}\] but it is wrong","42"),
    (r"Reasoning leads to $$\boxed{42}$.","42"),
    ("Answer: 12,34 km","1234"),
])
def test_review_negative(prediction,gold):
    assert compute_score(prediction,gold)["score"] == -1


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
