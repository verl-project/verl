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

"""CPU tests for display-math normalization and multi-span / outer-math rejection in math_dapo."""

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
        ("$42$. This follows from step 2.", "42"),
        ("Step 2: the answer is $42$", "42"),
        ("$42$ (see step 2)", "42"),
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
        ("Answer: \\(42\\)x", "42"),
        ("Answer: \\boxed{42}x", "42"),
        ("Answer: \\boxed{42} x", "42"),
        ("Answer: \\boxed{42} sin x", "42"),
        ("Answer: (\\boxed{42})x", "42"),
        ("Answer: x\\boxed{42}", "42"),
        ("Answer:\n$$\n42\n$$ + 99", "42"),
        ("Answer:\n\\[\n42\n\\] + 99", "42"),
        ("Answer: -$$\n\\boxed{42}\n$$", "42"),
        ("Answer: \\frac{1}{2} + \\boxed{42}", "42"),
        ("**Answer:** The solutions are $\\boxed{0}$ and $\\boxed{1}$.", "0"),
        # gpt-oss analysis/final break restored by verify(): the analysis line is still checked as before
        ("Thus answer: $42$ + $99$.assistantfinal\\boxed{42}", "42"),
        ("Thus answer: $42$ or $99$.assistantfinal\\boxed{42}", "42"),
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
        # Bold label that closes after the answer (Qwen3 replies)
        ("**Final Answer: $\\boxed{62}$**", "62", "62"),
        ("So all is correct.\n\n---\n\n**Final Answer: $\\boxed{79}$**", "79", "79"),
        ("✅ **Final Answer: $ \\boxed{277} $**", "277", "277"),
    ],
)
def test_display_math_and_multiline_blocks_scored_correctly(solution_str, gt, expected_pred):
    correct, pred = is_correct_minerva(solution_str, gt)
    assert correct is True
    assert pred == expected_pred

    res = compute_score(solution_str, gt)
    assert res == {"score": 1.0, "acc": True, "pred": expected_pred}


# gpt-oss decoded with skip_special_tokens=True: "analysis...assistantfinal..." (MathArena gpt-oss-20b/120b outputs)
@pytest.mark.parametrize(
    "solution_str, gt, expected_acc",
    [
        ("So answer: $\\boxed{588}$.assistantfinal\\boxed{588}", "588", True),
        (
            "Thus final answer: $\\boxed{3 + 2\\sqrt{2}}$.assistantfinal\\[\n\\boxed{3+2\\sqrt2}\n\\]",
            "3+2\\sqrt{2}",
            True,
        ),
        (
            "Let's produce final answer: $\\frac{1}{3}$.assistantfinal\\(\\displaystyle \\frac13\\)",
            "\\frac{1}{3}",
            True,
        ),
        ("Thus final answer: \\boxed{113}.assistantfinal\\boxed{113}", "113", True),
        ("So answer: $\\boxed{587}$.assistantfinal\\boxed{587}", "588", False),
        ("Thus answer: $\\boxed{99}$.assistantfinal\\boxed{42}", "42", False),
        ("no answer here.assistantfinal\\boxed{41}", "42", False),
    ],
)
def test_gpt_oss_final_channel_marker(solution_str, gt, expected_acc):
    res = compute_score(solution_str, gt)
    assert res["acc"] is expected_acc
    assert res["score"] == (1.0 if expected_acc else -1.0)
