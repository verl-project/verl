# Copyright 2026 Individual Contributor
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

from verl.experimental.reward_loop.reward_score.gsm8k import compute_score, extract_ground_truth


@pytest.mark.parametrize("method", ["strict", "flexible"])
@pytest.mark.parametrize(
    "answer, ground_truth, reward",
    [
        ("1e3", "1000", 1),
        ("1e3", "1", 0),
        ("1e3", "3", 0),
        (".5", "0.5", 1),
        ("-1.25E-2", "-0.0125", 1),
        ("−.5E+2", "-50", 1),
        ("1,234.00", "1234", 1),
        ("9007199254740993", "9007199254740992", 0),
    ],
)
def test_numeric_reward(method, answer, ground_truth, reward):
    assert compute_score(f"#### {answer}", ground_truth, method) == reward


@pytest.mark.parametrize("method", ["strict", "flexible"])
@pytest.mark.parametrize(
    "answer, fragment",
    [
        ("1/2", "1"),
        ("1 / (2)", "2"),
        ("1\n/2", "1"),
        ("1/\n2", "2"),
        ("1\n/ **2**", "1"),
        ("**1** /\n**2**", "2"),
        ("1,2,3", "123"),
        ("1.2.3", "3"),
        ("1e+", "1"),
        ("--2", "-2"),
    ],
)
def test_malformed_answer_gets_no_reward(method, answer, fragment):
    assert compute_score(f"#### {fragment}\n#### {answer}", fragment, method, format_score=0.25) == 0


@pytest.mark.parametrize("separator", ["\u2044", "\u2215", r"\div ", "\n\\div ", "\u2044\n"])
@pytest.mark.parametrize("method", ["strict", "flexible"])
@pytest.mark.parametrize("operand", ["1", "2"])
def test_division_operands_get_no_reward(separator, method, operand):
    assert compute_score(f"#### 1{separator}2", operand, method, format_score=0.25) == 0


@pytest.mark.parametrize(
    "response, reward",
    [
        ("Therefore, the final answer is **48**.", 1),
        ("*48*", 1),
        ("(answer) **48**", 1),
        ("**48*.", 0),
        ("2 * 48", 0),
        ("2 * **48**", 0),
        ("**48** *", 0),
        ("(2)*48*", 0),
        ("[2]*48*", 0),
        ("{2}*48*", 0),
        ("(2)**48**", 0),
        ("(2)*48* is wrong", 0),
    ],
)
def test_flexible_markdown_emphasis(response, reward):
    assert compute_score(response, "48", "flexible", format_score=0.25) == reward


def test_scoring_modes_and_custom_rewards():
    assert compute_score("The answer is .5.", "0.5", "flexible", score=2) == 2
    assert compute_score("The answer is .5.", "0.5", "strict", format_score=0.25) == 0
    assert compute_score("#### 7\n#### 42 apples", "7", format_score=0.25) == 0.25
    assert compute_score("#### 1\n-2 is the lower bound.", "1") == 1
    assert compute_score("Working: 1\n2", "2", "flexible") == 1
    assert compute_score("1000" + " " * 297, "0", "flexible") == 0


@pytest.mark.parametrize(
    "answer, expected",
    [("1e3", "1e3"), (".5", ".5"), ("-1,234", "-1234"), ("1\n- Explanation follows.", "1")],
)
def test_preprocess_ground_truth(answer, expected):
    label = extract_ground_truth(f"#### 7\n#### {answer}")
    assert label == expected
    assert compute_score(f"#### {answer}", label) == 1


@pytest.mark.parametrize("answer", ["1/2", "1\n/2", "1\u20442", "1\u22152", r"1\div 2", "1\n/ **2**"])
def test_preprocess_rejects_partial_ground_truth(answer):
    with pytest.raises(ValueError, match="GSM8K"):
        extract_ground_truth(f"#### 7\n#### {answer}")
    assert compute_score("#### 123", "1,2,3") == 0
