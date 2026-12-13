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

"""CPU tests for gsm8k answer extraction: trailing sentence period / thousands separators."""

import pytest

from verl.experimental.reward_loop.reward_score.gsm8k import compute_score, extract_solution


@pytest.mark.parametrize(
    "solution_str, gt, method, expected",
    [
        # trailing sentence period must not be swallowed into the answer (#9205)
        ("The answer is 48.", "48", "flexible", 1.0),
        ("The answer is **48**.", "48", "flexible", 1.0),
        ("#### 48.", "48", "strict", 1.0),
        # thousands separators
        ("1,234 dollars", "1234", "flexible", 1.0),
        ("#### 1,234.", "1234", "strict", 1.0),
        ("The answer is 1,234,567.", "1234567", "flexible", 1.0),
        ("The answer is 1,234.5", "1234.5", "flexible", 1.0),
        ("#### 12,345,678", "12345678", "strict", 1.0),
        ("#### -1,234", "-1234", "strict", 1.0),
        # invalid thousands grouping must not be collapsed into a different number
        ("The answer is 2,5", "25", "flexible", 0.0),
        ("The answer is 12,34", "1234", "flexible", 0.0),
        ("The answer is 1,23,456", "123456", "flexible", 0.0),
        ("The answer is 1,2345", "12345", "flexible", 0.0),
        ("#### 2,5", "25", "strict", 0.0),
        ("#### 1,23,456.", "123456", "strict", 0.0),
        # unchanged behavior
        ("#### 48", "48", "strict", 1.0),
        ("The answer is 48", "48", "flexible", 1.0),
        ("#### -48.", "-48", "strict", 1.0),
        # decimals must not be damaged
        ("The answer is 48.5", "48.5", "flexible", 1.0),
        ("The answer is 48.5.", "48.5", "flexible", 1.0),
        ("#### 48.5", "48.5", "strict", 1.0),
        # "48." is 48, not 48.5
        ("The answer is 48.", "48.5", "flexible", 0.0),
        ("#### 48.", "48.5", "strict", 0.0),
        # wrong answers / missing format
        ("The answer is 47.", "48", "flexible", 0.0),
        ("The answer is 48.", "48", "strict", 0),
    ],
)
def test_compute_score_trailing_period(solution_str, gt, method, expected):
    assert compute_score(solution_str, gt, method=method) == expected


@pytest.mark.parametrize(
    "solution_str, method, expected",
    [
        ("#### 48..", "strict", "48"),
        ("The answer is 48...", "flexible", "48"),
        # a bare "." / "," is not an answer: flexible falls back to the previous number
        ("The answer is 48 .", "flexible", "48"),
        ("The answer is 48 , .", "flexible", "48"),
        ("so 48 - .", "flexible", "48"),
        ("so 48 -.", "flexible", "48"),
        # malformed groupings are kept verbatim (commas are not stripped)
        ("#### 2,5", "strict", "2,5"),
        ("The answer is 12,34", "flexible", "12,34"),
        ("The answer is ,123", "flexible", ",123"),
        ("The answer is 123,", "flexible", "123,"),
        ("The answer is 1,234.5", "flexible", "1234.5"),
        ("no number here", "flexible", None),
        ("no format here 48", "strict", None),
    ],
)
def test_extract_solution_normalization(solution_str, method, expected):
    assert extract_solution(solution_str, method=method) == expected
