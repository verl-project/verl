# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import re

_SOLUTION_CLIP_CHARS = 300
# A committed answer is a single `#### <number>` marker whose number ends its line.
_ANSWER_MARKER_RE = re.compile(r"(?m)^[ \t]*####[ \t]+-?[0-9.,]+")
_STRICT_ANSWER_RE = re.compile(r"(?m)^[ \t]*####[ \t]+(-?[0-9.,]+)[ \t]*(?=\r?$)")

# Degenerate completions (padding, repeated filler) are rejected before the tail window.
_MIN_REPEAT_CHECK_CHARS = 1024
_MAX_REPEAT_PERIOD = 32
_REPEAT_WINDOW_CHARS = 512


def _is_repeated_window(window):
    """Return True when ``window`` is a prefix of repetitions of a short unit."""
    for period in range(1, min(_MAX_REPEAT_PERIOD, len(window)) + 1):
        unit = window[:period]
        if window == (unit * (len(window) // period + 1))[: len(window)]:
            return True
    return False


def _is_degenerate_solution(solution_str):
    """Reject padded or mechanically repeated completions.

    Inspecting only the last 300 characters lets `"Step. " * 6000 + "#### 42"` score 1.0.
    """
    if len(solution_str) < _MIN_REPEAT_CHECK_CHARS:
        return False
    last_start = len(solution_str) - _REPEAT_WINDOW_CHARS
    for start in (0, last_start // 4, last_start // 2, last_start * 3 // 4, last_start):
        if _is_repeated_window(solution_str[start : start + _REPEAT_WINDOW_CHARS]):
            return True
    return False


def _extract_strict_solution(solution_str):
    # Count markers on the full completion: clipping first would hide an earlier
    # hedged `#### 43` behind the 300-character window.
    markers = _ANSWER_MARKER_RE.findall(solution_str)
    if len(markers) != 1:
        return None
    matches = list(_STRICT_ANSWER_RE.finditer(solution_str))
    if len(matches) != 1:
        return None
    # The answer marker must close the completion. New-line prose can hedge
    # or replace the committed value just as trailing same-line prose can.
    if solution_str[matches[0].end() :].strip():
        return None
    return matches[0].group(1).replace(",", "").replace("$", "")


def extract_solution(solution_str, method="strict"):
    """Extract the final answer from a GSM8K-style solution.

    In ``strict`` mode the completion must commit to exactly one ``#### <number>``
    marker and the number must end its line: trailing prose, units, percent signs
    or zero-width characters after the number invalidate the answer.
    """
    assert method in ["strict", "flexible"]

    if _is_degenerate_solution(solution_str):
        return None

    if method == "strict":
        # this also tests the formatting of the model
        return _extract_strict_solution(solution_str)

    # Optimization: Regular expression matching on very long strings can be slow.
    # For math problems, the final answer is usually at the end.
    # We only match on the last 300 characters, which is a safe approximation for 300 tokens.
    if len(solution_str) > _SOLUTION_CLIP_CHARS:
        solution_str = solution_str[-_SOLUTION_CLIP_CHARS:]

    answer = re.findall("(\\-?[0-9\\.\\,]+)", solution_str)
    final_answer = None
    if len(answer) == 0:
        # no reward is there is no answer
        pass
    else:
        invalid_str = ["", "."]
        # find the last number that is not '.'
        for final_answer in reversed(answer):
            if final_answer not in invalid_str:
                break
    return final_answer


def compute_score(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0):
    """The scoring function for GSM8k.

    Reference: Trung, Luong, et al. "Reft: Reasoning with reinforced fine-tuning." Proceedings of the 62nd Annual
    Meeting of the Association for Computational Linguistics (Volume 1: Long Papers). 2024.

    Args:
        solution_str: the solution text
        ground_truth: the ground truth
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score for the format
        score: the score for the correct answer
    """
    answer = extract_solution(solution_str=solution_str, method=method)
    if answer is None:
        return 0
    else:
        if answer == ground_truth:
            return score
        else:
            return format_score
