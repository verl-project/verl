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


# A number with a valid thousands grouping: 1-3 leading digits, then groups of exactly 3 digits, optional decimals.
_THOUSANDS_GROUPING = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?")


def _normalize_answer(answer):
    """Normalize an extracted number: drop a trailing sentence period and valid thousands separators.

    The extraction character class includes ``.`` and ``,``, so a sentence-ending period is captured with the number
    (e.g. ``"... is 48."`` -> ``"48."``). Only trailing periods are stripped, so decimals like ``48.5`` are kept.

    Commas are removed only when they form a valid thousands grouping (``1,234``, ``12,345,678``, ``1,234.5``).
    Malformed groupings (``2,5``, ``12,34``, ``1,23,456``, ``,123``, ``123,``) are left untouched, so they can never
    be turned into a different number that happens to match the ground truth.
    """
    answer = answer.replace("$", "").rstrip(".")
    if _THOUSANDS_GROUPING.fullmatch(answer):
        answer = answer.replace(",", "")
    return answer


def _has_digit(answer):
    return any(c.isdigit() for c in answer)


def extract_solution(solution_str, method="strict"):
    assert method in ["strict", "flexible"]

    # Optimization: Regular expression matching on very long strings can be slow.
    # For math problems, the final answer is usually at the end.
    # We only match on the last 300 characters, which is a safe approximation for 300 tokens.
    if len(solution_str) > _SOLUTION_CLIP_CHARS:
        solution_str = solution_str[-_SOLUTION_CLIP_CHARS:]

    if method == "strict":
        # this also tests the formatting of the model
        solutions = re.findall("#### (\\-?[0-9\\.\\,]+)", solution_str)
        if len(solutions) == 0:
            final_answer = None
        else:
            # take the last solution
            final_answer = _normalize_answer(solutions[-1])
    elif method == "flexible":
        answer = [_normalize_answer(a) for a in re.findall("(\\-?[0-9\\.\\,]+)", solution_str)]
        final_answer = None
        if len(answer) == 0:
            # no reward is there is no answer
            pass
        else:
            # find the last number that contains a digit after normalization (skips bare '.', ',', '-')
            for final_answer in reversed(answer):
                if _has_digit(final_answer):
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
