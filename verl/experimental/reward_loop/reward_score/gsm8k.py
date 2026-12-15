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
from decimal import Decimal, InvalidOperation

_SOLUTION_CLIP_CHARS = 300

_NUMBER = re.compile(r"(?P<number>[+−-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+−-]?\d+)?)", re.ASCII)
# Include paired Markdown emphasis in the span checked for surrounding arithmetic.
_MARKDOWN_STARS = r"\*{0,2}"
_FLEXIBLE_NUMBER = re.compile(rf"(?P<stars>{_MARKDOWN_STARS}){_NUMBER.pattern}(?P=stars)", re.ASCII)
# Both boundaries use the same multiplication, division and power operators.
_BINARY_OPERATOR = r"(?:[*/^×÷\u2044\u2215]|\\div(?![A-Za-z]))"
# Reject the last operand of e.g. "1 / (2)" or "1, 2".
_INCOMPLETE_PREFIX = re.compile(
    rf"(?:[+−-]|{_BINARY_OPERATOR}|[0-9](?:[ \t]*[,eE:])?"
    # Left operand and operator before a line break.
    rf"|[\w.)]{_MARKDOWN_STARS}\s*(?:[+−-]|{_BINARY_OPERATOR})[\s(]+)\Z"
)
# Reject a prefix of e.g. "1e+", "1,23", or "1 / 2", but allow units after a space.
_INVALID_SUFFIX = re.compile(
    r"\w|[ \t]*(?:"
    rf"[0-9+−=-]|{_BINARY_OPERATOR}"  # another operand or operator
    r"|[.,:%$(][ \t]*[+−.,0-9-]"  # a separator followed by part of another number
    r"|[eE](?![a-zA-Z]))"  # a detached exponent, as in "1 e3"
    rf"|\s+(?:=|{_BINARY_OPERATOR}|[+−-][\s(])"  # a binary operator or a detached sign on the next line
    rf"[\s(]*{_MARKDOWN_STARS}[+−-]?\.?[0-9]"
)
_FORMATTING = str.maketrans("−", "-", ",")


def _decimal_value(text: str | None) -> Decimal | None:
    if isinstance(text, str) and _NUMBER.fullmatch(text):
        try:
            return Decimal(text.translate(_FORMATTING))
        except InvalidOperation:  # The exponent exceeds Decimal's supported range.
            pass
    return None


def _answer_text(match):
    if match and not _INVALID_SUFFIX.match(match.string, match.end()):
        return match["number"].translate(_FORMATTING)
    return None


def _marked_answer(text):
    _, marker, tail = text.rpartition("####")
    if marker and tail.startswith(" "):
        return _answer_text(_NUMBER.match(tail, 1))
    return None


def extract_ground_truth(solution_str):
    answer = _marked_answer(solution_str)
    if _decimal_value(answer) is None:
        raise ValueError("Expected a decimal number after the final GSM8K '#### ' marker")
    return answer


def extract_solution(solution_str, method="strict"):
    assert method in ["strict", "flexible"]
    start = max(0, len(solution_str) - _SOLUTION_CLIP_CHARS)
    if method == "strict":
        return _marked_answer(solution_str[start:])

    # Validate the last candidate itself, even when an earlier number was well formed.
    matches = list(_FLEXIBLE_NUMBER.finditer(solution_str, start))
    if not matches:
        return None
    last = matches[-1]
    prefix = solution_str[max(0, start - 1) : last.start()]
    if prefix and (prefix[-1].isalnum() or prefix[-1] in "_."):
        return None
    # An opening star immediately after a closing delimiter can be an operator, as in "(2)*48*".
    if last["stars"] and prefix.endswith((")", "]", "}")):
        return None
    if _INCOMPLETE_PREFIX.search(prefix.rstrip(" \t$([{\"'")):
        return None
    return _answer_text(last)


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
    answer = _decimal_value(extract_solution(solution_str=solution_str, method=method))
    if answer is None:
        return 0
    return score if answer == _decimal_value(ground_truth) else format_score
