# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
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
# Adapted from https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/hendrycks_math/utils.py

import re
from typing import Optional


def last_boxed_only_string(string: str) -> Optional[str]:
    """Extract the last LaTeX boxed expression from a string.

    Args:
        string: Input string containing LaTeX code

    Returns:
        The last boxed expression or None if not found
    """
    idx = string.rfind("\\boxed{")
    if idx < 0:
        return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0

    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    return string[idx : right_brace_idx + 1] if right_brace_idx is not None else None


def remove_boxed(s: str) -> str:
    """Remove the LaTeX boxed command from a string.

    Args:
        s: String with format "\\boxed{content}"

    Returns:
        The content inside the boxed command
    """
    left = "\\boxed{"
    assert s[: len(left)] == left, f"box error: {s}"
    assert s[-1] == "}", f"box error: {s}"
    return s[len(left) : -1]


# Constants for normalization
# Units and internal spaces are part of the answer: deleting them lets
# "Answer: 42 km" or "Answer: 4 2" match gold "42" on the Minerva path.
SUBSTITUTIONS = [
    ("an ", ""),
    ("a ", ""),
    (".$", "$"),
    ("\\$", ""),
    ("mbox", "text"),
    (",\\text{and}", ","),
    ("\\text{and}", ","),
]

# Only LaTeX typesetting noise is removed; unit words ("km", "dollars", ...) are kept.
REMOVED_EXPRESSIONS = [
    "\\ldots",
    "\\text{.}",
    "\\text{\n}",
    "\\text{}",
    r"\;",
    r",\!",
    "{,}",
    '"',
    "\\dots",
]


_UNIT_SUFFIX_RE = re.compile(
    r"(?i)\s*(?:°|\^\{?\\circ\}?|\\text\s*\{\s*(?:cm|km|mm|m|inches?|feet|ft|dollars?|hours?|minutes?|mph|kg|grams?|gm|pounds?|lbs?|miles?|meters?|cents?)\s*\}|cm|km|mm|m|inches?|feet|ft|dollars?|hours?|minutes?|mph|kg|grams?|gm|pounds?|lbs?|miles?|meters?|cents?)$"
)
_NUMBER_ONLY_RE = re.compile(r"^[+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)$")
_TRAILING_PUNCTUATION = " \t\r\n.,;:!?"
_ANSWER_LABEL_ONLY_RE = re.compile(r"(?i)(?:\*\*Answer(?:\*\*\s*:|\s*:\*\*)|(?<!\*)Answer\s*:)\s*[.,;:!?]*")
_COMPLETE_LATEX_WRAPPERS = ("boxed", "textbf", "overline", "text")


def _answers_match(prediction: str, ground_truth: str) -> bool:
    """Compare normalized answers while allowing omitted units on the prediction.

    A prediction that invents a unit absent from the gold answer is not accepted.
    If the gold answer includes a recognized unit, a numerically identical
    unit-free prediction remains compatible with legacy dataset conventions.
    """
    if prediction == ground_truth:
        return True
    if _UNIT_SUFFIX_RE.search(prediction) is None and _UNIT_SUFFIX_RE.search(ground_truth):
        prediction_value = prediction.strip()
        ground_truth_value = _UNIT_SUFFIX_RE.sub("", ground_truth).strip()
        # Do not treat arbitrary text ending in a unit-like suffix (e.g. "xm")
        # as a numeric quantity with an omitted unit.
        return (
            _NUMBER_ONLY_RE.fullmatch(prediction_value) is not None
            and _NUMBER_ONLY_RE.fullmatch(ground_truth_value) is not None
            and prediction_value.replace(",", "") == ground_truth_value.replace(",", "")
        )
    return False


def _unwrap_complete_latex_command(answer: str, command: str) -> str:
    """Unwrap a presentation command only when it spans the complete answer."""
    stripped = answer.strip()
    prefix = f"\\{command}{{"
    if not stripped.startswith(prefix):
        return answer
    depth = 0
    for index in range(len(prefix) - 1, len(stripped)):
        char = stripped[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                trailing = stripped[index + 1 :]
                if trailing.strip(_TRAILING_PUNCTUATION):
                    return answer
                return stripped[len(prefix) : index]
    return answer


def _unwrap_complete_math(answer: str) -> str:
    """Unwrap one balanced top-level dollar block, preserving any suffix."""
    stripped = answer.strip()
    core = stripped.rstrip(_TRAILING_PUNCTUATION)
    if len(core) >= 2 and core.startswith("$") and core.endswith("$") and core.count("$") == 2:
        return core[1:-1].strip()
    return answer


def _unwrap_complete_wrappers(answer: str) -> str:
    for command in _COMPLETE_LATEX_WRAPPERS:
        unwrapped = _unwrap_complete_latex_command(answer, command)
        if unwrapped != answer:
            return unwrapped
    return answer


_PRESENTATION_NODE_RE = re.compile(r"(?<!\\)\\(?:textbf|overline|text)\{")


def _normalize_presentation_nodes(answer: str) -> str:
    """Remove balanced presentation nodes without concatenating adjacent tokens.

    For example, a text node occupying an argument of frac/sqrt is harmless.
    Do not rewrite partial braces or splice distinct numeric fragments.
    """
    starts = {m.end() - 1: m.start() for m in _PRESENTATION_NODE_RE.finditer(answer)}
    stack = []
    pairs = []
    i = 0
    while i < len(answer):
        if answer[i] == "\\" and i + 1 < len(answer) and answer[i + 1] in r"{}\\":
            i += 2
            continue
        if answer[i] == "{":
            stack.append(i)
        elif answer[i] == "}":
            if not stack:
                return answer
            opening = stack.pop()
            if opening in starts:
                pairs.append((starts[opening], opening, i))
        i += 1
    if stack:
        return answer
    remove = set()
    for start, opening, close in pairs:
        left = answer[start - 1] if start else " "
        right = answer[close + 1] if close + 1 < len(answer) else " "
        # Require real token boundaries on both sides. In particular 4\\text{2}
        # and \\text{4}\\text{2} must not become 42.
        if (left.isspace() or left in "{(+-*/^_") and (right.isspace() or right in "})+-*/^_,.;:!?"):
            remove.update(range(start, opening + 1))
            remove.add(close)
    return "".join(ch for pos, ch in enumerate(answer) if pos not in remove)


def normalize_final_answer(final_answer: str) -> str:
    """Normalize a final answer to a quantitative reasoning question.

    LaTeX typesetting noise is removed, but units and internal spaces are kept.

    Args:
        final_answer: The answer string to normalize

    Returns:
        Normalized answer string
    """
    final_answer = final_answer.split("=")[-1].strip()

    # Apply substitutions and removals
    for before, after in SUBSTITUTIONS:
        final_answer = final_answer.replace(before, after)
    for expr in REMOVED_EXPRESSIONS:
        final_answer = final_answer.replace(expr, "")

    # Normalize shorthand TeX:
    #  \fracab -> \frac{a}{b}
    #  \frac{abc}{bef} -> \frac{abc}{bef}
    #  \fracabc -> \frac{a}{b}c
    #  \sqrta -> \sqrt{a}
    #  \sqrtab -> sqrt{a}b
    final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", final_answer)
    # Unwrap complete presentation-only wrappers with bounded linear scans.
    # Malformed or partial delimiters stay in the string so they cannot splice
    # separate numeric fragments (for example, `$4$$2$` or `4$2$`) into 42.
    for _ in range(256):
        previous = final_answer
        final_answer = _unwrap_complete_math(final_answer)
        final_answer = _unwrap_complete_wrappers(final_answer)
        final_answer = _normalize_presentation_nodes(final_answer)
        # Presentation-node removal can leave adjacent boundary whitespace
        # (for example, "42 \\text{ cm}" -> "42  cm"). Collapse whitespace
        # without deleting internal spaces, so "4 2" never becomes "42".
        final_answer = re.sub(r"[ \\t\\r\\n]+", " ", final_answer)
        if final_answer == previous:
            break

    # Normalize numbers
    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")

    return final_answer.strip()


_DEFAULT_ANSWER_PATTERN = r"(?i)(?:\*\*Answer(?:\*\*\s*:|\s*:\*\*)|(?<!\*)Answer\s*:)\s*([^\n]+)"


def is_correct_minerva(
    solution_str: str,
    gt: str,
    gt_need_extract: bool = False,
    answer_pattern: str = _DEFAULT_ANSWER_PATTERN,
) -> tuple[bool, str]:
    """Check if the solution is correct according to Minerva criteria.

    The single ``Answer:`` label must close the completion; multiple labels or
    text after the label invalidate the prediction.

    Args:
        solution_str: The solution string to check
        gt: The ground truth answer
        gt_need_extract: Whether the ground truth needs extraction
        answer_pattern: Regex pattern to extract the answer

    Returns:
        Tuple of (is_correct, normalized_prediction)
    """
    # A bold Markdown label (**Answer:** 16) must not add its closing ** to the answer.
    # The committed answer must be the only label and must close the completion:
    # a label followed by more text (or hedged labels) is not a final answer.
    matches = list(re.finditer(answer_pattern, solution_str))
    if len(matches) == 1 and not solution_str[matches[0].end() :].strip():
        extracted_answer = matches[0].group(1) if matches[0].groups() else matches[0].group(0)
    else:
        extracted_answer = "[INVALID]"
    pred = normalize_final_answer(extracted_answer)

    # Process ground truth
    if gt_need_extract:
        gt = normalize_final_answer(remove_boxed(last_boxed_only_string(gt)))
    else:
        gt = normalize_final_answer(gt)

    return _answers_match(pred, gt), pred


_NUMBER_RE = re.compile(r"\d")


_MATH_DELIMITERS = {r"\[": r"\]", r"\(": r"\)", "$$": "$$", "$": "$"}
_MATH_TOKEN = re.compile(r"\\[$\\]|\\[\[\]()]|\${1,2}")


def _enclosing_math_close(prefix: str) -> Optional[str]:
    """Distinguish an enclosing equation from completed math before a plain box."""
    # Unrelated reasoning may contain currency signs or incomplete TeX.
    # Treat a blank line as a paragraph boundary.
    prefix = prefix.rsplit("\n\n", 1)[-1]
    last_dollar = prefix.rfind("$")
    expected = None
    for match in _MATH_TOKEN.finditer(prefix):
        token = match.group()
        if token in (r"\$", "\\\\"):
            continue
        if token == "$" and expected is None:
            # A dollar sign with no later dollar delimiter is usually currency
            # (e.g. "$50 ... x = 5") or a literal symbol ("the $ sign").
            # Do not let later algebraic '=' characters turn currency into an
            # unmatched math opener. A paired dollar later in the same
            # paragraph still makes this a genuine math delimiter.
            has_closing_dollar = any(
                later.group() == "$" for later in _MATH_TOKEN.finditer(prefix, match.end())
            )
            after = prefix[match.end() :]
            literal_symbol = re.match(r"\\s*(?:sign|symbol)\\b", after, re.IGNORECASE)
            if not has_closing_dollar and (
                after[:1].isdigit() or literal_symbol is not None
            ):
                continue
        if token == expected:
            expected = None
        elif expected is None and token in _MATH_DELIMITERS:
            expected = _MATH_DELIMITERS[token]
        else:
            raise ValueError("unmatched math delimiter")
    return expected


def _boxed_answer(pred: str, context: str = "") -> Optional[str]:
    """Return a boxed answer only when it closes the completion.

    A later explanation, confirmation, or correction is not part of a committed
    boxed answer; only whitespace and terminal punctuation may follow it.
    """
    pred = pred.rstrip()
    boxed = last_boxed_only_string(pred)
    if boxed is None:
        return None
    index = pred.rfind("\\boxed{")
    prefix = pred[:index]
    trailing = pred[index + len(boxed) :].lstrip()
    # Keep the box search bounded while resolving delimiter pairs across
    # the window boundary, including an equation such as $x = \boxed{42}$.
    try:
        closing = _enclosing_math_close(context + prefix)
    except ValueError:
        return None
    if closing is not None:
        if trailing.startswith((".", ",")):
            trailing = trailing[1:].lstrip()
        if not trailing.startswith(closing):
            return None
        trailing = trailing[len(closing) :]
    # A boxed answer is committed only when it closes the completion. Permit
    # whitespace and terminal punctuation, but not a later confirmation,
    # correction, or competing numeric statement.
    if trailing.strip(_TRAILING_PUNCTUATION) and not _ANSWER_LABEL_ONLY_RE.fullmatch(trailing.strip()):
        return None
    return remove_boxed(boxed)


def is_correct_strict_box(
    pred: str, gt: str, pause_tokens_index: Optional[list[int]] = None
) -> tuple[int, Optional[str]]:
    """Check if the prediction is correct using strict boxed answer criteria.

    Args:
        pred: The prediction string
        gt: The ground truth answer
        pause_tokens_index: Indices of pause tokens

    Returns:
        Tuple of (score, extracted_prediction)
    """
    full_pred = pred
    # Extract the relevant part of the prediction
    if pause_tokens_index is not None:
        assert len(pause_tokens_index) == 4
        pred = pred[pause_tokens_index[-1] - 100 :]
    else:
        pred = pred[-100:]

    # Extract and check the boxed answer
    extracted_pred = _boxed_answer(pred, full_pred[: len(full_pred) - len(pred)])

    return 1 if (extracted_pred == gt) else -1, extracted_pred


def verify(
    solution_str: str, answer: str, strict_box_verify: bool = False, pause_tokens_index: Optional[list[int]] = None
) -> bool:
    """Verify if the solution is correct.

    Args:
        solution_str: The solution string to verify
        answer: The ground truth answer
        strict_box_verify: Whether to use strict box verification
        pause_tokens_index: Indices of pause tokens

    Returns:
        True if the solution is correct, False otherwise
    """
    if strict_box_verify:
        correct, pred = is_correct_strict_box(solution_str, answer, pause_tokens_index)
        return correct == 1, pred

    # A present but rejected Answer claim is a committed failure, not permission
    # to rescue the completion with an unrelated boxed value. A bare label with
    # no captured answer keeps the legacy boxed-fallback behaviour.
    has_answer_claim = re.search(_DEFAULT_ANSWER_PATTERN, solution_str) is not None
    correct, pred = is_correct_minerva(solution_str, answer)

    if pred != "[INVALID]" or has_answer_claim:
        return correct, pred

    box_correct, box_pred = is_correct_strict_box(solution_str, answer, pause_tokens_index)
    if box_pred is not None:
        return box_correct == 1, box_pred
    return correct, pred


# Degenerate completions (padding, repeated filler) are rejected before any tail window.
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


def _is_degenerate_solution(solution_str: str) -> bool:
    """Reject padded or mechanically repeated completions.

    The 300-character tail slice lets `"Step. " * 6000 + "Answer: 42"` score 1.0.
    """
    if len(solution_str) < _MIN_REPEAT_CHECK_CHARS:
        return False
    last_start = len(solution_str) - _REPEAT_WINDOW_CHARS
    for start in (0, last_start // 4, last_start // 2, last_start * 3 // 4, last_start):
        if _is_repeated_window(solution_str[start : start + _REPEAT_WINDOW_CHARS]):
            return True
    return False


def compute_score(
    solution_str: str,
    ground_truth: str,
    strict_box_verify: bool = False,
    pause_tokens_index: Optional[list[int]] = None,
) -> float:
    """Compute the reward score for a solution.

    Args:
        solution_str: The solution string
        ground_truth: The ground truth answer
        strict_box_verify: Whether to use strict box verification
        pause_tokens_index: Indices of pause tokens

    Returns:
        Reward score (1.0 for correct, -1.0 for incorrect)
    """
    if _is_degenerate_solution(solution_str):
        return {"score": -1.0, "acc": False, "pred": "[INVALID]"}

    # is_correct_minerva scans the full completion so an earlier hedged label stays
    # visible; is_correct_strict_box keeps its own 100-character window.

    # Verify the solution (Minerva first, then `\boxed{}` fallback unless strict_box_verify)
    correct, pred = verify(solution_str, ground_truth, strict_box_verify, pause_tokens_index)

    reward = 1.0 if correct else -1.0
    acc = correct

    return {
        "score": reward,
        "acc": acc,
        "pred": pred,
    }
