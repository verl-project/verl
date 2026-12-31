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

_CLOSING = {"(": ")", "[": "]", "{": "}"}


def _matching_close(text: str, start: int) -> int | None:
    """Return the index of the matching delimiter, or None for an incomplete group."""
    opening = text[start]
    closing = _CLOSING[opening]
    depth = 0
    for i in range(start, len(text)):
        if text[i] == opening:
            depth += 1
        elif text[i] == closing:
            depth -= 1
            if depth == 0:
                return i
    return None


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

    end = _matching_close(string, idx + len(r"\boxed"))
    return string[idx : end + 1] if end is not None else None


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
SUBSTITUTIONS = [
    ("an ", ""),
    ("a ", ""),
    (".$", "$"),
    ("\\$", ""),
    (r"\ ", ""),
    (" ", ""),
    ("mbox", "text"),
    (",\\text{and}", ","),
    ("\\text{and}", ","),
    ("\\text{m}", "\\text{}"),
]

REMOVED_EXPRESSIONS = [
    "square",
    "ways",
    "integers",
    "dollars",
    "mph",
    "inches",
    "hours",
    "km",
    "units",
    "\\ldots",
    "sue",
    "points",
    "feet",
    "minutes",
    "digits",
    "cents",
    "degrees",
    "cm",
    "gm",
    "pounds",
    "meters",
    "meals",
    "edges",
    "students",
    "childrentickets",
    "multiples",
    "\\text{s}",
    "\\text{.}",
    "\\text{\ns}",
    "\\text{}^2",
    "\\text{}^3",
    "\\text{\n}",
    "\\text{}",
    r"\mathrm{th}",
    r"^\circ",
    r"^{\circ}",
    r"\;",
    r",\!",
    "{,}",
    '"',
    "\\dots",
]


_IDENTIFIER = r"\\?[^\W\d_](?:_\{[^{}]+\}|\w)*"
# A coefficient ends a TeX command, even without whitespace in \sin2x.
_DEPENDENCY_TOKEN = re.compile(rf"\\[A-Za-z]+(?=\d)|{_IDENTIFIER}")
_ASSIGNMENT_TOKEN = re.compile(
    r"[\[\](){}]|" rf"(?:^(?:[^\W\d_]+\s+)*|[,;](?:\s*and\b)?|\band\b)\s*({_IDENTIFIER})\s*="
)


def _parse_assignments(answer: str) -> list[tuple[str, str]]:
    """Find top-level name=value pairs without splitting tuples or grouped numbers."""
    if answer.count("=") < 2:
        return []

    # Remove presentation around assignments before looking for separators.
    while box := last_boxed_only_string(answer):
        answer = answer.replace(box, remove_boxed(box))
    answer = re.sub(r"(?:[,;]\s*)?\\(?:text|mbox)\{\s*and\s*\}", ",", answer)
    answer = re.sub(r"\\(?:text|mbox|textbf|overline)\{([^{}]+)\}(?=\s*=)", r"\1", answer)
    answer = re.sub(rf"(?:[,;]\s*)?(?:\\(?:q?quad\b|[ ,;:!]))+(?=\s*\$?{_IDENTIFIER}\s*=)", ",", answer)
    answer = re.sub(r"\\[ ,;:!]", " ", answer)
    answer = re.sub(r"\\(?:left|right)\s*\\?([()\[\]{}])", r"\1", answer)

    # Drop surrounding prose only if all assignments are inside the math spans.
    spans = re.fullmatch(r"[^$=]*\$([^$]+(?:\$\s*[,;]?\s*(?:and\s*)?\$[^$]+)*)\$[^$=]*", answer)
    answer = spans[1] if spans else answer.strip().strip("$")
    answer = re.sub(rf"\$\s*(?:and\s*)?\$(?=\s*{_IDENTIFIER}\s*=)", ",", answer).replace("$", "").strip()
    while answer and answer[0] in _CLOSING and _matching_close(answer, 0) == len(answer) - 1:
        answer = answer[1:-1].strip()

    # Ignore nested equalities such as P(X=1,Y=2)=0.5.
    headers = []
    depth = 0
    for token in _ASSIGNMENT_TOKEN.finditer(answer):
        if token[0] in _CLOSING:
            depth += 1
        elif token[0] in _CLOSING.values():
            depth -= 1
            if depth < 0:
                return []
        elif depth == 0:
            headers.append(token)
    if len(headers) < 2 or headers[0].start() != 0:
        return []

    ends = [header.start() for header in headers[1:]] + [len(answer)]
    return [(header[1], answer[header.end() : end].strip()) for header, end in zip(headers, ends, strict=True)]


def _expand_shorthand(value: str) -> str:
    # Minerva accepts \fracab and \sqrta as shorthand for \frac{a}{b} and \sqrt{a}.
    value = re.sub(r"frac([^{])(.)", r"frac{\1}{\2}", value)
    return re.sub(r"sqrt([^{])", r"sqrt{\1}", value)


def _symbol_key(name: str) -> str:
    """Treat x_1 and x_{1} as the same symbol only when checking dependencies."""
    return re.sub(r"_\{(\w)\}", r"_\1", name)


def _can_reorder(pairs: list[tuple[str, str]]) -> bool:
    """Check dependencies before whitespace removal joins TeX commands to their arguments."""
    names = {_symbol_key(name) for name, _ in pairs}
    if len(names) != len(pairs):
        return False
    for _, value in pairs:
        if not value or "=" in value:
            return False
        value = _expand_shorthand(value)
        for token in _DEPENDENCY_TOKEN.finditer(value):
            symbol = _symbol_key(token[0])
            if symbol in REMOVED_EXPRESSIONS:
                continue
            # Treat xy as a possible product, but keep function names like exp(2) whole.
            bare = symbol.isalpha() and not value[token.end() :].lstrip().startswith("(")
            if symbol in names or (bare and not names.isdisjoint(symbol)):
                return False
    return True


def normalize_final_answer(final_answer: str) -> str:
    """Normalize a final answer to a quantitative reasoning question.

    Args:
        final_answer: The answer string to normalize

    Returns:
        Normalized answer string
    """
    return _normalize_assignments(final_answer) or _normalize_value(final_answer.rsplit("=", 1)[-1])


def _normalize_assignments(answer: str) -> str | None:
    """Return a shared vote key for labeled and boxed assignment lists."""
    pairs = _parse_assignments(answer)
    if not pairs:
        return None

    if _can_reorder(pairs):
        pairs.sort()
    return ",".join(f"{name}={_normalize_value(value, assignment=True)}" for name, value in pairs)


def _normalize_value(final_answer: str, *, assignment: bool = False) -> str:
    """Apply Minerva substitutions only to the scalar or right-hand side."""
    if assignment:
        # Preserve variables like "a" in "a + 1" before removing English articles.
        final_answer = "".join(final_answer.split())
    for before, after in SUBSTITUTIONS:
        final_answer = final_answer.replace(before, after)
    for expr in REMOVED_EXPRESSIONS:
        final_answer = final_answer.replace(expr, "")

    final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", final_answer)
    final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", final_answer)

    final_answer = _expand_shorthand(final_answer).replace("$", "")

    # Only collapse complete grouped numbers in assignments. Keep legacy scalar behavior.
    digits = final_answer.replace(",", "")
    if assignment:
        return digits if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", final_answer) else final_answer
    return digits if digits.isdigit() else final_answer.strip()


def is_correct_minerva(
    solution_str: str,
    gt: str,
    gt_need_extract: bool = False,
    answer_pattern: str = r"(?i)(?:\*\*Answer(?:\*\*\s*:|\s*:\*\*)|(?<!\*)Answer\s*:)\s*([^\n]+)",
) -> tuple[bool, str]:
    """Check if the solution is correct according to Minerva criteria.

    Args:
        solution_str: The solution string to check
        gt: The ground truth answer
        gt_need_extract: Whether the ground truth needs extraction
        answer_pattern: Regex pattern to extract the answer

    Returns:
        Tuple of (is_correct, normalized_prediction)
    """
    # A bold Markdown label (**Answer:** 16) must not add its closing ** to the answer.
    match = re.findall(answer_pattern, solution_str)
    if not match:
        return False, "[INVALID]"

    pred = normalize_final_answer(match[-1])
    if gt_need_extract:
        gt = remove_boxed(last_boxed_only_string(gt))
    return pred == normalize_final_answer(gt), pred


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
    # Extract the relevant part of the prediction
    if pause_tokens_index is not None:
        assert len(pause_tokens_index) == 4
        pred = pred[pause_tokens_index[-1] - 100 :]
    else:
        pred = pred[-100:]

    # Extract and check the boxed answer
    boxed_pred = last_boxed_only_string(pred)
    extracted_pred = remove_boxed(boxed_pred) if boxed_pred is not None else None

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

    # Prefer Minerva (`Answer: ...`); fall back to `\boxed{}` when it fails.
    correct, pred = is_correct_minerva(solution_str, answer)
    if pred != "[INVALID]":
        return correct, pred

    box_correct, box_pred = is_correct_strict_box(solution_str, answer, pause_tokens_index)
    if box_pred is None:
        return correct, pred
    if normalized := _normalize_assignments(box_pred):
        return normalized == normalize_final_answer(answer), normalized
    return box_correct == 1, box_pred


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
    # Limit solution length for efficiency
    solution_str = solution_str[-300:]  # The longest answer in MATH-500 has 159 characters

    # Verify the solution (Minerva first, then `\boxed{}` fallback unless strict_box_verify)
    correct, pred = verify(solution_str, ground_truth, strict_box_verify, pause_tokens_index)

    reward = 1.0 if correct else -1.0
    acc = correct

    return {
        "score": reward,
        "acc": acc,
        "pred": pred,
    }
