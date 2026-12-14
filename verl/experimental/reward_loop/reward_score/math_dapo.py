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


_DEFAULT_ANSWER_PATTERN = r"(?i)(?:\*\*Answer(?:\*\*\s*:|\s*:\*\*)|(?<!\*)Answer\s*:)\s*([^\n]+)"
_MATH_SPAN_RE = re.compile(
    r"\$\$([^$]+)\$\$|(?<!\$)\$([^$]+)\$(?!\$)|\\\((.+?)\\\)|\\\[(.+?)\\\]",
    re.DOTALL,
)
_LATEX_OP_SPACED = (
    r"\\(?:times|cdot|div|pm|mp|frac|dfrac|tfrac|sqrt|le|leq|ge|geq|ne|neq|approx|equiv|ast|star)(?![A-Za-z])"
)
# In normalize_final_answer, SUBSTITUTIONS removes spaces before _OUTER_MATH_RE runs,
# so exclude only non-operator LaTeX formatting commands (`\left`, `\newline`, `\pmb{`).
_LATEX_OP_COMPACT = (
    r"\\(?:times|cdot|div|pm(?!b\{)|mp|frac|dfrac|tfrac|sqrt"
    r"|leq|le(?!ft[\(\[\{\|\.\\])|geq|ge|neq|ne(?!wline(?![A-Za-z]))|approx|equiv|ast|star)"
)
_MATH_CHARS = r"0-9+\-*/^=<>%\u2212\u00b1\u2213\u00d7\u00f7\u22c5\u221a\u2264\u2265\u2260\u2248"
_OUTER_MATH_RE = re.compile(rf"[{_MATH_CHARS}]|{_LATEX_OP_COMPACT}")
_MATH_OPS_ONLY_RE = re.compile(rf"[{_MATH_CHARS.replace('0-9', '')}]|{_LATEX_OP_COMPACT}")
_PRECEDING_MATH_OP_RE = re.compile(
    rf"(?:[{_MATH_CHARS.replace('=', '')}]|{_LATEX_OP_SPACED}|\\(?:d?t?frac|binom)\{{[^{{}}]*\}})$"
)
_TRAILING_PROSE_START_RE = re.compile(
    r"^(?:(?:[,;:\u2013\u2014]\s*)?(?!(?:mod|plus|minus|times|over|or)\b)[A-Za-z]{2,}\b"
    r"|\([A-Za-z]{2,}\s[^()+\-*/^=<>%\\\u2212\u00b1\u2213\u00d7\u00f7\u22c5\u221a\u2264\u2265\u2260\u2248]*\))"
)
_OPEN_DELIMS = (
    r"\left(",
    r"\left[",
    r"\left\{",
    r"\bigl(",
    r"\Bigl(",
    r"\big(",
    r"\Big(",
    r"\(",
    r"\[",
    r"\{",
    "$",
    "(",
    "[",
    "{",
)
_CLOSE_DELIMS = (
    r"\right)",
    r"\right]",
    r"\right\}",
    r"\bigr)",
    r"\Bigr)",
    r"\big)",
    r"\Big)",
    r"\)",
    r"\]",
    r"\}",
    "$",
    ")",
    "]",
    "}",
)
# Paired Markdown emphasis (`**...**` / `*...*`) without inner whitespace; excludes `*` inside so linear-time.
_MD_BOLD_RE = re.compile(r"(?<![A-Za-z0-9*$])\*\*(?!\s|\*)([^*]+?)(?<!\s|\*)\*\*(?![A-Za-z0-9*$])")
_MD_ITALIC_RE = re.compile(r"(?<![A-Za-z0-9*$])\*(?!\s|\*)([^\n*]+?)(?<!\s|\*)\*(?![A-Za-z0-9*$])")


def _strip_edge_delims(text: str, tokens: tuple[str, ...], from_end: bool) -> str:
    """Deterministically strip delimiter tokens and whitespace from one end of ``text``."""
    while True:
        text = text.rstrip() if from_end else text.lstrip()
        for tok in tokens:
            if from_end and text.endswith(tok):
                text = text[: -len(tok)]
                break
            if not from_end and text.startswith(tok):
                text = text[len(tok) :]
                break
        else:
            return text


def _strip_markdown_emphasis(text: str, strip_leading_orphan: bool = False) -> str:
    """Strip paired Markdown ``*`` / ``**`` wrappers while preserving arithmetic ``*`` / ``**``."""
    if "*" not in text:
        return text
    text = _MD_BOLD_RE.sub(r"\1", text)
    text = _MD_ITALIC_RE.sub(r"\1", text)
    if strip_leading_orphan and text.startswith("**") and not text.startswith("***"):
        text = text[2:]
    return text


def normalize_final_answer(final_answer: str) -> str:
    """Normalize a final answer to a quantitative reasoning question.

    Args:
        final_answer: The answer string to normalize

    Returns:
        Normalized answer string
    """
    if any(tok in final_answer for tok in ("$", r"\(", r"\[", r"\boxed{")):
        final_answer = _strip_markdown_emphasis(final_answer, strip_leading_orphan=True)
    final_answer = final_answer.split("=")[-1]

    # Apply substitutions and removals
    for before, after in SUBSTITUTIONS:
        final_answer = final_answer.replace(before, after)
    for expr in REMOVED_EXPRESSIONS:
        final_answer = final_answer.replace(expr, "")

    # Unwrap a single math span ($...$, $$...$$, \(...\), \[...\]) only when
    # no digits or math operators sit outside it (avoiding silent truncation of
    # multi-term expressions like "$42$ + $99$" or "-$42$", and avoiding empty
    # matches on display-math "$$...$$").
    math_spans = list(_MATH_SPAN_RE.finditer(final_answer))
    if len(math_spans) == 1:
        span = math_spans[0]
        outer = final_answer[: span.start()] + final_answer[span.end() :]
        if not _OUTER_MATH_RE.search(outer):
            final_answer = next(group for group in span.groups() if group is not None)

    final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)

    if final_answer.count("\\boxed{") == 1:
        boxed = last_boxed_only_string(final_answer)
        if boxed is not None:
            idx = final_answer.rfind("\\boxed{")
            outer = final_answer[:idx] + final_answer[idx + len(boxed) :]
            if not _OUTER_MATH_RE.search(outer):
                final_answer = remove_boxed(boxed)

    # Normalize shorthand TeX:
    #  \fracab -> \frac{a}{b}
    #  \frac{abc}{bef} -> \frac{abc}{bef}
    #  \fracabc -> \frac{a}{b}c
    #  \sqrta -> \sqrt{a}
    #  \sqrtab -> sqrt{a}b
    final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", final_answer)
    for delim in ("$", r"\(", r"\)", r"\[", r"\]"):
        final_answer = final_answer.replace(delim, "")

    final_answer = final_answer.strip()

    # Normalize numbers
    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")

    return final_answer


def _extract_minerva_match(
    solution_str: str,
    answer_pattern: str = _DEFAULT_ANSWER_PATTERN,
) -> tuple[Optional[str], Optional[int]]:
    """Extract the last Minerva ``Answer:`` match and its end offset in ``solution_str``.

    If the captured line leaves a display-math block (``$$`` or ``\\[``) unclosed,
    continue through the matching closing delimiter on subsequent lines.
    """
    matches = list(re.finditer(answer_pattern, solution_str))
    if not matches:
        return None, None

    last_match = matches[-1]
    if last_match.lastindex is not None:
        extracted = last_match.group(last_match.lastindex)
        group_start = last_match.start(last_match.lastindex)
    else:
        extracted = last_match.group(0)
        group_start = last_match.start()
    match_end = last_match.end()

    stripped = extracted.strip()
    unclosed_open: Optional[tuple[str, str]] = None
    if stripped.count("$$") % 2 == 1:
        unclosed_open = ("$$", "$$")
    else:
        last_open = stripped.rfind(r"\[")
        if last_open != -1 and last_open > stripped.rfind(r"\]"):
            unclosed_open = (r"\[", r"\]")

    if unclosed_open is not None:
        open_delim, close_delim = unclosed_open
        open_start = group_start + extracted.rfind(open_delim)
        close_idx = solution_str.find(close_delim, open_start + len(open_delim))
        if close_idx != -1:
            close_end = close_idx + len(close_delim)
            line_end = solution_str.find("\n", close_end)
            match_end = len(solution_str) if line_end == -1 else line_end
            extracted = solution_str[group_start:match_end].strip()

    return extracted, match_end


def is_correct_minerva(
    solution_str: str,
    gt: str,
    gt_need_extract: bool = False,
    answer_pattern: str = _DEFAULT_ANSWER_PATTERN,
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
    extracted, _ = _extract_minerva_match(solution_str, answer_pattern)
    extracted_answer = extracted if extracted is not None else "[INVALID]"
    pred = normalize_final_answer(extracted_answer)

    # Process ground truth
    if gt_need_extract:
        gt = normalize_final_answer(remove_boxed(last_boxed_only_string(gt)))
    else:
        gt = normalize_final_answer(gt)

    return (pred == gt), pred


def _find_last_boxed_span(
    solution_str: str,
    pause_tokens_index: Optional[list[int]] = None,
) -> Optional[tuple[int, int]]:
    """Return ``(start, end)`` offsets in ``solution_str`` of the last valid ``\\boxed{...}``."""
    if pause_tokens_index is not None:
        assert len(pause_tokens_index) == 4
        offset = pause_tokens_index[-1] - 100
        if offset < 0:
            offset = max(len(solution_str) + offset, 0)
    else:
        offset = max(len(solution_str) - 100, 0)

    window = solution_str[offset:]
    boxed = last_boxed_only_string(window)
    if boxed is None:
        return None
    start = offset + window.rfind("\\boxed{")
    return start, start + len(boxed)


def _outer_math_expression_around_box(
    solution_str: str,
    box_start: int,
    box_end: int,
    min_start: int,
) -> Optional[str]:
    """Return the surrounding expression if ``solution_str[box_start:box_end]`` is part of larger math."""
    line_start = solution_str.rfind("\n", 0, box_start) + 1
    expr_start = max(line_start, min_start)
    before_box = solution_str[expr_start:box_start]

    if not before_box.strip() and line_start > 0:
        prev_end = len(solution_str[:line_start].rstrip("\r\n"))
        if prev_end >= min_start:
            prev_line_start = solution_str.rfind("\n", 0, prev_end) + 1
            prev_line = solution_str[prev_line_start:prev_end]
            prev_rstrip = prev_line.rstrip()
            prefix = solution_str[:prev_end]
            opens_dollar = prev_rstrip.endswith("$$") and prefix.count("$$") % 2 == 1
            opens_bracket = prev_rstrip.endswith(r"\[") and prefix.rfind(r"\[") > prefix.rfind(r"\]")
            if opens_dollar or opens_bracket:
                before_box = prev_line
                expr_start = prev_line_start

    line_end = solution_str.find("\n", box_end)
    expr_end = len(solution_str) if line_end == -1 else line_end
    after_box = solution_str[box_end:expr_end]

    # If the boxed expression is on its own line inside an open multiline display-math
    # block, also inspect the closing delimiter's line for trailing arithmetic.
    if not after_box.strip() and line_end != -1:
        rest = solution_str[line_end + 1 :]
        stripped_rest = rest.lstrip()
        before_prefix = solution_str[:box_start]
        closes_dollar = stripped_rest.startswith("$$") and before_prefix.count("$$") % 2 == 1
        closes_bracket = stripped_rest.startswith(r"\]") and before_prefix.rfind(r"\[") > before_prefix.rfind(r"\]")
        if closes_dollar or closes_bracket:
            lead = len(rest) - len(stripped_rest)
            next_nl = stripped_rest.find("\n")
            after_box = stripped_rest if next_nl == -1 else stripped_rest[:next_nl]
            expr_end = line_end + 1 + lead + len(after_box)

    if "\\boxed{" in before_box:
        return solution_str[expr_start:expr_end]

    if "*" in before_box or "*" in after_box:
        sep = "\x00" if "\x00" not in (before_box + after_box) else "\ue000"
        if sep not in before_box and sep not in after_box:
            cleaned = _strip_markdown_emphasis(before_box + sep + after_box)
            before_box, after_box = cleaned.split(sep, 1)

    before_trimmed = _strip_edge_delims(before_box, _OPEN_DELIMS, from_end=True)
    if _PRECEDING_MATH_OP_RE.search(before_trimmed):
        return solution_str[expr_start:expr_end]

    after_trimmed = _strip_edge_delims(after_box, _CLOSE_DELIMS, from_end=False)
    if after_trimmed:
        after_clause = re.split(r"[.!?](?:\s|$)", after_trimmed, maxsplit=1)[0]
        if after_clause:
            check_re = _MATH_OPS_ONLY_RE if _TRAILING_PROSE_START_RE.match(after_clause) else _OUTER_MATH_RE
            if check_re.search(after_clause):
                return solution_str[expr_start:expr_end]

    return None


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

    # Compare Minerva (`Answer: ...`) and `\boxed{...}` positions so a final
    # `\boxed{...}` occurring after an earlier prose `answer:` is not preempted.
    extracted, minerva_end = _extract_minerva_match(solution_str)
    box_span = _find_last_boxed_span(solution_str, pause_tokens_index)
    if box_span is not None and (minerva_end is None or box_span[0] >= minerva_end):
        box_start, box_end = box_span
        box_correct, box_pred = is_correct_strict_box(solution_str, answer, pause_tokens_index)
        if box_pred is not None:
            if minerva_end is not None:
                compound_expr = _outer_math_expression_around_box(solution_str, box_start, box_end, minerva_end)
                if compound_expr is not None:
                    return False, normalize_final_answer(compound_expr)
                norm_pred = normalize_final_answer(box_pred)
                norm_gt = normalize_final_answer(answer)
                return (norm_pred == norm_gt), norm_pred
            return box_correct == 1, box_pred

    if extracted is not None:
        pred = normalize_final_answer(extracted)
        gt = normalize_final_answer(answer)
        if pred != "[INVALID]":
            return (pred == gt), pred

    box_correct, box_pred = is_correct_strict_box(solution_str, answer, pause_tokens_index)
    if box_pred is not None:
        return box_correct == 1, box_pred
    return False, "[INVALID]"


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
