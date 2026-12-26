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


_HARMONY_FINAL_MARKER = "assistantfinal"
_DEFAULT_ANSWER_PATTERN = r"(?i)(?:\*\*Answer(?:\*\*\s*:|\s*:\*\*)|(?<!\*)Answer\s*:)\s*([^\n]+)"
_MATH_SPAN_RE = re.compile(
    r"\$\$([^$]+)\$\$|(?<!\$)\$([^$]+)\$(?!\$)|\\\((.+?)\\\)|\\\[(.+?)\\\]",
    re.DOTALL,
)
# In normalize_final_answer, SUBSTITUTIONS removes spaces before _OUTER_MATH_RE runs,
# so exclude only non-operator LaTeX formatting commands (`\left`, `\newline`, `\pmb{`).
_LATEX_OP_COMPACT = (
    r"\\(?:times|cdot|div|pm(?!b\{)|mp|frac|dfrac|tfrac|sqrt"
    r"|leq|le(?!ft[\(\[\{\|\.\\])|geq|ge|neq|ne(?!wline(?![A-Za-z]))|approx|equiv|ast|star)"
)
_MATH_CHARS = r"0-9+\-*/^=<>%\u2212\u00b1\u2213\u00d7\u00f7\u22c5\u221a\u2264\u2265\u2260\u2248"
_OUTER_MATH_RE = re.compile(rf"[{_MATH_CHARS}]|{_LATEX_OP_COMPACT}")
# A letter or LaTeX symbol (`\alpha`) glued to a math span / box is a variable factor (`\(42\)x`, `x\boxed{42}`).
_NON_SYMBOL_CMDS = r"(?:text|textbf|mathrm|quad|qquad|newline|left|right|bigl|bigr|Bigl|Bigr|big|Big)\b"
_ATTACHED_AFTER_RE = re.compile(rf"[A-Za-z]|\\(?!{_NON_SYMBOL_CMDS})[A-Za-z]")
# Each alternative starts with a distinct character, so these stay linear-time.
_ATTACHED_BEFORE_RE = re.compile(
    r"[A-Za-z](?<!\\left)(?<!\\bigl)(?<!\\Bigl)(?<!\\big)(?<!\\Big)(?:\$|\\left[(\[]|\\[(\[]|[(\[{])*$"
)
_CLOSERS_RE = re.compile(r"(?:\\right[)\]}]|\\[)\]]|[)\]}$])*")
# Same idea after whitespace: a lone letter (not the articles "a"/"A"/"I") or a LaTeX symbol follows the box.
_SEPARATED_SYMBOL_RE = re.compile(rf"(?![AIa])[A-Za-z](?![A-Za-z])|\\(?!{_NON_SYMBOL_CMDS})[A-Za-z]")
# Words that continue a math expression rather than start a prose clause (`\boxed{42} sin x`, `42 mod 5`).
_MATH_WORD_RE = re.compile(
    r"(?:mod|plus|minus|times|over|or|sin|cos|tan|cot|sec|csc|log|ln|exp|det|gcd|lcm|min|max|lim|sum|prod)\b"
)
# Paired Markdown emphasis (`**...**` / `*...*`) without inner whitespace; excludes `*` inside so linear-time.
_MD_BOLD_RE = re.compile(r"(?<![A-Za-z0-9*$])\*\*(?!\s|\*)([^*]+?)(?<!\s|\*)\*\*(?![A-Za-z0-9*$])")
_MD_ITALIC_RE = re.compile(r"(?<![A-Za-z0-9*$])\*(?!\s|\*)([^\n*]+?)(?<!\s|\*)\*(?![A-Za-z0-9*$])")


def _strip_markdown_emphasis(text: str, strip_leading_orphan: bool = False) -> str:
    """Strip paired Markdown ``*`` / ``**`` wrappers while preserving arithmetic ``*`` / ``**``."""
    if "*" not in text:
        return text
    text = _MD_BOLD_RE.sub(r"\1", text)
    text = _MD_ITALIC_RE.sub(r"\1", text)
    if strip_leading_orphan and text.startswith("**") and not text.startswith("***"):
        text = text[2:]
    # The closing half of a bold label that opened before the captured text (`**Final Answer: $\boxed{62}$**`).
    trimmed = text.rstrip()
    if strip_leading_orphan and trimmed.endswith("**") and not trimmed.endswith("***") and text.count("**") % 2 == 1:
        text = trimmed[:-2]
    return text


def _has_attached_symbol(before: str, after: str) -> bool:
    """Return True if a variable/symbol is glued to a math span or box (``x\\boxed{42}``, ``\\(42\\)x``).

    ``before`` / ``after`` are the texts on either side of the span, with whitespace preserved.
    """
    tail = after[_CLOSERS_RE.match(after).end() :]
    following = tail.lstrip()
    return bool(
        _ATTACHED_BEFORE_RE.search(before)
        or _ATTACHED_AFTER_RE.match(tail)
        or _SEPARATED_SYMBOL_RE.match(following)
        or _MATH_WORD_RE.match(following)
    )


def _any_attached_symbol(text: str) -> bool:
    """Apply ``_has_attached_symbol`` to every math span and the last ``\\boxed{...}`` in ``text``."""
    spans = [(m.start(), m.end()) for m in _MATH_SPAN_RE.finditer(text)]
    boxed = last_boxed_only_string(text)
    if boxed is not None:
        idx = text.rfind("\\boxed{")
        spans.append((idx, idx + len(boxed)))
    return any(_has_attached_symbol(text[:start], text[end:]) for start, end in spans)


def _trim_to_sentence(text: str) -> str:
    """Drop text outside the sentence holding the only math span (or ``\\boxed{...}``).

    Digits in neighbouring sentences (``$42$. This follows from step 2.``) must not read as arithmetic.
    """
    spans = [(m.start(), m.end()) for m in _MATH_SPAN_RE.finditer(text)]
    if not spans and text.count("\\boxed{") == 1:
        boxed = last_boxed_only_string(text)
        if boxed is not None:
            idx = text.rfind("\\boxed{")
            spans = [(idx, idx + len(boxed))]
    if len(spans) != 1:
        return text
    start, end = spans[0]
    before = text[:start]
    after = text[end:]
    sentence_ends = [m.end() for m in re.finditer(r"(?:[.!?]|\b(?:step|part|case)\s+\d+[.:)])\s", before, re.I)]
    if sentence_ends:
        before = before[sentence_ends[-1] :]
    terminator = re.search(r"[.!?](?:\s|$)", after)
    if terminator:
        after = after[: terminator.start()]
    after = re.sub(r"\s\((?=[A-Za-z]{3,}\b)[^()]*\)", "", after)  # prose aside such as " (see step 2)"
    return before + text[start:end] + after


def normalize_final_answer(final_answer: str) -> str:
    """Normalize a final answer to a quantitative reasoning question.

    Args:
        final_answer: The answer string to normalize

    Returns:
        Normalized answer string
    """
    if any(tok in final_answer for tok in ("$", r"\(", r"\[", r"\boxed{")):
        final_answer = _strip_markdown_emphasis(final_answer, strip_leading_orphan=True)
    # Checked before whitespace removal, which would hide `\(42\)x` vs `\(42\) is`.
    final_answer = _trim_to_sentence(final_answer)
    attached_symbol = _any_attached_symbol(final_answer)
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
    if len(math_spans) == 1 and not attached_symbol:
        span = math_spans[0]
        outer = final_answer[: span.start()] + final_answer[span.end() :]
        if not _OUTER_MATH_RE.search(outer):
            final_answer = next(group for group in span.groups() if group is not None)

    final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)

    if final_answer.count("\\boxed{") == 1 and not attached_symbol:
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
) -> Optional[str]:
    """Extract the last Minerva ``Answer:`` match in ``solution_str``.

    If the captured line leaves a display-math block (``$$`` or ``\\[``) unclosed,
    continue through the matching closing delimiter on subsequent lines.
    """
    matches = list(re.finditer(answer_pattern, solution_str))
    if not matches:
        return None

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

    return extracted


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
    extracted = _extract_minerva_match(solution_str, answer_pattern)
    extracted_answer = extracted if extracted is not None else "[INVALID]"
    pred = normalize_final_answer(extracted_answer)

    # Process ground truth
    if gt_need_extract:
        gt = normalize_final_answer(remove_boxed(last_boxed_only_string(gt)))
    else:
        gt = normalize_final_answer(gt)

    return (pred == gt), pred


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
    # gpt-oss decoded with skip_special_tokens=True loses the break between its analysis and final
    # messages (`...answer: $\boxed{588}$.assistantfinal\boxed{588}`); restore it so the line-based
    # `Answer:` capture stops at the end of the analysis line.
    correct, pred = is_correct_minerva(solution_str.replace(_HARMONY_FINAL_MARKER, "\n"), answer)
    if pred != "[INVALID]":
        return correct, pred

    box_correct, box_pred = is_correct_strict_box(solution_str, answer, pause_tokens_index)
    if box_pred is not None:
        return box_correct == 1, box_pred
    return correct, pred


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
