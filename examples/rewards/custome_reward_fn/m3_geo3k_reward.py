# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2026 verl contributors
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
"""Opt-in M3 Geo3K reward for training and validation; other datasets use the default dispatcher."""

import re

from mathruler.grader import extract_boxed_content

from verl.experimental.reward_loop.reward_score import default_compute_score
from verl.experimental.reward_loop.reward_score.geo3k import acc_reward


def format_reward(predict_str: str) -> float:
    """Accept legacy/M3 thinking and adaptive direct answers with a final box."""
    text = predict_str.strip()
    marker_pattern = r"</?(?:mm:)?think>"
    thinking = re.fullmatch(
        r"<(?P<tag>think|mm:think)>(?P<reasoning>.*?)</(?P=tag)>(?P<answer>.*)",
        text,
        re.DOTALL,
    )
    if thinking:
        # Reject nested, mixed, or repeated thinking blocks.
        if re.search(marker_pattern, thinking.group("reasoning")):
            return 0.0
        answer = thinking.group("answer").strip()
    elif text.startswith("</mm:think>"):
        # M3's adaptive no-thinking form may start with the end marker alone.
        answer = text[len("</mm:think>") :].strip()
    else:
        answer = text
    if re.search(marker_pattern, answer):
        return 0.0
    # Only a box in the final answer earns format credit.
    boxed = extract_boxed_content(answer)
    return 1.0 if boxed and boxed != "None" else 0.0


def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    use_boxed: bool = True,
    format_score: float = 0.1,
    **kwargs,
) -> float | dict:
    """Score Geo3K with configurable M3 formatting; preserve other datasets' reward rules."""
    if data_source != "hiyouga/geometry3k":
        return default_compute_score(
            data_source=data_source,
            solution_str=solution_str,
            ground_truth=ground_truth,
            extra_info=extra_info,
            **kwargs,
        )
    if not 0.0 <= format_score <= 1.0:
        raise ValueError("format_score must be between 0 and 1")
    accuracy = acc_reward(solution_str, ground_truth, use_boxed)
    if format_score == 0.0:
        return accuracy
    return (1.0 - format_score) * accuracy + format_score * format_reward(solution_str)
