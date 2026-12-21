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

"""Example-local scorer adapted from verl/utils/reward_score/rlla.py before #8978."""

import json
import re
from collections import Counter


def match_score(list1, list2):
    """Compute a similarity score considering element frequency, ignoring order.

    Reference: Liu S Y, Dong X, Lu X, et al. "Gdpo: Group reward-decoupled normalization policy
    optimization for multi-reward rl optimization."
    arXiv preprint arXiv:2601.05242, 2026.
    """
    if list1 == list2:
        return 1.0

    if not list1 or not list2:
        return 0.0

    count1 = Counter(list1)  # Frequency count for list1
    count2 = Counter(list2)  # Frequency count for list2

    intersection = sum(min(count1[k], count2[k]) for k in count1.keys() & count2.keys())
    max_possible = len(list1) + len(list2) - intersection

    return intersection / max_possible if max_possible > 0 else 0.0


def _tool_score(gt_tools, pd_tools):
    """Score tool names, parameter keys and values, matching each prediction at most once."""
    if gt_tools == pd_tools:
        return 3.0

    gt_names = [tool["name"] for tool in gt_tools]
    pd_names = [tool["name"] for tool in pd_tools]
    score = match_score(list(gt_names), list(pd_names))

    local_max_possible = 1.0
    used_pd_indices = set()  # Keep track of matched pd_tools

    for gt_tool in gt_tools:
        gt_name = gt_tool["name"]
        gt_params = gt_tool["parameters"]

        local_max_possible += 1.0 + len(gt_params)

        best_match = None
        best_match_score = 0.0
        best_match_index = -1

        # Find the best matching unused pd_tool
        for i, pd_tool in enumerate(pd_tools):
            if i in used_pd_indices or pd_tool["name"] != gt_name:
                continue

            pd_params = pd_tool["parameters"]
            param_score = match_score(list(gt_params.keys()), list(pd_params.keys()))

            # Calculate correctness score for parameter values
            correctness_score = sum(1.0 for k, v in gt_params.items() if k in pd_params and pd_params[k] == v)

            total_score = param_score + correctness_score

            if total_score > best_match_score:
                best_match_score = total_score
                best_match = pd_tool
                best_match_index = i

        if best_match:
            used_pd_indices.add(best_match_index)
            score += best_match_score

    return 6.0 * score / local_max_possible - 3.0


def _format_score(response, answer):
    """Check the RLLA tag order and exactly one instance of each required answer block."""
    pattern = r"<think>.*?</think>"
    if "<tool_call>" in answer:
        if response.count("<tool_call>") != 1 or response.count("</tool_call>") != 1:
            return 0.0
        pattern += r"\n<tool_call>\n.*?\n</tool_call>"
    if "<response>" in answer:
        if response.count("<response>") != 1 or response.count("</response>") != 1:
            return 0.0
        pattern += r"\n<response>.*?</response>"
    return float(re.fullmatch(pattern, response, re.DOTALL) is not None)


def _tools(text):
    """Read one JSON object per line from an RLLA tool call block."""
    if "<tool_call>" not in text or "</tool_call>" not in text:
        raise ValueError("Missing tool call block")
    # RLLA stops at the next opening tag even if it precedes the closing tag.
    block = text.split("<tool_call>", 2)[1].split("</tool_call>", 1)[0]
    return [json.loads(line) for line in block.strip().split("\n")]


def compute_score(data_source, solution_str, ground_truth, extra_info, **kwargs):
    """Return the RLLA format and tool rewards and their sum for the GDPO manager."""
    response = solution_str.strip()
    experiment = extra_info.get("experiment_name", "")
    if "llama" in experiment:
        response = response.split("<|start_header_id|>assistant<|end_header_id|>")[-1].split("<|eot_id|>")[0].strip()
    elif "qwen" in experiment:
        response = response.split("<|im_start|>assistant")[-1].split("<|im_end|>")[0].strip()

    format_reward = _format_score(response, ground_truth)
    accuracy_reward = 0.0
    if "<tool_call>" in ground_truth:
        expected = _tools(ground_truth)
        try:
            accuracy_reward = _tool_score(expected, _tools(response))
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            accuracy_reward = -3.0

    return {
        "score": format_reward + accuracy_reward,
        "format_reward": format_reward,
        "accuracy_reward": accuracy_reward,
    }
