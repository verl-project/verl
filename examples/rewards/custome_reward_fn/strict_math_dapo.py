# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Score math prompts that request an explicit Answer: field in both training and validation."""

from verl.experimental.reward_loop.reward_score.math_dapo import is_correct_minerva


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """Use the last Answer: match in DAPO's 300-character suffix without a standalone boxed fallback."""
    correct, pred = is_correct_minerva(solution_str[-300:], ground_truth, answer_pattern=r"(?i)Answer\s*:\s*([^\n]+)")
    return {"score": 1.0 if correct else -1.0, "acc": correct, "pred": pred}
