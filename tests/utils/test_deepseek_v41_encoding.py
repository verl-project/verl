# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

from verl.utils.tokenizer.deepseek_v41 import sort_tool_results_by_call_order


def _tool_result_contents(messages):
    return [b["content"] for b in messages[1]["content_blocks"] if b["type"] == "tool_result"]


def test_sort_tool_results_by_call_order_matches_call_order():
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "A"}, {"id": "B"}]},
        {
            "role": "user",
            "content_blocks": [
                {"type": "tool_result", "tool_use_id": "B", "content": "b"},
                {"type": "tool_result", "tool_use_id": "A", "content": "a"},
            ],
        },
    ]
    assert sort_tool_results_by_call_order(messages) is messages
    assert _tool_result_contents(messages) == ["a", "b"]


def test_sort_tool_results_by_call_order_keeps_unmatched_at_end():
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "A"}, {"id": "B"}]},
        {
            "role": "user",
            "content_blocks": [
                {"type": "tool_result", "tool_use_id": "B", "content": "b"},
                {"type": "tool_result", "tool_use_id": "UNKNOWN", "content": "u"},
                {"type": "tool_result", "tool_use_id": "A", "content": "a"},
            ],
        },
    ]
    sort_tool_results_by_call_order(messages)
    assert _tool_result_contents(messages) == ["a", "b", "u"]
