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

"""CPU tests for the DeepSeek-V4.1 VL message flattening.

The rollout prompt must render byte-identically to vLLM's ``_normalize_messages``
(image parts become the placeholder token, text parts are joined with a blank
line); otherwise the trainer scores a different token stream than the engine
generated from.
"""

from verl.utils.tokenizer.deepseek_v41_vl import IMAGE_PLACEHOLDER, _flatten_content


def test_plain_string_is_returned_as_is():
    assert _flatten_content("hello") == "hello"


def test_text_and_image_parts_are_joined_with_a_blank_line():
    content = [
        {"type": "text", "text": "describe"},
        {"type": "image"},
        {"type": "text", "text": "done"},
    ]
    assert _flatten_content(content) == f"describe\n\n{IMAGE_PLACEHOLDER}\n\ndone"


def test_image_url_parts_become_the_placeholder():
    content = [{"type": "image_url", "image_url": {"url": "file:///a.png"}}]
    assert _flatten_content(content) == IMAGE_PLACEHOLDER


def test_unknown_and_non_dict_parts_are_ignored():
    content = ["raw", {"type": "audio"}, {"type": "text", "text": "kept"}]
    assert _flatten_content(content) == "kept"
