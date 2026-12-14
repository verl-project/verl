# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Continuous Token merges against the real DeepSeek-V3 / R1 chat templates.

Every merge boundary of a few multi-turn conversations must reproduce a single-pass
``apply_chat_template`` render, including later tool turns and a user turn after tool
outputs. Only tokenizer files are needed; a checkpoint missing from ``~/models`` is skipped.
"""

import json
import os

import pytest

from verl.utils.tokenizer.continuous_token import DeepSeekContinuousTokenBuilder
from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder

_CHECKPOINTS = [
    "DeepSeek-R1-Distill-Qwen-1.5B",
    "DeepSeek-R1-0528-Qwen3-8B",
    "DeepSeek-R1",
    "DeepSeek-V3",
    "DeepSeek-V3.1",
]

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get today's weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }
]


def _assistant_calls(*calls):
    # The DeepSeek-V3 / R1 templates concatenate tool-call arguments as strings.
    tool_calls = [
        {
            "id": f"call_{index}",
            "type": "function",
            "function": {"name": "get_weather", "arguments": json.dumps({"city": city})},
        }
        for index, city in calls
    ]
    return {"role": "assistant", "content": "", "tool_calls": tool_calls}


def _tool(index, city, condition):
    content = json.dumps({"city": city, "condition": condition})
    return {"role": "tool", "tool_call_id": f"call_{index}", "name": "get_weather", "content": content}


_USER = {"role": "user", "content": "Which city is sunniest today: Seattle, Portland or Boise?"}
_CONVERSATIONS = {
    "tool_turns": [
        _USER,
        _assistant_calls((0, "Seattle")),
        _tool(0, "Seattle", "rain"),
        _assistant_calls((1, "Portland"), (2, "Boise")),
        _tool(1, "Portland", "cloudy"),
        _tool(2, "Boise", "sunny"),
        _assistant_calls((3, "Seattle")),
        _tool(3, "Seattle", "rain"),
    ],
    "user_after_tool": [
        _USER,
        _assistant_calls((0, "Seattle")),
        _tool(0, "Seattle", "rain"),
        {"role": "user", "content": "Skip the others."},
        _assistant_calls((1, "Boise")),
        _tool(1, "Boise", "sunny"),
        {"role": "user", "content": "Thanks."},
    ],
    "chat": [
        _USER,
        {"role": "assistant", "content": "Boise."},
        {"role": "user", "content": "And tomorrow?"},
        {"role": "assistant", "content": "Boise again."},
        {"role": "user", "content": "And the day after?"},
    ],
}


def _boundaries(conversation):
    """Yield ``(start, end)`` for each run of non-assistant messages that follows an assistant turn."""
    for start in range(1, len(conversation)):
        if conversation[start - 1]["role"] == "assistant" and conversation[start]["role"] != "assistant":
            end = next((i for i in range(start, len(conversation)) if conversation[i]["role"] == "assistant"), None)
            yield start, end or len(conversation)


def _load(name):
    path = os.path.expanduser(f"~/models/deepseek-ai/{name}")
    if not os.path.isdir(path):
        pytest.skip(f"{path} is not available")
    from transformers import AutoConfig, AutoTokenizer

    return AutoTokenizer.from_pretrained(path), AutoConfig.from_pretrained(path).model_type


def _render(tokenizer, messages, tools, add_generation_prompt):
    rendered = tokenizer.apply_chat_template(
        json.loads(json.dumps(messages)),
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        tokenize=True,
        return_dict=False,
    )
    return list(rendered)


@pytest.mark.parametrize("conversation", sorted(_CONVERSATIONS))
@pytest.mark.parametrize("name", _CHECKPOINTS)
def test_merges_reproduce_the_deepseek_chat_template(name, conversation):
    tokenizer, model_type = _load(name)
    builder = create_continuous_token_builder(tokenizer, hf_model_type=model_type)
    assert isinstance(builder, DeepSeekContinuousTokenBuilder)

    messages = _CONVERSATIONS[conversation]
    tools = _TOOLS if conversation != "chat" else None
    eos_id = tokenizer.convert_tokens_to_ids(DeepSeekContinuousTokenBuilder._EOS_TOKEN)
    for start, end in _boundaries(messages):
        # The runtime stream ends where generation stopped: the end-of-sentence that closes the assistant turn.
        turn_ids = _render(tokenizer, messages[:start], tools, add_generation_prompt=False)
        runtime_ids = turn_ids[: max(i for i, token_id in enumerate(turn_ids) if token_id == eos_id) + 1]

        result = builder.merge_context_tokens(
            json.loads(json.dumps(messages[:start])), json.loads(json.dumps(messages[:end])), runtime_ids, tools=tools
        )

        expected = _render(tokenizer, messages[:end], tools, add_generation_prompt=True)
        assert result.token_ids == expected, (
            f"merge after message {start - 1} differs from the template:\n"
            f"template: {tokenizer.decode(expected[len(runtime_ids) - 8 :])!r}\n"
            f"merged:   {tokenizer.decode(result.token_ids[len(runtime_ids) - 8 :])!r}"
        )
