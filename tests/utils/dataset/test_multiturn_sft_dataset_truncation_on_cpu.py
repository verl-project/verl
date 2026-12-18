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

import pandas as pd
import torch

from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset

_ROLE_TOKENS = {"system": 90, "user": 10, "assistant": 20, "tool": 30}


class _DummyChatTokenizer:
    """Minimal append-only chat tokenizer for exercising dataset assembly without model weights."""

    pad_token_id = 0
    eos_token_id = 2

    def _render_ids(self, messages, add_generation_prompt):
        ids = [900]  # implicit system prompt
        for message in messages:
            ids.append(_ROLE_TOKENS[message["role"]])
            ids.extend(ord(char) for char in message.get("content", ""))
        if add_generation_prompt:
            ids.append(_ROLE_TOKENS["assistant"])
        return ids

    def apply_chat_template(
        self, messages, tokenize=True, add_generation_prompt=False, tools=None, return_dict=False, **kwargs
    ):
        ids = self._render_ids(messages, add_generation_prompt)
        if not tokenize:
            return "".join(f"<{message['role']}>{message.get('content', '')}" for message in messages)
        if return_dict:
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
            }
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(int(token_id)) for token_id in ids)


def _make_dataset(tmp_path, truncation, max_length=4):
    parquet_path = tmp_path / f"data_{truncation}_{max_length}.parquet"
    pd.DataFrame(
        {
            "messages": [
                [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "abcdef"},
                ]
            ]
        }
    ).to_parquet(parquet_path)
    config = {
        "pad_mode": "no_padding",
        "max_length": max_length,
        "truncation": truncation,
        "messages_key": "messages",
    }
    return MultiTurnSFTDataset(
        parquet_files=str(parquet_path),
        tokenizer=_DummyChatTokenizer(),
        processor=None,
        config=config,
    )


def test_no_padding_left_truncation_keeps_tail(tmp_path):
    item = _make_dataset(tmp_path, truncation="left")[0]
    assert item["input_ids"].tolist() == [99, 100, 101, 102]
    assert item["loss_mask"].tolist() == [1, 1, 1, 1]
    assert item["position_ids"].tolist() == [7, 8, 9, 10]


def test_no_padding_right_truncation_keeps_head(tmp_path):
    item = _make_dataset(tmp_path, truncation="right")[0]
    assert item["input_ids"].tolist() == [900, 10, 104, 105]
    assert item["loss_mask"].tolist() == [0, 0, 0, 0]
    assert item["position_ids"].tolist() == [0, 1, 2, 3]


def test_no_padding_zero_max_length_truncates_to_empty(tmp_path):
    item = _make_dataset(tmp_path, truncation="left", max_length=0)[0]
    assert item["input_ids"].numel() == 0
    assert item["loss_mask"].numel() == 0
    assert item["position_ids"].numel() == 0
