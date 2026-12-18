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

from verl.utils.dataset import multiturn_sft_dataset
from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset

_ROLE_TOKENS = {"system": 90, "user": 10, "assistant": 20, "tool": 30}


class _MismatchTokenizer:
    """Minimal tokenizer whose whole-conversation render differs from per-message concatenation."""

    pad_token_id = 0
    eos_token_id = 2

    def apply_chat_template(
        self, messages, tokenize=True, add_generation_prompt=False, tools=None, return_dict=False, **kwargs
    ):
        ids = [900]
        for message in messages:
            ids.append(_ROLE_TOKENS[message["role"]])
            ids.extend(ord(char) for char in message.get("content", ""))
        if add_generation_prompt:
            ids.append(_ROLE_TOKENS["assistant"])
        is_probe = all(message["role"] == "user" and message.get("content", "") == "" for message in messages)
        if len(messages) > 1 and not is_probe:
            ids.append(999)  # whole-conversation-only trailing token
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


def test_ignore_input_ids_mismatch_warns_once(tmp_path, monkeypatch):
    parquet_path = tmp_path / "data.parquet"
    pd.DataFrame(
        {
            "messages": [
                [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ]
            ]
        }
    ).to_parquet(parquet_path)
    config = {
        "pad_mode": "no_padding",
        "max_length": 64,
        "truncation": "error",
        "ignore_input_ids_mismatch": True,
    }
    dataset = MultiTurnSFTDataset(
        parquet_files=str(parquet_path),
        tokenizer=_MismatchTokenizer(),
        processor=None,
        config=config,
    )

    warnings = []
    monkeypatch.setattr(multiturn_sft_dataset.logger, "warning", warnings.append)
    monkeypatch.setattr(
        multiturn_sft_dataset,
        "_warn_input_ids_mismatch",
        multiturn_sft_dataset.once(multiturn_sft_dataset._warn_input_ids_mismatch.__wrapped__),
    )

    dataset[0]
    dataset[0]

    assert len(warnings) == 1
    assert "ignore_input_ids_mismatch" in warnings[0]
