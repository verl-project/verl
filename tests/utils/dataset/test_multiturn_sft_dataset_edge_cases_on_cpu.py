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
"""Offline CPU regression tests for MultiTurnSFTDataset truncation and nullable Parquet columns."""

import pandas as pd
import pytest
import torch

from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset


class _FakeChatTokenizer:
    """Minimal chat tokenizer with deterministic single-char token IDs for offline tests."""

    pad_token_id = 0

    def __init__(self):
        self._vocab: dict[str, int] = {"<pad>": 0}
        self._inv: dict[int, str] = {0: "<pad>"}

    def _encode_str(self, text: str) -> list[int]:
        ids: list[int] = []
        for ch in text:
            if ch not in self._vocab:
                idx = len(self._vocab)
                self._vocab[ch] = idx
                self._inv[idx] = ch
            ids.append(self._vocab[ch])
        return ids

    def decode(self, ids) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return "".join(self._inv.get(int(i), "") for i in ids)

    def apply_chat_template(
        self,
        messages,
        *,
        tools=None,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        return_dict: bool = False,
        return_tensors: str | None = None,
        enable_thinking: bool | None = None,
        **kwargs,
    ):
        parts: list[str] = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            prefix = "<T>" if (role == "assistant" and enable_thinking) else ""
            parts.append(f"[{role}:{prefix}{content}]")
        if add_generation_prompt:
            parts.append("[assistant:")
        rendered = "".join(parts)
        if not tokenize:
            return rendered
        ids = self._encode_str(rendered)
        if return_dict:
            if return_tensors == "pt":
                t = torch.tensor([ids], dtype=torch.long)
                return {"input_ids": t, "attention_mask": torch.ones_like(t)}
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if return_tensors == "pt":
            return torch.tensor([ids], dtype=torch.long)
        return ids


def test_no_padding_honors_left_and_right_truncation(tmp_path):
    parquet_path = tmp_path / "data.parquet"
    pd.DataFrame(
        {
            "messages": [
                [
                    {"role": "user", "content": "FIRST_TURN_PROMPT"},
                    {"role": "assistant", "content": "FIRST_ANS"},
                    {"role": "user", "content": "SECOND_TURN_PROMPT"},
                    {"role": "assistant", "content": "FINAL_ANSWER"},
                ]
            ]
        }
    ).to_parquet(parquet_path)

    tokenizer = _FakeChatTokenizer()
    full_ds = MultiTurnSFTDataset(
        parquet_files=str(parquet_path),
        tokenizer=tokenizer,
        config={"pad_mode": "no_padding", "max_length": 512, "truncation": "error"},
    )
    full_item = full_ds[0]
    full_len = full_item["input_ids"].shape[0]
    cut = full_len // 2

    left_ds = MultiTurnSFTDataset(
        parquet_files=str(parquet_path),
        tokenizer=tokenizer,
        config={"pad_mode": "no_padding", "max_length": cut, "truncation": "left"},
    )
    left_item = left_ds[0]
    assert torch.equal(left_item["input_ids"], full_item["input_ids"][-cut:])
    assert torch.equal(left_item["loss_mask"], full_item["loss_mask"][-cut:])
    assert torch.equal(left_item["position_ids"], full_item["position_ids"][..., -cut:])
    assert "FINAL_ANSWER" in tokenizer.decode(left_item["input_ids"])

    right_ds = MultiTurnSFTDataset(
        parquet_files=str(parquet_path),
        tokenizer=tokenizer,
        config={"pad_mode": "no_padding", "max_length": cut, "truncation": "right"},
    )
    right_item = right_ds[0]
    assert torch.equal(right_item["input_ids"], full_item["input_ids"][:cut])
    assert torch.equal(right_item["loss_mask"], full_item["loss_mask"][:cut])
    assert torch.equal(right_item["position_ids"], full_item["position_ids"][..., :cut])
    assert "FIRST_TURN_PROMPT" in tokenizer.decode(right_item["input_ids"])


def test_nullable_enable_thinking_falls_back_to_default(tmp_path):
    parquet_path = tmp_path / "thinking.parquet"
    pd.DataFrame(
        {
            "messages": [
                [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}],
                [{"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}],
                [{"role": "user", "content": "q3"}, {"role": "assistant", "content": "a3"}],
            ],
            "enable_thinking": [True, None, False],
        }
    ).to_parquet(parquet_path)

    tokenizer = _FakeChatTokenizer()
    ds = MultiTurnSFTDataset(
        parquet_files=str(parquet_path),
        tokenizer=tokenizer,
        config={
            "pad_mode": "no_padding",
            "max_length": 256,
            "truncation": "error",
            "enable_thinking_default": True,
        },
    )

    assert "<T>a1" in tokenizer.decode(ds[0]["input_ids"])
    # Row 1 has pyarrow <NA>; must not crash on bool(pd.NA) and should use enable_thinking_default=True.
    assert "<T>a2" in tokenizer.decode(ds[1]["input_ids"])
    assert "<T>a3" not in tokenizer.decode(ds[2]["input_ids"])


def test_nullable_images_and_videos_columns_do_not_crash_text_rows(tmp_path):
    parquet_path = tmp_path / "mixed_modal.parquet"
    pd.DataFrame(
        {
            "messages": [
                [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}],
                [{"role": "user", "content": "foo"}, {"role": "assistant", "content": "bar"}],
            ],
            "images": [None, []],
            "videos": [None, []],
        }
    ).to_parquet(parquet_path)

    tokenizer = _FakeChatTokenizer()
    ds = MultiTurnSFTDataset(
        parquet_files=str(parquet_path),
        tokenizer=tokenizer,
        processor=None,
        config={"pad_mode": "no_padding", "max_length": 256, "truncation": "error"},
    )

    assert "world" in tokenizer.decode(ds[0]["input_ids"])
    assert "bar" in tokenizer.decode(ds[1]["input_ids"])


def test_nullable_images_with_processor_wraps_text_content(tmp_path):
    from types import SimpleNamespace

    class _FakeProcessor(_FakeChatTokenizer):
        image_processor = SimpleNamespace(patch_size=14)

        def apply_chat_template(self, messages, **kwargs):
            flat_messages = []
            for msg in messages:
                content = msg["content"]
                assert isinstance(content, list)
                text = "".join(part["text"] for part in content if part["type"] == "text")
                flat_messages.append({"role": msg["role"], "content": text})
            return super().apply_chat_template(flat_messages, **kwargs)

    parquet_path = tmp_path / "mixed_modal_processor.parquet"
    pd.DataFrame(
        {
            "messages": [
                [{"role": "user", "content": "text only"}, {"role": "assistant", "content": "reply"}],
            ],
            "images": [None],
            "videos": [None],
        }
    ).to_parquet(parquet_path)

    tokenizer = _FakeChatTokenizer()
    processor = _FakeProcessor()
    ds = MultiTurnSFTDataset(
        parquet_files=str(parquet_path),
        tokenizer=tokenizer,
        processor=processor,
        config={"pad_mode": "no_padding", "max_length": 256, "truncation": "error"},
    )
    assert "reply" in processor.decode(ds[0]["input_ids"])


def test_no_padding_truncation_error_still_raises(tmp_path):
    parquet_path = tmp_path / "long.parquet"
    pd.DataFrame(
        {"messages": [[{"role": "user", "content": "x" * 100}, {"role": "assistant", "content": "y" * 100}]]}
    ).to_parquet(parquet_path)

    ds = MultiTurnSFTDataset(
        parquet_files=str(parquet_path),
        tokenizer=_FakeChatTokenizer(),
        config={"pad_mode": "no_padding", "max_length": 16, "truncation": "error"},
    )
    with pytest.raises(ValueError, match="is larger than"):
        _ = ds[0]
