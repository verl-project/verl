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

"""CPU tests for the DeepSeek-V4.1 packed-TND batch helpers.

They cover the pure transforms the engine applies before/after the TND runtime:
per-document padding to the compression-unit multiple, the trim on the way back,
and the real-token/left-pad layout the vision packer needs.
"""

import torch
from tensordict import TensorDict

from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.fsdp import dsv41_tnd_batch as tnd


def _jagged(values, offsets):
    return torch.nested.nested_tensor_from_jagged(values, torch.tensor(offsets))


def _micro_batch(offsets):
    total = offsets[-1]
    return TensorDict(
        {
            "input_ids": _jagged(torch.arange(total), offsets),
            "token_types": _jagged(torch.arange(total), offsets),
            # response-side tensors carry their own layout and must stay untouched
            "old_log_probs": _jagged(torch.zeros(total), [0, total]),
        },
        batch_size=[],
    )


def test_pad_nested_to_multiple_rounds_each_document_up(monkeypatch):
    monkeypatch.setattr(tu, "get_non_tensor_data", lambda data, key, default=None: default)
    micro_batch = _micro_batch([0, 3, 10])

    tnd.pad_nested_to_multiple(micro_batch, 4)

    assert micro_batch["input_ids"].offsets().tolist() == [0, 4, 12]
    assert micro_batch["input_ids"].values().tolist() == [0, 1, 2, 0, 3, 4, 5, 6, 7, 8, 9, 0]
    # padded positions are TEXT (-1) for the modality map
    assert micro_batch["token_types"].values().tolist() == [0, 1, 2, -1, 3, 4, 5, 6, 7, 8, 9, -1]
    # a tensor whose offsets differ from input_ids is not padded
    assert micro_batch["old_log_probs"].offsets().tolist() == [0, 10]


def test_pad_nested_to_multiple_is_a_noop_when_aligned(monkeypatch):
    monkeypatch.setattr(tu, "get_non_tensor_data", lambda data, key, default=None: default)
    micro_batch = _micro_batch([0, 4, 8])

    tnd.pad_nested_to_multiple(micro_batch, 4)

    assert micro_batch["input_ids"].offsets().tolist() == [0, 4, 8]


def test_trim_nested_to_offsets_drops_the_padding(monkeypatch):
    monkeypatch.setattr(tu, "get_non_tensor_data", lambda data, key, default=None: default)
    micro_batch = _micro_batch([0, 3, 10])
    original = micro_batch["input_ids"].offsets()
    tnd.pad_nested_to_multiple(micro_batch, 4)

    trimmed = tnd.trim_nested_to_offsets(micro_batch["input_ids"], original)

    assert trimmed.offsets().tolist() == [0, 3, 10]
    assert trimmed.values().tolist() == list(range(10))


def test_tnd_sample_layout_uses_the_dense_prompts_when_present():
    # prompts are left padded, responses right padded: row 0 has 1 pad token on
    # the prompt side and 2 on the response side.
    prompts = torch.zeros(2, 4, dtype=torch.long)
    attention_mask = torch.tensor(
        [
            [0, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 0, 0, 0],
        ]
    )
    micro_batch = {"prompts": prompts, "attention_mask": attention_mask}

    real_lens, left_pads = tnd.tnd_sample_layout(micro_batch, [8, 8])

    assert real_lens == [5, 5]
    assert left_pads == [1, 0]


def test_tnd_sample_layout_falls_back_to_the_packed_lengths():
    real_lens, left_pads = tnd.tnd_sample_layout({"input_ids": torch.zeros(2)}, [4, 6])

    assert real_lens == [4, 6]
    assert left_pads == [0, 0]
