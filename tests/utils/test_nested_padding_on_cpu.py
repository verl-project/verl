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

"""CPU tests for the per-document nested-tensor padding helpers."""

import torch
from tensordict import TensorDict

from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.nested_padding import pad_nested_to_multiple, trim_nested_to_offsets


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

    pad_nested_to_multiple(micro_batch, 4)

    assert micro_batch["input_ids"].offsets().tolist() == [0, 4, 12]
    assert micro_batch["input_ids"].values().tolist() == [0, 1, 2, 0, 3, 4, 5, 6, 7, 8, 9, 0]
    # padded positions are TEXT (-1) for the modality map
    assert micro_batch["token_types"].values().tolist() == [0, 1, 2, -1, 3, 4, 5, 6, 7, 8, 9, -1]
    # a tensor whose offsets differ from input_ids is not padded
    assert micro_batch["old_log_probs"].offsets().tolist() == [0, 10]


def test_pad_nested_to_multiple_is_a_noop_when_aligned(monkeypatch):
    monkeypatch.setattr(tu, "get_non_tensor_data", lambda data, key, default=None: default)
    micro_batch = _micro_batch([0, 4, 8])

    pad_nested_to_multiple(micro_batch, 4)

    assert micro_batch["input_ids"].offsets().tolist() == [0, 4, 8]


def test_trim_nested_to_offsets_drops_the_padding(monkeypatch):
    monkeypatch.setattr(tu, "get_non_tensor_data", lambda data, key, default=None: default)
    micro_batch = _micro_batch([0, 3, 10])
    original = micro_batch["input_ids"].offsets()
    pad_nested_to_multiple(micro_batch, 4)

    trimmed = trim_nested_to_offsets(micro_batch["input_ids"], original)

    assert trimmed.offsets().tolist() == [0, 3, 10]
    assert trimmed.values().tolist() == list(range(10))
