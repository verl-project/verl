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

from types import SimpleNamespace

import torch

from verl.utils.dataset.vision_utils import get_rope_index


class _FakeTokenizer:
    def convert_tokens_to_ids(self, token):
        return -1


class _FakeProcessor:
    image_processor = SimpleNamespace(merge_size=2)
    tokenizer = _FakeTokenizer()


def test_get_rope_index_1d_input_without_attention_mask():
    input_ids = torch.tensor([11, 12, 13])

    position_ids = get_rope_index(_FakeProcessor(), input_ids=input_ids)

    expected = torch.arange(3).view(1, -1).expand(3, -1)
    assert position_ids.shape == (3, 3)
    assert torch.equal(position_ids, expected)
