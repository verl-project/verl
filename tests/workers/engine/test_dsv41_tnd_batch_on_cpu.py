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

They cover the DeepSeek-V4.1-specific layout pieces: the per-sample real-token /
left-pad layout the vision packer needs. (The generic per-document pad/trim
transforms are covered by ``tests/utils/test_nested_padding_on_cpu.py``.)
"""

import torch

from verl.workers.engine.fsdp import dsv41_tnd_batch as tnd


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
