# Copyright 2026 Individual Contributor: yanghao22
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

import pytest
import torch

from verl.workers.kernel.linear_cross_entropy.triton import lce_cuda


@pytest.mark.parametrize("vocab_size", [17, 9504, 9505, 19008, 37984])
def test_split_d_logits_reuses_one_contiguous_workspace(vocab_size):
    """Partial splits must not allocate another token-by-vocabulary buffer."""
    hidden = torch.empty(13, 128, dtype=torch.bfloat16)
    splits = list(lce_cuda._iter_d_logits_splits(hidden, vocab_size))
    workspace = splits[0][1]
    assert workspace.untyped_storage().nbytes() == hidden.size(0) * min(vocab_size, 9504) * hidden.element_size()

    offset = 0
    for start, block in splits:
        assert start == offset
        assert block.shape == (hidden.size(0), min(vocab_size - start, 9504))
        assert block.is_contiguous()
        assert block.data_ptr() == workspace.data_ptr()
        offset += block.size(1)
    assert offset == vocab_size


def test_long_sequence_reuses_one_token_workspace():
    hidden = torch.empty(16385, 128, dtype=torch.bfloat16)
    splits = list(lce_cuda._iter_d_logits_splits(hidden, 257, split_tokens=True))
    workspace = splits[0][1]
    assert workspace.numel() == 4096 * 257
    assert workspace.untyped_storage().nbytes() == workspace.numel() * hidden.element_size()
    offset = 0
    for start, block in splits:
        assert start == offset
        assert block.shape == (min(4096, hidden.size(0) - start), 257)
        assert block.is_contiguous() and block.data_ptr() == workspace.data_ptr()
        offset += block.size(0)
    assert offset == hidden.size(0)
