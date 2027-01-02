# Copyright 2026 Individual Contributor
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

pytest.importorskip("megatron.core")

from verl.workers.engine.megatron.models.model_forward import _build_mtp_loss_mask_nested  # noqa: E402


@pytest.mark.parametrize("jagged", [False, True])
@pytest.mark.parametrize("dtype", [torch.bool, torch.int64, torch.float32])
def test_mtp_loss_mask_packs_response_spans(jagged, dtype):
    # Include an internal tool span, ignored padding, a prompt-only row, a
    # response-only row and an empty sample. Take a non-contiguous column slice.
    mask = torch.tensor([[1, 0, 1, 1], [1, 1, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1]], dtype=dtype)
    mask = mask.repeat_interleave(2, dim=1)[:, ::2]
    lengths = [3, 0, 2, 0]
    attention = torch.arange(4) < torch.tensor(lengths)[:, None]
    if jagged:
        mask = torch.nested.nested_tensor([row[:n] for row, n in zip(mask, lengths, strict=True)], layout=torch.jagged)
        attention = None
    if dtype == torch.float32:
        mask.requires_grad_()

    packed = _build_mtp_loss_mask_nested(mask, [5, 2, 2, 0], attention)

    assert packed.layout == torch.jagged and packed.is_contiguous()
    assert not packed.requires_grad
    torch.testing.assert_close(packed.offsets(), torch.tensor([0, 5, 7, 9, 9]))
    torch.testing.assert_close(packed.values(), torch.tensor([0, 0, 1, 0, 1, 0, 0, 0, 1], dtype=dtype))


def test_mtp_loss_mask_empty_responses():
    mask = torch.empty((3, 0), dtype=torch.int32)
    packed = _build_mtp_loss_mask_nested(mask, [0, 0, 0], mask)
    torch.testing.assert_close(packed.offsets(), torch.zeros(4, dtype=torch.int64))
    assert packed.values().numel() == 0


@pytest.mark.parametrize("length, error", [(1, "loss_mask cannot be longer"), (4, "built loss_mask length")])
def test_mtp_loss_mask_rejects_inconsistent_lengths(length, error):
    mask = torch.ones((1, 2), dtype=torch.bool)
    with pytest.raises(AssertionError, match=error):
        _build_mtp_loss_mask_nested(mask, [length], torch.tensor([[1, 2]]))
