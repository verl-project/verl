# Copyright 2026 Amazon.com Inc and/or its affiliates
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

from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.utils.losses import sft_loss


def _make_batch(log_probs, loss_mask, pad_mode, batch_num_tokens, dp_size=1):
    if pad_mode == DatasetPadMode.NO_PADDING:
        output = torch.nested.as_nested_tensor(list(log_probs.unbind()), layout=torch.jagged)
        tensors = {"loss_mask": torch.nested.nested_tensor(list(loss_mask.unbind()), layout=torch.jagged)}
    else:
        output = log_probs
        tensors = {"response_mask": torch.roll(loss_mask, shifts=-1, dims=-1)}
    data = tu.get_tensordict(
        tensor_dict=tensors,
        non_tensor_dict={"pad_mode": pad_mode, "batch_num_tokens": batch_num_tokens, "dp_size": dp_size},
    )
    return {"log_probs": output}, data


@pytest.mark.parametrize("pad_mode", [DatasetPadMode.NO_PADDING, DatasetPadMode.RIGHT])
def test_sft_loss_rejects_globally_empty_supervision_before_an_update(pad_mode):
    log_probs = torch.nn.Parameter(torch.full((2, 3), -1.0))
    optimizer = torch.optim.AdamW([log_probs], lr=0.1, weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    original = log_probs.detach().clone()
    original_epoch = scheduler.last_epoch
    output, data = _make_batch(log_probs, torch.zeros(2, 3), pad_mode, batch_num_tokens=0, dp_size=2)

    with pytest.raises(ValueError, match="no supervised tokens"):
        loss, _ = sft_loss(None, output, data)
        loss.backward()
        optimizer.step()
        scheduler.step()

    torch.testing.assert_close(log_probs, original, rtol=0, atol=0)
    assert not optimizer.state
    assert scheduler.last_epoch == original_epoch


@pytest.mark.parametrize("pad_mode", [DatasetPadMode.NO_PADDING, DatasetPadMode.RIGHT])
def test_sft_loss_allows_an_empty_local_microbatch_when_global_batch_has_targets(pad_mode):
    log_probs = torch.full((2, 3), -1.0, requires_grad=True)
    output, data = _make_batch(log_probs, torch.zeros(2, 3), pad_mode, batch_num_tokens=4, dp_size=2)

    loss, _ = sft_loss(None, output, data)
    loss.backward()

    assert loss.item() == 0
    torch.testing.assert_close(log_probs.grad, torch.zeros_like(log_probs), rtol=0, atol=0)


@pytest.mark.parametrize("pad_mode", [DatasetPadMode.NO_PADDING, DatasetPadMode.RIGHT])
def test_sft_loss_preserves_token_mean_and_gradients(pad_mode):
    log_probs = torch.tensor([[-1.0, -2.0, -3.0], [-4.0, -5.0, -6.0]], requires_grad=True)
    loss_mask = torch.tensor([[0, 0, 1], [0, 1, 0]])
    output, data = _make_batch(log_probs, loss_mask, pad_mode, batch_num_tokens=2, dp_size=2)

    loss, _ = sft_loss(None, output, data)
    loss.backward()

    assert loss.item() == 6
    torch.testing.assert_close(log_probs.grad, torch.tensor([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]]))
