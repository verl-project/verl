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

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from verl.trainer.distillation.fsdp.losses import compute_forward_kl_topk


@pytest.mark.parametrize("chunked", [False, True])
def test_topk_overlap_workspace_and_repeated_teacher_ids(chunked):
    rows, k, vocab = 4, 64, 160
    logits = torch.arange(vocab, dtype=torch.float32).roll(37).expand(1, rows, vocab)
    # All, none, partial, and repeated matches for positions of the same packed sequence.
    winners = logits[0, 0].topk(k).indices
    others = logits[0, 0].topk(k, largest=False).indices
    ids = torch.stack((winners.flip(0), others, torch.cat((winners[::2], others[1::2])), winners[:1].expand(k)))
    teacher = torch.full((rows, k), -5.0)
    offsets = torch.tensor([0, rows])
    config = SimpleNamespace(distillation_loss=SimpleNamespace(log_prob_min_clamp=None, use_chunked_topk=chunked))

    class CheckWorkspace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            for tensor in result if isinstance(result, tuple) else (result,):
                if isinstance(tensor, torch.Tensor) and not tensor.is_nested:
                    assert tensor.numel() <= 4 * logits.numel(), f"{func} produced {tensor.shape}"
            return result

    teacher_probs = torch.nested.nested_tensor_from_jagged(teacher, offsets)
    teacher_ids = torch.nested.nested_tensor_from_jagged(ids, offsets)
    with CheckWorkspace():
        result = compute_forward_kl_topk(logits, teacher_probs, teacher_ids, config, "thd")

    overlap = (ids.unsqueeze(-1) == winners).any(-1)
    counts = overlap.sum(-1)
    advantage = teacher.exp() * (logits[0].log_softmax(-1).gather(-1, ids) - teacher)
    expected_advantage = (advantage * overlap).sum(-1) / counts.clamp_min(1)
    torch.testing.assert_close(result["overlap_count"][0], counts)
    torch.testing.assert_close(result["overlap_token_advantage"][0], expected_advantage)
