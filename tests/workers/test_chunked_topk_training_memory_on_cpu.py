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
"""Training-memory and gradient regressions for chunked top-k log probabilities."""

import pytest
import torch

from verl.trainer.distillation.fsdp.losses import _chunked_topk_log_probs


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("chunk_size", [1, 4, 8])
def test_chunked_topk_does_not_retain_full_fp32_vocabulary(dtype, chunk_size):
    torch.manual_seed(17)
    logits = torch.randn(1, 19, 257, dtype=dtype, requires_grad=True)
    topk_ids = torch.randint(0, 257, (1, 19, 7))
    input_storages = {
        logits.untyped_storage().data_ptr(),
        topk_ids.untyped_storage().data_ptr(),
    }
    saved_storages = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in input_storages:
            saved_storages[storage.data_ptr()] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        output = _chunked_topk_log_probs(logits, topk_ids, chunk_size=chunk_size)

    # A smaller chunk must bound training activations, not just forward temporaries.
    # Exclude the input storages, which are already live before this operation.
    assert sum(saved_storages.values()) < logits.numel() * logits.element_size()
    output.sum().backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("chunk_size", [1, 4, 100])
def test_chunked_topk_matches_reference_weighted_gradients(dtype, chunk_size):
    torch.manual_seed(21)
    storage = torch.randn(2, 9, 258, dtype=dtype)
    logits = storage[..., ::2].detach().requires_grad_()
    reference_logits = logits.detach().clone().requires_grad_()
    topk_ids = torch.randint(0, 129, (2, 9, 6))
    # Repeated teacher ids require gather's backward to accumulate contributions.
    topk_ids[..., 1] = topk_ids[..., 0]
    weights = torch.randn(2, 9, 6)
    weights[..., -1] = 0

    output = _chunked_topk_log_probs(logits, topk_ids, chunk_size=chunk_size)
    reference_fp32 = reference_logits.float()
    reference = (reference_fp32.gather(-1, topk_ids) - torch.logsumexp(reference_fp32, dim=-1, keepdim=True)).to(dtype)
    (gradient,) = torch.autograd.grad((output * weights).sum(), logits)
    (reference_gradient,) = torch.autograd.grad((reference * weights).sum(), reference_logits)

    torch.testing.assert_close(output, reference)
    torch.testing.assert_close(gradient, reference_gradient)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("grad_enabled,requires_grad", [(False, True), (True, False)])
def test_chunked_topk_forward_without_grad(dtype, grad_enabled, requires_grad):
    torch.manual_seed(29)
    logits = torch.randn(1, 11, 37, dtype=dtype, requires_grad=requires_grad)
    topk_ids = torch.randint(0, 37, (1, 11, 4))

    with torch.set_grad_enabled(grad_enabled):
        output = _chunked_topk_log_probs(logits, topk_ids, chunk_size=3)
    logits_fp32 = logits.detach().float()
    reference = (logits_fp32.gather(-1, topk_ids) - torch.logsumexp(logits_fp32, dim=-1, keepdim=True)).to(dtype)

    assert not output.requires_grad
    torch.testing.assert_close(output, reference)
