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

import pytest
import torch

from verl.workers.engine.fsdp.models.fused_kernel import fused_lm_head_forward
from verl.workers.kernel.linear_cross_entropy import linear_cross_entropy

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture(params=[0, 1, 2], ids=["fully_fused", "separate", "vocab_chunked"])
def backward_method(request):
    from verl.workers.kernel.linear_cross_entropy.triton import _get_backend_kernels

    kernels = _get_backend_kernels("cuda")
    previous = kernels._config._backward
    kernels.set_backward_method(request.param)
    yield
    kernels.set_backward_method(previous)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("train_weight", [False, True])
@pytest.mark.parametrize("topk", [1, 3])
def test_weight_freezing_preserves_hidden_gradients(dtype, train_weight, topk, backward_method):
    if dtype == torch.float32 and torch.cuda.get_device_properties(0).shared_memory_per_block_optin < 114688:
        pytest.skip("the existing FP32 forward kernel requires 114688 bytes of shared memory")
    torch.manual_seed(42)
    # Transposing the token axes makes reshape in the autograd forward copy the input.
    # The saved copy's requires_grad flag must not determine which gradients are needed.
    hidden = (torch.randn(2, 17, 128, device="cuda", dtype=dtype) * 0.1).requires_grad_()
    weight = (torch.randn(128, 257, device="cuda", dtype=dtype) * 0.1).T.requires_grad_(train_weight)
    reference_hidden = hidden.detach().float().requires_grad_()
    reference_weight = weight.detach().float().requires_grad_(train_weight)
    labels = torch.randint(257, (17, 2, topk), device="cuda")
    labels[..., -1] = labels[..., 0]  # repeated top-k queries must accumulate their gradients
    if topk == 1:
        labels = labels.squeeze(-1)

    actual_lp, actual_entropy = linear_cross_entropy(hidden.transpose(0, 1), weight, labels, 1.3)
    logits = reference_hidden.transpose(0, 1) @ reference_weight.T / 1.3
    log_probs = logits.log_softmax(-1)
    expected_lp = log_probs.gather(-1, labels.unsqueeze(-1) if topk == 1 else labels)
    if topk == 1:
        expected_lp = expected_lp.squeeze(-1)
    expected_entropy = -(log_probs.exp() * log_probs).sum(-1)
    lp_grad = torch.randn_like(actual_lp)
    entropy_grad = torch.randn_like(actual_entropy)
    torch.autograd.backward((actual_lp, actual_entropy), (lp_grad, entropy_grad))
    torch.autograd.backward((expected_lp, expected_entropy), (lp_grad, entropy_grad))

    torch.testing.assert_close(actual_lp, expected_lp, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(actual_entropy, expected_entropy, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(hidden.grad.float(), reference_hidden.grad, atol=4e-3, rtol=2e-2)
    if train_weight:
        torch.testing.assert_close(weight.grad.float(), reference_weight.grad, atol=4e-3, rtol=2e-2)
    else:
        assert weight.grad is None


def test_frozen_head_backward_does_not_allocate_a_vocab_gradient():
    head = torch.nn.Linear(512, 32768, bias=False, device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    hidden = torch.randn(1, 128, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(32768, (1, 128), device="cuda")

    # Compile and initialize the matmul workspace before measuring allocator residency.
    lp, entropy = fused_lm_head_forward(head, hidden, labels, 1.0, "triton")
    (-lp.mean() - 0.01 * entropy.mean()).backward()
    del lp, entropy
    hidden.grad = None
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    lp, entropy = fused_lm_head_forward(head, hidden, labels, 1.0, "triton")
    (-lp.mean() - 0.01 * entropy.mean()).backward()
    torch.cuda.synchronize()
    peak_extra = torch.cuda.max_memory_allocated() - allocated

    # A dense BF16 head gradient alone is 32 MiB. The actual hidden gradient and
    # vocabulary-chunk workspace together need less than half of that.
    assert peak_extra < head.weight.numel() * head.weight.element_size() // 2
    assert torch.isfinite(hidden.grad).all()
    assert hidden.grad.count_nonzero() > 0
    assert head.weight.grad is None


@pytest.mark.parametrize("train_weight", [False, True])
def test_fp32_head_gradient_selection_under_autocast(train_weight):
    torch.manual_seed(23)
    head = torch.nn.Linear(128, 257, bias=False, device="cuda").requires_grad_(train_weight)
    hidden = torch.randn(2, 17, 128, device="cuda", requires_grad=True)
    reference_hidden = hidden.detach().clone().requires_grad_()
    reference_weight = head.weight.detach().clone().requires_grad_(train_weight)
    labels = torch.randint(257, (2, 17), device="cuda")

    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual_lp, actual_entropy = fused_lm_head_forward(head, hidden, labels, 1.0, "triton")
        logits = (reference_hidden @ reference_weight.T).float()
        log_probs = logits.log_softmax(-1)
        expected_lp = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        expected_entropy = -(log_probs.exp() * log_probs).sum(-1)
        actual_loss = -actual_lp.mean() - 0.01 * actual_entropy.mean()
        expected_loss = -expected_lp.mean() - 0.01 * expected_entropy.mean()
    actual_loss.backward()
    expected_loss.backward()

    assert hidden.grad.dtype == torch.float32
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, atol=2e-4, rtol=2e-2)
    if train_weight:
        assert head.weight.grad.dtype == torch.float32
        torch.testing.assert_close(head.weight.grad, reference_weight.grad, atol=4e-4, rtol=2e-2)
    else:
        assert head.weight.grad is None
