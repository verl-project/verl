# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

from verl.utils.tensor.torch_functional import entropy_from_logits, entropy_from_logits_with_chunking


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_entropy_ignores_impossible_tokens(chunked, dtype):
    # Masked columns have no probability mass. Removing them should leave both
    # the entropy and the gradients of the remaining logits unchanged.
    logits = torch.tensor(
        [[0.25, -torch.inf, 1.5], [-torch.inf, -0.5, 0.75], [-torch.inf, 2.0, -torch.inf]],
        dtype=dtype,
        requires_grad=True,
    )
    if chunked:
        entropy = entropy_from_logits_with_chunking(logits, chunk_size=2)
    else:
        entropy = entropy_from_logits(logits)

    weights = torch.tensor([1.0, -2.0, 0.5])
    grad = torch.autograd.grad(entropy, logits, weights)[0]
    reference = logits.detach().double().requires_grad_()
    expected = []
    for row in reference:
        logp = row[row.isfinite()].log_softmax(dim=0)
        expected.append(-(logp.exp() * logp).sum())

    expected = torch.stack(expected)
    expected_grad = torch.autograd.grad(expected, reference, weights.double())[0]
    torch.testing.assert_close(entropy, expected.to(entropy.dtype))
    torch.testing.assert_close(grad, expected_grad.to(dtype))
    assert torch.count_nonzero(grad[logits.isneginf()]) == 0
