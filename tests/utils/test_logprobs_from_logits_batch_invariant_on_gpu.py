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

import importlib.util

import pytest
import torch

pytest.importorskip("vllm")

from verl.utils.tensor.torch_functional import logprobs_from_logits

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="vLLM's sampler kernels run on a CUDA GPU")

# more rows than one chunk
_ROWS, _VOCAB = 2100, 4096


def _sampler_logprobs(logits, sampled, temperature):
    """What the installed vLLM's sampler reports as ``processed_logprobs`` with top-k and top-p off."""
    temperatures = torch.full((_ROWS,), temperature, device=logits.device)
    if importlib.util.find_spec("vllm.v1.sample.sampler") is not None:
        from vllm.v1.sample.sampler import Sampler

        logits = logits.to(torch.float32)
        if temperature != 0.0:
            logits = Sampler.apply_temperature(logits, temperatures, all_random=True)
        return Sampler.compute_logprobs(logits).gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

    from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
    from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores

    if temperature not in (0.0, 1.0):
        logits = torch.empty_like(logits, dtype=torch.float32).copy_(logits)
        apply_temperature(logits, torch.arange(_ROWS, device=logits.device, dtype=torch.int32), temperatures)
    return compute_topk_scores(logits, 0, sampled).logprobs[:, 0]


def _logits_and_sampled(temperature):
    torch.manual_seed(0)
    logits = (torch.randn(_ROWS, _VOCAB, device="cuda") * 3).to(torch.bfloat16)
    if temperature == 0.0:
        return logits, logits.float().argmax(-1)
    return logits, torch.multinomial(torch.softmax(logits.float() / temperature, -1), 1).squeeze(-1)


@pytest.mark.parametrize("temperature", [1.0, 0.0, 0.7, 1.3])
def test_log_probs_equal_the_installed_vllm_sampler_bitwise(temperature):
    logits, sampled = _logits_and_sampled(temperature)
    temperatures = torch.full((_ROWS,), temperature, device="cuda")
    out = logprobs_from_logits(logits, sampled, batch_invariant=True, temperature=temperatures)
    assert out.dtype == torch.float32
    assert torch.equal(out, _sampler_logprobs(logits, sampled, temperature))


def test_unit_temperature_passed_as_none_equals_the_installed_vllm_sampler_bitwise():
    logits, sampled = _logits_and_sampled(1.0)
    out = logprobs_from_logits(logits, sampled, batch_invariant=True)
    assert torch.equal(out, _sampler_logprobs(logits, sampled, 1.0))


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_backward_is_the_gradient_of_the_fp32_formula(temperature):
    logits, sampled = _logits_and_sampled(temperature)
    logits.requires_grad_()
    ref_logits = logits.detach().clone().requires_grad_()
    grad_out = torch.randn(_ROWS, device="cuda")
    temperatures = torch.full((_ROWS,), temperature, device="cuda")
    logprobs_from_logits(logits, sampled, batch_invariant=True, temperature=temperatures).backward(grad_out)
    ref = torch.log_softmax(ref_logits.float() / temperature, dim=-1).gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
    ref.backward(grad_out)
    assert logits.grad.dtype == torch.bfloat16
    torch.testing.assert_close(logits.grad.float(), ref_logits.grad.float(), rtol=2e-2, atol=1e-5)
