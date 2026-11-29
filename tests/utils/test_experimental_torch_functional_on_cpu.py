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

import importlib.util
from pathlib import Path

import pytest
import torch

_MODULE_PATH = Path(__file__).resolve().parents[2] / "verl" / "utils" / "experimental" / "torch_functional.py"
_SPEC = importlib.util.spec_from_file_location("_experimental_torch_functional", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
experimental_F = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(experimental_F)


@pytest.mark.parametrize("hidden_shape", [(7, 5), (2, 7, 5)])
def test_fused_linear_for_ppo_chunked_fallback_matches_torch(monkeypatch, hidden_shape):
    monkeypatch.setattr(experimental_F, "_LIGER_FUSED_LINEAR_SCALED_CROSS_ENTROPY", None)
    monkeypatch.setattr(experimental_F, "_FLASH_ATTN_CROSS_ENTROPY_AVAILABLE", False)
    torch.manual_seed(42)

    temperature = 0.7
    vocab_size = 11
    hidden = torch.randn(hidden_shape, requires_grad=True)
    weight = torch.randn(vocab_size, hidden_shape[-1], requires_grad=True)
    labels = torch.randint(vocab_size, hidden_shape[:-1], dtype=torch.int32)
    grad_log_probs = torch.randn(hidden_shape[:-1])
    grad_entropy = torch.randn(hidden_shape[:-1])

    log_probs, entropy = experimental_F.FusedLinearForPPO()(hidden, weight, labels, temperature)
    torch.autograd.backward((log_probs, entropy), (grad_log_probs, grad_entropy))

    expected_hidden = hidden.detach().clone().requires_grad_(True)
    expected_weight = weight.detach().clone().requires_grad_(True)
    logits = ((expected_hidden @ expected_weight.t()) / temperature).float()
    expected_log_probs = logits.log_softmax(dim=-1).gather(-1, labels.long().unsqueeze(-1)).squeeze(-1)
    probs = logits.softmax(dim=-1)
    expected_entropy = torch.logsumexp(logits, dim=-1) - torch.sum(probs * logits, dim=-1)
    torch.autograd.backward(
        (expected_log_probs, expected_entropy),
        (grad_log_probs, grad_entropy),
    )

    torch.testing.assert_close(log_probs, expected_log_probs)
    torch.testing.assert_close(entropy, expected_entropy)
    torch.testing.assert_close(hidden.grad, expected_hidden.grad)
    torch.testing.assert_close(weight.grad, expected_weight.grad)


def test_fused_linear_for_ppo_dispatches_to_liger(monkeypatch):
    calls = []

    class FakeLigerFusedLinearScaledCrossEntropyFunction:
        @staticmethod
        def apply(*args):
            calls.append(args)
            hidden_states = args[0]
            token_count = hidden_states.shape[0]
            nll = torch.arange(token_count, dtype=torch.float32)
            entropy = torch.arange(token_count, dtype=hidden_states.dtype) + 10
            return nll, entropy

    monkeypatch.setattr(
        experimental_F,
        "_LIGER_FUSED_LINEAR_SCALED_CROSS_ENTROPY",
        FakeLigerFusedLinearScaledCrossEntropyFunction,
    )
    hidden = torch.randn(2, 3, 5)
    weight = torch.randn(7, 5)
    labels = torch.randint(7, (2, 3), dtype=torch.int32)

    log_probs, entropy = experimental_F.FusedLinearForPPO(impl_backend="liger")(hidden, weight, labels, temperature=0.8)

    assert len(calls) == 1
    liger_hidden, liger_weight, liger_labels, temperature, ignore_index, m_tiles, return_entropy = calls[0]
    assert liger_hidden.shape == (6, 5)
    assert liger_weight is weight
    assert liger_labels.shape == (6,)
    assert liger_labels.dtype == torch.int64
    assert temperature == 0.8
    assert ignore_index == -100
    assert m_tiles == 1
    assert return_entropy is True
    torch.testing.assert_close(log_probs, -torch.arange(6, dtype=torch.float32).reshape(2, 3))
    torch.testing.assert_close(entropy, (torch.arange(6, dtype=hidden.dtype) + 10).reshape(2, 3))


def test_fused_linear_for_ppo_torch_backend_does_not_dispatch_to_liger(monkeypatch):
    class UnexpectedLigerFusedLinearScaledCrossEntropyFunction:
        @staticmethod
        def apply(*args):
            raise AssertionError("The torch backend must not dispatch to Liger")

    monkeypatch.setattr(
        experimental_F,
        "_LIGER_FUSED_LINEAR_SCALED_CROSS_ENTROPY",
        UnexpectedLigerFusedLinearScaledCrossEntropyFunction,
    )
    monkeypatch.setattr(experimental_F, "_FLASH_ATTN_CROSS_ENTROPY_AVAILABLE", False)

    hidden = torch.randn(2, 3, 5)
    weight = torch.randn(7, 5)
    labels = torch.randint(7, (2, 3))

    log_probs, entropy = experimental_F.FusedLinearForPPO()(hidden, weight, labels)

    logits = (hidden @ weight.t()).float()
    expected_log_probs = logits.log_softmax(dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    probs = logits.softmax(dim=-1)
    expected_entropy = torch.logsumexp(logits, dim=-1) - torch.sum(probs * logits, dim=-1)
    torch.testing.assert_close(log_probs, expected_log_probs)
    torch.testing.assert_close(entropy, expected_entropy)


def test_fused_linear_for_ppo_rejects_unknown_backend():
    with pytest.raises(ValueError, match="Unsupported FusedLinearForPPO backend"):
        experimental_F.FusedLinearForPPO(impl_backend="unknown")


def test_fused_linear_for_ppo_fallback_preserves_chunking(monkeypatch):
    monkeypatch.setattr(experimental_F, "_LIGER_FUSED_LINEAR_SCALED_CROSS_ENTROPY", None)
    monkeypatch.setattr(experimental_F, "_FLASH_ATTN_CROSS_ENTROPY_AVAILABLE", False)
    original_forward = experimental_F._fused_linear_for_ppo_fwd
    chunk_sizes = []

    def record_chunk_size(hidden_states, *args, **kwargs):
        chunk_sizes.append(hidden_states.shape[0])
        return original_forward(hidden_states, *args, **kwargs)

    monkeypatch.setattr(experimental_F, "_fused_linear_for_ppo_fwd", record_chunk_size)
    hidden = torch.randn(1, 7, 5)
    weight = torch.randn(11, 5)
    labels = torch.randint(11, (1, 7))

    experimental_F.FusedLinearForPPO(chunk_size=3)(hidden, weight, labels)

    assert chunk_sizes == [3, 3, 1]


def _eager_softcap(hidden, weight, labels, temperature: float, softcap: float):
    raw_logits = (hidden @ weight.t()).to(torch.float32)
    logits = torch.tanh(raw_logits / softcap) * (softcap / temperature)
    log_probs = logits.log_softmax(dim=-1).gather(-1, labels.long().unsqueeze(-1)).squeeze(-1)
    probs = logits.softmax(dim=-1)
    entropy = (torch.logsumexp(logits, dim=-1) - torch.sum(probs * logits, dim=-1)).to(hidden.dtype)
    return log_probs, entropy


@pytest.mark.parametrize("hidden_shape", [(7, 5), (2, 7, 5)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("softcap", [3.0, 30.0])
@pytest.mark.parametrize("with_entropy_grad", [True, False])
def test_fused_linear_for_ppo_softcap_matches_eager(monkeypatch, hidden_shape, dtype, softcap, with_entropy_grad):
    monkeypatch.setattr(experimental_F, "_LIGER_FUSED_LINEAR_SCALED_CROSS_ENTROPY", None)
    monkeypatch.setattr(experimental_F, "_FLASH_ATTN_CROSS_ENTROPY_AVAILABLE", False)
    torch.manual_seed(123)

    temperature, vocab_size = 0.7, 11
    # Scale inputs so raw logits exceed softcap and exercise the non-linear tanh regime.
    hidden = (torch.randn(hidden_shape, dtype=dtype) * 4.0).detach().requires_grad_(True)
    weight = (torch.randn(vocab_size, hidden_shape[-1], dtype=dtype) * 2.0).detach().requires_grad_(True)
    labels = torch.randint(vocab_size, hidden_shape[:-1], dtype=torch.int32)
    grad_lp = torch.randn(hidden_shape[:-1], dtype=torch.float32)
    grad_ent = torch.randn(hidden_shape[:-1], dtype=dtype) if with_entropy_grad else None

    lp, ent = experimental_F.FusedLinearForPPO(chunk_size=3)(
        hidden, weight, labels, temperature=temperature, softcap=softcap
    )
    torch.autograd.backward(
        (lp, ent) if with_entropy_grad else (lp,), (grad_lp, grad_ent) if with_entropy_grad else (grad_lp,)
    )

    exp_h = hidden.detach().clone().requires_grad_(True)
    exp_w = weight.detach().clone().requires_grad_(True)
    exp_lp, exp_ent = _eager_softcap(exp_h, exp_w, labels, temperature, softcap)
    torch.autograd.backward(
        (exp_lp, exp_ent) if with_entropy_grad else (exp_lp,),
        (grad_lp, grad_ent) if with_entropy_grad else (grad_lp,),
    )

    tol = 1e-4 if dtype == torch.float32 else 2e-2
    for actual, expected in ((lp, exp_lp), (ent, exp_ent), (hidden.grad, exp_h.grad), (weight.grad, exp_w.grad)):
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)

    uncapped = ((hidden.detach() @ weight.detach().t()).to(torch.float32) / temperature).log_softmax(dim=-1)
    uncapped_lp = uncapped.gather(-1, labels.long().unsqueeze(-1)).squeeze(-1)
    assert (lp.detach() - uncapped_lp).abs().max().item() > 0.1


def test_fused_linear_for_ppo_softcap_bypasses_liger(monkeypatch):
    class UnexpectedLigerFunction:
        @staticmethod
        def apply(*_args):
            raise AssertionError("Liger must be bypassed when softcap is set")

    monkeypatch.setattr(experimental_F, "_LIGER_FUSED_LINEAR_SCALED_CROSS_ENTROPY", UnexpectedLigerFunction)
    monkeypatch.setattr(experimental_F, "_FLASH_ATTN_CROSS_ENTROPY_AVAILABLE", False)
    torch.manual_seed(7)

    hidden, weight, labels = torch.randn(2, 3, 5) * 3.0, torch.randn(11, 5) * 2.0, torch.randint(11, (2, 3))
    lp, ent = experimental_F.FusedLinearForPPO(impl_backend="liger")(
        hidden, weight, labels, temperature=0.8, softcap=5.0
    )
    exp_lp, exp_ent = _eager_softcap(hidden, weight, labels, temperature=0.8, softcap=5.0)
    torch.testing.assert_close(lp, exp_lp)
    torch.testing.assert_close(ent, exp_ent)


@pytest.mark.parametrize("bad_softcap", [0.0, -5.0])
def test_fused_linear_for_ppo_rejects_nonpositive_softcap(bad_softcap):
    with pytest.raises(ValueError, match="softcap must be positive"):
        experimental_F.FusedLinearForPPO()(
            torch.randn(2, 5), torch.randn(7, 5), torch.randint(7, (2,)), softcap=bad_softcap
        )
