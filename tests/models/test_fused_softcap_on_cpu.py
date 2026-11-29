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
"""CPU regression tests for exact final_logit_softcapping in fused PPO output heads."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from verl.models.transformers import dense_common
from verl.models.transformers.monkey_patch import patch_veomni_forward_with_backends


def _make_config(softcap, *, nested: bool = False):
    if nested:
        text_cfg = SimpleNamespace(final_logit_softcapping=softcap)
        return SimpleNamespace(
            output_attentions=False,
            output_hidden_states=False,
            text_config=text_cfg,
            get_text_config=lambda: text_cfg,
        )
    return SimpleNamespace(output_attentions=False, output_hidden_states=False, final_logit_softcapping=softcap)


class _FakeBaseOutput(SimpleNamespace):
    def __getitem__(self, idx):
        if idx == 0:
            return self.last_hidden_state
        raise IndexError(idx)


class _FakeLM(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        torch.manual_seed(99)
        self.config = config
        self.embed = torch.nn.Embedding(13, 6)
        self.lm_head = torch.nn.Linear(6, 13, bias=False)
        with torch.no_grad():
            self.embed.weight.mul_(4.0)
            self.lm_head.weight.mul_(3.0)

    def model(self, input_ids=None, **_kwargs):
        return _FakeBaseOutput(
            last_hidden_state=self.embed(input_ids).float(),
            hidden_states=None,
            past_key_values=None,
            attentions=None,
        )


def _make_veomni_model(softcap: float, backend: str) -> torch.nn.Module:
    model = _FakeLM(_make_config(softcap, nested=True))

    def veomni_forward(input_ids, **kwargs):
        _, _, aux = model.loss_function(
            logits=None,
            labels=kwargs.pop("labels", None),
            hidden_states=model.model(input_ids)[0],
            weights=model.lm_head.weight,
            **kwargs,
        )
        return SimpleNamespace(fused_linear_aux=aux)

    model.loss_function = mock.Mock(side_effect=AssertionError("Original VeOmni loss_function should not run"))
    model.forward = veomni_forward
    patch_veomni_forward_with_backends(model, use_fused_kernels=True, fused_kernels_backend=backend)
    return model


def _eager_softcap_ref(model, input_ids, shift_labels, temperature: float, softcap: float):
    raw_logits = (model.model(input_ids)[0] @ model.lm_head.weight.t()).float()
    logits = torch.tanh(raw_logits / softcap) * (softcap / temperature)
    log_probs = logits.log_softmax(dim=-1).gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
    probs = logits.softmax(dim=-1)
    return log_probs, torch.logsumexp(logits, dim=-1) - torch.sum(probs * logits, dim=-1)


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (None, None),
        (_make_config(None), None),
        (_make_config(30.0), 30.0),
        (_make_config(None, nested=True), None),
        (_make_config(30.0, nested=True), 30.0),
        (SimpleNamespace(text_config=SimpleNamespace(final_logit_softcapping=15.0)), 15.0),
    ],
)
def test_get_final_logit_softcapping(config, expected):
    assert dense_common.get_final_logit_softcapping(config) == expected


@pytest.mark.parametrize("bad_softcap", [0.0, -30.0])
def test_get_final_logit_softcapping_rejects_nonpositive(bad_softcap):
    with pytest.raises(ValueError, match="final_logit_softcapping must be positive"):
        dense_common.get_final_logit_softcapping(_make_config(bad_softcap, nested=True))


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    ("forward_fn", "backend"),
    [
        (dense_common.forward_with_torch_backend, "torch"),
        (dense_common.forward_with_torch_backend, "liger"),
        (dense_common.forward_with_triton_backend, "triton"),
        (dense_common.forward_with_triton_backend, "tilelang"),
    ],
)
def test_dense_common_softcap_exact_forward_and_backward(monkeypatch, nested, forward_fn, backend):
    import verl.utils.experimental.torch_functional as exp_F

    monkeypatch.setattr(exp_F, "_FLASH_ATTN_CROSS_ENTROPY_AVAILABLE", False)
    softcap, temperature = 4.0, 0.7
    model = _FakeLM(_make_config(softcap, nested=nested))
    model._verl_fused_kernels_backend = backend
    input_ids = torch.tensor([[1, 4, 7, 2], [3, 9, 0, 5]], dtype=torch.long)
    shift_labels = torch.roll(input_ids, shifts=-1, dims=-1)

    with mock.patch(
        "verl.utils.kernel.linear_cross_entropy.linear_cross_entropy",
        side_effect=AssertionError("linear_cross_entropy must not run when final_logit_softcapping is set"),
    ):
        out = forward_fn(
            model, input_ids=input_ids, shift_labels=shift_labels, temperature=temperature, return_dict=True
        )
    (out.log_probs.sum() + 0.25 * out.entropy.sum()).backward()
    fused_grads = (model.embed.weight.grad.detach().clone(), model.lm_head.weight.grad.detach().clone())

    model.zero_grad()
    exp_lp, exp_ent = _eager_softcap_ref(model, input_ids, shift_labels, temperature, softcap)
    (exp_lp.sum() + 0.25 * exp_ent.sum()).backward()

    for actual, expected in (
        (out.log_probs, exp_lp),
        (out.entropy, exp_ent),
        (fused_grads[0], model.embed.weight.grad),
        (fused_grads[1], model.lm_head.weight.grad),
    ):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("forward_fn", "backend"),
    [
        (dense_common.forward_with_torch_backend, "torch"),
        (dense_common.forward_with_triton_backend, "triton"),
    ],
)
def test_dense_common_softcap_aligns_mixed_dtype_inputs(monkeypatch, forward_fn, backend):
    import verl.utils.experimental.torch_functional as exp_F

    monkeypatch.setattr(exp_F, "_FLASH_ATTN_CROSS_ENTROPY_AVAILABLE", False)
    softcap, temperature = 4.0, 0.7
    model = _FakeLM(_make_config(softcap, nested=True))
    model.lm_head.to(torch.bfloat16)
    model._verl_fused_kernels_backend = backend
    input_ids = torch.tensor([[1, 4, 7, 2]], dtype=torch.long)
    shift_labels = torch.roll(input_ids, shifts=-1, dims=-1)

    with mock.patch(
        "verl.utils.kernel.linear_cross_entropy.linear_cross_entropy",
        side_effect=AssertionError("linear_cross_entropy must not run when final_logit_softcapping is set"),
    ):
        out = forward_fn(
            model, input_ids=input_ids, shift_labels=shift_labels, temperature=temperature, return_dict=True
        )

    aligned_hidden = model.model(input_ids)[0].to(torch.bfloat16)
    raw_logits = (aligned_hidden @ model.lm_head.weight.t()).float()
    logits = torch.tanh(raw_logits / softcap) * (softcap / temperature)
    exp_lp = logits.log_softmax(dim=-1).gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
    probs = logits.softmax(dim=-1)
    exp_ent = (torch.logsumexp(logits, dim=-1) - torch.sum(probs * logits, dim=-1)).to(torch.bfloat16)

    torch.testing.assert_close(out.log_probs, exp_lp, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out.entropy, exp_ent, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("backend", ["auto", "torch", "liger", "triton", "tilelang"])
def test_veomni_adapter_softcap_matches_eager(monkeypatch, backend):
    import verl.utils.experimental.torch_functional as exp_F

    monkeypatch.setattr(exp_F, "_FLASH_ATTN_CROSS_ENTROPY_AVAILABLE", False)
    softcap, temperature = 4.0, 0.8
    model = _make_veomni_model(softcap, backend)
    input_ids = torch.tensor([[2, 5, 8, 1]], dtype=torch.long)
    shift_labels = torch.roll(input_ids, shifts=-1, dims=-1)

    with mock.patch(
        "verl.utils.kernel.linear_cross_entropy.linear_cross_entropy",
        side_effect=AssertionError("linear_cross_entropy must not run when final_logit_softcapping is set"),
    ):
        out = model(
            input_ids, labels=input_ids, shift_labels=shift_labels, temperature=temperature, return_log_probs=True
        )

    exp_lp, exp_ent = _eager_softcap_ref(model, input_ids, shift_labels, temperature, softcap)
    torch.testing.assert_close(out.fused_linear_aux.log_probs, exp_lp)
    torch.testing.assert_close(out.fused_linear_aux.entropy, exp_ent)


@pytest.mark.parametrize("adapter", ["dense_torch", "dense_triton", "veomni_triton"])
def test_softcap_rejects_topk_labels(adapter):
    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    shift_labels = torch.roll(input_ids, shifts=-1, dims=-1)
    topk_labels = torch.zeros((1, 4, 2), dtype=torch.long)

    with pytest.raises(NotImplementedError, match="final_logit_softcapping is not supported with topk_labels"):
        if adapter == "veomni_triton":
            model = _make_veomni_model(30.0, "triton")
            model(
                input_ids, labels=input_ids, shift_labels=shift_labels, topk_labels=topk_labels, return_log_probs=True
            )
        else:
            model = _FakeLM(_make_config(30.0, nested=True))
            model._verl_fused_kernels_backend = "torch" if adapter == "dense_torch" else "triton"
            fn = (
                dense_common.forward_with_torch_backend
                if adapter == "dense_torch"
                else dense_common.forward_with_triton_backend
            )
            fn(model, input_ids=input_ids, shift_labels=shift_labels, topk_labels=topk_labels, return_dict=True)
