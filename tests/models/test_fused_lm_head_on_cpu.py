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

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from verl.models.transformers import dense_common
from verl.models.transformers.fused_lm_head import fused_lm_head_forward
from verl.models.transformers.monkey_patch import patch_veomni_forward_with_backends
from verl.utils.experimental import torch_functional as experimental_F


def test_prepare_fused_lm_head_inputs_is_removed():
    assert not hasattr(dense_common, "prepare_fused_lm_head_inputs")


@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.float64])
def test_unsharded_fused_head_preserves_logits_and_gradients(weight_dtype, monkeypatch):
    # Exercise the CPU fallback even if FlashAttention is installed.
    monkeypatch.setattr(experimental_F, "_FLASH_ATTN_CROSS_ENTROPY_AVAILABLE", False)
    torch.manual_seed(0)
    head = torch.nn.Linear(8, 16, bias=False).to(weight_dtype)
    hidden = torch.randn(2, 7, 8, requires_grad=True)
    labels = torch.randint(16, (2, 7))
    original_forward = head.forward
    log_probs, entropy = fused_lm_head_forward(head, hidden, labels, 0.7, "torch")
    logits = head(hidden.to(head.weight.dtype)) / 0.7
    expected_log_probs = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    expected_entropy = logits.logsumexp(-1) - (logits.softmax(-1) * logits).sum(-1)
    torch.testing.assert_close(log_probs, expected_log_probs.float())
    torch.testing.assert_close(entropy, expected_entropy)
    actual_grads = torch.autograd.grad(-log_probs.mean() + 0.01 * entropy.mean(), (hidden, head.weight))
    expected_grads = torch.autograd.grad(
        -expected_log_probs.float().mean() + 0.01 * expected_entropy.mean(), (hidden, head.weight)
    )
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected)
    assert head.forward == original_forward
    assert not hasattr(head, "_verl_fused_forward")


def test_fused_lm_head_forward_respects_cpu_autocast(monkeypatch):
    monkeypatch.setattr(experimental_F, "_FLASH_ATTN_CROSS_ENTROPY_AVAILABLE", False)
    torch.manual_seed(0)
    head = torch.nn.Linear(8, 16, bias=False)
    hidden = torch.randn(2, 5, 8, requires_grad=True)
    labels = torch.randint(16, (2, 5))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        log_probs, entropy = fused_lm_head_forward(head, hidden, labels, 0.9, "torch")
    assert log_probs.dtype == torch.float32
    assert entropy.dtype == torch.bfloat16


@pytest.mark.parametrize(
    ("backend", "use_linear_cross_entropy"),
    [
        ("triton", False),
        ("tilelang", False),
        ("liger", True),
    ],
)
def test_fused_lm_head_forward_dispatches_linear_cross_entropy_backends(backend, use_linear_cross_entropy, monkeypatch):
    import verl.utils.kernel.linear_cross_entropy as lce_mod

    recorded = {}

    def fake_lce(hidden, weight, labels, temperature, reduction="none", impl_backend=None):
        recorded["args"] = (hidden.shape, weight.shape, labels.shape, temperature, reduction, impl_backend)
        return torch.zeros_like(labels, dtype=hidden.dtype), torch.zeros(hidden.shape[:-1], dtype=hidden.dtype)

    monkeypatch.setattr(lce_mod, "linear_cross_entropy", fake_lce)
    head = torch.nn.Linear(8, 16, bias=False)
    hidden = torch.randn(2, 5, 8)
    labels = torch.randint(16, (2, 5))
    log_probs, entropy = fused_lm_head_forward(
        head,
        hidden,
        labels,
        0.8,
        backend,
        use_linear_cross_entropy=use_linear_cross_entropy,
    )
    assert log_probs.shape == (2, 5)
    assert entropy.shape == (2, 5)
    assert recorded["args"] == ((2, 5, 8), (16, 8), (2, 5), 0.8, "none", backend)


class _DummyVeOmniCausalLM(nn.Module):
    _no_split_modules = ["DummyDecoderLayer"]

    def __init__(self, vocab_size: int = 16, hidden_size: int = 8, tie_word_embeddings: bool = False):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size, tie_word_embeddings=tie_word_embeddings)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        if tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.original_loss_calls = 0

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def loss_function(
        self,
        logits=None,
        labels=None,
        vocab_size=None,
        num_items_in_batch=None,
        ignore_index=-100,
        shift_labels=None,
        hidden_states=None,
        weights=None,
        **kwargs,
    ):
        del logits, vocab_size, num_items_in_batch, kwargs
        self.original_loss_calls += 1
        targets = shift_labels if shift_labels is not None else torch.roll(labels, shifts=-1, dims=-1)
        flat_logits = torch.nn.functional.linear(hidden_states, weights).reshape(-1, weights.shape[0])
        loss = torch.nn.functional.cross_entropy(flat_logits, targets.reshape(-1), ignore_index=ignore_index)
        return loss, None, None

    def forward(self, input_ids, labels=None, **kwargs):
        hidden_states = self.model.proj(self.model.embed_tokens(input_ids))
        loss = None
        logits = None
        fused_linear_aux = None
        if labels is not None:
            loss, logits, fused_linear_aux = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab_size,
                hidden_states=hidden_states,
                weights=self.lm_head.weight,
                **kwargs,
            )
        else:
            logits = self.lm_head(hidden_states)
        output = SimpleNamespace(loss=loss, logits=logits, fused_linear_aux=fused_linear_aux)
        if fused_linear_aux is not None:
            output.log_probs = fused_linear_aux.log_probs
            output.entropy = fused_linear_aux.entropy
        return output


@pytest.mark.parametrize("use_topk", [False, True])
def test_veomni_return_log_probs_reuses_fused_lm_head_forward(use_topk, monkeypatch):
    import verl.models.transformers.fused_lm_head as fused_mod

    recorded = {}

    def fake_fused_lm_head_forward(
        lm_head,
        hidden_states,
        labels,
        temperature,
        backend,
        *,
        use_linear_cross_entropy=False,
    ):
        recorded["call"] = (
            lm_head,
            hidden_states.shape,
            labels.shape,
            temperature,
            backend,
            use_linear_cross_entropy,
        )
        return (
            torch.zeros(labels.shape, dtype=torch.float32, requires_grad=True),
            torch.zeros(hidden_states.shape[:-1], dtype=torch.float32, requires_grad=True),
        )

    monkeypatch.setattr(fused_mod, "fused_lm_head_forward", fake_fused_lm_head_forward)
    model = _DummyVeOmniCausalLM()
    patch_veomni_forward_with_backends(model, use_fused_kernels=True, fused_kernels_backend="tilelang")

    input_ids = torch.randint(16, (2, 6))
    shift_labels = torch.randint(16, (2, 6))
    extra = {"topk_labels": torch.randint(16, (2, 6, 3))} if use_topk else {}
    output = model(
        input_ids=input_ids,
        labels=input_ids,
        shift_labels=shift_labels,
        return_log_probs=True,
        temperature=0.7,
        **extra,
    )

    expected_label_shape = (2, 6, 4) if use_topk else (2, 6)
    assert recorded["call"] == (model.lm_head, (2, 6, 8), expected_label_shape, 0.7, "tilelang", use_topk)
    assert model.original_loss_calls == 0
    assert output.log_probs.shape == (2, 6)
    assert output.entropy.shape == (2, 6)
    if use_topk:
        assert output.topk_log_probs.shape == (2, 6, 3)
    else:
        assert not hasattr(output, "topk_log_probs")


def test_veomni_sft_paths_do_not_invoke_fused_kernel(monkeypatch):
    import verl.models.transformers.fused_lm_head as fused_mod

    def fail_if_called(*args, **kwargs):
        raise AssertionError("fused_lm_head_forward must not be called when return_log_probs=False or SFT is unfused")

    monkeypatch.setattr(fused_mod, "fused_lm_head_forward", fail_if_called)

    # 1. Default verl + veomni SFT: use_fused_kernels=False, labels=None -> logits via model.lm_head(...)
    sft_model = _DummyVeOmniCausalLM()
    patch_veomni_forward_with_backends(sft_model, use_fused_kernels=False, fused_kernels_backend="tilelang")
    assert not getattr(sft_model, "_verl_veomni_fused_linear_patched", False)
    input_ids = torch.randint(16, (2, 6))
    sft_out = sft_model(input_ids=input_ids)
    assert sft_out.logits.shape == (2, 6, 16)
    assert sft_out.loss is None

    # 2. Patched model called with labels and return_log_probs=False -> delegates to original_loss_function
    patched_model = _DummyVeOmniCausalLM()
    patch_veomni_forward_with_backends(patched_model, use_fused_kernels=True, fused_kernels_backend="tilelang")
    loss_out = patched_model(input_ids=input_ids, labels=input_ids, return_log_probs=False)
    assert patched_model.original_loss_calls == 1
    assert loss_out.loss is not None
    assert loss_out.fused_linear_aux is None


def test_veomni_fsdp_basic_modules_wraps_untied_embeddings_only(monkeypatch):
    for mod_name in (
        "veomni",
        "veomni.arguments",
        "veomni.distributed",
        "veomni.distributed.offloading",
        "veomni.distributed.torch_parallelize",
        "veomni.models",
        "veomni.models.auto",
        "veomni.models.checkpoint",
        "veomni.optim",
        "veomni.utils",
        "veomni.utils.moe_router_replay",
        "veomni.utils.seqlen_pos_transform_utils",
    ):
        if mod_name not in sys.modules:
            try:
                __import__(mod_name)
            except ModuleNotFoundError:
                monkeypatch.setitem(sys.modules, mod_name, MagicMock())

    from verl.workers.engine.veomni.transformer_impl import _get_veomni_fsdp_basic_modules

    untied = _DummyVeOmniCausalLM(tie_word_embeddings=False)
    untied_targets = set(_get_veomni_fsdp_basic_modules(untied, None))
    assert {"DummyDecoderLayer", "model.embed_tokens.Embedding", "lm_head.Linear"} <= untied_targets

    tied = _DummyVeOmniCausalLM(tie_word_embeddings=True)
    tied_targets = set(_get_veomni_fsdp_basic_modules(tied, ["ExtraBlock"]))
    assert tied_targets == {"DummyDecoderLayer", "ExtraBlock"}
