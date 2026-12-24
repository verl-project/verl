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
import torch.nn.functional as F

from verl.workers.kernel.linear_cross_entropy import linear_cross_entropy
from verl.workers.kernel.linear_cross_entropy.liger import lce_kernel


@pytest.fixture
def liger_frontends(monkeypatch):
    calls = []

    def apply(hidden, weight, target, *args, temperature, ignore_index, return_entropy, **kwargs):
        assert hidden.ndim == 2
        assert target.ndim == 1 and target.dtype == torch.int64
        assert ignore_index == -100 and return_entropy
        calls.append((target, args, kwargs))
        logits = (hidden @ weight.T) / temperature
        valid = target != ignore_index
        nll = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction="none")
        entropy = (logits.logsumexp(-1) - (logits.softmax(-1) * logits).sum(-1)) * valid
        if "selected_token_ids" not in kwargs:
            return nll, entropy
        selected_ids = kwargs["selected_token_ids"]
        assert selected_ids.ndim == 2 and selected_ids.dtype == torch.int64
        selected = logits.log_softmax(-1).gather(-1, selected_ids) * valid[:, None]
        return nll, entropy, selected

    frontend = SimpleNamespace(apply=apply)
    monkeypatch.setattr(lce_kernel, "_LIGER_SINGLE_RANK_FUNCTION", frontend)
    monkeypatch.setattr(lce_kernel, "_LIGER_FUNCTION", frontend)
    return calls


@pytest.mark.parametrize("hidden_shape", [(5, 4), (2, 5, 4)])
@pytest.mark.parametrize("label_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("selected_only", [False, True])
def test_liger_selected_queries_preserve_outputs_and_gradients(
    liger_frontends, hidden_shape, label_dtype, selected_only
):
    torch.manual_seed(42)
    hidden = torch.randn(hidden_shape, requires_grad=True)
    weight = torch.randn(11, hidden_shape[-1], requires_grad=True)
    labels = torch.randint(11, (*hidden_shape[:-1], 6), dtype=label_dtype)[..., ::2]
    labels[..., -1, 1] = labels[..., -1, 0]
    labels[..., 2] = labels[..., 1]
    labels[(0,) * len(hidden_shape[:-1]) + (0,)] = -100
    assert not labels.is_contiguous()
    temperature = 0.7

    log_probs, entropy = linear_cross_entropy(hidden, weight, labels, temperature, impl_backend="liger")

    target, groups, kwargs = liger_frontends[0]
    assert len(liger_frontends) == 1 and not groups
    torch.testing.assert_close(target, labels[..., 0].reshape(-1).long())
    torch.testing.assert_close(kwargs["selected_token_ids"], labels.reshape(-1, 3)[:, 1:].long())
    ref_hidden = hidden.detach().clone().requires_grad_()
    ref_weight = weight.detach().clone().requires_grad_()
    logits = (ref_hidden @ ref_weight.T) / temperature
    full_log_probs = logits.log_softmax(-1)
    valid = labels[..., 0] != -100
    expected_log_probs = full_log_probs.gather(-1, labels.clamp_min(0).long()) * valid.unsqueeze(-1)
    expected_entropy = -(full_log_probs.exp() * full_log_probs).sum(-1) * valid
    torch.testing.assert_close(log_probs, expected_log_probs)
    torch.testing.assert_close(entropy, expected_entropy)

    if selected_only:
        grad_selected = torch.randn_like(log_probs[..., 1:])
        actual_grads = torch.autograd.grad(log_probs[..., 1:], (hidden, weight), grad_selected)
        expected_grads = torch.autograd.grad(expected_log_probs[..., 1:], (ref_hidden, ref_weight), grad_selected)
    else:
        grads = (torch.randn_like(log_probs), torch.randn_like(entropy))
        actual_grads = torch.autograd.grad((log_probs, entropy), (hidden, weight), grads)
        expected_grads = torch.autograd.grad((expected_log_probs, expected_entropy), (ref_hidden, ref_weight), grads)
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("label_layout", "use_tp"),
    [("batched", False), ("flat", False), ("singleton", False), ("batched", True), ("flat", True)],
)
def test_liger_single_label_compatibility(liger_frontends, label_layout, use_tp):
    hidden = torch.randn(2, 3, 4)
    weight = torch.randn(7, 4)
    targets = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
    labels = targets
    if label_layout == "flat":
        labels = targets.reshape(-1)
    elif label_layout == "singleton":
        labels = targets.unsqueeze(-1)
    group = object() if use_tp else None

    log_probs, entropy = linear_cross_entropy(hidden, weight, labels, dist_process_group=group, impl_backend="liger")

    logits = hidden @ weight.T
    expected = logits.log_softmax(-1).gather(-1, targets.long().unsqueeze(-1))
    torch.testing.assert_close(log_probs, expected.reshape(labels.shape))
    assert entropy.shape == hidden.shape[:-1]
    target, groups, kwargs = liger_frontends[0]
    torch.testing.assert_close(target, targets.reshape(-1).long())
    assert groups == ((group,) if use_tp else ())
    assert kwargs == {}


@pytest.mark.parametrize("num_labels", [1, 3])
def test_liger_rejects_tp_selected_queries_before_dispatch(liger_frontends, num_labels):
    with pytest.raises(ValueError, match="TP-FLSCE.*one label per token"):
        linear_cross_entropy(
            torch.randn(2, 3, 4),
            torch.randn(7, 4),
            torch.zeros(2, 3, num_labels, dtype=torch.int64),
            dist_process_group=object(),
            impl_backend="liger",
        )
    assert not liger_frontends


@pytest.mark.parametrize(
    ("hidden_shape", "labels_shape", "message"),
    [
        ((2, 3, 4), (3, 2, 2), "Incompatible shapes"),
        ((2, 3, 4), (6, 2), "Incompatible shapes"),
        ((2, 3, 4), (2, 3, 0), "at least one label"),
        ((0, 4), (0, 2), "at least one token"),
    ],
)
def test_liger_rejects_invalid_selected_query_shapes(liger_frontends, hidden_shape, labels_shape, message):
    with pytest.raises(ValueError, match=message):
        linear_cross_entropy(
            torch.empty(hidden_shape),
            torch.randn(7, 4),
            torch.zeros(labels_shape, dtype=torch.int64),
            impl_backend="liger",
        )
    assert not liger_frontends


def test_liger_selected_queries_propagate_frontend_errors(monkeypatch):
    error = RuntimeError("No compatible implementation for per-token selected IDs")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(lce_kernel, "_LIGER_SINGLE_RANK_FUNCTION", SimpleNamespace(apply=fail))
    with pytest.raises(RuntimeError) as caught:
        linear_cross_entropy(
            torch.randn(3, 4),
            torch.randn(7, 4),
            torch.zeros(3, 2, dtype=torch.int64),
            impl_backend="liger",
        )
    assert caught.value is error


@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_liger_selected_queries_reject_reduction(liger_frontends, reduction):
    with pytest.raises(NotImplementedError, match="reduction='none' only"):
        linear_cross_entropy(
            torch.randn(3, 4),
            torch.randn(7, 4),
            torch.zeros(3, 2, dtype=torch.int64),
            reduction=reduction,
            impl_backend="liger",
        )
    assert not liger_frontends
