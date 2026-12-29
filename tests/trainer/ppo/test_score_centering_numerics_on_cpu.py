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

"""Finite-gradient acceptance for the inherited near-zero-tail regularization.

The epsilon floor is an additional numerical approximation. The dense-oracle error is
reported as a diagnostic, rather than treating exact gradient parity as this test's gate.
"""

import pytest
import torch

from verl.trainer.ppo.score_centering import (
    score_centering_auto_correction,
    score_centering_correction,
    score_centering_support_correction,
    score_centering_weight_fn,
)


@pytest.mark.parametrize("logit_gap", [16.118095, 35.0])
@pytest.mark.parametrize("rule,threshold", [(None, 2.0), ("token", 2.0), ("token", "0.5_5.0")])
def test_near_zero_trainer_tail_has_finite_correction_and_sampled_loss_gradients(
    logit_gap, rule, threshold, record_property
):
    # Only token 0 is recorded. The actual sampled token 1 remains outside the head;
    # the declared head-tail model assigns it the remaining sampler mass of 0.5.
    logits = torch.tensor([[0.0, -logit_gap]], requires_grad=True)
    log_p = logits.log_softmax(-1)
    q = torch.tensor([[0.5, 0.5]])
    weight = score_centering_weight_fn(rule, threshold)
    correction, shift, sampler_mass, trainer_mass = score_centering_auto_correction(
        log_p[:, :1], q[:, :1].log(), weight, torch.tensor([False])
    )
    correction_grad = torch.autograd.grad(correction.sum(), logits, retain_graph=True)[0]
    sampled_weight = weight((log_p[:, 1].detach() - q[:, 1].log()).exp())
    loss = (correction - sampled_weight * (log_p[:, 1] - shift)).mean()
    loss_grad = torch.autograd.grad(loss, logits)[0]
    for value in (correction, shift, sampler_mass, trainer_mass, correction_grad, loss, loss_grad):
        assert torch.isfinite(value).all()
    assert shift.item() == 0.0

    oracle_logits = torch.tensor([[0.0, -logit_gap]], requires_grad=True)
    oracle_log_p = oracle_logits.log_softmax(-1)
    oracle_weights = weight((oracle_log_p.detach() - q.log()).exp())
    oracle = (q * oracle_weights * oracle_log_p).sum()
    oracle_grad = torch.autograd.grad(oracle, oracle_logits)[0]
    error = (correction_grad - oracle_grad).abs().max().item()
    record_property("exact_tail_oracle_max_abs_gradient_error", error)


@pytest.mark.parametrize("rule,threshold", [(None, 2.0), ("token", 2.0), ("token", "0.5_5.0")])
def test_complete_support_with_excluded_neginf_slots_has_finite_gradients(rule, threshold):
    """Unselected approximate branch must not leak NaN gradients on complete-support rows."""
    train_lp = torch.tensor(
        [[-0.5, -1.0, float("-inf"), -2.0], [-0.3, -1.4, -2.5, -3.0]],
        requires_grad=True,
    )
    sampler_lp = torch.tensor([[-0.4, -1.1, float("-inf"), float("-inf")], [-0.35, -1.3, -2.4, -3.1]])
    support_complete = torch.tensor([True, False])
    weight = score_centering_weight_fn(rule, threshold)

    correction, shift, sampler_mass, train_mass = score_centering_auto_correction(
        train_lp, sampler_lp, weight, support_complete
    )
    grad = torch.autograd.grad(correction.sum() + shift.sum(), train_lp)[0]
    for value in (correction, shift, sampler_mass, train_mass, grad):
        assert torch.isfinite(value).all()

    # Complete-support row 0 must match direct support correction in both value and gradient.
    ref_train = train_lp[:1].detach().clone().requires_grad_(True)
    ref_corr, ref_shift, ref_smass = score_centering_support_correction(ref_train, sampler_lp[:1], weight)
    ref_grad = torch.autograd.grad(ref_corr.sum() + ref_shift.sum(), ref_train)[0]
    torch.testing.assert_close(correction[:1], ref_corr)
    torch.testing.assert_close(shift[:1], ref_shift)
    torch.testing.assert_close(sampler_mass[:1], ref_smass)
    torch.testing.assert_close(grad[:1], ref_grad)


def test_approximate_correction_handles_neginf_sampler_slots_with_unbounded_weight():
    """Zero-probability (-inf) sampler slots must not produce 0 * inf = NaN residuals."""
    train_lp = torch.tensor([[-0.5, -1.0, float("-inf"), -2.0]], requires_grad=True)
    sampler_lp = torch.tensor([[-0.5, -1.0, float("-inf"), float("-inf")]])
    unbounded_weight = lambda ratio, advantage=None: ratio
    correction, sampler_mass, train_mass = score_centering_correction(train_lp, sampler_lp, unbounded_weight)
    grad = torch.autograd.grad(correction.sum(), train_lp)[0]
    for value in (correction, sampler_mass, train_mass, grad):
        assert torch.isfinite(value).all()
    assert grad[0, 2].item() == 0.0
