# Copyright 2025 The verl Authors. All rights reserved.
#
# Regression test: geo_mean policy loss must use the same global-batch
# normalization as every other policy loss in core_algos.py. The previous bare
# torch.mean() made the gradient scale linearly with the number of micro-batches.

from types import SimpleNamespace

import pytest
import torch

from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss_geo_mean


class _FakeConfig:
    clip_ratio = 0.2
    clip_ratio_low = None
    clip_ratio_high = None
    global_batch_info = {"dp_size": 1, "global_batch_size": 8, "batch_num_tokens": 64}


def _make_inputs(n=8, seq=4):
    torch.manual_seed(0)
    old_log_prob = torch.randn(n, seq)
    log_prob = old_log_prob + torch.randn(n, seq) * 0.1
    advantages = torch.randn(n, seq)
    response_mask = torch.ones(n, seq)
    return old_log_prob, log_prob, advantages, response_mask


def test_geo_mean_loss_is_finite_and_scalar():
    inp = _make_inputs()
    loss, metrics = compute_policy_loss_geo_mean(*inp, config=_FakeConfig())
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_geo_mean_gradient_invariant_to_micro_batch_split():
    """Same global batch, different micro-batch splits must give the same grad."""
    n, seq = 8, 4
    old, logp, adv, mask = _make_inputs(n, seq)
    # make log_prob depend on a learnable scalar so we can read its gradient
    scale = torch.nn.Parameter(torch.ones(1))
    # Keep the offset constant. Each micro-batch must build its own
    # scale-dependent graph so backward never reuses freed tensors.
    delta = logp - old

    def grad_for(n_micro):
        scale.grad = None
        cfg = _FakeConfig()
        cfg.global_batch_info = {
            "dp_size": 1,
            "global_batch_size": n,
            "batch_num_tokens": n * seq * n_micro,
        }
        for i in range(n_micro):
            sl = slice(i * n // n_micro, (i + 1) * n // n_micro)
            cur = old[sl] + scale * delta[sl]
            loss, _ = compute_policy_loss_geo_mean(
                old[sl], cur, adv[sl], mask[sl], config=cfg
            )
            loss.backward()
        return scale.grad.item()

    g1 = grad_for(1)
    g2 = grad_for(2)
    g4 = grad_for(4)
    assert abs(g1 - g2) < 1e-4, (g1, g2)
    assert abs(g1 - g4) < 1e-4, (g1, g4)
